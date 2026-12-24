#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use helio_core::RenderGraph;

use super::config::RendererConfig;
use super::pipeline_status::{PipelineFailure, PipelineStatus};
use super::renderer_impl::Renderer;

impl Renderer {
    pub fn set_render_size(&mut self, width: u32, height: u32) {
        // What the renderer allocates here (its targets, uploads, the profiler) is
        // Helio's; its passes and derivations open their own owners (`helio_core::vram`).
        let _vram_owner = helio_core::vram::helio();
        let width = width.max(1);
        let height = height.max(1);
        if self.output_width == width && self.output_height == height {
            return; // no-op: preserve pass state registered before first frame
        }
        self.output_width = width;
        self.output_height = height;
        self.pending_resize = Some((width, height));
    }

    pub(crate) fn apply_resize_now(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        let resize_start = Instant::now();

        let internal_w = (((width as f32) * self.render_scale).ceil() as u32).max(1);
        let internal_h = (((height as f32) * self.render_scale).ceil() as u32).max(1);

        let depth_start = Instant::now();
        // The depth targets replaced below, which passes' caches bind.
        let mut replaced = vec![self.depth_texture.clone()];
        replaced.extend(self.full_res_depth_texture.clone());
        let old_sizes: Vec<[u32; 2]> = replaced
            .iter()
            .map(|depth| [depth.width(), depth.height()])
            .filter(|was| *was != [internal_w, internal_h] && *was != [width, height])
            .collect();
        let (depth_texture, depth_view) =
            Self::create_depth_resources(&self.device, internal_w, internal_h);
        self.depth_texture = depth_texture;
        self.depth_view = depth_view;
        log::trace!(
            "apply_resize_now: internal depth {}x{} {}ms",
            internal_w,
            internal_h,
            depth_start.elapsed().as_secs_f64() * 1000.0
        );

        if self.render_scale < 1.0 {
            let (t, v) = Self::create_depth_resources(&self.device, width, height);
            self.full_res_depth_texture = Some(t);
            self.full_res_depth_view = Some(v);
        } else {
            self.full_res_depth_texture = None;
            self.full_res_depth_view = None;
        }

        // Recreate the multiview depth array when the internal resolution
        // changes (XR mode keeps it in sync with the window-driven resize so a
        // headset-less rebuild can't leave it stale).
        #[cfg(not(target_arch = "wasm32"))]
        if self.enable_xr {
            let (t, v, l0) = Self::create_xr_depth_resources(&self.device, internal_w, internal_h);
            self.xr_depth_texture = Some(t);
            self.xr_depth_view = Some(v);
            self.xr_depth_view_layer0 = Some(l0);
        }

        helio_core::gpu_cache::release_replaced(&replaced, &old_sizes);
        self.clear_target_next_frame = true;

        // The graph resizes its textures in place and keeps every pass (and
        // its state); only a configuration change rebuilds it. A rebuild that
        // blocks this frame builds at the new size and replaces the graph
        // before it draws, so only then is the old graph left alone. A build
        // off the frame thread (or a pipeline change) leaves the old graph
        // drawing until it installs, against the depth just made at the new
        // internal size: it resizes too, or its targets and the depth differ
        // (a render scale change, such as a new TSR preset, panicked the frame).
        let replaced_this_frame = self.blocking_builds
            && self.pending_rebuild
            && self.pipeline_build.is_none()
            && self.pending_pipeline.is_none();
        if !replaced_this_frame {
            self.graph.resize(helio_core::RenderSize::new(
                [internal_w, internal_h],
                [width, height],
            ));
        }

        self.last_resize_ms = resize_start.elapsed().as_secs_f64() * 1000.0;
        log::trace!("apply_resize_now: total resize {}ms", self.last_resize_ms);
    }

    /// How long the last resize took on the CPU, in milliseconds.
    pub fn last_resize_ms(&self) -> f64 {
        self.last_resize_ms
    }

    /// Builds a fresh graph from `config` with the stored rebuilder, or `None`
    /// if the renderer has none. Shared by resize and shader hot reload; it
    /// does not touch the current graph.
    pub(crate) fn build_replacement_graph(
        &self,
        config: RendererConfig,
    ) -> Option<Result<RenderGraph, PipelineFailure>> {
        let rebuilder = self.graph_rebuilder.clone()?;
        Some(rebuilder(
            &self.device,
            &self.queue,
            config,
            self.debug_state.clone(),
            &self.camera_buffer,
            &self.debug_camera_buffer,
            &self.stats,
        ))
    }

    /// Swaps `replacement` in for the current graph, carrying over what a
    /// rebuild must not lose and reapplying application-owned settings.
    pub(crate) fn install_replacement_graph(&mut self, mut replacement: RenderGraph) {
        if !self.pipeline_status.is_ready() {
            // The pipeline builds again after failing: it is the pipeline now.
            let rebuilder = self.graph_rebuilder.clone();
            self.install_pipeline_graph(replacement, false);
            // The rebuilder that made it stays the way to make it again.
            self.graph_rebuilder = self.graph_rebuilder.take().or(rebuilder);
            self.pipeline_status = PipelineStatus::Ready;
            return;
        }
        // Passes carry persistent state (voxel residency, histories)
        // into the rebuilt graph; replace_graph restores GI and bakes.
        replacement.inherit_persistent_state(&mut self.graph);
        // TSR may be what changed: without jitter it smooths nothing, and a graph
        // without a temporal pass shakes with it.
        self.enable_jitter = replacement.requires_camera_jitter();
        self.replace_graph(replacement);
        if let Some(hook) = &self.graph_rebuild_hook {
            hook(&mut self.graph, &self.device);
        }
    }

    /// The host's render scale: what frames render at while temporal super
    /// resolution is off. While it is on its preset decides the scale, and
    /// this one is kept for when it is turned off. A host may set both every
    /// frame; only a change does anything.
    pub fn set_render_scale(&mut self, scale: f32) {
        self.host_render_scale = scale.clamp(0.25, 1.0);
        self.apply_render_scale();
    }

    /// Change temporal resolve when scene content becomes available after the
    /// renderer was constructed. Rebuild even if the window size is unchanged:
    /// the pass set and internal attachment sizes both depend on this choice.
    pub fn set_tsr_quality(&mut self, quality: Option<helio_pass_tsr::TsrQuality>) {
        if self.tsr_quality == quality {
            return;
        }
        self.tsr_quality = quality;
        self.pending_rebuild = true;
        self.apply_render_scale();
    }

    /// The scale frames render at: the TSR preset's, else the host's
    /// ([`Self::set_render_scale`]).
    pub fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// The one place the effective scale is decided; resizes when it changed, and rebuilds:
    /// a graph is built with its sizes on screen in render pixels
    /// (`FeatureSettings::insert_scaled`), all its passes with the same ones.
    fn apply_render_scale(&mut self) {
        let scale = self.tsr_quality.map_or(
            self.host_render_scale,
            helio_pass_tsr::TsrQuality::render_scale,
        );
        if (self.render_scale - scale).abs() < f32::EPSILON {
            return;
        }
        self.render_scale = scale;
        self.pending_rebuild = true;
        self.pending_resize = Some((self.output_width, self.output_height));
    }
}

impl Renderer {
    /// Engine-world transform of the headset's stage origin.
    ///
    /// This is the locomotion hook: the headset reports poses relative to its stage
    /// origin, and this matrix places that origin in the world. Translating it walks the
    /// player forward; rotating it turns them. Scene content is untouched, so nothing has
    /// to move to make the player move.
    ///
    /// Keep it a rigid transform. Scale here would scale the interpupillary distance
    /// along with everything else, which is a reliable way to make people motion-sick.
    pub(crate) fn set_xr_stage_transform(&mut self, world_from_stage: glam::Mat4) {
        self.xr_stage_transform = world_from_stage;
    }
}
