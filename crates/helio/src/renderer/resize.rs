#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use helio_core::RenderGraph;
use helio_settings::upscale::TsrQuality;

use super::dynamic_resolution::DynamicResolution;
use super::pipeline_status::PipelineStatus;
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

        (self.output_width, self.output_height) = (width, height);
        self.replace_depth_targets();
        self.clear_target_next_frame = true;

        // The graph resizes its textures in place and keeps every pass (and
        // its state); only a configuration change rebuilds it. A rebuild that
        // blocks this frame builds at the new size and replaces the graph
        // before it draws, so only then is the old graph left alone. A build
        // off the frame thread (or a pipeline change) leaves the old graph
        // drawing until it installs, against the depth just made at the new
        // size: it resizes too.
        let replaced_this_frame = self.blocking_builds
            && self.pending_rebuild
            && self.pipeline_build.is_none()
            && self.pending_pipeline.is_none();
        if !replaced_this_frame {
            self.graph.resize(self.render_size());
        }

        self.last_resize_ms = resize_start.elapsed().as_secs_f64() * 1000.0;
        log::trace!("apply_resize_now: total resize {}ms", self.last_resize_ms);
    }

    /// The sizes frames render at and are shown at.
    pub(crate) fn render_size(&self) -> helio_core::RenderSize {
        let internal = |side: u32| (((side as f32) * self.render_scale).ceil() as u32).max(1);
        helio_core::RenderSize::new(
            [internal(self.output_width), internal(self.output_height)],
            [self.output_width, self.output_height],
        )
    }

    /// Makes the renderer's depth targets for the sizes frames now have.
    fn replace_depth_targets(&mut self) {
        let size = self.render_size();
        let ([internal_w, internal_h], [width, height]) = (size.internal, size.output);
        let depth_start = Instant::now();
        // A step of the render scale leaves the output's size, and the depth
        // at it, as they were.
        let keeps_full_res = self.render_scale < 1.0
            && self
                .full_res_depth_texture
                .as_ref()
                .is_some_and(|depth| [depth.width(), depth.height()] == [width, height]);
        // The depth targets replaced below, which passes' caches bind.
        let mut replaced = vec![self.depth_texture.clone()];
        if !keeps_full_res {
            replaced.extend(self.full_res_depth_texture.clone());
        }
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
            "replace_depth_targets: internal depth {}x{} {}ms",
            internal_w,
            internal_h,
            depth_start.elapsed().as_secs_f64() * 1000.0
        );

        if self.render_scale >= 1.0 {
            self.full_res_depth_texture = None;
            self.full_res_depth_view = None;
        } else if !keeps_full_res {
            let (t, v) = Self::create_depth_resources(&self.device, width, height);
            self.full_res_depth_texture = Some(t);
            self.full_res_depth_view = Some(v);
        }

        helio_core::gpu_cache::release_replaced(&replaced, &old_sizes);
    }

    /// How long the last resize took on the CPU, in milliseconds.
    pub fn last_resize_ms(&self) -> f64 {
        self.last_resize_ms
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
        self.choose_render_scale();
    }

    /// Changes the upscaling preset, or turns temporal upscaling on or off.
    /// Only the latter changes the graph's passes, and so rebuilds it; another
    /// preset is another scale ([`Self::render_scale`]).
    pub fn set_tsr_quality(&mut self, quality: Option<TsrQuality>) {
        if self.tsr_quality == quality {
            return;
        }
        self.pending_rebuild |= self.tsr_quality.is_some() != quality.is_some();
        self.tsr_quality = quality;
        self.dynamic_resolution = DynamicResolution::of(quality);
        self.choose_render_scale();
    }

    /// The scale frames render at: the TSR preset's, else the host's
    /// ([`Self::set_render_scale`]). A new choice shows here from the next
    /// frame, or from the first one of the graph a build in flight brings.
    pub fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// Under [`TsrQuality::Automatic`] and [`TsrQuality::Dynamic`], moves the scale by the GPU time of the
    /// frames measured since the last call, against the host's budget
    /// ([`Self::set_frame_budget`]). Without a budget it stays.
    pub(crate) fn follow_frame_budget(&mut self) {
        let (Some(resolution), Some(budget)) = (&mut self.dynamic_resolution, self.frame_budget_ms)
        else {
            return;
        };
        // One step at a time: what is measured meanwhile is of the old scale.
        if self.pending_rebuild || self.pipeline_build.is_some() {
            return;
        }
        let profiler = self.graph.profiler();
        let (Some(ms), Some(frame)) = (
            profiler.gpu_frame_ms(),
            profiler.timing_snapshot().gpu_frame_index,
        ) else {
            return;
        };
        let frame = (profiler.instance_id(), frame);
        if let Some(scale) = resolution.observe(frame, ms, budget) {
            log::debug!(
                target: "helio::resolution",
                "render scale {scale}: frames of {ms:.2} ms for a budget of {budget:.2}"
            );
            self.choose_render_scale();
        }
    }

    /// The one place the scale is decided. The next frame takes it
    /// ([`Self::settle_render_scale`]).
    fn choose_render_scale(&mut self) {
        let scale = match (&self.dynamic_resolution, self.tsr_quality) {
            (Some(resolution), _) => resolution.scale(),
            (None, Some(quality)) => quality.render_scale(),
            (None, None) => self.host_render_scale,
        };
        self.next_render_scale = scale;
    }

    /// Makes `scale`, which a graph about to draw is built at, the one frames
    /// render at.
    pub(crate) fn take_render_scale(&mut self, scale: f32) {
        if self.render_scale != scale {
            self.render_scale = scale;
            self.replace_depth_targets();
            self.clear_target_next_frame = true;
        }
    }

    /// Resizes the graph that draws to the scale asked for, before a frame
    /// starts: its passes keep their pipelines and convert their sizes on
    /// screen each frame (`PrepareContext::render_scale`), so none mixes two
    /// scales. A build in flight brings a graph at the scale it was asked for
    /// (turning the upscaler on moves both), and what was chosen since is
    /// taken after it.
    pub(crate) fn settle_render_scale(&mut self) {
        if self.pipeline_build.is_none() && self.render_scale != self.next_render_scale {
            self.take_render_scale(self.next_render_scale);
            self.graph.resize(self.render_size());
        }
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
