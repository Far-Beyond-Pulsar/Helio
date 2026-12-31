use std::sync::{Arc, Mutex};

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use helio_core::{RenderFrameInputs, RenderGraph, RenderPass};
use helio_frame_api::upscale::CameraSampling;

use super::builder::SceneDbHandle;
use super::config::{RenderMode, RendererConfig};
use super::pipeline_status::{PendingPipeline, PipelineFailure, PipelineStatus};
#[cfg(not(target_arch = "wasm32"))]
use super::stereo_mirror::StereoMirror;

/// Closure that rebuilds the render graph when its configuration changes
/// (and for shader hot reload); a resize keeps the graph. A rebuild that
/// fails is the pipeline's failure ([`PipelineStatus::Invalid`]), not a
/// reason to draw something else.
pub type GraphRebuilder = Arc<
    dyn Fn(
            &Arc<wgpu::Device>,
            &Arc<wgpu::Queue>,
            RendererConfig,
            Arc<Mutex<DebugDrawState>>,
            &wgpu::Buffer,
            &wgpu::Buffer,
            &helio_core::FrameStats,
        ) -> Result<RenderGraph, PipelineFailure>
        + Send
        + Sync,
>;

/// Reapplies application-owned pass settings after a rebuild replaces the graph.
pub type GraphRebuildHook = Arc<dyn Fn(&mut RenderGraph, &wgpu::Device) + Send + Sync>;

use crate::camera::Camera;

use super::debug::DebugDrawState;

/// How the graph spends CPU time on a frame. None of these changes the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuOptions {
    /// Most threads finishing command-encoder segments.
    pub encode_workers: usize,
    /// Pass recording time after which the graphics encoder is cut.
    pub finish_segment_budget: std::time::Duration,
    /// The frame goes to the GPU as one submission a pass
    /// ([`helio_core::RenderGraph::set_split_submissions`]).
    pub split_submissions: bool,
}

impl Default for CpuOptions {
    fn default() -> Self {
        Self {
            encode_workers: 8,
            finish_segment_budget: std::time::Duration::from_micros(100),
            split_submissions: false,
        }
    }
}

/// How temporal upscaling reconstructs the output (`rendering`, "Upscaling").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UpscaleOptions {
    /// How much of `log2(render scale)` is added to the level material and
    /// impostor textures are read at: 0 none, 1 the levels the output
    /// resolution would read, more sharper.
    pub texture_sharpening: f32,
    /// The upscaler's history length while still, in frames at native resolution.
    pub history_frames: f32,
    /// Its history length at a pixel a frame of motion and beyond.
    pub moving_history_frames: f32,
    /// Its reconstruction filter sigma in output pixels.
    pub filter_sigma: f32,
    /// Share of its sharpening applied, 0 to 1.
    pub sharpening: f32,
}

impl Default for UpscaleOptions {
    fn default() -> Self {
        Self {
            texture_sharpening: 1.0,
            history_frames: 64.0,
            moving_history_frames: 2.0,
            filter_sigma: 0.4,
            sharpening: 1.0,
        }
    }
}

pub struct Renderer {
    pub(crate) device: Arc<wgpu::Device>,
    pub(crate) queue: Arc<wgpu::Queue>,
    pub(crate) graph: RenderGraph,
    pub(crate) camera_buffer: wgpu::Buffer,
    pub(crate) camera_data: helio_core::GpuCameraUniforms,
    /// Bumped only when [`CameraIdentity`] changes -- see
    /// [`Renderer::note_camera`].
    pub(crate) camera_generation: u64,
    /// The camera `camera_generation` currently describes.
    pub(crate) camera_identity: Option<CameraIdentity>,
    pub(crate) frame_count: u64,
    /// Previous projection per stable camera/view id, and the world origin
    /// it is expressed in. Stereo callers submit eyes sequentially, so a
    /// single matrix would make each eye reproject from the other eye's
    /// camera.
    pub(crate) view_history: super::view_history::ViewHistory,
    /// GPU work deriving drawable scene buffers from the frontend's authored
    /// ones, run each frame between the SceneDB snapshot and the graph. See
    /// `helio_core::scene_derivation`.
    pub(crate) scene_derivations: Vec<Box<dyn helio_core::SceneDerivation>>,
    /// The names of the derivations the graphs' features brought, made once
    /// each and run after the host's ([`helio_core::SceneDerivationFactory`]).
    pub(crate) feature_derivations: Vec<&'static str>,
    /// This frame's world origin: every frame is camera-relative, its
    /// coordinates world positions minus this. Follows the eye
    /// ([`Renderer::origin_for`]).
    pub(crate) world_origin: glam::DVec3,
    pub(crate) depth_texture: wgpu::Texture,
    /// The ray columns the last frame's ray scene filled.
    pub(crate) ray_columns:
        Vec<helio_core::graph::ports::Contract<helio_core::graph::ports::Buffer>>,
    pub(crate) depth_view: wgpu::TextureView,
    pub(crate) output_width: u32,
    pub(crate) output_height: u32,
    /// The scale frames render at ([`Renderer::render_scale`]).
    pub(crate) render_scale: f32,
    /// The scale asked for, which the next graph is built at
    /// ([`Renderer::choose_render_scale`]).
    pub(crate) next_render_scale: f32,
    /// Moves the scale with the frame budget, under `TsrQuality::Automatic` and
    /// `TsrQuality::Dynamic`.
    pub(crate) dynamic_resolution: Option<super::dynamic_resolution::DynamicResolution>,
    /// The host's scale for frames without temporal super resolution
    /// ([`Renderer::set_render_scale`]).
    pub(crate) host_render_scale: f32,
    pub(crate) full_res_depth_texture: Option<wgpu::Texture>,
    pub(crate) full_res_depth_view: Option<wgpu::TextureView>,
    /// The output format the host asked for, which graphs are built for.
    pub(crate) surface_format: wgpu::TextureFormat,
    /// The one the graph in use draws into ([`Renderer::target_format`]).
    pub(crate) target_format: wgpu::TextureFormat,
    pub(crate) debug_camera_buffer: wgpu::Buffer,
    /// Named frame statistics passes count into (`helio_core::stats`),
    /// cycled at the start of each frame in its first submission.
    pub(crate) stats: helio_core::FrameStats,
    pub(crate) clear_color: [f32; 4],
    /// The configuration the current graph was built from: the recipe a
    /// rebuild (a config change, shader reload) hands the graph builder, so the new
    /// graph has the same passes and pass settings (Helio#254/#255).
    ///
    /// Opaque to the renderer: it never interprets pass-specific fields
    /// (shadow atlas, SSR, TSR, reflections), it only
    /// stores what the graph was built with. The size, scale, surface format,
    /// debug mode, render mode and XR flag have live fields of their own;
    /// [`Renderer::renderer_config`] overlays those onto this.
    pub(crate) graph_config: RendererConfig,
    /// Coordinate-space transforms supplied by the frontend (rigid frames,
    /// placed sublevels, what its features project). Kept on Renderer so
    /// graph rebuilds cannot reset the G-buffer's table back to identity.
    pub(crate) coordinate_spaces: Vec<super::CoordinateSpace>,
    /// Their matrices, as [`RenderFrameInputs`] hands them to the passes.
    pub(crate) coordinate_space_matrices: Vec<glam::Mat4>,
    /// The table on the GPU, uploaded each frame (`super::coordinate_spaces`).
    pub(crate) coordinate_space_table: super::coordinate_spaces::CoordinateSpaceTable,
    /// Whether the current renderer output is an XR eye view.
    pub(crate) xr_mode: bool,
    /// The host is drawing a still ([`Self::set_still_capture`]).
    pub(crate) still_capture: bool,
    /// TSR quality preset, preserved across graph rebuilds.
    pub(crate) tsr_quality: Option<helio_settings::upscale::TsrQuality>,
    pub(crate) debug_mode: u32,
    pub(crate) editor_mode: bool,
    pub(crate) debug_state: Arc<Mutex<DebugDrawState>>,
    pub(crate) last_render_time: Instant,
    pub(crate) delta_time: f32,
    pub(crate) graph_time_ms: f32,
    /// The last frame's graph submission. See [`Self::last_submission`].
    pub(crate) last_submission: Option<wgpu::SubmissionIndex>,
    pub(crate) frame_times: Vec<f32>,
    pub(crate) frame_times_cursor: usize,
    /// Whether per-frame subpixel camera jitter is applied. Graphs with a
    /// temporal accumulation pass (TaaPass, TsrPass) need this; non-temporal
    /// graphs (e.g. FXAA-only) disable it to avoid visible shimmer.
    pub(crate) enable_jitter: bool,
    pub(crate) camera_jitter_override: Option<[f32; 2]>,
    pub(crate) frame_delta_override: Option<f32>,
    /// The frame clock animation reads (`PrepareContext::time`), in seconds.
    pub(crate) frame_clock: f64,
    /// How far the host's clock advances the frame clock each frame; `None`
    /// follows the frame delta (wall time, or `frame_delta_override`).
    pub(crate) frame_clock_delta: Option<f32>,
    /// How long the host wants a frame to take (its output's refresh), in
    /// milliseconds; handed to the graph each frame
    /// (`PassContext::frame_budget_ms`).
    pub(crate) frame_budget_ms: Option<f32>,
    pub(crate) owns_device: bool,
    pub(crate) pending_resize: Option<(u32, u32)>,
    /// A configuration change asks for a graph rebuild before the next frame.
    pub(crate) pending_rebuild: bool,
    /// A rebuild holds the frame until it is built (see
    /// [`Renderer::set_blocking_builds`]).
    pub(crate) blocking_builds: bool,
    /// CPU time of the last resize, in milliseconds.
    pub(crate) last_resize_ms: f64,
    pub(crate) clear_target_next_frame: bool,
    pub(crate) graph_rebuilder: Option<GraphRebuilder>,
    pub(crate) graph_rebuild_hook: Option<GraphRebuildHook>,
    /// Advances whenever the graph's passes change
    /// ([`Renderer::graph_revision`]).
    pub(crate) graph_revision: u64,
    /// Whether the graph is a pipeline's, or the status screen's
    /// ([`Renderer::pipeline_status`]).
    pub(crate) pipeline_status: PipelineStatus,
    /// Where the build in flight is published ([`Renderer::build_monitor`]).
    pub(crate) build_monitor: helio_core::shader::BuildMonitor,
    /// The id of the pipeline the renderer was last given, whether it built or not.
    pub(crate) pipeline_id: Option<String>,
    /// A pipeline change waiting for the next frame boundary
    /// ([`Renderer::set_pipeline`]).
    pub(crate) pending_pipeline: Option<PendingPipeline>,
    /// The pipeline being built off the frame thread, until a frame boundary
    /// finds it done.
    pub(crate) pipeline_build: Option<super::pipeline_control::PipelineBuild>,
    /// How a host says a pipeline is assigned, shown on the status screen.
    pub(crate) status_hint: String,
    /// What the host published for the next frames' features to read
    /// ([`Self::set_scene_payloads`]).
    pub(crate) scene_payloads: helio_core::ScenePayloads,
    /// The CPU cost knobs of the graph ([`Self::set_cpu_options`]), applied to
    /// whichever graph draws the frame.
    pub(crate) cpu_options: CpuOptions,
    /// [`Self::set_upscale_options`].
    pub(crate) upscale_options: UpscaleOptions,
    /// Host work waiting for the next frame's submission
    /// ([`Self::record_with_frame`]). Held here, not in the graph: the graph
    /// may be replaced before the frame draws.
    pub(crate) host_work: Vec<helio_core::FinishedCommands>,
    /// The threads that finish the frame's encoders, the host's and the
    /// graph's ([`CpuOptions::encode_workers`] of them); made when first used.
    pub(crate) finisher: Option<Arc<helio_core::EncoderFinisher>>,
    /// Shader hot-reload bookkeeping (see `shader_reload.rs`).
    #[cfg(all(feature = "shader-hot-reload", not(target_arch = "wasm32")))]
    pub(crate) shader_reload: super::shader_reload::ShaderReloadState,
    /// Frontend-owned SceneDB GPU projection. The CPU SceneDB remains outside
    /// Helio and is flushed by its owner at the frame boundary.
    pub(crate) scene_db: SceneDbHandle,

    /// Engine-world transform of the headset's stage origin — the locomotion hook.
    ///
    /// Identity means the player stands at the world origin. Translating/rotating this
    /// moves the player through the world without touching the scene, which is what
    /// joystick locomotion drives. Applied to the located eye poses, so it moves the
    /// cameras and nothing else.
    pub(crate) xr_stage_transform: glam::Mat4,

    pub(crate) render_mode: RenderMode,
    /// Whether the render graph was built in OpenXR multiview mode. Mirrors
    /// `config.enable_xr` and is preserved across graph rebuilds so an
    /// opt-in is not silently lost.
    pub(crate) enable_xr: bool,
    #[cfg(not(target_arch = "wasm32"))]
    /// Live OpenXR instance (owned so the runtime binding is kept alive).
    pub(crate) xr_instance: Option<helio_xr::instance::XrInstance>,
    #[cfg(not(target_arch = "wasm32"))]
    /// Live OpenXR session (frame waiter/stream, spaces). `None` in desktop
    /// mirror mode.
    pub(crate) xr: Option<helio_xr::session::XrSession>,
    #[cfg(not(target_arch = "wasm32"))]
    /// OpenXR swapchain whose images are wrapped as wgpu textures.
    pub(crate) xr_swapchain: Option<helio_xr::swapchain::XrSwapchain>,
    #[cfg(not(target_arch = "wasm32"))]
    /// Consecutive frames skipped because the session was not focused/visible or
    /// the runtime asked us not to render. Used to rate-limit diagnostic logs.
    pub(crate) xr_idle_skips: u64,
    #[cfg(not(target_arch = "wasm32"))]
    /// Application-provided camera template for XR frames: supplies
    /// `view_id`, near/far and the representative position used
    /// for the debug state. The per-eye view/proj are overridden
    /// by the headset each frame.
    pub(crate) xr_camera: Option<Camera>,
    #[cfg(not(target_arch = "wasm32"))]
    /// PC mirror blit: samples the acquired XR swapchain image (2-layer array)
    /// and draws both eyes side-by-side to the mirror window surface.
    pub(crate) xr_mirror: Option<StereoMirror>,
    #[cfg(not(target_arch = "wasm32"))]
    /// Colour format of the PC mirror window surface.
    pub(crate) xr_mirror_format: Option<wgpu::TextureFormat>,
    /// Pixel size of the current app window mirror target.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) xr_mirror_size: [u32; 2],
}

impl Renderer {
    /// Raw depth-buffer texture (`Depth32Float`, already `COPY_SRC`) for
    /// external debug capture (e.g. an example dumping it to a PNG to
    /// answer "is anything actually being rasterized"). Every other
    /// render-graph buffer is a column of the graph
    /// ([`RenderGraph::columns`]); this is the one texture the renderer
    /// itself owns.
    pub fn debug_depth_texture(&self) -> &wgpu::Texture {
        &self.depth_texture
    }

    pub(crate) fn upload_camera(&mut self, camera: &Camera) {
        // This view's last projection, rebased from the origin it was in; a
        // view's first frame, and the first after a cut, has none (no motion).
        self.view_history.follow(&[camera.view_id], camera.identity);
        let previous_projection = match self.view_history.previous(camera.view_id) {
            Some((previous, origin)) => helio_core::temporal::rebase_previous_projection(
                previous,
                self.world_origin - origin,
            ),
            None => camera.view_proj_in(self.world_origin),
        };
        let mut uniforms = helio_core::GpuCameraUniforms::new(
            camera.view_in(self.world_origin),
            camera.proj,
            camera.position_in(self.world_origin),
            camera.near,
            camera.far,
            self.frame_count as u32,
            camera.jitter,
            previous_projection,
        )
        .with_view_id(camera.view_id)
        .with_cut_count(self.view_history.cuts())
        .with_pre_exposure_ev(self.pre_exposure_ev())
        .with_coordinate_space(camera.coordinate_space);
        uniforms.view_info[0] = self.texture_lod_bias_bits();
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&uniforms));
        self.view_history.record(
            camera.view_id,
            glam::Mat4::from_cols_array(&uniforms.view_proj),
            self.world_origin,
            camera.identity,
            self.frame_count,
        );
        self.camera_data = uniforms;
    }

    /// Advance `camera_generation` if `camera` (unjittered) differs from the
    /// one it last described. Call with the camera as supplied, before any
    /// per-frame jitter.
    ///
    /// The generation promises "the view or projection changed"; passes cache
    /// camera-dependent work on it (light-cull tile lists, the Hi-Z max
    /// pyramid). It used to advance on every upload, so those caches never
    /// hit (Pulsar-Native#834). TAA/TSR jitter and the frame counter change
    /// the uploaded uniforms every frame by design and are not part of it.
    pub(crate) fn note_camera(&mut self, camera: &crate::Camera) {
        let identity = CameraIdentity::of(camera);
        if self.camera_identity != Some(identity) {
            self.camera_identity = Some(identity);
            self.camera_generation = self.camera_generation.wrapping_add(1);
        }
    }

    /// The world origin of the next frame, for a camera with its eye at
    /// `eye`: the origin follows the eye in cells of
    /// [`crate::camera::WORLD_ORIGIN_CELL`] and moves only when the eye leaves
    /// its cell. [`Renderer::render`] calls it with the camera's eye; a host
    /// that writes data in frame coordinates (relative to the origin) calls it
    /// first, with the same eye, to know the origin.
    pub fn origin_for(&mut self, eye: glam::DVec3) -> glam::DVec3 {
        self.world_origin = crate::camera::follow_origin(Some(self.world_origin), eye);
        self.world_origin
    }

    /// The world origin of the last (or current) frame.
    pub fn world_origin(&self) -> glam::DVec3 {
        self.world_origin
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn upload_stereo_camera(
        &mut self,
        left: &helio_core::GpuCameraUniforms,
        right: &helio_core::GpuCameraUniforms,
    ) {
        // Preserve temporal reprojection independently for each eye. The XR
        // path submits eyes sequentially, but both eyes belong to the same
        // headset frame; `xr_view_to_camera` initializes prev_view_proj to the
        // current matrix, which would make every frame behave like a camera
        // cut and leave stale history behind during head motion.
        let mut left = *left;
        let mut right = *right;
        let identity = self.xr_camera.as_ref().and_then(|camera| camera.identity);
        let view_ids = [&left, &right].map(|camera| camera.jitter_frame[3].to_bits());
        self.view_history.follow(&view_ids, identity);
        for camera in [&mut left, &mut right] {
            let view_id = camera.jitter_frame[3].to_bits();
            let current = glam::Mat4::from_cols_array(&camera.view_proj);
            let previous =
                self.view_history
                    .previous(view_id)
                    .map_or(current, |(previous, origin)| {
                        helio_core::temporal::rebase_previous_projection(
                            previous,
                            self.world_origin - origin,
                        )
                    });
            camera.prev_view_proj = previous.to_cols_array();
            *camera = camera
                .with_cut_count(self.view_history.cuts())
                .with_pre_exposure_ev(self.pre_exposure_ev());
        }
        // Recorded once both eyes have read what the last frame left.
        for camera in [&left, &right] {
            self.view_history.record(
                camera.jitter_frame[3].to_bits(),
                glam::Mat4::from_cols_array(&camera.view_proj),
                self.world_origin,
                identity,
                self.frame_count,
            );
        }
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::cast_slice(&[left, right]));
        self.camera_data = left;
        // A tracked headset moves every frame; treat each stereo upload as a
        // new view, and make the next mono frame compare afresh.
        self.camera_identity = None;
        self.camera_generation = self.camera_generation.wrapping_add(1);
    }

    /// A camera cut the camera's identity does not tell (the host moved its
    /// own camera to another place): the next frame has no history, in any
    /// view. A change of [`crate::Camera::identity`] is one by itself.
    pub fn cut(&mut self) {
        self.view_history.cut();
    }

    /// Sets a feature's settings (one value per settings type, see
    /// [`helio_feature_api::FeatureSettings`]). Features read their settings
    /// when the graph builds, so this rebuilds the graph before the next frame.
    pub fn set_feature<T: std::any::Any + Send + Sync>(&mut self, setting: T) {
        self.graph_config.features.insert(setting);
        self.request_graph_rebuild();
    }

    /// Sets a feature setting whose readers read it every frame (the
    /// frame's `AmbientLight`), without
    /// rebuilding the graph. A setting read when the graph builds needs
    /// [`Self::set_feature`].
    pub fn set_feature_live<T: std::any::Any + Send + Sync>(&mut self, setting: T) {
        self.graph_config.features.insert(setting);
    }

    /// The feature setting of type `T` this renderer builds with, if set.
    pub fn feature<T: std::any::Any>(&self) -> Option<&T> {
        self.graph_config.features.get::<T>()
    }

    /// Rebuild the graph from [`Self::renderer_config`] before the next frame.
    /// No-op for graphs installed without a rebuilder.
    pub fn request_graph_rebuild(&mut self) {
        self.pending_rebuild = true;
    }

    /// Takes `config`, a host's changed settings, and rebuilds the graph from it
    /// as [`Self::request_graph_rebuild`] does: off the frame thread with
    /// [`Self::set_blocking_builds`] off, the graph that renders drawing on
    /// until the new one is ready, its passes' persistent state carried over.
    /// The renderer keeps what has its own setter: output size and format
    /// ([`Self::set_surface_format`]),
    /// render scale, temporal preset, debug mode and XR.
    pub fn reconfigure(&mut self, config: RendererConfig) {
        self.render_mode = config.render_mode;
        self.graph_config = config;
        self.request_graph_rebuild();
    }

    /// Overrides the graph-derived per-frame camera-jitter setting.
    ///
    /// Graphs containing a temporal reconstruction pass enable jitter
    /// automatically. FXAA and other non-temporal graphs leave it disabled so
    /// the final image remains pixel-stable.
    pub fn set_jitter_enabled(&mut self, enabled: bool) {
        self.enable_jitter = enabled;
    }

    /// Set a deterministic projection offset in internal render-pixel units
    /// for the standard, non-XR render path.
    /// `None` restores the graph's normal temporal sampling sequence.
    pub fn set_camera_jitter_override(&mut self, jitter: Option<[f32; 2]>) {
        assert!(jitter.is_none_or(|v| v.iter().all(|x| x.is_finite())));
        self.camera_jitter_override = jitter;
    }

    /// Say that the frames from here on draw a still: one moment repeated,
    /// with only the last frame kept (a screenshot). Passes then take the
    /// final value of what they would follow over time (eye adaptation).
    /// Off (the default) for every frame a viewer watches, and for a movie,
    /// whose frames are different moments.
    pub fn set_still_capture(&mut self, still: bool) {
        self.still_capture = still;
    }

    /// Fix temporal-filter time for offline captures in the standard, non-XR
    /// render path so readback latency does not alter history weights.
    /// `None` restores measured frame time.
    pub fn set_frame_delta_override(&mut self, seconds: Option<f32>) {
        assert!(seconds.is_none_or(|v| v.is_finite() && v > 0.0));
        self.frame_delta_override = seconds;
    }

    /// Drive the frame clock animation reads (material graph `time`, a feature's
    /// animation; `PrepareContext::time`) from the host's clock: each
    /// frame advances it by `seconds`, until changed. `Some(0.0)` freezes it
    /// (an editor viewport that is not realtime, a paused game); a game
    /// passes its clock's delta every frame, so animation follows pause and
    /// time dilation. `None` (the default) advances it by the frame delta:
    /// wall time, or [`Self::set_frame_delta_override`].
    pub fn set_frame_clock_delta(&mut self, seconds: Option<f32>) {
        assert!(seconds.is_none_or(|v| v.is_finite() && v >= 0.0));
        self.frame_clock_delta = seconds;
    }

    /// The frame clock (`PrepareContext::time`) as of the last frame, in
    /// seconds.
    pub fn frame_clock(&self) -> f64 {
        self.frame_clock
    }

    /// How long the host wants a frame to take: its output's refresh
    /// interval (a 165 Hz display's 6.06 ms), until changed. Passes that
    /// stream work in (terrain generation, residency) size it against this
    /// and the measured frame (`PassContext::frame_budget_ms`), so they keep
    /// the display's pace rather than one assumed by the pass. `None` (the
    /// default): unpaced (offline, uncapped) or unknown.
    pub fn set_frame_budget(&mut self, budget: Option<std::time::Duration>) {
        self.frame_budget_ms = budget
            .map(|b| b.as_secs_f32() * 1000.0)
            .filter(|ms| ms.is_finite() && *ms > 0.0);
    }

    /// Advance the frame clock for a frame whose delta is `delta_time` and
    /// hand it to the graph, with the frame budget.
    pub(crate) fn advance_frame_clock(&mut self, delta_time: f32) {
        let advance = self.frame_clock_delta.unwrap_or(delta_time);
        self.frame_clock += f64::from(advance);
        self.graph.set_frame_clock(self.frame_clock as f32, advance);
        let profiler = self.graph.profiler_mut();
        profiler.set_frame_budget_ms(self.frame_budget_ms);
        // A rebuilt graph's profiler starts without them.
        if profiler.frame_stats().is_none() {
            profiler.set_frame_stats(Some(self.stats.clone()));
        }
    }

    /// Advances whenever the graph's passes change: a pipeline or the status
    /// screen taking its place, a rebuild, a shader reload, a pass added or
    /// replaced. A host that keeps something read from the passes (their debug
    /// views) reads it again when this moves: a pipeline is installed at a
    /// frame boundary after the host asked for it.
    pub fn graph_revision(&self) -> u64 {
        self.graph_revision
    }

    /// Set the renderer-wide debug visualization mode.
    pub fn set_debug_mode(&mut self, mode: u32) {
        self.debug_mode = mode;
        self.graph.set_debug_mode(mode);
    }

    /// Return owned descriptors for the debug views advertised by the graph.
    pub fn available_debug_views(&self) -> Vec<helio_core::DebugViewDescriptor> {
        self.graph.collect_debug_views()
    }

    /// Color legends advertised by passes for the editor's debug views.
    pub fn available_debug_view_legends(&self) -> Vec<(u32, helio_core::DebugViewLegend)> {
        self.graph.collect_debug_view_legends()
    }

    /// Menu categories (`(debug_mode, category)`) of the debug views whose
    /// pass names one.
    pub fn available_debug_view_categories(&self) -> Vec<(u32, &'static str)> {
        self.graph.collect_debug_view_categories()
    }

    pub fn set_editor_mode(&mut self, enabled: bool) {
        self.editor_mode = enabled;
        if let Ok(mut s) = self.debug_state.lock() {
            s.editor_enabled = enabled;
        }
    }

    /// Show or hide the editor's ground grid and its world-space line layers
    /// (curves, volume bounds) without leaving editor mode. A capture hides
    /// them for its frames and shows them again after.
    pub fn set_editor_overlay_visibility(&mut self, grid: bool, overlays: bool) {
        if let Ok(mut s) = self.debug_state.lock() {
            s.editor_grid_visible = grid;
            s.editor_overlays_visible = overlays;
        }
    }

    /// The editor user's grid toggle and translation snap step (the ground
    /// grid, and the guides passes draw from
    /// [`helio_core::resource_keys::editor_guides`]). Returns whether either
    /// changed, so a host that idles between frames draws one.
    pub fn set_editor_grid(&mut self, shown: bool, step: f32) -> bool {
        let Ok(mut s) = self.debug_state.lock() else {
            return false;
        };
        let changed = s.editor_grid_shown != shown || s.editor_grid_step != step;
        s.editor_grid_shown = shown;
        s.editor_grid_step = step;
        changed
    }

    /// Hands every pass its own latest GPU time (passes whose output shows
    /// their cost use it). Returns whether any output changes, so a host that
    /// idles between frames knows to draw one.
    pub fn feed_measured_gpu_times(&mut self) -> bool {
        self.graph.feed_measured_gpu_times()
    }

    pub fn is_editor_mode(&self) -> bool {
        self.editor_mode
    }

    /// Return the frontend-owned SceneDB GPU projection.
    /// construction. The handle is exposed for pass integration and debug
    /// tooling; Helio does not take ownership of scene content.
    pub fn scene_db(&self) -> SceneDbHandle {
        self.scene_db.clone()
    }

    /// Return the shared debug-drawing state used by debug passes.
    pub fn debug_state(&self) -> Arc<Mutex<DebugDrawState>> {
        self.debug_state.clone()
    }

    /// The scene camera buffer (`STORAGE | UNIFORM | COPY_DST`, two
    /// `GpuCameraUniforms`) — what passes bind as *the* camera. Not to be
    /// confused with [`Self::debug_camera_buf`], a 64-byte `UNIFORM`-only
    /// view-projection buffer that only `DebugDrawPass` may read; binding it
    /// where a pass declares a storage camera fails wgpu validation.
    pub fn camera_buf(&self) -> &wgpu::Buffer {
        &self.camera_buffer
    }

    pub fn debug_camera_buf(&self) -> &wgpu::Buffer {
        &self.debug_camera_buffer
    }

    /// The named frame statistics (`helio_core::stats`): passes count into
    /// them; a reader takes [`helio_core::FrameStats::latest`] and asks by
    /// name.
    pub fn frame_stats(&self) -> &helio_core::FrameStats {
        &self.stats
    }

    /// Latest frame timing state. Reading it performs no GPU polling,
    /// synchronization, or allocation.
    pub fn timing_snapshot(&self) -> &helio_core::RenderTimingSnapshot {
        self.graph.profiler().timing_snapshot()
    }

    /// The recently completed GPU frames, oldest first, their scopes in raw
    /// timestamp ticks: for a host that places every frame on its own clock.
    /// Reading them polls nothing.
    pub fn completed_gpu_frames(&self) -> impl Iterator<Item = &helio_core::CompletedGpuFrame> {
        self.graph.profiler().completed_gpu_frames()
    }

    /// Nanoseconds per GPU timestamp tick.
    pub fn gpu_timestamp_period_ns(&self) -> f32 {
        self.graph.profiler().timestamp_period_ns()
    }

    /// GPU timings of the secondary views the frame rendered
    /// (`helio_core::view`), nested views included: the requesting pass, the
    /// view's key and its graph's own snapshot. [`Self::timing_snapshot`]
    /// holds the primary view's passes only.
    pub fn view_timing_snapshots(
        &self,
    ) -> Vec<(&'static str, u64, &helio_core::RenderTimingSnapshot)> {
        fn collect<'g>(
            graph: &'g helio_core::RenderGraph,
            out: &mut Vec<(&'static str, u64, &'g helio_core::RenderTimingSnapshot)>,
        ) {
            for (pass, key, view) in graph.view_graphs() {
                out.push((pass, key, view.profiler().timing_snapshot()));
                collect(view, out);
            }
        }
        let mut out = Vec::new();
        collect(&self.graph, &mut out);
        out
    }

    /// Process-local identity for the timing snapshot's graph profiler.
    /// Combine this with a GPU frame index to disambiguate graph rebuilds.
    pub fn profiling_instance_id(&self) -> u64 {
        self.graph.profiler().instance_id()
    }

    /// GPU time across the graph's compute and graphics work, excluding CPU
    /// work and presentation. Unlike a legacy per-pass sum, this is `None`
    /// until a completed whole-graph timing scope is available.
    pub fn gpu_frame_ms(&self) -> Option<f32> {
        self.graph.profiler().gpu_frame_ms()
    }

    /// Latest graph topology/resource timeline for editor diagnostics.
    ///
    /// This is a host-facing snapshot: it contains no live wgpu handles and
    /// can safely be copied across the renderer/UI boundary.
    pub fn graph_timeline(&self) -> helio_core::GraphTimelineData {
        self.graph.collect_graph_timeline()
    }

    /// The passes the current frame runs, in order: the graph's members for
    /// the scene's content (see `RenderPass::is_member`). The other passes
    /// are dormant until their content appears.
    pub fn graph_members(&self) -> Vec<&'static str> {
        self.graph.member_names()
    }

    /// The queue submission carrying the last rendered frame's graph, for a
    /// host that must wait on or hand off the frame (a compositor sampling
    /// the target). Saves the host an extra empty `queue.submit` just to
    /// obtain an index.
    pub fn last_submission(&self) -> Option<wgpu::SubmissionIndex> {
        self.last_submission.clone()
    }

    /// Submit and time each pass of the current graph on its own, naming the
    /// slow ones in the log ([`RenderGraph::set_pass_stepping`]). A new graph
    /// starts without it, so a host that wants it asks every frame; asking
    /// again costs nothing.
    pub fn set_pass_stepping(&mut self, enabled: bool) {
        self.graph.set_pass_stepping(enabled);
    }

    /// The CPU cost knobs (`rendering.encode_workers`, ...). None of them
    /// changes the image.
    pub fn set_cpu_options(&mut self, options: CpuOptions) {
        self.cpu_options = options;
    }

    pub fn set_upscale_options(&mut self, options: UpscaleOptions) {
        self.upscale_options = options;
    }

    /// `GpuCameraUniforms::view_info.x`: the bias (an `f32`'s bits) added to
    /// the texture level a render pixel reads, never positive.
    pub(crate) fn texture_lod_bias_bits(&self) -> u32 {
        let scale = self.render_scale.clamp(0.25, 1.0);
        let bias = scale.log2() + self.camera_sampling().texture_bias;
        (self.upscale_options.texture_sharpening.max(0.0) * bias).to_bits()
    }

    /// What the next frame's scene colour holds light times, in stops
    /// (`helio_frame_api::color::PreExposure`).
    fn pre_exposure_ev(&self) -> i32 {
        self.graph
            .offered(helio_frame_api::color::PRE_EXPOSURE)
            .map_or(0, |pre_exposure| pre_exposure.ev())
    }

    /// How the running upscaler wants the camera to sample the scene; the
    /// default's for a graph that jitters without one.
    pub(crate) fn camera_sampling(&self) -> CameraSampling {
        self.graph
            .offered(helio_frame_api::upscale::CONTROL)
            .map(|control| control.sampling())
            .unwrap_or_default()
    }

    /// Record the host's work for the next frame with `record`, on another
    /// thread while the frame records. It goes with the frame's own
    /// submission, ahead of everything the frame records, and `record` has
    /// returned by then: it may not wait for the caller. A host that may not
    /// draw the frame calls [`Self::flush_host_work`] before the next one's.
    pub fn record_with_frame(
        &mut self,
        record: impl FnOnce() -> wgpu::CommandEncoder + Send + 'static,
    ) {
        let work = self.finisher().record(record);
        self.host_work.push(work);
    }

    /// The frame's finish threads, as many as the options ask for now.
    pub(crate) fn finisher(&mut self) -> &Arc<helio_core::EncoderFinisher> {
        let workers = self.cpu_options.encode_workers.max(1);
        self.finisher
            .take_if(|finisher| finisher.workers() != workers);
        self.finisher
            .get_or_insert_with(|| Arc::new(helio_core::EncoderFinisher::new(workers)))
    }

    /// Submit what [`Self::record_with_frame`] recorded and no frame took.
    pub fn flush_host_work(&mut self) {
        if !self.host_work.is_empty() {
            self.queue.submit(
                self.host_work
                    .drain(..)
                    .map(helio_core::FinishedCommands::wait),
            );
        }
    }

    /// Per-pass `CommandEncoder::finish` cost for the last frame; see
    /// [`helio_core::RenderGraph::set_finish_breakdown`]. Enable it with the
    /// `HELIO_FINISH_BREAKDOWN` environment variable so rebuilt graphs keep it.
    pub fn finish_breakdown(&self) -> &[helio_core::FinishSegment] {
        self.graph.finish_breakdown()
    }

    pub fn add_pass(&mut self, pass: Box<dyn helio_core::RenderPass>) {
        self.graph.add_pass(pass);
        self.graph_revision += 1;
    }

    pub fn replace_graph_pass(&mut self, index: usize, pass: Box<dyn RenderPass>) {
        self.graph.replace_pass_at(index, pass);
        self.graph_revision += 1;
    }

    /// Scene buffers of geometry this renderer draws that the scene's ray
    /// tracing does not see (its features' declarations,
    /// `FeatureRegistrar::untraced_geometry`): a ray-tracing projection
    /// refuses a scene holding their rows.
    pub fn untraced_geometry(&self) -> &[&'static str] {
        self.graph.untraced_geometry()
    }

    /// Estimated bytes of the textures the current graph allocates
    /// ([`RenderGraph::texture_bytes`]): what a host's renderer list shows.
    pub fn graph_texture_bytes(&self) -> u64 {
        self.graph.texture_bytes()
    }

    /// The handle a pass of the current graph offers under `contract`
    /// ([`RenderGraph::offered`]): `None` when no pass of the graph offers it.
    /// It belongs to this graph; ask again after a rebuild.
    pub fn offered<T: std::any::Any + Send + Sync>(
        &self,
        contract: helio_core::graph::ports::Contract<helio_core::graph::ports::Value<T>>,
    ) -> Option<Arc<T>> {
        self.graph.offered(contract)
    }

    /// The texture of the current graph's `contract` column, as the last
    /// frame left it; `None` when no pass names the column or nothing is in it.
    pub fn view_of(
        &self,
        contract: helio_core::graph::ports::Contract<helio_core::graph::ports::Texture>,
    ) -> Option<&wgpu::TextureView> {
        self.graph.view_of(self.graph.host(contract)?)
    }

    /// [`Self::view_of`] for a buffer column.
    pub fn buffer_of(
        &self,
        contract: helio_core::graph::ports::Contract<helio_core::graph::ports::Buffer>,
    ) -> Option<&wgpu::Buffer> {
        self.graph.buffer_of(self.graph.host(contract)?)
    }

    /// The CPU payloads the scene's content publishes for the features that
    /// read them ([`helio_core::PayloadContract`]), from the next frame on,
    /// replacing the previous ones: an engine publishes them every frame.
    pub fn set_scene_payloads(&mut self, payloads: helio_core::ScenePayloads) {
        self.scene_payloads = payloads;
    }

    /// Publish `value` under `contract` (keeping the other payloads).
    pub fn set_scene_payload<T: std::any::Any + Send + Sync>(
        &mut self,
        contract: &helio_core::PayloadContract<T>,
        value: Arc<T>,
    ) {
        self.scene_payloads.insert(contract, value);
    }

    /// Stop publishing anything under `contract` (a payload whose content is
    /// gone: what read it leaves the frame).
    pub fn clear_scene_payload<T: std::any::Any + Send + Sync>(
        &mut self,
        contract: &helio_core::PayloadContract<T>,
    ) {
        self.scene_payloads.take(contract);
    }

    /// How many frames after the last change the graph's picture keeps
    /// improving ([`helio_core::RenderPass::settling_frames`]).
    pub fn settling_frames(&self) -> u32 {
        self.graph.settling_frames()
    }

    /// How many frames a still capture draws before the one it keeps
    /// ([`helio_core::RenderPass::capture_settling_frames`]), with
    /// [`Self::set_still_capture`] on.
    pub fn capture_settling_frames(&self) -> u32 {
        self.graph.capture_settling_frames()
    }

    /// Whether a pass needs more frames to finish what it shows: a host
    /// that renders on demand keeps rendering while this holds.
    pub fn needs_frame(&self) -> bool {
        self.graph.needs_frame()
            || self.pending_rebuild
            || self.pipeline_build.is_some()
            || self.has_shader_edits()
    }

    /// Whether an edited shader waits for a frame to take it.
    fn has_shader_edits(&self) -> bool {
        #[cfg(all(feature = "shader-hot-reload", not(target_arch = "wasm32")))]
        return self.shader_reload.has_edits();
        #[cfg(not(all(feature = "shader-hot-reload", not(target_arch = "wasm32"))))]
        false
    }

    /// The passes' diagnostics lines, for a host's log.
    pub fn diagnostics(&self) -> Vec<String> {
        self.graph.diagnostics()
    }

    /// Configure passes in the current graph and every graph a rebuild creates.
    /// Use this for settings applied directly to passes, which a fresh graph
    /// would otherwise reset to defaults.
    pub fn set_graph_rebuild_hook(
        &mut self,
        hook: impl Fn(&mut RenderGraph, &wgpu::Device) + Send + Sync + 'static,
    ) {
        hook(&mut self.graph, &self.device);
        self.graph_rebuild_hook = Some(Arc::new(hook));
    }

    /// Set the coordinate-space table through the generic graph input seam
    /// (the non-identity tail: slot 0 is the world and implicit). The host owns
    /// the one table: every producer of spaces (rigid frames, sublevel
    /// placements, a feature's projections) takes its slots from the host's
    /// [`helio_core::CoordinateSpaceAllocator`], and the host hands the result
    /// here, with whose space each slot is: motion vectors need to know when a
    /// slot has another one than last frame. They stay set until the next call.
    pub fn set_coordinate_spaces(&mut self, spaces: &[super::CoordinateSpace]) {
        self.coordinate_spaces.clear();
        self.coordinate_spaces.extend_from_slice(spaces);
        self.coordinate_space_matrices.clear();
        self.coordinate_space_matrices
            .extend(spaces.iter().map(|space| space.matrix));
        self.apply_coordinate_spaces();
    }

    pub(crate) fn apply_coordinate_spaces(&mut self) {
        let inputs = RenderFrameInputs {
            coordinate_spaces: &self.coordinate_space_matrices,
            xr_mode: self.xr_mode,
            still: self.still_capture,
        };
        self.graph.set_frame_inputs(&inputs);
    }

    /// Select the renderer's XR quality path. Hosts that submit eye views
    /// through `render()` rather than `render_xr()` should enable this once
    /// their XR session starts and disable it when the session ends.
    pub(crate) fn set_xr_mode(&mut self, enabled: bool) {
        if self.xr_mode != enabled {
            self.xr_mode = enabled;
            self.apply_coordinate_spaces();
        }
    }

    pub fn set_clear_color(&mut self, color: [f32; 4]) {
        self.clear_color = color;
    }

    /// Installs an already built graph as the pipeline (named
    /// [`UNNAMED_PIPELINE`](super::UNNAMED_PIPELINE)), using the rebuilder the
    /// builder stored on it.
    pub fn set_graph(&mut self, graph: RenderGraph) {
        self.install_pipeline_graph(graph, false);
        self.pipeline_status = PipelineStatus::Ready;
        self.pipeline_id = Some(super::UNNAMED_PIPELINE.to_owned());
    }

    pub fn set_graph_with_builder(&mut self, graph: RenderGraph, rebuilder: GraphRebuilder) {
        self.set_graph(graph);
        self.graph_rebuilder = Some(rebuilder);
    }

    pub fn set_rebuilder(&mut self, rebuilder: GraphRebuilder) {
        self.graph_rebuilder = Some(rebuilder);
    }

    /// Replace the graph, keeping what a freshly built graph cannot know
    /// about: the debug mode for passes that only learn it through
    /// `set_debug_mode`.
    pub(crate) fn replace_graph(&mut self, mut graph: RenderGraph) {
        graph.set_debug_mode(self.debug_mode);
        graph.set_view_budget(self.graph_config.views);
        let derivations = graph.take_scene_derivations();
        self.graph = graph;
        self.graph_revision += 1;
        self.adopt_scene_derivations(derivations);
    }

    /// Makes the scene derivations a graph's features bring that this
    /// renderer has not made yet (by name), run after the host's.
    pub(crate) fn adopt_scene_derivations(
        &mut self,
        factories: Vec<helio_core::SceneDerivationFactory>,
    ) {
        for factory in factories {
            if !self.feature_derivations.contains(&factory.name) {
                self.feature_derivations.push(factory.name);
                self.scene_derivations.push((factory.make)(&self.device));
            }
        }
    }

    pub fn output_width(&self) -> u32 {
        self.output_width
    }

    pub fn output_height(&self) -> u32 {
        self.output_height
    }

    /// Snapshot the renderer settings needed to build a replacement graph.
    pub fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }

    /// Returns a reference to the GPU device.
    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    /// The config a rebuilt graph is built from: what the current graph was
    /// built with, at the current size, scale and modes.
    pub fn renderer_config(&self) -> RendererConfig {
        RendererConfig {
            width: self.output_width,
            height: self.output_height,
            surface_format: self.surface_format,
            debug_mode: self.debug_mode,
            render_scale: self.render_scale,
            tsr_quality: self.tsr_quality,
            render_mode: self.render_mode,
            enable_xr: self.enable_xr,
            ..self.graph_config.clone()
        }
    }

    /// Hand the renderer an OpenXR session and swapchain created by the
    /// application (via `helio-xr`). All three are optional: `None` fields keep
    /// the renderer in desktop (window) mode, which is the fallback when no
    /// headset is connected.
    ///
    /// The swapchain must have been created from `session` and both must belong
    /// to the same `wgpu::Device` the renderer was built with.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn set_xr_session(
        &mut self,
        instance: Option<helio_xr::instance::XrInstance>,
        session: Option<helio_xr::session::XrSession>,
        swapchain: Option<helio_xr::swapchain::XrSwapchain>,
    ) {
        self.set_xr_mode(session.is_some());
        self.xr_instance = instance;
        self.xr = session;
        self.xr_swapchain = swapchain;
    }

    /// Install a fully bootstrapped Helio XR runtime and return its input
    /// actions. The renderer must have been built with the runtime's device;
    /// construct `RendererConfig` from `runtime.eye_extent()` and the XR
    /// swapchain format before creating the renderer.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn install_xr_runtime(
        &mut self,
        runtime: helio_xr::XrRuntime,
    ) -> helio_core::Result<helio_xr::XrInput> {
        if !Arc::ptr_eq(&self.device, &runtime.device) {
            return Err(helio_core::Error::InvalidPassConfig(
                "XR runtime and renderer must share the same wgpu device".into(),
            ));
        }

        let helio_xr::XrRuntime {
            instance,
            session,
            swapchain,
            input,
            ..
        } = runtime;
        self.set_xr_session(Some(instance), Some(session), Some(swapchain));
        self.set_jitter_enabled(false);
        Ok(input)
    }

    /// Predicted display time of the most recent XR frame, used to locate
    /// controller poses (see `helio_xr::XrInput::grip_pose_matrices`) at the
    /// same instant the eye views were located. `None` in desktop mode or
    /// before the first XR frame has been waited on.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn xr_last_display_time(&self) -> Option<helio_xr::Time> {
        self.xr.as_ref().map(|session| session.last_display_time)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn xr_session_focused(&self) -> bool {
        self.xr
            .as_ref()
            .is_some_and(helio_xr::session::XrSession::is_focused)
    }

    /// Current OpenXR headset refresh rate in Hz, if the active runtime can
    /// report or infer it. `None` in desktop mode or before enough XR timing
    /// data has arrived.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn xr_display_refresh_rate_hz(&self) -> Option<f32> {
        self.xr
            .as_ref()
            .and_then(helio_xr::session::XrSession::display_refresh_rate_hz)
    }

    /// Set the camera template used for XR frames (postprocess settings,
    /// near/far planes, position). The per-eye view/projection
    /// matrices are overridden by the headset pose each frame; only the
    /// post-processing settings and clip distances are read back.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn set_xr_camera(&mut self, camera: Camera) {
        self.xr_camera = Some(camera);
    }

    /// Set the PC mirror window's colour format (from the mirror surface's
    /// capabilities) so the XR mirror blit pipeline's color target matches.
    /// Usually `Bgra8UnormSrgb` on Windows.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn set_xr_mirror_format(&mut self, format: wgpu::TextureFormat) {
        if self.xr_mirror_format != Some(format) {
            self.xr_mirror_format = Some(format);
            self.xr_mirror = None;
        }
    }
}

/// The camera as the scene sees it: what `camera_generation` tracks. Excludes
/// the per-frame jitter and frame counter, which change every frame by design.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct CameraIdentity {
    eye: glam::DVec3,
    rotation: glam::Mat4,
    proj: glam::Mat4,
    near: f32,
    far: f32,
    view_id: u32,
}

impl CameraIdentity {
    pub(crate) fn of(camera: &crate::Camera) -> Self {
        Self {
            eye: camera.eye,
            rotation: camera.rotation,
            proj: camera.proj,
            near: camera.near,
            far: camera.far,
            view_id: camera.view_id,
        }
    }
}

#[cfg(test)]
mod camera_identity_tests {
    use super::CameraIdentity;
    use glam::{DVec3, Mat4, Vec3};

    fn camera() -> crate::Camera {
        crate::Camera::perspective_look_at(
            Vec3::new(0.0, 2.0, 5.0),
            Vec3::ZERO,
            Vec3::Y,
            1.0,
            16.0 / 9.0,
            0.1,
            100.0,
        )
    }

    #[test]
    fn jitter_is_not_a_camera_change() {
        let still = camera();
        let mut jittered = still.clone();
        jittered.jitter = [0.3, -0.2];
        assert!(CameraIdentity::of(&still) == CameraIdentity::of(&jittered));
    }

    #[test]
    fn moving_or_reprojecting_is() {
        let still = camera();
        let mut moved = still.clone();
        moved.eye += DVec3::X;
        let mut turned = still.clone();
        turned.rotation = Mat4::from_rotation_y(0.1) * turned.rotation;
        let mut zoomed = still.clone();
        zoomed.proj = helio_core::depth::perspective(0.5, 16.0 / 9.0, 0.1);
        assert!(CameraIdentity::of(&still) != CameraIdentity::of(&moved));
        assert!(CameraIdentity::of(&still) != CameraIdentity::of(&turned));
        assert!(CameraIdentity::of(&still) != CameraIdentity::of(&zoomed));
    }
}
