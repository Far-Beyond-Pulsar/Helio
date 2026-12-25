use bytemuck::Zeroable;
use std::sync::{Arc, Mutex};

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use helio_core::{RenderGraph, RenderSize};

use super::config::RendererConfig;
use super::debug::DebugDrawState;
use super::pipeline_status::PipelineStatus;
use super::renderer_impl::{GraphRebuilder, Renderer};

impl Renderer {
    pub(crate) fn create_depth_resources(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Helio Depth Texture"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    /// Create a two-layer array depth texture for the OpenXR multiview render
    /// path. Both eye layers are cleared/written in a single pass via
    /// `multiview_mask = 0b11`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn create_xr_depth_resources(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Helio XR Depth Texture"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        // Array view: the depth-stencil attachment for the multiview render
        // passes (multiview_mask = 0b11 writes both eye layers).
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("Helio XR Depth View"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });
        // Layer-0 D2 view: for passes that *sample* the rendered depth as a
        // plain `texture_depth_2d` (HiZ, lens flare, ...). A D2Array view
        // cannot be bound to a D2 bind-group entry.
        let layer0_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("Helio XR Depth Layer0 View"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: 0,
            array_layer_count: Some(1),
            ..Default::default()
        });
        (texture, view, layer0_view)
    }

    /// Logs what [`RenderGraph::routing_issues`] finds, errors at `error` and
    /// the rest at `warn`. Reads declarations only: no GPU work, no readback.
    pub(crate) fn log_routing(graph: &RenderGraph) {
        for issue in graph.routing_issues() {
            match issue.severity {
                helio_core::RoutingSeverity::Error => {
                    log::error!(target: "helio::routing", "render graph routing: {issue}")
                }
                helio_core::RoutingSeverity::Warning => {
                    log::warn!(target: "helio::routing", "render graph routing: {issue}")
                }
            }
        }
    }

    /// Adds the renderer's presentation format to `graph`, logs what it routes
    /// to the output, and installs it with the rebuilder it carries, the jitter
    /// its passes need and the host's hook: what every pipeline's graph gets,
    /// whoever made it. `inherit` carries persistent pass state over from the
    /// graph it replaces (the same pipeline built again).
    pub(crate) fn install_pipeline_graph(&mut self, mut graph: RenderGraph, inherit: bool) {
        // Every graph reaches the renderer here, whether a graph asset made it or
        // a legacy builder: say now if what its passes produce never reaches the
        // output (a black frame), from the passes' declarations alone.
        Self::log_routing(&graph);
        self.graph_rebuilder = graph.take_graph_data::<GraphRebuilder>();
        // Camera jitter is only valid when a temporal pass reconstructs it.
        // Applying it to FXAA/non-temporal graphs shifts the final image every
        // frame and presents as whole-scene shimmer.
        self.enable_jitter = graph.requires_camera_jitter();
        if inherit {
            graph.inherit_persistent_state(&mut self.graph);
        }
        self.replace_graph(graph);
        if let Some(hook) = &self.graph_rebuild_hook {
            hook(&mut self.graph, &self.device);
        }
        self.clear_target_next_frame = true;
    }

    /// Construct a [`Renderer`] with all dependencies provided explicitly. It
    /// has an empty graph; [`RendererBuilder`](super::builder::RendererBuilder)
    /// gives it a pipeline or the status screen before returning it.
    ///
    /// Prefer [`RendererBuilder`](super::builder::RendererBuilder) for new code — it
    /// creates the scene, debug state, and internal buffers automatically.
    #[allow(deprecated)]
    pub(crate) fn construct(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        render_scale: f32,
        config: RendererConfig,
        debug_state: Arc<Mutex<DebugDrawState>>,
        camera_buffer: wgpu::Buffer,
        debug_camera_buffer: wgpu::Buffer,
        stats: helio_core::FrameStats,
        scene_db: super::builder::SceneDbHandle,
    ) -> Self {
        assert!(
            device
                .features()
                .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
            "Helio requires INDIRECT_FIRST_INSTANCE because GPU-driven indirect \
             draws use non-zero indirect first_instance values; create the device with \
             helio::required_wgpu_features(adapter.features())"
        );

        let internal_w = config.internal_width();
        let internal_h = config.internal_height();

        let (depth_texture, depth_view) =
            Self::create_depth_resources(&device, internal_w, internal_h);

        let (full_res_depth_texture, full_res_depth_view) = if render_scale < 1.0 {
            let (t, v) = Self::create_depth_resources(&device, width, height);
            (Some(t), Some(v))
        } else {
            (None, None)
        };

        // In XR (multiview) mode the depth-stencil attachment of the render
        // passes must be a 2-layer array view (the executor forces
        // `multiview_mask = 0b11` on every pass). The OpenXR swapchain image is
        // `width × height × 2`, so the array depth is allocated at the internal
        // resolution. It is kept separate from the desktop `depth_texture`;
        // passes that sample scene depth receive a plain D2 view of layer 0.
        #[cfg(not(target_arch = "wasm32"))]
        let (xr_depth_texture, xr_depth_view, xr_depth_view_layer0) = if config.enable_xr {
            let (t, v, l0) = Self::create_xr_depth_resources(&device, internal_w, internal_h);
            (Some(t), Some(v), Some(l0))
        } else {
            (None, None, None)
        };
        #[cfg(target_arch = "wasm32")]
        // No OpenXR in a browser. Nothing there names the types, so they are.
        let (xr_depth_texture, xr_depth_view, xr_depth_view_layer0): (
            Option<wgpu::Texture>,
            Option<wgpu::TextureView>,
            Option<wgpu::TextureView>,
        ) = (None, None, None);

        let coordinate_space_table = super::coordinate_spaces::CoordinateSpaceTable::new(&device);
        let mut graph = RenderGraph::new_with_external_device(&device, &queue);
        graph.profiler_mut().set_frame_stats(Some(stats.clone()));
        graph.lock_sized(RenderSize::new([internal_w, internal_h], [width, height]));

        Self {
            device,
            queue,
            graph,
            depth_texture,
            depth_view,
            output_width: width,
            output_height: height,
            render_scale,
            // A config with temporal super resolution carries the preset's
            // scale, not the host's: the default until the host sets one.
            host_render_scale: if config.tsr_quality.is_some() {
                RendererConfig::DEFAULT_RENDER_SCALE
            } else {
                render_scale
            },
            full_res_depth_texture,
            full_res_depth_view,
            surface_format,
            camera_buffer,
            camera_data: helio_core::GpuCameraUniforms::zeroed(),
            camera_generation: 0,
            camera_identity: None,
            frame_count: 0,
            prev_view_proj_by_view: Default::default(),
            scene_derivations: Vec::new(),
            feature_derivations: Vec::new(),
            world_origin: glam::DVec3::ZERO,
            debug_camera_buffer,
            clear_color: [0.02, 0.02, 0.03, 1.0],
            graph_config: config.clone(),
            coordinate_spaces: Vec::new(),
            coordinate_space_table,
            xr_mode: false,
            debug_mode: config.debug_mode,
            editor_mode: false,
            debug_state,
            last_render_time: Instant::now(),
            delta_time: 0.0,
            graph_time_ms: 0.0,
            last_submission: None,
            cpu_options: Default::default(),
            upscale_options: Default::default(),
            host_work: Vec::new(),
            finisher: None,
            frame_times: vec![0.0; 200],
            frame_times_cursor: 0,
            enable_jitter: false,
            camera_jitter_override: None,
            frame_delta_override: None,
            frame_clock: 0.0,
            frame_clock_delta: None,
            frame_budget_ms: None,
            clear_target_next_frame: true,
            xr_stage_transform: glam::Mat4::IDENTITY,
            owns_device: true,
            pending_resize: None,
            pending_rebuild: false,
            blocking_builds: true,
            last_resize_ms: 0.0,
            stats,
            graph_rebuilder: None,
            graph_rebuild_hook: None,
            graph_revision: 0,
            pipeline_status: PipelineStatus::None,
            pipeline_id: None,
            pending_pipeline: None,
            pipeline_build: None,
            status_hint: super::status_screen::DEFAULT_HINT.to_owned(),
            scene_payloads: Default::default(),
            #[cfg(all(feature = "shader-hot-reload", not(target_arch = "wasm32")))]
            shader_reload: Default::default(),
            scene_db,
            tsr_quality: config.tsr_quality,
            render_mode: config.render_mode,
            enable_xr: config.enable_xr,
            #[cfg(not(target_arch = "wasm32"))]
            xr_instance: None,
            #[cfg(not(target_arch = "wasm32"))]
            xr: None,
            #[cfg(not(target_arch = "wasm32"))]
            xr_swapchain: None,
            #[cfg(not(target_arch = "wasm32"))]
            xr_depth_texture,
            #[cfg(not(target_arch = "wasm32"))]
            xr_depth_view,
            #[cfg(not(target_arch = "wasm32"))]
            xr_depth_view_layer0,
            #[cfg(not(target_arch = "wasm32"))]
            xr_idle_skips: 0,
            #[cfg(not(target_arch = "wasm32"))]
            xr_camera: None,
            #[cfg(not(target_arch = "wasm32"))]
            xr_mirror: None,
            #[cfg(not(target_arch = "wasm32"))]
            xr_mirror_format: None,
            #[cfg(not(target_arch = "wasm32"))]
            xr_mirror_size: [0, 0],
        }
    }
}
