use helio_core::{
    METAL_STAGE_BUFFERS, STAGE_TEXTURES_LIMIT, TEXTURE_BINDING_ARRAYS, TEXTURE_TABLE_BINDINGS_LIMIT,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RenderMode {
    /// G-buffer → deferred lighting (current default)
    #[default]
    Deferred,
    /// Forward-lit pass for all opaque geometry, no G-buffer.
    /// Transparent pass still runs on top. Suitable for VR stereo.
    ForwardOpaque,
    /// Everything forward — both opaque and transparent use forward passes.
    /// Suitable for WebGPU low-end or simple scenes.
    ForwardOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum PerfOverlayMode {
    #[default]
    Disabled = 0,
    PassOverdraw = 1,
    ShaderComplexity = 2,
    TileLightCount = 3,
    PassOutput = 4,
}

/// Instance flags Helio recommends for the host's `wgpu::Instance`
/// (Helio#308).
///
/// Release builds turn off wgpu's optional validation. Its default keeps
/// `VALIDATION_INDIRECT_CALL` on in release, which validates every indirect
/// draw on the CPU inside `CommandEncoder::finish`; Helio's indirect args
/// all come from its own culling passes. Debug builds keep full validation.
/// `WGPU_*` environment variables override either
/// (`WGPU_VALIDATION_INDIRECT_CALL=1` re-enables indirect validation).
pub fn recommended_instance_flags() -> wgpu::InstanceFlags {
    if cfg!(debug_assertions) {
        wgpu::InstanceFlags::debugging()
    } else {
        wgpu::InstanceFlags::empty()
    }
    .with_env()
}

/// The adapter's features minus those its driver advertises but can't run
/// Helio's pipelines with. Pass this, rather than `adapter.features()`, to
/// [`required_wgpu_features`] and [`required_experimental_features`].
///
/// Software Vulkan (lavapipe / llvmpipe, and CPU adapters in general)
/// reports `EXPERIMENTAL_RAY_QUERY`, but its shader compiler crashes building
/// ray-query pipelines and the device is lost
/// (Pulsar-Native#840). Without the feature the default graph uses its
/// non-ray-traced fallbacks.
pub fn usable_adapter_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    let mut features = adapter.features();
    if !ray_queries_usable(&adapter.get_info()) {
        features.remove(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
    }
    features
}

/// Whether ray queries on this adapter run Helio's ray-query pipelines.
pub fn ray_queries_usable(info: &wgpu::AdapterInfo) -> bool {
    let software = |text: &str| {
        let text = text.to_ascii_lowercase();
        text.contains("llvmpipe") || text.contains("lavapipe")
    };
    !(info.device_type == wgpu::DeviceType::Cpu || software(&info.name) || software(&info.driver))
}

/// 64-bit integers and 64-bit atomic min/max (a software raster's packed
/// depth-and-id `atomicMax`); requested together when the adapter has both.
pub const INT64_ATOMIC_FEATURES: wgpu::Features =
    wgpu::Features::SHADER_INT64.union(wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX);

/// Requests the wgpu features Helio can use from `adapter_features`,
/// optionally omitting hardware ray queries when `hardware_ray_queries` is
/// `false` (for example, to run the no-ray-query tier on a ray-query GPU).
pub fn required_wgpu_features_with(
    adapter_features: wgpu::Features,
    hardware_ray_queries: bool,
) -> wgpu::Features {
    let required = wgpu::Features::INDIRECT_FIRST_INSTANCE;
    let mut optional = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT | // compacted indirect count buffer
        wgpu::Features::TIMESTAMP_QUERY | // GPU profiling timestamp queries
        wgpu::Features::CONSERVATIVE_RASTERIZATION | // optional exact-face visibility accelerator
        wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS | // GPU profiling timestamps via encoder
        wgpu::Features::VERTEX_WRITABLE_STORAGE | wgpu::Features::RG11B10UFLOAT_RENDERABLE |
        wgpu::Features::PIPELINE_CACHE | // persistent driver-validated pipeline cache
        wgpu::Features::SHADER_INT64 | // hardware wide multiplies (fixed-point world math)
        wgpu::Features::SHADER_EARLY_DEPTH_TEST | // conservative depth: early tests for marched depth
        wgpu::Features::CLIP_DISTANCES | // several depth maps of an atlas in one pass, cut at their tiles
        wgpu::Features::POLYGON_MODE_LINE; // wireframe debug view
                                           // Both or neither: a kernel that needs them falls back without them.
    if adapter_features.contains(INT64_ATOMIC_FEATURES) {
        optional |= INT64_ATOMIC_FEATURES;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if adapter_features.contains(TEXTURE_BINDING_ARRAYS) {
        // With the arrays, the partially bound ones too: a pass then binds the
        // texture table's live prefix, not every slot (`texture_table_binds_partially`).
        optional |= TEXTURE_BINDING_ARRAYS | wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY;
    }
    // Request ray tracing if available and enabled (native only, requires Vulkan)
    #[cfg(not(target_arch = "wasm32"))]
    {
        if hardware_ray_queries && adapter_features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        {
            // Micromaps let the hardware decide cut-out leaves by itself.
            optional |= wgpu::Features::EXPERIMENTAL_RAY_QUERY
                | wgpu::Features::EXPERIMENTAL_OPACITY_MICROMAP;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = hardware_ray_queries;
    required | (adapter_features & optional)
}

pub fn required_wgpu_features(adapter_features: wgpu::Features) -> wgpu::Features {
    required_wgpu_features_with(adapter_features, true)
}

/// Acknowledgement token for the experimental features [`required_wgpu_features`] asks for.
///
/// wgpu gates every `EXPERIMENTAL_*` feature behind this second opt-in: naming one in
/// `required_features` without also passing an enabled token fails device creation with
/// `ExperimentalFeaturesNotEnabled`, no matter what the adapter supports. The two must
/// therefore travel together, which is why this is derived from `required_wgpu_features`
/// rather than hardcoded — it stays correct if that function starts requesting a
/// different experimental feature.
///
/// Pass it alongside the features:
///
/// ```ignore
/// adapter.request_device(&wgpu::DeviceDescriptor {
///     required_features: required_wgpu_features(adapter.features()),
///     required_limits: required_wgpu_limits(adapter.limits()),
///     experimental_features: required_experimental_features(adapter.features()),
///     ..Default::default()
/// })
/// ```
///
/// Returns a disabled token when nothing experimental is requested, so a device that
/// does not need them is not opted in.
pub fn required_experimental_features_with(
    adapter_features: wgpu::Features,
    hardware_ray_queries: bool,
) -> wgpu::ExperimentalFeatures {
    let requested = required_wgpu_features_with(adapter_features, hardware_ray_queries);
    if requested.intersects(wgpu::Features::all_experimental_mask()) {
        // SAFETY: wgpu asks callers to acknowledge that experimental features may
        // contain soundness bugs reachable from otherwise-safe code, and to report
        // any found. The only experimental features requested here are
        // EXPERIMENTAL_RAY_QUERY and EXPERIMENTAL_OPACITY_MICROMAP, and only when
        // the adapter reports support for them.
        unsafe { wgpu::ExperimentalFeatures::enabled() }
    } else {
        wgpu::ExperimentalFeatures::disabled()
    }
}

pub fn required_experimental_features(
    adapter_features: wgpu::Features,
) -> wgpu::ExperimentalFeatures {
    required_experimental_features_with(adapter_features, true)
}

#[cfg(test)]
mod tests {
    use super::{ray_queries_usable, required_wgpu_features, required_wgpu_limits, RendererConfig};
    use helio_core::{STAGE_TEXTURES_LIMIT, TEXTURE_BINDING_ARRAYS};

    fn adapter(name: &str, driver: &str, device_type: wgpu::DeviceType) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: name.into(),
            driver: driver.into(),
            device_type,
            ..wgpu::AdapterInfo::new(wgpu::DeviceType::Other, wgpu::Backend::Vulkan)
        }
    }

    #[test]
    fn software_vulkan_gets_no_ray_queries() {
        use wgpu::DeviceType::{Cpu, DiscreteGpu, IntegratedGpu};
        assert!(!ray_queries_usable(&adapter(
            "llvmpipe (LLVM 20.1.2, 256 bits)",
            "llvmpipe",
            Cpu
        )));
        assert!(!ray_queries_usable(&adapter("lavapipe", "", IntegratedGpu)));
        assert!(!ray_queries_usable(&adapter("Some CPU device", "", Cpu)));
        assert!(ray_queries_usable(&adapter(
            "NVIDIA GeForce RTX 4080",
            "NVIDIA",
            DiscreteGpu
        )));
    }

    #[test]
    fn indirect_first_instance_is_required_even_when_adapter_does_not_report_it() {
        assert!(required_wgpu_features(wgpu::Features::empty())
            .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE));
    }

    #[test]
    fn unsupported_optional_features_are_not_requested() {
        let requested = required_wgpu_features(wgpu::Features::empty());
        assert!(!requested.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT));
        assert!(!requested.contains(wgpu::Features::TIMESTAMP_QUERY));
        assert!(!requested.contains(wgpu::Features::CONSERVATIVE_RASTERIZATION));
    }

    #[test]
    fn conservative_rasterization_is_requested_only_when_available() {
        assert!(
            required_wgpu_features(wgpu::Features::CONSERVATIVE_RASTERIZATION)
                .contains(wgpu::Features::CONSERVATIVE_RASTERIZATION)
        );
    }

    #[test]
    fn complete_texture_binding_array_capability_is_requested_together() {
        let requested = required_wgpu_features(TEXTURE_BINDING_ARRAYS);
        assert!(requested.contains(TEXTURE_BINDING_ARRAYS));
    }

    #[test]
    fn partially_bound_arrays_are_requested_with_the_texture_table_and_never_alone() {
        let with = required_wgpu_features(
            TEXTURE_BINDING_ARRAYS | wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY,
        );
        assert!(with.contains(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY));
        let without = required_wgpu_features(TEXTURE_BINDING_ARRAYS);
        assert!(!without.contains(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY));
        let alone = required_wgpu_features(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY);
        assert!(!alone.contains(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY));
    }

    #[test]
    fn partial_texture_binding_array_capability_is_not_requested() {
        let requested = required_wgpu_features(wgpu::Features::TEXTURE_BINDING_ARRAY);
        assert!(!requested.intersects(TEXTURE_BINDING_ARRAYS));
    }

    #[test]
    fn requested_limits_keep_the_adapters_binding_array_limits() {
        let adapter = wgpu::Limits {
            max_sampled_textures_per_shader_stage: 1_000_000,
            max_samplers_per_shader_stage: 2048,
            max_binding_array_elements_per_shader_stage: 1_000_000,
            max_binding_array_sampler_elements_per_shader_stage: 2048,
            ..wgpu::Limits::default()
        };
        let requested = required_wgpu_limits(adapter.clone());
        assert_eq!(
            requested.max_binding_array_elements_per_shader_stage,
            adapter.max_binding_array_elements_per_shader_stage
        );
        assert_eq!(
            requested.max_binding_array_sampler_elements_per_shader_stage,
            adapter.max_binding_array_sampler_elements_per_shader_stage
        );
        assert_eq!(
            requested.max_sampled_textures_per_shader_stage,
            STAGE_TEXTURES_LIMIT
        );
        // So the table a device made with them holds what the adapter allows.
        assert_eq!(
            helio_core::texture_table_capacity(TEXTURE_BINDING_ARRAYS, &requested),
            helio_core::texture_table_capacity(TEXTURE_BINDING_ARRAYS, &adapter)
        );
    }

    #[test]
    fn renderer_config_never_exposes_an_empty_extent() {
        let config = RendererConfig::new(0, 0, wgpu::TextureFormat::Rgba8Unorm);
        assert_eq!((config.width, config.height), (1, 1));
        assert_eq!((config.internal_width(), config.internal_height()), (1, 1));
        assert!(config.hardware_ray_queries);
    }

    #[test]
    fn hardware_ray_queries_false_omits_experimental_ray_query() {
        let with = super::required_wgpu_features_with(wgpu::Features::EXPERIMENTAL_RAY_QUERY, true);
        let without =
            super::required_wgpu_features_with(wgpu::Features::EXPERIMENTAL_RAY_QUERY, false);
        #[cfg(not(target_arch = "wasm32"))]
        assert!(with.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY));
        assert!(!without.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY));
        let disabled = super::required_experimental_features_with(
            wgpu::Features::EXPERIMENTAL_RAY_QUERY,
            false,
        );
        assert!(!disabled.is_enabled());
        let config = RendererConfig::new(64, 64, wgpu::TextureFormat::Rgba8Unorm)
            .with_hardware_ray_queries(false);
        assert!(!config.hardware_ray_queries);
    }
}

pub fn required_wgpu_limits(adapter_limits: wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_sampled_textures_per_shader_stage: STAGE_TEXTURES_LIMIT
            .min(adapter_limits.max_sampled_textures_per_shader_stage),
        max_samplers_per_shader_stage: (TEXTURE_TABLE_BINDINGS_LIMIT as u32)
            .min(adapter_limits.max_samplers_per_shader_stage),
        // The binding-array limits (`max_binding_array_*`) a texture table
        // bound as binding arrays is counted against are taken as the adapter
        // offers them: `helio_core::texture_table_capacity` sizes it from them.
        //
        // Clamped to 4 GiB - 1 because wgpu-core's indirect-draw validation asserts
        // `max_buffer_size <= u32::MAX` while building its helper pipelines, and that
        // assertion runs at *device creation*:
        //
        //   wgpu-core/src/indirect_validation/draw.rs:72
        //   assertion failed: limits.max_buffer_size <= u32::MAX as u64
        //
        // Every other limit here is taken straight from the adapter, and on a GPU
        // reporting more than 4 GiB of addressable buffer that spread is a hard panic
        // before a single frame is drawn. Helio allocates nothing near this ceiling — the
        // largest single buffers are a few hundred MiB — so lowering it costs nothing
        // real.
        max_buffer_size: adapter_limits.max_buffer_size.min(u32::MAX as u64),
        ..adapter_limits
    }
}

/// `limits` with no more buffers, textures and samplers a shader stage than on
/// a Mac. A device made with them refuses the layouts that a Mac would,
/// whatever it runs on: tests ask for theirs with these.
pub fn with_metal_stage_limits(limits: wgpu::Limits) -> wgpu::Limits {
    let within = |limit: u32| limit.min(METAL_STAGE_BUFFERS);
    wgpu::Limits {
        // How wgpu splits Metal's 128 textures a stage.
        max_sampled_textures_per_shader_stage: limits.max_sampled_textures_per_shader_stage.min(96),
        max_storage_textures_per_shader_stage: limits.max_storage_textures_per_shader_stage.min(32),
        max_samplers_per_shader_stage: limits.max_samplers_per_shader_stage.min(16),
        max_storage_buffers_per_shader_stage: within(limits.max_storage_buffers_per_shader_stage),
        max_uniform_buffers_per_shader_stage: within(limits.max_uniform_buffers_per_shader_stage),
        max_acceleration_structures_per_shader_stage: within(
            limits.max_acceleration_structures_per_shader_stage,
        ),
        max_buffers_and_acceleration_structures_per_shader_stage: within(
            limits.max_buffers_and_acceleration_structures_per_shader_stage,
        ),
        ..limits
    }
}

#[derive(Debug, Clone)]
pub struct RendererConfig {
    pub width: u32,
    pub height: u32,
    /// The output's format. The graph writes display-linear colour: for SDR
    /// output give an `*Srgb` format (it encodes on write, and so does every
    /// pass drawn after post-processing); a plain UNORM target stores the
    /// linear values, two stops dark in the mid-tones when shown as sRGB. For
    /// an HDR display give [`HDR_TARGET`](helio_pass_postprocess::HDR_TARGET),
    /// which a [`DisplayEncoder`](helio_pass_postprocess::DisplayEncoder) turns
    /// into the surface's values.
    pub surface_format: wgpu::TextureFormat,
    /// Colour the default graphs' `Background` pass writes into `pre_aa` before any geometry.
    ///
    /// Defaults to opaque black, matching the retired hard-coded clear. Alpha is preserved by the
    /// FXAA, fog-composite and post-process passes, so `[0.0; 4]` leaves the scene background
    /// transparent for a compositor (GPUI's `paint_surface` blends the dma-buf with alpha).
    pub background_color: [f32; 4],
    pub debug_mode: u32,
    pub render_scale: f32,
    pub perf_overlay_mode: PerfOverlayMode,
    /// Enable the screen-space reflection pass. Default `false`.
    ///
    /// SSR traces the Hi-Z buffer per pixel and is one of the most expensive
    /// passes in the graph, particularly on Metal. `DeferredLightPass` binds a
    /// 1×1 black fallback when the pass is absent, so disabling it costs only
    /// the reflection contribution.
    pub enable_ssr: bool,
    /// Settings of the features the renderer runs, one value per feature's
    /// settings type (`helio_pass_ssr::SsrSettings`, …). The
    /// renderer knows none of them; graph builds hand them to the features'
    /// nodes. Edit with `config.features.edit::<FooSettings>()`.
    pub features: helio_feature_api::FeatureSettings,
    /// Enable the planar reflection pass. Default `false`.
    ///
    /// Planar reflections re-render the scene mirrored across each reflection
    /// plane, so cost scales with scene complexity times plane count. As with
    /// SSR, `DeferredLightPass` falls back to a 1×1 black texture.
    pub enable_planar_reflections: bool,
    /// How many captures a frame may render (`helio_core::view`): how deep
    /// they nest and how many render in all (the host's `capture_depth` and
    /// `max_captures`). Past it a requester shows its fallback (a reflection
    /// its sky).
    pub views: helio_core::ViewBudget,
    /// Enable environment-cubemap indirect specular. Default `true`.
    ///
    /// This is the *base* reflection layer in deferred lighting — SSR and planar
    /// reflections only composite on top of it, so gating those two does not
    /// remove reflections from the image; this flag does.
    ///
    /// Defaults ON because turning it off is not a mild change: metals have no
    /// diffuse term at all (`kD = (1 - F)(1 - metallic)` is zero at
    /// `metallic = 1`), so the cubemap is their *only* light source and they go
    /// pure black without it. It is also a poor performance lever — one cubemap
    /// sample per pixel, versus SSR's per-pixel Hi-Z trace.
    pub enable_environment_reflections: bool,

    /// The temporal upscaling preset; `None` (default) does not resolve
    /// temporally. It decides [`Self::render_scale`]: set both through
    /// [`with_tsr_quality`](Self::with_tsr_quality).
    pub tsr_quality: Option<helio_settings::upscale::TsrQuality>,

    /// How finely cameras with motion blur sample it (the host's
    /// `motion_blur_quality`). Default 16 taps.
    pub motion_blur: helio_pass_postprocess::MotionBlurQuality,

    pub render_mode: RenderMode,
    /// Enable the experimental multiview render-graph path. This is a low-level
    /// graph setting and does not discover or start OpenXR. For application
    /// level automatic XR startup with desktop fallback, use
    /// [`HelioGraphicsConfig::vr_support`](crate::HelioGraphicsConfig::vr_support)
    /// before creating the scene GPU mirror and renderer. Default `false`.
    pub enable_xr: bool,
    /// Allow hardware ray queries when the device supports them. Default `true`.
    ///
    /// Setting this to `false` forces the no-ray-query tier on hardware that
    /// supports ray queries (for testing or hosts that opt out): graph builds
    /// treat hardware ray queries as unavailable and [`required_wgpu_features_with`]
    /// omits `EXPERIMENTAL_RAY_QUERY` when requesting a device.
    pub hardware_ray_queries: bool,
}

impl RendererConfig {
    /// The render scale without temporal super resolution unless the host
    /// chooses one.
    pub const DEFAULT_RENDER_SCALE: f32 = 0.75;

    pub fn new(width: u32, height: u32, surface_format: wgpu::TextureFormat) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
            surface_format,
            background_color: [0.0, 0.0, 0.0, 1.0],
            debug_mode: 0,
            render_scale: Self::DEFAULT_RENDER_SCALE,
            perf_overlay_mode: PerfOverlayMode::Disabled,
            enable_ssr: false,
            features: helio_feature_api::FeatureSettings::new(),
            enable_planar_reflections: false,
            views: helio_core::ViewBudget::default(),
            enable_environment_reflections: true,
            tsr_quality: None,
            motion_blur: Default::default(),
            render_mode: RenderMode::Deferred,
            enable_xr: false,
            hardware_ray_queries: true,
        }
    }

    /// Adds (or replaces) a feature's setting in [`Self::features`]: what a
    /// feature's nodes read (a terrain to draw, a post effect's WGSL, …).
    pub fn with_feature<T: std::any::Any + Send + Sync>(mut self, setting: T) -> Self {
        self.features.insert(setting);
        self
    }

    /// Set the default graphs' scene clear colour. Use alpha 0 for a transparent background.
    pub fn with_background_color(mut self, color: [f32; 4]) -> Self {
        self.background_color = color;
        self
    }

    /// Enable/disable environment-cubemap indirect specular.
    pub fn with_environment_reflections(mut self, enabled: bool) -> Self {
        self.enable_environment_reflections = enabled;
        self
    }

    /// Enable/disable the screen-space reflection pass.
    pub fn with_ssr(mut self, enabled: bool) -> Self {
        self.enable_ssr = enabled;
        self
    }

    /// Enable/disable the planar reflection pass.
    pub fn with_planar_reflections(mut self, enabled: bool) -> Self {
        self.enable_planar_reflections = enabled;
        self
    }

    pub fn with_render_scale(mut self, scale: f32) -> Self {
        self.render_scale = scale.clamp(0.25, 1.0);
        self
    }

    pub fn with_perf_overlay_mode(mut self, mode: PerfOverlayMode) -> Self {
        self.perf_overlay_mode = mode;
        self
    }

    /// Enable/disable hardware ray queries for graph builds and device creation.
    pub fn with_hardware_ray_queries(mut self, enabled: bool) -> Self {
        self.hardware_ray_queries = enabled;
        self
    }

    pub fn with_render_mode(mut self, mode: RenderMode) -> Self {
        self.render_mode = mode;
        self
    }

    /// Enable Temporal Super-Resolution with the given quality preset.
    ///
    /// This sets [`tsr_quality`](Self::tsr_quality) and automatically adjusts
    /// [`render_scale`](Self::render_scale) to the preset's recommended value.
    ///
    /// The graph's anti-aliasing is then the frame's upscaler
    /// (`helio_frame_api::upscale`) in place of FXAA.
    ///
    /// ## Example
    /// ```rust,ignore
    /// let config = RendererConfig::new(1920, 1080, surface_format)
    ///     .with_tsr_quality(TsrQuality::Quality);
    /// ```
    pub fn with_tsr_quality(mut self, quality: helio_settings::upscale::TsrQuality) -> Self {
        self.render_scale = quality.render_scale();
        self.tsr_quality = Some(quality);
        self
    }

    /// Disable Temporal Super-Resolution, reverting to the TAA-only upscale path.
    pub fn without_tsr(mut self) -> Self {
        self.tsr_quality = None;
        self
    }

    pub fn internal_width(&self) -> u32 {
        (((self.width as f32) * self.render_scale).ceil() as u32).max(1)
    }

    pub fn internal_height(&self) -> u32 {
        (((self.height as f32) * self.render_scale).ceil() as u32).max(1)
    }

    /// The graph's resolutions: rendered at the internal size, presented at
    /// `width` x `height`.
    pub fn render_size(&self) -> helio_core::RenderSize {
        helio_core::RenderSize::new(
            [self.internal_width(), self.internal_height()],
            [self.width, self.height],
        )
    }
}
