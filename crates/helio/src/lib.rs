//! High-level renderer facade over `helio-core`.
//!
//! Persistent render state is owned by the frontend SceneDB and mirrored into
//! generic GPU component buffers. This crate owns backend GPU machinery and
//! transient render products; it does not own a typed scene container.

mod camera;
#[cfg(not(target_arch = "wasm32"))]
mod graphics_context;
mod quark_commands;
mod renderer;
// SceneDB is the sole scene authority; the legacy scene container was removed.

pub use camera::{follow_origin, Camera, WORLD_ORIGIN_CELL};
/// Unified window, WGPU, and optional OpenXR startup (native targets only).
#[cfg(not(target_arch = "wasm32"))]
pub use graphics_context::{
    HelioGraphicsConfig, HelioGraphicsContext, HelioGraphicsMode, HelioXrInput,
};
pub use helio_core::graph::driver_cache_file;
pub use helio_core::stats;
pub use helio_core::wgpu_instance_descriptor;
pub use helio_core::{
    CompletedGpuFrame, DebugViewDescriptor, DebugViewLegend, DebugViewLegendStop, Entity, Error,
    FrameStats, GpuCameraUniforms, GpuSpanTicks, GpuTimingAvailability, Movability, RenderGraph,
    RenderPass, RenderPassTiming, RenderTimingSnapshot, Result, StatSlot, StatsSnapshot,
};
pub use helio_frame_api::lighting::AmbientLight;
pub use helio_pass_postprocess::{
    DisplayEncoder, DisplayEncoding, DisplayOutput, TonemapOperator, HDR_TARGET, SCRGB_WHITE_NITS,
};
pub use helio_settings;
pub use quark_commands::{register_helio_commands, HelioAction, HelioCommandBridge};
pub use renderer::{
    ray_queries_usable, recommended_instance_flags, required_experimental_features,
    required_experimental_features_with, required_wgpu_features, required_wgpu_features_with,
    required_wgpu_limits, usable_adapter_features, with_metal_stage_limits, CoordinateSpace,
    CpuOptions, DebugBatch, DebugCameraUniform, DebugDrawPass, DebugDrawState, DebugOutputPorts,
    DebugScenePorts, DebugVertex, GraphRebuilder, IntoGraph, NamedPipeline, PassBuildContext,
    PassGraphBuilderFn, PerfOverlayMode, PipelineFactory, PipelineFailure, PipelineInfo,
    PipelineStatus, RenderMode, RenderPipelineRegistry, Renderer, RendererBuilder, RendererConfig,
    SceneDbHandle, StereoMirror, TsrQuality, UpscaleOptions, WorldPoint, WorldVertex,
    XrMirrorStats, UNNAMED_PIPELINE,
};
#[cfg(all(feature = "shader-hot-reload", not(target_arch = "wasm32")))]
pub use renderer::{ReloadMode, ShaderReloadStatus};
