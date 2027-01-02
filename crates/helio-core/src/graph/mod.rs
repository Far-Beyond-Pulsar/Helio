mod attachments;
mod barriers;
mod binding;
mod execution;
mod executor;
mod failing;
mod finish;
mod membership;
mod pipeline_cache;
pub mod ports;
mod resource;
mod resource_lifetime;
mod scheduling;
mod slots;
mod stepping;
mod swap;
mod transient_pool;
#[cfg(not(target_arch = "wasm32"))]
mod work_queue;

pub use crate::context::DescriptorContext;
pub use attachments::{
    attachment_format, resolve_attachment_view, AttachmentSlot, ColorAttachmentIntent,
    DepthAttachmentIntent,
};
pub use binding::{host, HostColumn};
pub use execution::{PassState, RunState};
pub use executor::{
    DebugBufferInfo, DebugPassInfo, DebugResourceInfo, FinishSegment, FrameDebugData,
    GraphTimelineData, GraphTimelinePass, RenderGraph,
};
pub use finish::{EncoderFinisher, FinishedCommands};
pub(crate) use membership::SceneRows;
pub use membership::{
    DisplayPixels, MemberGate, MemberGroup, RenderSize, SceneContent, SharedGate,
};
pub use pipeline_cache::{
    driver_cache_file, DriverCacheHold, PipelineFormatCache, PipelineFormatKey,
};
pub(crate) use pipeline_cache::{driver_cache_for_device, DriverCacheRecord};
pub use resource::{GraphTexture, GraphTexturePool, ResSize, TextureDescriptor};
pub(crate) use slots::lease;
pub use slots::{Demands, PassIo, PassRead, PortReads, StandalonePorts};
pub use swap::{
    align_pass_sequences, plan_selective_swap, type_in_crate, type_name_of, PassIdentity, SwapPlan,
    SwapPolicy,
};
pub use transient_pool::{
    LeasedBuffer, TransientBufferDesc, TransientBufferPool, TransientTexture, TransientTextureDesc,
    IDLE_FRAMES, LEASE_USAGE, TEXTURE_IDLE_FRAMES,
};
