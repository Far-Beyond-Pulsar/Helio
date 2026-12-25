//! The scene as rays see it: the frame's top-level acceleration structure
//! and the buffers that follow its instance order.
//!
//! Whatever builds the TLAS (a meshes plugin's ray-tracing projection)
//! publishes it as the [`SCENE_RAYS`] payload before a frame; the renderer
//! hands the TLAS to that frame's passes (`RenderEnvironment::tlas`) and each
//! buffer into the column of its contract, then drops the payload: a frame
//! nobody published for has no TLAS rather than a stale one. Readers trace
//! the TLAS (ray-traced shadows, reflections, GI) and bind the buffers they
//! know by contract; [`RAY_TRANSMISSION`] is the frame's, every instance's
//! thin-sheet transmission. The rows a kind keys by instance for its own
//! readers (the meshes' instance rows and proxy pool) are its api's.
//!
//! The TLAS holds triangles only. What traces every kind of geometry (a
//! voxel terrain is no BLAS) is a ray stream ([`stream`]): the kinds'
//! tracers answer a consumer's batch of rays, the meshes' by querying this
//! TLAS. What samples every kind of light at a batch of points is
//! [`light_samples`]: the lights' kinds' samplers answer it, and a consumer
//! traces the samples' shadow rays as an occlusion stream. What a surface
//! receives for indirect purposes is lit once, in the frame's
//! [`radiance_cache`], and read there by every ray that needs a lit hit.
//!
//! The common design builds the ray-traced scene from the scene's primitives
//! inside the renderer, which then knows every primitive type. Here the
//! renderer knows none:
//! the builder is the kind's, the TLAS is the frame's, so a second kind of
//! traced content joins the same TLAS without a renderer setter.

pub mod exact;
pub mod light_samples;
pub mod radiance_cache;
pub mod stream;

use helio_core::graph::ports::{Buffer, Contract, Layout};

/// The frame's TLAS and the buffers that follow it, for one frame.
pub const SCENE_RAYS: helio_core::PayloadContract<SceneRays> =
    helio_core::PayloadContract::new("scene_rays");

/// Every TLAS instance's thin-sheet transmission. Storage
/// starts with a `[u32; 4]` header: flags, row count, zero, zero. Flag bit 0
/// means BLAS triangle opacity matches the rows (zero RGB opaque, all other
/// rows non-opaque); with flags 0 the shader overrides BLAS opacity. Rows
/// are `[f32; 4]`: finite linear RGB in [0, 1], then zero padding. Opaque
/// instances use RGB zero. Absent: every hit is opaque.
pub const RAY_TRANSMISSION: Contract<Buffer> = Contract::buffer(
    "ray_transmission",
    Layout {
        id: "helio.ray_transmission",
        // The header and one row: the smallest binding the shader accepts.
        stride: 32,
    },
);

/// Marker opting a shader into [`RAY_TRANSMISSION_SNIPPET`].
pub const RAY_TRANSMISSION_MARKER: &str = "//!use frame_ray_transmission";
/// [`RAY_TRANSMISSION`]'s WGSL: `RayTransmissionData`, the header flag
/// `RAY_TRANSMISSION_OPACITY_MATCHES`, `ray_transmission_count()` and
/// `ray_transmission_of(instance)`, for a shader binding the buffer as
/// `ray_transmission`.
pub const RAY_TRANSMISSION_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(RAY_TRANSMISSION_MARKER, "shaders/ray_transmission.wgsl");

/// One frame's ray-traced scene ([`SCENE_RAYS`]).
#[derive(Clone)]
pub struct SceneRays {
    /// The frame's TLAS ([`helio_core::acceleration::TlasManager::shared`]).
    pub tlas: std::sync::Arc<wgpu::Tlas>,
    /// Buffers indexed by the TLAS's instance order (or addressed by its
    /// geometry), each published under its contract for the frame:
    /// [`RAY_TRANSMISSION`], and whatever a kind's readers take by its own
    /// contracts.
    pub buffers: Vec<(Contract<Buffer>, wgpu::Buffer)>,
}

impl SceneRays {
    pub fn new(tlas: impl Into<std::sync::Arc<wgpu::Tlas>>) -> Self {
        Self {
            tlas: tlas.into(),
            buffers: Vec::new(),
        }
    }

    /// Publishes `buffer` for `contract` beside the TLAS.
    pub fn with(mut self, contract: Contract<Buffer>, buffer: wgpu::Buffer) -> Self {
        self.buffers.push((contract, buffer));
        self
    }

    /// The buffer published for `contract`.
    pub fn buffer(&self, contract: Contract<Buffer>) -> Option<&wgpu::Buffer> {
        self.buffers
            .iter()
            .find(|(c, _)| c.name == contract.name && c.ty == contract.ty)
            .map(|(_, buffer)| buffer)
    }
}
