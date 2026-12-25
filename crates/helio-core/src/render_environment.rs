//! Generic per-frame environment parameters shared by many shading passes.
//!
//! Set by the renderer on the [`ENVIRONMENT`] column. Deliberately holds only values that describe the
//! frame in general (clear color, ambient fallback, an optional hardware
//! ray-tracing acceleration structure) — nothing here names a specific pass
//! or scene-object type. A technique-specific environment parameter (for
//! example the GI probes' clipmap) is published as its own resource by the
//! pass crate that owns that technique, not folded in here.

/// Backend material-texture bindings used by passes that sample material rows.
///
/// The material rows themselves are SceneDB component data. This value only
/// describes the backend descriptor bindings needed to sample any referenced
/// textures; it is not a scene container or an ownership model for materials.
#[derive(Clone, Default)]
pub struct RenderEnvironment {
    pub clear_color: [f32; 4],
    pub ambient_color: [f32; 3],
    pub ambient_intensity: f32,
    /// Hardware ray tracing TLAS, if available. None on non-RT hardware or WASM.
    /// Shared: a `wgpu::Tlas` cloned copies its instance list.
    pub tlas: Option<std::sync::Arc<wgpu::Tlas>>,
}

pub const ENVIRONMENT: crate::graph::ports::Contract<
    crate::graph::ports::Value<RenderEnvironment>,
> = crate::graph::ports::Contract::<crate::graph::ports::Value<RenderEnvironment>>::value(
    "render_environment",
    "helio.render_environment",
)
.with_blank();
