//! The render graph's pass trait.
//!
//! [`RenderPass`] is one GPU step: its name, the resources it reads and
//! writes, an optional `prepare` for per-frame uploads, `execute`, and the
//! hooks the graph calls around them (scene membership, resizes, views,
//! frame inputs). The graph holds passes as `Box<dyn RenderPass>`; a feature
//! (`helio-feature-api`) adds them through the nodes it registers.
//!
//! # Example: Implementing a Custom Pass
//!
//! ```rust,no_run
//! use helio_core::{RenderPass, PassContext, PrepareContext, Result};
//!
//! pub struct MyCustomPass {
//!     pipeline: wgpu::RenderPipeline,
//!     uniform_buffer: wgpu::Buffer,
//! }
//!
//! impl RenderPass for MyCustomPass {
//!     fn name(&self) -> &'static str {
//!         "MyCustomPass"
//!     }
//!
//!     fn render_pass_descriptor<'a>(
//!         &'a self,
//!         _: &'a wgpu::TextureView,
//!         _: &'a wgpu::TextureView,
//!         _: &'a helio_core::ResourceRegistry<'a>,
//!     ) -> Option<wgpu::RenderPassDescriptor<'a>> {
//!         None
//!     }
//!
//!     fn prepare(&mut self, ctx: &PrepareContext) -> Result<()> {
//!         // Upload per-frame uniforms (runs on CPU before GPU submission)
//!         let uniforms = MyUniforms {
//!             time: ctx.frame_num as f32,
//!         };
//!         ctx.queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
//!         Ok(())
//!     }
//!
//!     fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
//!         // Record GPU commands (profiling is automatic)
//!         let color_attachments = [Some(wgpu::RenderPassColorAttachment {
//!                 view: ctx.target,
//!                 resolve_target: None,
//!                 depth_slice: None,
//!                 ops: wgpu::Operations {
//!                     load: wgpu::LoadOp::Load,
//!                     store: wgpu::StoreOp::Store,
//!                 },
//!             })];
//!         let descriptor = wgpu::RenderPassDescriptor {
//!             label: Some("MyCustomPass"),
//!             color_attachments: &color_attachments,
//!             depth_stencil_attachment: None,
//!             timestamp_writes: None,
//!             occlusion_query_set: None,
//!             multiview_mask: None,
//!         };
//!         let mut pass = ctx.begin_render_pass(&descriptor);
//!
//!         pass.set_pipeline(&self.pipeline);
//!         // Scene buffers are read by contract from ctx.scene_buffers.
//!         pass.draw(0..3, 0..1);
//!
//!         Ok(())
//!     }
//! }
//! # #[repr(C)]
//! # #[derive(Copy, Clone)]
//! # struct MyUniforms { time: f32 }
//! # unsafe impl bytemuck::Pod for MyUniforms {}
//! # unsafe impl bytemuck::Zeroable for MyUniforms {}
//! ```

// ── Platform-conditional Send + Sync bounds ────────────────────────────────
// On native targets, wgpu types are Send + Sync, so RenderPass requires them.
// On wasm32, wgpu's internal dyn-context types are not Send + Sync (WASM is
// single-threaded), so we relax the bounds via blanket no-op traits.

/// Blanket bound: `Send` on native, nothing on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSend: Send {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Send> MaybeSend for T {}

#[cfg(target_arch = "wasm32")]
pub trait MaybeSend {}
#[cfg(target_arch = "wasm32")]
impl<T> MaybeSend for T {}

/// Blanket bound: `Sync` on native, nothing on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSync: Sync {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Sync> MaybeSync for T {}

#[cfg(target_arch = "wasm32")]
pub trait MaybeSync {}
#[cfg(target_arch = "wasm32")]
impl<T> MaybeSync for T {}

use crate::graph::{BindingOverrideBuilder, ResourceBuilder};
use crate::shader::ReflectedShader;
use crate::{PassContext, PrepareContext, RenderFrameInputs, ResourceRegistry, Result};

/// Describes a debug visualisation mode that a render pass provides.
///
/// Passes return a static slice of these from [`RenderPass::debug_views`] so
/// the renderer can enumerate all available debug modes at runtime.
#[derive(Debug, Clone, Copy)]
pub struct DebugViewDescriptor {
    pub name: &'static str,
    pub debug_mode: u32,
    pub description: &'static str,
}

/// A color scale displayed by the editor for a debug view.
///
/// Colors and labels are evenly spaced along the scale, which lets render
/// passes describe a legend without depending on editor UI types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DebugViewLegend {
    pub title: &'static str,
    pub unit: &'static str,
    pub stops: &'static [DebugViewLegendStop],
}

/// One labeled color stop in a [`DebugViewLegend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DebugViewLegendStop {
    pub label: &'static str,
    pub color: [u8; 3],
}

/// Supertrait that provides safe `Any`-based downcasting for render passes.
///
/// Blanket-implemented for every `T: 'static`, so no concrete pass needs to
/// write `fn as_any` / `fn as_any_mut` — the compiler generates the correct
/// body automatically and it can never be written incorrectly.
///
/// `RenderGraph::find_pass` / `find_pass_mut` use this to downcast a
/// `Box<dyn RenderPass>` back to a concrete pass type in O(1).
pub trait AsAny: std::any::Any {
    /// Returns `self` as a `&dyn Any` so `downcast_ref` can be called.
    fn as_any(&self) -> &dyn std::any::Any;
    /// Returns `self` as a `&mut dyn Any` so `downcast_mut` can be called.
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

/// Blanket implementation — every concrete type gets this for free.
impl<T: std::any::Any> AsAny for T {
    #[inline]
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    #[inline]
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Core trait for all rendering passes.
///
/// `RenderPass` is the fundamental building block of helio-core. Each pass is a self-contained
/// stage in the rendering pipeline (e.g., shadow mapping, GBuffer, deferred lighting, post-process).
///
/// # Contract
///
/// Implementations must:
/// - Be **thread-safe** (`Send + Sync`) so independent graph layers can record
///   on worker threads without pass-local races
/// - Return a **unique name** for profiling and debugging
/// - **Record GPU commands** in `execute()` without blocking the CPU
/// - **Upload uniforms** in `prepare()` if needed (optional)
/// - Treat declared `reads()`/`writes()` (including `declare_resources()`)
///   as the complete ordering contract: an independent pass may be recorded
///   before, after, or concurrently with this pass, so `execute()` must not
///   rely on incidental ordering or hidden mutable global state
///
/// # Lifecycle
///
/// For each frame, the `RenderGraph` calls methods in this order:
///
/// 1. `declare_resources()` (once at graph construction)
/// 2. `prepare()` (per-frame, CPU-side uniform uploads)
/// 3. `execute()` (per-frame, record GPU commands)
///
/// # Performance
///
/// - **O(1) CPU time**: `execute()` should only record commands, not iterate large datasets
/// - **Zero allocations**: Reuse pre-allocated buffers and bind groups
/// - **Zero clones**: Borrow scene resources via `PassContext::scene`
///
/// # Profiling
///
/// Profiling is **automatic**:
/// - CPU scope: `RenderGraph` creates a scope for each pass using `name()`
/// - GPU timestamps: `PassContext::begin_render_pass()` injects timestamp queries
///
/// # Examples
///
/// ## Minimal Pass (No Prepare)
///
/// ```rust,no_run
/// use helio_core::{RenderPass, PassContext, Result};
///
/// struct SimplePass {
///     pipeline: wgpu::RenderPipeline,
/// }
///
/// impl RenderPass for SimplePass {
///     fn name(&self) -> &'static str {
///         "SimplePass"
///     }
///
///     fn render_pass_descriptor<'a>(
///         &'a self,
///         _: &'a wgpu::TextureView,
///         _: &'a wgpu::TextureView,
///         _: &'a helio_core::ResourceRegistry<'a>,
///     ) -> Option<wgpu::RenderPassDescriptor<'a>> {
///         None
///     }
///
///     fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
///         let color_attachments = [Some(wgpu::RenderPassColorAttachment {
///                 view: ctx.target,
///                 resolve_target: None,
///                 depth_slice: None,
///                 ops: wgpu::Operations {
///                     load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
///                     store: wgpu::StoreOp::Store,
///                 },
///             })];
///         let descriptor = wgpu::RenderPassDescriptor {
///             label: Some("SimplePass"),
///             color_attachments: &color_attachments,
///             depth_stencil_attachment: None,
///             timestamp_writes: None,
///             occlusion_query_set: None,
///             multiview_mask: None,
///         };
///         let mut pass = ctx.begin_render_pass(&descriptor);
///
///         pass.set_pipeline(&self.pipeline);
///         pass.draw(0..3, 0..1);
///
///         Ok(())
///     }
/// }
/// ```
///
/// ## Pass with Prepare (Uniform Upload)
///
/// ```rust,no_run
/// use helio_core::{RenderPass, PassContext, PrepareContext, Result};
///
/// struct PassWithUniforms {
///     pipeline: wgpu::RenderPipeline,
///     uniform_buffer: wgpu::Buffer,
///     bind_group: wgpu::BindGroup,
/// }
///
/// impl RenderPass for PassWithUniforms {
///     fn name(&self) -> &'static str {
///         "PassWithUniforms"
///     }
///
///     fn render_pass_descriptor<'a>(
///         &'a self,
///         _: &'a wgpu::TextureView,
///         _: &'a wgpu::TextureView,
///         _: &'a helio_core::ResourceRegistry<'a>,
///     ) -> Option<wgpu::RenderPassDescriptor<'a>> {
///         None
///     }
///
///     fn prepare(&mut self, ctx: &PrepareContext) -> Result<()> {
///         // Upload per-frame data (called before execute)
///         let uniforms = MyUniforms {
///             view_proj: [[0.0; 4]; 4], // Compute from camera
///         };
///         ctx.queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
///         Ok(())
///     }
///
///     fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
///         let color_attachments = [Some(wgpu::RenderPassColorAttachment {
///                 view: ctx.target,
///                 resolve_target: None,
///                 depth_slice: None,
///                 ops: wgpu::Operations {
///                     load: wgpu::LoadOp::Load,
///                     store: wgpu::StoreOp::Store,
///                 },
///             })];
///         let descriptor = wgpu::RenderPassDescriptor {
///             label: Some("PassWithUniforms"),
///             color_attachments: &color_attachments,
///             depth_stencil_attachment: None,
///             timestamp_writes: None,
///             occlusion_query_set: None,
///             multiview_mask: None,
///         };
///         let mut pass = ctx.begin_render_pass(&descriptor);
///
///         pass.set_pipeline(&self.pipeline);
///         pass.set_bind_group(0, &self.bind_group, &[]);
///         pass.draw(0..3, 0..1);
///
///         Ok(())
///     }
/// }
/// # #[repr(C)]
/// # #[derive(Copy, Clone)]
/// # struct MyUniforms { view_proj: [[f32; 4]; 4] }
/// # unsafe impl bytemuck::Pod for MyUniforms {}
/// # unsafe impl bytemuck::Zeroable for MyUniforms {}
/// ```
///
/// # Implementation Notes
///
/// - **Pass State**: Store pipelines, bind groups, and uniform buffers as fields
/// - **Resource Access**: Use `ctx.scene` to borrow GPU buffers (zero-copy)
/// - **Error Handling**: Return `Result<()>` for GPU errors (e.g., shader compilation)
/// - **Profiling**: Use `ctx.begin_render_pass()` instead of `ctx.encoder.begin_render_pass()`
///   to get automatic GPU timestamp injection
pub trait RenderPass: AsAny + MaybeSend + MaybeSync {
    /// Returns a unique name for this pass.
    ///
    /// Used for profiling labels and debugging. Should be a human-readable identifier
    /// (e.g., "ShadowPass", "GBuffer", "DeferredLighting").
    ///
    /// # Performance
    ///
    /// - **O(1)**: Returns a static string (no allocations)
    fn name(&self) -> &'static str;

    /// The Rust type path of this pass, e.g. `helio_pass_fxaa::FxaaPass`.
    ///
    /// The default body is instantiated per implementing type, so it reports
    /// the concrete type even when called through `dyn RenderPass`; do not
    /// override it. Shader hot reload uses the leading path segment (the
    /// defining crate) to find the passes that own an edited shader.
    fn type_name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }

    /// Move pass-owned persistent data from the same pass in a replaced graph.
    /// Called on the replacement before its first frame, on the same device.
    /// Opt-in implementations must check source/configuration compatibility and
    /// must not retain bindings to the old graph's pooled resources. Return true
    /// when state moved; the graph then calls `on_resize` for the new dimensions.
    fn inherit_persistent_state(&mut self, _previous: &mut dyn RenderPass) -> bool {
        false
    }

    /// Starts building, off the frame, what this pass builds when a frame
    /// first asks for it (`compile::Variants`) and `drawing`, the same pass of
    /// the graph this one's is about to replace, draws with now. The graph is
    /// installed once [`Self::prewarmed`], so content does not leave the frame
    /// while its pipelines compile.
    fn prewarm(&mut self, _device: &wgpu::Device, _drawing: &dyn RenderPass) {}

    /// Whether what [`Self::prewarm`] started is built, waiting for it with
    /// `wait`; why, if it does not build.
    fn prewarmed(&self, _wait: bool) -> std::result::Result<bool, String> {
        Ok(true)
    }

    /// Whether this pass needs a current scene acceleration structure.
    fn requires_ray_tracing(&self) -> bool {
        false
    }

    /// Whether this pass consumes a deliberately jittered camera projection.
    ///
    /// Temporal reconstruction passes opt in so the renderer can keep FXAA and
    /// other non-temporal graphs pixel-stable by default.
    fn requires_camera_jitter(&self) -> bool {
        false
    }

    /// Resources this pass reads. Checked at graph construction time.
    /// Override to declare dependencies on prior-pass outputs.
    /// Return graph resource name strings (for example, `"color_output"`).
    fn reads(&self) -> &'static [&'static str] {
        &[]
    }

    /// Resources this pass writes/publishes. Checked at graph construction time.
    /// Override to declare outputs for downstream passes.
    fn writes(&self) -> &'static [&'static str] {
        &[]
    }

    /// SceneDB GPU buffers (by registry key, e.g. `"scene_lights"`) this pass
    /// reads from `ctx.scene_buffers` / `PrepareContext::scene_buffers`.
    ///
    /// Purely descriptive: the graph does not schedule on it. Tools build from
    /// it, such as the render graph editor, which gives a pass an input pin for
    /// each key. List every key the pass fetches with `BufferKey::of`, so the
    /// graph shows what a pass consumes.
    fn scene_buffers(&self) -> &'static [&'static str] {
        &[]
    }

    /// Called whenever the host application toggles game/editor mode (see
    /// `helio::Renderer::set_editor_mode`), once per frame for every pass in
    /// the graph. Default no-op — override for passes whose output should
    /// differ between the two (e.g. an editor-only debug indicator that must
    /// stay invisible in game mode). Called every frame rather than only on
    /// the transition so a pass rebuilt mid-session (e.g. by a resize-
    /// triggered graph rebuild) still picks up the current mode instead of
    /// resetting to its own default.
    fn set_editor_mode(&mut self, _enabled: bool) {}

    /// Receives generic host-provided projection inputs for the current frame.
    ///
    /// The graph broadcasts these inputs without knowing which pass consumes
    /// them. A pass that owns the corresponding GPU state may copy or stage
    /// the values for its next `prepare()` call.
    fn set_frame_inputs(&mut self, _inputs: &RenderFrameInputs<'_>) {}

    /// Receives the pass's own GPU time as last measured (milliseconds), for
    /// a pass whose output shows its cost (a cost debug view). Returns
    /// whether that output changes. See [`RenderGraph::feed_measured_gpu_times`].
    ///
    /// [`RenderGraph::feed_measured_gpu_times`]: crate::RenderGraph::feed_measured_gpu_times
    fn set_measured_gpu_ms(&mut self, _milliseconds: f32) -> bool {
        false
    }

    /// Executes the pass by recording GPU commands.
    ///
    /// This is the main entry point for recording work. Implementations should:
    /// 1. Record into `ctx.active_render_pass_ptr()` when they return a render-pass descriptor,
    ///    or begin their own render/compute pass for the fallback path.
    /// 2. Set pipelines, bind groups, and issue draw/dispatch calls.
    /// 3. Access scene resources via `ctx.scene` (zero-copy).
    ///
    /// # Parameters
    ///
    /// - `ctx`: Zero-copy context with scene resources and profiler
    ///
    /// # Performance
    ///
    /// - **O(1) CPU time**: Only record commands, don't iterate large datasets on CPU
    /// - **Zero allocations**: Reuse pre-allocated buffers
    /// - **Zero clones**: Borrow `ctx.scene` resources by reference
    ///
    /// # Profiling
    ///
    /// - CPU scope is automatically created by `RenderGraph` using `name()`
    /// - GPU timestamps are injected by `ctx.begin_render_pass()`
    ///
    /// # Errors
    ///
    /// Returns `Err` if GPU command recording fails (rare).
    fn execute(&mut self, ctx: &mut PassContext) -> Result<()>;

    /// Whether the pass renders secondary views this frame
    /// ([`Self::render_views`]). Asked after `prepare`; when it is `true`
    /// the graph calls `render_views`, then the pass's `execute`, and
    /// submits what was recorded before a view only when one renders. See
    /// [`crate::view`].
    fn renders_views(&self) -> bool {
        false
    }

    /// Renders the pass's secondary views ([`crate::ViewContext::render_view`]):
    /// a capture before the pass samples it, a portal's destination into the
    /// G-buffer.
    fn render_views(&mut self, _views: &mut crate::ViewContext<'_>) -> Result<()> {
        Ok(())
    }

    /// Whether the pass may still ask for the view it requested under `key`
    /// ([`crate::ViewRequest::key`]). The graph keeps a view's graph, with its
    /// targets and history, across the frames the pass skips it, and frees it
    /// once this is `false` or the pass is not a member of the frame. A pass
    /// whose keys come and go (one per capture placed in the scene) answers
    /// for the ones it still has.
    fn retains_view(&self, _key: u64) -> bool {
        true
    }

    /// Publishes outputs into the shared pass-resource view for later passes.
    ///
    /// Passes should expose only stable resource contracts here (e.g. GBuffer,
    /// shadow atlas, SSAO, pre-AA) rather than pass-specific implementation types.
    fn publish<'a>(&self, _frame: &mut crate::ResourceRegistry<'a>) {}

    /// Publishes pass-owned resources that consumers need before the first
    /// pass executes in a frame. This is intentionally separate from
    /// [`publish`](Self::publish), which publishes outputs after execution.
    ///
    /// The graph owns the lifetime bridge for resources borrowed from pass
    /// state, just as it does for ordinary `publish` calls. `camera` is this
    /// frame's camera, for inputs derived from where the view is.
    fn publish_frame_inputs<'a>(
        &self,
        _camera: &crate::GpuCameraUniforms,
        _frame: &mut ResourceRegistry<'a>,
    ) {
    }

    /// Declares optional resources this pass will read this frame, before any
    /// pass of the frame executes (see [`crate::FrameDemands`]). Producers of
    /// optional outputs check [`crate::is_demanded`] and skip work nobody
    /// asked for. `ctx.registry` holds only the frame inputs at this point.
    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, _demands: &mut crate::FrameDemands) {
    }

    /// Whether `execute` writes every pixel of `ctx.target` without reading
    /// what was there, and no earlier pass in the graph reads the target.
    ///
    /// When any pass in a graph returns `true`, the host does not clear the
    /// target before the frame: that full-resolution clear would be
    /// overwritten before anything could observe it. Default `false`.
    fn initializes_target(&self) -> bool {
        false
    }

    /// Whether this pass produces the frame's image in `ctx.target` (the
    /// presented output): the final resolve, anti-aliasing or tone-mapping
    /// pass, not an overlay drawn over what is already there.
    ///
    /// The target is not a named graph resource, so a pass's `execute` writing
    /// it is invisible to `reads()`/`writes()`. Declaring it lets routing
    /// validation (see [`crate::graph::check_routing`]) tell a graph whose
    /// output no pass produces, which presents black, from a healthy one.
    /// Default `false`.
    fn writes_target(&self) -> bool {
        false
    }

    /// Publishes a declared [`ResourceBuilder::write_group`] bundle into this
    /// pass's own compound `ResourceRegistry` field.
    ///
    /// The executor calls this once per `write_group` this pass declared,
    /// resolved to concrete views in declaration order — both once during
    /// [`RenderGraph::lock`](crate::graph::RenderGraph::lock)'s attachment
    /// probe, and once per real frame, in both cases *before* this pass's own
    /// `render_pass_descriptor_with_pool`/`execute` runs (mirroring where a
    /// pass's own bundle has always become available to it). This is
    /// deliberately a separate, earlier hook than [`publish`](Self::publish)
    /// (which runs after `execute`, once the pass has produced its output):
    /// a pass whose own `render_pass_descriptor` reads back its own bundle to
    /// build its attachments (as `GBufferPass` does) needs it populated
    /// beforehand, not after.
    ///
    /// The core resolves `write_group` declarations generically — it has no
    /// notion of what a given group's views mean, only the owning pass does.
    /// This is how that pass turns them into a named, stable contract (e.g.
    /// `ResourceRegistry::gbuffer`) for downstream readers, without the core
    /// ever pattern-matching the group's name. `views` matches the
    /// declaration order of the `write_group` call's `members` array.
    ///
    /// Default no-op — override only if you declared `write_group`.
    ///
    /// Deliberately `&self` rather than `&'a self` (unlike
    /// [`publish`](Self::publish)): `views` and `frame` borrow from the
    /// executor's resolved textures, not from this pass's own fields, so
    /// tying the pass borrow's lifetime to `'a` would force it to outlive
    /// `frame` — which conflicts with `execute(&mut self, ..)` running later
    /// in the same frame.
    fn publish_group<'a>(
        &self,
        _group_name: &'static str,
        _views: &[&'a wgpu::TextureView],
        _frame: &mut crate::ResourceRegistry<'a>,
    ) {
    }

    /// Build a reusable render bundle for passes that require no per-frame CPU work.
    ///
    /// If the pass can record all GPU draw commands in advance, return `Some(bundle)`.
    /// The graph will skip `prepare()` / `execute()` at runtime and replay the bundle
    /// inside the pass's render pass descriptor.
    ///
    /// The default implementation returns `None`, which means the pass will execute
    /// dynamically every frame.
    fn build_gpu_render_bundle(
        &mut self,
        _device: &wgpu::Device,
        _resources: &crate::ResourceRegistry<'_>,
    ) -> Option<wgpu::RenderBundle> {
        None
    }

    /// Declares the render pass this pass needs. The default, `None`, is a
    /// compute-only pass's. Returning `Some(descriptor)` is the preferred
    /// graphics path: the executor owns the render-pass lifetime and can apply
    /// subpass chaining, store-op patching, and tile-memory fusion.
    ///
    /// Return `None` for compute-only passes and for legacy/self-managed graphics
    /// passes that open their own pass through [`PassContext::begin_render_pass`].
    /// The latter remains supported but cannot participate in executor-managed
    /// render-pass chaining.
    fn render_pass_descriptor<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        _resources: &'a crate::ResourceRegistry<'a>,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    /// Executor-aware descriptor hook. Implementations that construct
    /// temporary attachment slices should retain them in `storage` rather
    /// than leaking them to obtain a `'static` lifetime.
    fn render_pass_descriptor_with_storage<'a>(
        &'a self,
        target: &'a wgpu::TextureView,
        depth: &'a wgpu::TextureView,
        resources: &'a crate::ResourceRegistry<'a>,
        storage: &'a mut crate::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let _ = storage;
        self.render_pass_descriptor(target, depth, resources)
    }

    /// Dynamic-rendering variant of [`render_pass_descriptor`](Self::render_pass_descriptor),
    /// additionally given the executor's texture registry (`pool`) so the
    /// descriptor can resolve arbitrary [`AttachmentSlot::Named`](crate::graph::AttachmentSlot::Named)
    /// resources — not just the fixed set of fields `ResourceRegistry` routes by
    /// name — before `begin_render_pass` is called.
    ///
    /// The executor calls this instead of `render_pass_descriptor` at every
    /// call site. The default forwards straight to `render_pass_descriptor`
    /// and ignores `pool`, so every existing pass keeps compiling and
    /// behaving identically without touching a single line — this method
    /// only needs overriding by a pass that wants pool-backed symbolic
    /// attachment resolution (see [`crate::graph::ColorAttachmentIntent`] /
    /// [`crate::graph::DepthAttachmentIntent`] for a convenience builder).
    /// Overriding this and leaving `render_pass_descriptor` at its required
    /// implementation (return `None` there) is the intended pattern.
    fn render_pass_descriptor_with_pool<'a>(
        &'a self,
        target: &'a wgpu::TextureView,
        depth: &'a wgpu::TextureView,
        resources: &'a crate::ResourceRegistry<'a>,
        pool: &'a crate::graph::GraphTexturePool,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let _ = pool;
        self.render_pass_descriptor(target, depth, resources)
    }

    /// Pool-aware variant of [`render_pass_descriptor_with_storage`](Self::render_pass_descriptor_with_storage).
    ///
    /// The executor only ever calls this method (never `render_pass_
    /// descriptor_with_storage`/`_with_pool` directly), so its default must
    /// chain through BOTH: `_with_storage` first (every pass migrated off
    /// leaking `Box::leak` attachment arrays overrides that one, not this
    /// one or `_with_pool`), falling back to `_with_pool` only for a pass
    /// that still needs pool access without owning any storage-backed
    /// attachment slice. Defaulting straight to `_with_pool` here (as an
    /// earlier version of this chain did) silently orphans every `_with_
    /// storage` override -- the executor would keep constructing a *fresh*
    /// default `None` instead of ever calling the pass's real descriptor.
    fn render_pass_descriptor_with_pool_and_storage<'a>(
        &'a self,
        target: &'a wgpu::TextureView,
        depth: &'a wgpu::TextureView,
        resources: &'a crate::ResourceRegistry<'a>,
        pool: &'a crate::graph::GraphTexturePool,
        storage: &'a mut crate::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let _ = pool;
        self.render_pass_descriptor_with_storage(target, depth, resources, storage)
    }

    /// Returns true if this pass's `execute()` never touches the main render
    /// encoder (`ctx.encoder_ptr` / `ctx.active_render_pass`) — only
    /// `ctx.compute_encoder_ptr` / `ctx.begin_compute_pass()`. Such passes may be
    /// placed inside an active subpass chain without closing the chain's open
    /// render pass, since their GPU work is recorded on a separate encoder that
    /// cannot conflict with it.
    ///
    /// Default `false`. Only opt in after auditing every encoder touch in
    /// `execute()` — a single stray `ctx.encoder_ptr` use while the chain's
    /// render pass is open is a real hazard, not just a missed optimization.
    fn chain_transparent(&self) -> bool {
        false
    }

    /// Optionally prepares per-frame data before GPU execution.
    ///
    /// Called once per frame **before** `execute()`. Use this to upload per-frame uniforms
    /// (e.g., camera matrices, time, light data) to GPU buffers.
    ///
    /// # Parameters
    ///
    /// - `ctx`: Context with device, queue, and frame counter
    ///
    /// # Performance
    ///
    /// - **Minimize uploads**: Only upload changed data (use dirty tracking)
    /// - **Batch writes**: Use `write_buffer()` instead of multiple small uploads
    ///
    /// # Errors
    ///
    /// Returns `Err` if GPU upload fails (rare).
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use helio_core::{RenderPass, PassContext, PrepareContext, Result};
    /// # struct MyPass { uniform_buffer: wgpu::Buffer }
    /// # impl RenderPass for MyPass {
    /// #     fn name(&self) -> &'static str { "MyPass" }
    /// #     fn render_pass_descriptor<'a>(
    /// #         &'a self,
    /// #         _: &'a wgpu::TextureView,
    /// #         _: &'a wgpu::TextureView,
    /// #         _: &'a helio_core::ResourceRegistry<'a>,
    /// #     ) -> Option<wgpu::RenderPassDescriptor<'a>> { None }
    /// #     fn execute(&mut self, _: &mut PassContext) -> Result<()> { Ok(()) }
    /// fn prepare(&mut self, ctx: &PrepareContext) -> Result<()> {
    ///     let uniforms = MyUniforms {
    ///         time: ctx.frame_num as f32,
    ///     };
    ///     ctx.queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    ///     Ok(())
    /// }
    /// # }
    /// # #[repr(C)]
    /// # #[derive(Copy, Clone)]
    /// # struct MyUniforms { time: f32 }
    /// # unsafe impl bytemuck::Pod for MyUniforms {}
    /// # unsafe impl bytemuck::Zeroable for MyUniforms {}
    /// ```
    fn prepare(&mut self, _ctx: &PrepareContext) -> Result<()> {
        Ok(())
    }

    /// Called when the graph's resolutions change (the graph resizes its
    /// textures in place and keeps every pass). `size.internal` is what the
    /// scene renders at, `size.output` what the frame is presented at; a pass
    /// sized at construction uses the one it was built with.
    ///
    /// Override to recreate size-dependent resources (textures, bind groups).
    /// The default is a no-op, so passes that don't need resize handling can ignore it.
    fn on_resize(&mut self, _device: &wgpu::Device, _size: crate::graph::RenderSize) {}

    /// Whether this pass has work in the frame about to be recorded.
    ///
    /// The graph asks every pass once per frame, before anything runs. A pass
    /// that answers `false` leaves the schedule: it is not prepared, executed
    /// or given graph textures, and stays in the graph (configuration and
    /// persistent state kept) until it answers `true` again. Passes whose
    /// work depends on scene content (water volumes, decals, portals) or on a
    /// debug mode answer from it, and allocate their content resources only
    /// while they are members. The graph also asks once at lock, with no
    /// scene: content questions answer "none" then.
    ///
    /// Whether the pass needs more frames to finish what it shows (content
    /// streaming in, a request it answers a few frames later): a host that
    /// renders on demand keeps rendering while any pass says so.
    fn needs_frame(&self) -> bool {
        false
    }

    /// How many frames after the last change (the camera, the scene, a
    /// setting) the pass's picture keeps improving: a temporal accumulation's
    /// history, a cache lit a budget a frame. A host that renders on demand
    /// draws at least this many after activity stops, the largest any pass
    /// asks. 0 (the default): a frame's picture is already final.
    fn settling_frames(&self) -> u32 {
        0
    }

    /// One line on the pass's state for a host's diagnostics log, if it
    /// keeps any (residency, timings).
    fn diagnostics(&self) -> Option<String> {
        None
    }

    /// Default: always a member.
    fn is_member(&mut self, _scene: &mut crate::graph::SceneContent<'_>) -> bool {
        true
    }

    /// Called when this pass leaves the frame's schedule (see
    /// [`is_member`](Self::is_member)), after the last frame it ran in.
    /// Release what was allocated for content that is gone; the pass may
    /// join again later.
    fn on_leave(&mut self, _device: &wgpu::Device) {}

    /// Called for every member, in frame order, whenever the graph collects
    /// its declarations (at lock, when members join or leave, and when its
    /// textures are allocated again), before the pass's
    /// [`reads`](Self::reads), [`writes`](Self::writes) and
    /// [`declare_resources`](Self::declare_resources) are asked for.
    /// `written_before(name)`: a member earlier in the frame
    /// [`writes`](Self::writes) the resource. For a resource several passes
    /// add to, each a member by its own content (the reactive mask): the first
    /// one there allocates and clears it, and which that is changes with the
    /// members.
    fn on_schedule(&mut self, _written_before: &dyn Fn(&str) -> bool) {}

    /// Updates the renderer-wide debug visualisation mode.
    ///
    /// Passes that expose [`debug_views`](Self::debug_views) must override this
    /// hook and update the state consumed by their next `prepare`/`execute`.
    /// The default keeps passes without debug visualisations source-compatible.
    fn set_debug_mode(&mut self, _mode: u32) {}

    /// Returns the debug visualisation modes this pass provides.
    ///
    /// The renderer aggregates these from all passes to build a discoverable
    /// list of debug views that can be cycled at runtime.
    fn debug_views(&self) -> &'static [DebugViewDescriptor] {
        &[]
    }

    /// Returns an optional editor color scale for one of this pass's modes.
    ///
    /// Passes can override this to expose a reusable floating legend. Modes
    /// without a scale should keep the default `None`.
    fn debug_view_legend(&self, _debug_mode: u32) -> Option<DebugViewLegend> {
        None
    }

    /// Menu category of one of this pass's [`debug_views`](Self::debug_views)
    /// (for example "Virtual Geometry"); empty for the uncategorised group.
    fn debug_view_category(&self, _debug_mode: u32) -> &'static str {
        ""
    }

    /// Whether this pass writes `debug_mode`'s colours into the G-buffer
    /// albedo, so that lighting shows the albedo as it is. A pass answers for
    /// the modes it paints, whether or not it lists them in
    /// [`debug_views`](Self::debug_views).
    fn debug_view_unlit(&self, _debug_mode: u32) -> bool {
        false
    }

    /// Whether the selected debug mode is one some pass paints into the
    /// G-buffer albedo ([`debug_view_unlit`](Self::debug_view_unlit)); told to
    /// every pass with [`set_debug_mode`](Self::set_debug_mode). Lighting
    /// passes override it.
    fn set_unlit_debug_view(&mut self, _unlit: bool) {}

    /// Declares the inter-pass resources this pass reads and writes.
    ///
    /// The graph uses these declarations to:
    /// - Create and own all inter-pass textures (removing per-pass allocation)
    /// - Route texture views through `ResourceRegistry` automatically
    /// - Alias non-overlapping resources to reduce peak VRAM
    /// - Fuse linear A→B chains into subpasses (zero intermediate storage)
    ///
    /// Override this to declare dependencies:
    ///
    /// ```rust,ignore
    /// fn declare_resources(&self, builder: &mut ResourceBuilder) {
    ///     builder.read("color_output");
    ///     builder.read("depth");
    ///     builder.write_color("pre_aa", wgpu::TextureFormat::Rgba16Float, ResSize::Internal);
    /// }
    /// ```
    ///
    /// The default implementation returns reads/writes from the legacy
    /// `ResourceSlot`-based [`reads`](Self::reads) / [`writes`](Self::writes)
    /// methods for backward compatibility.
    fn declare_resources(&self, _builder: &mut ResourceBuilder) {}

    /// Declares explicit shader-variable to resource-name overrides for
    /// reflected bindings. The default contract is name matching.
    fn declare_bindings(&self, _declare: &mut BindingOverrideBuilder) {}

    /// Opts this pass into executor-owned reflected bind groups. The shader
    /// source must describe the same bind-group interface as the pipeline the
    /// pass uses; existing/manual passes return `None`.
    fn reflected_shader(&self) -> Option<ReflectedShader<'_>> {
        None
    }
}
