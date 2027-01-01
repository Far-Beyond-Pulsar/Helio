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

use crate::graph::ports::PortDecl;
use crate::graph::{Demands, DescriptorContext, PassIo, PassRead};
use crate::{PassContext, PrepareContext, RenderFrameInputs, Result};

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
/// The graph uses it to match the passes of a rebuilt graph with the old
/// one's. No host finds a pass by its type: it reads what a pass offers
/// (`RenderGraph::offered`).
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
/// - Treat the declared [`ports()`](RenderPass::ports) as the complete
///   ordering contract: an independent pass may be recorded
///   before, after, or concurrently with this pass, so `execute()` must not
///   rely on incidental ordering or hidden mutable global state
///
/// # Lifecycle
///
/// For each frame, the `RenderGraph` calls methods in this order:
///
/// 1. `ports()` (once at graph construction)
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

    /// The pass's ports, in the order its [`Ports::declare`](crate::graph::ports::Ports)
    /// made them: a handle is an index into this list. The pass's pins, what
    /// it reads and writes and what the graph allocates for it all come from
    /// here and from nowhere else.
    fn ports(&self) -> &[PortDecl] {
        &[]
    }

    /// Publishes the values declared with [`Io::offer`](crate::graph::ports::Io::offer),
    /// once per built graph: the control and stats handles hosts, tests and
    /// other passes hold.
    fn offer(&self, _ports: &mut PassIo<'_>) {}

    /// Publishes the outputs the pass owns, after it executed. Called every
    /// frame the pass runs; an output not published reads as not produced.
    fn publish(&self, _ports: &mut PassIo<'_>) {}

    /// Asks, before any pass prepares, for outputs of other passes this one
    /// will use only when they are made: the producer sees them with
    /// [`PortReads::demanded`](crate::PortReads::demanded).
    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, _demands: &mut Demands<'_>) {}

    /// A bundle built once per built graph, from the columns that exist then.
    fn build_gpu_render_bundle(
        &mut self,
        _device: &wgpu::Device,
        _ports: PassRead<'_>,
    ) -> Option<wgpu::RenderBundle> {
        None
    }

    /// The raster pass this pass draws in, when the graph begins it for the
    /// pass (and may chain it with its neighbours).
    fn render_pass_descriptor<'a>(
        &'a self,
        _ctx: &DescriptorContext<'a>,
        _storage: &'a mut crate::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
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
    /// streaming in, a request it answers a few frames later, a change it
    /// measures as still going on, such as eye adaptation): a host that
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

    /// The same for a still capture ([`crate::RenderFrameInputs::still`]):
    /// the frames it draws before the one it keeps. A pass that reaches its
    /// final picture at once in a still asks for fewer than
    /// [`settling_frames`](Self::settling_frames). Default: the same.
    fn capture_settling_frames(&self) -> u32 {
        self.settling_frames()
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

    /// Whether this pass would draw nothing in this frame. Asked only of the
    /// passes whose drawing brings others in
    /// ([`MemberGroup`](crate::graph::MemberGroup)): one that answers `true`
    /// is not a member of the frame, and does not bring them in. A pass that
    /// holds something for its content lets it go here, as its `prepare`
    /// would have. Default: it may draw.
    fn draws_nothing(&mut self, _scene: &mut crate::graph::SceneContent<'_>) -> bool {
        false
    }

    /// Called when this pass leaves the frame's schedule (see
    /// [`is_member`](Self::is_member)), after the last frame it ran in.
    /// Release what was allocated for content that is gone; the pass may
    /// join again later.
    fn on_leave(&mut self, _device: &wgpu::Device) {}

    /// Told at every reschedule which of the pass's ports are produced by a
    /// scheduled pass before this one (by port index).
    fn on_schedule(&mut self, _written_before: &dyn Fn(usize) -> bool) {}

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
}
