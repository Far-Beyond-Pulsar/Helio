//! Context types passed to render passes.
//!
//! This module defines two context types that provide passes with access to GPU resources:
//!
//! - [`PassContext`] - Passed to `RenderPass::execute()` for recording GPU commands
//! - [`PrepareContext`] - Passed to `RenderPass::prepare()` for uploading uniforms
//!
//! # Design Pattern: Zero-Copy Access
//!
//! Contexts provide **borrowed references** to GPU resources, never owned copies.
//! This ensures:
//!
//! - **Zero clones**: All access is by reference (`&wgpu::Buffer`, not `wgpu::Buffer`)
//! - **Zero allocations**: No `Box`, `Arc`, or `Vec` in the hot path
//! - **Zero locks**: No `Arc<Mutex<_>>` or `RwLock<_>` (single-threaded per frame)
//!
//! # Lifecycle
//!
//! For each frame, contexts are created by `RenderGraph`:
//!
//! ```text
//! RenderGraph::execute()
//! ├── scene.flush() (upload dirty data)
//! └── for each pass:
//!     ├── PrepareContext created
//!     ├── pass.prepare(&ctx) (upload uniforms)
//!     ├── PassContext created
//!     └── pass.execute(&mut ctx) (record GPU commands)
//! ```
//!
//! # Performance
//!
//! - **O(1)**: Context creation is constant-time (no allocations)
//! - **Zero-copy**: All fields are references (no clones)
//! - **RAII**: Contexts are scoped to each pass (automatic cleanup)
//!
//! # Example: Using PassContext
//!
//! ```rust,no_run
//! use helio_core::{RenderPass, PassContext, Result};
//!
//! use helio_core::graph::ports::{Access, Contract, Io, Port, PortDecl, Ports, Texture, TextureType};
//! use helio_core::PortReads;
//!
//! const COLOR: Contract<Texture> = Contract::texture(
//!     "color",
//!     TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
//! );
//!
//! struct MyPorts {
//!     color: Port<Texture>,
//! }
//!
//! impl Ports for MyPorts {
//!     fn declare(io: &mut Io) -> Self {
//!         Self { color: io.write("color", COLOR, Access::ColorAttachment) }
//!     }
//! }
//!
//! struct MyPass {
//!     ports: MyPorts,
//!     decls: Vec<PortDecl>,
//!     pipeline: wgpu::RenderPipeline,
//! }
//!
//! impl RenderPass for MyPass {
//!     fn name(&self) -> &'static str {
//!         "MyPass"
//!     }
//!
//!     fn ports(&self) -> &[PortDecl] {
//!         &self.decls
//!     }
//!
//!     fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
//!         let color = ctx.view(self.ports.color);
//!         let color_attachments = [Some(wgpu::RenderPassColorAttachment {
//!             view: &color,
//!             resolve_target: None,
//!             depth_slice: None,
//!             ops: wgpu::Operations {
//!                 load: wgpu::LoadOp::Load,
//!                 store: wgpu::StoreOp::Store,
//!             },
//!         })];
//!         let descriptor = wgpu::RenderPassDescriptor {
//!             label: Some("MyPass"),
//!             color_attachments: &color_attachments,
//!             depth_stencil_attachment: None,
//!             timestamp_writes: None,
//!             occlusion_query_set: None,
//!             multiview_mask: None,
//!         };
//!         let mut pass = ctx.begin_render_pass(&descriptor);
//!         pass.set_pipeline(&self.pipeline);
//!         pass.draw(0..3, 0..1);
//!         Ok(())
//!     }
//! }
//! ```

use crate::cmd::{CommandRecorder, ComputeCmds, RenderCmds};
use crate::graph::ports::{Buffer, Port, Texture, Value};
use crate::graph::{PassIo, PassRead, PortReads};
use crate::profiling::boundary;
use crate::GpuCameraUniforms;
use crate::Profiler;

/// Context passed to `RenderPass::execute()` for recording GPU commands.
///
/// `PassContext` provides zero-copy access to:
/// - **Render targets**: `target` (color) and `depth` (depth/stencil)
/// - **Scene resources**: `scene` (lights, meshes, materials via borrowed buffers)
/// - **Command encoder**: `encoder` (for recording GPU commands)
/// - **Profiler**: Automatic CPU/GPU profiling (injected by `RenderGraph`)
///
/// # Lifetime
///
/// The `'a` lifetime ensures that all borrowed resources outlive the context.
/// This prevents dangling references and ensures zero-copy safety.
///
/// # Design Pattern: Zero-Copy Access
///
/// All fields are **borrowed references** (`&`, not owned types). This ensures:
/// - **Zero clones**: No `Arc::clone()` or `buffer.clone()`
/// - **Zero allocations**: No `Box`, `Vec`, or heap allocations
/// - **Type safety**: Rust's borrow checker enforces exclusive access to `encoder`
///
/// # Profiling
///
/// The `profiler` field is **private** and injected by `RenderGraph`.
/// Profiling is automatic when using `begin_render_pass()` or `begin_compute_pass()`.
///
/// # Example
///
/// ```rust,no_run
/// use helio_core::{RenderPass, PassContext, Result};
///
/// struct MyPass {
///     pipeline: wgpu::RenderPipeline,
/// }
///
/// impl RenderPass for MyPass {
///     fn name(&self) -> &'static str {
///         "MyPass"
///     }
///
///     fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
///         // Access render targets
///         let target = ctx.target;
///
///         // Access frame metadata
///         let frame_num = ctx.frame_num;
///         let (width, height) = (ctx.width, ctx.height);
///
///         // Record GPU commands (automatic profiling)
///         let color_attachments = [Some(wgpu::RenderPassColorAttachment {
///                 view: target,
///                 resolve_target: None,
///                 depth_slice: None,
///                 ops: wgpu::Operations {
///                     load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
///                     store: wgpu::StoreOp::Store,
///                 },
///             })];
///         let descriptor = wgpu::RenderPassDescriptor {
///             label: Some("MyPass"),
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
pub struct PassContext<'a> {
    /// When `true`, the pass declared `chain_transparent()` and MUST NOT touch
    /// the graphics stream or the chain's render pass. In debug builds,
    /// `begin_render_pass()`, `render_cmds()` and `graphics_cmds()` panic.
    #[cfg(debug_assertions)]
    pub(crate) chain_transparent: bool,

    /// The graphics stream's encoder. Passes record into it through
    /// [`Self::graphics_cmds`].
    pub(crate) encoder_ptr: *mut wgpu::CommandEncoder,

    /// Queue for small pass-owned uploads during execute(). Prefer encoding
    /// copies for frame data; this is for sparse control values only.
    pub queue: &'a wgpu::Queue,

    /// The pre-graphics compute stream's encoder. Passes record into it
    /// through [`Self::compute_cmds`].
    pub(crate) compute_encoder_ptr: *mut wgpu::CommandEncoder,

    /// Color render target (main framebuffer or offscreen texture).
    pub target: &'a wgpu::TextureView,

    /// Changes when the scene's buffers report new contents.
    pub scene_signature: u64,

    /// The active camera's GPU-bound uniform buffer -- see
    /// `SceneInput::camera`'s doc for why this is a first-class field rather
    /// than part of `scene_buffers`.
    pub camera: &'a wgpu::Buffer,
    /// CPU-side mirror of the same camera data.
    pub camera_data: &'a GpuCameraUniforms,
    /// Increments whenever the camera's view/projection changes -- passes
    /// that cache camera-dependent GPU state (Hi-Z, SSR, ...) use this to
    /// detect the change cheaply instead of comparing matrices.
    pub camera_generation: u64,

    /// World position of the frame's coordinate origin
    /// (`SceneInput::world_origin`): every frame is camera-relative, frame
    /// coordinates world positions minus this.
    pub world_origin: glam::DVec3,

    /// Profiler (automatic - injected by RenderGraph).
    pub(crate) profiler: &'a mut Profiler,

    /// Current frame number (starts at 0).
    pub frame_num: u64,

    /// Render target width in pixels.
    pub width: u32,

    /// Render target height in pixels.
    pub height: u32,

    /// The size the frame is shown at. [`Self::width`] and [`Self::height`]
    /// are a share of it ([`Self::render_scale`]) that may change from one
    /// frame to the next.
    pub display: [u32; 2],

    /// Device reference for creating bind groups in execute() if needed (rare).
    pub device: &'a wgpu::Device,

    /// The pass's ports over this frame's columns.
    pub ports: PassIo<'a>,

    /// Subpass index within a fused render-pass chain.
    pub subpass_index: u32,

    /// Total number of subpasses in the current chain (0 if standalone).
    /// Passes can use this to know whether they're part of a fusion chain
    /// and how many other passes share their render pass.
    pub subpass_count: u32,

    /// When `false`, Helio does not own the wgpu device.
    pub owns_device: bool,

    /// Graph-owned transient buffer aliasing pool (disjoint stages within a
    /// frame reuse the same physical `wgpu::Buffer`s).
    pub transient_buffers: &'a crate::graph::TransientBufferPool,

    /// Active render pass, or None if not in a render pass.
    /// Set by the executor BEFORE calling execute(). The pass draws into
    /// this instead of calling begin_render_pass().
    pub(crate) active_render_pass: Option<*mut wgpu::RenderPass<'static>>,
    /// Active compute pass, or None if not in a compute pass.
    #[allow(dead_code)]
    pub(crate) active_compute_pass: Option<*mut wgpu::ComputePass<'static>>,

    /// Dynamic-rendering pipeline cache, keyed by runtime attachment
    /// formats (see [`crate::graph::PipelineFormatCache`]). Passes that
    /// bind a format-dependent pipeline should look it up here every frame
    /// via `ctx.pipeline_cache.get_or_create(key, build_pipeline)` rather
    /// than rebuilding — the cache only pays the build cost once per distinct
    /// format combination, not once per frame.
    /// One instance lives on the executor and is threaded into every pass's
    /// context, so a resize/reformat of a named transient is picked up
    /// automatically the next time a pass computes its key via
    /// [`crate::graph::attachment_format`].
    pub pipeline_cache: &'a crate::graph::PipelineFormatCache,

    /// The graph's uploads ([`Self::write_buffer`]).
    pub(crate) uploads: &'a crate::upload::FrameUploads,

    /// What [`Self::submit_after`] was given; `None` inside a render pass the
    /// graph has open, which no other command buffer can come into.
    pub(crate) own_commands: Option<Vec<wgpu::CommandBuffer>>,
}

impl<'a> PassContext<'a> {
    /// The share of the display's resolution this frame renders at: what a
    /// size on screen is converted with ([`crate::DisplayPixels::at`]).
    pub fn render_scale(&self) -> f32 {
        crate::RenderSize::new([self.width, self.height], self.display).scale()
    }

    /// A transient buffer for the column the pass publishes on `port`, held
    /// until its last reader has recorded.
    pub fn lease_buffer(&self, port: Port<Buffer>, label: &'static str, size: u64) -> wgpu::Buffer {
        crate::graph::lease(
            self.transient_buffers,
            self.device,
            self.ports.read(),
            port,
            label,
            size,
        )
    }

    /// A transient texture for the column the pass publishes on `port`, held
    /// until its last reader has recorded.
    pub fn lease_texture(
        &self,
        port: Port<Texture>,
        desc: crate::graph::TransientTextureDesc,
    ) -> crate::graph::TransientTexture {
        let column = self
            .ports
            .read()
            .column(port)
            .expect("a leased port is bound");
        self.transient_buffers
            .lease_texture(self.device, column, desc)
    }

    pub fn publish_view(&mut self, port: Port<Texture>, view: &wgpu::TextureView) {
        self.ports.publish_view(port, view);
    }

    pub fn publish_buffer(&mut self, port: Port<Buffer>, buffer: &wgpu::Buffer) {
        self.ports.publish_buffer(port, buffer);
    }

    pub fn publish_value<T: std::any::Any + Send + Sync>(
        &mut self,
        port: Port<Value<T>>,
        value: T,
    ) {
        self.ports.publish(port, value);
    }

    /// Makes `output` the input's own resource for this frame.
    pub fn forward<K>(&mut self, output: Port<K>, input: Port<K>) {
        self.ports.forward(output, input);
    }

    /// Upload bytes into a GPU buffer, as `Queue::write_buffer` (before the
    /// frame's work): with the frame's other writes, in one upload
    /// (`FrameUploads::defer`).
    pub fn write_buffer(&self, buffer: &wgpu::Buffer, offset: u64, data: &[u8]) {
        self.uploads.defer(buffer, offset, data);
    }

    /// The graph's GPU milliseconds in the last frame measured (a few
    /// frames back), when the profiler times it: a pass streaming work in
    /// can size it to what the frame leaves.
    pub fn last_frame_gpu_ms(&self) -> Option<f32> {
        self.profiler.gpu_frame_ms()
    }

    /// The graph's CPU milliseconds recording the last frame timed.
    pub fn last_frame_cpu_ms(&self) -> Option<f32> {
        self.profiler.timing_snapshot().total_cpu_ms
    }

    /// How long the host wants a frame to take, in milliseconds (its
    /// output's refresh interval): what a pass streaming work in sizes it
    /// against, with [`Self::last_frame_gpu_ms`] and
    /// [`Self::last_frame_cpu_ms`] saying what the frame took. `None` when the
    /// host paces no frames (uncapped, offline) or does not say.
    pub fn frame_budget_ms(&self) -> Option<f32> {
        self.profiler.frame_budget_ms()
    }

    /// The renderer's named frame statistics (`crate::stats`): add the
    /// frame's CPU-known counts here (`add` through a slot kept from build
    /// time). Draws recorded through [`Self::render_cmds`] and the recorders'
    /// render passes are counted already. `None` when the graph runs without
    /// a renderer.
    pub fn stats(&self) -> Option<&crate::stats::FrameStats> {
        self.profiler.frame_stats()
    }

    /// Whether GPU scope timestamps can be recorded on this graph.
    pub fn gpu_scopes_enabled(&self) -> bool {
        self.profiler.is_enabled() && self.profiler.gpu_timing_supported()
    }

    /// Begin a named GPU subscope on a command stream.
    /// It shares the graph's timestamp query set and frame readback.
    /// Call outside an open render/compute pass, paired with `end_gpu_scope`.
    pub fn begin_gpu_scope(&mut self, cmds: &mut CommandRecorder<'_>, name: &'static str) {
        self.profiler.begin_gpu_pass_cmds(cmds, name);
    }

    /// End a GPU subscope on the stream on which it began.
    pub fn end_gpu_scope(&mut self, cmds: &mut CommandRecorder<'_>, name: &'static str) {
        self.profiler.end_gpu_pass_cmds(cmds, name);
    }

    /// The render pass the graph opened for this pass (or its fused chain):
    /// `Some` when the pass returned a render-pass descriptor.
    ///
    /// # Panics (debug builds only)
    ///
    /// Panics if the pass declared `chain_transparent() == true`: recording
    /// into the chain's render pass would corrupt it.
    pub fn render_cmds(&self) -> Option<RenderCmds<'a>> {
        #[cfg(debug_assertions)]
        if self.chain_transparent && self.active_render_pass.is_some() {
            panic!(
                "chain_transparent pass tried to record into the chain's render pass; \
                 chain_transparent passes must only use the compute stream"
            );
        }
        let pass = std::ptr::NonNull::new(self.active_render_pass?)?;
        Some(RenderCmds::from_active(
            pass,
            self.profiler.frame_stats().cloned(),
        ))
    }

    /// The graphics stream, in graph order: copies, clears, queries and
    /// self-managed passes that must see this frame's earlier graphics work.
    ///
    /// # Panics (debug builds only)
    ///
    /// Panics if the pass declared `chain_transparent() == true`.
    pub fn graphics_cmds(&self) -> CommandRecorder<'a> {
        #[cfg(debug_assertions)]
        if self.chain_transparent {
            panic!(
                "chain_transparent pass tried to record on the graphics stream; \
                 chain_transparent passes must only use the compute stream"
            );
        }
        CommandRecorder::from_ptr(
            self.encoder_ptr,
            self.profiler.frame_stats().cloned(),
            self.profiler.pass_times().cloned(),
        )
    }

    /// Submits commands the pass recorded itself: after what the graph and
    /// this pass recorded on the graphics stream, before the next pass's
    /// graphics work. For a library that needs a raw command buffer to itself
    /// and leaves its state unknown to wgpu. Its textures' states are the
    /// pass's to set on [`Self::graphics_cmds`] first.
    ///
    /// # Panics
    ///
    /// In a pass that draws into a render pass of the graph's, or that is
    /// `chain_transparent()` between the passes of an open one.
    pub fn submit_after(&mut self, commands: wgpu::CommandBuffer) {
        self.own_commands
            .as_mut()
            .expect("a pass inside the graph's render pass submits no commands of its own")
            .push(commands);
    }

    /// The pre-graphics compute stream, submitted before all graphics work
    /// regardless of this pass's place in the graph.
    pub fn compute_cmds(&self) -> CommandRecorder<'a> {
        CommandRecorder::from_ptr(
            self.compute_encoder_ptr,
            self.profiler.frame_stats().cloned(),
            self.profiler.pass_times().cloned(),
        )
    }
}

impl<'a> PassContext<'a> {
    /// Begins a self-managed render pass.
    ///
    /// This is the fallback path for a pass whose
    /// [`RenderPass::render_pass_descriptor`](crate::RenderPass::render_pass_descriptor)
    /// returns `None`. Preferred graphics passes return a descriptor and record
    /// into the executor-provided active render pass instead.
    ///
    /// The graph still records the pass-level profiling scope; this helper only
    /// opens the underlying wgpu render pass.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use helio_core::{RenderPass, PassContext, Result};
    /// # struct MyPass;
    /// # impl RenderPass for MyPass {
    /// #     fn name(&self) -> &'static str { "MyPass" }
    /// fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
    ///     let color_attachments = [Some(wgpu::RenderPassColorAttachment {
    ///             view: ctx.target,
    ///             resolve_target: None,
    ///             depth_slice: None,
    ///             ops: wgpu::Operations {
    ///                 load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
    ///                 store: wgpu::StoreOp::Store,
    ///             },
    ///         })];
    ///     let descriptor = wgpu::RenderPassDescriptor {
    ///         label: Some("MyPass"),
    ///         color_attachments: &color_attachments,
    ///         depth_stencil_attachment: None,
    ///         timestamp_writes: None,
    ///         occlusion_query_set: None,
    ///         multiview_mask: None,
    ///     };
    ///     let mut pass = ctx.begin_render_pass(&descriptor);
    ///
    ///     // Record GPU commands
    ///     // pass.set_pipeline(&self.pipeline);
    ///     // pass.draw(0..3, 0..1);
    ///
    ///     Ok(())
    /// }
    /// # }
    /// ```
    pub fn begin_render_pass<'b>(
        &'b mut self,
        desc: &'b wgpu::RenderPassDescriptor<'b>,
    ) -> RenderCmds<'b> {
        #[cfg(debug_assertions)]
        if self.chain_transparent {
            panic!(
                "chain_transparent pass called begin_render_pass(); \
                 chain_transparent passes must only use the compute encoder \
                 (ctx.begin_compute_pass / ctx.compute_encoder_ptr)"
            );
        }
        // SAFETY: the encoder lives until `execute()` returns.
        RenderCmds::from_wgpu(boundary::begin_render_pass(
            self.profiler.pass_times(),
            unsafe { &mut *self.encoder_ptr },
            desc,
        ))
    }

    /// Begins a compute pass on the separate, pre-graphics command stream.
    /// This stream is submitted before all graphics in the serial executor,
    /// regardless of this pass's position in the graph. Use
    /// [`Self::begin_graphics_compute_pass`] when reading current-frame render
    /// attachments (lighting, depth, GBuffer, or postprocessing).
    ///
    /// This is a wrapper around `encoder.begin_compute_pass()` that automatically
    /// injects GPU timestamp queries for profiling. **Always use this instead of
    /// calling `encoder.begin_compute_pass()` directly, choosing the stream that
    /// matches the dependencies.**
    ///
    /// # Profiling
    ///
    /// - GPU timestamps are written at the start and end of the pass
    /// - Results are available for external telemetry systems
    /// - Zero overhead when `profiling` feature is disabled
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use helio_core::{RenderPass, PassContext, Result};
    /// # struct MyComputePass { pipeline: wgpu::ComputePipeline }
    /// # impl RenderPass for MyComputePass {
    /// #     fn name(&self) -> &'static str { "MyComputePass" }
    /// fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
    ///     let mut pass = ctx.begin_compute_pass(&wgpu::ComputePassDescriptor {
    ///         label: Some("MyComputePass"),
    ///         timestamp_writes: None,
    ///     });
    ///
    ///     pass.set_pipeline(&self.pipeline);
    ///     pass.dispatch_workgroups(256, 1, 1);
    ///
    ///     Ok(())
    /// }
    /// # }
    /// ```
    pub fn begin_compute_pass<'b>(
        &'b mut self,
        desc: &'b wgpu::ComputePassDescriptor<'b>,
    ) -> ComputeCmds<'b> {
        // Uses the separate compute encoder so compute work never conflicts with
        // an active render pass on the render encoder (migrated path).
        ComputeCmds::from_wgpu(boundary::begin_compute_pass(
            self.profiler.pass_times(),
            unsafe { &mut *self.compute_encoder_ptr },
            desc,
        ))
    }

    /// Records compute in graph order on the graphics command stream.
    /// The caller must have no render-pass descriptor and must not opt into
    /// `chain_transparent`. The executor includes this work in pass timings.
    pub fn begin_graphics_compute_pass<'b>(
        &'b mut self,
        desc: &'b wgpu::ComputePassDescriptor<'b>,
    ) -> ComputeCmds<'b> {
        assert!(
            self.active_render_pass.is_none(),
            "graphics-stream compute cannot run inside a render pass"
        );
        #[cfg(debug_assertions)]
        assert!(
            !self.chain_transparent,
            "chain-transparent passes cannot use graphics-stream compute"
        );
        ComputeCmds::from_wgpu(boundary::begin_compute_pass(
            self.profiler.pass_times(),
            unsafe { &mut *self.encoder_ptr },
            desc,
        ))
    }
}

/// Context passed to `RenderPass::prepare()` for uploading per-frame uniforms.
///
/// `PrepareContext` provides access to:
/// - **Device**: For creating buffers/textures (if needed)
/// - **Queue**: For uploading data to GPU (`write_buffer()`, `write_texture()`)
/// - **Frame counter**: For time-based effects
///
/// # Lifecycle
///
/// `prepare()` is called **before** `execute()` for each pass. Use it to upload
/// per-frame data (e.g., camera matrices, time, light counts) to GPU buffers.
///
/// ```text
/// for each pass:
///     prepare(&ctx)  <- Upload uniforms (CPU -> GPU)
///     execute(&ctx)  <- Record GPU commands
/// ```
///
/// # Performance
///
/// - **Minimize uploads**: Only upload changed data (use dirty tracking)
/// - **Batch writes**: Use `write_buffer()` instead of many small uploads
/// - **Pre-allocate**: Create buffers once in pass constructor, not in `prepare()`
///
/// # Example
///
/// ```rust,no_run
/// use helio_core::{RenderPass, PassContext, PrepareContext, Result};
///
/// struct MyPass {
///     pipeline: wgpu::RenderPipeline,
///     uniform_buffer: wgpu::Buffer,
/// }
///
/// impl RenderPass for MyPass {
///     fn name(&self) -> &'static str {
///         "MyPass"
///     }
///
///     fn prepare(&mut self, ctx: &PrepareContext) -> Result<()> {
///         // Upload per-frame uniforms
///         let uniforms = MyUniforms {
///             time: ctx.frame_num as f32,
///             resolution: [1920, 1080],
///         };
///         ctx.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
///         Ok(())
///     }
///
///     fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
///         // Use uploaded uniforms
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
///             label: Some("MyPass"),
///             color_attachments: &color_attachments,
///             depth_stencil_attachment: None,
///             timestamp_writes: None,
///             occlusion_query_set: None,
///             multiview_mask: None,
///         };
///         let mut pass = ctx.begin_render_pass(&descriptor);
///
///         pass.set_pipeline(&self.pipeline);
///         // pass.set_bind_group(0, &self.bind_group, &[]);
///         pass.draw(0..3, 0..1);
///
///         Ok(())
///     }
/// }
/// # #[repr(C)]
/// # #[derive(Copy, Clone)]
/// # struct MyUniforms { time: f32, resolution: [u32; 2] }
/// # unsafe impl bytemuck::Pod for MyUniforms {}
/// # unsafe impl bytemuck::Zeroable for MyUniforms {}
/// ```
pub struct PrepareContext<'a> {
    /// GPU device for creating buffers/textures (if needed).
    ///
    /// **Note**: Avoid creating resources in `prepare()` - create them once in
    /// the pass constructor for better performance.
    pub device: &'a wgpu::Device,

    /// Command queue for uploading data to GPU.
    ///
    /// Use `write_buffer()` to upload uniform data, or `write_texture()` for images.
    pub queue: &'a wgpu::Queue,

    /// Current frame number (starts at 0).
    ///
    /// Useful for time-based effects (e.g., animations, TAA jitter).
    pub frame_num: u64,

    /// The active camera -- see `PassContext::camera`'s doc.
    pub camera: &'a wgpu::Buffer,
    /// CPU-side mirror of the same camera data.
    pub camera_data: &'a GpuCameraUniforms,
    /// See `PassContext::camera_generation`'s doc.
    pub camera_generation: u64,

    /// Changes when the scene's buffers report new contents.
    pub scene_signature: u64,

    /// The pass's ports: what exists before the frame's passes run (host,
    /// scene and offered columns, and last frame's).
    pub ports: PassRead<'a>,

    /// True if the render target was resized this frame.
    pub resize: bool,

    /// Render target width.
    pub width: u32,

    /// Render target height.
    pub height: u32,

    /// The size the frame is shown at. [`Self::width`] and [`Self::height`]
    /// are a share of it ([`Self::render_scale`]) that may change from one
    /// frame to the next.
    pub display: [u32; 2],

    /// Elapsed time since the previous frame, in seconds.
    ///
    /// Set by `RenderGraph::set_delta_time()` before each `execute()` call.
    /// The high-level `Renderer` updates this automatically.  Direct
    /// `RenderGraph` users should call `graph.set_delta_time(dt)` at the top
    /// of their render loop.
    ///
    /// Passes that need frame-rate-independent motion (water simulation,
    /// particle systems, material time-animations) should read this rather
    /// than hard-coding `0.016`.  Returns `0.0` if the host has not yet
    /// called `set_delta_time()`.
    pub delta_time: f32,

    /// The frame clock animation reads, in seconds: material graph `time`
    /// nodes, foliage wind, particle simulation (Pulsar-Native#1109).
    ///
    /// Host-driven: it advances by [`Self::time_delta`] each frame, which
    /// the host sets (`Renderer::set_frame_clock_delta`) from its own clock
    /// (wall time in an editor viewport, the game clock while playing, so it
    /// follows pause and time dilation, or nothing at all to freeze it).
    /// Unlike [`Self::delta_time`], which temporal filters need even while
    /// the scene is frozen, it stops when the host's clock stops. Set by
    /// `RenderGraph::set_frame_clock()`.
    pub time: f32,

    /// How far [`Self::time`] advanced since the previous frame (0 while the
    /// host's clock is paused or frozen).
    pub time_delta: f32,

    /// World position of the frame's coordinate origin
    /// (`SceneInput::world_origin`). Every frame is camera-relative: frame
    /// coordinates are world positions minus this, in double precision.
    pub world_origin: glam::DVec3,

    /// When `false`, Helio does not own the wgpu device: the host shares it
    /// (and submits to it every frame), so passes must not `device.poll` it.
    /// wgpu maintains the device on every `Queue::submit`, which already
    /// delivers map callbacks.
    pub owns_device: bool,

    /// The graph's uploads ([`Self::write_buffer`]); none outside a graph
    /// (writes then go to the queue).
    pub uploads: Option<&'a crate::upload::FrameUploads>,
}

impl<'a> PrepareContext<'a> {
    /// The share of the display's resolution this frame renders at: what a
    /// size on screen is converted with ([`crate::DisplayPixels::at`]).
    pub fn render_scale(&self) -> f32 {
        crate::RenderSize::new([self.width, self.height], self.display).scale()
    }

    /// Upload bytes into a GPU buffer, as `Queue::write_buffer` (before the
    /// frame's work): with the frame's other writes, in one upload
    /// (`FrameUploads::defer`).
    pub fn write_buffer(&self, buffer: &wgpu::Buffer, offset: u64, data: &[u8]) {
        match self.uploads {
            Some(uploads) => uploads.defer(buffer, offset, data),
            None => crate::upload::write_buffer(self.queue, buffer, offset, data),
        }
    }

    /// Upload bytes into a GPU texture while participating in Helio's debug upload accounting.
    pub fn write_texture(
        &self,
        texture: wgpu::TexelCopyTextureInfo<'_>,
        data: &[u8],
        data_layout: wgpu::TexelCopyBufferLayout,
        size: wgpu::Extent3d,
    ) {
        crate::upload::write_texture(self.queue, texture, data, data_layout, size);
    }
}

impl PortReads for PassContext<'_> {
    fn reads(&self) -> PassRead<'_> {
        self.ports.read()
    }
}

impl PortReads for PrepareContext<'_> {
    fn reads(&self) -> PassRead<'_> {
        self.ports
    }
}

/// What [`RenderPass::render_pass_descriptor`](crate::RenderPass::render_pass_descriptor)
/// reads: the frame's target and the pass's ports.
pub struct DescriptorContext<'a> {
    pub target: &'a wgpu::TextureView,
    pub ports: PassRead<'a>,
}

impl PortReads for DescriptorContext<'_> {
    fn reads(&self) -> PassRead<'_> {
        self.ports
    }
}
