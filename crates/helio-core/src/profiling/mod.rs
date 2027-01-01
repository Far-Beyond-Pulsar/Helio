//! Automatic CPU/GPU profiling system.
//!
//! This module provides **zero-instrumentation profiling** for render passes. Profiling is
//! automatic and injected by `RenderGraph` - passes don't need to manually add profiling code.
//!
//! # Design Pattern: Automatic Profiling
//!
//! Helio v3 uses **implicit profiling** via `PassContext`:
//!
//! 1. **CPU profiling**: `RenderGraph` creates scoped guards for each pass
//! 2. **GPU profiling**: `PassContext::begin_render_pass()` injects timestamp queries
//! 3. **Zero overhead**: Profiling is compile-time gated by `profiling` feature flag
//!
//! # Components
//!
//! - [`Profiler`] - Combined CPU/GPU profiler (feature-gated)
//! - [`CpuProfiler`] - Scoped CPU timing with RAII guards
//! - [`GpuProfiler`] - GPU timestamp queries with async readback
//!
//! # Performance
//!
//! - **Zero runtime cost when disabled**: `cfg!(feature = "profiling")` eliminates all profiling code
//! - **Minimal overhead when enabled**: ~0.1ms CPU overhead, ~10ns GPU timestamp writes
//! - **No allocations**: Profiling data is pre-allocated and reused
//!
//! # Feature Flag
//!
//! ```toml
//! [dependencies]
//! helio-core = { version = "0.1", default-features = false }  # Profiling disabled
//! helio-core = { version = "0.1" }                             # Profiling enabled (default)
//! ```
//!
//! # Example: Automatic Profiling
//!
//! Profiling is automatic - passes don't need to add instrumentation:
//!
//! ```rust,no_run
//! use helio_core::{RenderPass, PassContext, Result};
//!
//! struct MyPass {
//!     pipeline: wgpu::RenderPipeline,
//! }
//!
//! impl RenderPass for MyPass {
//!     fn name(&self) -> &'static str {
//!         "MyPass" // Used for profiling labels
//!     }
//!
//!     fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
//!         // CPU scope created automatically by RenderGraph
//!         // GPU timestamps injected automatically by begin_render_pass
//!
//!         let mut pass = ctx.begin_render_pass(&wgpu::RenderPassDescriptor {
//!             label: Some("MyPass"),
//!             // ...
//! #            color_attachments: &[],
//! #            depth_stencil_attachment: None,
//! #            timestamp_writes: None,
//! #            occlusion_query_set: None,
//! #            multiview_mask: None,
//!         });
//!
//!         // GPU commands are automatically profiled
//!         pass.set_pipeline(&self.pipeline);
//!         pass.draw(0..3, 0..1);
//!
//!         Ok(())
//!     }
//! }
//! ```
//!
//! # Profiling Flow
//!
//! ```text
//! RenderGraph::execute()
//! ├── profiler.scope("ShadowPass") (CPU start)
//! │   ├── pass.prepare()
//! │   ├── pass.execute()
//! │   │   ├── ctx.begin_render_pass()
//! │   │   │   ├── encoder.write_timestamp(query_set, start_index) (GPU start)
//! │   │   │   └── encoder.begin_render_pass()
//! │   │   ├── GPU commands
//! │   │   └── encoder.write_timestamp(query_set, end_index) (GPU end)
//! │   └── ScopeGuard::drop() (CPU end)
//! ├── profiler.scope("GBufferPass") (CPU start)
//! │   └── ...
//! └── Results available via Profiler::export_timings()
//! ```
//!
//! # Data Export
//!
//! Profiling data is available via [`Profiler::export_timings()`] for integration
//! with external telemetry or custom debug overlays.

pub(crate) mod boundary;
mod cpu;
mod gpu;

pub use cpu::{CpuProfiler, ScopeGuard};
pub use gpu::{CompletedGpuFrame, GpuProfiler, GpuSpanTicks, GpuTimestamp};

/// Combined CPU/GPU profiler with automatic feature-gating.
///
/// `Profiler` orchestrates both CPU and GPU profiling. It is created by `RenderGraph`
/// and injected into `PassContext` automatically.
///
/// # Feature Gating
///
/// - **Enabled**: When `profiling` feature is active, profiling runs normally
/// - **Disabled**: When `profiling` feature is off, all profiling code is eliminated at compile-time
///
/// # Design Pattern
///
/// The profiler uses **RAII scopes** for CPU profiling and **timestamp queries** for GPU profiling.
/// Both are zero-overhead when disabled via feature flags.
///
/// # Performance
///
/// - **Zero cost when disabled**: `cfg!(feature = "profiling")` eliminates all code
/// - **Minimal cost when enabled**: ~0.1ms CPU overhead, ~10ns per GPU timestamp write
///
/// # Example (Internal - Used by RenderGraph)
///
/// ```rust,no_run
/// use helio_core::Profiler;
///
/// # fn example(device: &wgpu::Device, queue: &wgpu::Queue, mut encoder: &mut wgpu::CommandEncoder) {
/// let mut profiler = Profiler::new(&device, &queue);
///
/// // CPU profiling (RAII scope)
/// {
///     let _scope = profiler.scope("ShadowPass");
///     // ... render code ...
/// } // Scope drops, timing recorded
///
/// // GPU profiling (timestamp queries)
/// profiler.begin_gpu_pass(&mut encoder, "GBufferPass");
/// // ... GPU commands ...
/// profiler.end_gpu_pass(&mut encoder, "GBufferPass");
/// # }
/// ```
pub struct Profiler {
    instance_id: u64,
    cpu: CpuProfiler,
    gpu: GpuProfiler,
    enabled: bool,
    snapshot: RenderTimingSnapshot,
    gpu_frame_ms: Option<f32>,
    /// How long the host wants a frame to take (its output's refresh), when
    /// it says: what a pass streaming work in sizes it against, beside the
    /// measured [`Self::gpu_frame_ms`].
    frame_budget_ms: Option<f32>,
    /// The renderer's named frame statistics, which the graph's command
    /// handles count draws into (`crate::stats`). `None`: a graph run without
    /// a renderer (tests, a secondary view), counting nothing.
    frame_stats: Option<crate::stats::FrameStats>,
}

impl Profiler {
    /// Creates a new profiler.
    ///
    /// # Performance
    ///
    /// - **O(1)**: Initializes CPU profiler and GPU query set
    /// - **Zero cost when disabled**: GPU timing starts on only with the `profiling`
    ///   feature and can be switched at runtime ([`Self::set_enabled`]); while off, the
    ///   query set exists but is never written (minimal memory overhead)
    ///
    /// # Parameters
    ///
    /// - `device`: GPU device for creating query sets
    /// - `queue`: GPU queue (unused currently, reserved for async readback)
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        static NEXT_INSTANCE_ID: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(1);
        Self {
            instance_id: NEXT_INSTANCE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            cpu: CpuProfiler::new(),
            gpu: GpuProfiler::new(device, queue),
            enabled: cfg!(feature = "profiling"),
            snapshot: RenderTimingSnapshot::default(),
            gpu_frame_ms: None,
            frame_budget_ms: None,
            frame_stats: None,
        }
    }

    /// Creates a CPU profiling scope (RAII guard).
    ///
    /// The returned `ScopeGuard` measures CPU time until it is dropped.
    /// Results are recorded to the CPU profiler.
    ///
    /// # Performance
    ///
    /// - **O(1)**: Records start time in `Instant::now()`
    /// - **Zero cost when disabled**: Guard is still created but timing is not recorded
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use helio_core::Profiler;
    /// # fn example(device: &wgpu::Device, queue: &wgpu::Queue) {
    /// # let mut profiler = Profiler::new(&device, &queue);
    /// {
    ///     let _scope = profiler.scope("MyPass");
    ///     // ... CPU work ...
    /// } // ScopeGuard drops, timing recorded
    /// # }
    /// ```
    pub fn scope(&mut self, name: &'static str) -> ScopeGuard<'_> {
        self.cpu.scope(name)
    }

    /// Begins a GPU profiling pass by writing a start timestamp.
    ///
    /// **Note**: This is called internally by `PassContext::begin_render_pass()`.
    /// Passes should not call this directly.
    ///
    /// # Performance
    ///
    /// - **O(1)**: Writes a single timestamp query (~10ns)
    /// - **Zero cost when disabled**: Feature flag eliminates the call
    ///
    /// # Parameters
    ///
    /// - `encoder`: Command encoder to write timestamp into
    /// - `name`: Pass name for debugging
    pub fn begin_gpu_pass(&mut self, encoder: &mut wgpu::CommandEncoder, name: &'static str) {
        if self.enabled {
            self.gpu.begin_pass(
                &mut crate::cmd::CommandRecorder::from_encoder(encoder),
                name,
            );
        }
    }

    /// Ends a GPU profiling pass by writing an end timestamp.
    ///
    /// **Note**: This is called internally by `PassContext` (future - currently TODO).
    /// Passes should not call this directly.
    ///
    /// # Performance
    ///
    /// - **O(1)**: Writes a single timestamp query (~10ns)
    /// - **Zero cost when disabled**: Feature flag eliminates the call
    ///
    /// # Parameters
    ///
    /// - `encoder`: Command encoder to write timestamp into
    /// - `name`: Pass name for debugging
    pub fn end_gpu_pass(&mut self, encoder: &mut wgpu::CommandEncoder, name: &'static str) {
        if self.enabled {
            self.gpu.end_pass(
                &mut crate::cmd::CommandRecorder::from_encoder(encoder),
                name,
            );
        }
    }

    /// [`Self::begin_gpu_pass`] on a pass's command stream.
    pub(crate) fn begin_gpu_pass_cmds(
        &mut self,
        cmds: &mut crate::cmd::CommandRecorder<'_>,
        name: &'static str,
    ) {
        if self.enabled {
            self.gpu.begin_pass(cmds, name);
        }
    }

    /// [`Self::end_gpu_pass`] on a pass's command stream.
    pub(crate) fn end_gpu_pass_cmds(
        &mut self,
        cmds: &mut crate::cmd::CommandRecorder<'_>,
        name: &'static str,
    ) {
        if self.enabled {
            self.gpu.end_pass(cmds, name);
        }
    }

    /// Resolve GPU timestamp queries to buffer (call after submitting command buffer)
    pub fn resolve_gpu_queries(&mut self, encoder: &mut wgpu::CommandEncoder, frame_index: u64) {
        if self.enabled {
            self.gpu.resolve_queries(
                &mut crate::cmd::CommandRecorder::from_encoder(encoder),
                frame_index,
            );
        }
    }

    /// Read back GPU timestamps (blocking, call after frame completion)
    pub fn read_gpu_timestamps_blocking(&mut self, device: &wgpu::Device) -> &[GpuTimestamp] {
        if self.enabled {
            self.gpu.read_timestamps_blocking(device)
        } else {
            &[]
        }
    }

    /// Read back GPU timestamps without blocking the device owner.
    ///
    /// Use this instead of `read_gpu_timestamps_blocking` whenever the wgpu
    /// device is owned externally (e.g., by GPUI).  A single non-blocking
    /// `map_async` is queued and the external owner's event loop delivers the
    /// callback on its own poll cadence; no `device.poll()` is called here.
    /// If the GPU hasn't finished yet, the previous frame's timings are returned
    /// unchanged instead of blocking.
    pub fn read_gpu_timestamps_deferred(&mut self) -> &[GpuTimestamp] {
        if self.enabled {
            self.gpu.read_timestamps_deferred()
        } else {
            &[]
        }
    }

    /// Get CPU timings
    pub fn get_cpu_timings(&self) -> &std::collections::HashMap<&'static str, std::time::Duration> {
        self.cpu.get_timings()
    }

    /// The recently completed frames' GPU scopes with their raw ticks, oldest
    /// first ([`GpuProfiler::completed_frames`]).
    pub fn completed_gpu_frames(&self) -> impl Iterator<Item = &CompletedGpuFrame> {
        self.gpu.completed_frames()
    }

    /// Nanoseconds per GPU timestamp tick.
    pub const fn timestamp_period_ns(&self) -> f32 {
        self.gpu.timestamp_period()
    }

    /// Get last GPU timings (non-blocking)
    pub fn get_gpu_timings(&self) -> &[GpuTimestamp] {
        self.gpu.get_last_timings()
    }

    /// Clear CPU timings for new frame
    pub fn clear_cpu_timings(&mut self) {
        self.cpu.clear();
    }

    /// Merges a CPU sample recorded by a parallel pass worker.
    pub(crate) fn record_external_cpu_timing(
        &mut self,
        name: &'static str,
        duration: std::time::Duration,
    ) {
        self.cpu.record_external(name, duration);
    }

    /// Where this frame's passes write their own times, when scopes cannot.
    pub(crate) fn pass_times(&self) -> Option<&boundary::PassTimes> {
        self.gpu.pass_times().filter(|_| self.enabled)
    }

    pub(crate) const fn gpu_timing_supported(&self) -> bool {
        self.gpu.supported()
    }

    /// Whether GPU timestamps are being written.
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Turn GPU timing on or off at runtime; takes effect from the next pass
    /// recorded. Defaults to on when built with the `profiling` feature.
    ///
    /// Timing no longer changes how the graph executes: a fused pass chain
    /// is timed as one span (labelled with its members' names) instead of
    /// being split apart to time each pass (Helio#298). Turn it off to skip
    /// the timestamp writes and readback entirely.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Updates the reusable host-facing snapshot after a frame has submitted.
    pub fn update_snapshot(
        &mut self,
        cpu_frame_index: u64,
        pass_names: impl Iterator<Item = &'static str>,
    ) {
        self.snapshot.generation = self.snapshot.generation.saturating_add(1);
        self.snapshot.cpu_frame_index = cpu_frame_index;
        self.snapshot.gpu_frame_index = self.gpu.last_completed_frame();
        self.snapshot.gpu_lag_frames = self
            .snapshot
            .gpu_frame_index
            .map(|gpu_frame| cpu_frame_index.saturating_sub(gpu_frame));
        self.snapshot.readback_drops = self.gpu.dropped_readbacks();
        self.snapshot.query_overflows = self.gpu.query_overflows();
        self.snapshot.gpu_availability = if !self.enabled {
            GpuTimingAvailability::Disabled
        } else if !self.gpu.supported() {
            GpuTimingAvailability::Unsupported
        } else if self.snapshot.gpu_frame_index.is_some() {
            GpuTimingAvailability::Available
        } else if self.snapshot.readback_drops != 0 {
            GpuTimingAvailability::Backpressured
        } else {
            GpuTimingAvailability::Pending
        };

        self.snapshot.passes.clear();
        let mut total_cpu_ms = 0.0_f32;
        let mut has_cpu = false;
        let mut total_gpu_ms = 0.0_f32;
        let mut has_gpu = false;
        let gpu_timings = self.gpu.get_last_timings();
        let mut gpu_cursor = 0;
        for name in pass_names {
            // Both CPU and GPU collectors aggregate by label. Repeated graph
            // labels must not export that aggregate multiple times.
            if self.snapshot.passes.iter().any(|pass| pass.name == name) {
                continue;
            }
            let cpu_ms = self.cpu.get_timings().get(name).map(|duration| {
                has_cpu = true;
                let milliseconds = duration.as_secs_f64() as f32 * 1_000.0;
                total_cpu_ms += milliseconds;
                milliseconds
            });
            let gpu_timing = match gpu_timings.get(gpu_cursor) {
                Some(timing) if timing.name == name => {
                    gpu_cursor += 1;
                    Some(timing)
                }
                _ => gpu_timings
                    .iter()
                    .enumerate()
                    .find(|(_, timing)| timing.name == name)
                    .map(|(index, timing)| {
                        gpu_cursor = gpu_cursor.max(index + 1);
                        timing
                    }),
            };
            let gpu_ms = gpu_timing.map(|timing| {
                has_gpu = true;
                let milliseconds = timing.duration_ns as f32 / 1_000_000.0;
                total_gpu_ms += milliseconds;
                milliseconds
            });
            self.snapshot.passes.push(RenderPassTiming {
                name,
                cpu_ms,
                gpu_ms,
            });
        }
        // Preserve GPU scopes that are not graph pass names. These include
        // renderer-owned command buffers and the graph envelope itself; they
        // are essential for explaining queue backpressure and must not vanish
        // from the exported snapshot.
        for timing in gpu_timings {
            if !self
                .snapshot
                .passes
                .iter()
                .any(|pass| pass.name == timing.name)
            {
                self.snapshot.passes.push(RenderPassTiming {
                    name: timing.name,
                    cpu_ms: None,
                    gpu_ms: Some(timing.duration_ns as f32 / 1_000_000.0),
                });
            }
        }
        for name in GRAPH_CPU_SCOPES {
            if let Some(duration) = self.cpu.get_timings().get(name) {
                self.snapshot.passes.push(RenderPassTiming {
                    name,
                    cpu_ms: Some(duration.as_secs_f64() as f32 * 1_000.0),
                    gpu_ms: None,
                });
            }
        }
        self.snapshot.total_cpu_ms = has_cpu.then_some(total_cpu_ms);
        self.gpu_frame_ms = gpu_timings
            .iter()
            .find(|t| t.name == "__graph_frame")
            .map(|t| t.duration_ns as f32 / 1_000_000.0);
        // The two envelopes overlap when the graph submits mid-frame (a view
        // renders): each starts in the first encoder of its stream and ends
        // in the last, around the other. Count the time covered by either,
        // not their sum.
        let graph_gpu_ms = self
            .gpu
            .completed_frames()
            .find(|frame| Some(frame.frame_index) == self.gpu.last_completed_frame())
            .map_or(0.0, |frame| {
                covered_ms(
                    frame
                        .spans
                        .iter()
                        .filter(|span| {
                            span.name == "__graph_compute" || span.name == "__graph_graphics"
                        })
                        .map(|span| (span.begin, span.end)),
                    self.gpu.timestamp_period(),
                )
            });
        if graph_gpu_ms > 0.0 {
            self.gpu_frame_ms = Some(graph_gpu_ms);
        }
        self.snapshot.total_gpu_ms = if graph_gpu_ms > 0.0 {
            Some(graph_gpu_ms)
        } else {
            self.gpu_frame_ms
                .or_else(|| has_gpu.then_some(total_gpu_ms))
        };
    }

    /// Process-local identity of this profiler. Pair it with GPU frame indices
    /// when exporting results: rebuilding a graph restarts its frame counter.
    pub const fn instance_id(&self) -> u64 {
        self.instance_id
    }

    /// Returns the latest snapshot without allocation or synchronization.
    pub const fn timing_snapshot(&self) -> &RenderTimingSnapshot {
        &self.snapshot
    }

    /// Complete compute-plus-graphics GPU span for the latest timing sample.
    /// Excludes CPU work, presentation and host capture readback. `None` means
    /// no completed whole-graph scope is available; the public snapshot's total
    /// may still contain the legacy sum of per-pass compute timings.
    pub const fn gpu_frame_ms(&self) -> Option<f32> {
        self.gpu_frame_ms
    }

    /// How long the host wants a frame to take, in milliseconds (`None`:
    /// unpaced, or it does not say).
    pub const fn frame_budget_ms(&self) -> Option<f32> {
        self.frame_budget_ms
    }

    /// Set the frame budget [`Self::frame_budget_ms`] reports.
    pub fn set_frame_budget_ms(&mut self, budget: Option<f32>) {
        self.frame_budget_ms = budget.filter(|ms| ms.is_finite() && *ms > 0.0);
    }

    /// The frame statistics the graph counts into.
    pub fn frame_stats(&self) -> Option<&crate::stats::FrameStats> {
        self.frame_stats.as_ref()
    }

    /// Count the graph's draws into `stats` (the renderer's).
    pub fn set_frame_stats(&mut self, stats: Option<crate::stats::FrameStats>) {
        self.frame_stats = stats;
    }

    /// Print profiling results to console (blocking - use for debugging only!)
    ///
    /// **Warning**: This blocks the render thread and causes frame hitches.
    /// For production use, use export_pass_timings() instead.
    /// Note: The new DebugOverlayPass replaces the need for console printing.
    #[deprecated(note = "Use the DebugOverlayPass for on-screen display instead")]
    pub fn print_frame_timings(&self) {
        if !self.enabled {
            return;
        }

        println!("\n=== Frame Timings ===");

        // CPU timings
        let mut cpu_timings: Vec<_> = self.cpu.get_timings().iter().collect();
        cpu_timings.sort_by_key(|(name, _)| *name);

        println!("CPU:");
        let mut total_cpu = std::time::Duration::ZERO;
        for (name, duration) in cpu_timings {
            println!("  {:<30} {:>8.2}ms", name, duration.as_secs_f64() * 1000.0);
            total_cpu += *duration;
        }
        println!(
            "  {:<30} {:>8.2}ms",
            "TOTAL CPU",
            total_cpu.as_secs_f64() * 1000.0
        );

        // GPU timings
        if !self.gpu.get_last_timings().is_empty() {
            println!("\nGPU:");
            let mut total_gpu = 0u64;
            for ts in self.gpu.get_last_timings() {
                println!(
                    "  {:<30} {:>8.2}ms",
                    ts.name,
                    ts.duration_ns as f64 / 1_000_000.0
                );
                total_gpu += ts.duration_ns;
            }
            println!(
                "  {:<30} {:>8.2}ms",
                "TOTAL GPU",
                self.gpu_frame_ms
                    .map(f64::from)
                    .unwrap_or(total_gpu as f64 / 1_000_000.0)
            );
        }

        println!("====================\n");
    }

    /// Export profiling data for external telemetry systems.
    ///
    /// Returns (pass_timings, total_cpu_ms, total_gpu_ms) for non-blocking transmission
    /// to external debug overlays or telemetry backends.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use helio_core::RenderGraph;
    /// # use std::sync::Arc;
    /// # fn example(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) {
    /// # let graph = RenderGraph::new(&device, &queue);
    /// let (pass_timings, total_cpu_ms, total_gpu_ms) = graph.profiler().export_timings();
    ///
    /// // Forward to custom telemetry system
    /// // for timing in &pass_timings { ... }
    /// # }
    /// ```
    pub fn export_timings(&self) -> (Vec<PassTiming>, f32, f32) {
        if !self.enabled {
            return (Vec::new(), 0.0, 0.0);
        }

        let mut pass_timings = Vec::new();
        let mut total_cpu_ms = 0.0;
        let mut total_gpu_ms = 0.0;

        // Build GPU timings map for lookup
        let mut gpu_map = std::collections::HashMap::new();
        for ts in self.gpu.get_last_timings() {
            let ms = ts.duration_ns as f64 / 1_000_000.0;
            gpu_map.insert(ts.name, ms as f32);
            total_gpu_ms += ms as f32;
        }

        // Preserve CPU timing order (execution order) and merge with GPU timings
        for (name, duration) in self.cpu.get_timings() {
            let cpu_ms = duration.as_secs_f64() * 1000.0;
            let gpu_ms = gpu_map.get(name).copied().unwrap_or(0.0);

            pass_timings.push(PassTiming {
                name: name.to_string(),
                cpu_ms: cpu_ms as f32,
                gpu_ms,
            });

            if !GRAPH_CPU_SCOPES.contains(name) {
                total_cpu_ms += cpu_ms as f32;
            }
        }

        // Add any GPU-only passes that don't have CPU timings (shouldn't happen in practice)
        for ts in self.gpu.get_last_timings() {
            if !pass_timings.iter().any(|pt| pt.name == ts.name) {
                let ms = ts.duration_ns as f64 / 1_000_000.0;
                pass_timings.push(PassTiming {
                    name: ts.name.to_string(),
                    cpu_ms: 0.0,
                    gpu_ms: ms as f32,
                });
            }
        }

        // Graph envelopes contain the pass scopes. Do not count both in the
        // aggregate exported to Pulsar's overlay/flame-graph consumers.
        (
            pass_timings,
            total_cpu_ms,
            self.gpu_frame_ms.unwrap_or(total_gpu_ms),
        )
    }
}

/// GPU scope around the copies of the writes the graph defers
/// (`FrameUploads::record_deferred`), which run ahead of every pass.
pub const UPLOADS_SCOPE: &str = "__graph_uploads";
/// CPU scope of finishing the graph's encoders, waits for finish threads
/// included.
pub const FINISH_SCOPE: &str = "__graph_finish";
/// CPU scope of handing the graph's command buffers to the queue.
pub const SUBMIT_SCOPE: &str = "__graph_submit";

/// Graph-level CPU scopes: exported by name, and left out of the CPU total,
/// which is the passes'.
const GRAPH_CPU_SCOPES: [&str; 2] = [FINISH_SCOPE, SUBMIT_SCOPE];

/// Pass timing data for export to external debug overlays or telemetry systems.
#[derive(Clone, Debug)]
pub struct PassTiming {
    pub name: String,
    pub cpu_ms: f32,
    pub gpu_ms: f32,
}

/// State of non-blocking GPU timing readback for the current snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuTimingAvailability {
    /// The `profiling` feature is disabled.
    Disabled,
    /// The adapter does not expose the required timestamp-query features.
    Unsupported,
    /// Timestamp data has been submitted but no host-driven poll has completed it yet.
    #[default]
    Pending,
    /// At least one completed GPU frame is available.
    Available,
    /// All bounded readback slots were occupied before the first result completed.
    Backpressured,
}

/// One pass in a host-facing timing snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderPassTiming {
    pub name: &'static str,
    pub cpu_ms: Option<f32>,
    pub gpu_ms: Option<f32>,
}

/// Reusable read-only timing state exposed by `Renderer`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RenderTimingSnapshot {
    /// Monotonic snapshot revision, incremented after every submitted frame.
    pub generation: u64,
    /// Frame whose CPU pass timings are represented.
    pub cpu_frame_index: u64,
    /// Most recent GPU frame whose asynchronous readback completed.
    pub gpu_frame_index: Option<u64>,
    /// Difference between `cpu_frame_index` and `gpu_frame_index`.
    pub gpu_lag_frames: Option<u64>,
    pub gpu_availability: GpuTimingAvailability,
    pub total_cpu_ms: Option<f32>,
    /// Complete graph GPU span when available, otherwise legacy pass sum.
    pub total_gpu_ms: Option<f32>,
    pub readback_drops: u64,
    pub query_overflows: u64,
    pub passes: Vec<RenderPassTiming>,
}

/// Milliseconds covered by any of `spans` (timestamp ticks of `period`
/// nanoseconds): overlapping spans count once.
fn covered_ms(spans: impl Iterator<Item = (u64, u64)>, period: f32) -> f32 {
    let mut spans: smallvec::SmallVec<[(u64, u64); 4]> =
        spans.filter(|(begin, end)| end >= begin).collect();
    spans.sort_unstable();
    let ms = |(begin, end): (u64, u64)| ((end - begin) as f32 * period) as u64 as f32 / 1_000_000.0;
    let mut total = 0.0;
    let mut open: Option<(u64, u64)> = None;
    for (begin, end) in spans {
        match open {
            Some((first, last)) if begin < last => open = Some((first, last.max(end))),
            _ => total += open.replace((begin, end)).map_or(0.0, ms),
        }
    }
    total + open.map_or(0.0, ms)
}

#[cfg(all(test, feature = "profiling"))]
mod tests {
    #[test]
    fn overlapping_graph_envelopes_count_once() {
        let spans = [
            (0, 8_000_000),
            (2_000_000, 10_000_000),
            (12_000_000, 13_000_000),
        ];
        assert_eq!(super::covered_ms(spans.into_iter(), 1.0), 11.0);
    }

    use super::*;

    /// Past the profiler's capacity a scope is left out and counted; the
    /// frame's own scope, opened first and ended last, still has its time.
    #[test]
    fn a_frame_with_more_scopes_than_the_profiler_holds_keeps_its_total() {
        let instance = wgpu::Instance::new(crate::wgpu_instance_descriptor());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: profiler scope capacity");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TIMESTAMP_QUERY
                | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .unwrap();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 1024 * 1024,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut profiler = Profiler::new(&device, &queue);
        let mut encoder = device.create_command_encoder(&Default::default());
        let scopes = wgpu::QUERY_SET_MAX_QUERIES / 2 + 10;
        profiler.begin_gpu_pass(&mut encoder, "__graph_graphics");
        for i in 0..scopes {
            let name = if i + 11 < scopes { "early" } else { "late" };
            profiler.begin_gpu_pass(&mut encoder, name);
            if i % 256 == 0 {
                encoder.clear_buffer(&buffer, 0, None);
            }
            profiler.end_gpu_pass(&mut encoder, name);
        }
        profiler.end_gpu_pass(&mut encoder, "__graph_graphics");
        profiler.resolve_gpu_queries(&mut encoder, 1);
        queue.submit([encoder.finish()]);
        profiler.read_gpu_timestamps_blocking(&device);
        profiler.update_snapshot(2, ["early", "late"].into_iter());
        let snapshot = profiler.timing_snapshot();
        assert_eq!(snapshot.query_overflows, 11);
        let ms = |name: &str| {
            let pass = snapshot.passes.iter().find(|p| p.name == name);
            pass.and_then(|p| p.gpu_ms)
        };
        let (total, early) = (ms("__graph_graphics").unwrap(), ms("early").unwrap());
        assert!(early > 0.0 && total >= early, "{total} ms, {early} ms");
        assert_eq!(ms("late"), None, "a scope left out has no time");
    }

    #[test]
    fn dual_encoder_scopes_and_repeated_labels_export_once() {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(crate::wgpu_instance_descriptor());
            let Ok(adapter) = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                })
                .await
            else {
                eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: profiler dual encoder scopes");
                return;
            };
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    required_features: wgpu::Features::TIMESTAMP_QUERY
                        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
                    required_limits: adapter.limits(),
                    ..Default::default()
                })
                .await
                .unwrap();
            let mut profiler = Profiler::new(&device, &queue);
            let profiler_id = profiler.instance_id();
            assert_ne!(profiler_id, 0);
            let replacement = Profiler::new(&device, &queue);
            assert_ne!(profiler_id, replacement.instance_id());
            let mut graphics = device.create_command_encoder(&Default::default());
            let mut compute = device.create_command_encoder(&Default::default());
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 1024 * 1024,
                usage: wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            profiler.begin_gpu_pass(&mut graphics, "__graph_graphics");
            profiler.begin_gpu_pass(&mut compute, "__graph_compute");
            for _ in 0..2 {
                profiler.begin_gpu_pass(&mut graphics, "compute_on_graphics");
                profiler.begin_gpu_pass(&mut compute, "compute_on_graphics");
                graphics.clear_buffer(&buffer, 0, None);
                profiler.end_gpu_pass(&mut compute, "compute_on_graphics");
                profiler.end_gpu_pass(&mut graphics, "compute_on_graphics");
            }
            profiler.end_gpu_pass(&mut graphics, "__graph_graphics");
            profiler.end_gpu_pass(&mut compute, "__graph_compute");
            profiler.resolve_gpu_queries(&mut graphics, 7);
            queue.submit([compute.finish(), graphics.finish()]);
            profiler.read_gpu_timestamps_blocking(&device);
            profiler.update_snapshot(
                8,
                ["compute_on_graphics", "compute_on_graphics"].into_iter(),
            );
            let snapshot = profiler.timing_snapshot();
            assert_eq!(snapshot.gpu_frame_index, Some(7));
            assert_eq!(snapshot.gpu_lag_frames, Some(1));
            assert_eq!(snapshot.query_overflows, 0);
            assert_eq!(
                snapshot
                    .passes
                    .iter()
                    .filter(|p| p.name == "compute_on_graphics")
                    .count(),
                1
            );
            let span: f32 = snapshot
                .passes
                .iter()
                .filter(|p| p.name.starts_with("__graph_"))
                .map(|p| p.gpu_ms.unwrap())
                .sum();
            let pass = snapshot
                .passes
                .iter()
                .find(|p| p.name == "compute_on_graphics")
                .unwrap();
            assert!(pass.gpu_ms.unwrap() > 0.0);
            assert!(span >= pass.gpu_ms.unwrap());
            assert_eq!(snapshot.total_gpu_ms, Some(span));
            assert_eq!(profiler.gpu_frame_ms(), Some(span));
            assert_eq!(profiler.export_timings().2, span);
            assert_eq!(profiler.instance_id(), profiler_id);
        });
    }
}
