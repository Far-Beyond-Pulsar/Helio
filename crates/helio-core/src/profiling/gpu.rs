//! GPU profiling with timestamp queries.
//!
//! This module provides automatic GPU profiling using **timestamp queries**. Timestamps are
//! written at the start and end of each pass, then read back asynchronously to measure GPU time.
//!
//! # Design Pattern: Timestamp Queries
//!
//! GPU profiling uses **wgpu timestamp queries**:
//!
//! 1. Create a query set with N timestamps (e.g., 256 for 128 passes)
//! 2. Write timestamp at pass start (`encoder.write_timestamp(query_set, start_index)`)
//! 3. Write timestamp at pass end (`encoder.write_timestamp(query_set, end_index)`)
//! 4. Read back timestamps asynchronously (future: async buffer mapping)
//! 5. Calculate delta to get GPU time
//!
//! # Performance
//!
//! - **O(1)**: Writing a timestamp is ~10ns (single GPU command)
//! - **Zero allocations**: Query set is pre-allocated
//! - **Zero cost when disabled**: Feature flag eliminates all queries
//!
//! # Async Readback (Future)
//!
//! Timestamp readback is asynchronous to avoid GPU stalls:
//!
//! ```text
//! Frame N:
//!   Write timestamps -> Submit to GPU
//! Frame N+1:
//!   Map buffer -> Read timestamps -> Record timings
//! ```
//!
//! # Example
//!
//! ```rust,no_run
//! # use helio_core::profiling::GpuProfiler;
//! # fn example(device: &wgpu::Device, queue: &wgpu::Queue, mut encoder: &mut wgpu::CommandEncoder) {
//! let mut profiler = GpuProfiler::new(&device, &queue);
//!
//! // Write start timestamp
//! profiler.begin_pass(&mut helio_core::CommandRecorder::from_encoder(&mut encoder), "ShadowPass");
//!
//! // GPU commands...
//!
//! // Write end timestamp
//! profiler.end_pass(&mut helio_core::CommandRecorder::from_encoder(&mut encoder), "ShadowPass");
//! # }
//! ```

/// GPU profiler using timestamp queries.
///
/// `GpuProfiler` measures GPU time by writing timestamps at the start and end of each pass.
/// Timestamps are read back asynchronously to avoid GPU stalls.
///
/// # Design
///
/// The profiler maintains a query set with N timestamps (e.g., 256 for 128 passes).
/// Each pass uses two query slots: one for start, one for end.
///
/// # Performance
///
/// - **O(1)**: Writing a timestamp is ~10ns (single GPU command)
/// - **Zero allocations**: Query set is pre-allocated
/// - **Async readback**: Timestamps read N frames later (no GPU stalls)
///
/// # Example
///
/// ```rust,no_run
/// # use helio_core::profiling::GpuProfiler;
/// # fn example(device: &wgpu::Device, queue: &wgpu::Queue, mut encoder: &mut wgpu::CommandEncoder) {
/// let mut profiler = GpuProfiler::new(&device, &queue);
///
/// profiler.begin_pass(&mut helio_core::CommandRecorder::from_encoder(&mut encoder), "ShadowPass");
/// // GPU commands...
/// profiler.end_pass(&mut helio_core::CommandRecorder::from_encoder(&mut encoder), "ShadowPass");
/// # }
/// ```
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicU8, Ordering},
        Arc,
    },
};

/// Timestamps a frame can take: as many as a query set may hold. A pass takes
/// four: begin and end on both encoders.
const QUERY_CAPACITY: u32 = wgpu::QUERY_SET_MAX_QUERIES;
const READBACK_SLOT_COUNT: usize = 3;
/// Completed frames whose scopes are kept for a host to publish. Several can
/// complete between two of its looks (one poll delivers every finished map).
const COMPLETED_HISTORY: usize = READBACK_SLOT_COUNT * 2;
const MAP_PENDING: u8 = 0;
const MAP_SUCCEEDED: u8 = 1;
const MAP_FAILED: u8 = 2;

type QueryRange = (&'static str, u32, u32);

/// Hands out a frame's timestamp slots. A scope that begins has its end's slot
/// set aside, so running out drops whole scopes and never the end of one that
/// began: the scopes around the whole graph always close.
struct QuerySlots {
    capacity: u32,
    next: u32,
    open: u32,
}

impl QuerySlots {
    const fn new(capacity: u32) -> Self {
        Self {
            capacity,
            next: 0,
            open: 0,
        }
    }

    /// The slot of a scope's begin; `None` when the scope does not fit.
    fn begin(&mut self) -> Option<u32> {
        if self.next + self.open + 2 > self.capacity {
            return None;
        }
        self.open += 1;
        Some(self.take())
    }

    /// The slot of the end of a scope that [`Self::begin`] accepted.
    fn end(&mut self) -> u32 {
        self.open -= 1;
        self.take()
    }

    fn take(&mut self) -> u32 {
        let slot = self.next;
        self.next += 1;
        slot
    }

    fn reset(&mut self) {
        self.next = 0;
        self.open = 0;
    }
}

enum ReadbackState {
    Idle,
    CopySubmitted,
    Mapping,
}

struct ReadbackSlot {
    buffer: wgpu::Buffer,
    state: ReadbackState,
    map_completion: Arc<AtomicU8>,
    queries: Vec<QueryRange>,
    frame_index: u64,
}

pub struct GpuProfiler {
    query_set: Option<wgpu::QuerySet>,
    query_buffer: Option<wgpu::Buffer>,
    readback_slots: Vec<ReadbackSlot>,
    pending_queries: VecDeque<QueryRange>,
    slots: QuerySlots,
    last_timings: Vec<GpuTimestamp>,
    /// The newest completed frames' scopes with their raw ticks, oldest
    /// first, at most [`COMPLETED_HISTORY`]: what a host needs to place them
    /// on its own clock.
    completed: VecDeque<CompletedGpuFrame>,
    last_completed_frame: Option<u64>,
    dropped_readbacks: u64,
    query_overflows: u64,
    timestamp_period: f32, // Nanoseconds per timestamp tick
}

/// Combines timestamp samples with the same label while preserving the order
/// in which labels first appeared. A graph may record the same logical pass
/// more than once (for example, when a pass is split across command streams),
/// but profiler consumers expect one timing per label.
fn aggregate_timings_into(
    samples: impl IntoIterator<Item = GpuTimestamp>,
    aggregated: &mut Vec<GpuTimestamp>,
) {
    aggregated.clear();
    for sample in samples {
        if let Some(existing) = aggregated
            .iter_mut()
            .find(|timing: &&mut GpuTimestamp| timing.name == sample.name)
        {
            existing.duration_ns = existing.duration_ns.saturating_add(sample.duration_ns);
        } else {
            aggregated.push(sample);
        }
    }
}

#[cfg(test)]
fn aggregate_timings(samples: impl IntoIterator<Item = GpuTimestamp>) -> Vec<GpuTimestamp> {
    let mut aggregated = Vec::new();
    aggregate_timings_into(samples, &mut aggregated);
    aggregated
}

impl GpuProfiler {
    /// Creates a new GPU profiler.
    ///
    /// Allocates a query set with `QUERY_CAPACITY` timestamps.
    ///
    /// # Parameters
    ///
    /// - `device`: GPU device for creating query set
    /// - `queue`: GPU queue (reserved for async readback)
    ///
    /// # Performance
    ///
    /// - **O(1)**: Allocates query set once
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use helio_core::profiling::GpuProfiler;
    /// # fn example(device: &wgpu::Device, queue: &wgpu::Queue) {
    /// let profiler = GpuProfiler::new(&device, &queue);
    /// # }
    /// ```
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        // write_timestamp on a command encoder requires BOTH TIMESTAMP_QUERY and
        // TIMESTAMP_QUERY_INSIDE_ENCODERS.  WebGPU browsers typically support neither;
        // guard both so we never call write_timestamp on an unsupported backend.
        let has_timestamps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY)
            && device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);

        let query_set = if has_timestamps {
            Some(device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("GPU Profiler QuerySet"),
                ty: wgpu::QueryType::Timestamp,
                count: QUERY_CAPACITY,
            }))
        } else {
            None
        };

        let query_buffer = if has_timestamps {
            Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GPU Profiler Query Buffer"),
                size: u64::from(QUERY_CAPACITY) * 8,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }))
        } else {
            None
        };

        let readback_slots = if has_timestamps {
            (0..READBACK_SLOT_COUNT)
                .map(|index| ReadbackSlot {
                    buffer: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(&format!("GPU Profiler Readback Slot {index}")),
                        size: u64::from(QUERY_CAPACITY) * 8,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }),
                    state: ReadbackState::Idle,
                    map_completion: Arc::new(AtomicU8::new(MAP_PENDING)),
                    queries: Vec::new(),
                    frame_index: 0,
                })
                .collect()
        } else {
            Vec::new()
        };

        // Get timestamp period for converting ticks to nanoseconds
        let timestamp_period = queue.get_timestamp_period();

        Self {
            query_set,
            query_buffer,
            readback_slots,
            pending_queries: VecDeque::new(),
            slots: QuerySlots::new(QUERY_CAPACITY),
            last_timings: Vec::new(),
            completed: VecDeque::with_capacity(COMPLETED_HISTORY),
            last_completed_frame: None,
            dropped_readbacks: 0,
            query_overflows: 0,
            timestamp_period,
        }
    }

    /// Writes a start timestamp for a pass.
    ///
    /// This is called internally by `PassContext::begin_render_pass()`.
    /// **Passes should not call this directly.**
    ///
    /// # Parameters
    ///
    /// - `encoder`: Command encoder to write timestamp into
    /// - `name`: Pass name for debugging
    ///
    /// # Performance
    ///
    /// - Searches at most the fixed query capacity to match an unfinished scope,
    ///   then writes one GPU timestamp command.
    ///
    /// # Example (Internal)
    ///
    /// ```rust,no_run
    /// # use helio_core::profiling::GpuProfiler;
    /// # fn example(device: &wgpu::Device, queue: &wgpu::Queue) {
    /// # let mut profiler = GpuProfiler::new(&device, &queue);
    /// # let mut encoder = device.create_command_encoder(&Default::default());
    /// profiler.begin_pass(&mut helio_core::CommandRecorder::from_encoder(&mut encoder), "ShadowPass");
    /// # }
    /// ```
    pub fn begin_pass(
        &mut self,
        encoder: &mut crate::cmd::CommandRecorder<'_>,
        name: &'static str,
    ) {
        if let Some(ref query_set) = self.query_set {
            let Some(start_index) = self.slots.begin() else {
                self.query_overflows = self.query_overflows.saturating_add(1);
                return;
            };
            encoder.write_timestamp(query_set, start_index);
            // Push incomplete entry (will be completed by end_pass)
            self.pending_queries.push_back((name, start_index, 0));
        }
    }

    /// Writes an end timestamp for a pass.
    ///
    /// This is called internally by `PassContext` (future - currently TODO).
    /// **Passes should not call this directly.**
    ///
    /// # Parameters
    ///
    /// - `encoder`: Command encoder to write timestamp into
    /// - `name`: Pass name for debugging
    ///
    /// # Performance
    ///
    /// - **O(1)**: Writes a single GPU command (~10ns)
    ///
    /// # Example (Internal)
    ///
    /// ```rust,no_run
    /// # use helio_core::profiling::GpuProfiler;
    /// # fn example(device: &wgpu::Device, queue: &wgpu::Queue) {
    /// # let mut profiler = GpuProfiler::new(&device, &queue);
    /// # let mut encoder = device.create_command_encoder(&Default::default());
    /// profiler.end_pass(&mut helio_core::CommandRecorder::from_encoder(&mut encoder), "ShadowPass");
    /// # }
    /// ```
    pub fn end_pass(&mut self, encoder: &mut crate::cmd::CommandRecorder<'_>, name: &'static str) {
        if let Some(ref query_set) = self.query_set {
            // Match an unfinished scope by name so a whole-frame scope can
            // surround individual passes across both command encoders.
            let Some(scope) = self
                .pending_queries
                .iter_mut()
                .rev()
                .find(|(scope_name, _, end)| *scope_name == name && *end == 0)
            else {
                return;
            };
            let end_index = self.slots.end();
            encoder.write_timestamp(query_set, end_index);
            scope.2 = end_index;
        }
    }

    /// Resolves this frame into an idle readback slot without waiting for the
    /// GPU. If all slots are still in flight, the sample is explicitly
    /// dropped rather than stalling or reusing a mapped buffer.
    pub fn resolve_queries(
        &mut self,
        encoder: &mut crate::cmd::CommandRecorder<'_>,
        frame_index: u64,
    ) {
        if self.slots.next == 0 {
            self.pending_queries.clear();
            return;
        }
        let (Some(query_set), Some(query_buffer)) = (&self.query_set, &self.query_buffer) else {
            self.pending_queries.clear();
            self.slots.reset();
            return;
        };

        encoder.resolve_query_set(query_set, 0..self.slots.next, query_buffer, 0);
        let Some(slot) = self
            .readback_slots
            .iter_mut()
            .find(|slot| matches!(slot.state, ReadbackState::Idle))
        else {
            self.dropped_readbacks = self.dropped_readbacks.saturating_add(1);
            self.pending_queries.clear();
            self.slots.reset();
            return;
        };

        encoder.copy_buffer_to_buffer(
            query_buffer,
            0,
            &slot.buffer,
            0,
            u64::from(self.slots.next) * 8,
        );
        slot.queries.clear();
        slot.queries.extend(self.pending_queries.drain(..));
        slot.frame_index = frame_index;
        slot.state = ReadbackState::CopySubmitted;
        self.slots.reset();
    }

    /// Read back GPU timestamps (blocking, call after frame completion).
    ///
    /// Calls `device.poll(wait_indefinitely)` — only safe when Helio owns the
    /// wgpu device (i.e., the renderer was created via `Renderer::new`).
    /// When sharing an external device (e.g., GPUI) use
    /// `read_timestamps_deferred` instead.
    pub fn read_timestamps_blocking(&mut self, device: &wgpu::Device) -> &[GpuTimestamp] {
        self.start_submitted_mappings();
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        self.consume_completed_mappings();
        &self.last_timings
    }

    /// Read back GPU timestamps without touching device.poll().
    ///
    /// Queues `map_async` and immediately checks with `try_recv` — no poll
    /// is issued. The callback fires when the **external device owner**
    /// (e.g., GPUI) polls the device on its own cadence. If the data isn't
    /// ready this frame, the previous frame's timings are returned unchanged
    /// (GPU timestamps lag 1-2 frames in practice anyway).
    ///
    /// **Do not call `device.poll()` from Helio when using an external device.**
    /// Even a single `PollType::Poll` call from a non-owning thread causes
    /// "Parent device is lost" panics on DX12/Vulkan.
    pub fn read_timestamps_deferred(&mut self) -> &[GpuTimestamp] {
        self.consume_completed_mappings();
        self.start_submitted_mappings();
        &self.last_timings
    }

    fn start_submitted_mappings(&mut self) {
        for slot in &mut self.readback_slots {
            if !matches!(slot.state, ReadbackState::CopySubmitted) {
                continue;
            }
            slot.map_completion.store(MAP_PENDING, Ordering::Relaxed);
            let callback_completion = Arc::clone(&slot.map_completion);
            slot.buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let completion = if result.is_ok() {
                        MAP_SUCCEEDED
                    } else {
                        MAP_FAILED
                    };
                    callback_completion.store(completion, Ordering::Release);
                });
            slot.state = ReadbackState::Mapping;
        }
    }

    /// Retires the whole timestamp pipeline after a GPU-level failure.
    ///
    /// A failed or destroyed readback (e.g., after the OS slept and the driver
    /// reset the device, destroying every buffer the profiler owns) leaves no
    /// usable GPU objects. Rather than repeatedly re-tripping validation
    /// errors on dead resources, the query set, resolve target and readback
    /// slots are dropped so the "disabled" query-set-`None` path takes over:
    /// `begin_pass` / `end_pass` / `resolve_queries` become no-ops and
    /// `supported()` reports `false` until a fresh profiler is created for a
    /// rebuilt device. `last_timings` is preserved so overlays keep showing
    /// the last completed sample.
    fn invalidate_gpu_resources(&mut self) {
        self.query_set = None;
        self.query_buffer = None;
        self.readback_slots.clear();
        self.pending_queries.clear();
        self.slots.reset();
    }

    fn consume_completed_mappings(&mut self) {
        loop {
            let next_index = self
                .readback_slots
                .iter()
                .enumerate()
                .filter(|(_, slot)| {
                    if !matches!(slot.state, ReadbackState::Mapping) {
                        return false;
                    }
                    slot.map_completion.load(Ordering::Acquire) != MAP_PENDING
                })
                .min_by_key(|(_, slot)| slot.frame_index)
                .map(|(index, _)| index);
            let Some(index) = next_index else {
                break;
            };
            let frame_index = self.readback_slots[index].frame_index;
            let completion = self.readback_slots[index]
                .map_completion
                .load(Ordering::Acquire);

            if completion != MAP_SUCCEEDED {
                debug_assert_eq!(completion, MAP_FAILED);
                self.dropped_readbacks = self.dropped_readbacks.saturating_add(1);
                // A mapping failure means the device or the buffer is gone,
                // so no surviving GPU objects are worth resolving into.
                self.invalidate_gpu_resources();
                break;
            }

            // The mapping reported success, but the GPU resource may have been
            // destroyed underneath us between `map_async` and now (machine
            // sleep/wake with a driver device reset is the common case). wgpu
            // surfaces that as an error from `get_mapped_range`; count the
            // sample as dropped and retire the pipeline instead of panicking
            // and killing the render thread.
            let data = match self.readback_slots[index]
                .buffer
                .slice(..)
                .get_mapped_range()
            {
                Ok(data) => data,
                Err(error) => {
                    eprintln!(
                        "Helio GPU profiler: timestamp readback resource is gone ({error}); GPU profiling disabled"
                    );
                    self.dropped_readbacks = self.dropped_readbacks.saturating_add(1);
                    self.invalidate_gpu_resources();
                    break;
                }
            };

            let timestamps: &[u64] = bytemuck::cast_slice(&data);
            // The frame falling out of the history lends its allocation.
            let mut spans = if self.completed.len() >= COMPLETED_HISTORY {
                self.completed
                    .pop_front()
                    .map_or_else(Vec::new, |frame| frame.spans)
            } else {
                Vec::new()
            };
            spans.clear();
            spans
                .extend(self.readback_slots[index].queries.iter().filter_map(
                    |&(name, begin, end)| {
                        Some(GpuSpanTicks {
                            name,
                            begin: *timestamps.get(begin as usize)?,
                            end: *timestamps.get(end as usize)?,
                        })
                        // A scope that never ended has no span.
                        .filter(|_| end != 0)
                    },
                ));
            self.completed
                .push_back(CompletedGpuFrame { frame_index, spans });
            let samples = self.readback_slots[index].queries.iter().filter_map(
                |&(name, start_index, end_index)| {
                    // A scope that never ended has no duration.
                    if end_index != 0
                        && (end_index as usize) < timestamps.len()
                        && (start_index as usize) < timestamps.len()
                    {
                        let duration_ticks = timestamps[end_index as usize]
                            .saturating_sub(timestamps[start_index as usize]);
                        Some(GpuTimestamp {
                            name,
                            duration_ns: (duration_ticks as f32 * self.timestamp_period) as u64,
                        })
                    } else {
                        None
                    }
                },
            );
            aggregate_timings_into(samples, &mut self.last_timings);
            self.last_completed_frame = Some(frame_index);
            drop(data);

            self.readback_slots[index].buffer.unmap();
            self.readback_slots[index].queries.clear();
            self.readback_slots[index].state = ReadbackState::Idle;
        }
    }

    /// The recently completed frames, oldest first. A host that publishes
    /// every frame takes those newer than the last it took; reading only the
    /// newest would lose frames that completed together.
    pub fn completed_frames(&self) -> impl Iterator<Item = &CompletedGpuFrame> {
        self.completed.iter()
    }

    /// Nanoseconds per timestamp tick.
    pub const fn timestamp_period(&self) -> f32 {
        self.timestamp_period
    }

    /// Get last recorded timings (non-blocking)
    pub fn get_last_timings(&self) -> &[GpuTimestamp] {
        &self.last_timings
    }

    pub const fn supported(&self) -> bool {
        self.query_set.is_some()
    }

    pub const fn last_completed_frame(&self) -> Option<u64> {
        self.last_completed_frame
    }

    pub fn pending_readbacks(&self) -> usize {
        self.readback_slots
            .iter()
            .filter(|slot| !matches!(slot.state, ReadbackState::Idle))
            .count()
    }

    pub const fn dropped_readbacks(&self) -> u64 {
        self.dropped_readbacks
    }

    pub const fn query_overflows(&self) -> u64 {
        self.query_overflows
    }
}

/// One frame whose GPU timestamps were read back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletedGpuFrame {
    /// The frame index [`GpuProfiler::resolve_queries`] was given.
    pub frame_index: u64,
    /// Its scopes in the order they began, one per scope (not summed by
    /// label).
    pub spans: Vec<GpuSpanTicks>,
}

/// One timed scope of a frame as the GPU saw it, in timestamp ticks of the
/// queue's clock ([`GpuProfiler::timestamp_period`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuSpanTicks {
    pub name: &'static str,
    pub begin: u64,
    pub end: u64,
}

/// GPU timestamp result.
///
/// Represents the GPU time for a single pass. Results are collected from async readback
/// and available for external telemetry systems.
///
/// # Fields
///
/// - `name`: Pass name (e.g., "ShadowPass")
/// - `duration_ns`: GPU time in nanoseconds
///
/// # Example (Future)
///
/// ```rust,ignore
/// let timestamps = profiler.read_timestamps(&queue);
/// for ts in timestamps {
///     println!("{}: {:.2}ms", ts.name, ts.duration_ns as f64 / 1_000_000.0);
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuTimestamp {
    /// Pass name (e.g., "ShadowPass").
    pub name: &'static str,

    /// GPU time in nanoseconds.
    ///
    /// Convert to milliseconds: `duration_ns as f64 / 1_000_000.0`
    pub duration_ns: u64,
}

#[cfg(test)]
mod tests {
    use super::{aggregate_timings, GpuTimestamp, QuerySlots, QUERY_CAPACITY};

    /// A graph of `passes` passes inside its two whole-graph scopes, each pass
    /// timed on both encoders. Returns the scopes that did not fit.
    fn record_graph(slots: &mut QuerySlots, passes: u32) -> u32 {
        let whole = [slots.begin(), slots.begin()];
        assert!(whole.iter().all(Option::is_some));
        let mut dropped = 0;
        for _ in 0..passes {
            let scopes = [slots.begin(), slots.begin()];
            dropped += scopes.iter().filter(|slot| slot.is_none()).count() as u32;
            for _ in scopes.iter().flatten() {
                slots.end();
            }
        }
        for _ in whole {
            assert!(slots.end() < slots.capacity);
        }
        dropped
    }

    #[test]
    fn a_graph_of_many_passes_is_timed_to_its_end() {
        let mut slots = QuerySlots::new(QUERY_CAPACITY);
        assert_eq!(record_graph(&mut slots, 300), 0);
        assert_eq!(slots.next, 300 * 4 + 4);
    }

    #[test]
    fn running_out_drops_whole_scopes_and_the_graph_still_closes() {
        let mut slots = QuerySlots::new(16);
        // 16 slots: 4 for the graph, 12 for 6 of the 8 scopes of 4 passes.
        assert_eq!(record_graph(&mut slots, 4), 2);
        assert_eq!((slots.next, slots.open), (16, 0));
        slots.reset();
        assert_eq!(slots.begin(), Some(0));
    }

    #[test]
    fn aggregates_duplicate_labels_in_first_seen_order() {
        let samples = aggregate_timings([
            GpuTimestamp {
                name: "frame",
                duration_ns: 4,
            },
            GpuTimestamp {
                name: "draw",
                duration_ns: 3,
            },
            GpuTimestamp {
                name: "frame",
                duration_ns: 5,
            },
        ]);

        assert_eq!(
            samples,
            vec![
                GpuTimestamp {
                    name: "frame",
                    duration_ns: 9,
                },
                GpuTimestamp {
                    name: "draw",
                    duration_ns: 3,
                },
            ]
        );
    }

    #[test]
    fn aggregation_saturates_duration_overflow() {
        let samples = aggregate_timings([
            GpuTimestamp {
                name: "frame",
                duration_ns: u64::MAX,
            },
            GpuTimestamp {
                name: "frame",
                duration_ns: 1,
            },
        ]);

        assert_eq!(samples[0].duration_ns, u64::MAX);
    }
}
