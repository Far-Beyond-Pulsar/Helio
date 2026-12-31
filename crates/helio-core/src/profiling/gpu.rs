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
//! # Apple's chips
//!
//! They take a timestamp only where a pass starts or ends (`TIMESTAMP_QUERY` without
//! `TIMESTAMP_QUERY_INSIDE_ENCODERS`). There every render and compute pass writes its own times and a scope
//! adds up what those of its passes took; copies and clears are not in them. See `profiling/boundary.rs`.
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

use super::boundary;

/// Timestamps a frame can take, two per scope. A full graph with its passes'
/// inner scopes takes several hundred.
const QUERY_CAPACITY: u32 = wgpu::QUERY_SET_MAX_QUERIES;
const READBACK_SLOT_COUNT: usize = 3;
/// Completed frames whose scopes are kept for a host to publish. Several can
/// complete between two of its looks (one poll delivers every finished map).
const COMPLETED_HISTORY: usize = READBACK_SLOT_COUNT * 2;
const MAP_PENDING: u8 = 0;
const MAP_SUCCEEDED: u8 = 1;
const MAP_FAILED: u8 = 2;

pub(super) type QueryRange = (&'static str, u32, u32);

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
    /// Set where timestamps are only taken at the boundaries of passes: the
    /// passes write them, not the scopes.
    boundary: Option<boundary::PassTimes>,
    /// When the last frame read back ended there, in ticks.
    last_end: u64,
    next_index: u32,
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
    /// Allocates a query set with 256 timestamps (supports 128 passes).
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
        // With the first alone (Apple's chips) the passes write them.
        let has_timestamps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let inside_encoders = device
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

        let boundary = query_set
            .as_ref()
            .filter(|_| !inside_encoders)
            .map(|set| boundary::PassTimes::new(set.clone(), QUERY_CAPACITY));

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
                    queries: Vec::with_capacity((QUERY_CAPACITY / 2) as usize),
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
            boundary,
            last_end: 0,
            next_index: 0,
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
        if let Some(times) = &self.boundary {
            return times.begin(name, encoder.encoder());
        }
        if let Some(ref query_set) = self.query_set {
            // Every scope that is open keeps a timestamp to end with, so past
            // the capacity a scope is left out whole, never cut.
            let open = self.pending_queries.iter().filter(|s| s.2 == 0).count() as u32;
            if self.next_index + open + 2 > QUERY_CAPACITY {
                self.query_overflows = self.query_overflows.saturating_add(1);
                return;
            }
            let start_index = self.next_index;
            self.next_index += 1;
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
        if let Some(times) = &self.boundary {
            return times.end(name, encoder.encoder());
        }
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
            let end_index = self.next_index;
            self.next_index += 1;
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
        if let Some(times) = &self.boundary {
            self.pending_queries.clear();
            let (taken, overflows) = times.finish(&mut self.pending_queries);
            self.next_index = taken;
            self.query_overflows = self.query_overflows.saturating_add(overflows);
        }
        if self.next_index == 0 {
            self.pending_queries.clear();
            return;
        }
        let (Some(query_set), Some(query_buffer)) = (&self.query_set, &self.query_buffer) else {
            self.pending_queries.clear();
            self.next_index = 0;
            return;
        };

        encoder.resolve_query_set(query_set, 0..self.next_index, query_buffer, 0);
        let Some(slot) = self
            .readback_slots
            .iter_mut()
            .find(|slot| matches!(slot.state, ReadbackState::Idle))
        else {
            self.dropped_readbacks = self.dropped_readbacks.saturating_add(1);
            self.pending_queries.clear();
            self.next_index = 0;
            return;
        };

        encoder.copy_buffer_to_buffer(
            query_buffer,
            0,
            &slot.buffer,
            0,
            u64::from(self.next_index) * 8,
        );
        slot.queries.clear();
        slot.queries.extend(self.pending_queries.drain(..));
        slot.frame_index = frame_index;
        slot.state = ReadbackState::CopySubmitted;
        self.next_index = 0;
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
    /// is issued. The callback fires when the host, a submit or a finish
    /// thread next polls the device. If the data isn't
    /// ready this frame, the previous frame's timings are returned unchanged
    /// (GPU timestamps lag 1-2 frames in practice anyway).
    ///
    /// The render thread does not poll a device it shares: that waits behind
    /// the host's submits and presents. The graph's finish threads do, once a
    /// frame (`EncoderFinisher::retire`).
    /// (In April 2026, on an older wgpu, a `PollType::Poll` from a thread that
    /// did not own the device was seen to end in "Parent device is lost" on
    /// DX12 and Vulkan. If that returns, `retire` is the first suspect.)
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
        self.boundary = None;
        self.query_buffer = None;
        self.readback_slots.clear();
        self.pending_queries.clear();
        self.next_index = 0;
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
                    log::warn!(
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
            if self.boundary.is_some() {
                let period = self.timestamp_period;
                let scopes = boundary::scopes(
                    &self.readback_slots[index].queries,
                    timestamps,
                    &mut self.last_end,
                );
                let samples = scopes.iter().map(|(span, covered)| GpuTimestamp {
                    name: span.name,
                    duration_ns: (*covered as f32 * period) as u64,
                });
                aggregate_timings_into(samples, &mut self.last_timings);
                spans.extend(scopes.into_iter().map(|(span, _)| span));
            } else {
                spans.extend(self.readback_slots[index].queries.iter().filter_map(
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
                let samples = self.readback_slots[index].queries.iter().filter_map(
                    |&(name, start_index, end_index)| {
                        // A scope that never ended has no time.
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
            }
            self.completed
                .push_back(CompletedGpuFrame { frame_index, spans });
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

    /// Where passes write their own times, when scopes cannot.
    pub(crate) fn pass_times(&self) -> Option<&boundary::PassTimes> {
        self.boundary.as_ref()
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
    use super::{aggregate_timings, GpuTimestamp};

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
