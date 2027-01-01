//! GPU times where a timestamp can only be taken at the start and end of a
//! render or compute pass, not between two commands of an encoder: Apple's
//! graphics chips, whose counters sample at stage boundaries only.
//!
//! A scope then has no timestamps of its own. Every wgpu pass that is opened
//! on an encoder while scopes are open on it writes its start and end, and
//! belongs to each of those scopes. Copies and clears between passes are not
//! timed.
//!
//! The chip starts a pass's vertices long before the passes ahead of it are
//! drawn, so from start to end a pass also holds the time of others. What a
//! pass took is therefore counted from the last end before its own: the times
//! of a frame's passes add up to the frame's.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use super::gpu::{GpuSpanTicks, QueryRange};

/// The open scopes of a profiler's frame and the timestamps it has taken.
struct Frame {
    query_set: wgpu::QuerySet,
    capacity: u32,
    next_index: u32,
    passes: Vec<QueryRange>,
    overflows: u64,
    /// By name, with the encoder it was begun on (its address): a graph
    /// records two streams at once, and a pass belongs to the scopes of its
    /// own.
    open: Vec<(&'static str, usize)>,
}

/// Handed from the profiler to whatever opens passes in its frame.
#[derive(Clone)]
pub(crate) struct PassTimes(Arc<Mutex<Frame>>);

fn address(encoder: &wgpu::CommandEncoder) -> usize {
    std::ptr::from_ref(encoder) as usize
}

impl PassTimes {
    pub(super) fn new(query_set: wgpu::QuerySet, capacity: u32) -> Self {
        Self(Arc::new(Mutex::new(Frame {
            query_set,
            capacity,
            next_index: 0,
            passes: Vec::new(),
            overflows: 0,
            open: Vec::new(),
        })))
    }

    fn frame(&self) -> std::sync::MutexGuard<'_, Frame> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn begin(&self, name: &'static str, encoder: &wgpu::CommandEncoder) {
        self.frame().open.push((name, address(encoder)));
    }

    pub(super) fn end(&self, name: &'static str, encoder: &wgpu::CommandEncoder) {
        let scope = (name, address(encoder));
        let mut frame = self.frame();
        if let Some(last) = frame.open.iter().rposition(|open| *open == scope) {
            frame.open.remove(last);
        }
    }

    /// Ends the frame: its passes with their scopes go into `passes`. How
    /// many timestamps it took, and how many passes found no room.
    pub(super) fn finish(&self, passes: &mut impl Extend<QueryRange>) -> (u32, u64) {
        let mut frame = self.frame();
        frame.open.clear();
        passes.extend(frame.passes.drain(..));
        (
            std::mem::take(&mut frame.next_index),
            std::mem::take(&mut frame.overflows),
        )
    }

    /// The query set and the first of the two indices a pass about to open on
    /// `encoder` writes its times to. `None`: no scope is open on it.
    fn take(&self, encoder: &wgpu::CommandEncoder) -> Option<(wgpu::QuerySet, u32)> {
        let encoder = address(encoder);
        let frame = &mut *self.frame();
        if !frame.open.iter().any(|scope| scope.1 == encoder) {
            return None;
        }
        let start = frame.next_index;
        if start + 2 > frame.capacity {
            frame.overflows = frame.overflows.saturating_add(1);
            return None;
        }
        frame.next_index += 2;
        let first = frame.passes.len();
        for &(name, _) in frame.open.iter().filter(|scope| scope.1 == encoder) {
            // A scope inside one of the same name is that scope.
            if frame.passes[first..].iter().all(|pass| pass.0 != name) {
                frame.passes.push((name, start, start + 1));
            }
        }
        Some((frame.query_set.clone(), start))
    }
}

/// `encoder.begin_render_pass(desc)`, timed for the scopes open on `encoder`.
pub(crate) fn begin_render_pass<'e>(
    times: Option<&PassTimes>,
    encoder: &'e mut wgpu::CommandEncoder,
    desc: &wgpu::RenderPassDescriptor<'_>,
) -> wgpu::RenderPass<'e> {
    let own = desc.timestamp_writes.is_some();
    match times.filter(|_| !own).and_then(|times| times.take(encoder)) {
        None => encoder.begin_render_pass(desc),
        Some((query_set, start)) => encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                query_set: &query_set,
                beginning_of_pass_write_index: Some(start),
                end_of_pass_write_index: Some(start + 1),
            }),
            ..desc.clone()
        }),
    }
}

/// `encoder.begin_compute_pass(desc)`, timed for the scopes open on `encoder`.
pub(crate) fn begin_compute_pass<'e>(
    times: Option<&PassTimes>,
    encoder: &'e mut wgpu::CommandEncoder,
    desc: &wgpu::ComputePassDescriptor<'_>,
) -> wgpu::ComputePass<'e> {
    let own = desc.timestamp_writes.is_some();
    match times.filter(|_| !own).and_then(|times| times.take(encoder)) {
        None => encoder.begin_compute_pass(desc),
        Some((query_set, start)) => encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set: &query_set,
                beginning_of_pass_write_index: Some(start),
                end_of_pass_write_index: Some(start + 1),
            }),
            ..desc.clone()
        }),
    }
}

/// Each scope of `passes` in the order they first had a pass: from where its
/// first pass had the chip to its last one's end, and the ticks its passes
/// took. `last_end` is the end of the frame before, and then of this one.
pub(super) fn scopes(
    passes: &[QueryRange],
    timestamps: &[u64],
    last_end: &mut u64,
) -> Vec<(GpuSpanTicks, u64)> {
    // A pass is in the list once for each of its scopes.
    let mut ends: Vec<(u64, u64, u32)> = passes
        .iter()
        .filter_map(|pass| {
            let begin = *timestamps.get(pass.1 as usize)?;
            let end = *timestamps.get(pass.2 as usize)?;
            // Metal answers all ones for a sample it could not take, and
            // leaves 0 where a pass had nothing to run.
            (begin != 0 && end != u64::MAX && begin <= end).then_some((end, begin, pass.1))
        })
        .collect();
    ends.sort_unstable();
    ends.dedup();
    // Where each pass had the chip, by its first index.
    let mut own: HashMap<u32, (u64, u64)> = HashMap::with_capacity(ends.len());
    for (end, begin, index) in ends {
        // One that ended while the frame before was still drawn took nothing,
        // and is no reason for this frame to start back there.
        let until = end.max(*last_end);
        own.insert(index, (begin.max(*last_end), until));
        *last_end = until;
    }
    let mut scopes: Vec<(GpuSpanTicks, u64)> = Vec::new();
    for &(name, index, _) in passes {
        let Some(&(begin, end)) = own.get(&index) else {
            continue;
        };
        if let Some((span, took)) = scopes.iter_mut().find(|(span, _)| span.name == name) {
            span.begin = span.begin.min(begin);
            span.end = span.end.max(end);
            *took += end - begin;
        } else {
            scopes.push((GpuSpanTicks { name, begin, end }, end - begin));
        }
    }
    scopes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_starts_where_the_one_before_ended() {
        // The first pass ran wholly beside the frame before, which ended at 30.
        let passes = [("frame", 0, 1), ("early", 0, 1), ("frame", 2, 3)];
        let mut last_end = 30;
        let got = scopes(&passes, &[5, 10, 20, 50], &mut last_end);
        let span = |name, begin, end| GpuSpanTicks { name, begin, end };
        assert_eq!(
            got,
            [(span("frame", 30, 50), 20), (span("early", 30, 30), 0)]
        );
    }

    #[test]
    fn overlapping_passes_share_a_frame_without_counting_twice() {
        let passes = [
            ("frame", 0, 1),
            ("draw", 0, 1),
            ("frame", 2, 3),
            ("draw", 2, 3),
            ("frame", 4, 5),
            ("blur", 4, 5),
            ("blur", 6, 7),
            ("idle", 8, 9),
        ];
        // The first starts while the frame before still draws. The third
        // starts with the first and ends last. The fourth could not be
        // sampled, and the fifth had nothing to run.
        let ticks = [5, 20, 15, 30, 5, 45, 50, u64::MAX, 0, 0];
        let mut last_end = 10;
        let got = scopes(&passes, &ticks, &mut last_end);
        let span = |name, begin, end| GpuSpanTicks { name, begin, end };
        assert_eq!(
            got,
            [
                (span("frame", 10, 45), 35),
                (span("draw", 10, 30), 20),
                (span("blur", 30, 45), 15),
            ]
        );
        assert_eq!(last_end, 45);
    }
}
