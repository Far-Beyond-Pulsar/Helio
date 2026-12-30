//! GPU times where a timestamp can only be taken at the start and end of a
//! render or compute pass, not between two commands of an encoder: Apple's
//! graphics chips, whose counters sample at stage boundaries only.
//!
//! A scope then has no timestamps of its own. Every wgpu pass that is opened
//! on an encoder while scopes are open on it writes its start and end, and
//! belongs to each of those scopes. A scope's time is the time its passes
//! cover, so two that overlap on the chip count once. Copies and clears
//! between passes are not timed.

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

/// Each scope of `passes` in the order they first had a pass: from its first
/// pass's start to its last one's end, and the ticks its passes cover.
pub(super) fn scopes(passes: &[QueryRange], timestamps: &[u64]) -> Vec<(GpuSpanTicks, u64)> {
    let mut names: Vec<&'static str> = Vec::new();
    for pass in passes {
        if !names.contains(&pass.0) {
            names.push(pass.0);
        }
    }
    let mut times: Vec<(u64, u64)> = Vec::new();
    names
        .into_iter()
        .filter_map(|name| {
            times.clear();
            times.extend(passes.iter().filter(|p| p.0 == name).filter_map(|p| {
                let begin = *timestamps.get(p.1 as usize)?;
                let end = *timestamps.get(p.2 as usize)?;
                // Metal answers all ones for a sample it could not take, and
                // leaves 0 where a pass had nothing to run.
                (begin != 0 && end != u64::MAX && begin <= end).then_some((begin, end))
            }));
            times.sort_unstable();
            let begin = times.first()?.0;
            let (mut covered, mut until) = (0, begin);
            for &(from, to) in &times {
                covered += to.saturating_sub(from.max(until));
                until = until.max(to);
            }
            let span = GpuSpanTicks {
                name,
                begin,
                end: until,
            };
            Some((span, covered))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scope_takes_the_time_its_passes_cover() {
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
        // The second pass starts before the first ends, the fourth could not
        // be sampled and the fifth had nothing to run.
        let ticks = [10, 20, 15, 30, 40, 45, 50, u64::MAX, 0, 0];
        let got = scopes(&passes, &ticks);
        let span = |name, begin, end| GpuSpanTicks { name, begin, end };
        assert_eq!(
            got,
            [
                (span("frame", 10, 45), 25),
                (span("draw", 10, 30), 20),
                (span("blur", 40, 45), 5),
            ]
        );
    }
}
