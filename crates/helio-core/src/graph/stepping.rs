//! Pass-by-pass submission: a diagnostic for a GPU that times out
//! ([`crate::RenderGraph::set_pass_stepping`]).
//!
//! A device lost to a timeout says nothing about which work ran too long, and
//! GPU timestamps of the frame that hung never come back. While stepping is
//! on, the graph submits each pass's command buffers on their own, in the
//! order it submits them otherwise, and waits for each: the CPU then knows
//! what the GPU is running. Only slow work is logged, so a log stays small.
//!
//! This stalls the frame on purpose. Frame rates measured with it on mean
//! nothing, and a hang that needs two passes in flight together may not show.

use std::time::{Duration, Instant};

/// Work still running after this long is named at once, in case it never ends.
const STILL_RUNNING_AFTER: Duration = Duration::from_millis(500);
/// Work that took at least this long is named when it ends.
const SLOW_WORK: Duration = Duration::from_millis(200);
/// A frame whose work adds up to this long gets a line listing its slowest.
const SLOW_FRAME: Duration = Duration::from_millis(100);
const SUMMARY_INTERVAL: Duration = Duration::from_secs(2);
const SUMMARY_ENTRIES: usize = 5;

/// What the diagnostic keeps between submissions.
#[derive(Default)]
pub(super) struct PassStepping {
    /// This frame's submissions and how long the GPU took for each.
    frame: Vec<(String, Duration)>,
    last_summary: Option<Instant>,
}

impl PassStepping {
    /// Waits for what the queue already holds, so it is not counted as the
    /// graph's: uploads, scene copies, acceleration structure builds and any
    /// other renderer's work.
    pub(super) fn wait_for_earlier_work(&mut self, device: &wgpu::Device) {
        self.wait(device, "work submitted outside this graph".to_owned(), None);
    }

    /// Submits `buffers` one at a time, waiting for each.
    ///
    /// `labels` names them in the same order. `None` when a submission failed.
    pub(super) fn submit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        labels: Vec<String>,
        buffers: impl IntoIterator<Item = wgpu::CommandBuffer>,
    ) -> Option<wgpu::SubmissionIndex> {
        let mut labels = labels.into_iter();
        let mut last = None;
        for buffer in buffers {
            let label = labels.next().unwrap_or_else(|| "unnamed work".to_owned());
            let index = queue.submit([buffer]);
            self.wait(device, label, index.clone());
            last = Some(index);
        }
        last.unwrap_or_else(|| queue.submit([]))
    }

    fn wait(&mut self, device: &wgpu::Device, label: String, index: Option<wgpu::SubmissionIndex>) {
        let started = Instant::now();
        let poll = |timeout| {
            device.poll(wgpu::PollType::Wait {
                submission_index: index.clone(),
                timeout,
            })
        };
        let mut result = poll(Some(STILL_RUNNING_AFTER));
        if matches!(result, Err(wgpu::PollError::Timeout)) {
            log::warn!(
                "GPU pass stepping: still running after {} ms: {label}",
                STILL_RUNNING_AFTER.as_millis()
            );
            result = poll(None);
        }
        let took = started.elapsed();
        if let Err(error) = result {
            log::warn!("GPU pass stepping: waiting for {label} failed: {error}");
        }
        if took >= SLOW_WORK {
            log::warn!("GPU pass stepping: {} ms: {label}", took.as_millis());
        }
        self.frame.push((label, took));
    }

    /// Ends the frame: lists its slowest work if the frame was slow.
    pub(super) fn end_frame(&mut self) {
        let total: Duration = self.frame.iter().map(|(_, took)| *took).sum();
        let due = self
            .last_summary
            .is_none_or(|last| last.elapsed() >= SUMMARY_INTERVAL);
        if total >= SLOW_FRAME && due {
            log::warn!(
                "GPU pass stepping: frame {} ms; slowest: {}",
                total.as_millis(),
                slowest(&mut self.frame)
            );
            self.last_summary = Some(Instant::now());
        }
        self.frame.clear();
    }
}

/// The slowest entries of `frame`, longest first, as one line.
fn slowest(frame: &mut [(String, Duration)]) -> String {
    frame.sort_by_key(|(_, took)| std::cmp::Reverse(*took));
    frame
        .iter()
        .take(SUMMARY_ENTRIES)
        .map(|(label, took)| format!("{label} {:.1} ms", took.as_secs_f64() * 1000.0))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Labels for one stream's segments, and for the encoder left open after them.
pub(super) fn stream_labels(
    segments: &[super::execution::FinishSegment],
    stream: &str,
    open: &str,
) -> impl Iterator<Item = String> {
    segments
        .iter()
        .map(|segment| segment.passes.join(" + "))
        .chain(std::iter::once(open.to_owned()))
        .map(|passes| format!("{passes} ({stream})"))
        .collect::<Vec<_>>()
        .into_iter()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_summary_lists_the_slowest_first() {
        let ms = Duration::from_millis;
        let mut frame: Vec<(String, Duration)> =
            (1..=7).map(|i| (format!("pass{i}"), ms(i * 10))).collect();
        let line = slowest(&mut frame);
        assert!(line.starts_with("pass7 70.0 ms, pass6 60.0 ms"), "{line}");
        assert!(!line.contains("pass2"), "{line}");
    }
}
