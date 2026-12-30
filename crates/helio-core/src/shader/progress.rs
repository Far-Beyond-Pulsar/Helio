//! Progress of a pipeline build, counted and never timed: the graph nodes the
//! compiler has built out of those it planned, and the GPU pipelines of the
//! build's batch compiled out of those queued ([`batched`](super::batched)).
//!
//! A [`BuildCounts`] belongs to one build and is written by its thread
//! ([`set_build_counts`](super::set_build_counts)). A [`BuildMonitor`] is the
//! one place readers look: the renderer publishes the build in flight to it,
//! and whoever shows progress (the status screen, a host's own UI) takes a
//! [`BuildSnapshot`] from it.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

/// The counters of one build.
#[derive(Debug, Default)]
pub struct BuildCounts {
    nodes_done: AtomicU32,
    nodes_total: AtomicU32,
    pipelines_done: AtomicU32,
    pipelines_total: AtomicU32,
    /// The build names no more pipelines: their total is final.
    pipelines_final: AtomicBool,
}

impl BuildCounts {
    /// `done` of the build's `total` graph nodes are built.
    pub(super) fn set_nodes(&self, done: usize, total: usize) {
        self.nodes_total.store(total as u32, Ordering::Release);
        self.nodes_done.store(done as u32, Ordering::Release);
    }

    pub(super) fn pipeline_queued(&self) {
        self.pipelines_total.fetch_add(1, Ordering::AcqRel);
    }

    pub(super) fn pipeline_done(&self) {
        self.pipelines_done.fetch_add(1, Ordering::AcqRel);
    }

    pub(super) fn close_pipelines(&self) {
        self.pipelines_final.store(true, Ordering::Release);
    }
}

/// What a [`BuildMonitor`] says about the build in flight.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BuildSnapshot {
    /// The pipeline being built.
    pub pipeline: String,
    /// The pipeline that still draws meanwhile, if one does. The same id as
    /// `pipeline` when it is being built again.
    pub previous: Option<String>,
    pub nodes_done: u32,
    /// 0: this pipeline's nodes are not counted (it is not a graph asset), or
    /// the compiler has not planned them yet.
    pub nodes_total: u32,
    pub pipelines_done: u32,
    pub pipelines_total: u32,
    pub pipelines_final: bool,
}

impl BuildSnapshot {
    pub fn title(&self) -> &'static str {
        if self.previous.as_deref() == Some(self.pipeline.as_str()) {
            "Rebuilding the render pipeline"
        } else {
            "Building the render pipeline"
        }
    }

    /// What still draws, in a sentence; `None` when nothing does.
    pub fn previous_line(&self) -> Option<String> {
        self.previous.as_ref().map(|previous| {
            if *previous == self.pipeline {
                "The current build keeps drawing until this one is ready.".to_owned()
            } else {
                format!("\"{previous}\" keeps drawing until this one is ready.")
            }
        })
    }

    /// The stage the build is in.
    pub fn stage(&self) -> &'static str {
        if self.pipelines_final {
            "Step 2 of 2 - Compiling GPU pipelines"
        } else {
            "Step 1 of 2 - Building render passes"
        }
    }

    /// The counts behind [`stage`](Self::stage). While passes build, the
    /// pipeline total still grows, so only what has compiled is said.
    pub fn counts(&self) -> String {
        if self.pipelines_final {
            format!(
                "{} of {} pipelines compiled",
                self.pipelines_done, self.pipelines_total
            )
        } else if self.nodes_total > 0 {
            format!(
                "{} of {} graph nodes built, {} pipelines compiled so far",
                self.nodes_done, self.nodes_total, self.pipelines_done
            )
        } else {
            format!(
                "Graph nodes are not counted for this pipeline, {} pipelines compiled so far",
                self.pipelines_done
            )
        }
    }

    /// The fill of the progress bar's two segments, one a stage: graph nodes,
    /// then pipelines. Each is a count out of a total that is known; one that
    /// is not stays empty. Neither goes back.
    pub fn segments(&self) -> [f32; 2] {
        let ratio = |done: u32, total: u32| (done as f32 / total.max(1) as f32).clamp(0.0, 1.0);
        if self.pipelines_final {
            let pipelines = if self.pipelines_total == 0 {
                1.0
            } else {
                ratio(self.pipelines_done, self.pipelines_total)
            };
            [1.0, pipelines]
        } else {
            [ratio(self.nodes_done, self.nodes_total), 0.0]
        }
    }
}

/// How the status screen shows a build while no pipeline draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum BuildPresentation {
    /// A card that names the pipeline and counts its passes: for whoever makes
    /// the game.
    #[default]
    Details = 0,
    /// A dark picture with a progress bar and no words: for whoever plays it.
    Bar = 1,
    /// Only the background: the host shows the build in its own UI.
    Host = 2,
}

#[derive(Default)]
struct Monitor {
    current: Mutex<Option<Current>>,
    presentation: AtomicU8,
}

struct Current {
    pipeline: String,
    previous: Option<String>,
    counts: Arc<BuildCounts>,
}

/// The build a renderer has in flight, shared with whoever shows it. A clone
/// is another handle on the same monitor.
#[derive(Clone, Default)]
pub struct BuildMonitor {
    inner: Arc<Monitor>,
}

impl BuildMonitor {
    /// Publishes a build of `pipeline` while `previous` draws. It stays
    /// published until the ticket is dropped or a later build replaces it.
    pub fn begin(&self, pipeline: &str, previous: Option<String>) -> BuildTicket {
        let counts = Arc::new(BuildCounts::default());
        *self.lock() = Some(Current {
            pipeline: pipeline.to_owned(),
            previous,
            counts: Arc::clone(&counts),
        });
        BuildTicket {
            monitor: self.clone(),
            counts,
        }
    }

    /// The build in flight as it stands now.
    pub fn snapshot(&self) -> Option<BuildSnapshot> {
        let current = self.lock();
        let current = current.as_ref()?;
        let counts = &current.counts;
        // Done before total: a count never reads above its total.
        let nodes_done = counts.nodes_done.load(Ordering::Acquire);
        let pipelines_done = counts.pipelines_done.load(Ordering::Acquire);
        Some(BuildSnapshot {
            pipeline: current.pipeline.clone(),
            previous: current.previous.clone(),
            nodes_done,
            nodes_total: counts.nodes_total.load(Ordering::Acquire),
            pipelines_done,
            pipelines_total: counts.pipelines_total.load(Ordering::Acquire),
            pipelines_final: counts.pipelines_final.load(Ordering::Acquire),
        })
    }

    /// How the status screen shows the builds published here.
    pub fn set_presentation(&self, presentation: BuildPresentation) {
        self.inner
            .presentation
            .store(presentation as u8, Ordering::Release);
    }

    pub fn presentation(&self) -> BuildPresentation {
        match self.inner.presentation.load(Ordering::Acquire) {
            1 => BuildPresentation::Bar,
            2 => BuildPresentation::Host,
            _ => BuildPresentation::Details,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<Current>> {
        self.inner.current.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// A published build: dropping it takes it off the monitor.
pub struct BuildTicket {
    monitor: BuildMonitor,
    counts: Arc<BuildCounts>,
}

impl BuildTicket {
    /// The counters the build's thread writes.
    pub fn counts(&self) -> Arc<BuildCounts> {
        Arc::clone(&self.counts)
    }
}

impl Drop for BuildTicket {
    fn drop(&mut self) {
        let mut current = self.monitor.lock();
        if current
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(&c.counts, &self.counts))
        {
            *current = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_later_build_is_not_cleared_by_an_earlier_ticket() {
        let monitor = BuildMonitor::default();
        let first = monitor.begin("a", None);
        let second = monitor.begin("b", Some("a".to_owned()));
        drop(first);
        assert_eq!(monitor.snapshot().unwrap().pipeline, "b");
        drop(second);
        assert_eq!(monitor.snapshot(), None);
    }

    #[test]
    fn every_presentation_reads_back() {
        let monitor = BuildMonitor::default();
        assert_eq!(monitor.presentation(), BuildPresentation::Details);
        for presentation in [
            BuildPresentation::Bar,
            BuildPresentation::Host,
            BuildPresentation::Details,
        ] {
            monitor.clone().set_presentation(presentation);
            assert_eq!(monitor.presentation(), presentation);
        }
    }

    #[test]
    fn segments_fill_one_stage_after_the_other() {
        let monitor = BuildMonitor::default();
        let ticket = monitor.begin("a", None);
        let counts = ticket.counts();
        counts.set_nodes(1, 4);
        counts.pipeline_queued();
        counts.pipeline_queued();
        counts.pipeline_done();
        assert_eq!(monitor.snapshot().unwrap().segments(), [0.25, 0.0]);
        counts.close_pipelines();
        assert_eq!(monitor.snapshot().unwrap().segments(), [1.0, 0.5]);
    }
}
