//! A pass that fails frame after frame must not take the picture with it.
//!
//! An error from a pass ends its frame: what was recorded is dropped, and the
//! target keeps the picture before. A pass that fails every time (a file that
//! does not fit, a library that stopped) would so freeze the picture for good.
//! After [`FAILURES`] frames in a row the graph runs without the pass, if the
//! others can do without it ([`super::ports::can_do_without`]); if they cannot,
//! it stays an error. The pass comes back when the graph's size changes, which
//! makes its resources again.

use super::execution::RenderGraph;
use super::ports::can_do_without;

/// Frames in a row that end with the same pass's error before the graph goes on
/// without it. One or two can come from a change the pass has yet to follow.
const FAILURES: u32 = 3;

#[derive(Default)]
pub(crate) struct Failing {
    /// The member that is preparing or recording, while a frame does.
    pub(crate) now: Option<usize>,
    /// The node that ended the last frame, and how many in a row it did.
    streak: Option<(usize, u32)>,
    /// The nodes the graph runs without, and the error of each.
    pub(crate) left_out: Vec<(usize, String)>,
}

impl Failing {
    /// Why the graph runs without `node`, if it does.
    pub(crate) fn why(&self, node: usize) -> Option<&str> {
        let left_out = self.left_out.iter().find(|(left, _)| *left == node);
        left_out.map(|(_, why)| why.as_str())
    }

    /// Whether a frame that ended with an error of `node` makes it one too many.
    fn is_enough(&mut self, node: usize) -> bool {
        let before = match self.streak {
            Some((last, times)) if last == node => times,
            _ => 0,
        };
        self.streak = Some((node, before + 1));
        before + 1 >= FAILURES
    }
}

impl RenderGraph {
    /// Takes note of how a frame ended.
    pub(crate) fn note_frame_end<T>(&mut self, frame: &crate::Result<T>) {
        let pass = self.failing.now.take();
        let Err(error) = frame else {
            self.failing.streak = None;
            return;
        };
        // An error between the passes is nobody's.
        let Some(pass) = pass else { return };
        let node = self.member_slots[pass];
        if !self.failing.is_enough(node) {
            return;
        }
        let nodes =
            super::binding::member_nodes(&self.member_slots, &self.node_ids, &self.port_maps);
        let runs = self.wanted_members();
        if can_do_without(&self.member_table, &nodes, &runs, &self.external, pass) {
            log::error!(
                "[RenderGraph] {} failed {FAILURES} frames in a row and is left out from now on: \
                 {error}",
                self.passes[pass].name()
            );
            self.failing.left_out.push((node, error.to_string()));
            self.failing.streak = None;
            self.run_present = false;
        }
    }

    /// Per member, whether it is to run if its inputs allow.
    pub(crate) fn wanted_members(&self) -> Vec<bool> {
        let slots = self.member_slots.iter();
        slots
            .map(|&node| self.failing.why(node).is_none())
            .collect()
    }

    /// Lets every pass that was left out try again.
    pub(crate) fn retry_failed(&mut self) {
        self.failing.streak = None;
        if !self.failing.left_out.is_empty() {
            self.failing.left_out.clear();
            self.run_present = false;
        }
    }
}
