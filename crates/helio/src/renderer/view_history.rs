//! What the renderer remembers of each view from frame to frame: the
//! projection motion vectors come from, and which camera it was looking
//! through, so a camera cut is told once, to everything that keeps history
//! ([`helio_core::GpuCameraUniforms::cut_count`]).

use std::collections::HashMap;

/// Views kept at once (mono, two eyes and a few cameras a host alternates).
const MAX_VIEWS: usize = 16;

struct View {
    /// The view-projection it last uploaded, and the frame origin then.
    view_proj: glam::Mat4,
    origin: glam::DVec3,
    used: u64,
    identity: Option<[u64; 2]>,
    /// [`ViewHistory::cuts`] when it last uploaded.
    cuts: u32,
}

#[derive(Default)]
pub(crate) struct ViewHistory {
    views: HashMap<u32, View>,
    cuts: u32,
}

impl ViewHistory {
    /// The count every camera upload carries: it changes at each cut.
    pub(crate) fn cuts(&self) -> u32 {
        self.cuts
    }

    /// Starts a new shot: nothing before it is history.
    pub(crate) fn cut(&mut self) {
        self.cuts = self.cuts.wrapping_add(1);
    }

    /// The views `view_ids` are about to be drawn through `identity`: one
    /// that drew through another camera last is a cut (the XR eyes together,
    /// so both carry one count).
    pub(crate) fn follow(&mut self, view_ids: &[u32], identity: Option<[u64; 2]>) {
        let changed = view_ids
            .iter()
            .any(|id| self.views.get(id).is_some_and(|v| v.identity != identity));
        if changed {
            self.cut();
        }
    }

    /// The view's last projection and the origin it was in; `None` on its
    /// first frame and on the first after a cut.
    pub(crate) fn previous(&self, view_id: u32) -> Option<(glam::Mat4, glam::DVec3)> {
        self.views
            .get(&view_id)
            .filter(|v| v.cuts == self.cuts)
            .map(|v| (v.view_proj, v.origin))
    }

    /// What `view_id` uploaded this frame.
    pub(crate) fn record(
        &mut self,
        view_id: u32,
        view_proj: glam::Mat4,
        origin: glam::DVec3,
        identity: Option<[u64; 2]>,
        frame: u64,
    ) {
        let cuts = self.cuts;
        self.views.insert(
            view_id,
            View {
                view_proj,
                origin,
                used: frame,
                identity,
                cuts,
            },
        );
        while self.views.len() > MAX_VIEWS {
            let Some(oldest) = self
                .views
                .iter()
                .min_by_key(|(_, v)| v.used)
                .map(|(id, _)| *id)
            else {
                break;
            };
            self.views.remove(&oldest);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(history: &mut ViewHistory, view: u32, identity: Option<[u64; 2]>, x: f32) {
        history.follow(&[view], identity);
        history.record(
            view,
            glam::Mat4::from_translation(glam::Vec3::X * x),
            glam::DVec3::ZERO,
            identity,
            0,
        );
    }

    #[test]
    fn a_change_of_camera_is_a_cut_and_drops_the_previous_projection() {
        let mut history = ViewHistory::default();
        draw(&mut history, 0, Some([1, 0]), 1.0);
        let shot = history.cuts();
        history.follow(&[0], Some([1, 0]));
        assert_eq!(history.cuts(), shot, "the same camera moving is no cut");
        assert!(history.previous(0).is_some());

        history.follow(&[0], Some([2, 0]));
        assert_ne!(history.cuts(), shot);
        assert!(history.previous(0).is_none());
        draw(&mut history, 0, Some([2, 0]), 2.0);
        assert!(history.previous(0).is_some(), "history again from then on");

        let shot = history.cuts();
        history.follow(&[0], None);
        assert_ne!(history.cuts(), shot, "back to the host's own camera");
    }

    #[test]
    fn a_host_cut_drops_every_views_previous_projection() {
        let mut history = ViewHistory::default();
        draw(&mut history, 0, None, 1.0);
        history.cut();
        assert!(history.previous(0).is_none());
    }

    #[test]
    fn a_stereo_pair_changes_camera_with_one_cut() {
        let mut history = ViewHistory::default();
        for eye in [1, 2] {
            draw(&mut history, eye, Some([1, 0]), 1.0);
        }
        let shot = history.cuts();
        history.follow(&[1, 2], Some([2, 0]));
        assert_eq!(history.cuts(), shot + 1);
    }
}
