//! The views a frame renders, as a node sees them when it builds
//! (`helio_core::view`).
//!
//! A graph renders one view: the frame's camera or a capture (a planar
//! reflection, into its requester's target). The graph's builder supplies
//! the [`ViewDescription`] as a setting; a drawer reads it here and bakes the
//! view's facts into what it builds:
//!
//! - its winding ([`front_face`]): a mirrored view flips front faces;
//! - its clip ([`clipped`]): a pipeline built for a clipped view discards
//!   what the camera's clip plane cuts (the prelude's `helio_view_clipped`;
//!   [`CLIP_CONSTANT`] is the override that compiles it in), so the primary
//!   view keeps early depth.

use helio_feature_api::BuildEnv;

pub use helio_core::view::{
    ViewBudget, ViewContext, ViewDescription, ViewKind, ViewRequest, VIEW_CLIPPED, VIEW_MIRRORED,
};

/// The scene row a host picked for one view (the lens or camera post-process
/// of the object the view's camera is on), published to the pass that reads
/// those rows as a payload. The pass applies it only to that view, and only
/// while the row is enabled; without one, or otherwise, it matches rows by
/// view id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectedRow {
    pub view_id: u32,
    pub row: u32,
}

/// What the frame does to its finished world image, before what is drawn on
/// the screen over the world (HUD, subtitles, screen widgets): a dissolve from
/// an image shown before, then a fade to a colour. A host publishes it for a
/// frame under [`VIEW_TRANSITION`]; without one, or with both weights 0, the
/// frame pays nothing. It does not need the tone map.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ViewTransition {
    /// The colour faded to, linear RGB.
    pub fade_color: [f32; 3],
    /// The fade's weight: 0 none, 1 only the colour.
    pub fade: f32,
    /// The weight of the held image over this frame's: 0 none, 1 only the
    /// held image.
    pub dissolve: f32,
    /// Which image a dissolve mixes from. The first frame published with
    /// `dissolve` above 0 and a new `hold` is held as it is drawn (the host
    /// draws the outgoing view in it); later frames with the same `hold` mix
    /// that image over their own. A dissolve of weight 0 releases it.
    pub hold: u64,
}

/// The frame's [`ViewTransition`].
pub const VIEW_TRANSITION: helio_core::PayloadContract<ViewTransition> =
    helio_core::PayloadContract::new("view_transition");

/// The view the graph being built renders: the primary view unless its
/// builder says otherwise.
pub fn view_of(env: &BuildEnv<'_>) -> ViewDescription {
    env.setting::<ViewDescription>()
        .copied()
        .unwrap_or(ViewDescription::PRIMARY)
}

/// The front face a drawer's pipelines use in the graph being built.
pub fn front_face(env: &BuildEnv<'_>) -> wgpu::FrontFace {
    view_of(env).front_face()
}

/// Whether the graph being built renders a clipped view: its drawers test
/// the camera's clip plane.
pub fn clipped(env: &BuildEnv<'_>) -> bool {
    view_of(env).clipped
}

/// Whether the renderer configuration expects secondary capture views (for
/// example, planar reflections) that read the primary frame's shared
/// resources (such as the shadow atlas). Set by the graph builder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CapturesEnabled(pub bool);

/// Whether secondary capture views are enabled in this graph build.
pub fn captures_enabled(env: &BuildEnv<'_>) -> bool {
    env.setting::<CapturesEnabled>().is_some_and(|flag| flag.0)
}

/// The WGSL override constant a drawer's shader gates its clip test on:
/// `override HELIO_VIEW_CLIP: bool = false;` and
/// `if HELIO_VIEW_CLIP && helio_view_clipped(camera.view_info.y, camera.clip_plane, world_pos) { discard; }`.
pub const CLIP_CONSTANT: &str = "HELIO_VIEW_CLIP";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mirrored_view_flips_winding_and_the_primary_does_not() {
        assert_eq!(ViewDescription::PRIMARY.front_face(), wgpu::FrontFace::Ccw);
        let mirrored = ViewDescription {
            kind: ViewKind::Capture,
            mirrored: true,
            clipped: true,
            depth: 1,
        };
        assert_eq!(mirrored.front_face(), wgpu::FrontFace::Cw);
        assert_eq!(mirrored.flags(), VIEW_MIRRORED | VIEW_CLIPPED);
    }
}
