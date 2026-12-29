//! The frame's values no kind of object owns: what the renderer and the
//! passes hand each other through value columns. A kind's own values live in
//! its crates' contracts.

use crate::graph::ports::{Buffer, Contract, Layout, Value};

/// The frame's coordinate-space table, one `mat4x4<f32>` a slot (slot 0 is the
/// world): the renderer sets it every frame for whatever places content by
/// space.
pub const COORDINATE_SPACES: Contract<Buffer> = Contract::buffer(
    "coordinate_spaces",
    Layout {
        id: "helio.coordinate_spaces",
        stride: 64,
    },
);
/// The last frame's [`COORDINATE_SPACES`], relative to this frame's world
/// origin (motion vectors). A slot that had another space, or none,
/// holds this frame's matrix.
pub const COORDINATE_SPACES_PREV: Contract<Buffer> = Contract::buffer(
    "coordinate_spaces_prev",
    Layout {
        id: "helio.coordinate_spaces",
        stride: 64,
    },
);

/// The viewport guides of the frame's view, as its host shows them: set by
/// the renderer every frame for whatever draws guides of its own (a flat
/// world's grid). Outside an editor the grid is shown and there is no step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EditorGuides {
    /// Whether guide grids are drawn.
    pub grid: bool,
    /// The editor's translation snap step in world units (0: none).
    pub grid_step: f32,
}

impl Default for EditorGuides {
    fn default() -> Self {
        Self::of(false, false, false, 0.0)
    }
}

impl EditorGuides {
    /// The guides of a frame: a game shows its grids as authored and has no
    /// snap step; an editor shows them unless the user (`shown`) or a capture
    /// (`visible`) turned them off.
    pub fn of(editor: bool, shown: bool, visible: bool, step: f32) -> Self {
        if editor {
            Self {
                grid: shown && visible,
                grid_step: step,
            }
        } else {
            Self {
                grid: true,
                grid_step: 0.0,
            }
        }
    }
}

pub const EDITOR_GUIDES: Contract<Value<EditorGuides>> =
    Contract::<Value<EditorGuides>>::value("editor_guides", "helio.editor_guides").with_blank();

/// A value that changes whenever what this frame draws into depth changes for
/// a reason `camera_generation` and the scene signature do not capture:
/// chiefly GPU to CPU readback latency (objects uploaded before the first
/// frame start drawing once their draw counts reach the CPU).
///
/// Not a promise that depth holds still while it does: virtual geometry,
/// impostors and plants reach depth without contributing, so nothing may keep
/// work derived from a depth by it (the Hi-Z pyramid did, and froze). Depth
/// producers declare it with `Io::contribute` and publish
/// [`fold_depth_draws`] of what they read.
pub const DEPTH_DRAW_SIGNATURE: Contract<Value<u64>> =
    Contract::<Value<u64>>::value("depth_draw_signature", "helio.depth_draws").with_blank();

/// `signature` with `value` folded in. Order-independent, so any number of
/// depth producers contribute.
pub fn fold_depth_draws(signature: u64, value: u64) -> u64 {
    let mut h = value.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    signature.wrapping_add(h ^ (h >> 29))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_game_shows_grids_without_a_snap_step_and_an_editor_follows_the_toggle() {
        let game = EditorGuides::of(false, false, false, 2.0);
        assert_eq!((game.grid, game.grid_step), (true, 0.0));
        assert!(EditorGuides::of(true, true, true, 2.0).grid);
        assert!(
            !EditorGuides::of(true, false, true, 2.0).grid,
            "toggled off"
        );
        assert!(!EditorGuides::of(true, true, false, 2.0).grid, "a capture");
        assert_eq!(EditorGuides::of(true, true, true, 2.0).grid_step, 2.0);
    }

    #[test]
    fn depth_draws_fold_order_independently() {
        let a = fold_depth_draws(fold_depth_draws(0, 1), 2);
        assert_eq!(a, fold_depth_draws(fold_depth_draws(0, 2), 1));
        assert_ne!(a, 0);
    }
}
