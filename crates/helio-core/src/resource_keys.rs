//! Canonical names for cross-pass frame resources.
//!
//! The render graph intentionally remains open-ended: individual passes can
//! publish private resources without changing `helio-core`.  These names are
//! the small set of frame contracts no kind of object owns; a kind's keys
//! (material textures, shadow matrices, baked lightmaps, portal views) live
//! in its own crates.  The string constants are useful when inspecting graph state;
//! the generic helpers preserve the type marker required by [`ResourceKey`]
//! without making core depend on any pass crate.

use crate::{ResourceKey, ResourceRegistry};

/// The scene depth: the graph-owned depth target the executor resolves
/// [`crate::graph::AttachmentSlot::Depth`] to (the frame's G-buffer depth,
/// `helio_frame_api::gbuffer::DEPTH`).
pub const DEPTH: &str = "depth";
/// The texture behind the graph's depth target (`&wgpu::Texture`), for what
/// copies it (the Hi-Z pyramid): the renderer's for the frame's own view, a
/// view request's for a secondary view (`crate::view`).
pub const DEPTH_TEXTURE: &str = "depth_texture";
/// Current coordinate-space table published for culling and geometry passes.
pub const COORDINATE_SPACES: &str = "coordinate_spaces";
/// Previous-frame coordinate-space table, when exposed as an independent resource.
pub const COORDINATE_SPACES_PREV: &str = "coordinate_spaces_prev";
/// Per-frame environment values shared by lighting passes.
pub const RENDER_ENVIRONMENT: &str = "render_environment";
/// What this frame draws into depth; see [`depth_draw_signature`].
pub const DEPTH_DRAW_SIGNATURE: &str = "depth_draw_signature";
/// What a host's editor shows of its viewport guides; see [`EditorGuides`].
pub const EDITOR_GUIDES: &str = "editor_guides";

/// The viewport guides of the frame's view, as its host shows them: published
/// by the renderer every frame for whatever draws guides of its own (a flat
/// world's grid). Outside an editor the grid is shown and there is no step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EditorGuides {
    /// Whether guide grids are drawn.
    pub grid: bool,
    /// The editor's translation snap step in world units (0: none).
    pub grid_step: f32,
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

/// Returns the frame's [`EditorGuides`] key.
#[inline]
pub const fn editor_guides() -> ResourceKey<EditorGuides> {
    ResourceKey::new(EDITOR_GUIDES)
}

/// Returns the canonical coordinate-space contract key for `T`.
#[inline]
pub const fn coordinate_spaces<T>() -> ResourceKey<T> {
    ResourceKey::new(COORDINATE_SPACES)
}

/// Returns the canonical previous-coordinate-space contract key for `T`.
#[inline]
pub const fn coordinate_spaces_prev<T>() -> ResourceKey<T> {
    ResourceKey::new(COORDINATE_SPACES_PREV)
}

/// Returns the canonical render-environment contract key for `T`.
#[inline]
pub const fn render_environment<T>() -> ResourceKey<T> {
    ResourceKey::new(RENDER_ENVIRONMENT)
}

/// Returns the frame's depth-draw signature key.
///
/// A value that changes whenever what this frame draws into depth changes for
/// a reason `camera_generation` and the SceneDB content signature do not
/// capture -- chiefly GPU->CPU readback latency: objects uploaded before the
/// first frame only start drawing once their draw counts reach the CPU, frames
/// later, with camera and scene unchanged throughout.
///
/// Not a promise that depth holds still while it does: virtual geometry,
/// impostors and plants reach depth without contributing, so nothing may keep
/// work derived from a depth by it (the Hi-Z pyramid did, and froze). Depth
/// producers contribute with [`fold_depth_draw_signature`]; readers declare
/// [`DEPTH_DRAW_SIGNATURE`] in `reads()` so they run after every producer.
#[inline]
pub const fn depth_draw_signature() -> ResourceKey<u64> {
    ResourceKey::new(DEPTH_DRAW_SIGNATURE)
}

/// Folds `value` into this frame's [`depth_draw_signature`]. Order-independent,
/// so any number of depth producers can contribute.
pub fn fold_depth_draw_signature(
    registry: &mut ResourceRegistry<'_>,
    value: u64,
    writer: &'static str,
) {
    let mut h = value.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let sum = registry.get(depth_draw_signature()).unwrap_or(0);
    registry.write(
        depth_draw_signature(),
        sum.wrapping_add(h ^ (h >> 29)),
        writer,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_names_are_stable() {
        assert_eq!(coordinate_spaces::<u32>().name(), "coordinate_spaces");
        assert_eq!(
            coordinate_spaces_prev::<u32>().name(),
            "coordinate_spaces_prev"
        );
        assert_eq!(render_environment::<u32>().name(), "render_environment");
        assert_eq!(depth_draw_signature().name(), DEPTH_DRAW_SIGNATURE);
    }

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
    fn depth_draw_signature_folds_order_independently() {
        let mut a = ResourceRegistry::empty();
        fold_depth_draw_signature(&mut a, 1, "a");
        fold_depth_draw_signature(&mut a, 2, "b");
        let mut b = ResourceRegistry::empty();
        fold_depth_draw_signature(&mut b, 2, "b");
        fold_depth_draw_signature(&mut b, 1, "a");
        assert_eq!(a.get(depth_draw_signature()), b.get(depth_draw_signature()));
        assert_ne!(a.get(depth_draw_signature()), Some(0));
    }
}
