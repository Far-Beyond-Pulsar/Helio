//! The editor's selection, as the frame sees it: which objects are selected
//! (a row per object, written by the host) and the mask every kind draws its
//! selected geometry into ([`crate::Phase::SelectionMask`]), which the
//! selection outline composites over the final image.
//!
//! How others do it: another engine draws selected primitives into custom depth (a
//! second depth target holding only them) and its editor composite detects
//! the mask's edges, dimming the parts the scene's depth hides. The mask here
//! is that custom depth, filled through a draw phase so the frame names no
//! kind: each kind that can be selected draws its own selected geometry, as
//! it draws its shadow casters.

use helio_core::graph::ports::{Contract, Tag, Texture, TextureType};
use helio_core::BufferContract;

/// One row per object entity (its index): non-zero while the object is
/// selected. A kind joins its drawn rows to their owning object to read it;
/// rows past the end, and objects never selected, read as not selected.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ObjectSelectedRow {
    pub selected: u32,
}

/// The host's selection rows ([`ObjectSelectedRow`]), keyed by object entity.
pub const OBJECT_SELECTED: BufferContract<ObjectSelectedRow> =
    BufferContract::new("object_selected");

/// The selected geometry's depth (`Depth32Float`, the internal resolution,
/// reversed Z like the scene's, cleared to [`helio_core::depth::CLEAR`]):
/// [`crate::Phase::SelectionMask`]'s attachment. Drawers write it with the
/// view's projection **without** the temporal jitter (`jitter_frame.xy`), so
/// the outline drawn from it holds still while the scene resolves
/// temporally.
pub const MASK_DEPTH: Contract<Texture> = Contract::texture(
    "selection_depth",
    TextureType::internal(wgpu::TextureFormat::Depth32Float).tag(Tag::Depth),
);

/// One row per object entity: the outline color (`0x80RRGGBB`) while another
/// participant of a shared editing session has the object selected, 0
/// otherwise. A kind reads it with [`OBJECT_SELECTED`]: the object is in the
/// mask when either is set, and the mask records which.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ObjectRemoteSelectedRow {
    pub color: u32,
}

/// The host's remote selection rows ([`ObjectRemoteSelectedRow`]).
pub const OBJECT_REMOTE_SELECTED: BufferContract<ObjectRemoteSelectedRow> =
    BufferContract::new("object_remote_selected");

/// Who selected what the mask holds (`R32Uint`, as [`MASK_DEPTH`] in size,
/// cleared to 0), written by every drawer next to the depth: 1 where the
/// local selection is drawn, otherwise the remote row's `0x80RRGGBB`. The
/// nearest selected surface wins, as in the depth. The outline takes its
/// color from it.
pub const MASK_OWNER: Contract<Texture> = Contract::texture(
    "selection_owner",
    TextureType::internal(wgpu::TextureFormat::R32Uint).tag(Tag::SurfaceId),
);

/// The mask value for an object with these rows: the local selection wins.
/// (WGSL drawers do the same: `select(remote, 1u, local != 0u)`.)
pub const fn mask_value(local: u32, remote: u32) -> u32 {
    if local != 0 {
        1
    } else {
        remote
    }
}
