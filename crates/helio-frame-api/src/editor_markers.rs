//! Editor markers: things an editor shows inside the 3D scene that are not
//! scene content, each a posed avatar (a head, a view plane, a laser and a name tag;
//! another participant's viewport camera in a shared editing session is the
//! first user).
//!
//! The host publishes the whole set as one payload ([`EDITOR_MARKERS`], a
//! view payload: it belongs to the viewport that shows it, never to the
//! scene) and withdraws it by publishing none; a marker is *not* an entity,
//! so it costs the scene nothing and a game never carries one. The editor-only
//! `helio.editor_markers` feature draws them over the final image
//! (`helio-pass-editor-markers`).
//!
//! How others do it: another engine's editor draws other users' viewports as
//! actor-less "avatar" proxies in the editor's own overlay layer (a mesh with a
//! billboard text component, depth-tested against the level); Unity's scene
//! view draws gizmos (a camera body plus its frustum) the same way, with
//! labels as screen-space handles. This is that: an overlay drawn from a small
//! host-published list, depth-tested against the scene's depth and dimmed,
//! not hidden, where the scene covers it.
//!
//! Bounds (what the pass allocates and draws, whatever the host publishes):
//! at most [`MAX_MARKERS`] markers, labels cut to [`MAX_LABEL_CHARS`]
//! printable ASCII characters (anything else draws as `?`; the engine's one
//! on-screen font is ASCII).

use helio_core::PayloadContract;

/// The most markers drawn; the nearest ones win when a host publishes more.
pub const MAX_MARKERS: usize = 32;

/// The most label characters drawn; a longer label is cut.
pub const MAX_LABEL_CHARS: usize = 32;

/// One marker: an avatar at a place, looking a way, in a color, with a name
/// tag above it.
#[derive(Clone, Debug, PartialEq)]
pub struct EditorMarker {
    /// Whoever the host keys markers by (a participant); the pass does not
    /// read it, so a host can tell its markers apart in tests and logs.
    pub id: u64,
    /// Where the camera is, in absolute world coordinates (f64: the pass
    /// rebases it onto the frame's origin).
    pub position: [f64; 3],
    /// Where it looks, as the editor's viewport camera turns: `yaw` about +Y
    /// with 0 looking down -Z (positive turns toward +X), `pitch` up from the
    /// horizon, both in radians.
    pub yaw: f32,
    pub pitch: f32,
    /// The tint, `0x00RRGGBB`: the view plane, the laser, the tag text and the
    /// head's rim.
    pub color: u32,
    /// The name on the tag.
    pub label: String,
}

/// The markers the host shows in one viewport ([`EDITOR_MARKERS`]'s payload).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EditorMarkers(pub Vec<EditorMarker>);

/// The host's markers for a viewport: publish an `Arc<EditorMarkers>` as a
/// view payload under this key (`Arc::new(markers)`; a new `Arc` is a change,
/// the same `Arc` is not).
pub const EDITOR_MARKERS: PayloadContract<EditorMarkers> = PayloadContract::new("editor_markers");

/// A label as the pass draws it: printable ASCII only (anything else becomes
/// `?`), at most [`MAX_LABEL_CHARS`] characters, none of them a control
/// character.
pub fn label_glyphs(label: &str) -> Vec<u8> {
    label
        .chars()
        .take(MAX_LABEL_CHARS)
        .map(|c| {
            if (' '..='~').contains(&c) {
                c as u8
            } else {
                b'?'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_are_ascii_and_bounded() {
        assert_eq!(label_glyphs("Ada"), b"Ada");
        assert_eq!(label_glyphs("Zo\u{eb}"), b"Zo?");
        assert_eq!(label_glyphs(&"x".repeat(100)).len(), MAX_LABEL_CHARS);
        assert!(label_glyphs("").is_empty());
    }
}
