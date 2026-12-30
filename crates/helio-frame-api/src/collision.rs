//! Collision sources: the scene's colliders as every effect reads them.
//!
//! One producer (physics) writes one [`CollisionSourceRow`] per collider
//! under [`COLLISION_SOURCES`], keyed like every component row by the
//! collider's instance, in its owner's space. Any effect that reacts to
//! colliders (a medium flowing around them, a liquid surface pushed by them,
//! simulated points bouncing off them, sound occluded by them, agents
//! steering round them) reads the same rows: it builds a [`table`] in its own
//! row join, which places the rows meant for it ([`effects`]) at their
//! owners into [`PlacedCollider`]s in the frame's space, and tests points
//! with the [`SNIPPET`]'s helpers. Neither side names the other; with no
//! producer the source buffer is absent and a consumer's table places
//! nothing.
//!
//! # The source row (20 words, 80 bytes)
//!
//! | Words | Field | Meaning |
//! |---|---|---|
//! | 0 | `effects` | which effects may use the collider ([`effects`]); 0 is inert. The consumers' gate word ([`EFFECTS_WORD`]) |
//! | 1 | `layers` | the physics layers it is a member of (bit `i`: layer `i`); 0 when the producer resolves none |
//! | 2 | `kind` | the [`shape`] kind; [`shape::NONE`] or one a reader does not know is inert |
//! | 3 | `axis` | the [`axis`] a capsule, cylinder or cone runs along |
//! | 4..7 | `center` | the shape's centre offset from its owner's origin, in the owner's space; `w` is [`METRES`] or [`OWNER_SCALE`] |
//! | 8..11 | `dims` | a box's half extents; a sphere's radius in `x`; a capsule's, cylinder's or cone's radius in `x` and full length along its axis in `y` (`w` 0) |
//! | 12..15 | `linear_velocity` | the velocity of the shape's centre, m/s, world axes (`w` 0); zero for a collider no body moves |
//! | 16..19 | `angular_velocity` | rad/s about each world axis (`w` 0) |
//!
//! A shape is where physics simulates it: at its owner's position and
//! rotation. Its offset and sizes are metres whatever its owner's scale,
//! unless the row says [`OWNER_SCALE`]: then the placement scales them, so a
//! producer need not know the owner. A shape stays the kind it is: a sphere
//! takes the largest of the three, a capsule, cylinder or cone the one along
//! it for its length (a capsule's from tip to tip) and the larger of the
//! other two for its radius. The velocity at a point `p` of the shape is
//! `linear + angular × (p − centre)`.
//!
//! Edge softness and push strength are not here: they are how a medium
//! responds to a wall, not what the wall is, so each consumer keeps its own.
//!
//! # Growing the contract
//!
//! A new shape kind takes the next value after [`shape::LAST`], and readers
//! that predate it treat it as inert (the placement places only kinds it
//! knows). A convex hull or triangle mesh collider has no compact form here
//! yet; its producer writes no row (or an inert one) until a kind with its
//! own data (a hull's planes in a side buffer, a signed distance brick) is
//! added. A new effect takes the next free bit of [`effects`]; bits 5..=30
//! are free, and [`effects::ALL`] stays the last.
//!
//! # Cost
//!
//! The producer writes a row when a collider changes, and its velocity words
//! only while its body is awake: nothing for static or sleeping colliders.
//! A consumer's table is re-derived only when the sources, the owners'
//! transforms or their generations change (one GPU dispatch, packed into the
//! consumer's capacity); a frame where nothing moved costs a signature
//! compare. No consumer, no table: nothing is built.

use helio_core::BufferContract;
use helio_scene_join::{BufferKey, Placement, RowTable};

/// The buffer collision source rows live in.
pub const COLLISION_SOURCES: BufferContract<CollisionSourceRow> =
    BufferContract::new("collision_sources");

/// A source row's words.
pub const SOURCE_WORDS: u32 = 20;
/// A source row's byte size.
pub const SOURCE_ROW_BYTES: u64 = SOURCE_WORDS as u64 * 4;
/// The source word a consumer's gate reads: the effects mask.
pub const EFFECTS_WORD: u32 = 0;

/// `center`'s `w`: the row's offset and sizes are metres.
pub const METRES: f32 = 0.0;
/// `center`'s `w`: they are in the owner's own units, and its scale makes them
/// metres.
pub const OWNER_SCALE: f32 = 1.0;

/// The shape kinds a source row's `kind` word may hold. A reader treats
/// [`NONE`](shape::NONE) and any kind past [`LAST`](shape::LAST) as inert.
pub mod shape {
    /// No shape: the row is inert.
    pub const NONE: u32 = 0;
    pub const BOX: u32 = 1;
    pub const SPHERE: u32 = 2;
    pub const CAPSULE: u32 = 3;
    pub const CYLINDER: u32 = 4;
    /// The base at `-length/2` along the axis, the apex at `+length/2`.
    pub const CONE: u32 = 5;
    /// The last kind this contract defines.
    pub const LAST: u32 = CONE;

    /// Whether `kind` is a shape the contract defines.
    pub const fn is_known(kind: u32) -> bool {
        kind != NONE && kind <= LAST
    }
}

/// The values of a row's `axis` word, in the owner's space.
pub mod axis {
    pub const X: u32 = 0;
    pub const Y: u32 = 1;
    pub const Z: u32 = 2;
}

/// Which effects may use a collider: the bits of a row's `effects` word.
/// A consumer places a row when it has the consumer's bit or [`ALL`].
pub mod effects {
    /// Participating media and fluid simulations: smoke, mist, gases and
    /// liquids flow around the collider and are pushed by it.
    pub const FLUIDS: u32 = 1 << 0;
    /// Liquid surfaces (waves and wakes on a body of liquid).
    pub const LIQUID_SURFACES: u32 = 1 << 1;
    /// Simulated points (sparks, debris, spray) collide with it.
    pub const POINT_SIMULATIONS: u32 = 1 << 2;
    /// Sound is occluded and reflected by it.
    pub const SOUND: u32 = 1 << 3;
    /// Navigation and agent avoidance treat it as an obstacle.
    pub const NAVIGATION: u32 = 1 << 4;
    /// Every effect, including ones added later.
    pub const ALL: u32 = 1 << 31;

    /// Whether a row with `mask` is meant for `effect`.
    pub const fn applies(mask: u32, effect: u32) -> bool {
        mask & (effect | ALL) != 0
    }
}

/// One collider as its producer writes it (see the module's table). Every
/// field is a scalar or a 4-vector, so the WGSL struct (`CollisionSource`)
/// lands on the same offsets.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CollisionSourceRow {
    pub effects: u32,
    pub layers: u32,
    pub kind: u32,
    pub axis: u32,
    pub center: [f32; 4],
    pub dims: [f32; 4],
    pub linear_velocity: [f32; 4],
    pub angular_velocity: [f32; 4],
}

/// One collider placed in the frame's space by [`PLACEMENT`] (32 words);
/// a zero row is unplaced (its `kind` is [`shape::NONE`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PlacedCollider {
    /// Three rows of the affine map taking a frame point into the shape's
    /// local space (its origin at the shape's centre).
    pub inv: [[f32; 4]; 3],
    /// The shape's centre in the frame (`w` 0).
    pub centre: [f32; 4],
    pub kind: u32,
    pub axis: u32,
    pub effects: u32,
    pub layers: u32,
    pub dims: [f32; 4],
    /// The velocity of the shape's centre (m/s, world axes; `w` 0).
    pub linear_velocity: [f32; 4],
    /// Rad/s about each world axis (`w` 0).
    pub angular_velocity: [f32; 4],
}

/// A placed row's words.
pub const PLACED_WORDS: u32 = 32;

impl PlacedCollider {
    /// `p` (a frame point) in the shape's local space.
    pub fn local(&self, p: [f32; 3]) -> [f32; 3] {
        self.inv
            .map(|r| r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3])
    }

    /// Whether the row holds a shape (a zero row is unplaced).
    pub fn is_placed(&self) -> bool {
        shape::is_known(self.kind)
    }
}

/// Marker opting a shader into [`SNIPPET`].
pub const MARKER: &str = "//!use frame_collision";
/// The rows' WGSL structs, kinds, effect bits and point tests
/// (`collision_source_scaled`, `collision_shape_sdf`, `placed_collider_sdf`, `placed_collider_velocity`).
pub const SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(MARKER, "shaders/collision.wgsl");

/// The frame's placement of source rows: each at its owner's transform into
/// a [`PlacedCollider`]. A consumer uses it through [`table`].
pub const PLACEMENT: Placement = Placement::new(
    "frame_collision_sources",
    concat!(
        include_str!("shaders/collision.wgsl"),
        "\n",
        include_str!("shaders/collision_place.wgsl")
    ),
)
.from_owner();

/// A consumer's table of placed colliders: the source rows meant for
/// `effect` (one of [`effects`]; rows marked [`effects::ALL`] too), placed
/// into the first `capacity` rows of the [`PlacedCollider`] buffer `key`.
/// Hidden owners still collide: visibility is not physics'.
pub fn table(label: &'static str, key: BufferKey, effect: u32, capacity: u32) -> RowTable {
    RowTable::new(
        label,
        key,
        COLLISION_SOURCES.key(),
        SOURCE_ROW_BYTES,
        PLACED_WORDS,
        0,
    )
    .placed_by(PLACEMENT)
    .gated_on_bits(EFFECTS_WORD, effect | effects::ALL)
    .packed(capacity)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_have_their_documented_sizes() {
        assert_eq!(
            std::mem::size_of::<CollisionSourceRow>() as u64,
            SOURCE_ROW_BYTES
        );
        assert_eq!(
            BufferContract::<CollisionSourceRow>::ROW_BYTES,
            SOURCE_ROW_BYTES
        );
        assert_eq!(
            std::mem::size_of::<PlacedCollider>(),
            PLACED_WORDS as usize * 4
        );
        assert_eq!(
            std::mem::offset_of!(CollisionSourceRow, effects),
            EFFECTS_WORD as usize * 4
        );
        assert_eq!(std::mem::offset_of!(PlacedCollider, kind), 16 * 4);
    }

    #[test]
    fn unknown_kinds_and_other_effects_are_inert() {
        assert!(!shape::is_known(shape::NONE));
        assert!(shape::is_known(shape::BOX) && shape::is_known(shape::CONE));
        assert!(!shape::is_known(shape::LAST + 1));
        assert!(effects::applies(effects::FLUIDS, effects::FLUIDS));
        assert!(!effects::applies(effects::SOUND, effects::FLUIDS));
        assert!(effects::applies(effects::ALL, effects::NAVIGATION));
        assert!(!effects::applies(0, effects::FLUIDS));
        assert!(!PlacedCollider::default().is_placed());
    }

    #[test]
    fn a_consumers_table_reads_the_contracts_buffer() {
        let table = table("t", BufferKey::of("placed"), effects::FLUIDS, 8);
        assert_eq!(table.key(), BufferKey::of("placed"));
    }
}
