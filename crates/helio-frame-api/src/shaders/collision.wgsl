// Collision sources (`helio_frame_api::collision`): the scene's colliders as
// every effect reads them. A producer (physics) writes one
// `CollisionSource` per collider under `collision_sources`; a consumer
// places the rows meant for its effect with the frame's placement
// (`collision::table`) into `PlacedCollider` rows in the frame's space, then
// tests points against them with the helpers below. Include with
// `//!use frame_collision`; never copy these.

// A source row's words, and the word the consumers' gate reads.
const COLLISION_SOURCE_WORDS: u32 = 20u;
const COLLISION_EFFECTS_WORD: u32 = 0u;

// Shape kinds. 0 is no shape (an inert row); a kind a reader does not know
// (a later one) is inert too.
const COLLISION_SHAPE_NONE: u32 = 0u;
const COLLISION_SHAPE_BOX: u32 = 1u;
const COLLISION_SHAPE_SPHERE: u32 = 2u;
const COLLISION_SHAPE_CAPSULE: u32 = 3u;
const COLLISION_SHAPE_CYLINDER: u32 = 4u;
const COLLISION_SHAPE_CONE: u32 = 5u;
const COLLISION_SHAPE_LAST: u32 = 5u;

// Which effects may use a collider (the effects word's bits).
const COLLISION_EFFECT_FLUIDS: u32 = 1u;
const COLLISION_EFFECT_LIQUID_SURFACES: u32 = 2u;
const COLLISION_EFFECT_POINT_SIMULATIONS: u32 = 4u;
const COLLISION_EFFECT_SOUND: u32 = 8u;
const COLLISION_EFFECT_NAVIGATION: u32 = 16u;
const COLLISION_EFFECT_ALL: u32 = 0x80000000u;

// One collider as its producer wrote it, in its owner's space.
struct CollisionSource {
    // Which effects may use it (`COLLISION_EFFECT_*`); 0 is inert.
    effects: u32,
    // The physics layers it is a member of (bit i: layer i); 0 when the
    // producer resolves none.
    layers: u32,
    kind: u32,
    // The axis a capsule, cylinder or cone runs along: 0 X, 1 Y, 2 Z.
    axis: u32,
    // The shape's centre offset from the owner's origin. `w` is 0 when it and
    // `dims` are metres, 1 when the owner's scale makes them so.
    center: vec4<f32>,
    // A box's half extents; a sphere's radius in `x`; a capsule's, cylinder's
    // or cone's radius in `x` and full length along its axis in `y`.
    dims: vec4<f32>,
    // The velocity of the shape's centre in metres per second, world axes.
    linear_velocity: vec4<f32>,
    // Radians per second about each world axis.
    angular_velocity: vec4<f32>,
}

// One collider placed in the frame's space by `collision::PLACEMENT`.
struct PlacedCollider {
    // Three rows of the affine map taking a frame point into the shape's
    // local space (origin at the shape's centre, metres). For a cone on an
    // owner mirrored along it, it is a mirror too.
    inv0: vec4<f32>,
    inv1: vec4<f32>,
    inv2: vec4<f32>,
    // The shape's centre in the frame (`w` 0).
    centre: vec4<f32>,
    kind: u32,
    axis: u32,
    effects: u32,
    layers: u32,
    dims: vec4<f32>,
    linear_velocity: vec4<f32>,
    angular_velocity: vec4<f32>,
}

// A source row from its words.
fn collision_source_from_words(w: array<u32, 20>) -> CollisionSource {
    var s: CollisionSource;
    s.effects = w[0];
    s.layers = w[1];
    s.kind = w[2];
    s.axis = w[3];
    s.center = vec4<f32>(bitcast<f32>(w[4]), bitcast<f32>(w[5]), bitcast<f32>(w[6]), bitcast<f32>(w[7]));
    s.dims = vec4<f32>(bitcast<f32>(w[8]), bitcast<f32>(w[9]), bitcast<f32>(w[10]), bitcast<f32>(w[11]));
    s.linear_velocity = vec4<f32>(bitcast<f32>(w[12]), bitcast<f32>(w[13]), bitcast<f32>(w[14]), bitcast<f32>(w[15]));
    s.angular_velocity = vec4<f32>(bitcast<f32>(w[16]), bitcast<f32>(w[17]), bitcast<f32>(w[18]), bitcast<f32>(w[19]));
    return s;
}

// `source` in metres, on an owner of this scale. Every shape stays the kind it
// is: see `helio_frame_api::collision`.
fn collision_source_scaled(source: CollisionSource, scale: vec3<f32>) -> CollisionSource {
    var s = source;
    if s.center.w == 0.0 {
        return s;
    }
    s.center = vec4<f32>(s.center.xyz * scale, 0.0);
    let grown = abs(scale);
    if s.kind == COLLISION_SHAPE_BOX {
        s.dims = vec4<f32>(s.dims.xyz * grown, s.dims.w);
        return s;
    }
    if s.kind == COLLISION_SHAPE_SPHERE {
        s.dims.x *= max(grown.x, max(grown.y, grown.z));
        return s;
    }
    let along = collision_axis_vector(s.axis);
    let across = grown * (vec3<f32>(1.0) - along);
    let radius = s.dims.x * max(across.x, max(across.y, across.z));
    if s.kind == COLLISION_SHAPE_CAPSULE {
        s.dims.y = max((s.dims.y + 2.0 * s.dims.x) * dot(grown, along) - 2.0 * radius, 0.0);
    } else {
        s.dims.y *= dot(grown, along);
    }
    s.dims.x = radius;
    return s;
}

// Whether a collider with `effects` is meant for `effect`.
fn collision_applies(effects: u32, effect: u32) -> bool {
    return (effects & (effect | COLLISION_EFFECT_ALL)) != 0u;
}

// Whether `kind` is a shape this contract defines (others are inert).
fn collision_shape_known(kind: u32) -> bool {
    return kind != COLLISION_SHAPE_NONE && kind <= COLLISION_SHAPE_LAST;
}

// The unit vector of axis word `axis` (anything past 2 reads as Y).
fn collision_axis_vector(axis: u32) -> vec3<f32> {
    if axis == 0u {
        return vec3<f32>(1.0, 0.0, 0.0);
    }
    if axis == 2u {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return vec3<f32>(0.0, 1.0, 0.0);
}

// The signed distance from `x` (the shape's local space) to the shape:
// negative inside. Unknown kinds are never inside.
fn collision_shape_sdf(x: vec3<f32>, kind: u32, axis: u32, dims: vec3<f32>) -> f32 {
    if kind == COLLISION_SHAPE_BOX {
        let q = abs(x) - max(dims, vec3<f32>(0.0));
        return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
    }
    if kind == COLLISION_SHAPE_SPHERE {
        return length(x) - max(dims.x, 0.0);
    }
    if !collision_shape_known(kind) {
        return 3.0e38;
    }
    let a = collision_axis_vector(axis);
    let t = dot(x, a);
    let radial = x - a * t;
    let radius = max(dims.x, 0.0);
    let half_len = max(dims.y, 0.0) * 0.5;
    if kind == COLLISION_SHAPE_CAPSULE {
        let tc = clamp(t, -half_len, half_len);
        return length(radial - a * tc) - radius;
    }
    var r = radius;
    if kind == COLLISION_SHAPE_CONE {
        // The base at -half_len along the axis, the apex at +half_len. The
        // radius tapers linearly: a bound, exact on the surface's sign.
        r = radius * clamp((half_len - t) / max(dims.y, 1e-4), 0.0, 1.0);
    }
    let dr = length(radial) - r;
    let dz = abs(t) - half_len;
    return min(max(dr, dz), 0.0) + length(max(vec2<f32>(dr, dz), vec2<f32>(0.0)));
}

// `p` (a frame point) in the placed collider's local space.
fn placed_collider_local(c: PlacedCollider, p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(c.inv0.xyz, p) + c.inv0.w,
        dot(c.inv1.xyz, p) + c.inv1.w,
        dot(c.inv2.xyz, p) + c.inv2.w,
    );
}

// The signed distance (local units) from frame point `p` to the collider;
// an unplaced (zero) row is never inside.
fn placed_collider_sdf(c: PlacedCollider, p: vec3<f32>) -> f32 {
    return collision_shape_sdf(placed_collider_local(c, p), c.kind, c.axis, c.dims.xyz);
}

// The collider's velocity at frame point `p`: its centre's, plus its spin.
fn placed_collider_velocity(c: PlacedCollider, p: vec3<f32>) -> vec3<f32> {
    return c.linear_velocity.xyz + cross(c.angular_velocity.xyz, p - c.centre.xyz);
}
