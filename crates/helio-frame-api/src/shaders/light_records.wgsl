// The frame's light records and tree nodes (`helio_frame_api::rays::
// light_samples`, `//!use frame_light_records`, with `//!use
// frame_ray_stream` and `//!use frame_light_samples`): what every kind of
// light publishes for the frame's light tree, and the importance a point
// gives a bound of lights (Conty Estevez and Kulla, "Importance sampling of
// many lights with adaptive tree splitting", HPG 2018, in pbrt-v4's form).
// Pure functions over rows: a kind writing its records, the tree's build and
// a bottom-level tree a kind descends itself use them alike. The choice over
// the frame's tree is `//!use frame_light_tree`.

// One light as the tree sees it, frame space. `lo`, `hi`: a box holding the
// light's emitting shape (a point light's is its position). `power`: its
// axial intensity's luminance (candela; a directional light: its
// illuminance in lux), so a point's importance is the irradiance it could
// get. `range`: how far from its centre it reaches (no light past it;
// `LIGHT_RECORD_FAR` for none). `axis`: its emission axis (`scene_pack_unit`;
// a directional light: toward it). `cones`: the cosines of its normal cone's
// half-angle (low half) and of its emission spread past it (high half), two
// f16 rounded down (`light_record_cones`). `light`: the sampler's number in
// bits 28..32 and its stable id below (`light_id`). `info`: flags bits 0..8
// (`LIGHT_RECORD_*`; 32 is the tree's own, on its copies), the coordinate
// space slot it was authored in bits 8..16. A record of power 0 is no light
// and its other words say nothing. 48 bytes.
struct LightRecord {
    lo: vec3<f32>,
    power: f32,
    hi: vec3<f32>,
    range: f32,
    axis: u32,
    cones: u32,
    light: u32,
    info: u32,
}

// A delta light (no extent: a ray never meets it).
const LIGHT_RECORD_DELTA: u32 = 1u;
// It emits from both faces of its axis (a two-sided rect or disk).
const LIGHT_RECORD_TWO_SIDED: u32 = 2u;
// A directional light: no position, its `cones` low half the cosine of its
// disc's angular radius.
const LIGHT_RECORD_INFINITE: u32 = 4u;
// The root of a bottom-level tree its sampler descends (an emitting mesh's
// triangles); its stable id names that tree to the sampler.
const LIGHT_RECORD_INSTANCE: u32 = 8u;
// Infinite light handled directly by the direct pass's infinite-light budget
// (skipped when `LIGHT_QUERY_NO_DIRECT_INFINITE` is set on the query).
const LIGHT_RECORD_DIRECT_INFINITE: u32 = 16u;
const LIGHT_RECORD_FAR: f32 = 3.0e38;

// The frame's light tree: nodes over the finite records (`LightTreeNode`,
// 64 bytes, the bounds of everything below). Internal: `first` and `second`
// its children's node indices. A leaf (`second` has `LIGHT_TREE_LEAF`): one
// record, `first` its light id, `second`'s low bits its record index.
// `parent`: the node above (`LIGHT_TREE_NONE` at the root and at an infinite
// leaf). `info`: flags bits 0..8 as a record's (two-sided if any below is),
// the node's depth bits 8..16. `spaces`: a 64-bit mask of the space slots
// below (slot 63 and up share bit 63).
struct LightTreeNode {
    lo: vec3<f32>,
    power: f32,
    hi: vec3<f32>,
    range: f32,
    axis: u32,
    cones: u32,
    first: u32,
    second: u32,
    parent: u32,
    info: u32,
    spaces: vec2<u32>,
}

// The tree's counts (`LIGHT_TREE_INFO`). `finite`: leaves under `root`, at
// nodes `leaf_base` up; `infinite`: leaves after them (`leaf_base + finite`
// up). `records`: the record slots of every sampler (`bases`: sampler
// number s's first slot is `bases[s / 4][s % 4]`). `builds`, `refits`,
// `shifts`: how many times the tree was built, refitted and shifted;
// `depth`: the deepest internal node of the last build; `set_changes`: how
// many times a light was taken where its slot held no place for it (the tree
// is rebuilt after one); `updates`: frames the tree did any work. 112 bytes.
struct LightTreeInfo {
    finite: u32,
    infinite: u32,
    root: u32,
    leaf_base: u32,
    records: u32,
    builds: u32,
    refits: u32,
    shifts: u32,
    depth: u32,
    set_changes: u32,
    updates: u32,
    _pad: u32,
    bases: array<vec4<u32>, 4>,
}

const LIGHT_TREE_LEAF: u32 = 0x80000000u;
const LIGHT_TREE_NONE: u32 = 0xffffffffu;
// How far a packed axis can be from the unit vector it packed (radians,
// bounded above `scene_pack_unit`'s 16 bits a component): a cone widened by
// it holds every direction the unpacked axis stands for.
const LIGHT_RECORD_AXIS_SLACK: f32 = 2e-4;

// The f16 bits of the largest half-float not above `x`.
fn light_record_f16_down(x: f32) -> u32 {
    var b = pack2x16float(vec2<f32>(x, 0.0)) & 0xffffu;
    if unpack2x16float(b).x > x {
        if (b & 0x8000u) == 0u {
            b = select(0x8001u, b - 1u, b > 0u);
        } else {
            b = b + 1u;
        }
    }
    return b;
}

// `cones` of a record: the normal cone's half-angle cosine `cos_o` widened by
// the axis's packing, and the emission spread's `cos_e`, each rounded down
// (a wider cone: the bound stays a bound).
fn light_record_cones(cos_o: f32, cos_e: f32) -> u32 {
    let theta_o = min(acos(clamp(cos_o, -1.0, 1.0)) + LIGHT_RECORD_AXIS_SLACK, 3.14159265);
    return light_record_f16_down(cos(theta_o)) | (light_record_f16_down(clamp(cos_e, -1.0, 1.0)) << 16u);
}

fn light_record_cos_o(cones: u32) -> f32 {
    return unpack2x16float(cones).x;
}

fn light_record_cos_e(cones: u32) -> f32 {
    return unpack2x16float(cones).y;
}

// A record's `info`: its flags and its space slot.
fn light_record_info(flags: u32, slot: u32) -> u32 {
    return (flags & 0xffu) | ((slot & 0xffu) << 8u);
}

fn light_record_flags(info: u32) -> u32 {
    return info & 0xffu;
}

fn light_record_slot(info: u32) -> u32 {
    return (info >> 8u) & 0xffu;
}

// The space mask bit of slot `slot`.
fn light_tree_space_bits(slot: u32) -> vec2<u32> {
    let bit = min(slot, 63u);
    return select(vec2<u32>(0u, 1u << (bit - 32u)), vec2<u32>(1u << bit, 0u), bit < 32u);
}

// A node's leaf of record `index` holding `r` (no parent yet).
fn light_tree_leaf(r: LightRecord, index: u32) -> LightTreeNode {
    return LightTreeNode(r.lo, r.power, r.hi, r.range, r.axis, r.cones, r.light, LIGHT_TREE_LEAF | index, LIGHT_TREE_NONE, light_record_flags(r.info), light_tree_space_bits(light_record_slot(r.info)));
}

// cos(max(a - b, 0)) from the sines and cosines of `a` and `b` in [0, pi].
fn light_cos_sub_clamped(sin_a: f32, cos_a: f32, sin_b: f32, cos_b: f32) -> f32 {
    if cos_a > cos_b { return 1.0; }
    return cos_a * cos_b + sin_a * sin_b;
}

// sin(max(a - b, 0)).
fn light_sin_sub_clamped(sin_a: f32, cos_a: f32, sin_b: f32, cos_b: f32) -> f32 {
    if cos_a > cos_b { return 0.0; }
    return sin_a * cos_b - cos_a * sin_b;
}

// Whether a query space word sees anything below a node of space mask `spaces`.
fn light_tree_sees_space(space_flags: u32, spaces: vec2<u32>) -> bool {
    let space = space_flags & 0xffffu;
    if space == SCENE_SPACE_ANY { return true; }
    let bits = light_tree_space_bits(space - 1u);
    return any((spaces & bits) != vec2<u32>(0u));
}

// Whether query `q`'s space sees anything below a node of space mask `spaces`.
fn light_tree_sees(q: LightQuery, spaces: vec2<u32>) -> bool {
    return light_tree_sees_space(q.space, spaces);
}

// The importance query `q` gives a node (a bound of lights): an upper bound
// of the irradiance its lights could bring to the point, by Conty-Kulla's
// terms: the power over the squared distance to the bounds' centre (no
// closer than their bounding sphere), the emission cone's cosine toward the
// point and the point's own cosine toward the bounds, each widened by the
// angle the bounds subtend. Zero where no light below can reach the point:
// past every range (from the bounds), wholly outside every emission cone,
// wholly behind a one-sided point, of a space the query does not see. So a
// light that brings the point anything has a nonzero importance at every
// node above it: a choice by importance is unbiased.
fn light_tree_importance(q: LightQuery, n: LightTreeNode) -> f32 {
    if !(n.power > 0.0) || !light_tree_sees(q, n.spaces) { return 0.0; }
    let flags = light_record_flags(n.info);
    let any_side = (q.space & LIGHT_QUERY_ANY_SIDE) != 0u;
    if (flags & LIGHT_RECORD_INFINITE) != 0u {
        if (q.space & LIGHT_QUERY_NO_DIRECT_INFINITE) != 0u
            && (flags & LIGHT_RECORD_DIRECT_INFINITE) != 0u
        {
            return 0.0;
        }
        if any_side { return n.power; }
        // The disc's angular radius widens the point's cosine.
        let cos_d = light_record_cos_o(n.cones);
        let sin_d = sqrt(max(1.0 - cos_d * cos_d, 0.0));
        let cos_i = dot(scene_unpack_unit(q.normal), scene_unpack_unit(n.axis));
        let sin_i = sqrt(max(1.0 - cos_i * cos_i, 0.0));
        return n.power * max(light_cos_sub_clamped(sin_i, cos_i, sin_d, cos_d), 0.0);
    }
    let p = q.position;
    let gap = max(max(n.lo - p, p - n.hi), vec3<f32>(0.0));
    if dot(gap, gap) > n.range * n.range { return 0.0; }
    let centre = 0.5 * (n.lo + n.hi);
    let half = 0.5 * (n.hi - n.lo);
    let r2 = dot(half, half);
    let to_point = p - centre;
    let d2 = dot(to_point, to_point);
    // The angle the bounds subtend from the point (all of them from inside
    // their bounding sphere).
    var cos_b = -1.0;
    if d2 > r2 { cos_b = sqrt(max(1.0 - r2 / d2, 0.0)); }
    let sin_b = sqrt(max(1.0 - cos_b * cos_b, 0.0));
    let wi = to_point * inverseSqrt(max(d2, 1e-30));
    // The emission cone: the angle between the axis and the point, less the
    // normal cone's spread and the bounds' angle, against the emission
    // spread.
    let cos_o = light_record_cos_o(n.cones);
    let sin_o = sqrt(max(1.0 - cos_o * cos_o, 0.0));
    var cos_w = dot(scene_unpack_unit(n.axis), wi);
    if (flags & LIGHT_RECORD_TWO_SIDED) != 0u { cos_w = abs(cos_w); }
    let sin_w = sqrt(max(1.0 - cos_w * cos_w, 0.0));
    let cos_x = light_cos_sub_clamped(sin_w, cos_w, sin_o, cos_o);
    let sin_x = light_sin_sub_clamped(sin_w, cos_w, sin_o, cos_o);
    let cos_p = light_cos_sub_clamped(sin_x, cos_x, sin_b, cos_b);
    if cos_p <= light_record_cos_e(n.cones) { return 0.0; }
    // The light falls off from its centre as `light_arrival` does (its
    // 1e-4 m^2 included, so a leaf of a point light is its irradiance).
    var importance = n.power * cos_p / (max(d2, r2) + 1e-4);
    if !any_side {
        let cos_i = dot(scene_unpack_unit(q.normal), -wi);
        let sin_i = sqrt(max(1.0 - cos_i * cos_i, 0.0));
        importance *= max(light_cos_sub_clamped(sin_i, cos_i, sin_b, cos_b), 0.0);
    }
    return max(importance, 0.0);
}

// Precomputed receiver AABB quantities shared across every node visited during
// one `light_tree_choose_box` descent (avoids recomputing box centre/radius
// per tree level).
struct LightTreeBox {
    lo: vec3<f32>,
    r_b: f32,
    hi: vec3<f32>,
    floor_d2: f32,
    centre: vec3<f32>,
    slack: f32,
}

fn light_tree_box(box_lo: vec3<f32>, box_hi: vec3<f32>) -> LightTreeBox {
    let centre = 0.5 * (box_lo + box_hi);
    let half = 0.5 * (box_hi - box_lo);
    let r_b2 = dot(half, half);
    let r_b = sqrt(r_b2);
    let b_l1 = dot(abs(centre), vec3<f32>(1.0));
    return LightTreeBox(box_lo, r_b, box_hi, 0.25 * r_b2, centre, 1e-4 + 1e-5 * b_l1);
}

// The uniform number a box's descents choose with, spent a choice at a time:
// what a choice leaves of it is uniform again. Samples whose numbers are spread
// evenly over [0, 1) are so spread over the lights, and over the parts of a
// light they share: sample `k` of `n` starts at `(k + shift) / n`
// (`light_box_draw`).
struct LightBoxDraw {
    u: f32,
    // The width of the interval a choice left `u` in, of which f32 still tells
    // values apart; past LIGHT_BOX_DRAW_FINEST `u` is drawn anew.
    width: f32,
    seed: u32,
}

// Leaves `u` 2^-24 / 2^-14: ten bits at the finest.
const LIGHT_BOX_DRAW_FINEST: f32 = 6.1035e-5;

fn light_box_draw(u: f32, seed: u32) -> LightBoxDraw {
    return LightBoxDraw(clamp(u, 0.0, 0.99999994), 1.0, seed);
}

// Whether the draw falls in the first `p` of [0, 1); spends that choice.
fn light_box_draw_first(draw: ptr<function, LightBoxDraw>, p: f32) -> bool {
    let first = (*draw).u < p;
    let share = select(1.0 - p, p, first);
    (*draw).u = clamp(select((*draw).u - p, (*draw).u, first) / max(share, 1e-30), 0.0, 0.99999994);
    (*draw).width *= share;
    if (*draw).width < LIGHT_BOX_DRAW_FINEST {
        (*draw).seed = frame_hash((*draw).seed ^ 0x9e3779b9u);
        (*draw).u = f32((*draw).seed >> 8u) / 16777216.0;
        (*draw).width = 1.0;
    }
    return first;
}

// Conservative importance of node `n` over an entire receiver AABB `b`
// (for screen-tile presampling): no receiver normal culling (orientation bound
// = 1.0), exact AABB-to-AABB minimum distance for range culling, and emission
// cone widened by both the light node's and the receiver box's bounding-sphere
// radii. Strictly positive whenever any light below `n` can illuminate any
// point inside `[b.lo, b.hi]`.
fn light_tree_importance_box(b: LightTreeBox, space_flags: u32, n: LightTreeNode) -> f32 {
    if !(n.power > 0.0) || !light_tree_sees_space(space_flags, n.spaces) { return 0.0; }
    let flags = light_record_flags(n.info);
    if (flags & LIGHT_RECORD_INFINITE) != 0u {
        if (space_flags & LIGHT_QUERY_NO_DIRECT_INFINITE) != 0u
            && (flags & LIGHT_RECORD_DIRECT_INFINITE) != 0u
        {
            return 0.0;
        }
        return n.power;
    }
    let gap = max(max(n.lo - b.hi, b.lo - n.hi), vec3<f32>(0.0));
    let min_d2 = dot(gap, gap);
    if min_d2 > n.range * n.range { return 0.0; }
    let n_half = 0.5 * (n.hi - n.lo);
    let r_n2 = dot(n_half, n_half);
    // Floor denominator by node radius^2 and 0.25 * tile radius^2 so a light
    // inside a tile's AABB cannot starve neighbouring lights of candidates.
    let denom = max(min_d2, max(r_n2, b.floor_d2)) + 1e-4;
    // Fast path: omnidirectional node (point/sphere lights and wide internal
    // cones with cos_o <= -1) has emission bound cos_p == 1.0 identically.
    let cos_o = light_record_cos_o(n.cones);
    if cos_o <= -1.0 {
        return n.power / denom;
    }
    let n_centre = 0.5 * (n.lo + n.hi);
    let to_box = b.centre - n_centre;
    let d2 = dot(to_box, to_box);
    let n_l1 = dot(abs(n_centre), vec3<f32>(1.0));
    let r_sum = (sqrt(r_n2) + b.r_b) * 1.0001 + max(b.slack, 1e-4 + 1e-5 * n_l1);
    let r_sum2 = r_sum * r_sum;
    var cos_b = -1.0;
    if d2 > r_sum2 { cos_b = sqrt(max(1.0 - r_sum2 / d2, 0.0)); }
    let sin_b = sqrt(max(1.0 - cos_b * cos_b, 0.0));
    let wi = to_box * inverseSqrt(max(d2, 1e-30));
    let sin_o = sqrt(max(1.0 - cos_o * cos_o, 0.0));
    var cos_w = dot(scene_unpack_unit(n.axis), wi);
    if (flags & LIGHT_RECORD_TWO_SIDED) != 0u { cos_w = abs(cos_w); }
    let sin_w = sqrt(max(1.0 - cos_w * cos_w, 0.0));
    let cos_x = light_cos_sub_clamped(sin_w, cos_w, sin_o, cos_o);
    let sin_x = light_sin_sub_clamped(sin_w, cos_w, sin_o, cos_o);
    let cos_p = light_cos_sub_clamped(sin_x, cos_x, sin_b, cos_b);
    if cos_p <= light_record_cos_e(n.cones) { return 0.0; }
    return n.power * max(cos_p, 1e-4) / denom;
}

// The angle between unit vectors `a` and `b`, without acos's loss near 0
// and pi.
fn light_angle_between(a: vec3<f32>, b: vec3<f32>) -> f32 {
    if dot(a, b) < 0.0 { return 3.14159265 - 2.0 * asin(min(length(a + b) * 0.5, 1.0)); }
    return 2.0 * asin(min(length(b - a) * 0.5, 1.0));
}

// The bound of two nodes' lights: the box of both, the summed power, the
// longer range, the smallest normal cone holding both (pbrt-v4's
// `DirectionCone` union), the wider emission spread, the flags and spaces
// of either. A node of power 0 holds no light and bounds nothing. The
// result's links (`first`, `second`, `parent`) and depth are the caller's.
fn light_tree_union(a: LightTreeNode, b: LightTreeNode) -> LightTreeNode {
    if !(a.power > 0.0) { return b; }
    if !(b.power > 0.0) { return a; }
    var out = a;
    out.lo = min(a.lo, b.lo);
    out.hi = max(a.hi, b.hi);
    out.power = a.power + b.power;
    out.range = max(a.range, b.range);
    out.info = (a.info | b.info) & LIGHT_RECORD_TWO_SIDED;
    out.spaces = a.spaces | b.spaces;
    let cos_e = min(light_record_cos_e(a.cones), light_record_cos_e(b.cones));
    let cos_a = light_record_cos_o(a.cones);
    let cos_b = light_record_cos_o(b.cones);
    let theta_a = acos(clamp(cos_a, -1.0, 1.0));
    let theta_b = acos(clamp(cos_b, -1.0, 1.0));
    let wa = scene_unpack_unit(a.axis);
    let wb = scene_unpack_unit(b.axis);
    let theta_d = light_angle_between(wa, wb);
    // One cone holds the other: its axis and cone, unpacked as they were.
    if cos_a > -1.0 && cos_b > -1.0 {
        if min(theta_d + theta_b, 3.14159265) <= theta_a {
            out.axis = a.axis;
            out.cones = (a.cones & 0xffffu) | (light_record_f16_down(cos_e) << 16u);
            return out;
        }
        if min(theta_d + theta_a, 3.14159265) <= theta_b {
            out.axis = b.axis;
            out.cones = (b.cones & 0xffffu) | (light_record_f16_down(cos_e) << 16u);
            return out;
        }
    }
    let theta_o = 0.5 * (theta_a + theta_d + theta_b);
    let wr = cross(wa, wb);
    if cos_a <= -1.0 || cos_b <= -1.0 || theta_o >= 3.14159265 || dot(wr, wr) < 1e-12 {
        // Every direction.
        out.axis = a.axis;
        out.cones = light_record_cones(-1.0, cos_e);
        return out;
    }
    // `wa` turned toward `wb` by theta_o - theta_a about their normal.
    let k = normalize(wr);
    let turn = theta_o - theta_a;
    let w = wa * cos(turn) + cross(k, wa) * sin(turn);
    out.axis = scene_pack_unit(normalize(w));
    out.cones = light_record_cones(cos(theta_o), cos_e);
    return out;
}
