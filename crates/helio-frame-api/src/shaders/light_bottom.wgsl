// A bottom-level light tree (`helio_frame_api::rays::light_samples`,
// `//!use frame_light_bottom`, with `//!use frame_ray_stream`, `//!use
// frame_hash`, `//!use frame_light_samples` and `//!use
// frame_light_records`): the tree a sampler keeps under one of its records
// (`LIGHT_RECORD_INSTANCE`: an emitting mesh instance, its triangles the
// lights), built by the frame's tree builder in the object's own space
// (`BottomBuild`: the same nodes as the frame's tree, node numbers relative
// to the tree's first node). A query descends it with the frame's importance
// (`light_tree_importance`), each node taken to the frame by the instance's
// transform as it is read, so one tree serves every instance of its shape
// wherever it is.
//
// The reader binds the sampler's bottom trees as
//   var<storage, read> light_bottom_nodes: array<LightTreeNode>;
//   var<storage, read> light_bottom_leaves: array<u32>;
// (`BottomBuffers::nodes` and `leaves`).

// One bottom tree: its first node and first record slot in the sampler's
// buffers, and its root (relative to `node_base`; `LIGHT_TREE_NONE`: no
// tree yet, no light).
struct LightBottomTree {
    node_base: u32,
    record_base: u32,
    root: u32,
    _pad: u32,
}

// An object-to-frame transform: three rows of a 3x4 (a mesh's TLAS row).
struct LightBottomTransform {
    rows: array<vec4<f32>, 3>,
}

// A point and a vector taken to the frame.
fn light_bottom_point(x: LightBottomTransform, p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(x.rows[0].xyz, p), dot(x.rows[1].xyz, p), dot(x.rows[2].xyz, p))
        + vec3<f32>(x.rows[0].w, x.rows[1].w, x.rows[2].w);
}

fn light_bottom_vector(x: LightBottomTransform, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(x.rows[0].xyz, v), dot(x.rows[1].xyz, v), dot(x.rows[2].xyz, v));
}

// An object-space normal taken to the frame (the inverse transpose: a
// mirrored object keeps its outside), not normalized.
fn light_bottom_normal(x: LightBottomTransform, n: vec3<f32>) -> vec3<f32> {
    let r0 = x.rows[0].xyz;
    let r1 = x.rows[1].xyz;
    let r2 = x.rows[2].xyz;
    let c0 = cross(r1, r2);
    let det = dot(r0, c0);
    return vec3<f32>(dot(c0, n), dot(cross(r2, r0), n), dot(cross(r0, r1), n)) / select(det, 1e-30, det == 0.0);
}

// Whether the transform keeps angles (a rotation, a mirror and one scale):
// then a bound of directions in the object is one in the frame.
fn light_bottom_keeps_angles(x: LightBottomTransform) -> bool {
    let c0 = vec3<f32>(x.rows[0].x, x.rows[1].x, x.rows[2].x);
    let c1 = vec3<f32>(x.rows[0].y, x.rows[1].y, x.rows[2].y);
    let c2 = vec3<f32>(x.rows[0].z, x.rows[1].z, x.rows[2].z);
    let l0 = dot(c0, c0);
    let l1 = dot(c1, c1);
    let l2 = dot(c2, c2);
    let s = max(l0, max(l1, l2));
    let tol = 1e-4 * s;
    return abs(l0 - l1) <= tol && abs(l1 - l2) <= tol && abs(dot(c0, c1)) <= tol && abs(dot(c1, c2)) <= tol && abs(dot(c0, c2)) <= tol;
}

// How an area in the object scales into the frame (exact for one scale;
// for others the geometric mean, which only an importance reads).
fn light_bottom_area_scale(x: LightBottomTransform) -> f32 {
    let det = abs(dot(x.rows[0].xyz, cross(x.rows[1].xyz, x.rows[2].xyz)));
    return pow(max(det, 1e-30), 2.0 / 3.0);
}

// Node `n` of a bottom tree as the frame sees it: its box (the frame box of
// its object box), its normal cone turned by the transform (every direction
// where the transform does not keep angles), every space (the instance's
// space is its record's, tested in the frame's tree), no range. Its power
// stays the object's: only siblings' shares are read below the record.
fn light_bottom_in_frame(n: LightTreeNode, x: LightBottomTransform) -> LightTreeNode {
    var out = n;
    let c = light_bottom_point(x, 0.5 * (n.lo + n.hi));
    let h = 0.5 * (n.hi - n.lo);
    let e = vec3<f32>(dot(abs(x.rows[0].xyz), h), dot(abs(x.rows[1].xyz), h), dot(abs(x.rows[2].xyz), h));
    out.lo = c - e;
    out.hi = c + e;
    out.range = LIGHT_RECORD_FAR;
    out.spaces = vec2<u32>(0xffffffffu);
    let cos_o = light_record_cos_o(n.cones);
    let cos_e = light_record_cos_e(n.cones);
    let axis = light_bottom_normal(x, scene_unpack_unit(n.axis));
    let turned = dot(axis, axis) > 1e-30 && cos_o > -1.0 && light_bottom_keeps_angles(x);
    out.axis = scene_pack_unit(select(vec3<f32>(0.0, 0.0, 1.0), normalize(axis), dot(axis, axis) > 1e-30));
    out.cones = light_record_cones(select(-1.0, cos_o, turned), cos_e);
    return out;
}

fn light_bottom_node(t: LightBottomTree, x: LightBottomTransform, i: u32) -> LightTreeNode {
    return light_bottom_in_frame(light_bottom_nodes[t.node_base + i], x);
}

// The bottom tree's choice for a query: its record (the sampler's own
// record of the tree, relative to `record_base`; a light id `first` of the
// leaf: what the sampler wrote) and the probability of the descent, given
// the tree's record was chosen.
struct LightBottomChoice {
    found: bool,
    record: u32,
    light: u32,
    probability: f32,
}

fn light_bottom_none() -> LightBottomChoice {
    return LightBottomChoice(false, 0u, 0u, 0.0);
}

// One record of tree `t` (transform `x`) for query `q` by the frame's
// importance, the query's `pick` drawn once a level from `light_query_uniform(q,
// LIGHT_BOTTOM_UNIFORMS + level)` (apart from the frame tree's numbers).
const LIGHT_BOTTOM_UNIFORMS: u32 = 160u;

fn light_bottom_choose(q: LightQuery, t: LightBottomTree, x: LightBottomTransform) -> LightBottomChoice {
    if t.root == LIGHT_TREE_NONE { return light_bottom_none(); }
    var node = t.root;
    var probability = 1.0;
    for (var level = 0u; level < 128u; level++) {
        let n = light_bottom_nodes[t.node_base + node];
        if (n.second & LIGHT_TREE_LEAF) != 0u {
            if !(n.power > 0.0) { return light_bottom_none(); }
            return LightBottomChoice(true, n.second & ~LIGHT_TREE_LEAF, n.first, probability);
        }
        let a = light_tree_importance(q, light_bottom_node(t, x, n.first));
        let b = light_tree_importance(q, light_bottom_node(t, x, n.second));
        let sum = a + b;
        if !(sum > 0.0) { return light_bottom_none(); }
        if light_query_uniform(q, LIGHT_BOTTOM_UNIFORMS + level) * sum < a {
            node = n.first;
            probability *= a / sum;
        } else {
            if !(b > 0.0) { return light_bottom_none(); }
            node = n.second;
            probability *= b / sum;
        }
    }
    return light_bottom_none();
}

// One record of tree `t` (transform `x`) for every receiver in the box `b`,
// as `light_tree_choose_box` chooses the tree's own record: by the box's
// importance, which no light that reaches a point of the box has none of.
// `space_flags` and `draw` as there.
fn light_bottom_choose_box(b: LightTreeBox, space_flags: u32, draw: ptr<function, LightBoxDraw>, t: LightBottomTree, x: LightBottomTransform) -> LightBottomChoice {
    if t.root == LIGHT_TREE_NONE { return light_bottom_none(); }
    var node = t.root;
    var probability = 1.0;
    for (var level = 0u; level < 128u; level++) {
        let n = light_bottom_nodes[t.node_base + node];
        if (n.second & LIGHT_TREE_LEAF) != 0u {
            if !(n.power > 0.0) { return light_bottom_none(); }
            return LightBottomChoice(true, n.second & ~LIGHT_TREE_LEAF, n.first, probability);
        }
        let left = light_tree_importance_box(b, space_flags, light_bottom_node(t, x, n.first));
        let right = light_tree_importance_box(b, space_flags, light_bottom_node(t, x, n.second));
        let sum = left + right;
        if !(sum > 0.0) { return light_bottom_none(); }
        if light_box_draw_first(draw, left / sum) {
            node = n.first;
            probability *= left / sum;
        } else {
            if !(right > 0.0) { return light_bottom_none(); }
            node = n.second;
            probability *= right / sum;
        }
    }
    return light_bottom_none();
}

// The probability `light_bottom_choose(q, t, x)` gives the tree's record
// `record` (0 for a record that brings the point nothing).
fn light_bottom_probability(q: LightQuery, t: LightBottomTree, x: LightBottomTransform, record: u32) -> f32 {
    if t.root == LIGHT_TREE_NONE { return 0.0; }
    let leaf = light_bottom_leaves[t.record_base + record];
    if leaf == LIGHT_TREE_NONE { return 0.0; }
    if !(light_bottom_nodes[t.node_base + leaf].power > 0.0) { return 0.0; }
    var probability = 1.0;
    var child = leaf;
    for (var level = 0u; level < 128u; level++) {
        if child == t.root { return probability; }
        let parent = light_bottom_nodes[t.node_base + child].parent;
        if parent == LIGHT_TREE_NONE { return probability; }
        let n = light_bottom_nodes[t.node_base + parent];
        let a = light_tree_importance(q, light_bottom_node(t, x, n.first));
        let b = light_tree_importance(q, light_bottom_node(t, x, n.second));
        let sum = a + b;
        if !(sum > 0.0) { return 0.0; }
        probability *= select(b, a, n.first == child) / sum;
        child = parent;
    }
    return probability;
}
