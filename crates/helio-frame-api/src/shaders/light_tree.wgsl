// The frame's light tree, chosen from (`helio_frame_api::rays::light_samples`,
// `//!use frame_light_tree`, with `//!use frame_ray_stream`, `//!use
// frame_hash`, `//!use frame_light_samples` and `//!use frame_light_records`):
// one light record a point by a stochastic descent of the tree by importance
// (`light_tree_choose`), and the probability that descent gives any record
// (`light_tree_probability`), the same numbers walked up the record's path,
// for multiple importance sampling.
//
// The reader binds the tree's buffers (published by the tree's pass under
// `LIGHT_TREE_NODES`, `LIGHT_TREE_LEAVES` and `LIGHT_TREE_INFO`) as
//   var<storage, read> light_tree_nodes: array<LightTreeNode>;
//   var<storage, read> light_tree_leaves: array<u32>;
//   var<storage, read> light_tree_info: LightTreeInfo;
//
// The root's choice is among the finite tree's root and every infinite
// record (directional lights, leaves of their own after the finite ones),
// each by its importance at the point; below the root, between a node's two
// children by theirs. A record's probability is the product of the shares
// along its path.

// The tree's choice for a point: the record's light id (0: none), its
// record slot, and the probability it was chosen with.
struct LightTreeChoice {
    light: u32,
    record: u32,
    probability: f32,
}

// The record slot of sampler `sampler`'s record `local`.
fn light_tree_record(sampler: u32, local: u32) -> u32 {
    return light_tree_info.bases[sampler / 4u][sampler % 4u] + local;
}

fn light_tree_none() -> LightTreeChoice {
    return LightTreeChoice(0u, 0u, 0.0);
}

// The root's importance at `q` (0 without finite lights).
fn light_tree_root_importance(q: LightQuery) -> f32 {
    if light_tree_info.finite == 0u { return 0.0; }
    return light_tree_importance(q, light_tree_nodes[light_tree_info.root]);
}

// The root's importance plus every infinite record's.
fn light_tree_total(q: LightQuery, root: f32) -> f32 {
    var total = root;
    let first = light_tree_info.leaf_base + light_tree_info.finite;
    for (var k = 0u; k < light_tree_info.infinite; k++) {
        total += light_tree_importance(q, light_tree_nodes[first + k]);
    }
    return total;
}

// One record for query `q`, by importance, with the probability of the
// choice (the query's `pick` drawn once a level: `light_query_uniform(q,
// 16 + level)`). A node's bound holds its children's, so it can give the
// point importance where neither child does: the descent then ends with no
// light, and the probabilities of the records sum to less than 1. The
// estimate stays unbiased: every record that brings the point light has a
// nonzero probability (pbrt-v4's `BVHLightSampler` ends alike).
fn light_tree_choose(q: LightQuery) -> LightTreeChoice {
    let root = light_tree_root_importance(q);
    let total = light_tree_total(q, root);
    if !(total > 0.0) { return light_tree_none(); }
    var node = LIGHT_TREE_NONE;
    var probability = 0.0;
    let u = light_query_uniform(q, 16u) * total;
    if u < root {
        node = light_tree_info.root;
        probability = root / total;
    } else {
        var below = root;
        let first = light_tree_info.leaf_base + light_tree_info.finite;
        for (var k = 0u; k < light_tree_info.infinite; k++) {
            let i = light_tree_importance(q, light_tree_nodes[first + k]);
            below += i;
            if u < below && i > 0.0 {
                let leaf = light_tree_nodes[first + k];
                return LightTreeChoice(leaf.first, leaf.second & ~LIGHT_TREE_LEAF, i / total);
            }
        }
        // `u` rounded past the last share.
        return light_tree_none();
    }
    for (var level = 1u; level < 128u; level++) {
        let n = light_tree_nodes[node];
        if (n.second & LIGHT_TREE_LEAF) != 0u {
            return LightTreeChoice(n.first, n.second & ~LIGHT_TREE_LEAF, probability);
        }
        let a = light_tree_importance(q, light_tree_nodes[n.first]);
        let b = light_tree_importance(q, light_tree_nodes[n.second]);
        let sum = a + b;
        if !(sum > 0.0) { return light_tree_none(); }
        if light_query_uniform(q, 16u + level) * sum < a {
            node = n.first;
            probability *= a / sum;
        } else {
            if !(b > 0.0) { return light_tree_none(); }
            node = n.second;
            probability *= b / sum;
        }
    }
    return light_tree_none();
}

// The probability `light_tree_choose(q)` gives record slot `record` (0 for
// a record not in the tree, or one the point cannot get light from).
fn light_tree_probability(q: LightQuery, record: u32) -> f32 {
    if record >= light_tree_info.records { return 0.0; }
    let leaf = light_tree_leaves[record];
    if leaf == LIGHT_TREE_NONE { return 0.0; }
    let root = light_tree_root_importance(q);
    let total = light_tree_total(q, root);
    if !(total > 0.0) { return 0.0; }
    let l = light_tree_nodes[leaf];
    if (light_record_flags(l.info) & LIGHT_RECORD_INFINITE) != 0u {
        return light_tree_importance(q, l) / total;
    }
    var probability = root / total;
    var child = leaf;
    for (var level = 0u; level < 128u; level++) {
        let parent = light_tree_nodes[child].parent;
        if parent == LIGHT_TREE_NONE { break; }
        let n = light_tree_nodes[parent];
        let a = light_tree_importance(q, light_tree_nodes[n.first]);
        let b = light_tree_importance(q, light_tree_nodes[n.second]);
        let sum = a + b;
        if !(sum > 0.0) { return 0.0; }
        probability *= select(b, a, n.first == child) / sum;
        child = parent;
    }
    return probability;
}

// One record for an entire receiver AABB `[box_lo, box_hi]` (space and query
// flags in `space_flags`, RNG seed `pick`), by conservative box importance
// (`light_tree_importance_box`), with the exact PMF of the choice.
fn light_tree_choose_box(box_lo: vec3<f32>, box_hi: vec3<f32>, space_flags: u32, pick: u32) -> LightTreeChoice {
    let box = light_tree_box(box_lo, box_hi);
    var root = 0.0;
    if light_tree_info.finite != 0u {
        root = light_tree_importance_box(box, space_flags, light_tree_nodes[light_tree_info.root]);
    }
    var total = root;
    let first = light_tree_info.leaf_base + light_tree_info.finite;
    for (var k = 0u; k < light_tree_info.infinite; k++) {
        total += light_tree_importance_box(box, space_flags, light_tree_nodes[first + k]);
    }
    if !(total > 0.0) { return light_tree_none(); }
    var node = LIGHT_TREE_NONE;
    var probability = 0.0;
    let u = light_pick_uniform(pick, 16u) * total;
    if u < root {
        node = light_tree_info.root;
        probability = root / total;
    } else {
        var below = root;
        for (var k = 0u; k < light_tree_info.infinite; k++) {
            let i = light_tree_importance_box(box, space_flags, light_tree_nodes[first + k]);
            below += i;
            if u < below && i > 0.0 {
                let leaf = light_tree_nodes[first + k];
                return LightTreeChoice(leaf.first, leaf.second & ~LIGHT_TREE_LEAF, i / total);
            }
        }
        return light_tree_none();
    }
    for (var level = 1u; level < 128u; level++) {
        let n = light_tree_nodes[node];
        if (n.second & LIGHT_TREE_LEAF) != 0u {
            return LightTreeChoice(n.first, n.second & ~LIGHT_TREE_LEAF, probability);
        }
        let a = light_tree_importance_box(box, space_flags, light_tree_nodes[n.first]);
        let b = light_tree_importance_box(box, space_flags, light_tree_nodes[n.second]);
        let sum = a + b;
        if !(sum > 0.0) { return light_tree_none(); }
        if light_pick_uniform(pick, 16u + level) * sum < a {
            node = n.first;
            probability *= a / sum;
        } else {
            if !(b > 0.0) { return light_tree_none(); }
            node = n.second;
            probability *= b / sum;
        }
    }
    return light_tree_none();
}
