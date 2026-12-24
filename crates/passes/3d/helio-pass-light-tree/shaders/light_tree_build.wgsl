//!use frame_ray_stream
//!use frame_hash
//!use frame_light_samples
//!use frame_light_records
// The frame's light tree (`helio_pass_light_tree`): every sampler's records
// gathered into one array of record slots (sampler s's at `bases[s]`), a
// linear BVH over the finite ones (Karras, "Maximizing parallelism in the
// construction of BVHs, octrees, and k-d trees", HPG 2012: Morton codes of
// the records' centres with an orientation term, a radix sort, each
// internal node's range and split from the sorted codes), and every node's
// bound of the lights below it (`light_tree_union`), level by level from the
// deepest. A refit recomputes only the ancestors of changed records (marked
// on the way up, each node once); an origin move shifts every node.
//
// Nodes: internal ones at [0, capacity), the leaf of the record at sorted
// position i at capacity + i. Sorted: finite records with a place (live, or
// dark: a light that went out, `RECORD_DARK`), then null ones (power 0:
// slots no light has used, kept in the tree so a light that appears in one
// is a refit), then infinite ones (directional lights: not under the root,
// the choice weighs them beside it).

const TREE_LEVELS: u32 = 96u;
const GROUP: u32 = 64u;

// `records`: record slots this frame (N). `capacity`: what the buffers
// hold (C, the scratch sections' size and the first leaf's node).
// `rebuild`: 1 on a frame the tree is built. `delta`: an origin move's
// shift of frame positions.
struct Params {
    records: u32,
    capacity: u32,
    rebuild: u32,
    _pad: u32,
    delta: vec4<f32>,
}

struct Control {
    changes: atomic<u32>,
    dirty: atomic<u32>,
    finite: atomic<u32>,
    infinite: atomic<u32>,
    max_depth: atomic<u32>,
    // Lights taken this frame whose leaf is not where they would sort.
    misplaced: atomic<u32>,
    _pad1: u32,
    _pad2: u32,
    lo: array<atomic<u32>, 4>,
    hi: array<atomic<u32>, 4>,
    depth_count: array<atomic<u32>, 96>,
    depth_cursor: array<atomic<u32>, 96>,
    depth_offset: array<u32, 96>,
}

// One sampler's records: its first slot, its slots, its number.
struct SamplerParams {
    base: u32,
    capacity: u32,
    number: u32,
    _pad: u32,
}

struct Level {
    depth: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> control: Control;
@group(0) @binding(2) var<storage, read_write> nodes: array<LightTreeNode>;
// Sections of C words each: keys by slot (high, low), dirty flags of the
// internal nodes, the dirty list, the levels' list, the changed slots.
@group(0) @binding(3) var<storage, read_write> scratch: array<atomic<u32>>;

@group(1) @binding(0) var<storage, read_write> records: array<LightRecord>;
@group(1) @binding(1) var<storage, read_write> leaves: array<u32>;
@group(1) @binding(2) var<storage, read_write> info: LightTreeInfo;
// Indirect dispatches: TAKE_ARGS (one a sampler number), APPLY_ARGS,
// SCATTER_ARGS, LEVEL_ARGS (one a depth).
@group(1) @binding(3) var<storage, read_write> args: array<u32>;
@group(1) @binding(4) var<storage, read_write> keys0: array<u32>;
@group(1) @binding(5) var<storage, read_write> idx0: array<u32>;
@group(1) @binding(6) var<storage, read_write> keys1: array<u32>;

@group(2) @binding(0) var<storage, read> sampler_records: array<LightRecord>;
@group(2) @binding(1) var<storage, read> sampler_changes: array<u32>;
@group(2) @binding(2) var<uniform> sampler: SamplerParams;
@group(2) @binding(3) var<uniform> level: Level;

const TAKE_ARGS: u32 = 0u;
const APPLY_ARGS: u32 = 48u;
const SCATTER_ARGS: u32 = 51u;
const LEVEL_ARGS: u32 = 54u;

const KEY_HI: u32 = 0u;
const KEY_LO: u32 = 1u;
const DIRTY_FLAGS: u32 = 2u;
const DIRTY_LIST: u32 = 3u;
const LEVEL_LIST: u32 = 4u;
const CHANGES: u32 = 5u;

fn section(s: u32) -> u32 {
    return s * params.capacity;
}

fn groups(n: u32) -> u32 {
    return (n + GROUP - 1u) / GROUP;
}

fn set_args(at: u32, x: u32) {
    args[at] = x;
    args[at + 1u] = 1u;
    args[at + 2u] = 1u;
}

// A float as a u32 ordered like the float (for atomicMin and atomicMax).
fn order_bits(x: f32) -> u32 {
    let b = bitcast<u32>(x);
    return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

fn from_order(u: u32) -> f32 {
    return bitcast<f32>(select(~u, u & 0x7fffffffu, (u & 0x80000000u) != 0u));
}

fn is_infinite(r: LightRecord) -> bool {
    return (light_record_flags(r.info) & LIGHT_RECORD_INFINITE) != 0u;
}

// This tree's own flag on a record it holds: power 0, the other words the
// light's when it was last lit. Its leaf keeps its place through builds, so
// a light that comes back on where it went out is a refit, however often it
// blinks.
const RECORD_DARK: u32 = 32u;

fn is_dark(r: LightRecord) -> bool {
    return (light_record_flags(r.info) & RECORD_DARK) != 0u;
}

// Whether a record sorts by a place of its own.
fn has_place(r: LightRecord) -> bool {
    return r.power > 0.0 || is_dark(r);
}

// Whether a light that is lit again belongs at the leaf `held` kept for it:
// of the same sort, and no farther from it than the light's own scale (its
// range, or its size when nothing ends its reach), the distance over which
// a point's choice changes.
fn at_its_place(held: LightRecord, fresh: LightRecord) -> bool {
    if !is_dark(held) || is_infinite(held) != is_infinite(fresh) { return false; }
    if is_infinite(fresh) { return true; }
    let gap = max(max(held.lo - fresh.hi, fresh.lo - held.hi), vec3<f32>(0.0));
    let scale = select(fresh.range, length(fresh.hi - fresh.lo), fresh.range >= LIGHT_RECORD_FAR);
    return length(gap) <= scale;
}

// ── Every frame with work ──────────────────────────────────────────────────

// An origin move: every node and record moves by `delta` (directional
// lights have no position).
@compute @workgroup_size(64)
fn tree_shift(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i == 0u { info.shifts += 1u; }
    if i < 2u * params.capacity {
        if (light_record_flags(nodes[i].info) & LIGHT_RECORD_INFINITE) == 0u {
            nodes[i].lo += params.delta.xyz;
            nodes[i].hi += params.delta.xyz;
        }
    }
    if i < params.records && !is_infinite(records[i]) {
        records[i].lo += params.delta.xyz;
        records[i].hi += params.delta.xyz;
    }
}

@compute @workgroup_size(1)
fn tree_begin() {
    info.updates += 1u;
    atomicStore(&control.changes, 0u);
    atomicStore(&control.dirty, 0u);
    atomicStore(&control.misplaced, 0u);
    for (var d = 0u; d < TREE_LEVELS; d++) {
        atomicStore(&control.depth_count[d], 0u);
        atomicStore(&control.depth_cursor[d], 0u);
    }
    if params.rebuild != 0u {
        atomicStore(&control.finite, 0u);
        atomicStore(&control.infinite, 0u);
        atomicStore(&control.max_depth, 0u);
        for (var k = 0u; k < 3u; k++) {
            atomicStore(&control.lo[k], order_bits(3.0e38));
            atomicStore(&control.hi[k], order_bits(-3.0e38));
        }
    }
}

// A sampler's changes this frame: its take's dispatch.
@compute @workgroup_size(1)
fn tree_take_header() {
    let count = min(sampler_changes[0], sampler.capacity);
    set_args(TAKE_ARGS + sampler.number * 3u, groups(count));
}

// A sampler's changed records into the slots, each listed for the refit. A
// light that went out keeps its last place, dark. A light lit where its slot
// holds no place for it, or one that turned between finite and infinite, is
// misplaced.
@compute @workgroup_size(64)
fn tree_take(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = min(sampler_changes[0], sampler.capacity);
    if id.x >= count { return; }
    let local = sampler_changes[4u + id.x];
    if local >= sampler.capacity { return; }
    let slot = sampler.base + local;
    let held = records[slot];
    var fresh = sampler_records[local];
    if fresh.power > 0.0 {
        let stays = held.power > 0.0 && is_infinite(held) == is_infinite(fresh);
        if !stays && !at_its_place(held, fresh) { atomicAdd(&control.misplaced, 1u); }
    } else if has_place(held) {
        fresh = held;
        fresh.power = 0.0;
        fresh.info |= RECORD_DARK;
    }
    records[slot] = fresh;
    let at = atomicAdd(&control.changes, 1u);
    atomicStore(&scratch[section(CHANGES) + at], slot);
}

// The refit's dispatch over the changed slots (none on a build: the build
// reads every slot), and the misplaced lights the CPU rebuilds the tree for
// (`set_changes`, read back; this frame's build places its own).
@compute @workgroup_size(1)
fn tree_plan() {
    if params.rebuild == 0u && atomicLoad(&control.misplaced) != 0u { info.set_changes += 1u; }
    set_args(APPLY_ARGS, select(groups(atomicLoad(&control.changes)), 0u, params.rebuild != 0u));
}

// ── A build ────────────────────────────────────────────────────────────────

// The bounds of the centres of the finite records with a place.
@compute @workgroup_size(64)
fn tree_bounds(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.records { return; }
    let r = records[id.x];
    if is_infinite(r) || !has_place(r) { return; }
    let c = 0.5 * (r.lo + r.hi);
    for (var k = 0u; k < 3u; k++) {
        atomicMin(&control.lo[k], order_bits(c[k]));
        atomicMax(&control.hi[k], order_bits(c[k]));
    }
}

// 3 bits of an index spread 3 apart, ten at a time.
fn spread3(v: u32) -> u32 {
    var x = v & 0x3ffu;
    x = (x | (x << 16u)) & 0x030000ffu;
    x = (x | (x << 8u)) & 0x0300f00fu;
    x = (x | (x << 4u)) & 0x030c30c3u;
    x = (x | (x << 2u)) & 0x09249249u;
    return x;
}

// Each slot's 64-bit key (high, low): a placed finite record's 57-bit Morton
// code of its centre (19 bits an axis over the centres' bounds) then 4 bits
// of its axis (a directed light's octahedral quadrant pair: lights at one
// place facing apart sort apart); null records after every placed one,
// infinite ones last. The low words sort first (the sort is stable).
@compute @workgroup_size(64)
fn tree_keys(@builtin(global_invocation_id) id: vec3<u32>) {
    let g = id.x;
    if g >= params.records { return; }
    let r = records[g];
    var hi = 0xfffffffdu;
    var lo = 0u;
    if is_infinite(r) {
        hi = 0xffffffffu;
        lo = 0xfffffffeu;
        atomicAdd(&control.infinite, 1u);
    } else {
        atomicAdd(&control.finite, 1u);
        if has_place(r) {
            var low = vec3<f32>(0.0);
            var size = vec3<f32>(0.0);
            for (var k = 0u; k < 3u; k++) {
                low[k] = from_order(atomicLoad(&control.lo[k]));
                size[k] = from_order(atomicLoad(&control.hi[k])) - low[k];
            }
            let extent = max(max(size.x, max(size.y, size.z)), 1e-6);
            let unit = clamp((0.5 * (r.lo + r.hi) - low) / extent, vec3<f32>(0.0), vec3<f32>(1.0));
            let q = min(vec3<u32>(unit * 524288.0), vec3<u32>(524287u));
            let l30 = spread3(q.x) | (spread3(q.y) << 1u) | (spread3(q.z) << 2u);
            let h27 = spread3(q.x >> 10u) | (spread3(q.y >> 10u) << 1u) | (spread3(q.z >> 10u) << 2u);
            var orient = 0u;
            if light_record_cos_o(r.cones) > 0.0 {
                orient = (((r.axis >> 14u) & 3u) << 2u) | ((r.axis >> 30u) & 3u);
            }
            hi = (h27 << 2u) | (l30 >> 28u);
            lo = (l30 << 4u) | orient;
        }
    }
    atomicStore(&scratch[section(KEY_HI) + g], hi);
    atomicStore(&scratch[section(KEY_LO) + g], lo);
    keys0[g] = lo;
    idx0[g] = g;
}

// After the sort by low words: the high words in that order.
@compute @workgroup_size(64)
fn tree_gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.records { return; }
    keys0[id.x] = atomicLoad(&scratch[section(KEY_HI) + idx0[id.x]]);
}

// After the sort by high words: each sorted position's leaf, its low word
// beside its high one, each slot's leaf.
@compute @workgroup_size(64)
fn tree_leaves(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.records { return; }
    let g = idx0[i];
    keys1[i] = atomicLoad(&scratch[section(KEY_LO) + g]);
    let leaf = params.capacity + i;
    leaves[g] = leaf;
    nodes[leaf] = light_tree_leaf(records[g], g);
}

// The common prefix of sorted keys i and j (64 bits, then the positions'
// bits), -1 outside [0, n).
fn common_prefix(i: i32, j: i32, n: i32) -> i32 {
    if j < 0 || j >= n { return -1; }
    let h = keys0[i] ^ keys0[j];
    if h != 0u { return i32(countLeadingZeros(h)); }
    let l = keys1[i] ^ keys1[j];
    if l != 0u { return 32 + i32(countLeadingZeros(l)); }
    return 64 + i32(countLeadingZeros(u32(i) ^ u32(j)));
}

// Internal node i of the finite records' tree: its range of sorted
// positions, its split, its children (Karras 2012, figure 4).
@compute @workgroup_size(64)
fn tree_hierarchy(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = i32(atomicLoad(&control.finite));
    let i = i32(id.x);
    if i >= n - 1 { return; }
    let d = select(-1, 1, common_prefix(i, i + 1, n) - common_prefix(i, i - 1, n) > 0);
    let least = common_prefix(i, i - d, n);
    var most = 2;
    while common_prefix(i, i + most * d, n) > least { most *= 2; }
    var l = 0;
    for (var t = most / 2; t >= 1; t /= 2) {
        if common_prefix(i, i + (l + t) * d, n) > least { l += t; }
    }
    let j = i + l * d;
    let node = common_prefix(i, j, n);
    var s = 0;
    var t = l;
    loop {
        t = (t + 1) / 2;
        if common_prefix(i, i + (s + t) * d, n) > node { s += t; }
        if t <= 1 { break; }
    }
    let split = i + s * d + min(d, 0);
    let c = i32(params.capacity);
    let first = select(split, c + split, min(i, j) == split);
    let second = select(split + 1, c + split + 1, max(i, j) == split + 1);
    nodes[i].first = u32(first);
    nodes[i].second = u32(second);
    nodes[first].parent = u32(i);
    nodes[second].parent = u32(i);
    if i == 0 { nodes[0].parent = LIGHT_TREE_NONE; }
}

// Every internal node into the refit, at its depth (walked up: a node's
// depth is at most 95, the longest common prefix of two keys).
@compute @workgroup_size(64)
fn tree_mark_all(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = atomicLoad(&control.finite);
    if n < 2u || id.x >= n - 1u { return; }
    var depth = 0u;
    var at = id.x;
    while at != 0u && depth < TREE_LEVELS {
        at = nodes[at].parent;
        depth += 1u;
    }
    nodes[id.x].info = depth << 8u;
    atomicStore(&scratch[section(DIRTY_FLAGS) + id.x], 1u);
    atomicStore(&scratch[section(DIRTY_LIST) + atomicAdd(&control.dirty, 1u)], id.x);
    atomicAdd(&control.depth_count[depth], 1u);
    atomicMax(&control.max_depth, depth);
}

// ── A refit ────────────────────────────────────────────────────────────────

// A changed slot's leaf, and its ancestors into the refit (each once: the
// first to mark a node walks on). A record that changed between finite and
// infinite keeps its leaf's place as no light until the CPU rebuilds (it was
// taken as misplaced).
@compute @workgroup_size(64)
fn tree_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&control.changes) { return; }
    let g = atomicLoad(&scratch[section(CHANGES) + id.x]);
    let leaf = leaves[g];
    if leaf == LIGHT_TREE_NONE || leaf < params.capacity { return; }
    let r = records[g];
    var fresh = light_tree_leaf(r, g);
    fresh.parent = nodes[leaf].parent;
    let infinite_place = leaf - params.capacity >= info.finite;
    if infinite_place != is_infinite(r) { fresh.power = 0.0; }
    nodes[leaf] = fresh;
    var at = fresh.parent;
    for (var k = 0u; k < 128u && at != LIGHT_TREE_NONE; k++) {
        if atomicOr(&scratch[section(DIRTY_FLAGS) + at], 1u) != 0u { break; }
        let depth = (nodes[at].info >> 8u) & 0xffu;
        atomicStore(&scratch[section(DIRTY_LIST) + atomicAdd(&control.dirty, 1u)], at);
        atomicAdd(&control.depth_count[depth], 1u);
        at = nodes[at].parent;
    }
}

// Each depth's place in the levels' list and its dispatch.
@compute @workgroup_size(1)
fn tree_prefix() {
    var offset = 0u;
    for (var d = 0u; d < TREE_LEVELS; d++) {
        let count = atomicLoad(&control.depth_count[d]);
        control.depth_offset[d] = offset;
        offset += count;
        set_args(LEVEL_ARGS + d * 3u, groups(count));
    }
    set_args(SCATTER_ARGS, groups(atomicLoad(&control.dirty)));
}

@compute @workgroup_size(64)
fn tree_scatter(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&control.dirty) { return; }
    let n = atomicLoad(&scratch[section(DIRTY_LIST) + id.x]);
    let depth = (nodes[n].info >> 8u) & 0xffu;
    let at = control.depth_offset[depth] + atomicAdd(&control.depth_cursor[depth], 1u);
    atomicStore(&scratch[section(LEVEL_LIST) + at], n);
}

// One depth's marked nodes, from their children (refitted at the depths
// below, or leaves).
@compute @workgroup_size(64)
fn tree_refit(@builtin(global_invocation_id) id: vec3<u32>) {
    let d = level.depth;
    if id.x >= atomicLoad(&control.depth_count[d]) { return; }
    let n = atomicLoad(&scratch[section(LEVEL_LIST) + control.depth_offset[d] + id.x]);
    let node = nodes[n];
    var out = light_tree_union(nodes[node.first], nodes[node.second]);
    out.first = node.first;
    out.second = node.second;
    out.parent = node.parent;
    out.info = (out.info & LIGHT_RECORD_TWO_SIDED) | (node.info & 0xff00u);
    nodes[n] = out;
    atomicStore(&scratch[section(DIRTY_FLAGS) + n], 0u);
}

// What the choice reads: the counts and the root of a build.
@compute @workgroup_size(1)
fn tree_finish() {
    if params.rebuild != 0u {
        let finite = atomicLoad(&control.finite);
        info.finite = finite;
        info.infinite = atomicLoad(&control.infinite);
        info.root = select(select(LIGHT_TREE_NONE, params.capacity, finite == 1u), 0u, finite >= 2u);
        info.depth = atomicLoad(&control.max_depth);
    } else if atomicLoad(&control.dirty) > 0u {
        info.refits += 1u;
    }
}
