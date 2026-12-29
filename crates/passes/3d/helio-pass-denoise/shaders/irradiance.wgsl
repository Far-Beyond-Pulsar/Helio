//!use helio_prelude
//!use frame_history
//!use frame_surface_stops
//!use frame_surface_seen
//!use frame_denoise_irradiance
//!use frame_denoise_visibility
//!use frame_hash
//!use frame_half
//!use denoise_half
// The denoiser's stages for an irradiance signal (lib.rs documents them and
// where each constant comes from). Light is spread where the information is,
// per traced sample; only what needs a pixel's own geometry runs per pixel:
//
// 1. `temporal` (a pixel): this frame's samples at the pixel (the traced
//    pixels of the nearest 2x2 blocks, a tent of the block over their
//    distance times the surface and occluder stops) folded into the pixel's history,
//    read where the frame's history says the pixel was (the bilinear taps
//    that held the same surface, renormalised, with the samples they hold).
//    A history whose producer says by how much the light changed
//    (`Signal::change`) is moved by it first. Its length falls to what that
//    change's share, or the producer's confidence, leaves worth keeping
//    (`denoise_history_kept`), and is capped.
// 2. `records` (a block, for blocks of 4 and 16): the block's record, the
//    temporal result at its representative pixel (its centre). A signal
//    traced at every pixel has its pixels as records.
// 3. `spatial`, twice (a block): the linear B-spline's 3x3 over the records.
//    A record of a short history first takes a disc instead, as wide as it
//    takes to stand on a settled estimate's samples (4 / sqrt(length)
//    blocks), its taps turned from block to block so that the 3x3 after it
//    joins four of them: a disoccluded surface is filled in at once, without
//    the gaps a sparse 3x3 leaves. Both are stopped by geometry alone
//    (distance against the irradiance's own scale, the footprint's pooled
//    hit distance; normal; plane; the frame's depth between the two).
// 4. `reconstruct` (a pixel): the filtered records of the pixel's nearest
//    2x2 blocks (tent times geometry, at the pixel's own normal), combined
//    with the pixel's own temporal result by the samples each rests on. Its
//    result is the signal's output. The history the next frame reads is the
//    temporal result: geometry does not show an edge of the light (a lamp's
//    range, a shadow's), and a filter fed back carries light past one by its
//    footprint every frame. For a signal that needs more samples than its own
//    (`Signal::filtered_history`) it is the output, the filter's work
//    accumulates, and the light's edges stop it (`light_stop`). The output
//    reports the samples' worth behind each estimate
//    (`denoise_irradiance_samples`), what a reader leans its own prior on
//    where that is short of DENOISE_SETTLED_SAMPLES.
//
// One sample past every scale of the light the histories here hold is held
// to `DENOISE_OUTLIER` times it, in `temporal`, before it is spread or kept:
// the only place the light a sample carries decides anything. Else the mean
// is kept: no weight that decides how much a sample counts depends
// on the light it carries (only on geometry, a hit distance pooled over
// the footprint, and sample counts), so every stage is a normalised linear
// filter whose expectation is its input's; chroma is averaged weighted by luminance (a ratio's mean
// weighted by the luminance it scales is the ratio of the means).
//
// A visibility traced at every pixel is even over most of an image, all light or
// all shadow. `temporal_tiles` marks what each 8x8 tile holds, `tiles` joins
// that over a pixel's whole reach, and where it is one of the two the spatial
// stage is skipped and `reconstruct` writes the pixel's own (the tile
// classification of SIGMA's shadow filter).
//
// Values are the linear irradiance a + b . n (`denoise_irradiance_linear`),
// its chroma as ratios to luminance, 1 / hit distance; a pixel's state also
// its history's length (f32: a running count). Layouts (A and B: the
// temporal result's, the records' and the outputs'):
//   A Rgba16Float (a, Co / Y, Cg / Y, the samples' worth behind the
//                 estimate; -1: no light yet)
//   B Rgba16Float (b, 1 / hit distance)
//   M R32Float (length)                          pixels only; the temporal
//                                                result's is the next
//                                                frame's history's. Only
//                                                where A does not say it
//                                                (`DENOISE_LENGTHS`). Of a
//                                                filtered history two half
//                                                floats in its bits: the
//                                                luminance it held and the
//                                                length (`held_pack`)
//   N Rg32Float (length, samples)                 a visibility's records
//                                                only: the history length
//                                                that sets the disc, and how
//                                                many samples' worth the
//                                                filtered record holds
// A's w is the length in an irradiance's temporal result, and the samples in
// its filtered records: every texel a stage writes and the next one reads
// again costs its bytes twice, a pixel, so none is written twice.

struct DenoiseParams {
    // View-space x and y from ndc and view depth (`view_from_ndc` in lib.rs):
    // ndc * (x * depth + y) + z * depth + w. No frame-space translation, so
    // positions keep their precision far from the origin.
    view_x: vec4<f32>,
    view_y: vec4<f32>,
    // The view's rotation (frame space to view space; no translation): the
    // guides' normals are frame space, their positions view space.
    view_rotation: mat4x4<f32>,
    // The projection's P[2][2], P[2][3], P[3][2], P[3][3]: raw depth from
    // view depth.
    proj_zw: vec4<f32>,
    size: vec2<u32>,
    traced: vec2<u32>,
    frame: u32,
    // Whether the view holds the last frame's history.
    primed: u32,
    max_history: f32,
    // A pixel's width a metre of view depth.
    pixel_scale: f32,
    // Static penumbra factor `2.0 * tan(alpha)` for `DENOISE_VISIBILITY`.
    penumbra_scale: f32,
    // Of a radiance signal alone (radiance.wgsl).
    roughest: f32,
    _pad: vec2<f32>,
}

// What the signal is (`Signal`), known when its pipelines are made
// (lib.rs, `signal_constants`): the side of a traced block in pixels, and
// whether input 1's w is the producer's confidence or the light's change.
override DENOISE_SIDE: u32 = 1u;
override DENOISE_CONFIDENCE: bool = false;
override DENOISE_CHANGE: bool = false;

// `true` when filtering a single-texture `SignalKind::Visibility` signal
// (rgb the share of the light that arrives, w 1 / blocker distance, -1 where
// the pixel holds none) with penumbra-scaled spatial radius.
override DENOISE_VISIBILITY: bool = false;
// `true` where M holds the history's length: a visibility (A's w is its
// blocker), and a signal whose history is its outputs (A's w is what they rest
// on). Elsewhere the history's own A does.
override DENOISE_LENGTHS: bool = true;
// `true` where a visibility whose samples and records are all alike around a
// pixel is taken as it is (`even_samples`, `even_records`, `even_around`).
override DENOISE_EVEN: bool = true;
// `true` where a visibility signal traced at every pixel skips the tiles whose
// light the filter cannot change (`tiles`).
override DENOISE_TILES: bool = false;

// The frame's guides at a pixel (`helio_frame_api::history::DEPTH`, `NORMAL`,
// `FACE`).
@group(0) @binding(0) var guide_depth: texture_2d<f32>;
@group(0) @binding(1) var guide_normal: texture_2d<f32>;
@group(0) @binding(2) var history_pixels: texture_2d<f32>;
@group(0) @binding(3) var<uniform> params: DenoiseParams;
// Optional 1x1 `x = 2.0 * tan(alpha), y > 0.0` live penumbra override.
@group(0) @binding(4) var visibility_scale: texture_2d<f32>;
@group(0) @binding(5) var guide_face: texture_2d<u32>;

// temporal
@group(1) @binding(0) var signal0: texture_2d<f32>;
@group(1) @binding(1) var signal1: texture_2d<f32>;
@group(1) @binding(2) var hist_a_in: texture_2d<f32>;
@group(1) @binding(3) var hist_b_in: texture_2d<f32>;
@group(1) @binding(4) var hist_m_in: texture_2d<f32>;
@group(1) @binding(5) var temp_a_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(6) var temp_b_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(7) var temp_m_out: texture_storage_2d<r32float, write>;
// records
@group(1) @binding(8) var rec_temp_a: texture_2d<f32>;
@group(1) @binding(9) var rec_temp_b: texture_2d<f32>;
@group(1) @binding(10) var rec_temp_m: texture_2d<f32>;
@group(1) @binding(11) var rec_a_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(12) var rec_b_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(13) var rec_n_out: texture_storage_2d<rg32float, write>;
// spatial (`in_n`, a visibility: the length is its x, a record's N or a pixel's
// M; the samples a record holds its y after the first iteration, its length
// before. An irradiance: the temporal result's A at the records, whose w is the
// length; the samples are the record's own w)
@group(1) @binding(14) var in_a: texture_2d<f32>;
@group(1) @binding(15) var in_b: texture_2d<f32>;
@group(1) @binding(16) var in_n: texture_2d<f32>;
@group(1) @binding(17) var out_a: texture_storage_2d<rgba16float, write>;
@group(1) @binding(18) var out_b: texture_storage_2d<rgba16float, write>;
@group(1) @binding(19) var out_n: texture_storage_2d<rg32float, write>;
// x: the iteration.
@group(1) @binding(20) var<uniform> iteration: vec4<u32>;
// The temporal result's M, a pixel each.
@group(1) @binding(31) var temp_m: texture_2d<f32>;
// reconstruct
@group(1) @binding(21) var own_a: texture_2d<f32>;
@group(1) @binding(22) var own_b: texture_2d<f32>;
@group(1) @binding(23) var own_m: texture_2d<f32>;
@group(1) @binding(24) var rec_a: texture_2d<f32>;
@group(1) @binding(25) var rec_b: texture_2d<f32>;
@group(1) @binding(26) var out_a_final: texture_storage_2d<rgba16float, write>;
@group(1) @binding(27) var out_b_final: texture_storage_2d<rgba16float, write>;
@group(1) @binding(28) var rec_n: texture_2d<f32>;
// temporal: what each tile holds (TILE_*); tiles: that of the tiles around it.
@group(1) @binding(29) var tile_out: texture_storage_2d<r32uint, write>;
// tiles: `temporal`'s; spatial and reconstruct: `tiles`'s.
@group(1) @binding(30) var tile_in: texture_2d<u32>;

// A tile is a workgroup's pixels. What its pixels hold, a pixel without a
// sample nothing: some light, some shadow.
const TILE_SIDE: i32 = 8;
const TILE_LIT: u32 = 1u;
const TILE_DARK: u32 = 2u;
const TILE_MIXED: u32 = 3u;
// The records of the tile are read by a tile the filter runs in.
const TILE_READ: u32 = 4u;
// The tiles around one its pixels' light can come from. A visibility's disc
// reaches at most `young_reach(1)` blocks (less than a tile), its hit distance
// is pooled 8 pixels around, the second iteration adds one and `reconstruct`
// two; four tiles hold all of it with room to spare.
const TILE_REACH: i32 = 4;

// An irradiance record is valid over a radius of its harmonic mean hit
// distance (Ward 1988: the error of using it at distance d is d / R), never
// below the diagonal of the pixel that holds it.
const RADIUS_MIN_PIXELS: f32 = 1.41421356;
// The spatial stage's disc on iteration 0 (a short history's fill): a Vogel
// spiral, its centre besides.
const DISC_TAU: f32 = 6.2831853;
const DISC_GOLDEN_ANGLE: f32 = 2.39996323;
const DISC_TAPS: i32 = 12;
// Under 3 / 25, the least distance from the samples' mean at which `temporal`
// pulls a visibility's history in.
const VIS_EVEN: f32 = 0.119;

// The blocks around a record of `length` frames whose records stand, with
// it, on a settled estimate's samples: a disc of radius r holds about r^2 of
// them behind its weights and the geometry's.
fn young_reach(length: f32) -> f32 {
    return sqrt(DENOISE_SETTLED_SAMPLES / max(length, 1.0));
}

// Chroma ratios of real colours: Co / Y and Cg / Y stay within +-2 (pure
// red: Co / Y = 2).
const CHROMA_LIMIT: f32 = 2.0;
// Visibilities closer than this are the same, and one this near to all or
// nothing is that: a quarter of the step an 8-bit image shows, and what a half
// float's rounding leaves of a 1.
const VISIBILITY_STEP: f32 = 1.0 / 1024.0;
// The samples' worth the B-spline's 3x3 over records alike holds of each: one
// over the sum of its weights squared, (3 / 8)^2.
const KERNEL_WORTH: f32 = 64.0 / 9.0;
// A hit distance a half float cannot hold is no hit.
const NO_HIT: f32 = 65504.0;

struct Guide {
    // View-space position (metres), frame-space normal (what the
    // irradiance's b is dotted with), view-space normal (what positions
    // are), view depth.
    x: vec3<f32>,
    n: vec3<f32>,
    nv: vec3<f32>,
    depth: f32,
    sky: bool,
}

// The view-space point at pixel `q` (clamped into the image) of view depth
// `vd` (positive).
fn view_point(q: vec2<i32>, vd: f32) -> vec3<f32> {
    let ndc = helio_uv_to_ndc((vec2<f32>(q) + 0.5) / vec2<f32>(params.size));
    let kx = params.view_x;
    let ky = params.view_y;
    return vec3<f32>(
        ndc.x * (kx.x * vd + kx.y) + kx.z * vd + kx.w,
        ndc.y * (ky.x * vd + ky.y) + ky.z * vd + ky.w,
        -vd,
    );
}

fn guide(p: vec2<i32>) -> Guide {
    let size = vec2<i32>(params.size);
    let q = clamp(p, vec2<i32>(0), size - 1);
    let vd = textureLoad(guide_depth, q, 0).r;
    var g: Guide;
    g.sky = vd <= 0.0;
    if g.sky {
        return g;
    }
    g.x = view_point(q, vd);
    g.depth = vd;
    g.n = normalize(textureLoad(guide_normal, q, 0).xyz);
    g.nv = (params.view_rotation * vec4<f32>(g.n, 0.0)).xyz;
    return g;
}

// ── The light's edges ──
//
// A filter whose result is the next frame's history (`fed_back`) reaches a
// block further every frame: over a history of 32 frames five blocks, across
// every edge the light has that no guide shows (what a small bright spot
// beside a lamp throws of a pillar's shadow). So what passes between two places
// also goes by how far apart the light is that their histories held before this
// frame's samples came: further than that many samples leave it uncertain, and
// it is an edge. No sample has a say in where its own light goes, so rare bright
// ones spread as before. The weight is the same from either side, and what it
// stops stays where it was: light is moved less, never made or lost.

// Whether the filter's result is the next frame's history.
fn fed_back() -> bool {
    return DENOISE_LENGTHS && !DENOISE_VISIBILITY;
}

// M of such a history: the luminance it held before this frame's sample (on the
// drawn face, whatever a normal map does; below 0: none) and its length now, in
// half floats. The length's bits are the upper ones: up to DENOISE_LONGEST and
// from DENOISE_SHORTEST they make no NaN, infinity or denormal of the whole, which
// the texture keeps as it is.
const DENOISE_LONGEST: f32 = 1024.0;
const DENOISE_SHORTEST: f32 = 1.0 / 1024.0;
fn held_pack(was: f32, length: f32) -> f32 {
    if length <= 0.0 { return 0.0; }
    return bitcast<f32>(pack2x16float(vec2<f32>(min(was, 65504.0), clamp(length, DENOISE_SHORTEST, DENOISE_LONGEST))));
}

fn held_unpack(m: f32) -> vec2<f32> {
    return unpack2x16float(bitcast<u32>(m));
}

// The share of what would pass between two places that does, by the light their
// histories held (`held_unpack`): all where they held the same, half where they
// differ by the noise (DENOISE_SAMPLE_NOISE) of the two means.
fn light_stop(p: vec2<f32>, q: vec2<f32>) -> f32 {
    if !fed_back() || p.x < 0.0 || q.x < 0.0 || p.y <= 0.0 || q.y <= 0.0 { return 1.0; }
    let apart = p.x - q.x;
    let mean = 0.5 * (p.x + q.x);
    let noise = DENOISE_SAMPLE_NOISE * DENOISE_SAMPLE_NOISE * (1.0 / p.y + 1.0 / q.y) * mean * mean;
    return select(1.0, noise / (noise + apart * apart), apart != 0.0);
}

// The representative pixel of block `b` (its centre, inside the image).
fn representative(b: vec2<i32>) -> vec2<i32> {
    let side = i32(DENOISE_SIDE);
    return min(b * side + side / 2, vec2<i32>(params.size) - 1);
}

fn footprint(g: Guide) -> f32 {
    return params.pixel_scale * g.depth;
}

fn effective_penumbra_scale() -> f32 {
    let dyn_scale = textureLoad(visibility_scale, vec2<i32>(0), 0);
    return select(params.penumbra_scale, dyn_scale.x, dyn_scale.y > 0.0);
}

// The radius over which the record at `g` (its 1 / hit distance) holds.
fn record_radius(g: Guide, inverse_hit: f32) -> f32 {
    let min_r = RADIUS_MIN_PIXELS * footprint(g);
    if DENOISE_VISIBILITY && !(inverse_hit > 0.0) {
        return min_r;
    }
    let numerator = select(1.0, effective_penumbra_scale(), DENOISE_VISIBILITY);
    return max(numerator / max(inverse_hit, 1e-12), min_r);
}

// The drawn face at pixel `p`, which holds a surface, in view space.
fn face_at(p: vec2<i32>) -> vec3<f32> {
    let f = history_face(textureLoad(guide_face, p, 0).r);
    return (params.view_rotation * vec4<f32>(f, 0.0)).xyz;
}

// Whether `q` lies on `p`'s surface, whose drawn face is `face`: the frame's
// surface stops, in view space.
fn surface_weight(p: Guide, face: vec3<f32>, q: Guide) -> f32 {
    return surface_stops_weight(p.x, p.nv, face, q.x, q.nv, footprint(p));
}

// How well the irradiance of a record at `q`, valid over `radius`, serves `p`.
fn geometry_weight(p: Guide, face: vec3<f32>, q: Guide, radius: f32) -> f32 {
    return saturate(1.0 - distance(p.x, q.x) / radius) * surface_weight(p, face, q);
}

// The view-space point at pixel `q` and a pixel's footprint there (0: the
// sky), as the surface stops' walk reads the frame's depth
// (`surface_stops_seen`).
fn surface_stops_point(q: vec2<i32>) -> vec4<f32> {
    let vd = textureLoad(guide_depth, q, 0).r;
    if vd <= 0.0 { return vec4<f32>(0.0); }
    return vec4<f32>(view_point(q, vd), params.pixel_scale * vd);
}

// Whether the frame's depth shows nothing between pixels `a` and `b` (their
// guides `ga`, `gb`) that stands out of both receivers' surfaces
// (`surface_stops_seen`).
fn seen(a: vec2<i32>, b: vec2<i32>, ga: Guide, gb: Guide) -> bool {
    return surface_stops_seen(a, b, ga.x, ga.nv, gb.x, gb.nv);
}

// ── What a workgroup shares ──
//
// The pixels of an 8x8 group read the same few blocks around them. Where an
// irradiance's blocks are of several pixels, each is loaded, and its place
// worked out, once a group (`temporal`'s samples, `reconstruct`'s records).
// `shared_from`: the first block of the group's window; `shared_wide`: its
// side, 0 where nothing is shared. A pixel none of whose nearest records holds
// its surface loads the blocks past the window itself.
//
// Only where it is faster (lib.rs, "Cost"): the texture cache serves a block a
// pixel, a visibility's mostly even blocks and the spatial stage's records
// for less than a workgroup's memory and its barriers cost.
const GROUP: i32 = 8;
// The widest window: the 2x2 blocks nearest any pixel of a group, for blocks
// of 2x2 pixels.
const BLOCKS_WIDE: i32 = 6;

var<private> shared_from: vec2<i32>;
var<private> shared_wide: i32;

// The first of the 2x2 blocks nearest pixel `p`.
fn nearest_blocks(p: vec2<i32>) -> vec2<i32> {
    return vec2<i32>(floor((vec2<f32>(p) + 0.5) / f32(DENOISE_SIDE) - 0.5));
}

// The pixel stages' window of group `group`.
fn share_blocks(group: vec2<u32>) {
    shared_from = nearest_blocks(vec2<i32>(group) * GROUP);
    shared_wide = select(GROUP / i32(DENOISE_SIDE) + 2, 0, DENOISE_SIDE == 1u);
}

// Block `q`'s place in the window (-1: outside it, or nothing is shared).
fn shared_at(q: vec2<i32>) -> i32 {
    if DENOISE_VISIBILITY {
        return -1;
    }
    let o = q - shared_from;
    return select(-1, o.y * shared_wide + o.x, all(o >= vec2<i32>(0)) && all(o < vec2<i32>(shared_wide)));
}

// How many of the 2x2 blocks nearest a pixel weigh anything in its tent: its
// own alone where every pixel is a block.
fn near_count() -> i32 {
    return select(4, 1, DENOISE_SIDE == 1u);
}

fn inverse_hit(hit: f32) -> f32 {
    let finite = (bitcast<u32>(hit) & 0x7f800000u) != 0x7f800000u;
    return select(0.0, 1.0 / max(hit, 1e-6), finite && hit < NO_HIT);
}

fn finite4(v: vec4<f32>) -> vec4<f32> {
    let exponent = bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u);
    return select(v, vec4<f32>(0.0), exponent == vec4<u32>(0x7f800000u));
}

// The luminance of linear irradiance (a, b) at normal `n`, as a weight
// (never below 0).
fn luma_at(a: f32, b: vec3<f32>, n: vec3<f32>) -> f32 {
    return max(a + dot(b, n), 0.0);
}

// A history whose luminance at the pixel was `was`, at `now`. Light that left
// takes its share of everything; light that came has no direction the history
// knows, so it adds the same to every normal, in the history's own colour.
fn moved(s: State, was: f32, now: f32) -> State {
    let ratio = select(0.0, now / was, was > 0.0);
    let left = min(ratio, 1.0);
    return State(vec4<f32>(s.a.x * left + max(now - was, 0.0), s.a.yz * ratio, s.a.w), s.b * left);
}

// Chroma ratios from chroma summed times luminance and that luminance's sum
// (none where no light: its colour does not matter).
fn chroma_ratio(chroma: vec2<f32>, luma: f32) -> vec2<f32> {
    return select(vec2<f32>(0.0), chroma / luma, luma > 0.0);
}

// A pixel's state while it is blended: (a, Co, Cg, 1 / hit) with the chroma
// times the luminance at the pixel's normal (so blending by any weight
// averages the ratios by luminance), (b).
struct State {
    a: vec4<f32>,
    b: vec3<f32>,
}

// A visibility's 1 / blocker distance is a mean over what met a blocker: where
// a tenth of the light is stopped, one over every sample would put what stops
// it ten times as far. `near` is a sum over them, `blocked` their weight.
fn blocker_mean(near: f32, blocked: f32) -> f32 {
    return select(0.0, near / blocked, blocked > 0.0);
}

// Whether two visibilities are the same to the eye.
fn same_visibility(a: vec4<f32>, b: vec4<f32>) -> bool {
    return all(abs(a.rgb - b.rgb) <= vec3<f32>(VISIBILITY_STEP));
}

fn state_scaled(s: State, w: f32) -> State {
    return State(s.a * w, s.b * w);
}

fn state_add(x: State, y: State) -> State {
    return State(x.a + y.a, x.b + y.b);
}

fn load_history(t: vec2<i32>, n: vec3<f32>) -> State {
    let a = finite4(textureLoad(hist_a_in, t, 0));
    if DENOISE_VISIBILITY {
        return State(max(a, vec4<f32>(0.0)), vec3<f32>(0.0));
    }
    let b = finite4(textureLoad(hist_b_in, t, 0));
    let y = luma_at(a.x, b.xyz, n);
    return State(vec4<f32>(a.x, a.yz * y, b.w), b.xyz);
}

// The frames the history at pixel `t` holds.
fn history_length(t: vec2<i32>) -> f32 {
    if DENOISE_LENGTHS {
        let m = textureLoad(hist_m_in, t, 0).x;
        return select(m, held_unpack(m).y, fed_back());
    }
    return max(finite4(textureLoad(hist_a_in, t, 0)).w, 0.0);
}

// The samples' worth an estimate of `length` frames reports (A's w): -1
// for no light.
fn worth(length: f32) -> f32 {
    return select(-1.0, length, length > 0.0);
}

var<private> tile_holds: u32;

fn store_temp(p: vec2<i32>, s: State, length: f32, was: f32, n: vec3<f32>) {
    if DENOISE_VISIBILITY {
        if length > 0.0 {
            tile_holds = select(0u, TILE_LIT, any(s.a.rgb > vec3<f32>(VISIBILITY_STEP)))
                | select(0u, TILE_DARK, any(s.a.rgb < vec3<f32>(1.0 - VISIBILITY_STEP)));
        }
        textureStore(temp_a_out, p, half4(select(DENOISE_VISIBILITY_NONE, s.a, length > 0.0), p, 0u));
        textureStore(temp_m_out, p, vec4<f32>(length, 0.0, 0.0, 0.0));
        return;
    }
    let chroma = chroma_ratio(s.a.yz, luma_at(s.a.x, s.b, n));
    textureStore(temp_a_out, p, half4(vec4<f32>(s.a.x, chroma, worth(length)), p, 0u));
    textureStore(temp_b_out, p, half4(vec4<f32>(s.b, s.a.w), p, 1u));
    if DENOISE_LENGTHS {
        textureStore(temp_m_out, p, vec4<f32>(held_pack(was, length), 0.0, 0.0, 0.0));
    }
}

// The mean luminance the histories of the 5x5 blocks around pixel `p` hold (a
// block apart: the pixels of one share its samples).
fn held_around(p: vec2<u32>, n: vec3<f32>) -> f32 {
    let was = vec2<i32>(floor(history_pixel(textureLoad(history_pixels, vec2<i32>(p), 0), p).previous));
    var sum = 0.0;
    var count = 0.0;
    for (var j = 0; j < 25; j++) {
        let q = was + vec2<i32>(j % 5 - 2, j / 5 - 2) * i32(DENOISE_SIDE);
        if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.size)) || history_length(q) <= 0.0 {
            continue;
        }
        let h = load_history(q, n);
        sum += luma_at(h.a.x, h.b, n);
        count += 1.0;
    }
    return sum / max(count, 1.0);
}

// The frames of a visibility's history worth keeping at `g`, read `at` texels
// into the previous raster, with a blocker `1 / inverse_hit` away. A bilinear
// read at a fraction f spreads what it reads with variance f (1 - f) texels^2
// an axis, and a running mean of N frames has been read N - 1 times on
// average: kept for longer than here, an edge that moves on the screen blurs
// past its own penumbra, a ramp whose variance is its width squared over 12.
fn resampled_kept(g: Guide, at: vec2<f32>, inverse_hit: f32) -> f32 {
    if inverse_hit <= 0.0 {
        return params.max_history;
    }
    let f = fract(at);
    let spread = max(f.x * (1.0 - f.x), f.y * (1.0 - f.y));
    let edge = max(record_radius(g, inverse_hit) / footprint(g), RADIUS_MIN_PIXELS * f32(DENOISE_SIDE));
    return edge * edge / (12.0 * max(spread, 1e-6));
}

// A traced sample of this frame: the pixel it was traced at, that pixel's
// guides (`sky`: it holds no surface, or the block is past the image's edge)
// and its texels.
struct Traced {
    at: vec2<i32>,
    g: Guide,
    s0: vec4<f32>,
    s1: vec4<f32>,
}

var<workgroup> group_traced: array<Traced, BLOCKS_WIDE * BLOCKS_WIDE>;

// A traced pixel's share of pixel `p` within its block: a tent of the block.
fn tent_weight(p: vec2<i32>, traced: vec2<i32>) -> f32 {
    let tent = saturate(1.0 - abs(vec2<f32>(p - traced)) / f32(DENOISE_SIDE));
    return tent.x * tent.y;
}

// Block `block`'s sample, for pixel `p` alone or (`every`) any pixel: one
// whose tent does not reach `p` is not loaded, and at `p` itself its guides
// are `own`.
fn load_traced(block: vec2<i32>, p: vec2<i32>, own: Guide, every: bool) -> Traced {
    var t: Traced;
    t.g.sky = true;
    if any(block < vec2<i32>(0)) || any(block >= vec2<i32>(params.traced)) {
        return t;
    }
    t.at = vec2<i32>(denoise_traced_pixel(vec2<u32>(block), params.frame, DENOISE_SIDE, params.size));
    if !every && tent_weight(p, t.at) <= 0.0 {
        return t;
    }
    if !every && all(t.at == p) {
        t.g = own;
    } else {
        t.g = guide(t.at);
    }
    t.s0 = textureLoad(signal0, block, 0);
    if !DENOISE_VISIBILITY {
        t.s1 = textureLoad(signal1, block, 0);
    }
    return t;
}

fn traced_at(block: vec2<i32>, p: vec2<i32>, own: Guide) -> Traced {
    let i = shared_at(block);
    if i >= 0 {
        return group_traced[i];
    }
    return load_traced(block, p, own, false);
}

// This frame's visibility where the samples of the 2x2 blocks from `first`
// are one and the same, whose mean no weight changes (w the mean 1 / blocker
// distance of those that weigh, `near_count`); w -1 where they differ, or one of the blocks holds none (or
// the signal is no visibility).
fn even_samples(first: vec2<i32>) -> vec4<f32> {
    let none = vec4<f32>(-1.0);
    if !(DENOISE_VISIBILITY && DENOISE_EVEN) || any(first < vec2<i32>(0)) || any(first + 1 >= vec2<i32>(params.traced)) {
        return none;
    }
    let s = textureLoad(signal0, first, 0);
    if s.w < 0.0 {
        return none;
    }
    var near = inverse_hit(s.w);
    var blocked = f32(near > 0.0);
    for (var i = 1; i < 4; i++) {
        let t = textureLoad(signal0, first + vec2<i32>(i & 1, i >> 1u), 0);
        if t.w < 0.0 || any(t.rgb != s.rgb) {
            return none;
        }
        if i >= near_count() {
            continue;
        }
        let one = inverse_hit(t.w);
        near += one;
        blocked += f32(one > 0.0);
    }
    return vec4<f32>(finite4(s).rgb, blocker_mean(near, blocked));
}

@compute @workgroup_size(8, 8)
fn temporal(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32, @builtin(global_invocation_id) id: vec3<u32>) {
    if !DENOISE_VISIBILITY {
        share_blocks(group.xy);
        let wide = shared_wide;
        if i32(lane) < wide * wide {
            var none: Guide;
            group_traced[lane] = load_traced(shared_from + vec2<i32>(i32(lane) % wide, i32(lane) / wide), vec2<i32>(0), none, true);
        }
        workgroupBarrier();
    }
    if all(id.xy < params.size) {
        temporal_pixel(id.xy);
    }
}

fn temporal_pixel(id: vec2<u32>) {
    let p = vec2<i32>(id);
    var empty: State;
    let g = guide(p);
    if g.sky {
        store_temp(p, empty, 0.0, -1.0, vec3<f32>(0.0));
        return;
    }
    let face = face_at(p);
    // This frame's samples at the pixel.
    let first = nearest_blocks(p);
    var fresh: State;
    var weight = 0.0;
    var confidence = 0.0;
    var change = 0.0;
    var blocked = 0.0;
    let even = even_samples(first);
    if even.w >= 0.0 {
        fresh = State(even, vec3<f32>(0.0));
        blocked = select(0.0, 1.0, even.w > 0.0);
        confidence = 1.0;
        weight = 1.0;
    }
    for (var i = 0; i < near_count() && even.w < 0.0; i++) {
        // Blocks past the image's edge hold no sample (their share of the
        // tent is lost: an edge pixel's sample counts a little less).
        let traced = traced_at(first + vec2<i32>(i & 1, i >> 1u), p, g);
        let t = traced.at;
        let gt = traced.g;
        if gt.sky {
            continue;
        }
        let w_space = tent_weight(p, t);
        if w_space <= 0.0 {
            continue;
        }
        let s0 = finite4(traced.s0);
        // Within the block's tent by its surface alone: a sample's own ray
        // length goes with the light it found (a near source is short), so
        // a radius from it would weigh the sample by its light; contact
        // detail finer than a block is the producer's (a gather's near
        // field), and the records' radius stops the spatial stage.
        let w = w_space * surface_weight(g, face, gt);
        if w <= 0.0 || !seen(p, t, g, gt) {
            continue;
        }
        if DENOISE_VISIBILITY {
            if s0.w < 0.0 {
                continue;
            }
            let near = inverse_hit(s0.w);
            fresh = state_add(fresh, State(vec4<f32>(s0.rgb, near) * w, vec3<f32>(0.0)));
            blocked += select(0.0, w, near > 0.0);
            confidence += w;
            weight += w;
        } else {
            let s1 = finite4(traced.s1);
            let l = denoise_irradiance_linear(s0, s1, gt.n);
            let y = l.x + dot(l.yzw, g.n);
            // Chroma as ratios to the sample's own luminance: exact for each
            // sample of one colour whatever normal it was traced at; carried
            // times the luminance it scales.
            let chroma = clamp(s0.yz / max(s0.x, 1e-12), vec2<f32>(-CHROMA_LIMIT), vec2<f32>(CHROMA_LIMIT));
            fresh = state_add(fresh, State(vec4<f32>(l.x, chroma * max(y, 0.0), inverse_hit(s0.w)) * w, l.yzw * w));
            confidence += w * select(1.0, saturate(s1.w), DENOISE_CONFIDENCE);
            change += w * select(0.0, s1.w, DENOISE_CHANGE);
            weight += w;
        }
    }
    // The history where the pixel was.
    var history: State;
    var length = 0.0;
    var moved_by = vec2<f32>(0.0);
    if params.primed != 0u {
        let hp = history_pixel(textureLoad(history_pixels, p, 0), id);
        moved_by = hp.previous - 0.5;
        let taps = history_taps(hp);
        let footprint = history_taps_weight(taps);
        if footprint > 1e-3 {
            var held = 0.0;
            var h_weight = 0.0;
            var h_blocked = 0.0;
            for (var i = 0u; i < 4u; i++) {
                let w = taps.weights[i];
                if w > 0.0 {
                    let t = history_tap(taps, i);
                    // A tap that holds no sample yet holds no light either:
                    // it says nothing, not black.
                    let samples = history_length(t);
                    if samples <= 0.0 {
                        continue;
                    }
                    let tap = load_history(t, g.n);
                    history = state_add(history, state_scaled(tap, w));
                    h_blocked += select(0.0, w, tap.a.w > 0.0);
                    held += samples * w;
                    h_weight += w;
                }
            }
            if h_weight > 1e-3 {
                let h_near = blocker_mean(history.a.w, h_blocked);
                history = state_scaled(history, 1.0 / h_weight);
                if DENOISE_VISIBILITY {
                    history.a.w = h_near;
                }
                // The taps that held the surface, renormalised, with the
                // samples they hold: the share of the footprint that held it
                // says where the history is read from, not how many samples it
                // rests on. (Scaled by that share, a history under sub-pixel
                // detail the jitter moves, a canopy's leaves, lost what it
                // missed every frame and never grew past a frame or two.)
                length = held / h_weight;
            }
        }
    }
    // NRD SIGMA-style visibility clamping of the history. Use a 5x5 same-surface
    // block neighborhood with a minimum count guard (`v_count >= 4`) so 1-SPP
    // binary soft penumbrae and isolated distant ridge pixels keep accumulating
    // cleanly, and softly shorten history via `smoothstep` over `[v_pad, 2*v_pad]`
    // while snapping genuine shadow step changes within 1-2 frames.
    // A history that this frame's own samples agree with has nothing to snap to.
    let agrees = even.w >= 0.0 && same_visibility(history.a, even);
    if DENOISE_VISIBILITY && params.primed != 0u && length > 0.0 && !agrees {
        let side = DENOISE_SIDE;
        let center_block = p / vec2<i32>(i32(side));
        let hist_r = saturate(history.a.rgb);
        // The range below is never narrower than 3 / 25 to either side of the
        // samples' mean, so a history no sample is further from is in it: where
        // the light is even, the samples alone say so, without their surfaces.
        var apart = false;
        for (var j = 0; j < 25 && !apart; j++) {
            let nb = center_block + vec2<i32>(j % 5 - 2, j / 5 - 2);
            if any(nb < vec2<i32>(0)) || any(nb >= vec2<i32>(params.traced)) {
                continue;
            }
            let ns0 = finite4(textureLoad(signal0, nb, 0));
            apart = ns0.w >= 0.0 && any(abs(saturate(ns0.rgb) - hist_r) > vec3<f32>(VIS_EVEN));
        }
        let depth_tol = max(0.05 * g.depth, footprint(g) * 4.0);
        var v_sum = vec3<f32>(0.0);
        var v_sq = vec3<f32>(0.0);
        var v_count = 0.0;
        for (var j = 0; j < 25 && apart; j++) {
            let nb = center_block + vec2<i32>(j % 5 - 2, j / 5 - 2);
            if any(nb < vec2<i32>(0)) || any(nb >= vec2<i32>(params.traced)) {
                continue;
            }
            let nt = vec2<i32>(denoise_traced_pixel(vec2<u32>(nb), params.frame, side, params.size));
            let nvd = textureLoad(guide_depth, nt, 0).r;
            if nvd <= 0.0 || abs(nvd - g.depth) > depth_tol {
                continue;
            }
            let nn_raw = textureLoad(guide_normal, nt, 0).xyz;
            let nn_len2 = dot(nn_raw, nn_raw);
            if nn_len2 < 1e-6 || dot(g.n, nn_raw * inverseSqrt(nn_len2)) < 0.75 {
                continue;
            }
            let ns0 = finite4(textureLoad(signal0, nb, 0));
            if ns0.w < 0.0 {
                continue;
            }
            let vr = saturate(ns0.rgb);
            v_sum += vr;
            v_sq += vr * vr;
            v_count += 1.0;
        }
        if v_count >= 4.0 {
            let v_mean = v_sum / v_count;
            let v_var = max(v_sq / v_count - v_mean * v_mean, vec3<f32>(0.0));
            let v_sigma = sqrt(v_var);
            // Blocks that all agree still leave the share they were drawn
            // from uncertain: n of them seen lit are compatible with 1 - 3 / n
            // (95%, the rule of three).
            let v_pad = max(2.0 * v_sigma, vec3<f32>(3.0 / v_count));
            let dist = abs(hist_r - v_mean);
            if any(dist > v_pad) {
                // A share that went from one end to the other is a change
                // however few blocks tell it, and a change of one channel (a
                // coloured glass that came or went) is one of the light.
                let decay = smoothstep(v_pad, min(2.0 * v_pad, vec3<f32>(1.0)), dist);
                // Pulled towards the mean until every channel is in its range:
                // each clamped by itself would change the light's colour.
                let kept = v_pad / max(dist, v_pad);
                history.a = vec4<f32>(mix(v_mean, hist_r, min(kept.r, min(kept.g, kept.b))), history.a.w);
                length *= 1.0 - max(decay.r, max(decay.g, decay.b));
            }
        }
    }
    if weight > 0.0 {
        let near = blocker_mean(fresh.a.w, blocked);
        fresh = state_scaled(fresh, 1.0 / weight);
        if DENOISE_VISIBILITY {
            // Samples that met nothing say nothing of what the others met.
            fresh.a.w = select(history.a.w, near, near > 0.0);
            history.a.w = select(fresh.a.w, history.a.w, history.a.w > 0.0);
        }
        var still = confidence / weight;
        if change != 0.0 && length > 0.0 {
            let was = luma_at(history.a.x, history.b, g.n);
            let now = max(was + change / weight, 0.0);
            history = moved(history, was, now);
            still = min(was, now) / max(max(was, now), 1e-20);
        }
        length = denoise_history_kept(length, still);
        if DENOISE_VISIBILITY && !agrees {
            length = min(length, resampled_kept(g, moved_by, history.a.w));
        }
        if !DENOISE_VISIBILITY && length > 0.0 {
            let y = luma_at(fresh.a.x, fresh.b, g.n);
            let own = luma_at(history.a.x, history.b, g.n);
            var share = 1.0;
            if y > DENOISE_OUTLIER * own {
                share = denoise_outlier_share(y, max(own, held_around(id, g.n)));
            }
            fresh = State(vec4<f32>(fresh.a.xyz * share, fresh.a.w), fresh.b * share);
        }
    }
    var was = -1.0;
    if fed_back() && length > 0.0 {
        was = luma_at(history.a.x, history.b, history_face(textureLoad(guide_face, p, 0).r));
    }
    let total = min(length + weight, params.max_history);
    if total <= 0.0 {
        store_temp(p, empty, 0.0, -1.0, g.n);
        return;
    }
    let alpha = select(0.0, weight / total, weight > 0.0);
    store_temp(p, State(mix(history.a, fresh.a, alpha), mix(history.b, fresh.b, alpha)), total, was, g.n);
}

// What each pixel of the group holds: written by its own invocation, as the
// memory comes uncleared (`Kernels::new`).
var<workgroup> tile_pixels: array<u32, 64>;

// `temporal`, and what its tile holds.
@compute @workgroup_size(8, 8)
fn temporal_tiles(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    if all(id.xy < params.size) {
        temporal_pixel(id.xy);
    }
    tile_pixels[index] = tile_holds;
    workgroupBarrier();
    if index == 0u {
        var all = 0u;
        for (var i = 0; i < 64; i++) { all |= tile_pixels[i]; }
        textureStore(tile_out, tile.xy, vec4<u32>(all, 0u, 0u, 0u));
    }
}

// What the tiles a pixel of this one can take light from hold. Where that is
// nothing but light or nothing but shadow, every weighted mean of it is it:
// `reconstruct` writes the pixel's own and the spatial stage need not run,
// unless a tile beside this one reads its records.
@compute @workgroup_size(8, 8)
fn tiles(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = vec2<i32>((params.size + 7u) / 8u);
    let t = vec2<i32>(id.xy);
    if any(t >= count) {
        return;
    }
    var near = 0u;
    var far = 0u;
    for (var y = -TILE_REACH - 1; y <= TILE_REACH + 1; y++) {
        for (var x = -TILE_REACH - 1; x <= TILE_REACH + 1; x++) {
            let q = t + vec2<i32>(x, y);
            if any(q < vec2<i32>(0)) || any(q >= count) {
                continue;
            }
            let holds = textureLoad(tile_in, q, 0).x;
            far |= holds;
            near |= select(0u, holds, max(abs(x), abs(y)) <= TILE_REACH);
        }
    }
    textureStore(tile_out, t, vec4<u32>(near | select(0u, TILE_READ, far == TILE_MIXED), 0u, 0u, 0u));
}

@compute @workgroup_size(8, 8)
fn records(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= params.traced) {
        return;
    }
    let b = vec2<i32>(id.xy);
    let r = representative(b);
    textureStore(rec_a_out, b, textureLoad(rec_temp_a, r, 0));
    if !DENOISE_VISIBILITY {
        textureStore(rec_b_out, b, textureLoad(rec_temp_b, r, 0));
        return;
    }
    let length = textureLoad(rec_temp_m, r, 0).x;
    textureStore(rec_n_out, b, vec4<f32>(length, length, 0.0, 0.0));
}

// The linear B-spline's weight at tap `k` from the centre: 1/2, 1/4.
fn b1(k: i32) -> f32 {
    return select(0.25, 0.5, k == 0);
}

// Whether block `b` and the eight `step` blocks from it hold the same
// visibility.
fn even_records(b: vec2<i32>, step: i32) -> bool {
    let own = textureLoad(in_a, b, 0);
    if own.w < 0.0 {
        return false;
    }
    for (var j = 0; j < 9; j++) {
        let q = clamp(b + vec2<i32>(j % 3 - 1, j / 3 - 1) * step, vec2<i32>(0), vec2<i32>(params.traced) - 1);
        let tap = textureLoad(in_a, q, 0);
        if tap.w >= 0.0 && !same_visibility(tap, own) {
            return false;
        }
    }
    return true;
}

@compute @workgroup_size(8, 8)
fn spatial(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= params.traced) {
        return;
    }
    let b = vec2<i32>(id.xy);
    if DENOISE_TILES && (textureLoad(tile_in, b / TILE_SIDE, 0).x & TILE_READ) == 0u {
        return;
    }
    let rb = representative(b);
    let g = guide(rb);
    if g.sky {
        store_none(b, 0.0);
        return;
    }
    let held = textureLoad(in_n, b, 0);
    let length = select(max(held.w, 0.0), held.x, DENOISE_VISIBILITY);
    // Whether this record is young enough for the disc to reach past the 3x3.
    let reach = young_reach(length);
    let young = reach > 2.0;
    let disc = iteration.x == 0u && young;
    // Visibility pools blocker `1/d` wider so pixels just outside a far
    // blocker's edge still pick up its penumbra radius.
    let pool_step = select(1, max(1, 8 / i32(DENOISE_SIDE)), DENOISE_VISIBILITY && iteration.x == 0u);
    // A settled record among records alike: whatever the taps weigh, their
    // mean is its own.
    if DENOISE_VISIBILITY && DENOISE_EVEN && !young && even_records(b, pool_step) {
        textureStore(out_a, b, textureLoad(in_a, b, 0));
        let samples = select(length, textureLoad(in_n, b, 0).y, iteration.x > 0u);
        textureStore(out_n, b, vec4<f32>(length, samples * KERNEL_WORTH, 0.0, 0.0));
        return;
    }
    // One radius for every tap: the harmonic mean hit distance of the
    // footprint's records, each counted alike (a record's own ray lengths
    // go with its light, so a radius of its own would weigh it by its
    // light; pooled over the footprint, one record moves it by a ninth).
    let face = face_at(rb);
    var pooled = 0.0;
    var blocker_count = 0.0;
    var counted = 0.0;
    for (var j = 0; j < 9; j++) {
        let q = b + vec2<i32>(j % 3 - 1, j / 3 - 1) * pool_step;
        if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.traced)) {
            continue;
        }
        let tap_a = textureLoad(in_a, q, 0);
        if tap_a.w < 0.0 {
            continue;
        }
        if DENOISE_VISIBILITY {
            if tap_a.w > 0.0 {
                let gq_p = guide(representative(q));
                if !gq_p.sky && surface_weight(g, face, gq_p) > 0.0 {
                    pooled += tap_a.w;
                    blocker_count += 1.0;
                }
            }
        } else {
            pooled += textureLoad(in_b, q, 0).w;
        }
        counted += 1.0;
    }
    let pooled_inv = select(
        pooled / max(counted, 1.0),
        select(0.0, pooled / blocker_count, blocker_count > 0.0),
        DENOISE_VISIBILITY,
    );
    var radius = record_radius(g, pooled_inv);
    // A young record is filled in from as far as its disc reaches; a settled
    // one needs no reach past the light's own scale, and more would soften
    // local lights' cutoffs. A shadow is never spread over more than its own
    // penumbra: a contact stays sharp however young.
    let block_fp = max(footprint(g) * f32(DENOISE_SIDE), 1e-6);
    if young && !DENOISE_VISIBILITY {
        radius = max(radius, reach * block_fp);
    }
    // The disc's radius in blocks.
    let disc_radius = min(reach, radius / block_fp);
    // Turned a quarter from block to block in each 2x2, the same every frame:
    // a still image does not shimmer, and the 3x3 after it joins all four.
    let bayer = (u32(b.y) & 1u) * 2u + ((u32(b.x) ^ u32(b.y)) & 1u);
    let turn = (f32(bayer) * 0.25) * DISC_TAU;
    var sum_a = vec4<f32>(0.0);
    var sum_b = vec4<f32>(0.0);
    var sum_luma = 0.0;
    var sum_blocked = 0.0;
    var sum_spread = 0.0;
    var total = 0.0;
    // What the light's edges stop of the taps stays with the record itself.
    var held_here = vec2<f32>(-1.0);
    var stopped = 0.0;
    if fed_back() { held_here = held_unpack(textureLoad(temp_m, rb, 0).x); }
    let taps = select(9, DISC_TAPS + 1, disc);
    let centre = select(4, 0, disc);
    for (var k = 0; k < taps; k++) {
        // The record itself last.
        let j = select(select(k, k + 1, k >= centre), centre, k == taps - 1);
        var o = vec2<i32>(j % 3 - 1, j / 3 - 1);
        var w = b1(abs(o.x)) * b1(abs(o.y));
        if disc {
            // The centre, then the spiral.
            let r = sqrt(max(f32(j) - 0.5, 0.0) / f32(DISC_TAPS));
            let angle = f32(j - 1) * DISC_GOLDEN_ANGLE + turn;
            o = select(vec2<i32>(round(vec2<f32>(cos(angle), sin(angle)) * (r * disc_radius))), vec2<i32>(0), j == 0);
            w = select(exp(-2.0 * r * r), 1.0, j == 0);
            if j > 0 && all(o == vec2<i32>(0)) {
                continue;
            }
        }
        let q = b + o;
        if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.traced)) {
            continue;
        }
        let fa = textureLoad(in_a, q, 0);
        if fa.w < 0.0 {
            continue;
        }
        if any(o != vec2<i32>(0)) {
            let rq = representative(q);
            let gq = guide(rq);
            if gq.sky {
                continue;
            }
            // The neighbour's record held over the footprint's radius, and
            // seen from ours.
            w *= geometry_weight(g, face, gq, radius);
            if w <= 0.0 || !seen(rb, rq, g, gq) {
                continue;
            }
            if fed_back() {
                let passes = w * light_stop(held_here, held_unpack(textureLoad(temp_m, rq, 0).x));
                stopped += w - passes;
                w = passes;
            }
        } else {
            w += stopped;
        }
        // The samples behind the neighbour's estimate: its history's length
        // before the first iteration, what that iteration left after.
        var nq = fa.w;
        if DENOISE_VISIBILITY {
            let n = textureLoad(in_n, q, 0);
            nq = select(n.x, n.y, iteration.x > 0u);
            sum_a += w * fa;
            sum_blocked += select(0.0, w, fa.w > 0.0);
        } else {
            let fb = textureLoad(in_b, q, 0);
            let y = luma_at(fa.x, fb.xyz, g.n);
            sum_a += w * vec4<f32>(fa.x, fa.yz * y, 0.0);
            sum_luma += w * y;
            sum_b += w * fb;
        }
        sum_spread += w * w / max(nq, 1e-6);
        total += w;
    }
    if total <= 0.0 {
        store_none(b, length);
        return;
    }
    let inv = 1.0 / total;
    // Rounded without bias, as every stored state (`half4`).
    let stream = 4u + 2u * iteration.x;
    // A weighted mean of independent estimates of n_q samples each holds
    // (sum w)^2 / sum (w^2 / n_q) samples' worth.
    let samples = total * total / sum_spread;
    if DENOISE_VISIBILITY {
        let near = blocker_mean(sum_a.w, sum_blocked);
        textureStore(out_a, b, half4(vec4<f32>(sum_a.xyz * inv, near), b, stream));
        textureStore(out_n, b, vec4<f32>(length, samples, 0.0, 0.0));
        return;
    }
    let chroma = chroma_ratio(sum_a.yz, sum_luma);
    textureStore(out_a, b, half4(vec4<f32>(sum_a.x * inv, chroma, samples), b, stream));
    textureStore(out_b, b, half4(sum_b * inv, b, stream + 1u));
}

// Block `b`'s record after an iteration that found no light for it.
fn store_none(b: vec2<i32>, length: f32) {
    textureStore(out_a, b, vec4<f32>(0.0, 0.0, 0.0, -1.0));
    if DENOISE_VISIBILITY {
        textureStore(out_n, b, vec4<f32>(length, 0.0, 0.0, 0.0));
    } else {
        textureStore(out_b, b, vec4<f32>(0.0));
    }
}

// A filtered record: the pixel that stands for it, that pixel's guides (`sky`:
// it holds no surface, or the block is past the image's edge), its A and B.
struct Record {
    at: vec2<i32>,
    g: Guide,
    a: vec4<f32>,
    b: vec4<f32>,
    // The light its history held (`held_unpack`).
    held: vec2<f32>,
}

var<workgroup> group_records: array<Record, BLOCKS_WIDE * BLOCKS_WIDE>;

// Block `q`'s record, for pixel `p` alone or (`every`) any pixel: one that
// weighs nothing at `p` (`record_share`, `far`) is not loaded, and at `p`
// itself its guides are `own`.
fn load_record(q: vec2<i32>, p: vec2<i32>, own: Guide, far: bool, every: bool) -> Record {
    var r: Record;
    r.g.sky = true;
    if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.traced)) {
        return r;
    }
    r.at = representative(q);
    if !every && record_share(p, r.at, far) <= 0.0 {
        return r;
    }
    r.a = textureLoad(rec_a, q, 0);
    if r.a.w < 0.0 {
        return r;
    }
    if !every && all(r.at == p) {
        r.g = own;
    } else {
        r.g = guide(r.at);
    }
    if !DENOISE_VISIBILITY {
        r.b = textureLoad(rec_b, q, 0);
    }
    if fed_back() { r.held = held_unpack(textureLoad(own_m, r.at, 0).x); }
    return r;
}

fn record_at(q: vec2<i32>, p: vec2<i32>, own: Guide, far: bool) -> Record {
    let i = shared_at(q);
    if i >= 0 {
        return group_records[i];
    }
    return load_record(q, p, own, far, false);
}

// The share of pixel `p` that the record standing at pixel `r` may take before
// its surface is asked: a tent of the block where that reaches (the nearest
// 2x2), all of it past them (`far`).
fn record_share(p: vec2<i32>, r: vec2<i32>, far: bool) -> f32 {
    return select(tent_weight(p, r), 1.0, far);
}

// The records a pixel gathered: sums weighted by how well each serves it.
struct Gathered {
    a: vec4<f32>,
    b: vec4<f32>,
    luma: f32,
    spread: f32,
    total: f32,
}

// Adds block `q`'s record to `sum`, as pixel `p` (guides `g`, drawn face
// `face`, its history's light `held`) sees it.
fn gather_record(sum: ptr<function, Gathered>, q: vec2<i32>, p: vec2<i32>, g: Guide, face: vec3<f32>, held: vec2<f32>, far: bool) {
    let record = record_at(q, p, g, far);
    if record.g.sky {
        return;
    }
    var w = record_share(p, record.at, far);
    if w <= 0.0 {
        return;
    }
    let inv_hit = select(record.b.w, record.a.w, DENOISE_VISIBILITY);
    w *= geometry_weight(g, face, record.g, record_radius(record.g, inv_hit)) * light_stop(held, record.held);
    if w <= 0.0 || !seen(p, record.at, g, record.g) {
        return;
    }
    add_record(sum, record, q, g, w);
}

// Adds `record`, block `q`'s, to `sum` by `w`, turned to the pixel of `g`.
fn add_record(sum: ptr<function, Gathered>, record: Record, q: vec2<i32>, g: Guide, w: f32) {
    if DENOISE_VISIBILITY {
        (*sum).a += w * record.a;
    } else {
        let y = luma_at(record.a.x, record.b.xyz, g.n);
        (*sum).a += w * vec4<f32>(record.a.x, record.a.yz * y, 0.0);
        (*sum).b += w * record.b;
        (*sum).luma += w * y;
    }
    var samples = record.a.w;
    if DENOISE_VISIBILITY {
        samples = textureLoad(rec_n, q, 0).y;
    }
    (*sum).spread += w * w / max(samples, 1e-6);
    (*sum).total += w;
}

// Adds block `q`'s record to `sum` as light found beside pixel `p` (guides
// `g`, drawn face `face`) and not on its surface: by a tent of twice the
// block's (a pixel where a record stands is beside the others too), as far as
// the pixel lies within a block of the record's own surface, by the share of
// the pixel's hemisphere the record's holds ((1 + cos) / 2,
// `SURFACE_STOPS_NORMAL_SHARE`), and less what `gather_record` counted
// already.
fn gather_beside(sum: ptr<function, Gathered>, q: vec2<i32>, p: vec2<i32>, g: Guide, face: vec3<f32>) {
    let record = record_at(q, p, g, true);
    if record.g.sky { return; }
    let off = abs(dot(record.g.nv, g.x - record.g.x)) / (f32(DENOISE_SIDE) * footprint(g));
    let tent = max(1.0 - abs(vec2<f32>(p - record.at)) / f32(2u * DENOISE_SIDE), vec2<f32>(0.0));
    let w = tent.x * tent.y * saturate(1.0 - off) * (0.5 + 0.5 * dot(g.n, record.g.n))
        * (1.0 - surface_weight(g, face, record.g));
    if w <= 0.0 || !seen(p, record.at, g, record.g) { return; }
    add_record(sum, record, q, g, w);
}

// Whether the records of the 2x2 blocks from `first` hold visibility `own`.
fn even_around(own: vec4<f32>, first: vec2<i32>) -> bool {
    if own.w < 0.0 {
        return false;
    }
    for (var i = 0; i < near_count(); i++) {
        let q = clamp(first + vec2<i32>(i & 1, i >> 1u), vec2<i32>(0), vec2<i32>(params.traced) - 1);
        if !same_visibility(textureLoad(rec_a, q, 0), own) {
            return false;
        }
    }
    return true;
}

@compute @workgroup_size(8, 8)
fn reconstruct(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32, @builtin(global_invocation_id) id: vec3<u32>) {
    if !DENOISE_VISIBILITY {
        share_blocks(group.xy);
        let wide = shared_wide;
        if i32(lane) < wide * wide {
            var none: Guide;
            group_records[lane] = load_record(shared_from + vec2<i32>(i32(lane) % wide, i32(lane) / wide), vec2<i32>(0), none, false, true);
        }
        workgroupBarrier();
    }
    if all(id.xy < params.size) {
        reconstruct_pixel(vec2<i32>(id.xy));
    }
}

fn reconstruct_pixel(p: vec2<i32>) {
    if DENOISE_TILES {
        let holds = textureLoad(tile_in, p / TILE_SIDE, 0).x & TILE_MIXED;
        if holds != TILE_MIXED {
            var own = textureLoad(own_a, p, 0);
            // A pixel without a sample takes what is around it, if any is
            // there; the sky holds none.
            if own.w < 0.0 && holds != 0u && textureLoad(guide_depth, p, 0).r > 0.0 {
                own = vec4<f32>(vec3<f32>(select(0.0, 1.0, holds == TILE_LIT)), 0.0);
            }
            textureStore(out_a_final, p, own);
            return;
        }
    }
    let g = guide(p);
    if g.sky {
        textureStore(out_a_final, p, vec4<f32>(0.0, 0.0, 0.0, -1.0));
        if !DENOISE_VISIBILITY {
            textureStore(out_b_final, p, vec4<f32>(0.0));
        }
        return;
    }
    let oa = textureLoad(own_a, p, 0);
    // The pixel's own samples: the temporal result's length.
    var own = max(oa.w, 0.0);
    if DENOISE_VISIBILITY {
        own = textureLoad(own_m, p, 0).x;
    }
    let first = nearest_blocks(p);
    if DENOISE_VISIBILITY && DENOISE_EVEN && even_around(oa, first) {
        textureStore(out_a_final, p, oa);
        return;
    }
    let face = face_at(p);
    var held = vec2<f32>(-1.0);
    if fed_back() { held = held_unpack(textureLoad(own_m, p, 0).x); }
    var ob = vec4<f32>(0.0);
    if !DENOISE_VISIBILITY {
        ob = textureLoad(own_b, p, 0);
    }
    // The filtered records of the nearest 2x2 blocks (a wider 4x4 where
    // none of them holds this surface: a feature narrower than a block).
    var near: Gathered;
    for (var i = 0; i < near_count(); i++) {
        gather_record(&near, first + vec2<i32>(i & 1, i >> 1u), p, g, face, held, false);
    }
    if near.total <= 0.0 {
        for (var i = 0; i < 16; i++) {
            let o = vec2<i32>(i % 4, i / 4) - 1;
            if any(o < vec2<i32>(0)) || any(o > vec2<i32>(1)) {
                gather_record(&near, first + o, p, g, face, held, true);
            }
        }
    }
    let total = near.total;
    var a = oa;
    var b = ob;
    if total > 0.0 {
        let n_s = min(total, 1.0) * total * total / near.spread;
        let sa = near.a / total;
        let sb = near.b / total;
        if DENOISE_VISIBILITY {
            a = select(mix(oa, sa, n_s / (n_s + max(own, 1e-6))), sa, oa.w < 0.0);
        } else {
            let chroma_s = chroma_ratio(near.a.yz, near.luma);
            if oa.w < 0.0 {
                a = vec4<f32>(sa.x, chroma_s, n_s);
                b = sb;
            } else {
                // By the samples each rests on: the pixel's own its length, the
                // records' what the spatial stage left them, as a weighted mean
                // of them holds, times the share of the pixel's tent their
                // geometry lets them serve (1 on an open surface; toward 0 at a
                // contact, where the pixel keeps its own). Neither depends on
                // the light, so the mix keeps the mean.
                let t = n_s / (n_s + max(own, 1e-6));
                let y_p = luma_at(oa.x, ob.xyz, g.n);
                let y_s = luma_at(sa.x, sb.xyz, g.n);
                let wy_p = (1.0 - t) * y_p;
                let wy_s = t * y_s;
                let chroma = select(oa.yz, (wy_p * oa.yz + wy_s * chroma_s) / (wy_p + wy_s), wy_p + wy_s > 0.0);
                // Two independent estimates mixed by the samples each rests
                // on hold their sum.
                a = vec4<f32>(mix(oa.x, sa.x, t), chroma, n_s + own);
                b = mix(ob, sb, t);
            }
        }
    }
    if !DENOISE_VISIBILITY && a.w < DENOISE_SETTLED_SAMPLES {
        // A surface with few samples of its own (thinner than a pixel, the
        // jitter takes it in and out of the image; or just come into view)
        // takes what it misses of a settled estimate from the light found
        // right beside it, turned to its normal, before its reader's prior:
        // that prior knows nothing this small (probes a metre apart light the
        // side of a paving's joint as an open wall, several times too much).
        var beside: Gathered;
        for (var i = 0; i < near_count(); i++) {
            gather_beside(&beside, first + vec2<i32>(i & 1, i >> 1u), p, g, face);
        }
        if beside.total > 0.0 {
            let has = max(a.w, 0.0);
            let lent = min(min(beside.total, 1.0) * beside.total * beside.total / beside.spread, DENOISE_SETTLED_SAMPLES - has);
            let t = lent / (has + lent);
            let ba = beside.a / beside.total;
            let bb = beside.b / beside.total;
            let wy = (1.0 - t) * luma_at(a.x, b.xyz, g.n);
            let wy_b = t * luma_at(ba.x, bb.xyz, g.n);
            let chroma = select(a.yz, (wy * a.yz + wy_b * chroma_ratio(beside.a.yz, beside.luma)) / (wy + wy_b), wy + wy_b > 0.0);
            a = vec4<f32>(mix(a.x, ba.x, t), chroma, has + lent);
            b = mix(b, bb, t);
        }
    }
    textureStore(out_a_final, p, half4(a, p, 2u));
    if !DENOISE_VISIBILITY {
        textureStore(out_b_final, p, half4(b, p, 3u));
    }
}
