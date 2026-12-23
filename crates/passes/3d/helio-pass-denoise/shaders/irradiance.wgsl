//!use helio_prelude
//!use frame_history
//!use frame_surface_stops
//!use frame_surface_seen
//!use frame_denoise_irradiance
//!use frame_denoise_visibility
//!use frame_hash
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
//    The history's length falls to what the producer's confidence leaves
//    worth keeping (`denoise_history_kept`), and is capped.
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
//    footprint every frame. Where the light has none
//    (`Signal::filtered_history`) it is the output, and the filter's work
//    accumulates. The output reports the samples' worth behind each estimate
//    (`denoise_irradiance_samples`), what a reader leans its own prior on
//    where that is short of DENOISE_SETTLED_SAMPLES.
//
// One sample past every scale of the light its settled history holds is held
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
//                                                frame's history's
//   N Rg32Float (length, samples)                 records only: the history
//                                                length that sets the disc,
//                                                and how many samples' worth
//                                                the filtered record holds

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
    side: u32,
    frame: u32,
    // Bit 0: the signal has a confidence; bit 1: the frame's history is bound.
    flags: u32,
    max_history: f32,
    // A pixel's width a metre of view depth.
    pixel_scale: f32,
    // Static penumbra factor `2.0 * tan(alpha)` for `DENOISE_VISIBILITY`.
    penumbra_scale: f32,
    // Of a radiance signal alone (radiance.wgsl).
    roughest: f32,
    _pad: vec3<u32>,
}

// `true` when filtering a single-texture `SignalKind::Visibility` signal
// (rgb the share of the light that arrives, w 1 / blocker distance, -1 where
// the pixel holds none) with penumbra-scaled spatial radius.
override DENOISE_VISIBILITY: bool = false;
// `true` where a visibility signal traced at every pixel skips the tiles whose
// light the filter cannot change (`tiles`).
override DENOISE_TILES: bool = false;
// `true` where a visibility's record whose taps all hold its own light is kept
// as it is (`even_disc`, `even_ring`).
override DENOISE_EVEN: bool = false;

// The frame's guides at a pixel (`helio_frame_api::history::DEPTH`, `NORMAL`).
@group(0) @binding(0) var guide_depth: texture_2d<f32>;
@group(0) @binding(1) var guide_normal: texture_2d<f32>;
@group(0) @binding(2) var history_pixels: texture_2d<f32>;
@group(0) @binding(3) var<uniform> params: DenoiseParams;
// Optional 1x1 `x = 2.0 * tan(alpha), y > 0.0` live penumbra override.
@group(0) @binding(4) var visibility_scale: texture_2d<f32>;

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
// spatial (the length is the x of `in_n`: a record's N or a pixel's M; the
// samples a record holds its y after the first iteration, its length before)
@group(1) @binding(14) var in_a: texture_2d<f32>;
@group(1) @binding(15) var in_b: texture_2d<f32>;
@group(1) @binding(16) var in_n: texture_2d<f32>;
@group(1) @binding(17) var out_a: texture_storage_2d<rgba16float, write>;
@group(1) @binding(18) var out_b: texture_storage_2d<rgba16float, write>;
@group(1) @binding(19) var out_n: texture_storage_2d<rg32float, write>;
// x: the iteration.
@group(1) @binding(20) var<uniform> iteration: vec4<u32>;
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
// A share this near to all or nothing is that: under a fifth of the step an
// 8-bit image shows, and what a half float's rounding leaves of a 1.
const TILE_SHARE: f32 = 1.0 / 1024.0;
// The tiles around one its pixels' light can come from. A pixel's result
// reaches 27 pixels: the disc's VIS_MAX_RADIUS_PX, one more in the second
// iteration, two in `reconstruct`.
const TILE_REACH: i32 = 4;

// An irradiance record is valid over a radius of its harmonic mean hit
// distance (Ward 1988: the error of using it at distance d is d / R), never
// below the diagonal of the pixel that holds it.
const RADIUS_MIN_PIXELS: f32 = 1.41421356;
// The spatial stage's disc on iteration 0 (a penumbra's, or a short history's
// fill): a Vogel spiral, its centre besides.
const DISC_TAU: f32 = 6.2831853;
const DISC_GOLDEN_ANGLE: f32 = 2.39996323;
const DISC_TAPS: i32 = 12;
const VIS_MAX_RADIUS_PX: f32 = 24.0;
// Under 3 / 25, the least distance from the samples' mean at which `accumulate`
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

// The representative pixel of block `b` (its centre, inside the image).
fn representative(b: vec2<i32>) -> vec2<i32> {
    let side = i32(params.side);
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

// Whether `q` lies on `p`'s surface: the frame's surface stops, in view
// space.
fn surface_weight(p: Guide, q: Guide) -> f32 {
    return surface_stops_weight(p.x, p.nv, q.x, q.nv, footprint(p));
}

// How well the irradiance of a record at `q`, valid over `radius`, serves `p`.
fn geometry_weight(p: Guide, q: Guide, radius: f32) -> f32 {
    return saturate(1.0 - distance(p.x, q.x) / radius) * surface_weight(p, q);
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

// The samples' worth an estimate of `length` frames reports (A's w): -1
// for no light.
fn worth(length: f32) -> f32 {
    return select(-1.0, length, length > 0.0);
}

var<private> tile_holds: u32;

fn store_temp(p: vec2<i32>, s: State, length: f32, n: vec3<f32>) {
    if DENOISE_VISIBILITY {
        if length > 0.0 {
            tile_holds = select(0u, TILE_LIT, any(s.a.rgb > vec3<f32>(TILE_SHARE)))
                | select(0u, TILE_DARK, any(s.a.rgb < vec3<f32>(1.0 - TILE_SHARE)));
        }
        textureStore(temp_a_out, p, half4(select(DENOISE_VISIBILITY_NONE, s.a, length > 0.0), p, 0u));
        textureStore(temp_m_out, p, vec4<f32>(length, 0.0, 0.0, 0.0));
        return;
    }
    let chroma = chroma_ratio(s.a.yz, luma_at(s.a.x, s.b, n));
    textureStore(temp_a_out, p, half4(vec4<f32>(s.a.x, chroma, worth(length)), p, 0u));
    textureStore(temp_b_out, p, half4(vec4<f32>(s.b, s.a.w), p, 1u));
    textureStore(temp_m_out, p, vec4<f32>(length, 0.0, 0.0, 0.0));
}

// The mean luminance the histories of the 5x5 blocks around pixel `p` hold (a
// block apart: the pixels of one share its samples).
fn held_around(p: vec2<u32>, n: vec3<f32>) -> f32 {
    let was = vec2<i32>(floor(history_pixel(textureLoad(history_pixels, vec2<i32>(p), 0), p).previous));
    var sum = 0.0;
    var count = 0.0;
    for (var j = 0; j < 25; j++) {
        let q = was + vec2<i32>(j % 5 - 2, j / 5 - 2) * i32(params.side);
        if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.size)) || textureLoad(hist_m_in, q, 0).x <= 0.0 {
            continue;
        }
        let h = load_history(q, n);
        sum += luma_at(h.a.x, h.b, n);
        count += 1.0;
    }
    return sum / max(count, 1.0);
}

// `temporal` at pixel `id`.
fn accumulate(id: vec2<u32>) {
    let p = vec2<i32>(id);
    if any(id >= params.size) {
        return;
    }
    var empty: State;
    let g = guide(p);
    if g.sky {
        store_temp(p, empty, 0.0, vec3<f32>(0.0));
        return;
    }
    // This frame's samples at the pixel.
    let side = params.side;
    let fside = f32(side);
    let first = vec2<i32>(floor((vec2<f32>(p) + 0.5) / fside - 0.5));
    var fresh: State;
    var weight = 0.0;
    var confidence = 0.0;
    for (var i = 0u; i < 4u; i++) {
        // Blocks past the image's edge hold no sample (their share of the
        // tent is lost: an edge pixel's sample counts a little less).
        let block = first + vec2<i32>(i32(i & 1u), i32(i >> 1u));
        if any(block < vec2<i32>(0)) || any(block >= vec2<i32>(params.traced)) {
            continue;
        }
        let t = vec2<i32>(denoise_traced_pixel(vec2<u32>(block), params.frame, side, params.size));
        let tent = saturate(1.0 - abs(vec2<f32>(p - t)) / fside);
        let w_space = tent.x * tent.y;
        if w_space <= 0.0 {
            continue;
        }
        // Traced at every pixel, the sample is the pixel's own.
        var gt = g;
        if any(t != p) {
            gt = guide(t);
        }
        if gt.sky {
            continue;
        }
        let s0 = finite4(textureLoad(signal0, block, 0));
        // Within the block's tent by its surface alone: a sample's own ray
        // length goes with the light it found (a near source is short), so
        // a radius from it would weigh the sample by its light; contact
        // detail finer than a block is the producer's (a gather's near
        // field), and the records' radius stops the spatial stage.
        let w = w_space * surface_weight(g, gt);
        if w <= 0.0 || !seen(p, t, g, gt) {
            continue;
        }
        if DENOISE_VISIBILITY {
            if s0.w < 0.0 {
                continue;
            }
            fresh = state_add(fresh, State(vec4<f32>(s0.rgb, inverse_hit(s0.w)) * w, vec3<f32>(0.0)));
            confidence += w;
            weight += w;
        } else {
            let s1 = finite4(textureLoad(signal1, block, 0));
            let l = denoise_irradiance_linear(s0, s1, gt.n);
            let y = l.x + dot(l.yzw, g.n);
            // Chroma as ratios to the sample's own luminance: exact for each
            // sample of one colour whatever normal it was traced at; carried
            // times the luminance it scales.
            let chroma = clamp(s0.yz / max(s0.x, 1e-12), vec2<f32>(-CHROMA_LIMIT), vec2<f32>(CHROMA_LIMIT));
            fresh = state_add(fresh, State(vec4<f32>(l.x, chroma * max(y, 0.0), inverse_hit(s0.w)) * w, l.yzw * w));
            confidence += w * select(1.0, saturate(s1.w), (params.flags & 1u) != 0u);
            weight += w;
        }
    }
    // The history where the pixel was.
    var history: State;
    var length = 0.0;
    if (params.flags & 2u) != 0u {
        let hp = history_pixel(textureLoad(history_pixels, p, 0), id);
        let taps = history_taps(hp);
        let footprint = history_taps_weight(taps);
        if footprint > 1e-3 {
            var held = 0.0;
            var h_weight = 0.0;
            for (var i = 0u; i < 4u; i++) {
                let w = taps.weights[i];
                if w > 0.0 {
                    let t = history_tap(taps, i);
                    // A tap that holds no sample yet holds no light either:
                    // it says nothing, not black.
                    let samples = textureLoad(hist_m_in, t, 0).x;
                    if samples <= 0.0 {
                        continue;
                    }
                    history = state_add(history, state_scaled(load_history(t, g.n), w));
                    held += samples * w;
                    h_weight += w;
                }
            }
            if h_weight > 1e-3 {
                history = state_scaled(history, 1.0 / h_weight);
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
    if DENOISE_VISIBILITY && (params.flags & 2u) != 0u && length > 0.0 {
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
        fresh = state_scaled(fresh, 1.0 / weight);
        length = denoise_history_kept(length, confidence / weight);
        if !DENOISE_VISIBILITY && length >= DENOISE_SETTLED_SAMPLES {
            let y = luma_at(fresh.a.x, fresh.b, g.n);
            let own = luma_at(history.a.x, history.b, g.n);
            var share = denoise_outlier_share(y, own);
            if share < 1.0 {
                share = denoise_outlier_share(y, max(own, held_around(id, g.n)));
            }
            fresh = State(vec4<f32>(fresh.a.xyz * share, fresh.a.w), fresh.b * share);
        }
    }
    let total = min(length + weight, params.max_history);
    if total <= 0.0 {
        store_temp(p, empty, 0.0, g.n);
        return;
    }
    let alpha = select(0.0, weight / total, weight > 0.0);
    store_temp(p, State(mix(history.a, fresh.a, alpha), mix(history.b, fresh.b, alpha)), total, g.n);
}

@compute @workgroup_size(8, 8)
fn temporal(@builtin(global_invocation_id) id: vec3<u32>) {
    accumulate(id.xy);
}

var<workgroup> tile_all: atomic<u32>;

// `temporal`, and what its tile holds.
@compute @workgroup_size(8, 8)
fn temporal_tiles(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    accumulate(id.xy);
    atomicOr(&tile_all, tile_holds);
    workgroupBarrier();
    if index == 0u {
        textureStore(tile_out, tile.xy, vec4<u32>(atomicLoad(&tile_all), 0u, 0u, 0u));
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
    }
    let length = textureLoad(rec_temp_m, r, 0).x;
    textureStore(rec_n_out, b, vec4<f32>(length, length, 0.0, 0.0));
}

// The linear B-spline's weight at tap `k` from the centre: 1/2, 1/4.
fn b1(k: i32) -> f32 {
    return select(0.25, 0.5, k == 0);
}

// Whether the visibility `own` and that of a tap `tap` are one value: all light
// or all shadow alike, or a share nothing round it differs from.
fn even_with(own: vec4<f32>, tap: vec4<f32>) -> bool {
    return all(abs(tap.rgb - own.rgb) <= vec3<f32>(TILE_SHARE));
}

// The disc's offset `j` (from 1, in blocks), turned by `turn`: a Vogel spiral.
fn disc_offset(j: i32, radius: f32, turn: f32) -> vec2<i32> {
    let r = sqrt((f32(j) - 0.5) / f32(DISC_TAPS));
    let angle = f32(j - 1) * DISC_GOLDEN_ANGLE + turn;
    return vec2<i32>(round(vec2<f32>(cos(angle), sin(angle)) * (r * radius)));
}

// The first iteration's result at block `b` where every tap of its disc holds
// the block's own light: a mean of them, whatever their weights, is it, so
// neither the taps' surfaces nor the depth between them and the block need
// reading. In x the nearness of what blocks it, in y the samples its record
// then rests on, those of an open surface (`length` a tap); y 0 where a tap
// differs, or the block holds no light to compare with.
fn even_disc(b: vec2<i32>, own: vec4<f32>, length: f32, disc_radius: f32, reach: f32, turn: f32) -> vec2<f32> {
    if own.w < 0.0 { return vec2<f32>(0.0); }
    var nearness = own.w;
    var total = 1.0;
    var square = 1.0;
    for (var j = 1; j <= DISC_TAPS; j++) {
        let o = disc_offset(j, disc_radius, turn);
        let q = b + o;
        if all(o == vec2<i32>(0)) || any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.traced)) { continue; }
        let tap = textureLoad(in_a, q, 0);
        if tap.w < 0.0 { continue; }
        if !even_with(own, tap) { return vec2<f32>(0.0); }
        let w = exp(-2.0 * (f32(j) - 0.5) / f32(DISC_TAPS)) * saturate(1.0 - vector_length(o) / reach);
        nearness += w * tap.w;
        total += w;
        square += w * w;
    }
    return vec2<f32>(nearness / total, max(length, 1e-6) * total * total / square);
}

// The same for the second iteration's 3x3, `reach` its radius in blocks.
fn even_ring(b: vec2<i32>, own: vec4<f32>, samples: f32, reach: f32) -> f32 {
    if own.w < 0.0 { return 0.0; }
    var total = 0.0;
    var square = 0.0;
    for (var j = 0; j < 9; j++) {
        let o = vec2<i32>(j % 3 - 1, j / 3 - 1);
        let q = b + o;
        if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.traced)) { continue; }
        let tap = textureLoad(in_a, q, 0);
        if tap.w < 0.0 { continue; }
        if !even_with(own, tap) { return 0.0; }
        let w = b1(abs(o.x)) * b1(abs(o.y)) * saturate(1.0 - vector_length(o) / reach);
        total += w;
        square += w * w;
    }
    return max(samples, 1e-6) * total * total / square;
}

fn vector_length(o: vec2<i32>) -> f32 {
    return length(vec2<f32>(o));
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
    let length = textureLoad(in_n, b, 0).x;
    if g.sky {
        textureStore(out_a, b, vec4<f32>(0.0, 0.0, 0.0, -1.0));
        if !DENOISE_VISIBILITY {
            textureStore(out_b, b, vec4<f32>(0.0));
        }
        textureStore(out_n, b, vec4<f32>(length, 0.0, 0.0, 0.0));
        return;
    }
    if DENOISE_VISIBILITY && DENOISE_EVEN && iteration.x == 1u {
        let own = textureLoad(in_a, b, 0);
        let around = even_ring(b, own, textureLoad(in_n, b, 0).y, record_radius(g, own.w) / max(footprint(g) * f32(params.side), 1e-6));
        if around > 0.0 {
            textureStore(out_a, b, own);
            textureStore(out_n, b, vec4<f32>(length, around, 0.0, 0.0));
            return;
        }
    }
    // Whether this record is young enough for the disc to reach past the 3x3.
    let reach = young_reach(length);
    let young = !DENOISE_VISIBILITY && reach > 2.0;
    let disc = iteration.x == 0u && (DENOISE_VISIBILITY || young);
    // Visibility pools blocker `1/d` wider so pixels just outside a far
    // blocker's edge still pick up its penumbra radius.
    let pool_step = select(1, max(1, 8 / i32(params.side)), DENOISE_VISIBILITY && iteration.x == 0u);
    // One radius for every tap: the harmonic mean hit distance of the
    // footprint's records, each counted alike (a record's own ray lengths
    // go with its light, so a radius of its own would weigh it by its
    // light; pooled over the footprint, one record moves it by a ninth).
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
                if !gq_p.sky && surface_weight(g, gq_p) > 0.0 {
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
    // local lights' cutoffs.
    let block_fp = max(footprint(g) * f32(params.side), 1e-6);
    if young {
        radius = max(radius, reach * block_fp);
    }
    // The disc's radius in blocks: a penumbra's own (sharp at a contact), a
    // young record's reach.
    let min_blocks = RADIUS_MIN_PIXELS / f32(params.side);
    let max_blocks = max(2.0, VIS_MAX_RADIUS_PX / f32(params.side));
    let disc_radius = select(reach, clamp(radius / block_fp, min_blocks, max_blocks), DENOISE_VISIBILITY);
    // Turned a quarter from block to block in each 2x2, the same every frame:
    // a still image does not shimmer, and the 3x3 after it joins all four.
    let bayer = (u32(b.y) & 1u) * 2u + ((u32(b.x) ^ u32(b.y)) & 1u);
    let turn = (f32(bayer) * 0.25) * DISC_TAU;
    if DENOISE_VISIBILITY && DENOISE_EVEN && iteration.x == 0u {
        let own = textureLoad(in_a, b, 0);
        let around = even_disc(b, own, length, disc_radius, radius / block_fp, turn);
        if around.y > 0.0 {
            textureStore(out_a, b, vec4<f32>(own.rgb, around.x));
            textureStore(out_n, b, vec4<f32>(length, around.y, 0.0, 0.0));
            return;
        }
    }
    var sum_a = vec4<f32>(0.0);
    var sum_b = vec4<f32>(0.0);
    var sum_luma = 0.0;
    var sum_spread = 0.0;
    var total = 0.0;
    for (var j = 0; j < select(9, DISC_TAPS + 1, disc); j++) {
        var o = vec2<i32>(j % 3 - 1, j / 3 - 1);
        var w = b1(abs(o.x)) * b1(abs(o.y));
        if disc {
            // The centre, then the spiral.
            o = vec2<i32>(0);
            w = 1.0;
            if j > 0 {
                o = disc_offset(j, disc_radius, turn);
                w = exp(-2.0 * (f32(j) - 0.5) / f32(DISC_TAPS));
            }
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
            w *= geometry_weight(g, gq, radius);
            if w <= 0.0 || !seen(rb, rq, g, gq) {
                continue;
            }
        }
        // The samples behind the neighbour's estimate: its history's length
        // before the first iteration, what that iteration left after.
        let nq = select(textureLoad(in_n, q, 0).x, textureLoad(in_n, q, 0).y, iteration.x > 0u);
        if DENOISE_VISIBILITY {
            sum_a += w * fa;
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
        textureStore(out_a, b, vec4<f32>(0.0, 0.0, 0.0, -1.0));
        if !DENOISE_VISIBILITY {
            textureStore(out_b, b, vec4<f32>(0.0));
        }
        textureStore(out_n, b, vec4<f32>(length, 0.0, 0.0, 0.0));
        return;
    }
    let inv = 1.0 / total;
    // Rounded without bias, as every stored state (`half_unbiased`).
    let stream = 4u + 2u * iteration.x;
    // A weighted mean of independent estimates of n_q samples each holds
    // (sum w)^2 / sum (w^2 / n_q) samples' worth.
    let samples = total * total / sum_spread;
    if DENOISE_VISIBILITY {
        textureStore(out_a, b, half4(sum_a * inv, b, stream));
        textureStore(out_n, b, vec4<f32>(length, samples, 0.0, 0.0));
        return;
    }
    let chroma = chroma_ratio(sum_a.yz, sum_luma);
    textureStore(out_a, b, half4(vec4<f32>(sum_a.x * inv, chroma, samples), b, stream));
    textureStore(out_b, b, half4(sum_b * inv, b, stream + 1u));
    textureStore(out_n, b, vec4<f32>(length, samples, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn reconstruct(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = vec2<i32>(id.xy);
    if any(id.xy >= params.size) {
        return;
    }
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
    // The length is the temporal result's: its M is the next frame's
    // history M (the two swap, nothing is copied).
    let m = textureLoad(own_m, p, 0);
    let g = guide(p);
    if g.sky {
        textureStore(out_a_final, p, vec4<f32>(0.0, 0.0, 0.0, -1.0));
        if !DENOISE_VISIBILITY {
            textureStore(out_b_final, p, vec4<f32>(0.0));
        }
        return;
    }
    let oa = textureLoad(own_a, p, 0);
    var ob = vec4<f32>(0.0);
    if !DENOISE_VISIBILITY {
        ob = textureLoad(own_b, p, 0);
    }
    // The filtered records of the nearest 2x2 blocks (a wider 4x4 where
    // none of them holds this surface: a feature narrower than a block).
    let side = f32(params.side);
    let first = vec2<i32>(floor((vec2<f32>(p) + 0.5) / side - 0.5));
    var sa = vec4<f32>(0.0);
    var sb = vec4<f32>(0.0);
    var luma = 0.0;
    var spread = 0.0;
    var total = 0.0;
    for (var ring = 0; ring < 2 && total <= 0.0; ring++) {
        let span = 2 + 2 * ring;
        for (var j = 0; j < span * span; j++) {
            let o = vec2<i32>(j % span, j / span) - ring;
            if ring == 1 && all(o >= vec2<i32>(0)) && all(o <= vec2<i32>(1)) {
                continue;
            }
            let q = first + o;
            if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.traced)) {
                continue;
            }
            // A tent of the block where it reaches (the 2x2), the geometry
            // alone past it.
            let r = representative(q);
            let tent = saturate(1.0 - abs(vec2<f32>(p - r)) / side);
            var w = select(tent.x * tent.y, 1.0, ring == 1);
            if w <= 0.0 {
                continue;
            }
            let ra = textureLoad(rec_a, q, 0);
            if ra.w < 0.0 {
                continue;
            }
            var rb = vec4<f32>(0.0);
            if !DENOISE_VISIBILITY {
                rb = textureLoad(rec_b, q, 0);
            }
            var gq = g;
            if any(r != p) {
                gq = guide(r);
            }
            if gq.sky {
                continue;
            }
            let inv_hit = select(rb.w, ra.w, DENOISE_VISIBILITY);
            w *= geometry_weight(g, gq, record_radius(gq, inv_hit));
            if w <= 0.0 || !seen(p, r, g, gq) {
                continue;
            }
            if DENOISE_VISIBILITY {
                sa += w * ra;
            } else {
                let y = luma_at(ra.x, rb.xyz, g.n);
                sa += w * vec4<f32>(ra.x, ra.yz * y, 0.0);
                luma += w * y;
                sb += w * rb;
            }
            spread += w * w / max(textureLoad(rec_n, q, 0).y, 1e-6);
            total += w;
        }
    }
    var a = oa;
    var b = ob;
    if total > 0.0 {
        let n_s = min(total, 1.0) * total * total / spread;
        if DENOISE_VISIBILITY {
            sa /= total;
            a = select(mix(oa, sa, n_s / (n_s + max(m.x, 1e-6))), sa, oa.w < 0.0);
        } else {
            let chroma_s = chroma_ratio(sa.yz, luma);
            sa /= total;
            sb /= total;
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
                let t = n_s / (n_s + max(m.x, 1e-6));
                let y_p = luma_at(oa.x, ob.xyz, g.n);
                let y_s = luma_at(sa.x, sb.xyz, g.n);
                let wy_p = (1.0 - t) * y_p;
                let wy_s = t * y_s;
                let chroma = select(oa.yz, (wy_p * oa.yz + wy_s * chroma_s) / (wy_p + wy_s), wy_p + wy_s > 0.0);
                // Two independent estimates mixed by the samples each rests
                // on hold their sum.
                a = vec4<f32>(mix(oa.x, sa.x, t), chroma, n_s + m.x);
                b = mix(ob, sb, t);
            }
        }
    }
    textureStore(out_a_final, p, half4(a, p, 2u));
    if !DENOISE_VISIBILITY {
        textureStore(out_b_final, p, half4(b, p, 3u));
    }
}
