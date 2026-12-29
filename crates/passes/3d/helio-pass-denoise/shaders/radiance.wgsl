//!use helio_prelude
//!use frame_history
//!use frame_surface_stops
//!use frame_surface
//!use frame_bsdf
//!use frame_denoise_irradiance
//!use frame_hash
//!use frame_half
//!use denoise_half
// The denoiser's stages for a radiance signal (a specular lobe's sampled
// directions; `helio_frame_api::denoise`, "Radiance"). Used for traced
// reflections.
//
// 1. `temporal` (a pixel): this frame's estimate is the traced samples of the
//    nearest 3x3 blocks, each taken into the pixel's own lobe: the weight is
//    the pixel's lobe toward the sample's hit over the lobe it was drawn from
//    (BRDF-weighted reuse), times the surface stops. A lobe estimate is not a
//    draw from a lobe but the light through its own pixel's, so between
//    traced pixels it is interpolated: a tent of the block over the distance
//    to its pixel, times the same stops. The estimate is folded into the
//    pixel's history, read where the reflected image was: the virtual point
//    behind the surface (the hit distance along the view ray, a planar
//    reflector's mirror image) for smooth surfaces, the surface's own motion
//    for rough ones. It is kept for the frames in which the reflected image,
//    which moves otherwise than the surface, stays within the lobe: a view
//    that stands or turns moves neither. A narrow lobe has no such frames to
//    speak of, but its image is where the virtual point says on a flat
//    reflector, and elsewhere on a curved one: where it moves, its history is
//    held to the spread of this frame's samples and kept short, so a
//    reflection does not trail. A wide lobe's is never held so: a frame's few
//    samples of a small bright source mostly miss it and now and then hit, so
//    a history held to them loses its light and shows the next hit as a dot.
// 2. `spatial`, twice (a pixel): an a-trous 3x3 whose steps follow the lobe's
//    width on screen at the hit's distance (none for a mirror; none for a
//    lobe estimate, which already is the light over the pixel's whole lobe:
//    blurring it by that lobe again widens a lamp's highlight), shared out
//    over the frames of the history it feeds (a share under a pixel is
//    lighter taps, not none), wider while that is short, stopped by the
//    surface, the roughness and the hit distance. Its second result is the
//    output and the next frame's history.
//
// No weight depends on the radiance a sample carries, but that one sample past
// every scale of what the histories around it hold is held to
// `DENOISE_OUTLIER` times it before it is kept (`denoise_outlier_share`).
//
// State: A Rgba16Float (radiance, history length; below 0: none), stored
// without a rounding bias (`half4`), B R32Float (hit distance:
// `temporal`'s, which the spatial stage reads and never writes again).

struct DenoiseParams {
    view_x: vec4<f32>,
    view_y: vec4<f32>,
    view_rotation: mat4x4<f32>,
    proj_zw: vec4<f32>,
    size: vec2<u32>,
    traced: vec2<u32>,
    frame: u32,
    // Whether the view holds the last frame's history.
    primed: u32,
    max_history: f32,
    pixel_scale: f32,
    penumbra_scale: f32,
    // Rougher surfaces are not filtered, as the sky is not.
    roughest: f32,
    _pad: vec2<f32>,
}

// What the signal is (`Signal`), known when its pipelines are made
// (lib.rs, `signal_constants`): the side of a traced block in pixels, whether
// `signal1.w` is the producer's confidence in [0, 1], and whether a sample
// estimates its pixel's whole lobe (direct specular) and is not drawn from
// `lobe_density`.
override DENOISE_SIDE: u32 = 1u;
override DENOISE_CONFIDENCE: bool = false;
override DENOISE_LOBE: bool = false;

@group(0) @binding(0) var guide_depth: texture_2d<f32>;
@group(0) @binding(1) var guide_normal: texture_2d<f32>;
@group(0) @binding(2) var history_pixels: texture_2d<f32>;
@group(0) @binding(3) var<uniform> params: DenoiseParams;
@group(0) @binding(4) var guide_face: texture_2d<u32>;

// temporal
@group(1) @binding(0) var signal0: texture_2d<f32>;
@group(1) @binding(1) var signal1: texture_2d<f32>;
@group(1) @binding(2) var hist_a_in: texture_2d<f32>;
@group(1) @binding(3) var hist_b_in: texture_2d<f32>;
@group(1) @binding(4) var previous_depth: texture_2d<f32>;
@group(1) @binding(5) var previous_normal: texture_2d<f32>;
@group(1) @binding(6) var<uniform> reprojection: HistoryReprojection;
@group(1) @binding(7) var temp_a_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(8) var temp_b_out: texture_storage_2d<r32float, write>;
// spatial
@group(1) @binding(9) var in_a: texture_2d<f32>;
@group(1) @binding(10) var in_b: texture_2d<f32>;
@group(1) @binding(11) var out_a: texture_storage_2d<rgba16float, write>;
// x: the iteration.
@group(1) @binding(13) var<uniform> iteration: vec4<u32>;

// A hit distance a half float cannot hold is a miss.
const MISS: f32 = 65504.0;
// The narrowest lobe the normals of two lobe estimates are compared with, so a
// curved mirror takes its neighbours' instead of waiting for its own traced
// pixel.
const ESTIMATE_MIN_ALPHA: f32 = 0.02;
// A neighbour's sample counts at most this many times one drawn from the
// pixel's own lobe.
const RATIO_LIMIT: f32 = 4.0;
// A smooth surface's history while its reflection moves on screen: what it
// reflects changes with every step of the eye, so it is kept short.
const SMOOTH_MOVING_HISTORY: f32 = 8.0;
// The spatial stage's widest step, in pixels.
const MAX_STEP: f32 = 8.0;

struct Guide {
    // View-space position (the eye at the origin), view-space normal,
    // frame-space normal, view depth, roughness.
    x: vec3<f32>,
    nv: vec3<f32>,
    n: vec3<f32>,
    depth: f32,
    roughness: f32,
    // Nothing to filter: no surface, or one past `params.roughest`.
    sky: bool,
}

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
    let q = clamp(p, vec2<i32>(0), vec2<i32>(params.size) - 1);
    let vd = textureLoad(guide_depth, q, 0).r;
    var g: Guide;
    g.sky = vd <= 0.0;
    if g.sky { return g; }
    let guides = textureLoad(guide_normal, q, 0);
    g.sky = guides.w > params.roughest;
    if g.sky { return g; }
    g.x = view_point(q, vd);
    g.depth = vd;
    g.n = normalize(guides.xyz);
    g.nv = (params.view_rotation * vec4<f32>(g.n, 0.0)).xyz;
    g.roughness = guides.w;
    return g;
}

// The drawn face at pixel `p`, which holds a surface, in view space.
fn face_at(p: vec2<i32>) -> vec3<f32> {
    let f = history_face(textureLoad(guide_face, p, 0).r);
    return (params.view_rotation * vec4<f32>(f, 0.0)).xyz;
}

fn footprint(g: Guide) -> f32 {
    return params.pixel_scale * g.depth;
}

fn finite4(v: vec4<f32>) -> vec4<f32> {
    let exponent = bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u);
    return select(v, vec4<f32>(0.0), exponent == vec4<u32>(0x7f800000u));
}

// The lobe a sample that saw `hit` metres is weighed with: the surface's,
// widened by what a pixel spans of the reflected image, so a mirror takes the
// samples a pixel around its own. A pixel's step moves the point `hit` behind
// the surface by `pixel_scale * (depth + hit)`, an angle of that over `hit` at
// the surface, and the half vector by half of it.
fn reuse_alpha(g: Guide, hit: f32) -> f32 {
    let pixel = 0.5 * params.pixel_scale * (1.0 + g.depth / max(hit, 1e-3));
    return min(length(vec2<f32>(g.roughness * g.roughness, pixel)), 1.0);
}

// The density `bsdf_sample`'s specular lobe of width `a` at `g` gives
// view-space direction `wi` (the visible normals' reflected directions).
fn lobe_density(g: Guide, wi: vec3<f32>, a: f32) -> f32 {
    let v = -normalize(g.x);
    let cos_v = clamp(dot(g.nv, v), 1e-4, 1.0);
    let h = normalize(v + wi);
    let cos_h = clamp(dot(g.nv, h), 0.0, 1.0);
    if dot(g.nv, wi) <= 0.0 { return 0.0; }
    let alpha = vec2<f32>(a);
    // The sine from the cross product: `1 - cos_h * cos_h` has no digits left
    // at a pixel's angle.
    let d = bsdf_ggx_d(vec3<f32>(length(cross(g.nv, h)), 0.0, cos_h), alpha);
    let g1 = 1.0 / (1.0 + bsdf_smith_lambda(vec3<f32>(sqrt(1.0 - cos_v * cos_v), 0.0, cos_v), alpha));
    return g1 * d / (4.0 * cos_v);
}

// How alike two surfaces' lobes are, by roughness.
fn roughness_weight(a: f32, b: f32) -> f32 {
    return saturate(1.0 - abs(a - b) / (0.08 + 0.25 * min(a, b)));
}

struct Previous {
    value: vec4<f32>,
    hit: f32,
    weight: f32,
}

// The history at previous-raster position `at` (pixels), from the bilinear
// taps whose surface is `g`'s kind (normal, roughness): a reflection's
// virtual image lands elsewhere on the same reflector.
fn history_at(at: vec2<f32>, g: Guide) -> Previous {
    let base = vec2<i32>(floor(at - 0.5));
    let f = at - 0.5 - floor(at - 0.5);
    var out = Previous(vec4<f32>(0.0), 0.0, 0.0);
    for (var k = 0u; k < 4u; k++) {
        let o = vec2<i32>(i32(k & 1u), i32(k >> 1u));
        let q = base + o;
        if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.size)) { continue; }
        let bilinear = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        let depth = textureLoad(previous_depth, q, 0).r;
        let guides = textureLoad(previous_normal, q, 0);
        if depth <= 0.0 || abs(depth - g.depth) > 0.5 * g.depth { continue; }
        let alike = saturate((dot(normalize(guides.xyz), g.n) - 0.9) * 20.0) * roughness_weight(g.roughness, guides.w);
        let a = finite4(textureLoad(hist_a_in, q, 0));
        let w = bilinear * alike * select(0.0, 1.0, a.w > 0.0);
        out.value += a * w;
        out.hit += finite4(textureLoad(hist_b_in, q, 0)).x * w;
        out.weight += w;
    }
    if out.weight > 1e-4 {
        out.value /= out.weight;
        out.hit /= out.weight;
    }
    return out;
}

// The history the surface's own motion finds: the frame's validated taps.
fn surface_history(was: HistoryPixel) -> Previous {
    var out = Previous(vec4<f32>(0.0), 0.0, 0.0);
    if (was.flags & HISTORY_PIXEL_HAS_PREVIOUS) == 0u { return out; }
    let taps = history_taps(was);
    for (var k = 0u; k < 4u; k++) {
        let w = taps.weights[k];
        let q = history_tap(taps, k);
        if w <= 0.0 || any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.size)) { continue; }
        let a = finite4(textureLoad(hist_a_in, q, 0));
        if a.w <= 0.0 { continue; }
        out.value += a * w;
        out.hit += finite4(textureLoad(hist_b_in, q, 0)).x * w;
        out.weight += w;
    }
    if out.weight > 1e-4 {
        out.value /= out.weight;
        out.hit /= out.weight;
    }
    return out;
}

// The width in pixels of `g`'s lobe on screen: its spread over the distance
// `hit` to what it sees, seen at the reflected image's.
fn lobe_pixels(g: Guide, hit: f32) -> f32 {
    return hit * g.roughness * g.roughness / (params.pixel_scale * (g.depth + hit) + 1e-6);
}

// The point `far` metres behind `g`'s surface along the view ray of raster position
// `uv` in the previous frame's clip space, by the camera's motion alone.
fn was_at(g: Guide, uv: vec2<f32>, far: f32) -> vec4<f32> {
    let vd = -g.x.z * (1.0 + far / max(length(g.x), 1e-4));
    let z = params.proj_zw;
    let c = vec4<f32>(helio_uv_to_ndc(uv), (z.z - vd * z.x) / (z.w - vd * z.y), 1.0);
    return reprojection.clip_to_previous_clip * c / dot(reprojection.clip_to_world_w, c);
}

// Where the image of what `g`, at raster position `uv`, reflects `hit` metres
// away was on the previous raster (xy; z not above 0: behind the eye), the camera's
// jitter in it: the point as far again along the view ray.
//
// A surface that moves by itself (`was`) takes the image along: what stands close to
// it mostly moves with it (a ship's cabin, a car's seats), and what is far away
// shifts by next to nothing for it. By the camera's motion alone the image of a wall that
// rides along with the camera flew past it, and no history was kept.
fn image_was(g: Guide, uv: vec2<f32>, hit: f32, was: HistoryPixel) -> vec3<f32> {
    var image = was_at(g, uv, hit);
    if (was.flags & HISTORY_PIXEL_MOVES) != 0u {
        // As deep as it is now (`frame_history`'s rule for such a surface).
        let depth = -g.x.z;
        let ndc = helio_uv_to_ndc(was.previous / vec2<f32>(params.size) + reprojection.jitter);
        image += vec4<f32>(ndc * depth, 0.0, depth) - was_at(g, uv, 0.0);
    }
    return vec3<f32>(helio_ndc_to_uv(image.xy / image.w), image.w);
}

// The mean luminance the histories of the 5x5 blocks around pixel `p` hold (a
// block apart: the pixels of one share its samples).
fn held_around(p: vec2<i32>) -> f32 {
    let was = vec2<i32>(floor(history_pixel(textureLoad(history_pixels, p, 0), vec2<u32>(p)).previous));
    var sum = 0.0;
    var count = 0.0;
    for (var j = 0; j < 25; j++) {
        let q = was + vec2<i32>(j % 5 - 2, j / 5 - 2) * i32(DENOISE_SIDE);
        if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.size)) { continue; }
        let a = finite4(textureLoad(hist_a_in, q, 0));
        if a.w <= 0.0 { continue; }
        sum += denoise_ycocg(a.rgb).x;
        count += 1.0;
    }
    return sum / max(count, 1.0);
}

// ── What a workgroup shares ──
//
// The pixels of an 8x8 group read the same samples around them: `temporal`
// loads each, and what depends on it alone, once a group. Its window is the
// group's blocks and one around them, `shared_wide` a side from block
// `shared_from`. Not a lobe estimate's: a pixel takes the estimates whose tent
// reaches it, of blocks of one pixel its own alone. The spatial stage loads its own taps: a workgroup's memory
// and barriers cost more there than the texture cache (radiance.rs, "Cost").
const GROUP: i32 = 8;
// The window's most blocks: of one pixel each.
const SHARED: u32 = 100u;

var<private> shared_from: vec2<i32>;
var<private> shared_wide: i32;

// A block's traced sample.
struct Traced {
    // Its radiance and hit distance (below 0: the block holds no sample, or
    // is past the image's edge, or its pixel holds no surface).
    radiance: vec4<f32>,
    // Its direction in view space, and the producer's confidence.
    direction: vec4<f32>,
    // The pixel it was traced at, and that pixel's guides.
    g: Guide,
    at: vec2<i32>,
    // The density of the lobe it was drawn from (a lobe estimate has none).
    drawn: f32,
}

var<workgroup> group_traced: array<Traced, SHARED>;

fn load_traced(b: vec2<i32>) -> Traced {
    var t: Traced;
    t.radiance.w = -1.0;
    if any(b < vec2<i32>(0)) || any(b >= vec2<i32>(params.traced)) { return t; }
    let sample = finite4(textureLoad(signal0, b, 0));
    if sample.w < 0.0 { return t; }
    t.at = vec2<i32>(denoise_traced_pixel(vec2<u32>(b), params.frame, DENOISE_SIDE, params.size));
    t.g = guide(t.at);
    if t.g.sky { return t; }
    let s1 = finite4(textureLoad(signal1, b, 0));
    t.radiance = sample;
    t.direction = vec4<f32>((params.view_rotation * vec4<f32>(s1.xyz, 0.0)).xyz, s1.w);
    if !DENOISE_LOBE { t.drawn = lobe_density(t.g, t.direction.xyz, reuse_alpha(t.g, sample.w)); }
    return t;
}

@compute @workgroup_size(8, 8)
fn temporal(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32, @builtin(global_invocation_id) id: vec3<u32>) {
    let blocks = GROUP / i32(DENOISE_SIDE);
    shared_from = vec2<i32>(group.xy) * blocks - 1;
    shared_wide = blocks + 2;
    if !DENOISE_LOBE {
        for (var i = i32(lane); i < shared_wide * shared_wide; i += GROUP * GROUP) {
            group_traced[i] = load_traced(shared_from + vec2<i32>(i % shared_wide, i / shared_wide));
        }
        workgroupBarrier();
    }
    if all(id.xy < params.size) { temporal_pixel(vec2<i32>(id.xy)); }
}

// How well lobe estimate `t` serves pixel `g` (drawn face `face`): the light
// through its own pixel's lobe, as that lobe is like this one. Its direction is
// the light's (zero where shadowed or unlit), not drawn from a lobe.
fn estimate_weight(g: Guide, face: vec3<f32>, t: Traced) -> f32 {
    let direction = t.direction.xyz;
    if dot(direction, direction) > 1e-6 {
        var toward = direction;
        if t.radiance.w < MISS { toward = normalize(t.g.x + normalize(direction) * t.radiance.w - g.x); }
        if dot(g.nv, toward) <= 0.0 { return 0.0; }
    }
    let lobe_half_angle = atan(max(pow(min(g.roughness, t.g.roughness), 2.0), ESTIMATE_MIN_ALPHA));
    let normal_angle = acos(clamp(dot(g.nv, t.g.nv), -1.0, 1.0));
    return surface_stops_weight(g.x, g.nv, face, t.g.x, t.g.nv, footprint(g))
        * roughness_weight(g.roughness, t.g.roughness)
        * saturate(1.0 - normal_angle / (2.0 * lobe_half_angle));
}

// This frame's samples around a pixel: their mean and its square's (their
// spread, what a moved history is held to), how many, and their weight.
struct Spread {
    mean: vec3<f32>,
    square: vec3<f32>,
    // Of both sums.
    weight: f32,
    count: u32,
}

fn spread_add(s: Spread, light: vec3<f32>, w: f32) -> Spread {
    return Spread(s.mean + light * w, s.square + light * light * w, s.weight + w, s.count + 1u);
}

// The spread of the 3x3 blocks' lobe estimates around block `block`.
fn estimates_spread(g: Guide, face: vec3<f32>, block: vec2<i32>) -> Spread {
    var spread: Spread;
    for (var i = 0; i < 9; i++) {
        let t = load_traced(block + vec2<i32>(i % 3, i / 3) - 1);
        if t.radiance.w < 0.0 { continue; }
        let w = estimate_weight(g, face, t);
        if w > 0.0 { spread = spread_add(spread, t.radiance.rgb, w); }
    }
    return spread;
}

fn temporal_pixel(p: vec2<i32>) {
    let g = guide(p);
    if g.sky {
        textureStore(temp_a_out, p, vec4<f32>(0.0, 0.0, 0.0, -1.0));
        textureStore(temp_b_out, p, vec4<f32>(0.0));
        return;
    }
    let face = face_at(p);
    // This frame's estimate, and (of drawn samples) their spread.
    let side = DENOISE_SIDE;
    let block = p / i32(side);
    var sum = vec3<f32>(0.0);
    var weights = 0.0;
    var spread: Spread;
    var confidence = 0.0;
    var hit = 0.0;
    var hit_weights = 0.0;
    var told = false;
    for (var i = 0; i < 9; i++) {
        let b = block + vec2<i32>(i % 3, i / 3) - 1;
        var t: Traced;
        var w = 0.0;
        if DENOISE_LOBE {
            // The light through its own pixel's lobe, so between traced
            // pixels it is interpolated: a tent of the block.
            let at = vec2<i32>(denoise_traced_pixel(vec2<u32>(max(b, vec2<i32>(0))), params.frame, side, params.size));
            let tent = saturate(1.0 - abs(vec2<f32>(p - at)) / f32(side));
            if tent.x * tent.y <= 0.0 { continue; }
            t = load_traced(b);
            if t.radiance.w < 0.0 { continue; }
            w = tent.x * tent.y * estimate_weight(g, face, t);
            if w <= 0.0 { continue; }
        } else {
            let o = b - shared_from;
            t = group_traced[o.y * shared_wide + o.x];
            if t.radiance.w < 0.0 || t.drawn <= 0.0 { continue; }
            // What the sample met, seen from this pixel (a miss: the same
            // direction from anywhere).
            var toward = t.direction.xyz;
            if t.radiance.w < MISS { toward = normalize(t.g.x + toward * t.radiance.w - g.x); }
            let ratio = min(lobe_density(g, toward, reuse_alpha(g, t.radiance.w)) / t.drawn, RATIO_LIMIT);
            w = ratio * surface_stops_weight(g.x, g.nv, face, t.g.x, t.g.nv, footprint(g))
                * roughness_weight(g.roughness, t.g.roughness);
            if w <= 0.0 { continue; }
            spread = spread_add(spread, t.radiance.rgb, w);
        }
        let sample = t.radiance;
        sum += sample.rgb * w;
        // Only accumulate finite hit distances so DIRECT_NO_HIT / MISS
        // never corrupts virtual-point reprojection with 65.5 km sky distance.
        if sample.w > 0.0 && sample.w < 0.99 * MISS {
            hit += sample.w * w;
            hit_weights += w;
        }
        // Every traced direction says how far it saw, the sky included; a
        // lobe estimate without a direction found no light and says
        // nothing.
        told = told || !DENOISE_LOBE || dot(t.direction.xyz, t.direction.xyz) > 1e-6;
        weights += w;
        confidence += w * select(1.0, saturate(t.direction.w), DENOISE_CONFIDENCE);
    }
    let fresh = weights > 1e-3;
    let current = sum / max(weights, 1e-6);
    let current_hit = select(MISS, hit / max(hit_weights, 1e-6), hit_weights > 1e-6);

    var previous = Previous(vec4<f32>(0.0), 0.0, 0.0);
    // How far the reflected image moves on the surface in a frame, in widths of
    // the lobe on screen (a pixel at least).
    var apart = 0.0;
    // How far the history is held to this frame's samples, not to the frames
    // the image stays within the lobe: by a narrow lobe's image alone.
    let narrow = 1.0 - smoothstep(0.05, 0.35, g.roughness);
    var by_samples = 0.0;
    if params.primed != 0u {
        let was = history_pixel(textureLoad(history_pixels, p, 0), vec2<u32>(p));
        let surface = surface_history(was);
        var image = Previous(vec4<f32>(0.0), 0.0, 0.0);
        let smooth_share = 1.0 - smoothstep(0.2, 0.5, g.roughness);
        let reflected_at = select(surface.hit, current_hit, fresh);
        // MISS / DIRECT_NO_HIT (65504.0) is no distance to find an image at:
        // unlit and shadowed pixels go by the surface's motion.
        let has_finite_hit = reflected_at > 0.0 && reflected_at < 0.99 * MISS;
        if reprojection.info.x != 0u {
            let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(params.size);
            let distance = select(MISS, reflected_at, has_finite_hit);
            let seen_at = image_was(g, uv, distance, was);
            // Without the jitter's step, as the surface's own
            // (`helio_frame_api::history::PIXELS`); with it where the
            // texels there held something else.
            let own = history_unjittered(reprojection, seen_at.xy) * vec2<f32>(params.size);
            if seen_at.z > 0.0 {
                apart = length(own - was.previous) / max(lobe_pixels(g, distance), 1.0);
            }
            if smooth_share > 0.0 && has_finite_hit && seen_at.z > 0.0 {
                image = history_at(own, g);
                if image.weight < 0.5 {
                    let seen = history_at(seen_at.xy * vec2<f32>(params.size), g);
                    if seen.weight > image.weight { image = seen; }
                }
            }
        }
        let image_share = smooth_share * saturate(image.weight * 4.0);
        let surface_share = (1.0 - image_share) * saturate(surface.weight * 4.0);
        let shares = image_share + surface_share;
        if shares > 1e-4 {
            previous.value = (image.value * image_share + surface.value * surface_share) / shares;
            previous.hit = (image.hit * image_share + surface.hit * surface_share) / shares;
            previous.weight = saturate(shares);
            by_samples = narrow * image_share / shares;
        }
    }

    var radiance = previous.value.rgb;
    let had = previous.weight > 0.0;
    var length_before = select(0.0, previous.value.w, had);
    if fresh && weights > 0.0 {
        length_before = denoise_history_kept(length_before, confidence / weights);
    }
    // The frames the image stays within the lobe.
    length_before = min(length_before, mix(1.0 / max(apart, 1e-6), params.max_history, by_samples));
    // 0 where that is a history's length, 1 from half of one on.
    let strayed = by_samples * saturate(params.max_history * apart - 1.0);
    if DENOISE_LOBE && had && fresh && strayed > 0.0 {
        spread = estimates_spread(g, face, block);
    }
    if had && fresh && strayed > 0.0 && spread.count >= 3u {
        // Held to this frame's spread.
        let mean = spread.mean / spread.weight;
        let variance = max(spread.square / spread.weight - mean * mean, vec3<f32>(0.0));
        let gamma = mix(1.0, 6.0, smoothstep(0.05, 0.4, g.roughness));
        let reach = gamma * sqrt(variance) + 0.02 * mean;
        let held = clamp(radiance, mean - reach, mean + reach);
        // A history that had to move keeps less of its length.
        let pulled = strayed * length(held - radiance) / (length(radiance) + length(mean) + 1e-4);
        radiance = mix(radiance, held, strayed);
        length_before *= 1.0 - saturate(pulled);
    }
    let longest = mix(params.max_history, min(SMOOTH_MOVING_HISTORY, params.max_history), strayed);
    // One sample past every scale of what the histories here hold.
    var taken = current;
    if fresh && had {
        let y = denoise_ycocg(current).x;
        let own = denoise_ycocg(radiance).x;
        if y > DENOISE_OUTLIER * own { taken *= denoise_outlier_share(y, max(own, held_around(p))); }
    }
    var accumulated = min(length_before, longest);
    var hit_kept = previous.hit;
    if fresh {
        accumulated = min(length_before + 1.0, longest);
        let blend = 1.0 / max(accumulated, 1.0);
        radiance = mix(radiance, taken, blend);
        if !had {
            hit_kept = current_hit;
        } else if told {
            // Averaged as nearness, which is what the image's parallax goes
            // by: the sky is 0, not 65 km among metres.
            let nearness = mix(1.0 / max(previous.hit, 1e-3), 1.0 / max(current_hit, 1e-3), max(blend, 0.25));
            hit_kept = 1.0 / nearness;
        }
    }
    textureStore(temp_a_out, p, half4(vec4<f32>(radiance, select(-1.0, max(accumulated, 1.0), had || fresh)), p, 0u));
    textureStore(temp_b_out, p, vec4<f32>(min(hit_kept, MISS), 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn spatial(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = vec2<i32>(id.xy);
    if any(id.xy >= params.size) { return; }
    let a = textureLoad(in_a, p, 0);
    let own_hit = textureLoad(in_b, p, 0).x;
    let g = guide(p);
    if g.sky {
        textureStore(out_a, p, a);
        return;
    }
    let face = face_at(p);
    // The lobe's width on screen: its spread over the hit's distance, seen
    // at the reflected image's. A lobe estimate holds the whole lobe's light
    // already.
    let hit = select(0.0, own_hit, own_hit > 0.0 && own_hit < 0.99 * MISS);
    let lobe = select(lobe_pixels(g, hit), 0.0, DENOISE_LOBE);
    // Its result is the next frame's history, blurred again: over a history of
    // n frames n such blurs add up (their squares), so each is the nth part
    // of the lobe's. A lobe within its own pixel needs none.
    var radius = select(lobe / sqrt(max(a.w, 1.0)), 0.0, lobe < 0.5);
    // Short histories reach further, in proportion to how rough the lobe is.
    let young = sqrt(DENOISE_SETTLED_SAMPLES / max(a.w, 1.0)) - 1.0;
    radius = max(radius, 2.0 * young * saturate(g.roughness * 5.0));
    // A pixel with no light yet takes its neighbours'.
    if a.w <= 0.0 { radius = MAX_STEP; }
    radius = min(radius, 2.0 * MAX_STEP);
    // Roughness-aware anisotropic screen step (NRD ReBLUR pattern): at grazing
    // angles on flat floors, vertical view-depth foreshortens faster than
    // horizontal, so scale the screen step axis by foreshortening to keep the
    // filter isotropic in world space and prevent horizontal streaks.
    let view_dir = -normalize(g.x);
    let cos_v = saturate(abs(dot(g.nv, view_dir)));
    let step_scale = select(0.5, 0.25, iteration.x == 0u);
    let base_step = radius * step_scale;
    // Project normal foreshortening per screen axis: avoid stretching strictly
    // horizontally when the surface is nearly edge-on vertically.
    let aniso_x = mix(max(abs(g.nv.x), 0.35), 1.0, cos_v);
    let aniso_y = mix(max(abs(g.nv.y), 0.35), 1.0, cos_v);
    let reach = base_step * vec2<f32>(
        min(aniso_y / max(aniso_x, 0.35), 1.0),
        min(aniso_x / max(aniso_y, 0.35), 1.0),
    );
    if max(reach.x, reach.y) <= 0.0 {
        textureStore(out_a, p, a);
        return;
    }
    // The B-spline of a reach that is no whole number of pixels: taps at the
    // next whole step, weighted to its variance (`reach^2 / 2`). A settled
    // history's reach is under a pixel, and rounding it would drop the blur.
    let step_xy = max(ceil(reach), vec2<f32>(1.0));
    let spread = 0.5 * reach * reach / (step_xy * step_xy);
    let side = 0.5 * spread / (1.0 - spread);
    let own = select(0.0, 1.0, a.w > 0.0);
    var sum = a.rgb * own;
    var lengths = max(a.w, 0.0) * own;
    var weights = own;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            if x == 0 && y == 0 { continue; }
            let q = p + vec2<i32>(x, y) * vec2<i32>(step_xy);
            if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.size)) { continue; }
            let other = textureLoad(in_a, q, 0);
            if other.w <= 0.0 { continue; }
            let there = guide(q);
            if there.sky { continue; }
            let other_hit = textureLoad(in_b, q, 0).x;
            let ring = select(side.x, 1.0, x == 0) * select(side.y, 1.0, y == 0);
            let w = ring * surface_stops_weight(g.x, g.nv, face, there.x, there.nv, footprint(g))
                * roughness_weight(g.roughness, there.roughness)
                * saturate(1.0 - abs(other_hit - own_hit) / (0.5 * own_hit + 4.0 * footprint(g) + select(0.0, 1.0e6, a.w <= 0.0)));
            sum += other.rgb * w;
            lengths += other.w * w;
            weights += w;
        }
    }
    if weights <= 1e-5 {
        textureStore(out_a, p, a);
        return;
    }
    // The pixel keeps its own length; one without light takes the mean.
    let samples = select(lengths / weights, a.w, a.w > 0.0);
    textureStore(out_a, p, half4(vec4<f32>(sum / weights, samples), p, 1u + iteration.x));
}
