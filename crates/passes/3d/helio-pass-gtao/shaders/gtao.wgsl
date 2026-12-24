//!use helio_prelude
//!use frame_history
//!use frame_indirect_occlusion
// Ground-truth ambient occlusion (Jimenez, Wu, Pesce and Jarabo 2016,
// "Practical Real-Time Strategies for Accurate Indirect Occlusion"), in two
// stages (lib.rs documents them and where each constant comes from):
//
// 1. `trace` (a pixel of the half-resolution grid): a horizon search along
//    `slices` directions through the pixel, `steps` samples of the frame's
//    depth to each side, integrated over the cosine-weighted hemisphere
//    (the paper's closed form), with the bent normal; folded into the
//    pixel's history where the frame's reprojection says the surface was.
// 2. `resolve` (a pixel of the internal resolution): a bilateral filter of
//    the half-resolution estimate (a 3x3 of its texels, stopped by depth and
//    normal) written as the frame's `indirect_occlusion` texture.
//
// View space here is the camera's: x right, y up, the eye at the origin
// looking down -z, so a visible surface has negative z and the vector to the
// eye is `normalize(-position)`.

struct GtaoParams {
    // The view's inverse projection: view space from clip.
    inv_proj: mat4x4<f32>,
    // The view's projection (with this frame's jitter, as the G-buffer was
    // drawn).
    proj: mat4x4<f32>,
    // The view's rotation, frame space to view space (no translation).
    view_rotation: mat4x4<f32>,
    // The internal resolution.
    size: vec2<u32>,
    // The half-resolution grid.
    half_size: vec2<u32>,
    // Slice directions a pixel, steps along each side.
    slices: u32,
    steps: u32,
    frame: u32,
    // Bit 0: the pass has history for this view (its texture was written).
    flags: u32,
    // The reach of the occlusion, metres.
    radius: f32,
    // The exponent of the visibility.
    intensity: f32,
    // The most frames of history a pixel keeps.
    max_history: f32,
    // A pixel's width a metre of view depth.
    pixel_scale: f32,
}

const PRIMED: u32 = 1u;

@group(0) @binding(0) var<uniform> params: GtaoParams;
@group(0) @binding(1) var gbuf_depth: texture_depth_2d;
@group(0) @binding(2) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(3) var gbuf_extra: texture_2d<f32>;
@group(0) @binding(4) var gbuf_surface: texture_2d<f32>;
@group(0) @binding(5) var<uniform> reprojection: HistoryReprojection;

// trace: the history (x visibility, yz the bent normal's octahedral code,
// w the view depth of the surface it describes) and the frames it holds,
// and where this frame's estimate goes.
@group(1) @binding(0) var hist_in: texture_2d<f32>;
@group(1) @binding(1) var length_in: texture_2d<f32>;
@group(1) @binding(2) var hist_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(3) var length_out: texture_storage_2d<r32float, write>;
// resolve: the estimate and the frame's texture.
@group(1) @binding(4) var estimate: texture_2d<f32>;
@group(1) @binding(5) var occlusion_out: texture_storage_2d<rgba8unorm, write>;

const PI: f32 = 3.14159265359;
const HALF_PI: f32 = 1.57079632679;

// How far the falloff reaches back from the radius, as a share of it: a
// sample's weight is 1 up to (1 - this) of the radius and 0 at the radius
// (XeGTAO's `FalloffRange`).
const FALLOFF_RANGE: f32 = 0.615;
// Samples this close to the pixel (in pixels) are the surface itself.
const MIN_OFFSET_PIXELS: f32 = 1.3;
// Where the search stops caring: a reach under this many pixels (a surface
// far enough that the radius spans no pixel) has no occlusion to find, and
// the search never reaches past this share of the image's height (a
// surface at the near plane).
const MIN_RADIUS_PIXELS: f32 = 2.0;
const MAX_RADIUS_SHARE: f32 = 0.25;
// How far a horizon may fall back toward a lower sample, a share of the
// drop: an occluder narrower than the search (a leaf, a blade) does not
// hide what is behind it (XeGTAO's thin occluder compensation).
const THIN_OCCLUDER: f32 = 0.5;
// The same for a thin two-sided receiver (a leaf card): the surfaces around
// it are mostly other cards of one crown, thin as it is.
const THIN_OCCLUDER_RECEIVER: f32 = 0.85;
// How much of the occlusion a thin two-sided surface keeps. It is lit from
// both sides, so half of what its own hemisphere's horizon search finds sits
// on the side whose light it also takes through itself.
const THIN_RECEIVER_STRENGTH: f32 = 0.5;
// SURFACE_FLAG_TWO_SIDED (`frame_surface`).
const GTAO_FLAG_TWO_SIDED: u32 = 8u;
// A tap's history is the same surface within this share of its depth, plus
// four pixels' width (the frame's history uses the same two numbers:
// HISTORY_POINT_DEPTH, HISTORY_POINT_SLOPE).
const SAME_SURFACE_DEPTH: f32 = 0.01;
const SAME_SURFACE_SLOPE: f32 = 4.0;

// ── The frame's surfaces ────────────────────────────────────────────────────

fn view_position(px: vec2<i32>, depth: f32) -> vec3<f32> {
    let uv = (vec2<f32>(px) + 0.5) / vec2<f32>(params.size);
    let h = params.inv_proj * vec4<f32>(helio_uv_to_ndc(uv), max(depth, HELIO_DEPTH_MIN), 1.0);
    return h.xyz / h.w;
}

fn frame_depth(px: vec2<i32>) -> f32 {
    return textureLoad(gbuf_depth, clamp(px, vec2<i32>(0), vec2<i32>(params.size) - vec2<i32>(1)), 0);
}

fn view_normal(px: vec2<i32>) -> vec3<f32> {
    let n = helio_gbuffer_normal(textureLoad(gbuf_normal, px, 0).xyz);
    return normalize((params.view_rotation * vec4<f32>(n, 0.0)).xyz);
}

fn view_to_frame(v: vec3<f32>) -> vec3<f32> {
    return normalize((transpose(params.view_rotation) * vec4<f32>(v, 0.0)).xyz);
}

// Whether the pixel's surface has an occlusion of its own (a meadow's, a
// traced terrain's: the lighting adds no screen-space term to it).
fn own_occlusion(px: vec2<i32>) -> bool {
    return gbuffer_own_occlusion(textureLoad(gbuf_surface, px, 0).rg);
}

fn two_sided(px: vec2<i32>) -> bool {
    let flags = u32(round(max(textureLoad(gbuf_extra, px, 0).a, 0.0)));
    return (flags & GTAO_FLAG_TWO_SIDED) != 0u;
}

// ── Noise ───────────────────────────────────────────────────────────────────

// Interleaved gradient noise (Jimenez 2014, "Next Generation Post
// Processing in Call of Duty: Advanced Warfare"), rotated by the golden
// ratio's low-discrepancy step each frame so the frames' samples tile.
fn gtao_noise(px: vec2<i32>, frame: u32, offset: f32) -> f32 {
    let p = vec2<f32>(px) + offset * vec2<f32>(5.588238, 5.588238);
    let ign = fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
    return fract(ign + 0.61803398875 * f32(frame % 64u));
}

// ── The horizon search ──────────────────────────────────────────────────────

struct Occlusion {
    visibility: f32,
    bent: vec3<f32>,
}

fn search(px: vec2<i32>, source: vec2<i32>) -> Occlusion {
    let depth = frame_depth(source);
    var none = Occlusion(1.0, vec3<f32>(0.0, 0.0, 1.0));
    if helio_is_sky(depth) || own_occlusion(source) {
        return none;
    }
    let P = view_position(source, depth);
    let V = normalize(-P);
    var N = view_normal(source);
    let thin = two_sided(source);
    // A thin surface is lit from both sides: its normal is the one that
    // faces the eye.
    if thin && dot(N, V) < 0.0 {
        N = -N;
    }
    none.bent = N;

    // The reach in pixels at this depth: radius over a pixel's width.
    let view_z = max(-P.z, 1e-4);
    var reach = params.radius / (view_z * params.pixel_scale);
    reach = min(reach, MAX_RADIUS_SHARE * f32(params.size.y));
    if reach < MIN_RADIUS_PIXELS {
        return none;
    }
    let falloff_from = params.radius * (1.0 - FALLOFF_RANGE);
    let falloff_mul = -1.0 / (params.radius * FALLOFF_RANGE);
    let falloff_add = falloff_from / (params.radius * FALLOFF_RANGE) + 1.0;
    let thin_occluder = select(THIN_OCCLUDER, THIN_OCCLUDER_RECEIVER, thin);

    let noise_slice = gtao_noise(px, params.frame, 0.0);
    let noise_step = gtao_noise(px, params.frame, 1.0);
    let min_s = MIN_OFFSET_PIXELS / reach;

    var visibility = 0.0;
    var bent = vec3<f32>(0.0);
    for (var slice = 0u; slice < params.slices; slice++) {
        let phi = (f32(slice) + noise_slice) / f32(params.slices) * PI;
        // The slice's direction on the screen (y down) and in view space (y up).
        let omega = vec2<f32>(cos(phi), -sin(phi));
        let dir3 = vec3<f32>(cos(phi), sin(phi), 0.0);
        let ortho_dir = dir3 - dot(dir3, V) * V;
        // The slice's plane: its normal, and the normal projected into it.
        let axis = normalize(cross(ortho_dir, V));
        let projected = N - axis * dot(N, axis);
        let projected_length = length(projected);
        let sign_norm = sign(dot(ortho_dir, projected));
        let cos_norm = saturate(dot(projected, V) / max(projected_length, 1e-5));
        let n = sign_norm * acos(cos_norm);
        // The horizons of an open slice: the tangent plane's.
        let low0 = cos(n + HALF_PI);
        let low1 = cos(n - HALF_PI);
        var h_cos0 = low0;
        var h_cos1 = low1;
        for (var s = 0u; s < params.steps; s++) {
            var t = (f32(s) + noise_step) / f32(params.steps);
            t = t * t + min_s;
            let offset = vec2<i32>(round(t * reach * omega));
            // Sample 0 lies along the slice's direction, sample 1 against it.
            for (var side = 0u; side < 2u; side++) {
                let q = select(source - offset, source + offset, side == 0u);
                if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.size)) {
                    continue;
                }
                let d = frame_depth(q);
                if helio_is_sky(d) {
                    continue;
                }
                let delta = view_position(q, d) - P;
                let dist = length(delta);
                let shc = dot(delta, V) / max(dist, 1e-5);
                let w = saturate(dist * falloff_mul + falloff_add);
                if side == 0u {
                    let c = mix(low0, shc, w);
                    h_cos0 = select(mix(h_cos0, c, thin_occluder), c, c > h_cos0);
                } else {
                    let c = mix(low1, shc, w);
                    h_cos1 = select(mix(h_cos1, c, thin_occluder), c, c > h_cos1);
                }
            }
        }
        // The horizons as angles from the view vector (negative toward the
        // slice's opposite side), kept within the tangent plane's half circle.
        var h0 = -acos(clamp(h_cos1, -1.0, 1.0));
        var h1 = acos(clamp(h_cos0, -1.0, 1.0));
        h0 = n + clamp(h0 - n, -HALF_PI, HALF_PI);
        h1 = n + clamp(h1 - n, -HALF_PI, HALF_PI);
        // The cosine-weighted visible arc, in closed form (the paper's eq. 10).
        let sin_n = sin(n);
        let arc0 = (cos_norm + 2.0 * h0 * sin_n - cos(2.0 * h0 - n)) / 4.0;
        let arc1 = (cos_norm + 2.0 * h1 * sin_n - cos(2.0 * h1 - n)) / 4.0;
        let local = projected_length * (arc0 + arc1);
        visibility += local;
        // The slice's mean open direction: the middle of its arc.
        let ortho = normalize(ortho_dir);
        let mid = 0.5 * (h0 + h1);
        bent += (cos(mid) * V + sin(mid) * ortho) * max(local, 1e-4);
    }
    visibility = saturate(visibility / f32(params.slices));
    if thin {
        visibility = mix(1.0, visibility, THIN_RECEIVER_STRENGTH);
    }
    // pow(0, 0) is NaN in WGSL (exp2(0 * log2 0)); a NaN here would stay in
    // the history for good, so the base is kept above zero.
    visibility = pow(max(visibility, 1e-4), params.intensity);
    var bent_normal = N;
    if dot(bent, bent) > 1e-8 {
        bent_normal = normalize(bent);
    }
    return Occlusion(visibility, bent_normal);
}

// ── Stage 1: the horizon search, folded into the history ────────────────────

// What the history holds around previous raster position `uv`, for a surface
// `depth` metres deep there: sums over the bilinear taps within `tolerance` of
// it, and their weight.
struct Held {
    visibility: f32,
    bent: vec3<f32>,
    length_: f32,
    weight: f32,
}

fn held_at(uv: vec2<f32>, depth: f32, tolerance: f32) -> Held {
    let at = uv * vec2<f32>(params.half_size) - 0.5;
    let base = floor(at);
    let f = at - base;
    var h = Held(0.0, vec3<f32>(0.0), 0.0, 0.0);
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let q = vec2<i32>(base) + corner;
        if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.half_size)) {
            continue;
        }
        let hv = textureLoad(hist_in, q, 0);
        if hv.w <= 0.0 || abs(hv.w - depth) > tolerance {
            continue;
        }
        let shares = select(1.0 - f, f, corner == vec2<i32>(1));
        let w = shares.x * shares.y;
        h.weight += w;
        h.visibility += hv.x * w;
        h.bent += indirect_occlusion_oct_decode(hv.yz) * w;
        h.length_ += textureLoad(length_in, q, 0).x * w;
    }
    return h;
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= params.half_size) {
        return;
    }
    let px = vec2<i32>(id.xy);
    // The pixel of the internal grid the texel stands for.
    let source = min(px * 2, vec2<i32>(params.size) - vec2<i32>(1));
    let depth = frame_depth(source);
    let sample_ = search(px, source);
    var view_z = 0.0;
    if !helio_is_sky(depth) {
        view_z = -view_position(source, depth).z;
    }
    let frame_bent = view_to_frame(sample_.bent);
    var visibility = sample_.visibility;
    var bent = frame_bent;
    var length_ = 1.0;
    if view_z > 0.0 && (params.flags & PRIMED) != 0u && reprojection.info.x != 0u {
        let uv = (vec2<f32>(source) + 0.5) / vec2<f32>(params.size);
        let r = history_reproject(reprojection, uv, depth);
        if r.z > 0.0 && r.w > 0.0 {
            // Half a pixel of the internal grid is a quarter of a texel's
            // width in depth: a texel is two pixels wide.
            let tolerance = r.w * (SAME_SURFACE_DEPTH + SAME_SURFACE_SLOPE * params.pixel_scale * 2.0);
            // Without the jitter's step (`history_unjittered`); with it where
            // the texels there held another surface.
            var h = held_at(history_unjittered(reprojection, r.xy), r.w, tolerance);
            if h.weight < 0.5 {
                let seen = held_at(r.xy, r.w, tolerance);
                if seen.weight > h.weight { h = seen; }
            }
            if h.weight > 1e-3 {
                let hist_vis = h.visibility / h.weight;
                let hist_len = h.length_ / h.weight;
                let blend = 1.0 / (hist_len + 1.0);
                visibility = mix(hist_vis, visibility, blend);
                bent = normalize(mix(normalize(h.bent), frame_bent, blend));
                length_ = min(hist_len + 1.0, params.max_history);
            }
        }
    }
    let code = indirect_occlusion_oct_encode(bent);
    textureStore(hist_out, px, vec4<f32>(visibility, code, view_z));
    textureStore(length_out, px, vec4<f32>(length_, 0.0, 0.0, 0.0));
}

// ── Stage 2: the bilateral filter, at the internal resolution ───────────────

@compute @workgroup_size(8, 8)
fn resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= params.size) {
        return;
    }
    let px = vec2<i32>(id.xy);
    let depth = frame_depth(px);
    let N0 = helio_gbuffer_normal(textureLoad(gbuf_normal, px, 0).xyz);
    if helio_is_sky(depth) || own_occlusion(px) {
        textureStore(occlusion_out, px, indirect_occlusion_texel(1.0, N0));
        return;
    }
    let P = view_position(px, depth);
    let z = -P.z;
    let N = view_normal(px);
    let V = normalize(-P);
    // The texel whose pixel is nearest, and the taps around it.
    let centre = vec2<i32>(round((vec2<f32>(px) + 0.5) * 0.5 - 0.5));
    // A pixel's depth tolerance grows with the slope it sees the plane at.
    let slope = 1.0 / max(abs(dot(N, V)), 0.1);
    let tolerance = z * (SAME_SURFACE_DEPTH + SAME_SURFACE_SLOPE * params.pixel_scale * slope);
    var weight = 0.0;
    var visibility = 0.0;
    var bent = vec3<f32>(0.0);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = centre + vec2<i32>(dx, dy);
            if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.half_size)) {
                continue;
            }
            let e = textureLoad(estimate, q, 0);
            if e.w <= 0.0 {
                continue;
            }
            let source = min(q * 2, vec2<i32>(params.size) - vec2<i32>(1));
            // Spatial: a tent over the texels' distance in pixels.
            let apart = length(vec2<f32>(source - px) + vec2<f32>(0.5));
            let w_space = saturate(1.0 - apart / 4.0);
            // Geometry: the texel's surface is the pixel's, in depth and
            // in normal.
            let w_depth = saturate(1.0 - abs(e.w - z) / tolerance);
            let w_normal = pow(saturate(dot(N0, helio_gbuffer_normal(textureLoad(gbuf_normal, source, 0).xyz))), 8.0);
            let w = w_space * w_depth * w_normal;
            weight += w;
            visibility += e.x * w;
            bent += indirect_occlusion_oct_decode(e.yz) * w;
        }
    }
    if weight < 1e-4 {
        // No texel holds the pixel's surface (a thin edge): its nearest
        // texel's estimate, as it is.
        let q = clamp(centre, vec2<i32>(0), vec2<i32>(params.half_size) - vec2<i32>(1));
        let e = textureLoad(estimate, q, 0);
        textureStore(occlusion_out, px, indirect_occlusion_texel(select(1.0, e.x, e.w > 0.0), N0));
        return;
    }
    var bent_normal = N0;
    if dot(bent, bent) > 1e-8 {
        bent_normal = normalize(bent);
    }
    textureStore(occlusion_out, px, indirect_occlusion_texel(visibility / weight, bent_normal));
}
