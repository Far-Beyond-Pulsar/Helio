// A pixel's history (`helio_frame_api::history::SNIPPET`, `//!use
// frame_history`; needs the prelude): the view's reprojection and the decode
// of "where a pixel was" (`helio_frame_api::history::PIXELS`). Positions are
// on the rasters as drawn, each frame with its own jitter, but where a pixel's
// own history is read (`PIXELS`, `history_unjittered`).

// `helio_frame_api::history::HistoryReprojection`: applied to this frame's
// clip position c = (ndc, raw depth, 1), the previous frame's homogeneous
// clip position of the point is clip_to_previous_clip * c, the point's w is
// dot(clip_to_world_w, c), the previous clip position of this frame's eye is
// eye_to_previous_clip, and the previous view's z times w is
// dot(clip_to_previous_view_z, c). Composed on the CPU in f64.
struct HistoryReprojection {
    // x: 1 when the view has a previous frame, y: frames it has rendered.
    info: vec2<u32>,
    // The previous frame's jitter minus this one's, in raster uv.
    jitter: vec2<f32>,
    clip_to_previous_clip: mat4x4<f32>,
    clip_to_world_w: vec4<f32>,
    eye_to_previous_clip: vec4<f32>,
    clip_to_previous_view_z: vec4<f32>,
}

// Where a point of this frame's raster (`raster_uv`, jittered, y down; raw
// `depth`) was on the previous frame's raster: xy its uv there (jittered),
// z positive where it was in front of the previous camera, w its previous
// view depth (0 for sky). Sky reprojects as a direction: the homogeneous
// point minus w times the eye, exact for any w, the w = 0 of depth 0
// (infinity) included.
fn history_reproject(h: HistoryReprojection, raster_uv: vec2<f32>, depth: f32) -> vec4<f32> {
    let c = vec4<f32>(helio_uv_to_ndc(raster_uv), depth, 1.0);
    let w = dot(h.clip_to_world_w, c);
    let sky = helio_is_sky(depth);
    let previous = h.clip_to_previous_clip * c - select(0.0, w, sky) * h.eye_to_previous_clip;
    let uv = helio_ndc_to_uv(previous.xy / previous.w);
    // A point's clip w is the homogeneous one over w (same sign as times w).
    let front = select(previous.w * w, previous.w, sky);
    return vec4<f32>(uv, front, select(-dot(h.clip_to_previous_view_z, c) / w, 0.0, sky));
}

// Where history kept a pixel of this frame's grid is read for a point that was
// at `previous_uv` of the previous raster (`history_reproject`): without the
// jitter's step between the frames, so a still view's pixel reads itself and
// is not resampled every frame.
fn history_unjittered(h: HistoryReprojection, previous_uv: vec2<f32>) -> vec2<f32> {
    return previous_uv - h.jitter;
}

// `helio_frame_api::history::pixel_flags`.
const HISTORY_PIXEL_MOVES: u32 = 1u;
const HISTORY_PIXEL_HAS_PREVIOUS: u32 = 2u;

struct HistoryPixel {
    // The surface's position on the previous frame's raster without the
    // jitter's step, in pixels (texel centres at + 0.5): a still pixel's own
    // centre.
    previous: vec2<f32>,
    // Bit i: the texel floor(previous - 0.5) + (i & 1, i >> 1) held the
    // same surface.
    taps: u32,
    // HISTORY_PIXEL_*.
    flags: u32,
}

// The `PIXELS` texel `texel` of pixel `pixel`, decoded.
fn history_pixel(texel: vec4<f32>, pixel: vec2<u32>) -> HistoryPixel {
    return HistoryPixel(vec2<f32>(pixel) + 0.5 + texel.xy, u32(texel.z + 0.5), u32(texel.w + 0.5));
}

// The bilinear footprint of a history read: the first texel of the 2x2 and
// each tap's weight, the bilinear weight where the tap held the same surface
// and 0 elsewhere. Not renormalised: `history_taps_weight` is how much of
// the footprint is the same surface, and a reader divides by it (or keeps
// less history where it is small).
struct HistoryTaps {
    base: vec2<i32>,
    weights: vec4<f32>,
}

fn history_taps(p: HistoryPixel) -> HistoryTaps {
    let at = p.previous - 0.5;
    let base = floor(at);
    let f = at - base;
    let bilinear = vec4<f32>((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
    let valid = vec4<f32>(vec4<u32>(p.taps, p.taps >> 1u, p.taps >> 2u, p.taps >> 3u) & vec4<u32>(1u));
    return HistoryTaps(vec2<i32>(base), bilinear * valid);
}

// A point of this frame that no pixel need hold (a ray's hit) in the previous
// frame: its position on the previous raster in pixels and its previous view
// depth. `depth` below zero: it was not in front of a camera, or the view has
// no previous frame.
struct HistoryPoint {
    previous: vec2<f32>,
    depth: f32,
}

// Frame point `point`, seen through this frame's view-projection (`view_proj`,
// jittered), on a previous raster of `size` pixels. Taken as still: a surface
// that moved since is told apart by the previous guides
// (`history_point_taps`).
fn history_point(h: HistoryReprojection, view_proj: mat4x4<f32>, point: vec3<f32>, size: vec2<f32>) -> HistoryPoint {
    let none = HistoryPoint(vec2<f32>(0.0), -1.0);
    let clip = view_proj * vec4<f32>(point, 1.0);
    if h.info.x == 0u || abs(clip.w) < 1e-5 { return none; }
    let c = clip.xyz / clip.w;
    let r = history_reproject(h, helio_ndc_to_uv(c.xy), c.z);
    if r.z <= 0.0 || r.w <= 0.0 { return none; }
    return HistoryPoint(r.xy * size, r.w);
}

// How far, as a share of its view depth, a point's depth may be from what the
// previous frame held and still be that surface: what a ray's hit differs
// from the raster by (proxy geometry, rounding), and for each pixel's width a
// metre of view depth (`pixel`) as much as a surface turned 76 degrees from
// the view moves in depth over a pixel.
const HISTORY_POINT_DEPTH: f32 = 0.01;
const HISTORY_POINT_SLOPE: f32 = 4.0;
// The least cosine between the point's shading normal and the previous
// frame's: two mips of one normal map differ by less; another surface meeting
// this one turns further.
const HISTORY_POINT_NORMAL: f32 = 0.5;

// The bilinear footprint of `at` on the previous raster, the taps kept where
// the previous guides held the surface of `at`, of unit normal `n`.
fn history_point_taps(at: HistoryPoint, n: vec3<f32>, pixel: f32, depths: texture_2d<f32>, normals: texture_2d<f32>) -> HistoryTaps {
    var t = history_taps(HistoryPixel(at.previous, 0xfu, 0u));
    let size = vec2<i32>(textureDimensions(depths));
    let tolerance = at.depth * (HISTORY_POINT_DEPTH + HISTORY_POINT_SLOPE * pixel);
    for (var i = 0u; i < 4u; i++) {
        let q = history_tap(t, i);
        var same = false;
        if at.depth > 0.0 && all(q >= vec2<i32>(0)) && all(q < size) {
            let d = textureLoad(depths, q, 0).r;
            same = d > 0.0 && abs(d - at.depth) <= tolerance
                && dot(n, textureLoad(normals, q, 0).xyz) > HISTORY_POINT_NORMAL;
        }
        if !same { t.weights[i] = 0.0; }
    }
    return t;
}

fn history_taps_weight(t: HistoryTaps) -> f32 {
    return dot(t.weights, vec4<f32>(1.0));
}

// Tap i's texel.
fn history_tap(t: HistoryTaps, i: u32) -> vec2<i32> {
    return t.base + vec2<i32>(i32(i & 1u), i32(i >> 1u));
}

// A drawn face's unit normal as `history_face` (the texture) holds it:
// octahedral, 16 bits an axis.
fn history_face_pack(n: vec3<f32>) -> u32 {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    let fold = (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    return pack2x16snorm(select(p, fold, n.z < 0.0));
}

fn history_face(texel: u32) -> vec3<f32> {
    let e = unpack2x16snorm(texel);
    let z = 1.0 - abs(e.x) - abs(e.y);
    let fold = (1.0 - abs(e.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), e >= vec2<f32>(0.0));
    return normalize(vec3<f32>(select(e, fold, z < 0.0), z));
}
