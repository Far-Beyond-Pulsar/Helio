//!use helio_prelude

// Editor markers over the final image: a camera model and a name tag for each
// marker the host published (`helio_frame_api::editor_markers`).
//
// The model is not a mesh. It is a signed distance field of a handful of
// primitives (a rounded body, a lens barrel with a glass dome, a bezel, a
// hood, two reels, an eyepiece) sphere-traced inside the marker's bounding
// sphere, so its silhouette is exact at any distance and size (no triangles to
// alias), its normals and ambient occlusion come from the field, and every
// pixel has a true depth to test against the scene. Four taps per pixel (a
// rotated grid) plus a one-pixel soft fringe where a ray passes close to the
// surface give a clean edge on a final image that has no further anti-aliasing.
//
// The scene's depth hides nothing: a sample whose surface lies behind the
// scene's depth is drawn dimmed (`HIDDEN_ALPHA`), as the selection outline
// does.
//
// The tag is a screen-space pill of constant pixel size (the model's apparent
// size has a floor too, `MODEL_MIN_RADIUS_PX`), anchored above the model and
// drawn with the engine's one on-screen font (the atlas the debug overlay
// owns), one texel of the 8x8 font to two output pixels so it stays crisp.

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;

struct Marker {
    // Frame-space position and the label's length.
    position: vec3<f32>,
    label_len: u32,
    // The camera's axes in the world (`right`, `up`, and `back` = -forward)
    // and its tint, 0x00RRGGBB.
    right: vec3<f32>,
    color: u32,
    up: vec3<f32>,
    pad0: u32,
    back: vec3<f32>,
    pad1: u32,
    // The label's printable ASCII, four characters a word.
    label: array<u32, 8>,
}

struct Params {
    // The output size in pixels.
    viewport: vec2<f32>,
    // 1 when the target stores colour as is (not an sRGB format): the shader
    // then encodes its linear result.
    encode: u32,
    count: u32,
}

@group(0) @binding(1) var<storage, read> markers: array<Marker>;
// The engine's font atlas: 16 columns of 8x8 glyphs from ' ' (white on clear).
@group(0) @binding(2) var font_atlas: texture_2d<f32>;
// The scene's depth (internal resolution, reversed Z, 0 where nothing is).
@group(0) @binding(3) var scene_depth: texture_2d<f32>;
@group(0) @binding(4) var<uniform> params: Params;

// The model's size in the world (metres per local unit) and the floor of its
// apparent size, whichever way it is seen from.
const MODEL_SCALE: f32 = 0.34;
const MODEL_MIN_RADIUS_PX: f32 = 26.0;
// Everything of the model lies within this many local units of its origin.
const BOUND_RADIUS: f32 = 1.25;

// The tag, in output pixels.
const TAG_HEIGHT: f32 = 26.0;
const TAG_ADVANCE: f32 = 14.0;
const TAG_PAD: f32 = 11.0;
const TAG_GAP: f32 = 6.0;
const TAG_MARGIN: f32 = 9.0;

// A surface the scene hides is a third as strong.
const HIDDEN_ALPHA: f32 = 0.4;
const HIDDEN_TAG_ALPHA: f32 = 0.6;
// Reversed Z: a surface within this fraction of the scene's depth is in front.
const DEPTH_TOLERANCE: f32 = 0.004;

const KEY_LIGHT: vec3<f32> = vec3<f32>(0.40, 0.82, 0.41);

fn unpack_color(c: u32) -> vec3<f32> {
    return vec3<f32>(f32((c >> 16u) & 255u), f32((c >> 8u) & 255u), f32(c & 255u)) / 255.0;
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
}

fn encode_output(linear: vec3<f32>) -> vec3<f32> {
    if params.encode == 1u {
        return pow(max(linear, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
    }
    return linear;
}

/// Pixels per unit of size at distance one (the vertical focal length).
fn focal_px() -> f32 {
    return cameras[0].proj[1][1] * params.viewport.y * 0.5;
}

/// The camera's depth of a frame-space point.
fn view_depth(p: vec3<f32>) -> f32 {
    return -(cameras[0].view * vec4<f32>(p, 1.0)).z;
}

/// World metres per local unit of marker `m`: its size, grown where it would
/// be smaller than `MODEL_MIN_RADIUS_PX` on screen.
fn marker_scale(m: Marker) -> f32 {
    let depth = max(view_depth(m.position), 1.0e-3);
    return max(MODEL_SCALE, MODEL_MIN_RADIUS_PX * depth / (focal_px() * BOUND_RADIUS));
}

/// A frame-space point's pixel position (y down, the unjittered image the
/// final output shows) and its depth.
struct Projected {
    px: vec2<f32>,
    depth: f32,
    visible: bool,
}

fn project(p: vec3<f32>) -> Projected {
    let cam = cameras[0];
    let clip = cam.view_proj * vec4<f32>(p, 1.0);
    var out: Projected;
    out.visible = clip.w > 1.0e-4;
    let w = max(clip.w, 1.0e-4);
    let ndc = (clip.xy - cam.jitter_frame.xy * clip.w) / w;
    out.px = vec2<f32>((ndc.x * 0.5 + 0.5) * params.viewport.x, (0.5 - ndc.y * 0.5) * params.viewport.y);
    out.depth = clip.z / w;
    return out;
}

/// The scene's depth under output pixel `px` (0 outside the image).
fn scene_depth_at(px: vec2<f32>) -> f32 {
    let uv = px / params.viewport;
    if any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) {
        return 0.0;
    }
    let size = vec2<i32>(textureDimensions(scene_depth));
    let t = clamp(vec2<i32>(uv * vec2<f32>(size)), vec2<i32>(0), size - vec2<i32>(1));
    return textureLoad(scene_depth, t, 0).r;
}

/// Whether a surface at `depth` (reversed Z) is in front of the scene at `px`.
fn in_front(px: vec2<f32>, depth: f32) -> bool {
    return depth >= scene_depth_at(px) * (1.0 - DEPTH_TOLERANCE);
}

fn pixel_to_clip(px: vec2<f32>) -> vec4<f32> {
    let ndc = vec2<f32>(px.x / params.viewport.x * 2.0 - 1.0, 1.0 - px.y / params.viewport.y * 2.0);
    return vec4<f32>(ndc, 0.0, 1.0);
}

// ── The camera model ────────────────────────────────────────────────────────
// Local space: the camera looks down -Z, +Y is up, +X is right. Units are such
// that the model lies within `BOUND_RADIUS` of the origin.

fn sd_round_box(p: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
    let q = abs(p) - b + vec3<f32>(r);
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

/// A cylinder along Z: half length `h`, radius `r`.
fn sd_cyl_z(p: vec3<f32>, h: f32, r: f32) -> f32 {
    let d = vec2<f32>(length(p.xy) - r, abs(p.z) - h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}

/// A cylinder along X: half length `h`, radius `r`.
fn sd_cyl_x(p: vec3<f32>, h: f32, r: f32) -> f32 {
    let d = vec2<f32>(length(p.yz) - r, abs(p.x) - h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}

const PART_BODY: f32 = 0.0;
const PART_BARREL: f32 = 1.0;
const PART_GLASS: f32 = 2.0;
const PART_REEL: f32 = 3.0;
const PART_RING: f32 = 4.0;
const PART_EYEPIECE: f32 = 5.0;
const PART_HOOD: f32 = 6.0;

/// The model's distance and the part it is nearest to.
fn model(p: vec3<f32>) -> vec2<f32> {
    var best = vec2<f32>(sd_round_box(p - vec3<f32>(0.0, 0.0, 0.10), vec3<f32>(0.46, 0.32, 0.50), 0.10), PART_BODY);

    // The barrel, from the body's front face.
    let barrel = sd_cyl_z(p - vec3<f32>(0.0, 0.0, -0.60), 0.21, 0.24);
    if barrel < best.x { best = vec2<f32>(barrel, PART_BARREL); }

    // The bezel: a ring round the glass, in the tint.
    let ring = max(sd_cyl_z(p - vec3<f32>(0.0, 0.0, -0.84), 0.045, 0.29), -(length(p.xy) - 0.20));
    if ring < best.x { best = vec2<f32>(ring, PART_RING); }

    // The glass: a dome bulging a little out of the barrel, inside the bezel.
    let glass = max(length(p - vec3<f32>(0.0, 0.0, -0.26)) - 0.575, length(p.xy) - 0.205);
    if glass < best.x { best = vec2<f32>(glass, PART_GLASS); }

    // The hood: a flared shell round the front of the barrel.
    let flare = 0.31 + max(-0.88 - p.z, 0.0) * 0.55;
    let shell = max(abs(p.z + 0.99) - 0.11, max(length(p.xy) - flare, -(length(p.xy) - flare + 0.045)));
    if shell < best.x { best = vec2<f32>(shell, PART_HOOD); }

    // Two reels on top.
    let reel_a = sd_cyl_x(p - vec3<f32>(0.0, 0.53, 0.38), 0.075, 0.22);
    let reel_b = sd_cyl_x(p - vec3<f32>(0.0, 0.53, -0.12), 0.075, 0.22);
    let reels = min(reel_a, reel_b);
    if reels < best.x { best = vec2<f32>(reels, PART_REEL); }

    // The eyepiece at the back.
    let eye = sd_cyl_z(p - vec3<f32>(0.0, 0.06, 0.80), 0.12, 0.13);
    if eye < best.x { best = vec2<f32>(eye, PART_EYEPIECE); }

    return best;
}

fn model_distance(p: vec3<f32>) -> f32 {
    return model(p).x;
}

fn model_normal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(1.0, -1.0) * 0.0015;
    return normalize(
        e.xyy * model_distance(p + e.xyy) + e.yyx * model_distance(p + e.yyx)
        + e.yxy * model_distance(p + e.yxy) + e.xxx * model_distance(p + e.xxx),
    );
}

fn model_occlusion(p: vec3<f32>, n: vec3<f32>) -> f32 {
    var occlusion = 0.0;
    var weight = 1.0;
    for (var i = 1; i <= 3; i = i + 1) {
        let h = 0.07 * f32(i);
        occlusion += (h - model_distance(p + n * h)) * weight;
        weight *= 0.55;
    }
    return clamp(1.0 - 2.2 * occlusion, 0.0, 1.0);
}

fn specular(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, power: f32) -> f32 {
    let h = normalize(l + v);
    return pow(max(dot(n, h), 0.0), power) * (power + 8.0) / 64.0;
}

/// The model's linear colour at local point `p` (on or near its surface),
/// seen along world direction `rd_w`, with the marker's world axes.
fn shade_model(p: vec3<f32>, rd_w: vec3<f32>, m: Marker, tint: vec3<f32>) -> vec3<f32> {
    let hit = model(p);
    let n_l = model_normal(p);
    let n = normalize(m.right * n_l.x + m.up * n_l.y + m.back * n_l.z);
    let v = -rd_w;
    let ndv = clamp(dot(n, v), 0.0, 1.0);
    let ao = model_occlusion(p, n_l);
    let linear_tint = to_linear(tint);
    let fresnel = pow(1.0 - ndv, 3.0);
    let rim = fresnel * (linear_tint * 0.9 + vec3<f32>(0.10));

    let sky = vec3<f32>(0.50, 0.58, 0.72);
    let ground = vec3<f32>(0.20, 0.18, 0.17);
    let ambient = mix(ground, sky, n.y * 0.5 + 0.5) * 0.42 * ao;
    let wrap = clamp(dot(n, KEY_LIGHT) * 0.75 + 0.25, 0.0, 1.0);
    let key = vec3<f32>(1.0, 0.96, 0.9) * wrap * 1.15;

    var base = linear_tint * 0.92;
    var spec_power = 28.0;
    var spec_strength = 0.20;
    let part = hit.y;
    if part == PART_BARREL {
        base = vec3<f32>(0.045, 0.050, 0.060);
        spec_power = 90.0;
        spec_strength = 0.9;
    } else if part == PART_HOOD {
        base = vec3<f32>(0.028, 0.030, 0.036);
        spec_power = 60.0;
        spec_strength = 0.6;
    } else if part == PART_EYEPIECE {
        base = vec3<f32>(0.03, 0.032, 0.04);
        spec_power = 50.0;
        spec_strength = 0.5;
    } else if part == PART_RING {
        base = mix(linear_tint, vec3<f32>(1.0), 0.30);
        spec_power = 120.0;
        spec_strength = 1.0;
    } else if part == PART_REEL {
        // A hub, and a flange in a paler tint.
        let radial = length(p.yz - vec2<f32>(0.53, select(-0.12, 0.38, p.z > 0.13)));
        let hub = 1.0 - smoothstep(0.055, 0.075, radial);
        base = mix(mix(linear_tint, vec3<f32>(1.0), 0.50) * 0.85, vec3<f32>(0.04), hub);
        spec_power = 40.0;
        spec_strength = 0.35;
    }

    if part == PART_GLASS {
        let r = reflect(rd_w, n);
        let env = mix(vec3<f32>(0.03, 0.045, 0.08), vec3<f32>(0.42, 0.58, 0.92), clamp(r.y * 0.5 + 0.5, 0.0, 1.0));
        let f = 0.05 + 0.95 * pow(1.0 - ndv, 4.0);
        let streak = specular(n, v, KEY_LIGHT, 260.0) * 2.4;
        let glint = pow(max(dot(r, normalize(vec3<f32>(-0.5, 0.35, 0.8))), 0.0), 18.0);
        return vec3<f32>(0.006, 0.012, 0.028) + linear_tint * 0.05 + env * f * 1.3
            + vec3<f32>(streak) + linear_tint * glint * 0.55;
    }

    var color = base * (ambient + key) + linear_tint * 0.06 * ao;
    color += vec3<f32>(specular(n, v, KEY_LIGHT, spec_power) * spec_strength);
    color += rim * (0.45 + 0.55 * ao);
    return color;
}

struct ModelOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) marker: u32,
}

fn quad_corner(vi: u32) -> vec2<f32> {
    // Two triangles over the unit square.
    let x = f32((0x32u >> vi) & 1u);
    let y = f32((0x2Cu >> vi) & 1u);
    return vec2<f32>(x, y);
}

@vertex
fn vs_model(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ModelOut {
    let m = markers[ii];
    var out: ModelOut;
    out.marker = ii;
    out.clip = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    let s = marker_scale(m);
    let center = project(m.position);
    let depth = view_depth(m.position);
    let radius = BOUND_RADIUS * s;
    if !center.visible || depth <= radius * 1.02 {
        return out;
    }
    // The bounding sphere's silhouette, grown for the stretch towards the
    // image's corners.
    let ndc = (center.px / params.viewport) * 2.0 - vec2<f32>(1.0);
    let reach = radius * focal_px() / sqrt(depth * depth - radius * radius)
        * (1.0 + 0.5 * dot(ndc, ndc)) + 3.0;
    let corner = quad_corner(vi);
    let px = center.px + (corner * 2.0 - vec2<f32>(1.0)) * reach;
    out.clip = pixel_to_clip(px);
    return out;
}

struct Tap {
    color: vec3<f32>,
    alpha: f32,
}

/// One ray's contribution at output pixel position `px`.
fn model_tap(px: vec2<f32>, m: Marker, tint: vec3<f32>, scale: f32) -> Tap {
    let cam = cameras[0];
    var tap: Tap;
    tap.alpha = 0.0;
    tap.color = vec3<f32>(0.0);

    // The view ray (the image is the unjittered one: the projection the
    // renderer used is shifted by the jitter).
    let ndc = vec2<f32>(px.x / params.viewport.x * 2.0 - 1.0, 1.0 - px.y / params.viewport.y * 2.0)
        + cam.jitter_frame.xy;
    let dir_v = normalize(vec3<f32>(
        (ndc.x + cam.proj[2][0]) / cam.proj[0][0],
        (ndc.y + cam.proj[2][1]) / cam.proj[1][1],
        -1.0,
    ));
    let c0 = cam.view[0].xyz;
    let c1 = cam.view[1].xyz;
    let c2 = cam.view[2].xyz;
    let t = cam.view[3].xyz;
    let rd_w = vec3<f32>(dot(c0, dir_v), dot(c1, dir_v), dot(c2, dir_v));
    let eye = -vec3<f32>(dot(c0, t), dot(c1, t), dot(c2, t));

    let rel = (eye - m.position) / scale;
    let ro = vec3<f32>(dot(m.right, rel), dot(m.up, rel), dot(m.back, rel));
    let rd = vec3<f32>(dot(m.right, rd_w), dot(m.up, rd_w), dot(m.back, rd_w));

    // Into the bounding sphere.
    let b = dot(ro, rd);
    let c = dot(ro, ro) - BOUND_RADIUS * BOUND_RADIUS;
    let h = b * b - c;
    if h < 0.0 {
        return tap;
    }
    let root = sqrt(h);
    let t_enter = max(-b - root, 0.0);
    let t_exit = -b + root;
    if t_exit <= 0.0 {
        return tap;
    }

    let pixel_angle = 1.0 / focal_px();
    var march = t_enter;
    var closest = 1.0e9;
    var closest_at = t_enter;
    var hit = false;
    for (var i = 0; i < 56; i = i + 1) {
        let p = ro + rd * march;
        let d = model_distance(p);
        if d < max(0.35 * pixel_angle * march, 1.0e-4) {
            hit = true;
            break;
        }
        let angle = d / march;
        if angle < closest {
            closest = angle;
            closest_at = march;
        }
        march += d * 0.85;
        if march > t_exit {
            break;
        }
    }

    var coverage = 0.0;
    var at = march;
    if hit {
        coverage = 1.0;
    } else if closest < pixel_angle {
        // A ray that passes within a pixel of the surface covers part of it.
        coverage = 0.55 * (1.0 - closest / pixel_angle);
        at = closest_at;
    } else {
        return tap;
    }

    let p = ro + rd * at;
    tap.color = shade_model(p, rd_w, m, tint);
    // Depth of the surface point, for the scene test.
    let world = m.position + scale * (m.right * p.x + m.up * p.y + m.back * p.z);
    let clip = cam.view_proj * vec4<f32>(world, 1.0);
    let depth = clip.z / max(clip.w, 1.0e-6);
    tap.alpha = coverage * select(HIDDEN_ALPHA, 1.0, in_front(px, depth));
    return tap;
}

@fragment
fn fs_model(in: ModelOut) -> @location(0) vec4<f32> {
    let m = markers[in.marker];
    let tint = unpack_color(m.color);
    let scale = marker_scale(m);
    let origin = in.clip.xy;
    // A rotated grid of four taps.
    var color = vec3<f32>(0.0);
    var alpha = 0.0;
    var offsets = array<vec2<f32>, 4>(
        vec2<f32>(-0.125, -0.375), vec2<f32>(0.375, -0.125),
        vec2<f32>(0.125, 0.375), vec2<f32>(-0.375, 0.125),
    );
    for (var i = 0; i < 4; i = i + 1) {
        let tap = model_tap(origin + offsets[i], m, tint, scale);
        color += tap.color * tap.alpha;
        alpha += tap.alpha;
    }
    if alpha <= 0.0 {
        discard;
    }
    return vec4<f32>(encode_output(color / alpha), alpha * 0.25);
}

// ── The name tag ────────────────────────────────────────────────────────────

struct TagOut {
    @builtin(position) clip: vec4<f32>,
    // The pill: x, y, width, height in output pixels.
    @location(0) @interpolate(flat) rect: vec4<f32>,
    @location(1) @interpolate(flat) marker: u32,
    @location(2) @interpolate(flat) strength: f32,
}

@vertex
fn vs_tag(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> TagOut {
    let m = markers[ii];
    var out: TagOut;
    out.marker = ii;
    out.rect = vec4<f32>(0.0);
    out.strength = 1.0;
    out.clip = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    if m.label_len == 0u {
        return out;
    }
    let s = marker_scale(m);
    // Above the model, whichever way the camera is turned.
    let anchor = project(m.position + vec3<f32>(0.0, 1.0, 0.0) * (0.95 * s));
    if !anchor.visible {
        return out;
    }
    let width = f32(m.label_len) * TAG_ADVANCE + 2.0 * TAG_PAD;
    let x0 = round(anchor.px.x - width * 0.5);
    let y0 = round(anchor.px.y - TAG_GAP - TAG_HEIGHT);
    out.rect = vec4<f32>(x0, y0, width, TAG_HEIGHT);
    out.strength = select(HIDDEN_TAG_ALPHA, 1.0, in_front(anchor.px, anchor.depth));
    let low = vec2<f32>(x0, y0) - vec2<f32>(TAG_MARGIN);
    let size = vec2<f32>(width, TAG_HEIGHT + TAG_GAP) + vec2<f32>(2.0 * TAG_MARGIN);
    let px = low + quad_corner(vi) * size;
    out.clip = pixel_to_clip(px);
    return out;
}

/// The font's coverage of character `index` of the label at tag-local pixel
/// `q` (the text's origin is the pill's text box).
fn text_coverage(m: Marker, q: vec2<f32>) -> f32 {
    if q.y < 0.0 || q.y >= 16.0 || q.x < 0.0 {
        return 0.0;
    }
    let index = u32(q.x / TAG_ADVANCE);
    if index >= m.label_len {
        return 0.0;
    }
    let within = q.x - f32(index) * TAG_ADVANCE;
    // Two pixels to a font texel; the glyphs leave their first column empty.
    let column = u32(within / 2.0) + 1u;
    if column >= 8u {
        return 0.0;
    }
    let word = m.label[index / 4u];
    let code = (word >> ((index % 4u) * 8u)) & 255u;
    if code < 32u || code > 126u {
        return 0.0;
    }
    let glyph = code - 32u;
    let texel = vec2<i32>(
        i32((glyph % 16u) * 8u + column),
        i32((glyph / 16u) * 8u + u32(q.y / 2.0)),
    );
    return textureLoad(font_atlas, texel, 0).a;
}

fn sd_pill(p: vec2<f32>, size: vec2<f32>) -> f32 {
    let r = size.y * 0.5;
    let q = abs(p - size * 0.5) - (size * 0.5 - vec2<f32>(r));
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

/// The pill with the notch under it pointing at the camera.
fn sd_tag(p: vec2<f32>, size: vec2<f32>) -> f32 {
    let pill = sd_pill(p, size);
    let c = p - vec2<f32>(size.x * 0.5, size.y + 0.5);
    let notch = (abs(c.x) + abs(c.y)) * 0.70710678 - 4.2;
    return min(pill, notch);
}

@fragment
fn fs_tag(in: TagOut) -> @location(0) vec4<f32> {
    let m = markers[in.marker];
    let size = in.rect.zw;
    let p = in.clip.xy - in.rect.xy;
    let tint = unpack_color(m.color);
    let linear_tint = to_linear(tint);

    let d = sd_tag(p, size);
    let shadow_d = sd_tag(p - vec2<f32>(0.0, 2.5), size);
    let pill_alpha = clamp(0.5 - d, 0.0, 1.0);
    let shadow_alpha = 0.32 * (1.0 - smoothstep(-2.0, 6.0, shadow_d)) * (1.0 - pill_alpha);

    // The fill: the tint with a soft vertical gradient and a lighter edge.
    let v = clamp(p.y / size.y, 0.0, 1.0);
    var fill = linear_tint * mix(1.08, 0.82, v);
    let edge = 1.0 - smoothstep(0.0, 2.0, -d);
    fill = mix(fill, mix(linear_tint, vec3<f32>(1.0), 0.55), edge * 0.7);

    // The text: dark on a light tint, white on a dark one, with a soft shadow.
    let luma = dot(linear_tint, vec3<f32>(0.2126, 0.7152, 0.0722));
    let ink = select(vec3<f32>(1.0), vec3<f32>(0.02, 0.025, 0.04), luma > 0.30);
    let q = p - vec2<f32>(TAG_PAD, (TAG_HEIGHT - 16.0) * 0.5);
    let glyph = text_coverage(m, q);
    let glyph_shadow = text_coverage(m, q - vec2<f32>(1.0, 1.0)) * (1.0 - glyph);
    let shadow_ink = select(vec3<f32>(1.0), vec3<f32>(0.0), luma <= 0.30);
    fill = mix(fill, shadow_ink, glyph_shadow * 0.22);
    fill = mix(fill, ink, glyph);

    let alpha = pill_alpha + shadow_alpha;
    if alpha <= 0.0 {
        discard;
    }
    let rgb = (fill * pill_alpha) / max(alpha, 1.0e-4);
    return vec4<f32>(encode_output(rgb), alpha * in.strength);
}
