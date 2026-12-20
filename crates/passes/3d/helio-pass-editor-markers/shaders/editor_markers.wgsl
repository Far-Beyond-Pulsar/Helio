//!use helio_prelude

// Editor markers over the final image: each marker the host published
// (`helio_frame_api::editor_markers`) is a presence avatar, four parts:
//
//  1. a translucent hologram head at the camera's place, turned as the camera is
//     (a signed distance field sphere-traced inside its bounding quad: an exact
//     silhouette and a true depth per pixel at any size; a fresnel rim and a
//     wire grid computed from the object-space position);
//  2. in front of it a floating view plane, the participant's viewport: a
//     16:9 rectangle in the participant's colour (translucent fill, a faint grid
//     and scanlines, a two pixel border), intersected analytically per pixel so
//     its edge is exact and needs no anti-aliasing;
//  3. a laser ray from the plane's centre along the look direction, a few pixels
//     wide, fading out, ending in a dot where the scene's depth stops it;
//  4. a name tag above the head: glowing text with a dark halo, constant pixel
//     size, in the engine's one on-screen font (the atlas the debug overlay owns).
//
// The scene's depth hides nothing: a sample behind the scene's depth is drawn
// dimmed (`HIDDEN_ALPHA`), as the selection outline does. The final image has
// no anti-aliasing after this pass, so every edge is analytic: the head's by
// four taps and a one-pixel fringe, the plane's by the pixel's footprint on it,
// the laser's and the tag's by their own distance fields.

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

// The avatar's size in the world (metres per local unit) and the floor of the
// head's apparent size, whichever way it is seen from.
const MODEL_SCALE: f32 = 0.34;
const MODEL_MIN_RADIUS_PX: f32 = 22.0;
// The head lies within this many local units of its origin.
const BOUND_RADIUS: f32 = 1.3;

// The view plane, in local units: a 16:9 rectangle this far in front of the
// head (about 1 m wide at 1.2 m in the world at the default scale).
const PLANE_DIST: f32 = 3.4;
const PLANE_HX: f32 = 1.5;
const PLANE_HY: f32 = 0.84375;
const PLANE_BORDER_PX: f32 = 2.0;

// The laser: its length in local units (about 7 m at the default scale) and
// its width in pixels.
const LASER_LEN: f32 = 24.0;
const LASER_HALF_WIDTH_PX: f32 = 1.3;
const LASER_DOT_PX: f32 = 4.5;
const LASER_STEPS: i32 = 24;
const LASER_PAD_PX: f32 = 12.0;

// The tag, in output pixels.
const TAG_HEIGHT: f32 = 16.0;
const TAG_ADVANCE: f32 = 14.0;
const TAG_GAP: f32 = 8.0;
const TAG_MARGIN: f32 = 9.0;

// A surface the scene hides is two fifths as strong.
const HIDDEN_ALPHA: f32 = 0.4;
const HIDDEN_TAG_ALPHA: f32 = 0.6;
// Reversed Z: a surface within this fraction of the scene's depth is in front.
const DEPTH_TOLERANCE: f32 = 0.004;
// Nearer than this (view depth, metres) a point is clipped.
const NEAR_DEPTH: f32 = 0.05;

const KEY_LIGHT: vec3<f32> = vec3<f32>(0.40, 0.82, 0.41);
const TAU: f32 = 6.2831853;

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

/// World metres per local unit of marker `m`: its size, grown where the head
/// would be smaller than `MODEL_MIN_RADIUS_PX` on screen.
fn marker_scale(m: Marker) -> f32 {
    let depth = max(view_depth(m.position), 1.0e-3);
    return max(MODEL_SCALE, MODEL_MIN_RADIUS_PX * depth / (focal_px() * BOUND_RADIUS));
}

/// The frame-space point of marker-local `l` at scale `s`.
fn local_to_world(m: Marker, s: f32, l: vec3<f32>) -> vec3<f32> {
    return m.position + s * (m.right * l.x + m.up * l.y + m.back * l.z);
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

fn quad_corner(vi: u32) -> vec2<f32> {
    // Two triangles over the unit square.
    let x = f32((0x32u >> vi) & 1u);
    let y = f32((0x2Cu >> vi) & 1u);
    return vec2<f32>(x, y);
}

/// A view ray through output pixel position `px`, in marker-local space
/// (origin `ro` in local units, unit direction `rd`) and in the world (`rd_w`).
struct LocalRay {
    ro: vec3<f32>,
    rd: vec3<f32>,
    rd_w: vec3<f32>,
}

fn local_ray(px: vec2<f32>, m: Marker, scale: f32) -> LocalRay {
    let cam = cameras[0];
    // The image is the unjittered one: the projection the renderer used is
    // shifted by the jitter.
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
    var ray: LocalRay;
    ray.rd_w = vec3<f32>(dot(c0, dir_v), dot(c1, dir_v), dot(c2, dir_v));
    let eye = -vec3<f32>(dot(c0, t), dot(c1, t), dot(c2, t));
    let rel = (eye - m.position) / scale;
    ray.ro = vec3<f32>(dot(m.right, rel), dot(m.up, rel), dot(m.back, rel));
    ray.rd = vec3<f32>(dot(m.right, ray.rd_w), dot(m.up, ray.rd_w), dot(m.back, ray.rd_w));
    return ray;
}

// ── Triangles ────────────────────────────────────────────────────────────────
// The head, the view plane and the laser are ordinary triangles transformed by
// the camera's matrix (unjittered, like the image the final output shows) and
// shaded in the fragment stage; the scene's depth only dims what it hides.

const HEAD_LON: u32 = 20u;
const HEAD_LAT: u32 = 14u;
const HEAD_VERTS: u32 = 1680u; // HEAD_LON * HEAD_LAT * 6

struct GeoOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) marker: u32,
    @location(1) local: vec3<f32>,
    @location(2) world: vec3<f32>,
    @location(3) uv: vec2<f32>,
}

/// The camera's position in frame space (from the view matrix).
fn eye_pos() -> vec3<f32> {
    let v = cameras[0].view;
    let t = v[3].xyz;
    return -vec3<f32>(dot(v[0].xyz, t), dot(v[1].xyz, t), dot(v[2].xyz, t));
}

/// Clip position of a frame-space point in the unjittered image.
fn to_clip(p: vec3<f32>) -> vec4<f32> {
    let cam = cameras[0];
    var c = cam.view_proj * vec4<f32>(p, 1.0);
    c = vec4<f32>(c.xy - cam.jitter_frame.xy * c.w, c.z, c.w);
    return c;
}

fn dead_clip() -> vec4<f32> {
    return vec4<f32>(2.0, 2.0, 0.0, 1.0);
}

/// The corner of quad cell `vi % 6` as (0|1, 0|1).
fn cell_corner(vi: u32) -> vec2<f32> {
    let k = vi % 6u;
    let x = f32((0x1Au >> k) & 1u); // 0,1,0,1,1,0 -> 0b011010
    let y = f32((0x34u >> k) & 1u); // 0,0,1,0,1,1 -> 0b110100
    return vec2<f32>(x, y);
}

/// The head's shape: a unit direction `n` pushed to an egg with a narrow jaw
/// and a nose (marker-local, looking down -Z).
fn head_point(n: vec3<f32>) -> vec3<f32> {
    var p = n * vec3<f32>(0.55, 0.66, 0.62);
    if n.y < 0.0 {
        p.x = p.x * (1.0 + 0.42 * n.y);
        p.z = p.z + 0.10 * n.y * n.y;
    }
    // The nose: a bump on the face, a little below the eyes.
    let face = max(-n.z, 0.0);
    let nose = exp(-(n.x * n.x) / 0.012 - ((n.y + 0.08) * (n.y + 0.08)) / 0.035) * face * face;
    p.z = p.z - 0.24 * nose;
    p.y = p.y - 0.06 * nose;
    return p;
}

@vertex
fn vs_head(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GeoOut {
    let m = markers[ii];
    var out: GeoOut;
    out.marker = ii;
    let cell = vi / 6u;
    let corner = cell_corner(vi);
    let lon = (f32(cell % HEAD_LON) + corner.x) / f32(HEAD_LON);
    let lat = (f32(cell / HEAD_LON) + corner.y) / f32(HEAD_LAT);
    let theta = lon * TAU;
    let phi = lat * 3.1415927;
    let n = vec3<f32>(sin(phi) * sin(theta), cos(phi), -sin(phi) * cos(theta));
    let local = head_point(n);
    let s = marker_scale(m);
    let world = local_to_world(m, s, local);
    out.local = local;
    out.world = world;
    out.uv = vec2<f32>(lon * f32(HEAD_LON), lat * f32(HEAD_LAT));
    if view_depth(world) < NEAR_DEPTH {
        out.clip = dead_clip();
    } else {
        out.clip = to_clip(world);
    }
    return out;
}

/// A line pattern's coverage: distance to the nearest integer of `v`, as a
/// line one pixel wide where `v` changes by `fw` per pixel.
fn grid_line(v: f32, fw: f32) -> f32 {
    let d = abs(fract(v + 0.5) - 0.5);
    return 1.0 - smoothstep(0.0, max(fw * 1.2, 1.0e-4), d);
}

@fragment
fn fs_head(in: GeoOut) -> @location(0) vec4<f32> {
    let m = markers[in.marker];
    let tint = to_linear(unpack_color(m.color));
    let n_w = normalize(cross(dpdx(in.world), dpdy(in.world)));
    let view_dir = normalize(eye_pos() - in.world);
    // The triangle's normal faces either way: point it at the viewer.
    let facing = dot(n_w, view_dir);
    let n = select(-n_w, n_w, facing >= 0.0);
    let ndv = clamp(abs(facing), 0.0, 1.0);
    let fresnel = pow(1.0 - ndv, 2.2);
    // The wire: lines on the latitude/longitude grid, every second one.
    let fw_u = fwidth(in.uv.x * 0.5);
    let fw_v = fwidth(in.uv.y * 0.5);
    let wire = max(grid_line(in.uv.x * 0.5, fw_u), grid_line(in.uv.y * 0.5, fw_v));
    let frost = mix(vec3<f32>(0.78, 0.9, 1.0), tint, 0.25);
    let form = 0.5 + 0.5 * clamp(dot(n, KEY_LIGHT) * 0.5 + 0.5, 0.0, 1.0);
    // Two eyes on the face, in the participant's colour.
    let q = vec2<f32>(abs(in.local.x) - 0.2, in.local.y - 0.13);
    let eye_glow = (1.0 - smoothstep(0.03, 0.075, length(q))) * select(0.0, 1.0, in.local.z < -0.3);
    var rgb = frost * form * 0.5 + mix(frost, tint, 0.4) * fresnel * 1.3 + frost * wire * 1.0;
    rgb = mix(rgb, tint * 2.2, eye_glow);
    var alpha = 0.10 + 0.55 * fresnel + 0.55 * wire + 0.8 * eye_glow;
    // The far side of the head is fainter than the near side.
    alpha = alpha * select(0.55, 1.0, facing >= 0.0);
    alpha = clamp(alpha, 0.0, 0.95) * select(HIDDEN_ALPHA, 1.0, in_front(in.clip.xy, in.clip.z));
    return vec4<f32>(encode_output(rgb), alpha);
}

// ── The view plane ──────────────────────────────────────────────────────────

@vertex
fn vs_plane(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GeoOut {
    let m = markers[ii];
    var out: GeoOut;
    out.marker = ii;
    let corner = cell_corner(vi);
    let local = vec3<f32>((corner.x * 2.0 - 1.0) * PLANE_HX, (corner.y * 2.0 - 1.0) * PLANE_HY, -PLANE_DIST);
    let world = local_to_world(m, marker_scale(m), local);
    out.local = local;
    out.world = world;
    out.uv = corner;
    out.clip = select(to_clip(world), dead_clip(), view_depth(world) < NEAR_DEPTH);
    return out;
}

@fragment
fn fs_plane(in: GeoOut) -> @location(0) vec4<f32> {
    let m = markers[in.marker];
    let tint = to_linear(unpack_color(m.color));
    let bright = mix(tint, vec3<f32>(1.0), 0.4);
    let h = in.local.xy;
    let fw = max(length(fwidth(h)), 1.0e-5);
    let inside = min(PLANE_HX - abs(h.x), PLANE_HY - abs(h.y));
    // A border two pixels wide, inside the edge.
    let border = clamp((PLANE_BORDER_PX * fw - inside) / fw + 0.5, 0.0, 1.0);
    let step = 0.22;
    let gx = grid_line(h.x / step, fwidth(h.x / step));
    let gy = grid_line(h.y / step, fwidth(h.y / step));
    let grid = max(gx, gy) * (1.0 - smoothstep(0.06, 0.12, fw));
    let sheen = 0.85 + 0.3 * clamp(h.y / PLANE_HY * 0.5 + 0.5, 0.0, 1.0);
    var rgb = tint * sheen;
    rgb = mix(rgb, bright, grid * 0.6);
    rgb = mix(rgb, bright * 1.3, border);
    var alpha = 0.24 + 0.16 * grid;
    alpha = mix(alpha, 0.95, border);
    alpha = alpha * select(HIDDEN_ALPHA, 1.0, in_front(in.clip.xy, in.clip.z));
    return vec4<f32>(encode_output(rgb), alpha);
}

// ── The laser ───────────────────────────────────────────────────────────────
// A ribbon from the plane's centre along the look direction, always facing the
// camera, a constant two pixels wide, fading with its length.

@vertex
fn vs_laser(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GeoOut {
    let m = markers[ii];
    var out: GeoOut;
    out.marker = ii;
    out.clip = dead_clip();
    let s = marker_scale(m);
    var p0 = local_to_world(m, s, vec3<f32>(0.0, 0.0, -PLANE_DIST));
    let dir = -m.back;
    var p1 = p0 + dir * (LASER_LEN * s);
    var d0 = view_depth(p0);
    var d1 = view_depth(p1);
    var u0 = 0.0;
    var u1 = 1.0;
    if d0 < NEAR_DEPTH && d1 < NEAR_DEPTH {
        return out;
    }
    if d0 < NEAR_DEPTH {
        u0 = (NEAR_DEPTH - d0) / (d1 - d0);
    } else if d1 < NEAR_DEPTH {
        u1 = (d0 - NEAR_DEPTH) / (d0 - d1);
    }
    let a = p0 + dir * (LASER_LEN * s * u0);
    let b = p0 + dir * (LASER_LEN * s * u1);
    let corner = cell_corner(vi);
    let at_b = corner.x > 0.5;
    let p = select(a, b, at_b);
    let u = select(u0, u1, at_b);
    let to_eye = normalize(eye_pos() - p);
    let side = normalize(cross(dir, to_eye));
    let half_w = LASER_HALF_WIDTH_PX * max(view_depth(p), NEAR_DEPTH) / focal_px();
    let sign = corner.y * 2.0 - 1.0;
    let world = p + side * half_w * sign * 1.5;
    out.world = world;
    out.local = vec3<f32>(u, sign, 0.0);
    out.uv = corner;
    out.clip = to_clip(world);
    return out;
}

@fragment
fn fs_laser(in: GeoOut) -> @location(0) vec4<f32> {
    let m = markers[in.marker];
    let tint = to_linear(unpack_color(m.color));
    let bright = mix(tint, vec3<f32>(1.0), 0.35);
    let u = in.local.x;
    let across = abs(in.local.y);
    let core = 1.0 - smoothstep(0.35, 0.8, across);
    let glow = 0.35 * (1.0 - across) * (1.0 - across);
    let fade = (1.0 - u) * (1.0 - u) * 0.9 + 0.05;
    var alpha = clamp(core + glow, 0.0, 1.0) * fade;
    alpha = alpha * select(HIDDEN_ALPHA, 1.0, in_front(in.clip.xy, in.clip.z));
    return vec4<f32>(encode_output(bright * (1.0 + core)), alpha);
}

// ── The name tag ────────────────────────────────────────────────────────────

struct TagOut {
    @builtin(position) clip: vec4<f32>,
    // The pixel inside the text box (x right, y down; the box is
    // label_len * TAG_ADVANCE wide and TAG_HEIGHT high), interpolated.
    @location(0) q: vec2<f32>,
    @location(1) @interpolate(flat) marker: u32,
    @location(2) @interpolate(flat) strength: f32,
}

@vertex
fn vs_tag(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> TagOut {
    let m = markers[ii];
    var out: TagOut;
    out.marker = ii;
    out.q = vec2<f32>(0.0);
    out.strength = 1.0;
    out.clip = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    if m.label_len == 0u {
        return out;
    }
    let s = marker_scale(m);
    // Above the head, whichever way the camera is turned.
    let above = m.position + vec3<f32>(0.0, 1.0, 0.0) * (0.95 * s);
    if view_depth(above) < NEAR_DEPTH {
        return out;
    }
    let anchor = project(above);
    let width = f32(m.label_len) * TAG_ADVANCE;
    let x0 = round(anchor.px.x - width * 0.5);
    let y0 = round(anchor.px.y - TAG_GAP - TAG_HEIGHT);
    out.strength = select(HIDDEN_TAG_ALPHA, 1.0, in_front(anchor.px, anchor.depth));
    let corner = quad_corner(vi);
    let size = vec2<f32>(width, TAG_HEIGHT) + vec2<f32>(2.0 * TAG_MARGIN);
    let q = corner * size - vec2<f32>(TAG_MARGIN);
    out.q = q;
    out.clip = pixel_to_clip(vec2<f32>(x0, y0) + q);
    return out;
}

/// The font's coverage of the label at text-box pixel `q`.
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

@fragment
fn fs_tag(in: TagOut) -> @location(0) vec4<f32> {
    let m = markers[in.marker];
    let q = in.q;
    let tint = unpack_color(m.color);
    let linear_tint = to_linear(tint);

    let glyph = text_coverage(m, q);
    // The halo: the text dilated by two pixels, soft, darkening what is under it.
    var halo = 0.0;
    var ring = array<vec2<f32>, 8>(
        vec2<f32>(-2.0, 0.0), vec2<f32>(2.0, 0.0), vec2<f32>(0.0, -2.0), vec2<f32>(0.0, 2.0),
        vec2<f32>(-2.0, -2.0), vec2<f32>(2.0, -2.0), vec2<f32>(-2.0, 2.0), vec2<f32>(2.0, 2.0),
    );
    for (var i = 0; i < 8; i = i + 1) {
        halo = max(halo, text_coverage(m, q + ring[i]));
    }
    // The glow: the text's colour spread over a few pixels more.
    var spread = 0.0;
    var wide = array<vec2<f32>, 4>(
        vec2<f32>(-5.0, 0.0), vec2<f32>(5.0, 0.0), vec2<f32>(0.0, -5.0), vec2<f32>(0.0, 5.0),
    );
    for (var i = 0; i < 4; i = i + 1) {
        spread += text_coverage(m, q + wide[i]);
    }
    let glow = clamp(spread * 0.25 + halo * 0.5, 0.0, 1.0) * 0.30;

    let ink = mix(linear_tint, vec3<f32>(1.0), 0.30) * 1.15;
    let dark = vec3<f32>(0.01, 0.012, 0.02);
    let halo_alpha = halo * 0.72 * (1.0 - glyph);
    // Over the halo's darkness: the glow, then the glyph.
    var rgb = dark;
    var alpha = halo_alpha;
    let glow_alpha = glow * (1.0 - glyph) * (1.0 - halo);
    rgb = (rgb * alpha + linear_tint * glow_alpha) / max(alpha + glow_alpha, 1.0e-4);
    alpha = alpha + glow_alpha;
    rgb = mix(rgb, ink, glyph);
    alpha = max(alpha, glyph);
    if alpha <= 0.002 {
        discard;
    }
    return vec4<f32>(encode_output(rgb), alpha * in.strength);
}
