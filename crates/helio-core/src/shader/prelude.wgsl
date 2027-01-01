// Helio shader prelude — the canonical camera layout and the depth/G-buffer
// conventions that go with it.
//
// Prepended to any shader that opts in with the `helio_prelude` marker (the
// `MARKER` of helio_core::shader). The marker is never written out here: text
// that holds it would opt in again when a composed source is resolved.
// See helio_core::shader.
//
// This exists because every pass used to re-derive this math from scratch, and
// they drifted: the NDC y-flip was present in some shaders and absent in others,
// one pass used the OpenGL [-1,1] depth convention against a wgpu [0,1] buffer,
// and two passes "decoded" G-buffer normals that were never encoded. Each bug
// was invisible in isolation and only showed up as a wrong picture. Depth math
// is not per-pass policy, so it does not live in per-pass code.

// ── Camera ──────────────────────────────────────────────────────────────────
// Field-for-field mirror of helio_core `GpuCameraUniforms` (400 B): one per
// view the frame renders (helio_core::view).
// Shaders declare their OWN binding (the group/binding varies per pass) but must
// use this struct rather than redeclaring it:
//
//     (opt in with the helio_prelude marker)
//     @group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
//
struct Camera {
    view:           mat4x4<f32>,
    proj:           mat4x4<f32>,
    view_proj:      mat4x4<f32>,
    view_proj_inv:  mat4x4<f32>,
    /// Camera world position (xyz) + near plane (w).
    position_near:  vec4<f32>,
    /// Camera forward direction (xyz) + effect range (w) — not a clip plane,
    /// the projection has none (see Depth below).
    forward_far:    vec4<f32>,
    /// TAA jitter (xy) + frame index (z) + padding (w).
    jitter_frame:   vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    /// The view's clip plane (xyz normal, w offset, frame space): nothing on
    /// its negative side is drawn. Zero for none. See `helio_view_clipped`.
    clip_plane:     vec4<f32>,
    /// x: texture level bias (an f32's bits), y: flags (`HELIO_VIEW_MIRRORED`, `HELIO_VIEW_CLIPPED`;
    /// the bits from 16 up count camera cuts, so test flags with `&`),
    /// z: depth in views, and from bit 16 up the pre-exposure's stops
    /// (`helio_pre_exposure`), w: authored space slot plus one (0: unrestricted).
    view_info:      vec4<u32>,
}

/// The row of `cameras` what is drawn now is seen from. 0, the frame's own,
/// unless an entry point sets it: a drawer that draws through portals binds
/// their views as its cameras (`helio_portal_api::PORTAL_VIEWS`) and sets the
/// one a vertex or fragment belongs to first. Shared functions that need the
/// eye read `cameras[helio_view]`.
var<private> helio_view: u32 = 0u;

fn helio_camera_sees_space(camera: Camera, space: u32) -> bool {
    return camera.view_info.w == 0u || camera.view_info.w == space + 1u;
}

// ── Views ───────────────────────────────────────────────────────────────────
// A frame renders its camera's view and the captures its features ask for
// (a planar reflection; helio_core::view), each into its own targets. Every
// drawer draws every view it is built for with its own program; these are the
// view's facts it needs.

/// The view is mirrored (a planar reflection): front faces wind clockwise.
const HELIO_VIEW_MIRRORED: u32 = 1u;
/// The view has a clip plane (`Camera.clip_plane`).
const HELIO_VIEW_CLIPPED: u32 = 2u;

/// Whether `world_pos` (frame space) is clipped away by the view's plane.
/// Drawers call it in pipelines built for a clipped view and discard; the
/// primary view's pipelines never pay for it. `view_flags` and `clip_plane`
/// are the camera's `view_info.y` and `clip_plane`: a function taking the
/// whole `Camera` by value fails to link on Adreno drivers.
fn helio_view_clipped(view_flags: u32, clip_plane: vec4<f32>, world_pos: vec3<f32>) -> bool {
    return (view_flags & HELIO_VIEW_CLIPPED) != 0u
        && dot(clip_plane.xyz, world_pos) + clip_plane.w < 0.0;
}

// ── Pre-exposure ────────────────────────────────────────────────────────────
// The scene colour (helio_frame_api::color) holds light times the view's
// pre-exposure, a power of two near the frame's exposure, so that what is seen
// lies where a half float is precise. Light is in scene units everywhere else.
// What writes the scene colour stores `helio_scene_color`, what reads it takes
// `helio_scene_light`. `view_info_z` is the camera's `view_info.z`: like
// `helio_view_clipped`, these do not take the whole `Camera`.

/// What the scene colour holds of what the exposure shows as white, while the
/// pre-exposure follows it (`helio_frame_api::color::PreExposure::HEADROOM_EV`).
/// A pass whose maths is for the picture as shown goes by it.
const HELIO_SCENE_COLOR_WHITE: f32 = 0.125;

/// What the view's scene colour holds light times. Exact, unlike `exp2`.
fn helio_pre_exposure(view_info_z: u32) -> f32 {
    return bitcast<f32>(u32((bitcast<i32>(view_info_z) >> 16u) + 127) << 23u);
}

/// `light` as the scene colour holds it, no more than a half float does (what
/// is not a number stays that, for the readers that leave such a texel out).
fn helio_scene_color(light: vec3<f32>, view_info_z: u32) -> vec3<f32> {
    let color = light * helio_pre_exposure(view_info_z);
    return select(color, vec3<f32>(65504.0), color > vec3<f32>(65504.0));
}

/// The light a texel of the scene colour holds.
fn helio_scene_light(color: vec3<f32>, view_info_z: u32) -> vec3<f32> {
    return color / helio_pre_exposure(view_info_z);
}

// ── Hashing ─────────────────────────────────────────────────────────────────

/// PCG hash (Jarzynski and Olano, "Hash Functions for GPU Rendering", 2020):
/// 32 well mixed bits from 32. Integer math, so it is the same at any
/// magnitude and on every GPU; nest it to hash several values
/// (`helio_pcg(x + helio_pcg(y))`).
fn helio_pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

// ── Screen space ────────────────────────────────────────────────────────────

/// UV (y down, origin top-left) to NDC (y up).
///
/// The flip is the whole point. wgpu NDC has y+ up while framebuffer/UV space has
/// y+ down, so `uv * 2 - 1` is right for x and wrong for y. Getting this wrong is
/// deceptively survivable: if a shader also inverts it without the flip, the
/// round-trip is self-consistent and only the *world* position it derives is
/// mirrored — which reads as a plausible-looking but wrong image.
fn helio_uv_to_ndc(uv: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
}

/// NDC (y up) back to UV (y down). Inverse of `helio_uv_to_ndc`.
fn helio_ndc_to_uv(ndc: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

// ── Depth ───────────────────────────────────────────────────────────────────
// Reversed Z with an infinite far plane (helio_core::depth): the near plane is
// depth 1, infinity is depth 0, the buffer clears to 0 and nearer surfaces win
// with `greater`. NDC z is wgpu's [0,1], never OpenGL's [-1,1] — depth-buffer
// values go into `view_proj_inv` as-is; `depth * 2 - 1` silently skews every
// reconstructed position.
//
// Compare depths through these helpers rather than with a bare `<` or `max`:
// which of two depths is nearer is the convention's business, not the pass's.
//
// `forward_far.w` is not a clip plane. It is the range of distance-limited
// effects (froxels, fog); geometry beyond it still rasterizes.

/// Smallest depth reconstruction treats as a surface. Sky (0) would unproject
/// to w = 0; clamping to this puts it at a huge but finite distance along the
/// same view ray instead (near / 1e-12 — tens of millions of km).
const HELIO_DEPTH_MIN: f32 = 1e-12;

/// Whether a depth-buffer sample is sky: nothing was drawn there.
fn helio_is_sky(depth: f32) -> bool {
    return depth <= 0.0;
}

/// Whether depth `a` is nearer the camera than depth `b`.
fn helio_depth_is_nearer(a: f32, b: f32) -> bool {
    return a > b;
}

/// The nearer of two depths.
fn helio_depth_nearest(a: f32, b: f32) -> f32 {
    return max(a, b);
}

/// The farther of two depths.
fn helio_depth_farthest(a: f32, b: f32) -> f32 {
    return min(a, b);
}

/// Relative margin of a Hi-Z occlusion test (see `helio_hiz_occludes`).
const HELIO_HIZ_MARGIN: f32 = 1.0 / 65536.0;

/// Whether an occluder whose farthest depth over a footprint is `farthest`
/// hides a bound whose nearest point has depth `nearest`.
///
/// The margin is relative: reversed depth is `near / distance`, so a relative
/// margin is the same fraction of distance at every range, where a fixed one
/// would be kilometres wide at the horizon and nothing up close.
fn helio_hiz_occludes(farthest: f32, nearest: f32) -> bool {
    return helio_depth_is_nearer(farthest, nearest * (1.0 + HELIO_HIZ_MARGIN));
}

/// World position from a depth-buffer sample.
/// `inv_view_proj` is `cameras[0].view_proj_inv`; `depth` is the raw buffer value.
/// Sky comes back as a far point along its view ray, never as inf/NaN.
fn helio_world_from_depth(inv_view_proj: mat4x4<f32>, uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let world = inv_view_proj * vec4<f32>(helio_uv_to_ndc(uv), max(depth, HELIO_DEPTH_MIN), 1.0);
    return world.xyz / world.w;
}

/// Raw depth to positive view-space depth (distance along the view axis).
///
/// `proj` is `cameras[0].proj`. Inverts only the projection's own z and w
/// rows, so it needs no near/far pair kept in sync with it and holds for
/// perspective (finite or infinite) and orthographic projections, reversed or
/// standard. Sky reads as a huge but finite distance.
fn helio_view_depth(proj: mat4x4<f32>, depth: f32) -> f32 {
    let d = max(depth, HELIO_DEPTH_MIN);
    return (proj[3][2] - d * proj[3][3]) / (proj[2][2] - d * proj[2][3]);
}

// ── Packings ────────────────────────────────────────────────────────────────
// The frame's 32-bit encodings of a direction and of a radiance, shared by the
// G-buffer's targets and the ray streams' rows.

// A unit vector in 32 bits (octahedral, 16 bits an axis). A vector along an
// axis keeps its zeros, so two square faces stay square to each other; no
// vector packs to zero, which a target nothing drew holds.
fn scene_pack_unit(n: vec3<f32>) -> u32 {
    var p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-20);
    if n.z < 0.0 {
        p = (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    }
    return pack2x16snorm(p) ^ 0x80008000u;
}

fn scene_unpack_unit(p: u32) -> vec3<f32> {
    let e = unpack2x16snorm(p ^ 0x80008000u);
    var n = vec3<f32>(e, 1.0 - abs(e.x) - abs(e.y));
    let fold = max(-n.z, 0.0);
    n.x += select(fold, -fold, n.x >= 0.0);
    n.y += select(fold, -fold, n.y >= 0.0);
    return normalize(n);
}

// Linear radiance in 32 bits (RGB9E5: 9 bits a channel, a shared 5-bit
// exponent), up to 65408.
fn scene_pack_radiance(c: vec3<f32>) -> u32 {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(65408.0));
    let most = max(v.r, max(v.g, v.b));
    var e = clamp(floor(log2(max(most, 1e-10))) + 1.0, -15.0, 16.0);
    // The largest channel rounding up to 512 takes the next exponent.
    if floor(most * exp2(9.0 - e) + 0.5) >= 512.0 {
        e += 1.0;
    }
    let q = vec3<u32>(floor(v * exp2(9.0 - e) + 0.5));
    return q.r | (q.g << 9u) | (q.b << 18u) | (u32(e + 15.0) << 27u);
}

fn scene_unpack_radiance(p: u32) -> vec3<f32> {
    let scale = exp2(f32(p >> 27u) - 24.0);
    return vec3<f32>(f32(p & 511u), f32((p >> 9u) & 511u), f32((p >> 18u) & 511u)) * scale;
}

// ── G-buffer ────────────────────────────────────────────────────────────────

/// The shading normal a texel of the G-buffer's normal target (R32Uint) holds:
/// `scene_pack_unit`'s, in the frame's space. Every reader decodes it here.
fn helio_gbuffer_normal(texel: vec4<u32>) -> vec3<f32> {
    return scene_unpack_unit(texel.x);
}

/// Whether a normal texel was drawn (the target clears to zero, which no
/// normal packs to).
fn helio_gbuffer_has_normal(texel: vec4<u32>) -> bool {
    return texel.x != 0u;
}

// Surface tags (`helio_frame_api::gbuffer::SURFACE`). The surface channel
// (Rg16Float) holds a tag (x < 0) saying what the lighting must know about a
// surface, or the payload one feature requested for the graph (x >= 0, which
// that feature reads). A tag is two facts: x how the surface was placed
// (-1 drawn where it is, -2 - remap drawn through a rigid map, such as a
// portal chain, whose content the lighting shades back in its own space
// through `helio_frame_api::lighting::VIEW_REMAPS[remap]`), y its kind
// (plain, own occlusion, traced). Drawers write a kind through
// `gbuffer_remap_tag` when they draw through a remap; readers test through
// the predicates below. Nothing writes or compares a raw tag value.

/// An ordinary surface with no payload.
const GBUFFER_TAG_PLAIN: vec2<f32> = vec2<f32>(-1.0, -1.0);
/// Dense geometry that carries its own occlusion (a meadow's blades): its
/// many thin layers fill a screen-space AO kernel and would turn whole fields
/// black, so the lighting applies none.
const GBUFFER_TAG_OWN_OCCLUSION: vec2<f32> = vec2<f32>(-1.0, -1.5);
/// A surface a drawer traced rather than rasterized (a voxel terrain), with
/// its occlusion its own: no screen-space AO (a coarse lattice's edges
/// overwhelm the kernel at distance). Debug views of the visible surface's
/// source show it as traced.
const GBUFFER_TAG_TRACED: vec2<f32> = vec2<f32>(-1.0, -2.0);

/// The highest remap a tag carries (Rg16Float holds integers exactly to
/// 2048).
const GBUFFER_MAX_REMAP: u32 = 2045u;

/// Tag `tag` (one of the kinds above) for a surface drawn through remap
/// `remap` (`helio_frame_api::lighting::VIEW_REMAPS`).
fn gbuffer_remap_tag(remap: u32, tag: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(-2.0 - f32(min(remap, GBUFFER_MAX_REMAP)), tag.y);
}

/// Whether a surface texel holds the requested payload rather than a tag.
fn gbuffer_has_payload(surface: vec2<f32>) -> bool {
    return surface.x >= 0.0;
}

/// Whether a surface texel is of kind `tag` (however it was placed).
fn gbuffer_tagged(surface: vec2<f32>, tag: vec2<f32>) -> bool {
    return surface.x < 0.0 && surface.y == tag.y;
}

/// Whether the surface's occlusion is its own: the lighting adds no
/// screen-space AO.
fn gbuffer_own_occlusion(surface: vec2<f32>) -> bool {
    return gbuffer_tagged(surface, GBUFFER_TAG_TRACED)
        || gbuffer_tagged(surface, GBUFFER_TAG_OWN_OCCLUSION);
}

/// The remap a pixel's surface was drawn through, or -1 (drawn where it is:
/// a plain tag, a payload or nothing).
fn gbuffer_remap_of(surface: vec2<f32>) -> i32 {
    if surface.x < -1.5 {
        return min(i32(round(-2.0 - surface.x)), i32(GBUFFER_MAX_REMAP));
    }
    return -1;
}

// Frame contracts in helio_frame_api::lighting: one rigid matrix and one
// packed coordinate-space slot for each G-buffer remap.
alias HelioViewRemaps = array<mat4x4<f32>, 1024>;
alias HelioViewRemapSpaces = array<vec4<u32>, 256>;

// ── Volumetric scattering ───────────────────────────────────────────────────

const HELIO_PI: f32 = 3.14159265359;

/// Henyey-Greenstein phase function.
///
/// `cos_theta` is `dot(ray_dir, dir_to_light)` — 1.0 when looking straight down
/// the light's path toward it. `g` in (-1, 1): 0 isotropic, >0 forward-scattering
/// (the bright halo around a low sun), <0 back-scattering. |g| = 1 is a
/// singularity — the caller is expected to have clamped.
fn helio_hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = 1.0 + g2 - 2.0 * g * cos_theta;
    return (1.0 - g2) / (4.0 * HELIO_PI * pow(max(denom, 1e-4), 1.5));
}
