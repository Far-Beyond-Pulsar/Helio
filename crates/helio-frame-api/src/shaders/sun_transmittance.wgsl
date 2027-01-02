// The sun's transmittance through the scene's media, at any point
// (`helio_frame_api::lighting::sun_transmittance`): orthographic maps along
// the sun round the camera, each texel what the media on its line towards
// the sun take from the light, as a Beer shadow map (Hillaire). Two parts of
// one texture, the media above the scene (high) and those in it (low), each
// with a near cascade and a far one to its right. Bind
// `sun_transmittance_frame` (a `SunTransmittanceFrame` uniform) and
// `sun_transmittance_map` (texture_2d<f32>, Rgba16Float).
//
// A high texel: where the medium begins along the light, its mean
// extinction, its whole optical depth, and an optical depth taken whatever
// the depth (a thin layer above everything). Its depths along the light count
// from where it enters `shell`, the sphere that holds the media: across a wide
// texel a planet's curve moves the media by more than they are thick, and seen
// from space they are too far for the texels' 16 bits. A low texel, drawn by
// its casters: minus where the media begin, where they end, nothing, and their
// whole optical depth, spread evenly in between; its depths count from its
// cascade's plane.
//
// The media that lie over the whole scene in layers (haze) need no map: what
// they leave of the sun depends on the height alone, so the frame has it at
// some heights (`SunHaze`).

// One part's maps.
struct SunMaps {
    // Their axes: right (w: 0 when the part is off, no medium; else how fast
    // the near cascade takes over from the far one, from its edge inwards, 1
    // as `SUN_EDGE_FADE` says), up (w: the part's first row in the texture)
    // and the light's direction (from the sun; w: each cascade's side in
    // texels).
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    // The near and the far cascade: centre relative to the camera (km), w
    // half the extent (km).
    near: vec4<f32>,
    far: vec4<f32>,
}

// Heights the frame has the haze's share at, the one its other heights are
// closest around, how many of them there are for each doubling of the way from
// it, and the way (m) that the first doubling adds to.
const SUN_HAZE_HEIGHTS: u32 = 129u;
const SUN_HAZE_MIDDLE: f32 = 64.0;
const SUN_HAZE_EACH_DOUBLING: f32 = 5.0;
const SUN_HAZE_METRES: f32 = 10.0;

// What the haze leaves of the sun, by height: of the light that reaches level
// ground, however often it was scattered on its way down.
struct SunHaze {
    // The way to its light (unit); w: 0 without haze.
    toward: vec4<f32>,
    // Up at the camera; w: one over how far the camera is from the middle of
    // the planet that heights are measured over (1/m), 0 over a plane.
    up: vec4<f32>,
    // x: how much higher than the camera the middle height is (m).
    middle: vec4<f32>,
    // The share (rgb) at each height, the lowest first.
    shares: array<vec4<f32>, SUN_HAZE_HEIGHTS>,
}

struct SunTransmittanceFrame {
    high: SunMaps,
    low: SunMaps,
    // The high media's sphere: centre relative to the camera, w its radius (km).
    shell: vec4<f32>,
    haze: SunHaze,
}

// A cascade is whole this share of its width inside its edge: one in 16.
const SUN_EDGE_FADE: f32 = 16.0;

// How far (km) the light has come inside `shell` at `d`; not positive where it
// has yet to enter, or never does.
fn sun_transmittance_depth(light: vec3<f32>, d: vec3<f32>) -> f32 {
    let shell = sun_transmittance_frame.shell;
    let rel = d - shell.xyz;
    let along = dot(rel, light);
    let off = rel - light * along;
    let half2 = shell.w * shell.w - dot(off, off);
    if half2 <= 0.0 { return 0.0; }
    return along + sqrt(half2);
}

// The share a texel lets through to depth `z` along the light (km).
fn sun_transmittance_texel(m: vec4<f32>, z: f32, low: bool) -> f32 {
    if low {
        // Its media end after they begin wherever there are any.
        return exp(-m.w * clamp((z + m.x) / max(m.y + m.x, 1e-6), 0.0, 1.0));
    }
    return exp(-clamp((z - m.x) * m.y, 0.0, m.z) - m.w);
}

// One cascade's light at `d` (km, relative to the camera), its texels from
// `first`: x the share let through, y how far inside the cascade `d` is (its
// uv's distance to the edge; not positive outside).
fn sun_transmittance_cascade(maps: SunMaps, d: vec3<f32>, cascade: vec4<f32>, first: vec2<i32>, low: bool) -> vec2<f32> {
    let side = maps.forward.w;
    let rel = d - cascade.xyz;
    let uv = vec2<f32>(dot(rel, maps.right.xyz), -dot(rel, maps.up.xyz)) / cascade.w * 0.5 + 0.5;
    let edge = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
    if edge <= 0.0 { return vec2<f32>(1.0, edge); }
    var z = dot(rel, maps.forward.xyz);
    if !low { z = sun_transmittance_depth(maps.forward.xyz, d); }
    let at = uv * side - 0.5;
    let f = at - floor(at);
    let last = vec2<i32>(i32(side) - 1);
    let q0 = first + clamp(vec2<i32>(floor(at)), vec2<i32>(0), last);
    let q1 = first + clamp(vec2<i32>(floor(at)) + 1, vec2<i32>(0), last);
    // Written out: FXC cannot unroll a loop over them inside a loop over lights.
    let a = sun_transmittance_texel(textureLoad(sun_transmittance_map, q0, 0), z, low);
    let b = sun_transmittance_texel(textureLoad(sun_transmittance_map, vec2<i32>(q1.x, q0.y), 0), z, low);
    let c = sun_transmittance_texel(textureLoad(sun_transmittance_map, vec2<i32>(q0.x, q1.y), 0), z, low);
    let e = sun_transmittance_texel(textureLoad(sun_transmittance_map, q1, 0), z, low);
    return vec2<f32>(mix(mix(a, b, f.x), mix(c, e, f.x), f.y), edge);
}

// One part's light at camera-relative `p` (metres): 1 while the part is off
// or outside its maps (the far one fades out at its edge, the near one into
// the far).
fn sun_transmittance_part(maps: SunMaps, p: vec3<f32>, low: bool) -> f32 {
    if maps.right.w <= 0.0 { return 1.0; }
    let d = p * 0.001;
    let first = vec2<i32>(0, i32(maps.up.w));
    let near = sun_transmittance_cascade(maps, d, maps.near, first, low);
    let inside = clamp(near.y * SUN_EDGE_FADE * maps.right.w, 0.0, 1.0);
    if inside >= 1.0 { return near.x; }
    let far = sun_transmittance_cascade(maps, d, maps.far, first + vec2<i32>(i32(maps.forward.w), 0), low);
    return mix(mix(1.0, far.x, clamp(far.y * SUN_EDGE_FADE, 0.0, 1.0)), near.x, inside);
}

// The share of the sun the media above the scene let through to
// camera-relative point `p` (metres).
fn sun_transmittance_high(p: vec3<f32>) -> f32 {
    return sun_transmittance_part(sun_transmittance_frame.high, p, false);
}

// The share of the sun the media in the scene let through to `p`.
fn sun_transmittance_low(p: vec3<f32>) -> f32 {
    return sun_transmittance_part(sun_transmittance_frame.low, p, true);
}

// How much higher than the camera camera-relative `p` (metres) is, over the
// haze's planet (`up`: `SunHaze::up`): exact, without taking one large radius from another.
fn sun_haze_rise(up: vec4<f32>, p: vec3<f32>) -> f32 {
    let twice = 2.0 * dot(p, up.xyz) + up.w * dot(p, p);
    return twice / (1.0 + sqrt(max(1.0 + up.w * twice, 0.0)));
}

// The share of the sun the haze lets through to camera-relative `p` (metres):
// 1 without any.
fn sun_transmittance_haze(p: vec3<f32>) -> vec3<f32> {
    if sun_transmittance_frame.haze.toward.w <= 0.0 { return vec3<f32>(1.0); }
    let away = sun_haze_rise(sun_transmittance_frame.haze.up, p) - sun_transmittance_frame.haze.middle.x;
    let doublings = log2(1.0 + abs(away) / SUN_HAZE_METRES);
    let last = f32(SUN_HAZE_HEIGHTS - 1u);
    let at = clamp(SUN_HAZE_MIDDLE + sign(away) * doublings * SUN_HAZE_EACH_DOUBLING, 0.0, last);
    let below = min(u32(at), SUN_HAZE_HEIGHTS - 2u);
    return mix(sun_transmittance_frame.haze.shares[below].rgb,
        sun_transmittance_frame.haze.shares[below + 1u].rgb, at - f32(below));
}

// The share of the sun every medium lets through to `p`.
fn sun_transmittance_at(p: vec3<f32>) -> vec3<f32> {
    return sun_transmittance_haze(p) * (sun_transmittance_high(p) * sun_transmittance_low(p));
}

// Whether a part's maps are along the light from direction `toward` (unit,
// to the light): they hold one light, the sun.
fn sun_transmittance_is_of(maps: SunMaps, toward: vec3<f32>) -> bool {
    return dot(-maps.forward.xyz, toward) > 0.99999;
}

// The share of the directional light from `toward` (unit, to the light) the
// media let through to `p`: 1 for any light but the sun. For what stands in
// the media. A medium that is itself among the haze or in the low part counts
// what is on its light's way by its own march, and reads the other parts alone.
fn sun_transmittance_towards(toward: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    var share = 1.0;
    if sun_transmittance_is_of(sun_transmittance_frame.high, toward) { share *= sun_transmittance_high(p); }
    if sun_transmittance_is_of(sun_transmittance_frame.low, toward) { share *= sun_transmittance_low(p); }
    if dot(sun_transmittance_frame.haze.toward.xyz, toward) <= 0.99999 { return vec3<f32>(share); }
    return share * sun_transmittance_haze(p);
}
