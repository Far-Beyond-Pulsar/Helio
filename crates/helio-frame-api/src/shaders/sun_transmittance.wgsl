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

struct SunTransmittanceFrame {
    high: SunMaps,
    low: SunMaps,
    // The high media's sphere: centre relative to the camera, w its radius (km).
    shell: vec4<f32>,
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

// The share of the sun every medium lets through to `p`.
fn sun_transmittance_at(p: vec3<f32>) -> f32 {
    return sun_transmittance_high(p) * sun_transmittance_low(p);
}

// Whether a part's maps are along the light from direction `toward` (unit,
// to the light): they hold one light, the sun.
fn sun_transmittance_is_of(maps: SunMaps, toward: vec3<f32>) -> bool {
    return dot(-maps.forward.xyz, toward) > 0.99999;
}

// The share of the directional light from `toward` (unit, to the light) the
// media let through to `p`: 1 for any light but the sun.
fn sun_transmittance_towards(toward: vec3<f32>, p: vec3<f32>) -> f32 {
    var share = 1.0;
    if sun_transmittance_is_of(sun_transmittance_frame.high, toward) { share *= sun_transmittance_high(p); }
    if sun_transmittance_is_of(sun_transmittance_frame.low, toward) { share *= sun_transmittance_low(p); }
    return share;
}
