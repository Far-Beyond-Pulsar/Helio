// What a G-buffer drawer writes into the motion target
// (`helio_frame_api::gbuffer::MOTION_SNIPPET`, `//!use frame_motion`). It takes
// the camera's `proj` and `view`, not the `Camera`: a function taking that
// struct by value fails to link on Adreno drivers.

// How far off the target, in half its size from its middle, last frame's pixel
// is at most: past the edge (1), so no history is there, and finite in FP16.
const GBUFFER_MOTION_REACH: f32 = 4.0;

// The pixel `prev_clip` was at on a `screen`-pixel target. A point beside or
// behind last frame's camera was on none, and dividing by its w (zero, or
// negative) gives no number or a mirrored pixel that can lie on the target,
// whose history is another surface's: it is put off the target instead, on the
// side it left by.
fn gbuffer_previous_pixel(prev_clip: vec4<f32>, screen: vec2<f32>) -> vec2<f32> {
    let w = max(prev_clip.w, max(abs(prev_clip.x), abs(prev_clip.y)) / GBUFFER_MOTION_REACH);
    var ndc = vec2<f32>(GBUFFER_MOTION_REACH);
    if w > 0.0 { ndc = prev_clip.xy / w; }
    return vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * screen;
}

// The motion of the surface point drawn at `pixel` (fragment position) with
// depth `depth` at `world` (frame space), which `prev_clip` projects last
// frame, on a `screen`-pixel target. `moving`: 1 for geometry that moves by
// itself.
//
// xy: pixels moved. z: the view depth the depth buffer's value loses to
// rounding (only that error is stored in FP16, not the depth itself, which
// keeps contact-scale precision at distance). w: 2 when z is valid, plus
// `moving` (static geometry leaves its camera motion to TSR, which derives it
// from depth at full precision).
fn gbuffer_motion(proj: mat4x4<f32>, view: mat4x4<f32>, pixel: vec2<f32>, depth: f32, world: vec3<f32>, prev_clip: vec4<f32>, screen: vec2<f32>, moving: u32) -> vec4<f32> {
    let prev_pixel = gbuffer_previous_pixel(prev_clip, screen);
    let p = proj;
    var residual = 0.0;
    var valid = 0.0;
    if abs(p[2].w) == 1.0 && p[3].w == 0.0 && p[0].y == 0.0 && p[1].x == 0.0
        && p[0].z == 0.0 && p[1].z == 0.0 && p[0].w == 0.0 && p[1].w == 0.0
        && p[3].x == 0.0 && p[3].y == 0.0 {
        let reconstructed_z = p[3].z / (p[2].w * depth - p[2].z);
        let actual_z = (view * vec4<f32>(world, 1.0)).z;
        residual = actual_z - reconstructed_z;
        valid = select(0.0, 2.0, abs(residual) < 60000.0);
        residual = select(0.0, residual, valid == 2.0);
    }
    return vec4<f32>(pixel - prev_pixel, residual, valid + f32(moving));
}
