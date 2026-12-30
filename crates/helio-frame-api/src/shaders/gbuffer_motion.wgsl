// What a G-buffer drawer writes into the motion target
// (`helio_frame_api::gbuffer::MOTION_SNIPPET`, `//!use frame_motion`). It takes
// the camera's `proj`, not the `Camera`: a function taking that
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

// The view depth that `clip`, a clip position by a projection whose depth terms
// are `proj`'s, was projected from. Zero or less: beside or behind the camera.
fn gbuffer_clip_view_depth(proj: mat4x4<f32>, clip: vec4<f32>) -> f32 {
    // A perspective's w is linear in the view depth, an orthographic one's z.
    if proj[2].w != 0.0 { return (proj[3].w - clip.w) / proj[2].w; }
    return (proj[3].z - clip.z) / proj[2].z;
}

// The most metres a view depth's change is stored as: finite in FP16.
const GBUFFER_MOTION_DEPTH: f32 = 60000.0;

// The motion of a surface point drawn at `pixel` (fragment position) and
// `view_depth`, which `prev_clip` projects last frame, from `prev_view_depth`,
// on a `screen`-pixel target. `moving`: 1 for geometry that moves by itself.
//
// xy: pixels moved. z: metres its view depth grew by. Each is this frame's
// less last frame's, so what is read here less it is what was there. w: 2, a
// drawer wrote this, plus `moving` (static geometry leaves its camera motion to
// the reader, which derives it from depth at full precision).
fn gbuffer_motion_from(pixel: vec2<f32>, view_depth: f32, prev_clip: vec4<f32>, prev_view_depth: f32, screen: vec2<f32>, moving: u32) -> vec4<f32> {
    let grew = clamp(view_depth - prev_view_depth, -GBUFFER_MOTION_DEPTH, GBUFFER_MOTION_DEPTH);
    return vec4<f32>(pixel - gbuffer_previous_pixel(prev_clip, screen), grew, 2.0 + f32(moving));
}

// `gbuffer_motion_from` for a point drawn with depth `depth` by the camera's
// `proj`, whose depth terms last frame's projection shares.
fn gbuffer_motion(proj: mat4x4<f32>, pixel: vec2<f32>, depth: f32, prev_clip: vec4<f32>, screen: vec2<f32>, moving: u32) -> vec4<f32> {
    return gbuffer_motion_from(pixel, helio_view_depth(proj, depth), prev_clip, gbuffer_clip_view_depth(proj, prev_clip), screen, moving);
}
