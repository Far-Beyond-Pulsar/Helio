// Reading the frame's indirect diffuse (`helio_frame_api::lighting::
// INDIRECT_DIFFUSE`), `//!use frame_indirect_diffuse`.

// A pixel's element: rgb the indirect irradiance over pi there, w how much it
// holds the pixel.
fn indirect_diffuse_unpack(e: vec2<u32>) -> vec4<f32> {
    let ba = unpack2x16float(e.y);
    return vec4<f32>(unpack2x16float(e.x), ba.x, clamp(ba.y, 0.0, 1.0));
}
