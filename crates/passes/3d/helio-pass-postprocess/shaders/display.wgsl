// What the tone map and the display encoder share: the sRGB curve and the
// dither's pattern. Concatenated by `lib.rs`.

fn srgb_encode(c: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3<f32>(0.0031308));
}

fn srgb_decode(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

// The pattern is interleaved gradient noise (Jimenez, "Next Generation Post
// Processing in Call of Duty: Advanced Warfare", SIGGRAPH 2014), whose neighbours
// differ as much as they can, read elsewhere for each channel. It is the same in
// every frame, so a picture at rest rests.
fn dither_offsets(position: vec2<f32>) -> vec3<f32> {
    let along = dot(position, vec2<f32>(0.06711056, 0.00583715)) + vec3<f32>(0.0, 0.381966, 0.763932);
    // Short of the half, where the output's own rounding decides.
    return (fract(52.9829189 * fract(along)) - 0.5) * 0.998;
}
