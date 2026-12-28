// The colour grade both the tone map (`postprocess.wgsl`, without a LUT) and
// the LUT it reads otherwise (`lut_build.wgsl`) apply, and where a colour is
// in that LUT. Inserted into both by `with_grading`; `postprocess` is theirs.

// Colour turned by `shift_deg` around the grey axis, luminance (Rec. 709)
// kept: the Filter Effects specification's `hueRotate` matrix, by columns.
// Greys stay as they are.
fn hue_shift_rgb(c: vec3<f32>, shift_deg: f32) -> vec3<f32> {
    if abs(shift_deg) < 0.001 { return c; }
    let angle = radians(shift_deg);
    let cos_a = cos(angle);
    let sin_a = sin(angle);
    let m = mat3x3<f32>(
        vec3<f32>(0.213 + 0.787 * cos_a - 0.213 * sin_a, 0.213 - 0.213 * cos_a + 0.143 * sin_a, 0.213 - 0.213 * cos_a - 0.787 * sin_a),
        vec3<f32>(0.715 - 0.715 * cos_a - 0.715 * sin_a, 0.715 + 0.285 * cos_a + 0.140 * sin_a, 0.715 - 0.715 * cos_a + 0.715 * sin_a),
        vec3<f32>(0.072 - 0.072 * cos_a + 0.928 * sin_a, 0.072 - 0.072 * cos_a - 0.283 * sin_a, 0.072 + 0.928 * cos_a + 0.072 * sin_a),
    );
    return m * c;
}

fn apply_lift_gamma_gain(c: vec3<f32>) -> vec3<f32> {
    // Lift/Gamma/Gain colour wheels
    // shadows = c * (1 - lift) + lift  (lift shifts shadows)
    // midtones = pow(c, gamma)
    // highlights = c * gain
    let lift  = postprocess.lift_color;
    let gamma = postprocess.gamma_color;
    let gain  = postprocess.gain_color;
    var result = c * (vec3<f32>(1.0) - lift) + lift;
    result = pow(max(result, vec3<f32>(0.0)), gamma + vec3<f32>(1.0));
    return result * gain;
}

// The wheels at their full strength: the hue shift, then lift/gamma/gain.
fn grade_wheels(c: vec3<f32>) -> vec3<f32> {
    return apply_lift_gamma_gain(hue_shift_rgb(c, postprocess.hue_shift));
}

// A LUT's first and last texels hold the graded 0 and 1 (as a `.cube` file's
// entries do), so black and white are exact and nothing between is moved.
fn grading_lut_uvw(c: vec3<f32>, size: f32) -> vec3<f32> {
    return (clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)) * (size - 1.0) + 0.5) / size;
}

fn grading_lut_color(texel: vec3<u32>, size: f32) -> vec3<f32> {
    return vec3<f32>(texel) / max(size - 1.0, 1.0);
}
