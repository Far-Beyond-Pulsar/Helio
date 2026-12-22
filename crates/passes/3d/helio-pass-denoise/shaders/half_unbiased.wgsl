// How the denoiser's stages store what a later frame reads back. The shader
// that includes this has `params` (its size and frame) and the frame's hash.

// `v` as a half float, rounded up with probability `u` of its distance from
// the half below: the stored value's mean is `v` whatever rounding the
// hardware's conversion uses (it receives a value a half holds exactly).
// What the next frame reads back is blended by 1 / length: a conversion that
// truncates (several GPUs' storage writes) loses half a step a frame, which
// the running mean amplifies by its length (1 to 1.5% at 32 frames).
fn half_unbiased(v: f32, u: f32) -> f32 {
    let a = min(abs(v), 65504.0);
    var lo: f32;
    var hi: f32;
    if a < 6.103515625e-5 {
        // Subnormal halves: steps of 2^-24.
        lo = floor(a * 16777216.0) / 16777216.0;
        hi = lo + 1.0 / 16777216.0;
    } else {
        let bits = bitcast<u32>(a) & 0xffffe000u;
        lo = bitcast<f32>(bits);
        hi = bitcast<f32>(bits + 0x2000u);
    }
    let r = select(lo, hi, u * (hi - lo) < a - lo);
    return select(r, -r, v < 0.0);
}

// A texel's four channels rounded so, from one hash: a byte of it a channel
// (a rounding probability resolved to 1/256 of a step: a bias under 2^-19
// of the value).
fn half4(v: vec4<f32>, p: vec2<i32>, stream: u32) -> vec4<f32> {
    let h = frame_hash((u32(p.y) * params.size.x + u32(p.x)) ^ frame_hash(params.frame * 4u + stream));
    let u = (vec4<f32>(vec4<u32>(h, h >> 8u, h >> 16u, h >> 24u) & vec4<u32>(255u)) + 0.5) / 256.0;
    return vec4<f32>(half_unbiased(v.x, u.x), half_unbiased(v.y, u.y), half_unbiased(v.z, u.z),
        half_unbiased(v.w, u.w));
}
