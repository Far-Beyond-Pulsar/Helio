// What a pass keeps in half floats and blends with again next frame
// (`helio_frame_api::sampling`, `//!use frame_half`, with
// `//!use frame_hash`).

// `v` as a half float, rounded up with probability `u` of its distance from
// the half below: the stored value's mean is `v` whatever rounding the
// hardware's conversion uses (it receives a value a half holds exactly).
// A running mean reads back what it stored and moves it by 1 / length: a
// conversion that truncates (several GPUs' storage writes) loses half a step
// a frame, which the mean amplifies by its length (1 to 1.5 % at 32 frames).
fn frame_half(v: f32, u: f32) -> f32 {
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

// A texel's four channels rounded so, from a hash of the texel, the frame and
// what is stored: a byte of it a channel (a rounding probability resolved to
// 1/256 of a step: a bias under 2^-19 of the value).
fn frame_half4(v: vec4<f32>, hash: u32) -> vec4<f32> {
    let bytes = vec4<u32>(hash, hash >> 8u, hash >> 16u, hash >> 24u) & vec4<u32>(255u);
    let u = (vec4<f32>(bytes) + 0.5) / 256.0;
    return vec4<f32>(frame_half(v.x, u.x), frame_half(v.y, u.y), frame_half(v.z, u.z), frame_half(v.w, u.w));
}
