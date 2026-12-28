// How the denoiser's stages store what a later frame reads back: without a
// rounding bias (`frame_half4`). The shader that includes this has `params`
// (its size and frame), `//!use frame_hash` and `//!use frame_half`.
fn half4(v: vec4<f32>, p: vec2<i32>, stream: u32) -> vec4<f32> {
    return frame_half4(v, frame_hash((u32(p.y) * params.size.x + u32(p.x)) ^ frame_hash(params.frame * 4u + stream)));
}
