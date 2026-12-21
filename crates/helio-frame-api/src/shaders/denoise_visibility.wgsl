// The visibility signal (`helio_frame_api::denoise::VISIBILITY_SNIPPET`,
// `//!use frame_denoise_visibility`): a producer's running (S, U, d) samples
// and a reader's S / U decode.

// Blocker distance meaning "unoccluded" (past f16::MAX).
const DENOISE_VISIBILITY_MISS: f32 = 65504.0;
// Conservative finite blocker distance when a far-field occluder blocks a ray
// without reporting an exact hit distance (never map to `DENOISE_VISIBILITY_MISS`).
const DENOISE_VISIBILITY_FAR: f32 = 256.0;

// Filtered visibility ratio `S / U` in [0, 1] (`1.0` when `U <= 0`).
// `U <= 0.0` (e.g. `(0.0, 0.0, DENOISE_VISIBILITY_MISS, 1.0)`) also marks
// backface-culled, sky, or invalid taps excluded from denoiser pooling and
// spatial/temporal filtering.
fn denoise_visibility_ratio(out0: vec4<f32>) -> f32 {
    if out0.y <= 0.0 {
        return 1.0;
    }
    return saturate(out0.x / out0.y);
}

// The samples' worth behind the denoiser's output (below 0: none yet).
fn denoise_visibility_samples(out0: vec4<f32>) -> f32 {
    return out0.w;
}

// A pass-through signal's ratio at the traced texel.
fn denoise_visibility_input(signal0: vec4<f32>) -> f32 {
    return denoise_visibility_ratio(signal0);
}
