// The visibility signal (`helio_frame_api::denoise::VISIBILITY_SNIPPET`,
// `//!use frame_denoise_visibility`): a producer's sample and a reader's
// decode, the same for the signal as traced and as filtered.

// Blocker distance meaning "unoccluded" (past f16::MAX).
const DENOISE_VISIBILITY_MISS: f32 = 65504.0;
// Conservative finite blocker distance when a far-field occluder blocks a ray
// without reporting an exact hit distance (never map to `DENOISE_VISIBILITY_MISS`).
const DENOISE_VISIBILITY_FAR: f32 = 256.0;
// A pixel that says nothing of the light (the sky, a surface facing away):
// filtering takes nothing from it.
const DENOISE_VISIBILITY_NONE: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, -1.0);

// The share of the light that arrives, per channel (all of it where the pixel
// holds none).
fn denoise_visibility(signal: vec4<f32>) -> vec3<f32> {
    return select(saturate(signal.rgb), vec3<f32>(1.0), signal.w < 0.0);
}
