// The frame's sampling masks (`helio_frame_api::sampling`,
// `//!use frame_sampling`, with `//!use frame_hash`): spatiotemporal blue
// noise (Wolfe et al., "Spatiotemporal Blue Noise Masks", EGSR 2022), a
// scalar mask and a vec2 mask of FRAME_SAMPLING_SIZE^2 texels over
// FRAME_SAMPLING_FRAMES frames. A frame's texels are blue noise across the
// screen and a texel's values are blue noise over the frames, so a
// denoiser's few frames and few neighbours average a sample's error away
// faster than white noise's.
//
// A shader that opts in binds, under these names, what the spine publishes
// (`sampling::SCALAR`, `sampling::VECTOR`; no stand-in: a view without them
// does not build):
//   frame_sampling_scalar: texture_2d_array<u32>   (R8Uint)
//   frame_sampling_vec2:   texture_2d_array<u32>   (Rg8Uint)
//
// `frame_sample1(pixel, frame, dimension)` and `frame_sample2(...)` read the
// masks at a pixel and frame for one dimension of a sample (a light's
// choice, a point on it, a direction): each dimension reads the masks at its
// own toroidal offset in space and time (Wolfe et al.'s decorrelation), and
// every FRAME_SAMPLING_FRAMES frames the offsets move, so no pixel repeats
// its sequence. Values are in (0, 1): a byte b reads as (b + 0.5) / 256.

const FRAME_SAMPLING_SIZE: u32 = 128u;
const FRAME_SAMPLING_FRAMES: u32 = 64u;
const FRAME_SAMPLING_VERSION: u32 = 1u;

// Where dimension `dimension` of pixel `pixel` at frame `frame` reads: x, y
// a texel, z a layer. The offsets wrap at the masks' sizes, both powers of
// two, so a sum past 2^32 wraps to the same texel.
fn frame_sampling_texel(pixel: vec2<u32>, frame: u32, dimension: u32) -> vec3<u32> {
    let offset = frame_hash3(vec3<u32>(dimension, frame / FRAME_SAMPLING_FRAMES, FRAME_SAMPLING_VERSION));
    return vec3<u32>(
        (pixel.x + offset.x) % FRAME_SAMPLING_SIZE,
        (pixel.y + offset.y) % FRAME_SAMPLING_SIZE,
        (frame + offset.z) % FRAME_SAMPLING_FRAMES,
    );
}

// One number in (0, 1).
fn frame_sample1(pixel: vec2<u32>, frame: u32, dimension: u32) -> f32 {
    let t = frame_sampling_texel(pixel, frame, dimension);
    let b = textureLoad(frame_sampling_scalar, vec2<i32>(t.xy), i32(t.z), 0).r;
    return (f32(b) + 0.5) / 256.0;
}

// A point in (0, 1)^2, its two numbers stratified together.
fn frame_sample2(pixel: vec2<u32>, frame: u32, dimension: u32) -> vec2<f32> {
    let t = frame_sampling_texel(pixel, frame, dimension);
    let b = textureLoad(frame_sampling_vec2, vec2<i32>(t.xy), i32(t.z), 0).rg;
    return (vec2<f32>(b) + 0.5) / 256.0;
}
