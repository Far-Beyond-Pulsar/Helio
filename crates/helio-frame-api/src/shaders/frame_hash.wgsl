// The frame's hash (`helio_frame_api::sampling`, `//!use frame_hash`): the
// one integer hash for what is not per pixel (a ray's seed, a cell's jitter,
// a path's numbers, a lattice's gradients). PCG's output permutation and its
// 2-, 3- and 4-dimensional forms (Jarzynski and Olano, "Hash Functions for
// GPU Rendering", JCGT 2020): every input bit reaches every output bit, at a
// few multiplies. Per-pixel sampling reads the frame's blue-noise masks
// instead (`//!use frame_sampling`). The Rust mirrors are
// `helio_frame_api::sampling::{hash, hash2, hash3, hash4, unit}`.

// PCG-RXS-M-XS of one word.
fn frame_hash(x: u32) -> u32 {
    let state = x * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// pcg2d: two words, each output depending on both inputs.
fn frame_hash2(input: vec2<u32>) -> vec2<u32> {
    var v = input * 1664525u + vec2<u32>(1013904223u);
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    return v;
}

// pcg3d.
fn frame_hash3(input: vec3<u32>) -> vec3<u32> {
    var v = input * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> vec3<u32>(16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// pcg4d.
fn frame_hash4(input: vec4<u32>) -> vec4<u32> {
    var v = input * 1664525u + 1013904223u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    v ^= v >> vec4<u32>(16u);
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    return v;
}

// A hash as a number in [0, 1): its top 24 bits.
fn frame_unit(h: u32) -> f32 {
    return f32(h >> 8u) * (1.0 / 16777216.0);
}
