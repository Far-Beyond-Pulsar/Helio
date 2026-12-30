//!use helio_prelude
// Hi-Z pyramid builder. Downsamples depth 2x2 -> 1 (3 at an odd size's end).
//
// `main_depth` seeds level 0 from the depth texture, bound as any texture of
// floats: a compute shader reads it, where a copy costs some cards far more.
//
// Two more entry points, two reductions, one file — because the *policy* (sizes, mip
// counts, dispatch) is identical and only the reduction operator differs:
//
//   main_farthest — farthest depth in the footprint. Conservative for
//                   occlusion culling: "is this tile definitely covered?"
//                   (OcclusionCullPass, VirtualGeometryPass).
//   main_nearest  — nearest depth in the footprint. Conservative for ray
//                   marching: "could a ray hit anything in this tile?"
//                   (SsrPass).
//
// The two are not interchangeable. Marching a farthest-reduced pyramid makes
// rays tunnel through geometry, because coarse levels claim the nearest
// surface is farther away than it is.
//
// Named by meaning rather than min/max: under the engine's reversed depth
// (helio_core::depth) the farthest depth is the smallest value, and which
// operator that is belongs to the prelude, not to this pass.

struct HiZUniforms {
    src_size: vec2<u32>,
    dst_size: vec2<u32>,
}

@group(0) @binding(0) var<uniform> params:  HiZUniforms;
@group(0) @binding(1) var src_tex:          texture_2d<f32>;
@group(0) @binding(2) var dst_tex:          texture_storage_2d<r32float, write>;

/// The farthest (x) and nearest (y) depth of a destination texel's source
/// footprint: 2x2 texels, and for the last texel of an axis also the odd rest.
/// A level's size is rounded down, so without it the last column or row of an
/// odd-sized level would be in no texel above it, and a reader would miss what
/// is drawn there. A source texel `s` is thus always in destination texel
/// `min(s / 2, dst_size - 1)`.
fn reduce(dst_coord: vec2<u32>) -> vec2<f32> {
    let last = params.src_size - 1u;
    let begin = min(dst_coord * 2u, last);
    let end = select(min(begin + 1u, last), last, dst_coord + 1u == params.dst_size);
    let first = textureLoad(src_tex, vec2<i32>(begin), 0).r;
    var depth = vec2<f32>(first, first);
    for (var y = begin.y; y <= end.y; y++) {
        for (var x = begin.x; x <= end.x; x++) {
            let d = textureLoad(src_tex, vec2<i32>(vec2<u32>(x, y)), 0).r;
            depth = vec2<f32>(helio_depth_farthest(depth.x, d), helio_depth_nearest(depth.y, d));
        }
    }
    return depth;
}

@compute @workgroup_size(8, 8)
fn main_farthest(@builtin(global_invocation_id) gid: vec3<u32>) {
    if any(gid.xy >= params.dst_size) { return; }
    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(reduce(gid.xy).x, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn main_nearest(@builtin(global_invocation_id) gid: vec3<u32>) {
    if any(gid.xy >= params.dst_size) { return; }
    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(reduce(gid.xy).y, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn main_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    if any(gid.xy >= params.dst_size) { return; }
    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(textureLoad(src_tex, vec2<i32>(gid.xy), 0).r, 0.0, 0.0, 1.0));
}
