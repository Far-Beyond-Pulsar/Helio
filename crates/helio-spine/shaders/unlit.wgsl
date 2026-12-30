//!use helio_prelude
// The lighting model's stand-in: every covered pixel of the G-buffer as
// its albedo plus its emission, over the background.

@group(0) @binding(0) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(1) var gbuf_emissive: texture_2d<u32>;
@group(0) @binding(2) var gbuf_depth: texture_depth_2d;
@group(0) @binding(3) var<storage, read> cameras: array<Camera, 2>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(pos[vi], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(position.xy);
    if helio_is_sky(textureLoad(gbuf_depth, pixel, 0)) {
        discard;
    }
    let albedo = textureLoad(gbuf_albedo, pixel, 0).rgb;
    let emissive = scene_unpack_radiance(textureLoad(gbuf_emissive, pixel, 0).x);
    return vec4<f32>(helio_scene_color(albedo + emissive, cameras[0].view_info.z), 1.0);
}
