//!use helio_prelude
// The running mean of a moment's sub-samples, in linear HDR (see
// src/accumulate.rs), of the light: the samples' pre-exposures may differ.
// `weight` is 1 / (index + 1): the first sample replaces what was there.
// `view_info_z` is the camera's.

struct Params {
    weight: f32,
    view_info_z: u32,
}

@group(0) @binding(0) var color: texture_2d<f32>;
@group(0) @binding(1) var previous: texture_2d<f32>;
@group(0) @binding(2) var mean: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(8, 8)
fn cs_accumulate(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(mean)) {
        return;
    }
    let p = vec2<i32>(id.xy);
    var value = textureLoad(color, p, 0);
    value = vec4<f32>(helio_scene_light(value.rgb, params.view_info_z), value.a);
    if params.weight < 1.0 {
        let before = textureLoad(previous, p, 0);
        value = before + (value - before) * params.weight;
    }
    textureStore(mean, p, value);
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@group(1) @binding(0) var result: texture_2d<f32>;
@group(1) @binding(1) var<uniform> write_params: Params;

@fragment
fn fs_write_back(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let mean = textureLoad(result, vec2<i32>(position.xy), 0);
    return vec4<f32>(helio_scene_color(mean.rgb, write_params.view_info_z), mean.a);
}
