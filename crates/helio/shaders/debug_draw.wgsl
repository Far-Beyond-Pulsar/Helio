//!use helio_prelude
struct DebugCamera {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> debug_camera: DebugCamera;
// x: the camera's `view_info.z` where the target is the scene colour, which
// holds light times its pre-exposure; 0 where it is the output.
@group(0) @binding(1) var<uniform> target_info: vec4<u32>;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
}

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vs_main(input: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip_position = debug_camera.view_proj * vec4<f32>(input.position, 1.0);
    out.color = input.color;
    return out;
}

@fragment
fn fs_main(input: VertexOut) -> @location(0) vec4<f32> {
    return vec4<f32>(helio_scene_color(input.color.rgb, target_info.x), input.color.a);
}
