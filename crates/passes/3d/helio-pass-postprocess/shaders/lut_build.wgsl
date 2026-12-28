// LUT builder (the post settings' `GpuPostProcessUniforms` come from
// `post_settings.wgsl`, the grade from `grading.wgsl`: `with_grading`).

@group(0) @binding(0) var<uniform> postprocess: GpuPostProcessUniforms;
@group(0) @binding(1) var lut_output: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(lut_output);
    if any(gid >= size) { return; }
    let graded = grade_wheels(grading_lut_color(gid, f32(size.x)));
    textureStore(lut_output, vec3<i32>(gid), vec4<f32>(graded, 1.0));
}
