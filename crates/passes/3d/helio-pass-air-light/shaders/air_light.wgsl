//!use helio_prelude
//!use frame_media
//!use frame_air_light
//!use frame_sky
//!use sky_table
//!use surface_ambient

// The light that reaches each cell of the view's air volume from all sides
// (`helio_frame_api::air_light`): the sky and its ground at the cell's height,
// or the environment's ambient light without a sky, mixed towards what a
// source knows of the scene around the cell.

struct Environment {
    // rgb the ambient light without a sky.
    ambient: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> environment: Environment;
@group(0) @binding(2) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(3) var<uniform> sky_table: array<vec4<f32>, SKY_TABLE_VEC4S>;
@group(0) @binding(4) var source: texture_3d<f32>;
@group(0) @binding(5) var volume_out: texture_storage_3d<rgba16float, write>;

// The mean radiance over all directions at `from_camera`: a surface's
// irradiance / pi averaged over the six directions of the axes, where every
// harmonic of the first two orders cancels.
fn surroundings(from_camera: vec3<f32>) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    for (var k = 0u; k < 6u; k++) {
        var n = vec3<f32>(0.0);
        n[k >> 1u] = select(1.0, -1.0, (k & 1u) == 1u);
        sum += surface_ambient(from_camera, n, environment.ambient.rgb, true);
    }
    return sum / 6.0;
}

@compute @workgroup_size(4, 4, 4)
fn cs_air_light(@builtin(global_invocation_id) cell: vec3<u32>) {
    let size = textureDimensions(volume_out);
    if any(cell >= size) { return; }
    // A stand-in of one cell answers for nothing.
    var known = vec4<f32>(0.0);
    if all(textureDimensions(source) == size) { known = textureLoad(source, cell, 0); }
    var light = known.rgb * known.a;
    if known.a < 1.0 { light += (1.0 - known.a) * surroundings(air_light_cell(cameras[0], cell, size)); }
    textureStore(volume_out, cell, vec4<f32>(clamp(light, vec3<f32>(0.0), vec3<f32>(65504.0)), 1.0));
}
