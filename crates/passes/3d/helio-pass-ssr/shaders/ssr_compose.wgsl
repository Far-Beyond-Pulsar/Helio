//!use helio_prelude
//!use frame_surface
//!use frame_indirect_specular
@group(0) @binding(0) var<storage,read> cameras: array<Camera,2>;
@group(1) @binding(0) var normals: texture_2d<u32>;
@group(1) @binding(1) var orm: texture_2d<f32>;
@group(1) @binding(2) var specular: texture_2d<u32>;
@group(1) @binding(3) var depth: texture_depth_2d;
@group(1) @binding(4) var reflection: texture_2d<f32>;
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p=array<vec2<f32>,3>(vec2<f32>(-1.0,-1.0),vec2<f32>(3.0,-1.0),vec2<f32>(-1.0,3.0));
    return vec4<f32>(p[i],0.0,1.0);
}
@fragment fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let p=vec2<i32>(position.xy);
    let d=textureLoad(depth,p,0);
    if helio_is_sky(d) { discard; }
    let uv=position.xy/vec2<f32>(textureDimensions(depth));
    // The trace at this pixel, premultiplied (the frame's reconstruction).
    let premul=indirect_specular_at(reflection,uv).rgb;
    let n=textureLoad(normals,p,0);
    let orm_texel=textureLoad(orm,p,0);
    let f0=clamp(surface_unpack_f0(textureLoad(specular,p,0).x),vec3<f32>(0.0),vec3<f32>(0.999));
    let world=helio_world_from_depth(cameras[0].view_proj_inv,uv,d);
    let v=normalize(cameras[0].position_near.xyz-world);
    let ndv=max(dot(helio_gbuffer_normal(n),v),0.0);
    let f=f0+(max(vec3<f32>(1.0-orm_texel.g),f0)-f0)*pow(1.0-ndv,5.0);
    return vec4<f32>(helio_scene_color(premul*f*clamp(orm_texel.r,0.0,1.0),cameras[0].view_info.z),0.0);
}
