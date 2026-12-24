// The light that reaches a point of the air from all sides
// (`helio_frame_api::air_light`), as the mean radiance over all directions: a
// medium scatters `albedo * extinction * air_light_at(..)` of it per metre
// toward the eye. Needs `helio_prelude` and `frame_media` (the volume's depth
// mapping).

/// The view depth the volume's last cell ends at, metres.
const AIR_LIGHT_FAR: f32 = 4096.0;

/// The centre of cell `cell` of a volume of `size` cells seen by `camera`,
/// metres from the camera: what a volume's writer lights.
fn air_light_cell(camera: Camera, cell: vec3<u32>, size: vec3<u32>) -> vec3<f32> {
    let at = (vec3<f32>(cell) + 0.5) / vec3<f32>(size);
    let view_depth = media_view_depth_from_slice(at.z, AIR_LIGHT_FAR);
    // The jitter added back: the ray through the unjittered screen.
    let ndc = helio_uv_to_ndc(at.xy) + camera.jitter_frame.xy;
    let far = camera.view_proj_inv * vec4<f32>(ndc, 0.0, 1.0);
    let ray = normalize(far.xyz - far.w * camera.position_near.xyz);
    return ray * (view_depth / max(dot(ray, normalize(camera.forward_far.xyz)), 1e-4));
}

/// The light at unjittered screen position `uv`, `view_depth` metres deep.
fn air_light_at(volume: texture_3d<f32>, volume_sampler: sampler, uv: vec2<f32>, view_depth: f32) -> vec3<f32> {
    let w = clamp(media_slice_from_view_depth(view_depth, AIR_LIGHT_FAR), 0.0, 1.0);
    return textureSampleLevel(volume, volume_sampler, vec3<f32>(uv, w), 0.0).rgb;
}
