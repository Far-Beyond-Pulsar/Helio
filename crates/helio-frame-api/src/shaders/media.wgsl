// The frame's integrated participating medium (`helio_frame_api::media`):
// the grid's depth mapping, which the publisher writes slices by and every
// reader samples by, and how a surface is seen through it. A mismatch does
// not error, it puts the medium at the wrong distance: hence here, once.
//
// The grid is a view-space 3D texture with exponentially spaced depth
// slices, dense near the camera, sparse far away. Its X and Y are the
// unjittered screen.

/// Near plane of the grid. Deliberately not the camera's near plane:
/// exponential spacing from 0.1 m would spend most slices within a couple of
/// metres of the camera and leave almost none for the distance the medium is
/// read at.
const MEDIA_NEAR: f32 = 0.5;

/// The distance from which a layer's surface is the sky, metres
/// (`helio_frame_api::media::LAYER_FAR`).
const MEDIA_LAYER_FAR: f32 = 60000.0;

/// View depth (not radial distance) to the grid's normalized depth in
/// [0, 1], for a grid reaching `far`.
fn media_slice_from_view_depth(view_depth: f32, far: f32) -> f32 {
    let d = max(view_depth, MEDIA_NEAR);
    return log(d / MEDIA_NEAR) / log(max(far, MEDIA_NEAR * 2.0) / MEDIA_NEAR);
}

/// Normalized grid depth in [0, 1] to view depth. Inverse of the above.
fn media_view_depth_from_slice(slice_norm: f32, far: f32) -> f32 {
    return MEDIA_NEAR * pow(max(far, MEDIA_NEAR * 2.0) / MEDIA_NEAR, slice_norm);
}

/// The grid's texture `w` coordinate for a surface at `view_depth`, with
/// `slices` slices: each slice holds its cumulative value at its far face,
/// so the coordinate is offset half a slice for texel-centre sampling.
fn media_grid_w(view_depth: f32, far: f32, slices: u32) -> f32 {
    return clamp(media_slice_from_view_depth(view_depth, far) - 0.5 / f32(slices), 0.0, 1.0);
}

/// A surface of radiance `surface` seen through a grid sample `medium`
/// (`rgb` in-scattered light, `a` transmittance).
fn media_seen(surface: vec3<f32>, medium: vec4<f32>) -> vec3<f32> {
    return surface * clamp(medium.a, 0.0, 1.0) + max(medium.rgb, vec3<f32>(0.0));
}

/// The medium between the eye and a point of pixel `pixel`, `view_depth` deep
/// and `distance` away along its ray, as `media_seen` takes it.
///
/// Behind the first layer of the pixel, or behind every one (`front`, `reach`:
/// `helio_frame_api::media::MediaFront`), it is the layers' own picture and the
/// soft medium behind them; before the first, the soft medium alone. Where more
/// layers stand between the first and the last, only `grid`, which holds them
/// all in froxels, tells those apart.
fn media_before(
    grid: texture_3d<f32>, soft: texture_3d<f32>, grid_sampler: sampler, far: f32,
    front: texture_2d_array<f32>, reach: texture_2d<f32>,
    pixel: vec2<i32>, uv: vec2<f32>, view_depth: f32, distance: f32,
) -> vec4<f32> {
    let slices = textureDimensions(grid).z;
    let w = media_grid_w(view_depth, far, slices);
    let p = min(pixel, vec2<i32>(textureDimensions(reach)) - 1);
    let layers = textureLoad(reach, p, 0).xy;
    let past_all = distance >= abs(layers.y);
    if layers.x <= 0.0 || (layers.y < 0.0 && distance >= layers.x && !past_all) {
        return textureSampleLevel(grid, grid_sampler, vec3<f32>(uv, w), 0.0);
    }
    let has_soft = textureDimensions(soft).z > 1u;
    var here = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if has_soft { here = textureSampleLevel(soft, grid_sampler, vec3<f32>(uv, w), 0.0); }
    if distance < layers.x { return here; }
    var last = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if has_soft {
        let stands = select(layers.x, abs(layers.y), past_all);
        let last_w = media_grid_w(stands * view_depth / max(distance, 1e-4), far, slices);
        last = textureSampleLevel(soft, grid_sampler, vec3<f32>(uv, last_w), 0.0);
    }
    let seen = textureLoad(front, p, select(0, 1, past_all), 0);
    return vec4<f32>(
        seen.rgb + seen.a * max(here.rgb - last.rgb, vec3<f32>(0.0)),
        seen.a * here.a,
    );
}
