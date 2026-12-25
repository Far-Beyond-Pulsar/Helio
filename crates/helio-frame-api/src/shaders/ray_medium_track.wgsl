// The walk of a medium's tracer (`helio_frame_api::rays::stream::MEDIUM_TRACK_SNIPPET`,
// `//!use frame_ray_medium_track`, with `//!use frame_ray_medium`). The
// tracer's shader declares its medium:
//
//     fn medium_extinction(p: vec3<f32>) -> f32
//
// the extinction at frame point `p`, per metre, nowhere over the `most` it
// passes to `medium_track`.

// The most steps of a walk: 4096 mean free paths of the densest part. A walk
// that long has met the medium but for an all but empty box around it.
const MEDIUM_TRACK_STEPS: u32 = 4096u;

// How far along `ray` it meets the medium between `from_t` and `to_t` (below
// 0: it does not), drawn with the medium's own probability at every distance,
// whatever its shape (delta tracking: Woodcock et al. 1965).
fn medium_track(ray: SceneRay, from_t: f32, to_t: f32, most: f32, seed: u32) -> f32 {
    if !(most > 0.0) || !(to_t > from_t) { return -1.0; }
    var t = from_t;
    for (var i = 0u; i < MEDIUM_TRACK_STEPS; i++) {
        t -= log(1.0 - medium_unit(seed, 2u * i)) / most;
        if t >= to_t { return -1.0; }
        if medium_unit(seed, 2u * i + 1u) * most < medium_extinction(ray.origin + ray.dir * t) { return t; }
    }
    return -1.0;
}
