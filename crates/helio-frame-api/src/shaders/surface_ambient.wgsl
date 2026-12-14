// The ambient light a surface receives before anything hides it
// (`//!use surface_ambient`; with `//!use frame_sky` and `//!use sky_table`,
// so the reader binds `sky_frame` and `sky_table`): irradiance / pi, by which
// a surface multiplies its diffuse reflectance. Every drawer and lighting
// model takes it from here, so surfaces lit by different passes agree.

// At `from_camera` (metres, relative to the camera) facing `n`: with an
// atmosphere (`under_sky`: the point is in the sky's own world) the sky over
// the point, by its altitude and sun angle, the lit ground below its horizon
// included; else a hemisphere of the environment's `ambient` colour over a
// darker ground.
fn surface_ambient(from_camera: vec3<f32>, n: vec3<f32>, ambient: vec3<f32>, under_sky: bool) -> vec3<f32> {
    if sky_frame.planet.w > 0.5 && under_sky {
        return sky_table_eval(from_camera * 0.001, n);
    }
    return mix(ambient * 0.15, ambient, n.y * 0.5 + 0.5);
}
