// What a surface's specular lobe finds where no traced or captured
// reflection answers (`//!use surface_environment`; with `//!use frame_sky`,
// `//!use sky_table`, `//!use sky_radiance` and `//!use surface_ambient`, and
// their bindings). Every drawer and lighting model takes it from here.

// How much of each harmonic band (1, 2 and 3; band 0 is kept whole) a specular
// lobe of `roughness` keeps of what it reflects. The lobe is a spherical
// Gaussian of sharpness k = 1 / (2 a^2), a the roughness squared (Wang et al.
// 2009, "All-frequency rendering of dynamic, spatially-varying reflectance",
// for a GGX lobe seen head-on), which keeps exp(-l (l + 1) / (2 k)) of band l;
// never less than the cosine lobe does (2/3, 1/4, 0): no reflection is
// spread wider than a diffuse one.
fn specular_lobe_bands(roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    return max(exp(-vec3<f32>(2.0, 6.0, 12.0) * (a * a)), vec3<f32>(2.0 / 3.0, 0.25, 0.0));
}

// Below this share a band is under an 8-bit display's step.
const SKY_LOBE_SHARE_MIN: f32 = 1.0 / 256.0;

// The sky's radiance about unit `d` at `from_camera` (km, relative to the
// camera) as a lobe that keeps `bands` of it sees it (`specular_lobe_bands`):
// the bands the sky table holds, each by its own share, and all finer detail
// (the horizon's edge) by band 3's, from the radiance table. The table's bands
// are already the cosine lobe's, so each is taken back to the radiance's.
fn sky_lobe_eval(from_camera: vec3<f32>, d: vec3<f32>, bands: vec3<f32>) -> vec3<f32> {
    let fine = select(0.0, bands.z, bands.z > SKY_LOBE_SHARE_MIN);
    let wide = vec3<f32>(1.0 - fine, 1.5 * (bands.x - fine), 4.0 * (bands.y - fine));
    var sky = vec3<f32>(0.0);
    if fine < 1.0 - SKY_LOBE_SHARE_MIN { sky = sky_table_bands(from_camera, d, wide); }
    if fine > 0.0 { sky += fine * sky_radiance_eval(from_camera, d); }
    return sky;
}

// The sky a specular lobe that keeps `bands` meets about unit `r` from
// `from_camera` (metres, relative to the camera); without an atmosphere
// `surface_ambient`'s hemisphere.
fn surface_sky(from_camera: vec3<f32>, r: vec3<f32>, bands: vec3<f32>, ambient: vec3<f32>, under_sky: bool) -> vec3<f32> {
    if sky_frame.planet.w > 0.5 && under_sky { return sky_lobe_eval(from_camera * 0.001, r, bands); }
    return surface_ambient(from_camera, r, ambient, under_sky);
}

// What that lobe gathers at a surface of normal `n` where nothing traced it:
// `sky`, as far as the sky reaches the surface, and past that the light
// around it.
//
// `bounced` is the frame's indirect irradiance / pi there (`w` how much it
// holds the pixel): what arrives about `n` with everything in the way. Its
// share of the open sky's ambient is how much of the sky reaches; the rest of
// the lobe meets surfaces, whose mean radiance about `n` it is. A lobe as wide
// as the cosine's gathers `bounced` itself. Without it the sky is open: an
// interior then mirrors a sky it cannot see.
fn surface_environment(sky: vec3<f32>, from_camera: vec3<f32>, n: vec3<f32>, bands: vec3<f32>, ambient: vec3<f32>, under_sky: bool, bounced: vec4<f32>) -> vec3<f32> {
    if bounced.w <= 0.0 { return sky; }
    let y = vec3<f32>(0.2126, 0.7152, 0.0722);
    let open = max(dot(surface_ambient(from_camera, n, ambient, under_sky), y), 1e-6);
    let reaches = saturate(dot(bounced.rgb, y) / open);
    // 0 for a mirror, 1 for a lobe as wide as the cosine's.
    let width = saturate(3.0 * (1.0 - bands.x));
    let found = mix(mix(bounced.rgb, sky, reaches), bounced.rgb, width);
    return mix(sky, found, bounced.w);
}
