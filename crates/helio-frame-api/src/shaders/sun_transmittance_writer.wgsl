// For the writers of the sun's transmittance
// (`helio_frame_api::lighting::sun_transmittance`), beside
// `//!use sun_transmittance`.

// A cascade's side in texels, high and low, and the low part's first row
// (`HIGH_SIDE`, `LOW_SIDE`).
const SUN_HIGH_SIDE: f32 = 256.0;
const SUN_LOW_SIDE: f32 = 512.0;
const SUN_LOW_ROW: f32 = 256.0;

// The texel corner nearest `at` on a lattice of `texel` km along the maps'
// axes, relative to `eye`, in the plane through it across the light: texels
// stay on the world while the camera moves.
fn sun_maps_lattice(eye: vec3<f32>, at: vec3<f32>, right: vec3<f32>, up: vec3<f32>, texel: f32) -> vec3<f32> {
    return right * (round(dot(at, right) / texel) * texel - dot(eye, right))
        + up * (round(dot(at, up) / texel) * texel - dot(eye, up));
}

// A part's maps round `eye` (km) for the light from `toward` (unit, to the
// light): cascades of half extents `near` and `far` km and `side` texels,
// from row `row` of the texture.
fn sun_maps_placed(eye: vec3<f32>, toward: vec3<f32>, near: f32, far: f32, side: f32, row: f32) -> SunMaps {
    let forward = -toward;
    let reference = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(forward.z) > 0.9);
    let right = normalize(cross(reference, forward));
    let up = cross(forward, right);
    return SunMaps(
        vec4<f32>(right, 1.0),
        vec4<f32>(up, row),
        vec4<f32>(forward, side),
        vec4<f32>(sun_maps_lattice(eye, eye, right, up, 2.0 * near / side), near),
        vec4<f32>(sun_maps_lattice(eye, eye, right, up, 2.0 * far / side), far),
    );
}

// ── The low part's casters ───────────────────────────────────────────────────
//
// A caster draws what covers its medium seen from the sun into each cascade
// (`Maps::draw_low`, `Maps::low_viewport`, `LOW_BLEND`), and for each texel
// follows the light through the medium.

// The clip position in the cascade `cascade` (`maps.near` or `maps.far`) of
// camera-relative `p` (metres). Nothing is clipped by depth.
fn sun_low_position(maps: SunMaps, cascade: vec4<f32>, p: vec3<f32>) -> vec4<f32> {
    let rel = p * 0.001 - cascade.xyz;
    return vec4<f32>(vec2<f32>(dot(rel, maps.right.xyz), dot(rel, maps.up.xyz)) / cascade.w, 0.5, 1.0);
}

// The camera-relative point (metres) on the cascade's plane whose texel is at
// clip `xy`: the light crosses it along `maps.forward`.
fn sun_low_point(maps: SunMaps, cascade: vec4<f32>, xy: vec2<f32>) -> vec3<f32> {
    return (cascade.xyz + (maps.right.xyz * xy.x + maps.up.xyz * xy.y) * cascade.w) * 1000.0;
}

// The texel of a medium the light crosses from `begin` to `end` (metres
// along the light from the plane) with the whole optical depth `depth`.
fn sun_low_texel(begin: f32, end: f32, depth: f32) -> vec4<f32> {
    return vec4<f32>(-begin * 0.001, end * 0.001, 0.0, depth);
}

// The texel no medium is on.
fn sun_low_nothing() -> vec4<f32> {
    return vec4<f32>(-60000.0, -60000.0, 0.0, 0.0);
}

// ── The haze ─────────────────────────────────────────────────────────────────

// How much higher than its middle height the haze's height `index` is (m).
fn sun_haze_height(index: u32) -> f32 {
    let steps = f32(index) - SUN_HAZE_MIDDLE;
    return sign(steps) * (exp2(abs(steps) / SUN_HAZE_EACH_DOUBLING) - 1.0) * SUN_HAZE_METRES;
}

// The share of a sun `cos_zenith` from straight up that reaches level ground
// under a layer of optical depth `depth` (straight up), albedo `albedo` and
// phase anisotropy `g`, straight or scattered: the delta-Eddington two-stream
// (Joseph, Wiscombe and Weinman 1976; Meador and Weaver 1980). What the ground
// sends back up is not in it. Against a path tracer it is 0.05 off at most,
// down to a sun 11 degrees up (the fog's `tests/haze.rs`).
fn sun_haze_share(depth: f32, albedo: f32, g: f32, cos_zenith: f32) -> f32 {
    if depth <= 0.0 { return 1.0; }
    // The light a grain bends least counts as not scattered. The albedo is
    // short of 1, where the solution divides by nothing.
    let forward = g * g;
    let taken = 1.0 - albedo * forward;
    let w = min(albedo * (1.0 - forward) / taken, 0.9995);
    let turn = g / (1.0 + g);
    let gamma1 = 0.25 * (7.0 - w * (4.0 + 3.0 * turn));
    let gamma2 = -0.25 * (1.0 - w * (4.0 - 3.0 * turn));
    let k = sqrt(max(gamma1 * gamma1 - gamma2 * gamma2, 1e-6));
    // Nor is there one for the sun whose light falls off as fast as what is
    // scattered: one next to it stands for it.
    var mu = clamp(cos_zenith, 0.05, 1.0);
    if abs(1.0 - k * mu) < 0.01 { mu = select(1.01, 0.99, k * mu < 1.0) / k; }
    let kmu = k * mu;
    let gamma3 = 0.25 * (2.0 - 3.0 * turn * mu);
    let gamma4 = 1.0 - gamma3;
    let alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
    // Each term over exp(k t), so that none grows without end.
    let t = min(depth * taken, 80.0);
    let straight = exp(-t / mu);
    let fades = exp(-k * t);
    let below = (1.0 - kmu * kmu) * ((k + gamma1) + (k - gamma1) * fades * fades);
    let scattered = w * (2.0 * (k * gamma4 + alpha1 * kmu) * fades
        - straight * ((1.0 + kmu) * (alpha1 + k * gamma4)
            - (1.0 - kmu) * (alpha1 - k * gamma4) * fades * fades)) / below;
    return clamp(straight + scattered, 0.0, 1.0);
}
