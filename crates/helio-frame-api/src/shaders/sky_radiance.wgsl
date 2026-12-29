// The sky's radiance along a direction from anywhere, from the sky radiance
// table (`sky_radiance`, `SKY_RADIANCE_*` in frame_sky.wgsl): what a ray
// that meets nothing takes. Needs the `frame_sky` snippet and three
// bindings by name: the frame as `sky_frame` (SkyFrame, uniform or
// storage), the table as `sky_radiance` (texture_3d<f32>) and a filtering,
// clamping sampler as `sky_radiance_sampler`
// (`helio_frame_api::lighting::sky::sky_radiance_sampler`).
//
// Seen from the eye it is the sky the sky pass draws (the sky-view LUT) to
// the table's resolution: the air's single and multiple scattering and the
// lit ground below the horizon, without the suns' discs (each sun is a
// light its samplers sample), the stars, a panorama or the clouds.
// Towards the ground a sky may ask for black instead
// (`SkyFrame.directional_light_count.z`): the sky above stays, and the
// irradiance `sky_table` holds is integrated from the black too.

// The log of the radiance table at `uvw`, bilinear within its slice.
fn sky_radiance_read(uvw: vec3<f32>) -> vec3<f32> {
    let v = textureSampleLevel(sky_radiance, sky_radiance_sampler, uvw, 0.0).rgb;
    return log(max(v, vec3<f32>(1e-9)));
}

// The sky's radiance along unit `d` from `from_camera` (km, relative to the
// camera), summed over the frame's directional lights. From above the air,
// the sky where `d` enters it (nothing where it misses). Zero without an
// atmosphere.
fn sky_radiance_eval(from_camera: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    if sky_frame.planet.w < 0.5 { return vec3<f32>(0.0); }
    let p = sky_frame.params;
    var pos = from_camera - sky_frame.planet.xyz;
    if length(pos) > p.top_radius {
        // No air outside the shell: the radiance along `d` is the one where
        // it enters.
        let t = ray_sphere(pos, d, p.top_radius);
        if t.x < 0.0 { return vec3<f32>(0.0); }
        pos += d * t.x;
    }
    // Points below the planet's surface (valleys, caves) see the sky of a
    // point on it.
    let r = clamp(length(pos), p.bottom_radius, p.top_radius);
    let up = normalize(pos);
    if sky_frame.directional_light_count.z != 0u && hits_ground(p, r, dot(up, d)) {
        return vec3<f32>(0.0);
    }
    let fr = sky_table_row(p, r);
    let r0 = min(u32(fr), SKY_TABLE_R - 2u);
    let wr = fr - f32(r0);
    // Each row's map is laid out about its own horizon: `d` is read where that
    // row looks at the same part of the sky, so the horizon lines up.
    let zenith = acos(clamp(dot(up, d), -1.0, 1.0));
    var v: vec2<f32>;
    for (var k = 0u; k < 2u; k++) {
        let row_radius = sky_table_row_radius(p, r0 + k);
        v[k] = sky_zenith_v(p, row_radius, sky_zenith_from(p, r, row_radius, zenith));
    }
    var result = vec3<f32>(0.0);
    for (var i = 0u; i < sky_frame.directional_light_count.x; i++) {
        let base = i * 3u;
        let sun = sky_frame.directional_lights[base].xyz;
        let energy = sky_frame.directional_lights[base + 1u].rgb;
        let l = transpose(sky_table_frame(up, sun)) * d;
        let fm = sky_table_column(dot(up, sun));
        let m0 = min(u32(fm), SKY_TABLE_MU - 2u);
        let wm = fm - f32(m0);
        // The four entries about (r, mu_s).
        let entry = f32(r0 * SKY_TABLE_MU + m0);
        let above = entry + f32(SKY_TABLE_MU);
        let a = sky_radiance_read(sky_radiance_uvw(v.x, l, entry));
        let b = sky_radiance_read(sky_radiance_uvw(v.x, l, entry + 1.0));
        let c = sky_radiance_read(sky_radiance_uvw(v.y, l, above));
        let e = sky_radiance_read(sky_radiance_uvw(v.y, l, above + 1.0));
        // Between entries geometrically: the sky falls exponentially with
        // altitude (the air's scale heights) and with the sun's path through
        // the air (towards and below the horizon), which a linear blend
        // overestimates by tens of percent between rows kilometres apart and
        // in twilight.
        result += exp(mix(mix(a, b, wm), mix(c, e, wm), wr)) * energy;
    }
    // The clouds round the eye, as low harmonics (`SkyFrame.cover_sky`).
    let basis = sky_cover_basis(d);
    for (var k = 0u; k < 9u; k++) {
        result += sky_frame.cover_sky[k].rgb * basis[k];
    }
    return max(result, vec3<f32>(0.0));
}
