// A medium on a ray stream (`helio_frame_api::rays::stream::MEDIUM_SNIPPET`,
// `//!use frame_ray_medium`, with `//!use frame_ray_stream`,
// `//!use frame_ray_surface` and `//!use frame_hash`): what a medium's tracer
// writes where a ray meets its medium, and what a consumer scatters it by.

// Where a ray met a medium, in the stream's surface row (its way is for what lies before it): what is
// scattered of the light met there (0 to 1 a channel, 16 bits: a cloud's few
// ten-thousandths of absorption decide how deep light goes), the mean cosine
// of the scattering (Henyey-Greenstein; a medium of several lobes draws one a
// meeting, by its weight) and what the medium itself sends out there: its
// emission over its extinction.
struct SceneMedium {
    albedo: vec3<f32>,
    g: f32,
    emissive: vec3<f32>,
}

fn scene_medium_pack(m: SceneMedium) -> SceneSurface {
    let g = u32(i32(round(clamp(m.g, -0.999, 0.999) * 32767.0))) & 0xffffu;
    let b = u32(clamp(m.albedo.b, 0.0, 1.0) * 65535.0 + 0.5);
    return SceneSurface(pack2x16unorm(m.albedo.rg), b | (g << 16u), 0u, 0u, scene_pack_radiance(m.emissive), 0u, 0u, 0u, 0u);
}

fn scene_medium_unpack(row: SceneSurface) -> SceneMedium {
    return SceneMedium(
        vec3<f32>(unpack2x16unorm(row.normal), f32(row.face & 0xffffu) / 65535.0),
        f32(bitcast<i32>(row.face) >> 16u) / 32767.0,
        scene_unpack_radiance(row.emissive),
    );
}

// The share of the light scattered per steradian, `cosine` between the
// directions it travels before and after (Henyey and Greenstein 1941).
fn medium_phase(cosine: f32, g: f32) -> f32 {
    let d = max(1.0 + g * g - 2.0 * g * cosine, 1e-6);
    return (1.0 - g * g) / (12.56637061436 * d * sqrt(d));
}

// A direction drawn by `medium_phase` for light travelling along unit `dir`,
// from two uniform numbers.
fn medium_scatter(dir: vec3<f32>, g: f32, u: vec2<f32>) -> vec3<f32> {
    var c = 1.0 - 2.0 * u.x;
    if abs(g) > 1e-3 {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u.x);
        c = clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
    }
    let r = sqrt(max(1.0 - c * c, 0.0));
    let phi = 6.28318530718 * u.y;
    // Duff et al., "Building an Orthonormal Basis, Revisited", JCGT 2017.
    let sign_z = select(-1.0, 1.0, dir.z >= 0.0);
    let a = -1.0 / (sign_z + dir.z);
    let b = dir.x * dir.y * a;
    let x = vec3<f32>(1.0 + sign_z * dir.x * dir.x * a, sign_z * b, -sign_z * dir.x);
    let y = vec3<f32>(b, sign_z + dir.y * dir.y * a, -dir.y);
    return normalize(x * (r * cos(phi)) + y * (r * sin(phi)) + dir * c);
}

// The seed of medium tracer `tracer`'s random numbers on `ray`. The ray
// itself: a consumer that takes means sends a new ray each time.
fn medium_seed(ray: SceneRay, tracer: u32) -> u32 {
    let o = bitcast<vec3<u32>>(ray.origin);
    let d = bitcast<vec3<u32>>(ray.dir);
    return frame_hash(frame_hash(frame_hash(frame_hash(o.x ^ tracer) ^ o.y) ^ o.z ^ frame_hash(d.x)) ^ frame_hash(d.y ^ frame_hash(d.z)));
}

// Uniform number `k` of a seed, in [0, 1).
fn medium_unit(seed: u32, k: u32) -> f32 {
    return frame_unit(frame_hash(seed + k * 0x9e3779b9u));
}
