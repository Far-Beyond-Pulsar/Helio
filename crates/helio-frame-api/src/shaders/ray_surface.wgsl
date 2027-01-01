// A ray stream's surface rows (`helio_frame_api::rays::stream::SURFACE_SNIPPET`,
// `//!use frame_ray_surface`, with `//!use frame_ray_stream` for the
// packings and `//!use frame_surface` for `SurfaceData`): what a nearest-hit
// stream's tracer writes at each hit and its consumer reads.

// The surface at a nearest hit, written by the tracer that found it: a
// `SurfaceData` (`//!use frame_surface`, the surface a G-buffer texel holds)
// packed into 32 bytes with the face's normal (a hit needs it to leave the
// surface; a G-buffer has none), and the way the ray came. `scene_surface_pack` and
// `scene_surface_unpack` are the one encode and the one decode:
//   normal      the shading normal (`scene_pack_unit`, on the side the ray met)
//   face        the face's normal (the same)
//   base_color  RGBA8: albedo rgb, metallic
//   params      RGBA8: roughness, ao, whether the normal is a filtered one
//               (`scene_surface_filtered`; as packed, it is not), flags
//   emissive    RGB9E5 (`scene_pack_radiance`)
//   specular    F0 (`surface_pack_f0`)
//   subsurface, anisotropy  the lobes' two words (`surface_pack_lobes`, as in
//               the G-buffer)
//   way         what the ray passed before the hit stopped of the light that
//               comes back along it (`scene_stopped`; 0: nothing, as packed)
// The alpha a row unpacks to is 1 (a hit is where a surface is). A tracer
// that has nothing for a field writes `surface_data`'s neutral value.
struct SceneSurface {
    normal: u32,
    face: u32,
    base_color: u32,
    params: u32,
    emissive: u32,
    specular: u32,
    subsurface: u32,
    anisotropy: u32,
    way: u32,
}

const SCENE_SURFACE_FILTERED: u32 = 0x10000u;

fn scene_surface_pack(s: SurfaceData, face: vec3<f32>) -> SceneSurface {
    let lobes = surface_pack_lobes(s);
    return SceneSurface(
        scene_pack_unit(s.normal),
        scene_pack_unit(face),
        pack4x8unorm(vec4<f32>(s.albedo.rgb, s.metallic)),
        (pack4x8unorm(vec4<f32>(s.roughness, s.ao, 0.0, 0.0)) & 0x00ffffffu) | ((s.flags & 0xffu) << 24u),
        scene_pack_radiance(s.emissive),
        surface_pack_f0(s.specular_f0),
        lobes.x,
        lobes.y,
        0u,
    );
}

// `row`, its shading normal a filtered one: the slope a face stands for among
// finer geometry (a terrain's steps), not that face's own normal bent (a
// normal map, a bevel, an interpolated vertex normal). A tracer says so of the
// surfaces whose own geometry it lets a ray leaving them pass (`SceneSurface`'s
// normal holds that geometry's shadowing of itself, `SCENE_ORIGIN_SURFACE`),
// and of no others. The surface takes light as the slope does, whichever way
// the face it was met on is turned: a step's riser turned from the sun is lit
// by the slope's cosine, where a wall's stays dark.
fn scene_surface_filtered(row: SceneSurface) -> SceneSurface {
    var out = row;
    out.params |= SCENE_SURFACE_FILTERED;
    return out;
}

fn scene_surface_is_filtered(row: SceneSurface) -> bool {
    return (row.params & SCENE_SURFACE_FILTERED) != 0u;
}

fn scene_surface_unpack(row: SceneSurface) -> SurfaceData {
    let base = unpack4x8unorm(row.base_color);
    let params = unpack4x8unorm(row.params);
    let lobes = surface_unpack_lobes(vec2<u32>(row.subsurface, row.anisotropy));
    return SurfaceData(
        vec4<f32>(base.rgb, 1.0),
        scene_unpack_unit(row.normal),
        params.y,
        params.x,
        base.a,
        surface_unpack_f0(row.specular),
        scene_unpack_radiance(row.emissive),
        1.0,
        row.params >> 24u,
        lobes.subsurface_color,
        lobes.subsurface_radius,
        lobes.roughness_aniso_x,
        lobes.roughness_aniso_y,
        lobes.aniso_rotation,
    );
}

// The face's normal of a hit's surface (on the side the ray met).
fn scene_surface_face(row: SceneSurface) -> vec3<f32> {
    return scene_unpack_unit(row.face);
}

// What the way along a nearest-hit ray lets through, per channel, of the
// light that comes back along it: the thin sheets (tinted glass) before its
// hit, or along its whole length where it hit nothing. `hit` and `surface`:
// the ray's rows (the surface's is read only at a hit). A consumer
// multiplies what its ray found with it, the sky included.
fn scene_way_through(hit: SceneHit, surface: SceneSurface) -> vec3<f32> {
    return scene_stopped_through(select(hit.b, surface.way, hit.t > 0.0));
}
