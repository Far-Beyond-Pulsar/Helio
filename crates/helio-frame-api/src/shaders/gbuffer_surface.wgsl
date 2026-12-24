// The surface at a lit point (`helio_frame_api::gbuffer::SURFACE_SNIPPET`,
// `//!use frame_surface`): what a material makes of a point, what a G-buffer
// texel holds, what a ray stream's hit holds, and what a lighting model
// lights. One struct with two encodings, each with one encode and one decode:
//
// - the G-buffer's targets (`helio_frame_api::gbuffer::TARGETS`):
//   `gbuffer_surface_texels` (a drawer, through `gbuffer_output` /
//   `gbuffer_depth_output`) and `gbuffer_surface_at` (a lighting model);
// - a ray stream's `SceneSurface` row (`//!use frame_ray_surface`):
//   `scene_surface_pack` (a tracer) and `scene_surface_unpack` (a consumer).
//
// So a pixel and a hit carry the same fields and are lit by the same code.
// A material class's template (the materials plugin) returns it; a kind
// with no material table fills it with `surface_data`.

// `SurfaceData::flags`.
// Subsurface scattering: wrap diffuse and a rim, tinted by
// `subsurface_color`.
const SURFACE_FLAG_SUBSURFACE: u32 = 1u;
// Anisotropic GGX by `roughness_aniso_x`/`_y`, the tangent turned by
// `aniso_rotation` (radians) about the normal.
const SURFACE_FLAG_ANISOTROPIC: u32 = 2u;
const SURFACE_FLAG_LOW_SPECULAR: u32 = 4u;
// A thin two-sided surface (leaves): light from behind passes through it,
// `subsurface_color` the share that does, by colour (what lies between the
// light and the surface is the light's visibility). Without
// `SURFACE_FLAG_ANISOTROPIC`, `roughness_aniso_x` holds how much of that light
// keeps on toward where it was going (`surface_transmission_directional`).
const SURFACE_FLAG_TWO_SIDED: u32 = 8u;
// A sheen layer (cloth, velvet): `subsurface_color` is the sheen colour and
// `subsurface_radius` its roughness; the lighting adds a Charlie-distribution
// lobe at grazing angles over the base. Not combined with the two flags above.
const SURFACE_FLAG_SHEEN: u32 = 16u;
// A clear coat over the base: `subsurface_color.x` its strength (0 to 1) and
// `subsurface_radius` its roughness. Not combined with the sheen or the flags
// above that use those fields.
const SURFACE_FLAG_CLEARCOAT: u32 = 32u;
// With `SURFACE_FLAG_TWO_SIDED`: the surface stands for a crown of leaves facing
// every way (an impostor texel), not one leaf. Light through it is a broad
// lobe of the sun's angle to the crown's normal (`(1 - cos) / 2`, on both
// sides), not the cosine of one leaf, which lit a crown's far side in hot
// patches and left its near side without back-light. `subsurface_radius`
// holds the length of the crown's mean normal (`surface_with_crown_spread`;
// 0: not given, taken as 1): its front takes the sun as Lambert on the mean
// normal shortened to that length, the exact mean of the leaves' diffuse,
// while its light through stays on the unit normal.
const SURFACE_FLAG_BROAD_TRANSMISSION: u32 = 64u;
// The surface stands for a crown of glossy leaves facing every way: some leaf always faces the half vector,
// so its specular is a Fresnel sheen of the view and sun directions alone (`F * 1.05 / (8 pi)`, on both
// sides), not a lobe on the crown's averaged normal (which vanishes or lights every texel at once).
const SURFACE_FLAG_CROWN_SHEEN: u32 = 128u;
// The object takes no decals: the pass that projects them into the G-buffer leaves the pixel as it is. It says
// nothing about how the surface shades, so a stored ray hit (which keeps the flags' low byte) does not hold it.
const SURFACE_FLAG_NO_OVERLAYS: u32 = 256u;
// Roughness below which a crown's leaves are glossy (the reference's per-species glossy flag, here the
// texel's own roughness).
const CROWN_GLOSSY_MAX_ROUGHNESS: f32 = 0.5;

// A surface that stands for a crown of leaves (an impostor texel, a far plant): its light through is a broad
// lobe, and its gloss, if it has any, a Fresnel sheen.
fn surface_as_crown(s: SurfaceData) -> SurfaceData {
    var out = s;
    if (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u {
        out.flags |= SURFACE_FLAG_BROAD_TRANSMISSION;
        if s.roughness < CROWN_GLOSSY_MAX_ROUGHNESS {
            out.flags |= SURFACE_FLAG_CROWN_SHEEN;
        }
        // The crown's even lobe takes light from both sides, twice what one leaf does; with a directional
        // share the surface asks for the bounded model, so what it reflects and lets through stays within 1
        // (the hundredth kept back is its sheen's).
        let directional = surface_transmission_directional(s);
        if directional > 0.0 {
            let room = max(vec3<f32>(0.99) - 0.99 * s.albedo.rgb, vec3<f32>(0.0));
            out.subsurface_color = min(s.subsurface_color, room / (2.0 - 1.28 * directional));
        }
    }
    return out;
}

// A crown (`surface_as_crown`) whose normal is the mean of its leaves' normals, `spread` that mean's length:
// the least kept is a fifth (a crown never goes black on its lit side). A surface that is no crown is unchanged.
fn surface_with_crown_spread(s: SurfaceData, spread: f32) -> SurfaceData {
    var out = s;
    if (s.flags & SURFACE_FLAG_BROAD_TRANSMISSION) != 0u {
        out.subsurface_radius = clamp(spread, 0.2, 1.0);
    }
    return out;
}

// The share of the sun a crown's front takes on its unit normal: its mean normal's length, 1 when not given
// and on every other surface.
fn surface_crown_spread(s: SurfaceData) -> f32 {
    if (s.flags & SURFACE_FLAG_BROAD_TRANSMISSION) == 0u || s.subsurface_radius <= 0.0 {
        return 1.0;
    }
    return clamp(s.subsurface_radius, 0.2, 1.0);
}

struct SurfaceData {
    // Base colour (linear RGB) and coverage (1 where a surface is: a hit,
    // an opaque pixel).
    albedo:              vec4<f32>,
    // The shading normal (unit, frame space).
    normal:              vec3<f32>,
    // The material's own occlusion of indirect light.
    ao:                  f32,
    roughness:           f32,
    metallic:            f32,
    // Reflectance at normal incidence.
    specular_f0:         vec3<f32>,
    // Radiance it gives off.
    emissive:            vec3<f32>,
    alpha:               f32,
    // `SURFACE_FLAG_*`.
    flags:               u32,
    // Subsurface tint, or (`SURFACE_FLAG_TWO_SIDED`) the share of the light
    // behind it that passes through, by colour.
    subsurface_color:    vec3<f32>,
    subsurface_radius:   f32,
    roughness_aniso_x:   f32,
    roughness_aniso_y:   f32,
    aniso_rotation:      f32,
}

// A plain surface: opaque, no material occlusion, the metallic workflow's
// reflectance (`mix(0.04, albedo, metallic)`), no class extensions.
fn surface_data(albedo: vec3<f32>, normal: vec3<f32>, roughness: f32, metallic: f32, emissive: vec3<f32>) -> SurfaceData {
    let f0 = clamp(mix(vec3<f32>(0.04), albedo, metallic), vec3<f32>(0.0), vec3<f32>(0.999));
    return SurfaceData(vec4<f32>(albedo, 1.0), normal, 1.0, roughness, metallic, f0, emissive, 1.0,
                       0u, vec3<f32>(0.0), 0.0, 0.0, 0.0, 0.0);
}

// What a thin surface of colour `albedo` can let through of `through`: what
// it reflects and what it passes together never exceed what reaches it,
// `albedo + through <= 1` by colour (a leaf's colour is dark and its light
// through can be several times it: the bound is energy, not the colour).
fn surface_transmission_bound(albedo: vec3<f32>, through: vec3<f32>) -> vec3<f32> {
    return clamp(through, vec3<f32>(0.0), max(vec3<f32>(1.0) - albedo, vec3<f32>(0.0)));
}

// `s` as a thin two-sided surface that lets `through` of the light behind
// it pass (by colour, within `surface_transmission_bound`; none: `s` as it is).
fn surface_with_transmission(s: SurfaceData, through: vec3<f32>) -> SurfaceData {
    var out = s;
    if any(through > vec3<f32>(0.0)) {
        out.flags |= SURFACE_FLAG_TWO_SIDED;
        out.subsurface_color = surface_transmission_bound(s.albedo.rgb, through);
    }
    return out;
}

// `s` with the share (0 to 1) of its light through that is directional: a lobe about the way the light was
// going, wrapped past the leaf's edge, in place of an even glow on the far side. On a surface that lets no light
// through, or an anisotropic one (whose width the field holds), `s` as it is.
fn surface_with_directional_transmission(s: SurfaceData, share: f32) -> SurfaceData {
    var out = s;
    if (s.flags & (SURFACE_FLAG_TWO_SIDED | SURFACE_FLAG_ANISOTROPIC)) == SURFACE_FLAG_TWO_SIDED {
        out.roughness_aniso_x = clamp(share, 0.0, 1.0);
    }
    return out;
}

// The directional share of the light a surface lets through (0: an even glow).
fn surface_transmission_directional(s: SurfaceData) -> f32 {
    if (s.flags & (SURFACE_FLAG_TWO_SIDED | SURFACE_FLAG_ANISOTROPIC)) != SURFACE_FLAG_TWO_SIDED { return 0.0; }
    return clamp(s.roughness_aniso_x, 0.0, 1.0);
}

// What a surface lets through from behind, by colour (none: zero).
fn surface_transmission(s: SurfaceData) -> vec3<f32> {
    return select(vec3<f32>(0.0), s.subsurface_color, (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u);
}

// ── The G-buffer's encoding ─────────────────────────────────────────────────
// Targets 0-3, 5 and 6 of `helio_frame_api::gbuffer::TARGETS` (the surface
// tag, 4, and the motion, 7, are the drawer's own):
//   albedo   (Rgba8Unorm)  rgb albedo, a alpha
//   normal   (Rgba16Float) xyz shading normal, w F0.r
//   orm      (Rgba8Unorm)  ao, roughness, metallic, F0.g
//   emissive (Rgba16Float) rgb emissive, a F0.b
//   sss      (Rgba16Float) rgb subsurface colour, a subsurface radius
//   extra    (Rgba16Float) aniso x (a thin surface's directional share),
//            aniso y, aniso rotation, flags
// (flags as a float: Rgba16Float holds small integers exactly).
struct GBufferSurfaceTexels {
    albedo:   vec4<f32>,
    normal:   vec4<f32>,
    orm:      vec4<f32>,
    emissive: vec4<f32>,
    sss:      vec4<f32>,
    extra:    vec4<f32>,
}

fn gbuffer_surface_texels(s: SurfaceData) -> GBufferSurfaceTexels {
    return GBufferSurfaceTexels(
        vec4<f32>(s.albedo.rgb, s.alpha),
        vec4<f32>(s.normal, s.specular_f0.r),
        vec4<f32>(s.ao, s.roughness, s.metallic, s.specular_f0.g),
        vec4<f32>(s.emissive, s.specular_f0.b),
        vec4<f32>(s.subsurface_color, s.subsurface_radius),
        vec4<f32>(s.roughness_aniso_x, s.roughness_aniso_y, s.aniso_rotation, f32(s.flags)),
    );
}

// The surface a G-buffer texel holds (its six surface targets, loaded).
fn gbuffer_surface_at(t: GBufferSurfaceTexels) -> SurfaceData {
    return SurfaceData(
        t.albedo,
        normalize(t.normal.xyz),
        t.orm.r,
        t.orm.g,
        t.orm.b,
        vec3<f32>(t.normal.w, t.orm.a, t.emissive.a),
        t.emissive.rgb,
        t.albedo.a,
        u32(round(max(t.extra.a, 0.0))),
        t.sss.rgb,
        t.sss.a,
        t.extra.r,
        t.extra.g,
        t.extra.b,
    );
}

// The roughness of a surface's sharpest lobe, from its G-buffer texels: a clear
// coat's own where one lies over the base. What a filter of reflected light
// (the denoiser) must keep apart, however rough the base.
fn gbuffer_sharpest_roughness(roughness: f32, sss: vec4<f32>, extra: vec4<f32>) -> f32 {
    let coated = (u32(round(max(extra.a, 0.0))) & SURFACE_FLAG_CLEARCOAT) != 0u && sss.x > 0.0;
    return select(roughness, min(roughness, sss.a), coated);
}
