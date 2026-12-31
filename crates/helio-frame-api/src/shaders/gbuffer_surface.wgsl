//!use helio_prelude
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
// The surface moves by itself (skinned, or its instance moved since the last
// frame). A forward drawer sets it, for what lies on still things only
// (snow cover); a G-buffer does not keep it.
const SURFACE_FLAG_MOVES: u32 = 512u;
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

// ── The surface's packings ──────────────────────────────────────────────────
// The words both encodings hold.

// The reflectance at normal incidence, 10 bits a channel (unorm); the two high
// bits are zero.
fn surface_pack_f0(f0: vec3<f32>) -> u32 {
    let q = vec3<u32>(clamp(f0, vec3<f32>(0.0), vec3<f32>(1.0)) * 1023.0 + 0.5);
    return q.x | (q.y << 10u) | (q.z << 20u);
}

fn surface_unpack_f0(word: u32) -> vec3<f32> {
    return vec3<f32>(f32(word & 1023u), f32((word >> 10u) & 1023u), f32((word >> 20u) & 1023u)) / 1023.0;
}

const SURFACE_HALF_TURN: f32 = 3.14159265359;

// What `SURFACE_FLAG_*` give a surface past its base:
//   x  RGB9E5: the subsurface colour, the share let through, the sheen or the
//      coat's strength
//   y  8 bits each: aniso x and y as square roots (a brushed metal's is a
//      hundredth), the rotation as a fraction of half a turn (the lobe is the
//      same turned by half), the radius as r / (1 + r)
fn surface_pack_lobes(s: SurfaceData) -> vec2<u32> {
    let radius = max(s.subsurface_radius, 0.0);
    // A whole half turn is none.
    let turn = u32(fract(s.aniso_rotation / SURFACE_HALF_TURN) * 256.0 + 0.5) & 0xffu;
    let rest = pack4x8unorm(vec4<f32>(
        sqrt(clamp(s.roughness_aniso_x, 0.0, 1.0)),
        sqrt(clamp(s.roughness_aniso_y, 0.0, 1.0)),
        0.0,
        radius / (1.0 + radius),
    ));
    return vec2<u32>(scene_pack_radiance(s.subsurface_color), rest | (turn << 16u));
}

struct SurfaceLobes {
    subsurface_color:    vec3<f32>,
    subsurface_radius:   f32,
    roughness_aniso_x:   f32,
    roughness_aniso_y:   f32,
    aniso_rotation:      f32,
}

fn surface_unpack_lobes(words: vec2<u32>) -> SurfaceLobes {
    let rest = unpack4x8unorm(words.y);
    return SurfaceLobes(
        scene_unpack_radiance(words.x),
        rest.w / max(1.0 - rest.w, 1.0 / 255.0),
        rest.x * rest.x,
        rest.y * rest.y,
        f32((words.y >> 16u) & 0xffu) / 256.0 * SURFACE_HALF_TURN,
    );
}

// ── The G-buffer's encoding ─────────────────────────────────────────────────
// Targets 0-3, 5 and 6 of `helio_frame_api::gbuffer::TARGETS` (the surface
// tag, 4, and the motion, 7, are the drawer's own):
//   albedo   (Rgba8Unorm)  rgb albedo, a alpha
//   normal   (R32Uint)     the shading normal (`scene_pack_unit`)
//   orm      (Rgba8Unorm)  ao, roughness, metallic, the flags' low byte
//   emissive (R32Uint)     RGB9E5 (`scene_pack_radiance`)
//   lobes    (Rg32Uint)    `surface_pack_lobes`; zero where no flag gives any
//                          of it a meaning (`gbuffer_has_lobes`)
//   specular (R32Uint)     F0 (`surface_pack_f0`), and in its top two bits what
//                          a pass that draws over the ORM, and so cannot read
//                          the flags there, asks: `SURFACE_FLAG_NO_OVERLAYS` in
//                          bit 30, `SURFACE_FLAG_TWO_SIDED` once more in bit 31
// A plain surface is the first 16 bytes and its emission: a light reads
// neither its lobes (the flags say so) nor its emission.
struct GBufferSurfaceTexels {
    albedo:   vec4<f32>,
    normal:   u32,
    orm:      vec4<f32>,
    emissive: u32,
    lobes:    vec2<u32>,
    specular: u32,
}

const GBUFFER_SPECULAR_NO_OVERLAYS: u32 = 0x40000000u;
const GBUFFER_SPECULAR_TWO_SIDED: u32 = 0x80000000u;

fn gbuffer_surface_texels(s: SurfaceData) -> GBufferSurfaceTexels {
    let flags = s.flags & 0xffu;
    var lobes = vec2<u32>(0u);
    if flags != 0u { lobes = surface_pack_lobes(s); }
    return GBufferSurfaceTexels(
        vec4<f32>(s.albedo.rgb, s.alpha),
        scene_pack_unit(s.normal),
        vec4<f32>(s.ao, s.roughness, s.metallic, f32(flags) / 255.0),
        scene_pack_radiance(s.emissive),
        lobes,
        surface_pack_f0(s.specular_f0)
            | select(0u, GBUFFER_SPECULAR_NO_OVERLAYS, (s.flags & SURFACE_FLAG_NO_OVERLAYS) != 0u)
            | select(0u, GBUFFER_SPECULAR_TWO_SIDED, (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u),
    );
}

// The surface's flags, from its ORM texel (all but `SURFACE_FLAG_NO_OVERLAYS`).
fn gbuffer_flags(orm: vec4<f32>) -> u32 {
    return u32(round(orm.a * 255.0));
}

// Whether the lobes' texel says anything: a reader loads it only then.
fn gbuffer_has_lobes(orm: vec4<f32>) -> bool {
    return orm.a > 0.0;
}

// The surface a G-buffer texel holds (its six surface targets, loaded; zero
// for the lobes where `gbuffer_has_lobes` is false, and for the emission where
// it is not read).
fn gbuffer_surface_at(t: GBufferSurfaceTexels) -> SurfaceData {
    let lobes = surface_unpack_lobes(t.lobes);
    return SurfaceData(
        t.albedo,
        scene_unpack_unit(t.normal),
        t.orm.r,
        t.orm.g,
        t.orm.b,
        surface_unpack_f0(t.specular),
        scene_unpack_radiance(t.emissive),
        t.albedo.a,
        gbuffer_flags(t.orm) | select(0u, SURFACE_FLAG_NO_OVERLAYS, (t.specular & GBUFFER_SPECULAR_NO_OVERLAYS) != 0u),
        lobes.subsurface_color,
        lobes.subsurface_radius,
        lobes.roughness_aniso_x,
        lobes.roughness_aniso_y,
        lobes.aniso_rotation,
    );
}

// The roughness of a surface's sharpest lobe, from its G-buffer texels: a clear
// coat's own where one lies over the base. What a filter of reflected light
// (the denoiser) must keep apart, however rough the base.
fn gbuffer_sharpest_roughness(orm: vec4<f32>, lobes: vec2<u32>) -> f32 {
    if (gbuffer_flags(orm) & SURFACE_FLAG_CLEARCOAT) == 0u { return orm.g; }
    let coat = surface_unpack_lobes(lobes);
    return select(orm.g, min(orm.g, coat.subsurface_radius), coat.subsurface_color.x > 0.0);
}
