// How a surface reflects light (`helio_frame_api::gbuffer::BSDF_SNIPPET`,
// `//!use frame_bsdf`, with `//!use frame_surface`): the BSDF of a
// `SurfaceData`, the one every lighting model, every hit's consumer and the
// reference path tracer evaluate, so a pixel and a hit are lit alike.
//
//   bsdf_eval(s, wo, wi)      f(wo, wi) |cos(n, wi)|: the radiance leaving
//                             toward `wo` per unit radiance arriving from `wi`
//                             over a unit solid angle (what a light's
//                             radiance is multiplied by)
//   bsdf_pdf(s, wo, wi)       the solid-angle density `bsdf_sample` draws
//                             `wi` with (for multiple importance sampling)
//   bsdf_sample(s, wo, u)     one direction from three uniform numbers, its
//                             weight `bsdf_eval / bsdf_pdf` and its density
//   bsdf_diffuse_reflectance(s, cos_o)
//                             the diffuse lobe's reflectance of light from
//                             every direction above (an irradiance's factor)
//   bsdf_diffuse_light_share(s, cos_i)
//                             the diffuse lobe's share of light arriving at
//                             `cos_i` against light from every direction (a
//                             closed form's factor for a light's direction)
//   bsdf_specular_reflectance(cos_o, alpha, f0)
//                             the specular lobe's reflectance of light from
//                             every direction above (a prefiltered
//                             environment's factor: the split sum)
//   bsdf_through_reflectance(s, cos_o)
//                             what a thin surface sends toward the eye of
//                             light from every direction behind it (the
//                             factor of an irradiance on its far side)
//   bsdf_prepare(s, wo), bsdf_eval_prepared(p, wi)
//                             `bsdf_eval` with the surface's frame and what
//                             depends on the view made once, for a model that
//                             lights a point by many lights (the deferred
//                             lighting: building the frame a light cost it
//                             0.1 ms in indoor_cathedral_gi)
//   bsdf_prepare_on(s, wo, face)
//                             the same for a surface whose drawn face is
//                             known: a clear coat lies on that
//   bsdf_prepare_base(s, wo), bsdf_eval_base(p, wi)
//                             both below the layers: for a stage of many
//                             lights that evaluates `bsdf_layers_lobe` apart,
//                             where a surface has any. Written into every
//                             evaluation, layers no surface had took the
//                             direct light's temporal stage from 0.35 to
//                             0.90 ms (registers held for both at once)
//   bsdf_eval_specular(p, wi) `bsdf_eval_prepared`'s specular lobe and layers
//   bsdf_specular_albedo_of(p)
//                             what those reflect of light from every direction
//   bsdf_body_reflectance(p), bsdf_body_light(p, wi)
//                             the rest of it (diffuse, and through a thin
//                             surface) as a reflectance times a light
//
// `wo` and `wi` are unit vectors leaving the surface (toward the eye, toward
// the light), about the surface's normal as it is: a writer that knows the
// side a surface is seen from turns a two-sided surface's normal toward it
// (the G-buffer's drawers by `front_facing`, a ray's consumer by the hit's
// face: `bsdf_facing`).
//
// The model:
//
// - **Specular**: GGX (Walter et al. 2007) of widths `bsdf_alphas` (alpha =
//   roughness^2, or `roughness_aniso_x/_y` along a tangent turned by
//   `aniso_rotation` for `SURFACE_FLAG_ANISOTROPIC`), kept within
//   `BSDF_MIN_ALPHA` and `BSDF_MAX_ALPHA`: `F D V cos_i` with `V = G2 / (4 n.wo n.wi)`, G2 Smith's
//   height-correlated masking-shadowing (Heitz 2014), the same Smith Lambda
//   the sampler's visible normals assume (`bsdf_smith_lambda`), so the
//   evaluation, the density and a sample's weight describe one lobe.
//   Schlick's Fresnel from `specular_f0` at `wo.h`, toward a grazing
//   reflectance of 1 for any real material and of nothing for a reflectance
//   under 2% (`bsdf_f90`; Unreal's `F_Schlick`: an F0-0 surface has no
//   specular lobe on top of its whole diffuse one). No term carries an
//   additive constant: the distribution is evaluated in the form that keeps
//   f32 precision at the peak (`bsdf_ggx_d`), the visibility without a
//   division by a cosine (`bsdf_ggx_v`), and the view is held just above
//   the horizon (`bsdf_local_view`) as the sampler holds it.
// - **Multiple scattering between microfacets** (what one bounce loses:
//   69% for a white metal of roughness 1 seen head-on): the specular lobe
//   times `1 + f0 (1 / E(n.wo) - 1)` (`bsdf_compensation`; Fdez-Aguera
//   2019, Filament's `energyCompensation`), `E` the lobe's albedo at `F = 1`
//   (`bsdf_albedo`). A white metal returns all it receives; the light added
//   keeps the lobe's shape and Fresnel's colour. The factor is the view's,
//   so `f(wo, wi) / f(wi, wo)` is the ratio of the two cosines' factors.
// - **Diffuse**: Lambert under the specular lobe, coupled reciprocally
//   (Kelemen and Szirmay-Kalos 2001; Kulla and Conty 2017): `albedo (1 -
//   metallic) (1 - E_c(n.wo)) (1 - E_c(n.wi)) / (pi (1 - E_c_avg))`, `E_c`
//   what the compensated specular lobe reflects of light from every
//   direction at that cosine (`bsdf_reflected`), `E_c_avg` its
//   cosine-weighted mean: the diffuse lobe returns what the specular one
//   leaves, `albedo (1 - metallic) (1 - E_c(n.wo))`, and is symmetric in
//   `wo` and `wi`.
// - **Wrapped diffuse** (`SURFACE_FLAG_SUBSURFACE`): `(cos_i + w) / (1 +
//   2w)`, normalised over the hemisphere it lights (`w = 0.2 + 0.4 (1 -
//   roughness)`), the albedo mixed half with `subsurface_color`, times the
//   view's share `1 - E_c(n.wo)` alone: it takes light from below the
//   horizon, where the specular lobe has no albedo to share, and is not
//   reciprocal in any case.
// - **Through a thin two-sided surface** (`SURFACE_FLAG_TWO_SIDED`): light
//   from behind passes as `subsurface_color / pi` (Lambert on the far side),
//   or, for its directional share (`surface_transmission_directional`), as
//   the two-sided foliage lobe: the light's cosine behind the leaf wrapped by
//   a half, `sat((0.5 - cos_i) / 1.5^2)`, times GGX of alpha^2 0.36 about the
//   direction the light was going, `D(sat(-wo.wi))`, so a leaf glows where one
//   looks toward the sun through it. Not renormalised: from every direction
//   it returns 0.54 (edge on) to 0.82 (head on) of `subsurface_color`
//   (`bsdf_through_share`). With such a share the light through is also
//   scaled by the view's `1 - E_c(n.wo)`, as the diffuse lobe is, so under a
//   white sky the surface returns at most `E_c + (1 - E_c)(albedo + through)
//   <= 1`. A crown (`SURFACE_FLAG_BROAD_TRANSMISSION`) takes the mean of its
//   leaves' lobes, `(1 - cos_i) / 4` for the wrapped cosine (within 12% of
//   it from beside to behind).
// - **Layers over all that** (`bsdf_layers`), each reflecting its own share of
//   what arrives and leaving the rest to the base (`bsdf_layers_keep`, by the
//   view: Kulla and Conty's albedo scaling, Unreal's and Filament's cloth and
//   clear coat):
//   - a clear coat (`SURFACE_FLAG_CLEARCOAT`): a dielectric's GGX lobe
//     (reflectance 0.04) of its own roughness, times its strength. It lies on
//     the drawn face, not on the base's normal map (`bsdf_prepare_on`);
//   - a sheen (`SURFACE_FLAG_SHEEN`): a cloth's fibres, Charlie's distribution
//     (Estevez and Kulla 2017) with Neubelt's visibility, times its colour,
//     scaled where seen from the side it would return more than it receives.
//
// Sampling: the diffuse and through lobes by the cosine, the specular lobe
// and the clear coat by GGX's visible normals (Heitz 2018; spherical caps,
// Dupuy and Benyoub 2023), the sheen by the diffuse lobe's cosine. Importance sampling needs no particular BSDF: every density is the
// mixture's and a sample's weight is `bsdf_eval / bsdf_pdf`, so the estimate
// is unbiased for the function evaluated whichever lobe drew it. The
// compensation and the coupling are in the weight; the densities are the
// single-scattering lobe's and the cosine's.

const BSDF_PI: f32 = 3.14159265358979;
// The narrowest lobe the surface contract has (alpha, GGX's width): every
// alpha the BSDF evaluates, samples or answers a density for is at least
// this (`bsdf_alphas`). Perceptual roughness 0.045 squared, Filament's floor
// (`MIN_PERCEPTUAL_ROUGHNESS`): a delta light's highlight on a mirror peaks
// at `E F / (4 pi alpha^2 n.wo)`, so a light of 3.4 lux seen head-on stays
// inside half-float scene colour (65504) and a smoother lobe could not be
// sampled (its visible normals one direction). A shaped light bounds a
// highlight by its own size; this floor serves delta lights and the range.
const BSDF_MIN_ALPHA: f32 = 0.002025;
// The widest: a perceptual roughness of 1. The albedo fits hold up to it
// (`helio-bsdf-fit`'s domain) and a packed surface stores no wider one
// (`ray_surface.wgsl`), so an anisotropic width a material writes past it is
// this: past it the compensation would add light (a quarter at 1.41).
const BSDF_MAX_ALPHA: f32 = 1.0;

// `bsdf_sample`'s lobes.
const BSDF_LOBE_NONE: u32 = 0u;
const BSDF_LOBE_DIFFUSE: u32 = 1u;
const BSDF_LOBE_SPECULAR: u32 = 2u;
const BSDF_LOBE_THROUGH: u32 = 3u;
const BSDF_LOBE_COAT: u32 = 4u;

// The directional light through a thin surface: how far its cosine wraps past
// the edge, and the alpha^2 of its lobe about the light's way.
const BSDF_THROUGH_WRAP: f32 = 0.5;
const BSDF_THROUGH_ALPHA2: f32 = 0.36;
// What that lobe returns of light from every direction, seen at `cos_o`:
// `x + y cos_o`, a leaf's and a crown's (`tests/through_furnace.rs` holds them
// to the integral within 0.003).
const BSDF_THROUGH_LEAF_SHARE: vec2<f32> = vec2<f32>(0.5355, 0.28);
const BSDF_THROUGH_CROWN_SHARE: vec2<f32> = vec2<f32>(0.5536, 0.16);

const BSDF_LAYERS: u32 = SURFACE_FLAG_SHEEN | SURFACE_FLAG_CLEARCOAT;
// A lacquer's reflectance head-on (index of refraction 1.5).
const BSDF_COAT_F0: vec3<f32> = vec3<f32>(0.04);
// The narrowest fibre spread of a sheen and the least `sin(theta_h)^2` its
// distribution takes (Filament's, for half floats).
const BSDF_SHEEN_MIN_ALPHA: f32 = 0.07;
const BSDF_SHEEN_MIN_SIN2: f32 = 0.0078125;

struct BsdfSample {
    // Leaving the surface (unit), toward where the light comes from.
    wi: vec3<f32>,
    // `bsdf_eval(s, wo, wi) / bsdf_pdf(s, wo, wi)`; zero: no sample.
    weight: vec3<f32>,
    // `bsdf_pdf(s, wo, wi)`.
    pdf: f32,
    // `BSDF_LOBE_*` that drew it.
    lobe: u32,
}

// The surface's frame: tangent, bitangent, normal (unit, frame space). The
// tangent is the anisotropic one (`aniso_rotation` about the normal from the
// projection of +y, or +x where the normal is near +y) for an anisotropic
// surface, any for the others.
struct BsdfFrame {
    t: vec3<f32>,
    b: vec3<f32>,
    n: vec3<f32>,
}

fn bsdf_frame(s: SurfaceData) -> BsdfFrame {
    let n = s.normal;
    if (s.flags & SURFACE_FLAG_ANISOTROPIC) != 0u {
        var t = cross(cross(n, vec3<f32>(0.0, 1.0, 0.0)), n);
        if dot(t, t) < 1e-6 {
            t = cross(cross(n, vec3<f32>(1.0, 0.0, 0.0)), n);
        }
        t = normalize(t);
        let b = cross(n, t);
        let turned = t * cos(s.aniso_rotation) + b * sin(s.aniso_rotation);
        return BsdfFrame(turned, cross(n, turned), n);
    }
    // Duff et al. 2017, "Building an Orthonormal Basis, Revisited".
    let sign = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign + n.z);
    let c = n.x * n.y * a;
    return BsdfFrame(vec3<f32>(1.0 + sign * n.x * n.x * a, sign * c, -sign * n.x), vec3<f32>(c, sign + n.y * n.y * a, -n.y), n);
}

fn bsdf_to_local(f: BsdfFrame, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(v, f.t), dot(v, f.b), dot(v, f.n));
}

fn bsdf_to_world(f: BsdfFrame, v: vec3<f32>) -> vec3<f32> {
    return f.t * v.x + f.b * v.y + f.n * v.z;
}

// `s` as seen from `wo` on a hit whose geometric normal is `face`: a
// two-sided surface met from behind turned toward `wo`, as a drawer turns
// it by `front_facing`.
fn bsdf_facing(s: SurfaceData, face: vec3<f32>, wo: vec3<f32>) -> SurfaceData {
    var out = s;
    if (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u && dot(face, wo) < 0.0 {
        out.normal = -s.normal;
    }
    return out;
}

// The specular lobe's widths (along the tangent, along the bitangent): what
// the evaluation, the density and `bsdf_sample` all use; also a ray cone's
// spread for a specular bounce. From `BSDF_MIN_ALPHA` to `BSDF_MAX_ALPHA`.
fn bsdf_alphas(s: SurfaceData) -> vec2<f32> {
    if (s.flags & SURFACE_FLAG_ANISOTROPIC) != 0u {
        return clamp(vec2<f32>(s.roughness_aniso_x, s.roughness_aniso_y), vec2<f32>(BSDF_MIN_ALPHA), vec2<f32>(BSDF_MAX_ALPHA));
    }
    return vec2<f32>(clamp(s.roughness * s.roughness, BSDF_MIN_ALPHA, BSDF_MAX_ALPHA));
}

fn bsdf_luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn bsdf_pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

// Schlick's grazing reflectance for `f0`: 1 for any real material, none
// for a reflectance under 2%.
fn bsdf_f90(f0: vec3<f32>) -> f32 {
    return clamp(50.0 * max(f0.r, max(f0.g, f0.b)), 0.0, 1.0);
}

// Schlick's Fresnel at `cos_theta` from reflectance `f0` at normal
// incidence, toward `bsdf_f90`.
fn bsdf_fresnel(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (bsdf_f90(f0) - f0) * bsdf_pow5(clamp(1.0 - cos_theta, 0.0, 1.0));
}

// The specular lobe's albedo seen along local direction `lo` (above the
// horizon, `bsdf_albedo_aniso_fit`: `x` with `F = 1`, `y` Schlick's share)
// for widths `alpha`. Short-circuits to `bsdf_albedo_fit` when isotropic;
// when anisotropic, evaluates the two-curve azimuth-aware fit (within
// `BSDF_ALBEDO_ANISO_FIT_ERROR` across aspect ratios up to 500:1).
fn bsdf_albedo_dir(lo: vec3<f32>, alpha: vec2<f32>) -> vec2<f32> {
    return bsdf_albedo_aniso_fit(lo, alpha);
}

// The specular lobe's albedo seen at polar cosine `cos` when only the angle
// (not the view's azimuth) is available: isotropic fit at `sqrt(ax ay)`.
fn bsdf_albedo(cos: f32, alpha: vec2<f32>) -> vec2<f32> {
    return bsdf_albedo_fit(cos, sqrt(alpha.x * alpha.y));
}

// The single-scattering lobe's directional albedo for reflectance `f0`
// from its albedo `e` (`bsdf_albedo`): the split sum, `f0 (E - B) + f90 B`.
fn bsdf_specular_albedo(e: vec2<f32>, f0: vec3<f32>) -> vec3<f32> {
    return f0 * (e.x - e.y) + bsdf_f90(f0) * e.y;
}

// The specular lobe's multiple-scattering factor for albedo `e`: `1 + f0
// (1 / E - 1)` (Fdez-Aguera 2019; Filament's `energyCompensation`).
fn bsdf_compensation(e: vec2<f32>, f0: vec3<f32>) -> vec3<f32> {
    return 1.0 + f0 * (1.0 / e.x - 1.0);
}

// What the compensated specular lobe reflects of light from every direction
// (`E_c`): at most 1, all of it for a white metal.
fn bsdf_reflected(e: vec2<f32>, f0: vec3<f32>) -> vec3<f32> {
    return bsdf_specular_albedo(e, f0) * bsdf_compensation(e, f0);
}

// `1 / (1 - E_c_avg)`, the reciprocal diffuse lobe's normalisation, from the
// cosine-weighted means of `E`, `B` and `B / E` (`bsdf_albedo_average_fit`):
// `E_c = (1 - f0) E_s + f0 E_s / E` and `E_s / E = f0 (1 - B / E) + f90 B /
// E`, each linear in a mean.
fn bsdf_diffuse_normalisation(alpha: vec2<f32>, f0: vec3<f32>) -> vec3<f32> {
    let m = bsdf_albedo_average_aniso_fit(alpha);
    let f90 = bsdf_f90(f0);
    let mean = (1.0 - f0) * (f0 * (m.x - m.y) + f90 * m.y) + f0 * (f0 * (1.0 - m.z) + f90 * m.z);
    return 1.0 / max(1.0 - mean, vec3<f32>(1e-4));
}

// What the specular lobe (compensated) reflects of light from every
// direction above, seen from `cos_o`, for width `alpha` (roughness^2) and
// reflectance `f0`: what a prefiltered environment's radiance is
// multiplied by (the split sum, of this lobe).
fn bsdf_specular_reflectance(cos_o: f32, alpha: f32, f0: vec3<f32>) -> vec3<f32> {
    return bsdf_reflected(bsdf_albedo_fit(cos_o, max(alpha, BSDF_MIN_ALPHA)), f0);
}

// The diffuse lobe's albedo: the surface's, mixed half with
// `subsurface_color` for a subsurface surface; none for metals.
fn bsdf_diffuse_albedo(s: SurfaceData) -> vec3<f32> {
    var albedo = s.albedo.rgb;
    if (s.flags & SURFACE_FLAG_SUBSURFACE) != 0u {
        albedo = mix(albedo, s.subsurface_color, 0.5);
    }
    return albedo * (1.0 - s.metallic);
}

// The diffuse lobe's reflectance under light from every direction above
// the surface, seen from `cos_o` (n.wo): what an irradiance is multiplied by
// (a lighting model's indirect diffuse and ambient light, which come from
// all directions), what `bsdf_eval`'s diffuse lobe integrates to: what the
// specular lobe leaves, `albedo (1 - metallic) (1 - E_c(cos_o))`, for the
// reciprocal lobe and the wrapped one alike.
fn bsdf_diffuse_reflectance(s: SurfaceData, cos_o: f32) -> vec3<f32> {
    let e = bsdf_albedo(cos_o, bsdf_alphas(s));
    return bsdf_diffuse_albedo(s) * (1.0 - bsdf_reflected(e, s.specular_f0)) * bsdf_layers_keep(s, cos_o);
}

// The directional albedo reflected into view angle `cos_o` (`bsdf_albedo`
// over `s`): diffuse plus specular directional albedo, non-zero even for
// black-albedo metals/mirrors with specular_f0 > 0, and what its layers
// reflect.
fn bsdf_directional_albedo(s: SurfaceData, cos_o: f32) -> vec3<f32> {
    let e = bsdf_albedo(cos_o, bsdf_alphas(s));
    let spec = bsdf_reflected(e, s.specular_f0);
    return (bsdf_diffuse_albedo(s) * (1.0 - spec) + spec) * bsdf_layers_keep(s, cos_o) + bsdf_layers_albedo(s, cos_o);
}

// The diffuse lobe's share of light arriving at `cos_i` (n.wi) against
// light from every direction: `(1 - E_c(cos_i)) / (1 - E_c_avg)`, 1 on
// average over cosine-distributed light; 1 for a wrapped lobe.
// `bsdf_diffuse_reflectance(s, cos_o) * share * cos_i / pi` is
// `bsdf_eval`'s diffuse lobe.
fn bsdf_diffuse_light_share(s: SurfaceData, cos_i: f32) -> vec3<f32> {
    if (s.flags & SURFACE_FLAG_SUBSURFACE) != 0u {
        return vec3<f32>(1.0);
    }
    let alpha = bsdf_alphas(s);
    let e = bsdf_albedo(cos_i, alpha);
    return (1.0 - bsdf_reflected(e, s.specular_f0)) * bsdf_diffuse_normalisation(alpha, s.specular_f0);
}

// A crown, not a leaf.
fn bsdf_is_crown(s: SurfaceData) -> bool {
    return (s.flags & SURFACE_FLAG_BROAD_TRANSMISSION) != 0u;
}

// The light through a thin surface, times its cosine and pi, per unit of
// `subsurface_color`: the one shape every light on it goes by. `cos_i` is
// `n.wi`: negative behind the surface.
fn bsdf_through_light(s: SurfaceData, wo: vec3<f32>, wi: vec3<f32>, cos_i: f32) -> f32 {
    let crown = bsdf_is_crown(s);
    let even = select(select(0.0, -cos_i, cos_i < -1e-4), 0.5 * (1.0 - cos_i), crown);
    let share = surface_transmission_directional(s);
    if share <= 0.0 { return even; }
    return mix(even, bsdf_through_directional(crown, wo, wi, cos_i), share);
}

// Its directional part alone.
fn bsdf_through_directional(crown: bool, wo: vec3<f32>, wi: vec3<f32>, cos_i: f32) -> f32 {
    let along = clamp(-dot(wo, wi), 0.0, 1.0);
    let q = 1.0 - (1.0 - BSDF_THROUGH_ALPHA2) * along * along;
    let over = 1.0 + BSDF_THROUGH_WRAP;
    let facing = select(clamp(BSDF_THROUGH_WRAP - cos_i, 0.0, over) / (over * over), 0.25 * (1.0 - cos_i), crown);
    return facing * BSDF_THROUGH_ALPHA2 / (q * q);
}

// What `bsdf_through_light` comes to, over pi, for light from every direction:
// 1 for an even glow (a crown's too, whose two sides an irradiance of its far
// side counts once).
fn bsdf_through_share(s: SurfaceData, cos_o: f32) -> f32 {
    let share = surface_transmission_directional(s);
    if share <= 0.0 { return 1.0; }
    let fit = select(BSDF_THROUGH_LEAF_SHARE, BSDF_THROUGH_CROWN_SHARE, bsdf_is_crown(s));
    return mix(1.0, fit.x + fit.y * clamp(cos_o, 0.0, 1.0), share);
}

// The colour of the light through where the specular lobe reflects `reflected`
// (`bsdf_reflected`) toward the eye: a surface with a directional share leaves
// the specular lobe its part, one without keeps its whole colour.
fn bsdf_through_colour(s: SurfaceData, reflected: vec3<f32>) -> vec3<f32> {
    if (s.flags & SURFACE_FLAG_TWO_SIDED) == 0u { return vec3<f32>(0.0); }
    if surface_transmission_directional(s) <= 0.0 { return s.subsurface_color; }
    return s.subsurface_color * (1.0 - reflected);
}

// What a thin surface sends toward the eye at `cos_o` of an irradiance on its
// far side (the others: nothing).
fn bsdf_through_reflectance(s: SurfaceData, cos_o: f32) -> vec3<f32> {
    if surface_transmission_directional(s) <= 0.0 { return surface_transmission(s); }
    let reflected = bsdf_reflected(bsdf_albedo(cos_o, bsdf_alphas(s)), s.specular_f0);
    return bsdf_through_colour(s, reflected) * bsdf_through_share(s, cos_o);
}

// A surface seen from `wo` with its frame and what depends on the view,
// made once where many lights light it (a lighting model's pixel):
// `bsdf_eval_prepared` then builds no frame and fits no view albedo a
// light. `bsdf_eval(s, wo, wi)` is `bsdf_eval_prepared(bsdf_prepare(s, wo),
// wi)`.
struct BsdfPrepared {
    s: SurfaceData,
    frame: BsdfFrame,
    // World/frame-space view direction (`wo`, unit, toward the eye).
    wo: vec3<f32>,
    // `wo` in the frame, above its horizon (`bsdf_local_view`).
    lo: vec3<f32>,
    alpha: vec2<f32>,
    // The specular lobe's multiple-scattering factor at `wo`.
    compensation: vec3<f32>,
    // The diffuse lobe's factors but the light's: `bsdf_diffuse_reflectance`
    // over pi, times the normalisation for the reciprocal lobe.
    diffuse: vec3<f32>,
    // The normal of the face a clear coat lies on.
    coat_n: vec3<f32>,
    // The share of the base its layers leave (`bsdf_layers_keep`; within
    // `compensation` and `diffuse`).
    keep: f32,
    // What a thin surface lets through toward the view (`bsdf_through_colour`).
    through: vec3<f32>,
}

// Azimuth-aware diffuse reflectance seen from world/frame direction `wo`:
// uses `bsdf_albedo_dir` in the surface's tangent frame so anisotropic
// surfaces match `bsdf_eval`'s diffuse lobe integral at every view azimuth.
fn bsdf_diffuse_reflectance_dir(s: SurfaceData, wo: vec3<f32>) -> vec3<f32> {
    let alpha = bsdf_alphas(s);
    if alpha.x == alpha.y {
        return bsdf_diffuse_reflectance(s, max(dot(s.normal, wo), 1e-4));
    }
    let lo = bsdf_local_view(bsdf_frame(s), wo);
    let e = bsdf_albedo_dir(lo, alpha);
    return bsdf_diffuse_albedo(s) * (1.0 - bsdf_reflected(e, s.specular_f0)) * bsdf_layers_keep(s, lo.z);
}

fn bsdf_prepare(s: SurfaceData, wo: vec3<f32>) -> BsdfPrepared {
    return bsdf_prepare_on(s, wo, s.normal);
}

// `bsdf_prepare` for a surface drawn on a face of normal `face`, which its
// clear coat follows (`bsdf_coat_normal`).
fn bsdf_prepare_on(s: SurfaceData, wo: vec3<f32>, face: vec3<f32>) -> BsdfPrepared {
    var p = bsdf_prepare_base(s, wo);
    if bsdf_has_layers(s) {
        p.coat_n = bsdf_coat_normal(s, face);
        p.keep = bsdf_layers_keep(s, dot(p.coat_n, wo));
        p.compensation *= p.keep;
        p.diffuse *= p.keep;
    }
    return p;
}

// `bsdf_prepare` below the surface's layers.
fn bsdf_prepare_base(s: SurfaceData, wo: vec3<f32>) -> BsdfPrepared {
    let frame = bsdf_frame(s);
    let lo = bsdf_local_view(frame, wo);
    let alpha = bsdf_alphas(s);
    let e = bsdf_albedo_dir(lo, alpha);
    let reflected = bsdf_reflected(e, s.specular_f0);
    var diffuse = bsdf_diffuse_albedo(s) * (1.0 - reflected) / BSDF_PI;
    if (s.flags & SURFACE_FLAG_SUBSURFACE) == 0u {
        diffuse *= bsdf_diffuse_normalisation(alpha, s.specular_f0);
    }
    return BsdfPrepared(s, frame, wo, lo, alpha, bsdf_compensation(e, s.specular_f0), diffuse, s.normal, 1.0, bsdf_through_colour(s, reflected));
}

// ── Layers ───────────────────────────────────────────────────────────────────

fn bsdf_has_layers(s: SurfaceData) -> bool {
    return (s.flags & BSDF_LAYERS) != 0u;
}

// The normal a clear coat over a face of normal `face` has: a lacquer lies
// smooth over the base's normal map. A face more than 60 degrees from the
// shading normal is no answer for this surface (a depth edge's), and the
// shading normal stands in.
fn bsdf_coat_normal(s: SurfaceData, face: vec3<f32>) -> vec3<f32> {
    return select(s.normal, face, dot(face, s.normal) > 0.5);
}

// What the surface's layers reflect of light from every direction above, seen
// from `cos_o`: each its lobe's albedo.
fn bsdf_layers_albedo(s: SurfaceData, cos_o: f32) -> vec3<f32> {
    if (s.flags & SURFACE_FLAG_CLEARCOAT) != 0u {
        return s.subsurface_color.x * bsdf_specular_albedo(bsdf_albedo(cos_o, bsdf_coat_alpha(s)), BSDF_COAT_F0);
    }
    if (s.flags & SURFACE_FLAG_SHEEN) != 0u {
        return s.subsurface_color * min(bsdf_sheen_albedo_fit(cos_o, s.subsurface_radius), 1.0);
    }
    return vec3<f32>(0.0);
}

// The share of the base the layers leave, seen from `cos_o`: one share for
// the three colours, the most reflected one's, so a coloured sheen does not
// tint the base with its complement.
fn bsdf_layers_keep(s: SurfaceData, cos_o: f32) -> f32 {
    if !bsdf_has_layers(s) { return 1.0; }
    let taken = bsdf_layers_albedo(s, cos_o);
    return max(1.0 - max(taken.x, max(taken.y, taken.z)), 0.0);
}

// The layers' lobes times the cosine, for the light toward `wi`.
fn bsdf_layers(p: BsdfPrepared, wi: vec3<f32>) -> vec3<f32> {
    return bsdf_layers_lobe(p.s, p.coat_n, p.wo, wi);
}

fn bsdf_layers_lobe(s: SurfaceData, coat_n: vec3<f32>, wo: vec3<f32>, wi: vec3<f32>) -> vec3<f32> {
    if (s.flags & SURFACE_FLAG_CLEARCOAT) != 0u {
        return bsdf_coat_lobe(s, coat_n, wo, wi);
    }
    if (s.flags & SURFACE_FLAG_SHEEN) != 0u {
        return s.subsurface_color * bsdf_sheen_lobe(s.normal, wo, wi, s.subsurface_radius);
    }
    return vec3<f32>(0.0);
}

// The coat's surface: a plain one on `coat_n`.
fn bsdf_coat_frame(s: SurfaceData, coat_n: vec3<f32>) -> BsdfFrame {
    var coat = s;
    coat.normal = coat_n;
    coat.flags = 0u;
    return bsdf_frame(coat);
}

fn bsdf_coat_alpha(s: SurfaceData) -> vec2<f32> {
    return vec2<f32>(clamp(s.subsurface_radius * s.subsurface_radius, BSDF_MIN_ALPHA, BSDF_MAX_ALPHA));
}

fn bsdf_coat_lobe(s: SurfaceData, coat_n: vec3<f32>, wo: vec3<f32>, wi: vec3<f32>) -> vec3<f32> {
    let frame = bsdf_coat_frame(s, coat_n);
    let li = bsdf_to_local(frame, wi);
    if li.z <= 0.0 { return vec3<f32>(0.0); }
    let lo = bsdf_local_view(frame, wo);
    let f = bsdf_fresnel(max(dot(normalize(lo + li), lo), 0.0), BSDF_COAT_F0);
    return s.subsurface_color.x * bsdf_specular(bsdf_coat_alpha(s), lo, li, f);
}

fn bsdf_sheen_lobe(n: vec3<f32>, wo: vec3<f32>, wi: vec3<f32>, roughness: f32) -> f32 {
    let cos_i = dot(n, wi);
    if cos_i <= 0.0 { return 0.0; }
    let cos_o = max(dot(n, wo), 1e-3);
    let cos_h = dot(n, normalize(wo + wi));
    let inv = 1.0 / max(roughness * roughness, BSDF_SHEEN_MIN_ALPHA);
    let sin2 = max(1.0 - cos_h * cos_h, BSDF_SHEEN_MIN_SIN2);
    let d = (2.0 + inv) * pow(sin2, 0.5 * inv) / (2.0 * BSDF_PI);
    let v = 1.0 / (4.0 * (cos_i + cos_o - cos_i * cos_o));
    return d * v * cos_i / max(bsdf_sheen_albedo_fit(cos_o, roughness), 1.0);
}

// GGX's specular lobe times the cosine, `F D V cos_i`, from local `lo` (the
// view, above the horizon: `bsdf_local_view`) and local `li` (the light,
// above it), Fresnel `f` given.
fn bsdf_specular(alpha: vec2<f32>, lo: vec3<f32>, li: vec3<f32>, f: vec3<f32>) -> vec3<f32> {
    let h = normalize(lo + li);
    return f * (bsdf_ggx_d(h, alpha) * bsdf_ggx_v(lo, li, alpha) * li.z);
}

// Smith's height-correlated masking-shadowing over `4 n.wo n.wi` for GGX
// (Heitz 2014): `G2 = 1 / (1 + Lambda(wo) + Lambda(wi))`, and with
// `1 + Lambda(w) = |(ax w.x, ay w.y, w.z)| / (2 w.z) + 1/2` the cosines
// cancel: `V = 1 / (2 (n.wi |A wo| + n.wo |A wi|))` (Filament's
// `V_SmithGGXCorrelated`, anisotropic). Both local vectors above the
// horizon.
fn bsdf_ggx_v(lo: vec3<f32>, li: vec3<f32>, alpha: vec2<f32>) -> f32 {
    let a = vec3<f32>(alpha, 1.0);
    return 0.5 / (li.z * length(lo * a) + lo.z * length(li * a));
}

// The wrap of a subsurface surface's diffuse lobe.
fn bsdf_wrap(s: SurfaceData) -> f32 {
    return 0.2 + 0.4 * (1.0 - s.roughness);
}

fn bsdf_eval(s: SurfaceData, wo: vec3<f32>, wi: vec3<f32>) -> vec3<f32> {
    return bsdf_eval_prepared(bsdf_prepare(s, wo), wi);
}

// A crown's gloss: a Fresnel sheen of the view and sun directions alone, on
// both sides of the normal (`SURFACE_FLAG_CROWN_SHEEN`), 1.05 / (8 pi) at
// normal reflection.
fn bsdf_crown_sheen(s: SurfaceData, wo: vec3<f32>, wi: vec3<f32>) -> vec3<f32> {
    if (s.flags & SURFACE_FLAG_CROWN_SHEEN) == 0u {
        return vec3<f32>(0.0);
    }
    let sheen_h = wo + wi;
    let sheen_vdh = select(0.0, max(dot(wo, sheen_h / length(sheen_h)), 0.0), dot(sheen_h, sheen_h) > 1e-12);
    let sheen_f = 0.04 + 0.96 * pow(1.0 - sheen_vdh, 5.0);
    return vec3<f32>(1.05 * sheen_f / (8.0 * BSDF_PI));
}

fn bsdf_eval_prepared(p: BsdfPrepared, wi: vec3<f32>) -> vec3<f32> {
    if bsdf_has_layers(p.s) {
        return bsdf_eval_base(p, wi) + bsdf_layers(p, wi);
    }
    return bsdf_eval_base(p, wi);
}

// How much of light from `wi` the surface shows, for choosing among many lights:
// the luminance of `bsdf_eval_prepared` without the share the specular lobe
// takes from the diffuse one on the light's side (`bsdf_reflected`), whose fit
// costs a third of the lobes. Above 0 wherever `bsdf_eval_prepared` is, so an
// estimate that divides by it stays unbiased. Layers are weighed whole.
fn bsdf_weight(p: BsdfPrepared, wi: vec3<f32>) -> f32 {
    if bsdf_has_layers(p.s) { return bsdf_luminance(bsdf_eval_prepared(p, wi)); }
    return bsdf_luminance(bsdf_base_lobes(p, wi, false));
}

// `bsdf_eval_prepared` below its layers.
fn bsdf_eval_base(p: BsdfPrepared, wi: vec3<f32>) -> vec3<f32> {
    return bsdf_base_lobes(p, wi, true);
}

// The base's lobes; `reciprocal`: with the diffuse lobe's light side.
fn bsdf_base_lobes(p: BsdfPrepared, wi: vec3<f32>, reciprocal: bool) -> vec3<f32> {
    let s = p.s;
    let li = bsdf_to_local(p.frame, wi);
    let cos_i = li.z;
    let crown_sheen = bsdf_crown_sheen(s, p.wo, wi);
    // What a thin two-sided surface lets through: from behind, and for a crown
    // or a directional share from the front as well, added to what the front
    // takes.
    var through = vec3<f32>(0.0);
    if (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u {
        through = p.through / BSDF_PI * bsdf_through_light(s, p.wo, wi, cos_i);
    }
    if cos_i <= 0.0 {
        return through + crown_sheen;
    }
    let specular = select(bsdf_specular_lobe(p, li), crown_sheen, (s.flags & SURFACE_FLAG_CROWN_SHEEN) != 0u);
    if (s.flags & SURFACE_FLAG_SUBSURFACE) != 0u {
        // The wrapped lobe normalised over the hemisphere it lights.
        let w = bsdf_wrap(s);
        return p.diffuse * ((cos_i + w) / (1.0 + 2.0 * w)) + specular + through;
    }
    // The reciprocal lobe's light side: what the specular lobe leaves of
    // light arriving from `wi`, scaled on a crown's front by `surface_crown_spread`.
    var left = vec3<f32>(1.0);
    if reciprocal { left -= bsdf_reflected(bsdf_albedo_dir(li, p.alpha), s.specular_f0); }
    return p.diffuse * left * (cos_i * surface_crown_spread(s)) + specular + through;
}

// `bsdf_eval_prepared` without its specular lobe and layers as a reflectance times a
// light: `bsdf_body_reflectance(p) * bsdf_body_light(p, wi) / pi`. A signal of
// the light alone (the lights' direct pass) is filtered across a surface's
// texture and has its reflectance back where it is shown, light that comes
// through a leaf included.
fn bsdf_body_reflectance(p: BsdfPrepared) -> vec3<f32> {
    let e = bsdf_albedo_dir(p.lo, p.alpha);
    return bsdf_diffuse_albedo(p.s) * (1.0 - bsdf_reflected(e, p.s.specular_f0)) * p.keep + p.through;
}

// The share of light arriving from `wi` that `bsdf_body_reflectance` reflects
// or lets through (its cosine included): each of the two lobes' own, averaged
// by their colours. Without a body (black, or metal) the front lobe's.
fn bsdf_body_light(p: BsdfPrepared, wi: vec3<f32>) -> vec3<f32> {
    let cos_i = dot(p.frame.n, wi);
    var front = vec3<f32>(0.0);
    if cos_i > 0.0 {
        if (p.s.flags & SURFACE_FLAG_SUBSURFACE) != 0u {
            let w = bsdf_wrap(p.s);
            front = vec3<f32>((cos_i + w) / (1.0 + 2.0 * w));
        } else {
            let e = bsdf_albedo_dir(bsdf_to_local(p.frame, wi), p.alpha);
            front = (1.0 - bsdf_reflected(e, p.s.specular_f0)) * bsdf_diffuse_normalisation(p.alpha, p.s.specular_f0)
                * (cos_i * surface_crown_spread(p.s));
        }
    }
    let colour = p.through;
    let body = bsdf_body_reflectance(p);
    if all(colour <= vec3<f32>(0.0)) { return front; }
    let through = bsdf_through_light(p.s, p.wo, wi, cos_i);
    return select(front, mix(front, vec3<f32>(through), colour / max(body, vec3<f32>(1e-20))), body > vec3<f32>(0.0));
}

// `bsdf_eval_prepared`'s specular lobe (compensated, times the cosine) and
// its layers for the light toward `wi`: what a consumer that writes its
// specular light apart from its diffuse light (the lights' direct pass)
// takes, the body being the rest.
fn bsdf_eval_specular(p: BsdfPrepared, wi: vec3<f32>) -> vec3<f32> {
    if bsdf_has_layers(p.s) {
        return bsdf_specular_base(p, wi) + bsdf_layers(p, wi);
    }
    return bsdf_specular_base(p, wi);
}

// What `bsdf_eval_specular` integrates to over every direction: what a signal
// of the specular light is divided by to be filtered, and multiplied by where
// it is shown.
fn bsdf_specular_albedo_of(p: BsdfPrepared) -> vec3<f32> {
    let base = bsdf_reflected(bsdf_albedo_dir(p.lo, p.alpha), p.s.specular_f0);
    if !bsdf_has_layers(p.s) { return base; }
    return base * p.keep + bsdf_layers_albedo(p.s, dot(p.coat_n, p.wo));
}

fn bsdf_specular_base(p: BsdfPrepared, wi: vec3<f32>) -> vec3<f32> {
    if (p.s.flags & SURFACE_FLAG_CROWN_SHEEN) != 0u {
        return bsdf_crown_sheen(p.s, p.wo, wi);
    }
    let li = bsdf_to_local(p.frame, wi);
    if li.z <= 0.0 {
        return vec3<f32>(0.0);
    }
    return bsdf_specular_lobe(p, li);
}

// The compensated specular lobe times the cosine for local `li` above the
// horizon.
fn bsdf_specular_lobe(p: BsdfPrepared, li: vec3<f32>) -> vec3<f32> {
    let h = normalize(p.lo + li);
    let f = bsdf_fresnel(max(dot(h, p.lo), 0.0), p.s.specular_f0);
    return bsdf_specular(p.alpha, p.lo, li, f) * p.compensation;
}

// A cosine-distributed local direction about +z.
fn bsdf_cosine_direction(u: vec2<f32>) -> vec3<f32> {
    let r = sqrt(u.x);
    let phi = 2.0 * BSDF_PI * u.y;
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u.x, 0.0)));
}

// The density of `bsdf_sample`'s directions through a thin surface at `cos_i`
// (n.wi): the cosine behind it for an even glow, and the cosine wrapped by
// `BSDF_THROUGH_WRAP` for the directional share.
fn bsdf_through_pdf(directional: f32, cos_i: f32) -> f32 {
    let even = max(-cos_i, 0.0) / BSDF_PI;
    if directional <= 0.0 { return even; }
    let over = 1.0 + BSDF_THROUGH_WRAP;
    return mix(even, max(BSDF_THROUGH_WRAP - cos_i, 0.0) / (BSDF_PI * over * over), directional);
}

// A local direction drawn with it, `u.x` choosing the part.
fn bsdf_through_direction(directional: f32, u: vec3<f32>) -> vec3<f32> {
    if u.x >= directional { return -bsdf_cosine_direction(u.yz); }
    let along = sqrt(u.y) * (1.0 + BSDF_THROUGH_WRAP) - BSDF_THROUGH_WRAP;
    let r = sqrt(max(1.0 - along * along, 0.0));
    let phi = 2.0 * BSDF_PI * u.z;
    return vec3<f32>(r * cos(phi), r * sin(phi), -along);
}

// A visible normal of GGX seen from local `wo` (above the surface), from two
// uniform numbers: Dupuy and Benyoub 2023, "Sampling Visible GGX Normals
// with Spherical Caps".
fn bsdf_sample_visible_normal(wo: vec3<f32>, alpha: vec2<f32>, u: vec2<f32>) -> vec3<f32> {
    let v = normalize(vec3<f32>(wo.x * alpha.x, wo.y * alpha.y, wo.z));
    let phi = 2.0 * BSDF_PI * u.x;
    let z = (1.0 - u.y) * (1.0 + v.z) - v.z;
    let sin_theta = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    let h = vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), z) + v;
    return normalize(vec3<f32>(h.x * alpha.x, h.y * alpha.y, max(h.z, 0.0)));
}

// GGX's distribution of normals at local half vector `h` (unit):
// `1 / (pi ax ay (hx^2/ax^2 + hy^2/ay^2 + hz^2)^2)`, multiplied through by
// `(ax ay)^2` so that near the peak (`hz` near 1, small alphas) nothing is
// taken from 1: `h.x` and `h.y` come from the frame's own dot products
// (Filament's `D_GGX_Anisotropic`; its isotropic `D_GGX` takes
// `1 - n.h^2` from `cross(n, h)` for the same reason). The evaluation and
// the visible normals' density both read it.
fn bsdf_ggx_d(h: vec3<f32>, alpha: vec2<f32>) -> f32 {
    let a2 = alpha.x * alpha.y;
    let v = vec3<f32>(alpha.y * h.x, alpha.x * h.y, a2 * h.z);
    let w2 = a2 / dot(v, v);
    return a2 * w2 * w2 / BSDF_PI;
}

// Smith's Lambda for GGX along local direction `w`.
fn bsdf_smith_lambda(w: vec3<f32>, alpha: vec2<f32>) -> f32 {
    let z2 = max(w.z * w.z, 1e-12);
    let a2 = (alpha.x * alpha.x * w.x * w.x + alpha.y * alpha.y * w.y * w.y) / z2;
    return 0.5 * (sqrt(1.0 + a2) - 1.0);
}

// The share of `bsdf_sample`'s draws each lobe takes (diffuse, specular,
// through, clear coat): in proportion to an estimate of what it reflects
// toward `wo`. A sheen's share is the diffuse lobe's: it is as wide.
fn bsdf_lobe_weights(s: SurfaceData, cos_o: f32) -> vec4<f32> {
    let f = bsdf_fresnel(cos_o, s.specular_f0);
    var albedo = s.albedo.rgb;
    if (s.flags & SURFACE_FLAG_SUBSURFACE) != 0u {
        albedo = mix(albedo, s.subsurface_color, 0.5);
    }
    let keep = bsdf_layers_keep(s, cos_o);
    let layers = bsdf_luminance(bsdf_layers_albedo(s, cos_o));
    let coated = (s.flags & SURFACE_FLAG_CLEARCOAT) != 0u;
    let diffuse = bsdf_luminance(albedo * (1.0 - s.metallic) * (1.0 - f)) * keep + select(layers, 0.0, coated);
    let through = select(0.0, bsdf_luminance(s.subsurface_color), (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u);
    let w = vec4<f32>(diffuse, bsdf_luminance(f) * keep, through, select(0.0, layers, coated));
    let sum = w.x + w.y + w.z + w.w;
    if !(sum > 0.0) { return vec4<f32>(0.0); }
    return w / sum;
}

// `wo` in the surface's frame, held just above its horizon (a shading
// normal can turn from the eye; the visible normals need a view above it).
fn bsdf_local_view(frame: BsdfFrame, wo: vec3<f32>) -> vec3<f32> {
    let l = bsdf_to_local(frame, wo);
    return normalize(vec3<f32>(l.xy, max(l.z, 1e-4)));
}

fn bsdf_pdf(s: SurfaceData, wo: vec3<f32>, wi: vec3<f32>) -> f32 {
    let frame = bsdf_frame(s);
    let lo = bsdf_local_view(frame, wo);
    let lobes = bsdf_lobe_weights(s, lo.z);
    let cos_i = dot(s.normal, wi);
    // The specular lobe's visible normals reflect `wo` below the horizon
    // too (those samples carry no light): its density is counted wherever
    // the half vector is a microfacet's, so a direction the light through
    // a thin surface shares is weighed by both lobes' densities.
    let specular = bsdf_visible_normal_pdf(lo, bsdf_to_local(frame, wi), bsdf_alphas(s));
    let directional = surface_transmission_directional(s);
    var pdf = select(lobes.z * -cos_i, lobes.x * cos_i, cos_i > 0.0) / BSDF_PI + lobes.y * specular;
    if directional > 0.0 {
        pdf = lobes.x * max(cos_i, 0.0) / BSDF_PI + lobes.z * bsdf_through_pdf(directional, cos_i) + lobes.y * specular;
    }
    if lobes.w > 0.0 {
        let coat = bsdf_coat_frame(s, s.normal);
        pdf += lobes.w * bsdf_visible_normal_pdf(bsdf_local_view(coat, wo), bsdf_to_local(coat, wi), bsdf_coat_alpha(s));
    }
    return pdf;
}

// The density with which `bsdf_sample_visible_normal` reflects local `lo`
// into local `li`.
fn bsdf_visible_normal_pdf(lo: vec3<f32>, li: vec3<f32>, alpha: vec2<f32>) -> f32 {
    let h = normalize(lo + li);
    // Opposite directions have no half vector: no density, not a NaN.
    if !(h.z > 0.0) { return 0.0; }
    let g1 = 1.0 / (1.0 + bsdf_smith_lambda(lo, alpha));
    return g1 * bsdf_ggx_d(h, alpha) / (4.0 * lo.z);
}

fn bsdf_sample(s: SurfaceData, wo: vec3<f32>, u: vec3<f32>) -> BsdfSample {
    let none = BsdfSample(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0), 0.0, BSDF_LOBE_NONE);
    let frame = bsdf_frame(s);
    let lo = bsdf_local_view(frame, wo);
    let lobes = bsdf_lobe_weights(s, lo.z);
    if lobes.x + lobes.y + lobes.z + lobes.w <= 0.0 { return none; }
    var wi: vec3<f32>;
    var lobe: u32;
    if u.x < lobes.x {
        wi = bsdf_to_world(frame, bsdf_cosine_direction(u.yz));
        lobe = BSDF_LOBE_DIFFUSE;
    } else if u.x < lobes.x + lobes.y {
        let h = bsdf_sample_visible_normal(lo, bsdf_alphas(s), u.yz);
        wi = bsdf_to_world(frame, reflect(-lo, h));
        lobe = BSDF_LOBE_SPECULAR;
    } else if u.x < lobes.x + lobes.y + lobes.w {
        let coat = bsdf_coat_frame(s, s.normal);
        let coat_lo = bsdf_local_view(coat, wo);
        let h = bsdf_sample_visible_normal(coat_lo, bsdf_coat_alpha(s), u.yz);
        wi = bsdf_to_world(coat, reflect(-coat_lo, h));
        lobe = BSDF_LOBE_COAT;
    } else {
        // What is left of `u.x` chooses between the even glow and the lobe.
        let part = clamp((u.x - (1.0 - lobes.z)) / max(lobes.z, 1e-6), 0.0, 0.999999);
        let li = bsdf_through_direction(surface_transmission_directional(s), vec3<f32>(part, u.yz));
        wi = bsdf_to_world(frame, li);
        // The lobe wraps past the edge: such a sample stays on the view's side.
        lobe = select(BSDF_LOBE_THROUGH, BSDF_LOBE_DIFFUSE, li.z > 0.0);
    }
    let pdf = bsdf_pdf(s, wo, wi);
    if !(pdf > 0.0) { return none; }
    return BsdfSample(wi, bsdf_eval(s, wo, wi) / pdf, pdf, lobe);
}

// BEGIN helio-bsdf-fit (generated by `cargo run --release -p helio-bsdf-fit`; do not edit)
// The largest error of `bsdf_albedo_fit`'s two numbers against quadrature
// of the lobe, relative to the lobe's albedo `E` (so of `E_s` at any f0
// and f90 too), over n.wo 0.02 to 1 and every alpha from the floor to 1.
const BSDF_ALBEDO_FIT_ERROR: f32 = 0.0048;
// The largest relative error of `bsdf_albedo_aniso_fit` over the
// anisotropic check grid (up to 500:1 aspect ratio, all azimuths).
const BSDF_ALBEDO_ANISO_FIT_ERROR: f32 = 0.0252;

fn bsdf_albedo_fit(cos_o: f32, alpha: f32) -> vec2<f32> {
    let mu = clamp(cos_o, 0.02, 1.0);
    let t = alpha * sqrt(1.0 - mu * mu) / mu;
    let g = (2.0 / (1.0 + sqrt(1.0 + t * t)) - 0.5) * 2;
    let s = (sqrt(mu) - 0.5707107) * 2.329432;
    let r = (sqrt(alpha) - 0.5225) * 2.094241;
    let g1 = g;
    let g2 = g1 * g;
    let g3 = g2 * g;
    let g4 = g3 * g;
    let g5 = g4 * g;
    let s1 = s;
    let s2 = s1 * s;
    let s3 = s2 * s;
    let s4 = s3 * s;
    let s5 = s4 * s;
    var e = 0.0;
    e += (-1.5153985e1 + r * (1.2427056e1 + r * (1.3939553e1 + r * (-1.02653265e1 + r * (-1.3067414e-1 + r * (-1.0614603e-2))))));
    e += s1 * (-2.5736992e1 + r * (-2.4832817e1 + r * (3.1386847e1 + r * (5.1427776e-1 + r * (1.8290086e0)))));
    e += s2 * (7.8593864e0 + r * (-3.622607e1 + r * (1.1005064e0 + r * (-4.4211e0))));
    e += s3 * (1.1612809e1 + r * (-4.1699805e0 + r * (2.9119742e0)));
    e += s4 * (8.754451e-1 + r * (-3.5138005e-1));
    e += s5 * (1.0349578e-2);
    e += g1 * (4.3248455e1 + r * (1.2894723e-1 + r * (-2.669311e1 + r * (-9.677489e-1 + r * (-1.5319207e0)))));
    e += g1 * s1 * (5.102801e1 + r * (3.976809e1 + r * (-4.223043e0 + r * (1.142806e1))));
    e += g1 * s2 * (-2.2358902e0 + r * (1.26001425e1 + r * (-1.4332996e1)));
    e += g1 * s3 * (-4.9254484e0 + r * (9.617894e0));
    e += g1 * s4 * (-1.2199651e0);
    e += g2 * (-2.8496828e1 + r * (-2.6974901e1 + r * (-1.0722509e1 + r * (3.7716322e0))));
    e += g2 * s1 * (-2.4705349e1 + r * (1.7467236e1 + r * (-5.085419e0)));
    e += g2 * s2 * (-2.2514719e1 + r * (1.0800994e1));
    e += g2 * s3 * (-4.151651e0);
    e += g3 * (-1.4847113e-1 + r * (-2.4859605e0 + r * (1.1312557e1)));
    e += g3 * s1 * (1.0821985e1 + r * (-1.6433498e1));
    e += g3 * s2 * (1.2870746e1);
    e += g4 * (-2.2450383e0 + r * (8.266894e0));
    e += g4 * s1 * (-7.410734e0);
    e += g5 * (1.5135517e0);
    var b = 0.0;
    b += (-9.315094e0 + r * (8.911849e0 + r * (7.088239e-1 + r * (1.6080548e-1 + r * (-1.9178642e-1 + r * (5.81203e-3))))));
    b += s1 * (-2.0186186e1 + r * (7.224515e0 + r * (-5.827723e0 + r * (1.4707053e0 + r * (-2.6855066e-1)))));
    b += s2 * (-1.1164472e1 + r * (1.0832581e1 + r * (-2.5714543e0 + r * (4.5932472e-1))));
    b += s3 * (-6.6365314e0 + r * (2.3229985e0 + r * (-4.2878475e-2)));
    b += s4 * (-1.3469199e0 + r * (-2.8290157e-3));
    b += s5 * (3.126341e-2);
    b += g1 * (2.6571342e1 + r * (-1.6373873e1 + r * (6.8196044e0 + r * (-2.0384746e0 + r * (4.6618667e-1)))));
    b += g1 * s1 * (5.2879543e1 + r * (-3.5558186e1 + r * (9.785814e0 + r * (-2.814248e0))));
    b += g1 * s2 * (3.978886e1 + r * (-1.8848e1 + r * (3.9473236e0)));
    b += g1 * s3 * (1.126606e1 + r * (-2.3980958e0));
    b += g1 * s4 * (1.1443857e0);
    b += g2 * (-2.728872e1 + r * (1.3181197e1 + r * (-8.527181e0 + r * (2.753803e0))));
    b += g2 * s1 * (-5.367073e1 + r * (3.028336e1 + r * (-6.302278e0)));
    b += g2 * s2 * (-3.5288044e1 + r * (9.380931e0));
    b += g2 * s3 * (-4.6382213e0);
    b += g3 * (1.484626e1 + r * (-5.1957183e0 + r * (2.002214e0)));
    b += g3 * s1 * (2.3530222e1 + r * (-3.6787708e0));
    b += g3 * s2 * (7.6214604e0);
    b += g4 * (-5.027364e0 + r * (-7.84186e-2));
    b += g4 * s1 * (-3.5198183e0);
    b += g5 * (4.039382e-1);
    return vec2<f32>(e, b);
}

fn bsdf_albedo_aniso_fit(lo: vec3<f32>, alpha: vec2<f32>) -> vec2<f32> {
    let ax = max(alpha.x, BSDF_MIN_ALPHA);
    let ay = max(alpha.y, BSDF_MIN_ALPHA);
    if ax == ay {
        return bsdf_albedo_fit(lo.z, ax);
    }
    let mu = clamp(lo.z, 0.02, 1.0);
    let xy2 = lo.x * lo.x + lo.y * lo.y;
    let sin2 = max(1.0 - mu * mu, 0.0);
    let xy_scale = select(0.0, sin2 / xy2, xy2 > 1e-12);
    let lx2 = lo.x * lo.x * xy_scale;
    let ly2 = lo.y * lo.y * xy_scale;
    let a2_xy = ax * ax * lx2 + ay * ay * ly2;
    let a2_yx = ay * ay * lx2 + ax * ax * ly2;
    let a_o = max(sqrt(a2_xy + ax * ay * mu * mu), BSDF_MIN_ALPHA);
    let a_p = max(sqrt(a2_yx + ax * ay * mu * mu), BSDF_MIN_ALPHA);
    let bo = bsdf_albedo_fit(mu, a_o);
    let bp = bsdf_albedo_fit(mu, a_p);
    let g = (2.0 * mu / (mu + sqrt(a2_xy + mu * mu)) - 0.5) * 2;
    let s = (sqrt(mu) - 0.5707107) * 2.329432;
    let rx = sqrt(ax);
    let ry = sqrt(ay);
    let dr = abs(rx - ry);
    let r = (0.5 * (rx + ry) - 0.5225) * 2.094241;
    let d = dr * 2.0 - 1.0;
    let c = (lx2 - ly2) * select(-1.0, 1.0, rx >= ry);
    let g1 = g;
    let g2 = g1 * g;
    let g3 = g2 * g;
    let s1 = s;
    let s2 = s1 * s;
    let s3 = s2 * s;
    let r1 = r;
    let r2 = r1 * r;
    let r3 = r2 * r;
    let d1 = d;
    let d2 = d1 * d;
    let d3 = d2 * d;
    var ae0 = 0.0;
    ae0 += (6.598553e-1 + c * (-2.2263397e-1 + c * (9.455748e-3 + c * (1.8578479e-2))));
    ae0 += d1 * (-5.071247e-1 + c * (6.567486e-2 + c * (5.17179e-2)));
    ae0 += d2 * (9.4423026e-2 + c * (8.687916e-2));
    ae0 += d3 * (9.8385895e-3);
    ae0 += r1 * (-9.994435e-1 + c * (4.762215e-2 + c * (-6.0965035e-2)));
    ae0 += r1 * d1 * (-2.905314e-1 + c * (2.7124178e-1));
    ae0 += r1 * d2 * (1.3101134e-1);
    ae0 += r2 * (4.2551035e-1 + c * (7.748015e-2));
    ae0 += r2 * d1 * (6.2064403e-1);
    ae0 += r3 * (-2.8478622e-1);
    ae0 += s1 * (1.9807992e0 + c * (-3.6241543e-1 + c * (-7.008886e-3)));
    ae0 += s1 * d1 * (-4.8241398e-1 + c * (9.445253e-2));
    ae0 += s1 * d2 * (2.3774436e-1);
    ae0 += s1 * r1 * (-1.1610292e0 + c * (-3.212016e-1));
    ae0 += s1 * r1 * d1 * (-1.3211247e0);
    ae0 += s1 * r2 * (1.219236e0);
    ae0 += s2 * (1.136587e0 + c * (-9.9730015e-2));
    ae0 += s2 * d1 * (1.9642685e-2);
    ae0 += s2 * r1 * (-6.6181624e-1);
    ae0 += s3 * (8.688125e-3);
    ae0 += g1 * (-1.8545417e0 + c * (3.199335e-1 + c * (6.8565734e-2)));
    ae0 += g1 * d1 * (3.7537336e-1 + c * (4.451971e-2));
    ae0 += g1 * d2 * (-1.6897637e-1);
    ae0 += g1 * r1 * (1.069736e0 + c * (4.8944464e-1));
    ae0 += g1 * r1 * d1 * (1.3174262e0);
    ae0 += g1 * r2 * (-1.0509875e0);
    ae0 += g1 * s1 * (-3.351088e0 + c * (1.0729635e-1));
    ae0 += g1 * s1 * d1 * (-2.55789e-2);
    ae0 += g1 * s1 * r1 * (1.778349e0);
    ae0 += g1 * s2 * (-1.4976528e0);
    ae0 += g2 * (1.4413549e0 + c * (2.1106459e-1));
    ae0 += g2 * d1 * (3.427223e-1);
    ae0 += g2 * r1 * (-2.1487416e-1);
    ae0 += g2 * s1 * (1.3863891e0);
    ae0 += g3 * (-2.8353018e-1);
    var ae1 = 0.0;
    ae1 += (1.3110112e0 + c * (-4.9723592e-1 + c * (4.751579e-2 + c * (1.54958125e-2))));
    ae1 += d1 * (-1.2846262e0 + c * (8.849031e-2 + c * (2.1739267e-2)));
    ae1 += d2 * (-3.229814e-3 + c * (-4.708128e-2));
    ae1 += d3 * (-1.6768987e-1);
    ae1 += r1 * (-1.01543e0 + c * (-7.1230495e-1 + c * (2.537319e-1)));
    ae1 += r1 * d1 * (3.5700017e-1 + c * (-8.112357e-2));
    ae1 += r1 * d2 * (3.3523515e-1);
    ae1 += r2 * (-6.082205e-1 + c * (1.0973862e0));
    ae1 += r2 * d1 * (-9.493805e-2);
    ae1 += r3 * (1.8509578e-2);
    ae1 += s1 * (3.1078055e0 + c * (-5.065649e-1 + c * (-6.1310385e-3)));
    ae1 += s1 * d1 * (-6.452325e-1 + c * (1.9925192e-1));
    ae1 += s1 * d2 * (2.3951681e-1);
    ae1 += s1 * r1 * (-1.4275471e0 + c * (-1.5844667e0));
    ae1 += s1 * r1 * d1 * (-3.263555e-1);
    ae1 += s1 * r2 * (-2.4794675e-1);
    ae1 += s2 * (1.3661473e0 + c * (4.870908e-1));
    ae1 += s2 * d1 * (-1.9926542e-2);
    ae1 += s2 * r1 * (-1.6122463e-1);
    ae1 += s3 * (2.65239e-1);
    ae1 += g1 * (-2.5211248e0 + c * (-2.2781578e-1 + c * (1.2318189e-1)));
    ae1 += g1 * d1 * (7.812396e-1 + c * (-1.3849822e-1));
    ae1 += g1 * d2 * (-1.03359334e-1);
    ae1 += g1 * r1 * (-5.699421e-2 + c * (1.9001304e0));
    ae1 += g1 * r1 * d1 * (4.0534994e-1);
    ae1 += g1 * r2 * (1.0179312e0);
    ae1 += g1 * s1 * (-2.746408e0 + c * (-7.332298e-1));
    ae1 += g1 * s1 * d1 * (-3.898311e-2);
    ae1 += g1 * s1 * r1 * (4.0927657e-1);
    ae1 += g1 * s2 * (-5.314435e-1);
    ae1 += g2 * (1.5002768e-1 + c * (7.300797e-1));
    ae1 += g2 * d1 * (9.249045e-1);
    ae1 += g2 * r1 * (1.8156079e0);
    ae1 += g2 * s1 * (-1.1249996e0);
    ae1 += g3 * (1.2322088e0);
    var ab0 = 0.0;
    ab0 += (-8.5781306e-2 + c * (1.3333748e-2 + c * (4.8768774e-2 + c * (-3.1160794e-2))));
    ab0 += d1 * (4.2284615e-2 + c * (1.9557877e-2 + c * (-3.8982981e-3)));
    ab0 += d2 * (-1.841691e-2 + c * (2.8182993e-2));
    ab0 += d3 * (1.1312216e-2);
    ab0 += r1 * (9.9345155e-2 + c * (1.3338838e-3 + c * (-1.8087747e-2)));
    ab0 += r1 * d1 * (-3.563514e-2 + c * (1.0184952e-1));
    ab0 += r1 * d2 * (4.185309e-2);
    ab0 += r2 * (-2.01135e-2 + c * (7.1077935e-2));
    ab0 += r2 * d1 * (2.5195722e-2);
    ab0 += r3 * (8.473364e-3);
    ab0 += s1 * (-2.8429595e-1 + c * (2.2493204e-2 + c * (2.8676044e-2)));
    ab0 += s1 * d1 * (5.4662307e-3 + c * (-4.43939e-2));
    ab0 += s1 * d2 * (-4.367928e-2);
    ab0 += s1 * r1 * (4.874846e-2 + c * (-5.4661073e-2));
    ab0 += s1 * r1 * d1 * (-6.731979e-2);
    ab0 += s1 * r2 * (-8.711575e-2);
    ab0 += s2 * (-1.5898941e-1 + c * (8.636767e-3));
    ab0 += s2 * d1 * (-2.3451628e-2);
    ab0 += s2 * r1 * (2.9998394e-2);
    ab0 += s3 * (1.2663917e-3);
    ab0 += g1 * (2.1859442e-1 + c * (3.604864e-2 + c * (-6.710078e-2)));
    ab0 += g1 * d1 * (-6.720021e-3 + c * (5.998971e-2));
    ab0 += g1 * d2 * (5.593658e-2);
    ab0 += g1 * r1 * (-7.1261905e-2 + c * (1.250515e-1));
    ab0 += g1 * r1 * d1 * (1.073764e-1);
    ab0 += g1 * r2 * (1.5230274e-1);
    ab0 += g1 * s1 * (3.509898e-1 + c * (-3.7845213e-2));
    ab0 += g1 * s1 * d1 * (-1.1631922e-2);
    ab0 += g1 * s1 * r1 * (-2.527974e-1);
    ab0 += g1 * s2 * (1.7088445e-1);
    ab0 += g2 * (-1.1813391e-1 + c * (-1.1467186e-2));
    ab0 += g2 * d1 * (1.8150064e-3);
    ab0 += g2 * r1 * (1.4001381e-1);
    ab0 += g2 * s1 * (-1.3860033e-1);
    ab0 += g3 * (3.7963063e-2);
    var ab1 = 0.0;
    ab1 += (-3.40511e-1 + c * (2.2010776e-1 + c * (1.0043456e-1 + c * (-3.7525136e-3))));
    ab1 += d1 * (1.4665633e-1 + c * (-7.259865e-2 + c * (-1.1804157e-2)));
    ab1 += d2 * (1.5617628e-1 + c * (-1.4939195e-1));
    ab1 += d3 * (-4.64231e-2);
    ab1 += r1 * (4.093892e-1 + c * (-2.3337117e-1 + c * (-5.341868e-2)));
    ab1 += r1 * d1 * (-4.4349933e-1 + c * (3.957258e-1));
    ab1 += r1 * d2 * (1.6218962e-1);
    ab1 += r2 * (8.860618e-1 + c * (-3.302713e-1));
    ab1 += r2 * d1 * (-1.7621331e-1);
    ab1 += r3 * (6.479419e-2);
    ab1 += s1 * (-2.917636e-1 + c * (2.4517491e-1 + c * (1.6173549e-1)));
    ab1 += s1 * d1 * (1.2256643e-1 + c * (-2.3888826e-1));
    ab1 += s1 * d2 * (8.850976e-2);
    ab1 += s1 * r1 * (-4.1504222e-1 + c * (-1.7155065e-1));
    ab1 += s1 * r1 * d1 * (-3.8169888e-1);
    ab1 += s1 * r2 * (5.976681e-1);
    ab1 += s2 * (6.132006e-1 + c * (1.6712995e-1));
    ab1 += s2 * d1 * (2.6621277e-2);
    ab1 += s2 * r1 * (-1.6999808e-1);
    ab1 += s3 * (2.2254702e-1);
    ab1 += g1 * (4.4181216e-1 + c * (-2.2351491e-1 + c * (-5.9089176e-2)));
    ab1 += g1 * d1 * (-2.2071525e-1 + c * (1.9663236e-1));
    ab1 += g1 * d2 * (-5.951379e-2);
    ab1 += g1 * r1 * (4.124598e-1 + c * (-8.6878866e-2));
    ab1 += g1 * r1 * d1 * (5.443122e-1);
    ab1 += g1 * r2 * (-3.625528e-1);
    ab1 += g1 * s1 * (-2.8098876e-2 + c * (-3.0954823e-1));
    ab1 += g1 * s1 * d1 * (-4.1086176e-1);
    ab1 += g1 * s1 * r1 * (2.46963e-1);
    ab1 += g1 * s2 * (-9.434291e-2);
    ab1 += g2 * (1.0964605e-1 + c * (-3.8147229e-3));
    ab1 += g2 * d1 * (2.8660557e-1);
    ab1 += g2 * r1 * (-4.108383e-1);
    ab1 += g2 * s1 * (2.1704473e-1);
    ab1 += g3 * (-1.0157042e-2);
    return vec2<f32>(clamp(bo.x + dr * ae0 + (bp.x - bo.x) * ae1, 1e-4, 1.0), clamp(bo.y + dr * ab0 + (bp.y - bo.y) * ab1, 0.0, 1.0));
}

fn bsdf_albedo_average_fit(alpha: f32) -> vec3<f32> {
    let r = sqrt(max(alpha, BSDF_MIN_ALPHA));
    return vec3<f32>(1.0002542e0, 4.6559487e-2, 4.6985175e-2) + r * (vec3<f32>(-6.7448174e-3, 3.0418068e-2, 1.3577564e-2) + r * (vec3<f32>(6.2386364e-2, -2.169039e-1, -1.5259889e-2) + r * (vec3<f32>(-5.392124e-1, -3.95758e-1, -1.017293e0) + r * (vec3<f32>(-2.6468532e0, 1.6996605e0, 2.5629537e0) + r * (vec3<f32>(4.0279646e0, -1.759829e0, -2.3310714e0) + r * (vec3<f32>(-1.4887158e0, 5.987317e-1, 7.453129e-1)))))));
}

fn bsdf_albedo_average_aniso_fit(alpha: vec2<f32>) -> vec3<f32> {
    let ax = max(alpha.x, BSDF_MIN_ALPHA);
    let ay = max(alpha.y, BSDF_MIN_ALPHA);
    let base = bsdf_albedo_average_fit(sqrt(ax * ay));
    if ax == ay {
        return base;
    }
    let rx = sqrt(ax);
    let ry = sqrt(ay);
    let d_a = abs(rx - ry) / (rx + ry);
    let r = (sqrt(rx * ry) - 0.5225) * 2.094241;
    let d = d_a * 2.0 - 1.0;
    let r1 = r;
    let r2 = r1 * r;
    let r3 = r2 * r;
    let r4 = r3 * r;
    let d1 = d;
    let d2 = d1 * d;
    let d3 = d2 * d;
    let d4 = d3 * d;
    var am = vec3<f32>(0.0);
    am += vec3<f32>(-8.4014815e-1, -2.5471877e-2, -1.7696513e-2);
    am += d1 * vec3<f32>(-1.274858e-1, 6.0133226e-3, 2.2689162e-3);
    am += d2 * vec3<f32>(1.8155947e-1, 7.143601e-3, 5.711738e-3);
    am += d3 * vec3<f32>(-1.3351879e0, 3.812146e-2, 7.057097e-2);
    am += d4 * vec3<f32>(-1.6590209e0, 2.5125027e-2, 4.1928343e-2);
    am += r1 * vec3<f32>(-1.279583e0, 4.272917e-2, 5.9508525e-2);
    am += r1 * d1 * vec3<f32>(1.4968868e0, -8.789458e-3, -4.903267e-2);
    am += r1 * d2 * vec3<f32>(2.023036e-2, 6.685566e-2, 7.111095e-2);
    am += r1 * d3 * vec3<f32>(-3.4158912e0, 1.0788678e-1, 1.8470338e-1);
    am += r2 * vec3<f32>(1.2721336e0, -1.5848909e-2, -3.4996938e-2);
    am += r2 * d1 * vec3<f32>(3.7333908e0, -1.0447858e-1, -2.0309763e-1);
    am += r2 * d2 * vec3<f32>(-2.1929577e-1, 6.856059e-2, 9.582107e-2);
    am += r3 * vec3<f32>(3.1830137e0, -1.8092072e-1, -2.7810106e-1);
    am += r3 * d1 * vec3<f32>(2.5903027e0, -1.1370761e-1, -1.8411136e-1);
    am += r4 * vec3<f32>(1.5635473e0, -9.373746e-2, -1.6771285e-1);
    return base + (d_a * d_a) * am;
}
// END helio-bsdf-fit

// BEGIN helio-sheen-fit (generated by `cargo run --release -p helio-bsdf-fit`; do not edit)
// The largest error of `bsdf_sheen_albedo_fit` against quadrature of the
// lobe, over n.wo 0.02 to 1 and every roughness it takes.
const BSDF_SHEEN_FIT_ERROR: f32 = 0.0055;

fn bsdf_sheen_albedo_fit(cos_o: f32, roughness: f32) -> f32 {
    let mu = clamp(cos_o, 0.02, 1.0);
    let q = 1.0 / clamp(roughness, sqrt(BSDF_SHEEN_MIN_ALPHA), 1.0);
    var h = 0.0;
    h = h * mu + (1.2014159e0 + q * (-6.13392e-1 + q * (6.524793e-1)));
    h = h * mu + (-1.1250516e0 + q * (-1.6514057e0 + q * (-7.156224e-1)));
    h = h * mu + (1.0941061e0 + q * (2.017439e0 + q * (5.765905e-2)));
    h = h * mu + (-8.139702e-1 + q * (-1.5277144e0 + q * (-4.907871e-3)));
    h = h * mu + (-9.4973105e-1 + q * (4.9242467e-1 + q * (-3.5352457e-2)));
    return exp(h);
}
// END helio-sheen-fit
