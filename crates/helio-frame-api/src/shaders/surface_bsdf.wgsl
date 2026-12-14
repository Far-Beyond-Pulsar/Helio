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
//   bsdf_prepare(s, wo), bsdf_eval_prepared(p, wi)
//                             `bsdf_eval` with the surface's frame and what
//                             depends on the view made once, for a model that
//                             lights a point by many lights (the deferred
//                             lighting: building the frame a light cost it
//                             0.1 ms in indoor_cathedral_gi)
//   bsdf_eval_specular(p, wi) `bsdf_eval_prepared`'s specular lobe alone
//                             (the diffuse lobe is the rest)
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
//   `aniso_rotation` for `SURFACE_FLAG_ANISOTROPIC`), never below
//   `BSDF_MIN_ALPHA`: `F D V cos_i` with `V = G2 / (4 n.wo n.wi)`, G2 Smith's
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
//   from behind passes as `subsurface_color / pi` (Lambert on the far side).
//
// Sampling: the diffuse and through lobes by the cosine, the specular lobe
// by GGX's visible normals (Heitz 2018; spherical caps, Dupuy and Benyoub
// 2023). Importance sampling needs no particular BSDF: every density is the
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

// `bsdf_sample`'s lobes.
const BSDF_LOBE_NONE: u32 = 0u;
const BSDF_LOBE_DIFFUSE: u32 = 1u;
const BSDF_LOBE_SPECULAR: u32 = 2u;
const BSDF_LOBE_THROUGH: u32 = 3u;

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
// spread for a specular bounce. At least `BSDF_MIN_ALPHA`.
fn bsdf_alphas(s: SurfaceData) -> vec2<f32> {
    if (s.flags & SURFACE_FLAG_ANISOTROPIC) != 0u {
        return max(vec2<f32>(s.roughness_aniso_x, s.roughness_aniso_y), vec2<f32>(BSDF_MIN_ALPHA));
    }
    return vec2<f32>(max(s.roughness * s.roughness, BSDF_MIN_ALPHA));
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

// The specular lobe's albedo seen at `cos` (`bsdf_albedo_fit`: `x` with
// `F = 1`, `y` Schlick's share) for widths `alpha`. An anisotropic lobe
// reads the isotropic one of `sqrt(ax ay)` (the same area of slopes): no fit
// of an anisotropic lobe's albedo, which depends on the view's azimuth.
// Against quadrature over widths 0.002 to 1, views and azimuths it is up to
// 0.09 below (0.002 by 0.15) and 0.47 above (0.002 by 1) the lobe's, 0.03
// below and 0.08 above at widths 2:1.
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
    let m = bsdf_albedo_average_fit(sqrt(alpha.x * alpha.y));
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
    return bsdf_diffuse_albedo(s) * (1.0 - bsdf_reflected(e, s.specular_f0));
}

// The directional albedo reflected into view angle `cos_o` (`bsdf_albedo`
// over `s`): diffuse plus specular directional albedo, non-zero even for
// black-albedo metals/mirrors with specular_f0 > 0.
fn bsdf_directional_albedo(s: SurfaceData, cos_o: f32) -> vec3<f32> {
    let e = bsdf_albedo(cos_o, bsdf_alphas(s));
    let spec = bsdf_reflected(e, s.specular_f0);
    return bsdf_diffuse_albedo(s) * (1.0 - spec) + spec;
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
}

fn bsdf_prepare(s: SurfaceData, wo: vec3<f32>) -> BsdfPrepared {
    let frame = bsdf_frame(s);
    let lo = bsdf_local_view(frame, wo);
    let alpha = bsdf_alphas(s);
    let e = bsdf_albedo(lo.z, alpha);
    var diffuse = bsdf_diffuse_albedo(s) * (1.0 - bsdf_reflected(e, s.specular_f0)) / BSDF_PI;
    if (s.flags & SURFACE_FLAG_SUBSURFACE) == 0u {
        diffuse *= bsdf_diffuse_normalisation(alpha, s.specular_f0);
    }
    return BsdfPrepared(s, frame, wo, lo, alpha, bsdf_compensation(e, s.specular_f0), diffuse);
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
    let s = p.s;
    let li = bsdf_to_local(p.frame, wi);
    let cos_i = li.z;
    // A crown's light through its leaves: a broad lobe over the whole sphere of
    // directions (`SURFACE_FLAG_BROAD_TRANSMISSION`), added to what the front
    // takes.
    let broad = (s.flags & (SURFACE_FLAG_TWO_SIDED | SURFACE_FLAG_BROAD_TRANSMISSION)) == (SURFACE_FLAG_TWO_SIDED | SURFACE_FLAG_BROAD_TRANSMISSION);
    let crown_sheen = bsdf_crown_sheen(s, p.wo, wi);
    let through_broad = select(vec3<f32>(0.0), s.subsurface_color / BSDF_PI * (0.5 * (1.0 - cos_i)), broad);
    if cos_i <= 0.0 {
        // From behind: only what a thin two-sided surface lets through, plus crown sheen.
        if broad {
            return through_broad + crown_sheen;
        }
        if (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u && cos_i < -1e-4 {
            return s.subsurface_color / BSDF_PI * -cos_i + crown_sheen;
        }
        return crown_sheen;
    }
    let specular = select(bsdf_specular_lobe(p, li), crown_sheen, (s.flags & SURFACE_FLAG_CROWN_SHEEN) != 0u);
    if (s.flags & SURFACE_FLAG_SUBSURFACE) != 0u {
        // The wrapped lobe normalised over the hemisphere it lights.
        let w = bsdf_wrap(s);
        return p.diffuse * ((cos_i + w) / (1.0 + 2.0 * w)) + specular + through_broad;
    }
    // The reciprocal lobe's light side: what the specular lobe leaves of
    // light arriving from `wi`, scaled on a crown's front by `surface_crown_spread`.
    let e = bsdf_albedo(cos_i, p.alpha);
    return p.diffuse * (1.0 - bsdf_reflected(e, s.specular_f0)) * (cos_i * surface_crown_spread(s)) + specular + through_broad;
}

// `bsdf_eval_prepared`'s specular lobe alone (compensated, times the
// cosine) for the light toward `wi`: what a consumer that writes its
// specular light apart from its diffuse light (the lights' direct pass)
// takes, the diffuse lobe being the rest.
fn bsdf_eval_specular(p: BsdfPrepared, wi: vec3<f32>) -> vec3<f32> {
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
// through): in proportion to an estimate of what it reflects toward `wo`.
fn bsdf_lobe_weights(s: SurfaceData, cos_o: f32) -> vec3<f32> {
    let f = bsdf_fresnel(cos_o, s.specular_f0);
    var albedo = s.albedo.rgb;
    if (s.flags & SURFACE_FLAG_SUBSURFACE) != 0u {
        albedo = mix(albedo, s.subsurface_color, 0.5);
    }
    let diffuse = bsdf_luminance(albedo * (1.0 - s.metallic) * (1.0 - f));
    let through = select(0.0, bsdf_luminance(s.subsurface_color), (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u);
    let w = vec3<f32>(diffuse, bsdf_luminance(f), through);
    let sum = w.x + w.y + w.z;
    if !(sum > 0.0) { return vec3<f32>(0.0); }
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
    let h = normalize(lo + bsdf_to_local(frame, wi));
    var specular = 0.0;
    if h.z > 0.0 {
        let alpha = bsdf_alphas(s);
        let g1 = 1.0 / (1.0 + bsdf_smith_lambda(lo, alpha));
        specular = g1 * bsdf_ggx_d(h, alpha) / (4.0 * lo.z);
    }
    let diffuse = select(lobes.z * -cos_i, lobes.x * cos_i, cos_i > 0.0) / BSDF_PI;
    return diffuse + lobes.y * specular;
}

fn bsdf_sample(s: SurfaceData, wo: vec3<f32>, u: vec3<f32>) -> BsdfSample {
    let none = BsdfSample(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0), 0.0, BSDF_LOBE_NONE);
    let frame = bsdf_frame(s);
    let lo = bsdf_local_view(frame, wo);
    let lobes = bsdf_lobe_weights(s, lo.z);
    if lobes.x + lobes.y + lobes.z <= 0.0 { return none; }
    var wi: vec3<f32>;
    var lobe: u32;
    if u.x < lobes.x {
        wi = bsdf_to_world(frame, bsdf_cosine_direction(u.yz));
        lobe = BSDF_LOBE_DIFFUSE;
    } else if u.x < lobes.x + lobes.y {
        let h = bsdf_sample_visible_normal(lo, bsdf_alphas(s), u.yz);
        wi = bsdf_to_world(frame, reflect(-lo, h));
        lobe = BSDF_LOBE_SPECULAR;
    } else {
        wi = -bsdf_to_world(frame, bsdf_cosine_direction(u.yz));
        lobe = BSDF_LOBE_THROUGH;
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

fn bsdf_albedo_average_fit(alpha: f32) -> vec3<f32> {
    let r = sqrt(max(alpha, BSDF_MIN_ALPHA));
    return vec3<f32>(1.0002542e0, 4.6559487e-2, 4.6985175e-2) + r * (vec3<f32>(-6.7448174e-3, 3.0418068e-2, 1.3577564e-2) + r * (vec3<f32>(6.2386364e-2, -2.169039e-1, -1.5259889e-2) + r * (vec3<f32>(-5.392124e-1, -3.95758e-1, -1.017293e0) + r * (vec3<f32>(-2.6468532e0, 1.6996605e0, 2.5629537e0) + r * (vec3<f32>(4.0279646e0, -1.759829e0, -2.3310714e0) + r * (vec3<f32>(-1.4887158e0, 5.987317e-1, 7.453129e-1)))))));
}
// END helio-bsdf-fit
