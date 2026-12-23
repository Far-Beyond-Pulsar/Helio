//! The frame's specular lobe's directional albedo, fitted (`frame_bsdf`'s
//! `bsdf_albedo_fit` and `bsdf_albedo_average_fit`, written into
//! `helio-frame-api/src/shaders/surface_bsdf.wgsl` between [`BEGIN`] and
//! [`END`] by this crate's binary).
//!
//! The lobe is `bsdf_specular`'s: GGX of width `alpha` (Walter et al. 2007)
//! with Smith's height-correlated masking-shadowing (Heitz 2014), Schlick's
//! Fresnel `f0 + (f90 - f0) (1 - wo.h)^5`. Its directional albedo is linear
//! in the two reflectances, the split sum's pair (Karis 2013):
//!
//! ```text
//! E_s(mu, alpha, f0, f90) = f0 (E - B) + f90 B
//! E = int D V cos_i d omega_i            (the lobe with F = 1)
//! B = int D V cos_i (1 - wo.h)^5 d omega_i
//! ```
//!
//! [`moments`] integrates both by quadrature over the half vector (the
//! distribution cancels). Each is fitted by the polynomial of total degree
//! [`DEGREE`] (56 terms) in three variables of the view cosine `mu` and
//! `alpha`:
//!
//! - `g = 1 / (1 + Lambda(mu))` (Smith's masking of the view, `2 / (1 +
//!   sqrt(1 + alpha^2 tan^2))`): the albedo falls toward grazing views as
//!   the view's masking does, a sharp fall at small `alpha` that no
//!   polynomial in `mu` follows (the best of 81 terms in `mu`, `sqrt(mu)` and
//!   `sqrt(alpha)` alone was 0.019 off),
//! - `s = sqrt(mu)` and `r = sqrt(alpha)` (perceptual roughness).
//!
//! Minimax in error relative to `E` (Lawson's iteratively reweighted least
//! squares, [`lawson`]), so that `E - B`, `B` and `E_s` are all within
//! [`Fit::bound`] of quadrature relative to the lobe's whole albedo `E`, and
//! a compensation that divides by `E` is within the same bound. Degree 4
//! (35 terms) reaches 0.0041 absolute but not 0.005 relative; backward
//! elimination from degree 5 toward the relative bound keeps all 56.
//!
//! The cosine-weighted hemispherical means (`2 int x mu dmu`) of `E`, `B`
//! and `B / E` ([`averages`]) are degree-[`AVERAGE_DEGREE`] polynomials in
//! `r`.
//!
//! Every number depends only on this crate's constants: the same
//! coefficients on every machine.

use std::f64::consts::PI;

pub mod sheen;

/// The narrowest lobe the surface contract has (`BSDF_MIN_ALPHA`).
pub const MIN_ALPHA: f64 = 0.002025;
/// The fit's grazing end: views below it take its value (n.wo 0.02).
pub const MIN_COS: f64 = 0.02;
/// Quadrature points per dimension ([`moments`]): within 3e-5 of 800 at
/// the grid's worst points (grazing, smallest alpha).
pub const QUADRATURE: usize = 400;
/// The hemispherical means' polynomial degree in `r`.
pub const AVERAGE_DEGREE: usize = 6;
/// Lawson's iterations.
pub const LAWSON_ITERATIONS: usize = 300;

/// The generated region's first and last lines in `surface_bsdf.wgsl`.
pub const BEGIN: &str = "// BEGIN helio-bsdf-fit";
pub const END: &str = "// END helio-bsdf-fit";

/// A monomial `g^a s^b r^c` as `[a, b, c]`.
pub type Term = [u8; 3];

/// The polynomials' total degree in `g`, `s` and `r`.
pub const DEGREE: u8 = 5;

/// A 5-variable anisotropic residual monomial `g^a s^b r_g^c d_a^d c2^e`.
pub type AnisoTerm = [u8; 5];

/// Total degree of each anisotropic residual polynomial (`E` and `B` deltas
/// combining a `delta_r` residual and an `(e_p - e_o)` cross-axis blend,
/// vanishing identically on isotropic surfaces).
pub const ANISO_DEGREE: u8 = 3;

/// Total degree of the 2D anisotropic hemispherical average correction in
/// `(r_g, d_a)` (multiplied by `d_a^2`).
pub const ANISO_AVERAGE_DEGREE: u8 = 4;

/// Quadrature points per dimension for anisotropic training/checking.
pub const ANISO_QUADRATURE: usize = 96;

/// Lawson iterations for the anisotropic fits.
pub const ANISO_LAWSON_ITERATIONS: usize = 100;

/// Every 5-variable monomial of total degree at most [`ANISO_DEGREE`].
pub fn aniso_terms() -> Vec<AnisoTerm> {
    let mut out = Vec::new();
    for a in 0..=ANISO_DEGREE {
        for b in 0..=ANISO_DEGREE - a {
            for c in 0..=ANISO_DEGREE - a - b {
                for d in 0..=ANISO_DEGREE - a - b - c {
                    for e in 0..=ANISO_DEGREE - a - b - c - d {
                        out.push([a, b, c, d, e]);
                    }
                }
            }
        }
    }
    out
}

/// Every 2-variable monomial `(r_g^a, d_a^b)` of total degree at most
/// [`ANISO_AVERAGE_DEGREE`].
pub fn aniso_average_terms() -> Vec<[u8; 2]> {
    let mut out = Vec::new();
    for a in 0..=ANISO_AVERAGE_DEGREE {
        for b in 0..=ANISO_AVERAGE_DEGREE - a {
            out.push([a, b]);
        }
    }
    out
}

/// `[E, B]` of an anisotropic GGX lobe of widths `(ax, ay)` seen from
/// polar cosine `cos_o` and azimuth `phi_o` (`wo = (sin_o cos phi_o,
/// sin_o sin phi_o, cos_o)`), by half-vector quadrature where the slope
/// distribution cancels identically.
pub fn moments_aniso(ax: f64, ay: f64, cos_o: f64, phi_o: f64, n: usize) -> [f64; 2] {
    let sin_o = (1.0 - cos_o * cos_o).max(0.0).sqrt();
    let wo = [sin_o * phi_o.cos(), sin_o * phi_o.sin(), cos_o];
    let a_len = |w: [f64; 3]| (ax * ax * w[0] * w[0] + ay * ay * w[1] * w[1] + w[2] * w[2]).sqrt();
    let a_o = a_len(wo);
    let m = 2 * n;
    let trig: Vec<(f64, f64)> = (0..m)
        .map(|j| {
            let psi = (j as f64 + 0.5) / m as f64 * (2.0 * PI);
            (psi.cos(), psi.sin())
        })
        .collect();
    let (mut e, mut b) = (0.0, 0.0);
    for i in 0..n {
        let u = (i as f64 + 0.5) / n as f64;
        let t = 1.0 - u * u;
        let rho = (t / (1.0 - t)).sqrt();
        for &(c, s) in &trig {
            let sx = ax * rho * c;
            let sy = ay * rho * s;
            let inv = 1.0 / (1.0 + sx * sx + sy * sy).sqrt();
            let h = [sx * inv, sy * inv, inv];
            let oh = wo[0] * h[0] + wo[1] * h[1] + wo[2] * h[2];
            if oh <= 0.0 {
                continue;
            }
            let wi = [
                2.0 * oh * h[0] - wo[0],
                2.0 * oh * h[1] - wo[1],
                2.0 * oh * h[2] - wo[2],
            ];
            if wi[2] <= 0.0 {
                continue;
            }
            let v = 0.5 / (wi[2] * a_o + wo[2] * a_len(wi));
            let base = v * wi[2] * 4.0 * oh / h[2] * 2.0 * u;
            let o = 1.0 - oh;
            e += base;
            b += base * o * o * o * o * o;
        }
    }
    let count = (n * m) as f64;
    [e / count, b / count]
}

/// Cosine-weighted hemispherical means `[E_avg, B_avg, (B / E)_avg]` of an
/// anisotropic GGX lobe `(ax, ay)`.
pub fn averages_aniso(ax: f64, ay: f64, n: usize) -> [f64; 3] {
    let k_mu = 48;
    let k_phi = 8;
    let mut out = [0.0; 3];
    for p in 0..k_phi {
        let phi = (p as f64 + 0.5) / k_phi as f64 * (0.5 * PI);
        for i in 0..k_mu {
            let x = (i as f64 + 0.5) / k_mu as f64;
            let w = 4.0 * x * x * x / (k_mu * k_phi) as f64;
            let [e, b] = moments_aniso(ax, ay, (x * x).max(1e-6), phi, n);
            out[0] += w * e;
            out[1] += w * b;
            out[2] += w * b / e;
        }
    }
    out
}

/// Smooth, pole-free anisotropic variables for `(lo, ax, ay)`:
/// returns `(a_o, a_p, dr, [g_o, s, r_m, dr_n, c2])` where `a_o` and `a_p` are
/// the smooth along-view and cross-view alphas (`sqrt(ax*ay)` at `mu = 1`),
/// `dr = |rx - ry|`, `r_m = 0.5 * (rx + ry)`, and `c2 = (lx2 - ly2) * sign(rx - ry)`.
pub fn aniso_variables(lo: [f64; 3], ax: f64, ay: f64) -> (f64, f64, f64, [f64; 5]) {
    let mu = lo[2].clamp(MIN_COS, 1.0);
    let xy2 = lo[0] * lo[0] + lo[1] * lo[1];
    let sin2 = (1.0 - mu * mu).max(0.0);
    let xy_scale = if xy2 > 1e-12 { sin2 / xy2 } else { 0.0 };
    let lx2 = lo[0] * lo[0] * xy_scale;
    let ly2 = lo[1] * lo[1] * xy_scale;
    let a2_xy = ax * ax * lx2 + ay * ay * ly2;
    let a2_yx = ay * ay * lx2 + ax * ax * ly2;
    let a_o = (a2_xy + ax * ay * mu * mu).sqrt().max(MIN_ALPHA);
    let a_p = (a2_yx + ax * ay * mu * mu).sqrt().max(MIN_ALPHA);
    let g_o = 2.0 * mu / (mu + (a2_xy + mu * mu).sqrt());
    let rx = ax.max(MIN_ALPHA).sqrt();
    let ry = ay.max(MIN_ALPHA).sqrt();
    let dr = (rx - ry).abs();
    let r_m = 0.5 * (rx + ry);
    let sign = if rx >= ry { 1.0 } else { -1.0 };
    let c2 = if dr > 0.0 { (lx2 - ly2) * sign } else { 0.0 };
    let v = [
        (g_o - f64::from(CENTRE[0])) * f64::from(SCALE[0]),
        (mu.sqrt() - f64::from(CENTRE[1])) * f64::from(SCALE[1]),
        (r_m - f64::from(CENTRE[2])) * f64::from(SCALE[2]),
        dr * 2.0 - 1.0,
        c2,
    ];
    (a_o, a_p, dr, v)
}

fn aniso_monomial(t: AnisoTerm, v: [f64; 5]) -> f64 {
    v[0].powi(t[0] as i32)
        * v[1].powi(t[1] as i32)
        * v[2].powi(t[2] as i32)
        * v[3].powi(t[3] as i32)
        * v[4].powi(t[4] as i32)
}

/// Anisotropic training grid points `(cos_o, phi_o, ax, ay)` with `ax > ay`.
pub fn aniso_training_points() -> Vec<(f64, f64, f64, f64)> {
    let cosines = [
        0.02, 0.035, 0.06, 0.10, 0.16, 0.24, 0.35, 0.48, 0.62, 0.76, 0.88, 1.0,
    ];
    let phis = [0.0, 0.125 * PI, 0.25 * PI, 0.375 * PI, 0.5 * PI];
    let rs = [
        0.045, 0.07, 0.10, 0.15, 0.22, 0.31, 0.42, 0.55, 0.70, 0.85, 1.0,
    ];
    let mut pts = Vec::new();
    for i in 0..rs.len() {
        for j in (i + 1)..rs.len() {
            let ay = alpha_of(rs[i]);
            let ax = alpha_of(rs[j]);
            for &c in &cosines {
                if c >= 1.0 {
                    pts.push((c, 0.0, ax, ay));
                } else {
                    for &p in &phis {
                        pts.push((c, p, ax, ay));
                    }
                }
            }
        }
    }
    pts
}

/// Unseen anisotropic check grid covering low-to-extreme aspect ratios
/// (including `0.002025 x 1.0`) and interior cosines/azimuths.
pub fn aniso_check_points() -> Vec<(f64, f64, f64, f64)> {
    let cosines = [0.02, 0.03, 0.06, 0.1, 0.2, 0.35, 0.55, 0.78, 0.95, 1.0];
    let phis = [0.0, 0.1 * PI, 0.22 * PI, 0.35 * PI, 0.5 * PI];
    let pairs = [
        (0.045, 0.10),
        (0.045, 0.30),
        (0.045, 0.65),
        (0.045, 1.00),
        (0.12, 0.25),
        (0.12, 0.70),
        (0.22, 0.50),
        (0.22, 0.92),
        (0.40, 0.85),
        (0.55, 1.00),
    ];
    let mut pts = Vec::new();
    for &(ry, rx) in &pairs {
        let ay = alpha_of(ry);
        let ax = alpha_of(rx);
        for &c in &cosines {
            if c >= 1.0 {
                pts.push((c, 0.0, ax, ay));
            } else {
                for &p in &phis {
                    pts.push((c, p, ax, ay));
                }
            }
        }
    }
    pts
}

/// Every monomial of total degree at most [`DEGREE`] (56), in the order
/// the shader sums them.
pub fn terms() -> Vec<Term> {
    let mut out = Vec::new();
    for a in 0..=DEGREE {
        for b in 0..=DEGREE - a {
            for c in 0..=DEGREE - a - b {
                out.push([a, b, c]);
            }
        }
    }
    out
}

/// `[E, B]` of the lobe of width `alpha` seen from `cos_o`, by quadrature
/// over the half vector: with `t` uniform in [0, 1) for `tan^2 theta_h =
/// alpha^2 t / (1 - t)` and `phi` uniform, `D cos theta_h d omega_h = dt dphi
/// / 2 pi`, and `d omega_i = 4 (wo.h) d omega_h`, so the distribution
/// cancels: `int V cos_i 4 (wo.h) / cos theta_h dt dphi / 2 pi`. `t = 1 -
/// u^2` takes out the integrand's `1 / sqrt(1 - t)` toward the horizon;
/// `phi` over half the circle (the view is in the x-z plane).
pub fn moments(alpha: f64, cos_o: f64, n: usize) -> [f64; 2] {
    let wo = [(1.0 - cos_o * cos_o).max(0.0).sqrt(), 0.0, cos_o];
    let a = |w: [f64; 3]| (alpha * alpha * (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2]).sqrt();
    let a_o = a(wo);
    let trig: Vec<(f64, f64)> = (0..n)
        .map(|j| {
            let phi = (j as f64 + 0.5) / n as f64 * PI;
            (phi.cos(), phi.sin())
        })
        .collect();
    let (mut e, mut b) = (0.0, 0.0);
    for i in 0..n {
        let u = (i as f64 + 0.5) / n as f64;
        let t = 1.0 - u * u;
        let tan2 = alpha * alpha * t / (1.0 - t);
        let cos_h = 1.0 / (1.0 + tan2).sqrt();
        let sin_h = (1.0 - cos_h * cos_h).max(0.0).sqrt();
        for &(c, s) in &trig {
            let h = [sin_h * c, sin_h * s, cos_h];
            let oh = wo[0] * h[0] + wo[2] * h[2];
            if oh <= 0.0 {
                continue;
            }
            let wi = [
                2.0 * oh * h[0] - wo[0],
                2.0 * oh * h[1],
                2.0 * oh * h[2] - wo[2],
            ];
            if wi[2] <= 0.0 {
                continue;
            }
            let v = 0.5 / (wi[2] * a_o + wo[2] * a(wi));
            let base = v * wi[2] * 4.0 * oh / cos_h * 2.0 * u;
            let o = 1.0 - oh;
            e += base;
            b += base * o * o * o * o * o;
        }
    }
    let count = (n * n) as f64;
    [e / count, b / count]
}

/// [`moments`] over a grid (`cos_o` by `roughness`, `alpha = roughness^2`
/// floored at [`MIN_ALPHA`]), on every core: `[roughness][cos_o]`.
pub fn table(cosines: &[f64], roughnesses: &[f64], n: usize) -> Vec<Vec<[f64; 2]>> {
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
    let mut out = vec![Vec::new(); roughnesses.len()];
    std::thread::scope(|scope| {
        let chunks: Vec<_> = out
            .chunks_mut(roughnesses.len().div_ceil(threads))
            .enumerate()
            .map(|(k, chunk)| {
                let first = k * roughnesses.len().div_ceil(threads);
                scope.spawn(move || {
                    for (i, row) in chunk.iter_mut().enumerate() {
                        let alpha = alpha_of(roughnesses[first + i]);
                        *row = cosines.iter().map(|&c| moments(alpha, c, n)).collect();
                    }
                })
            })
            .collect();
        for c in chunks {
            c.join().expect("a quadrature thread");
        }
    });
    out
}

/// `alpha` of perceptual `roughness`, floored as the BSDF floors it.
pub fn alpha_of(roughness: f64) -> f64 {
    (roughness * roughness).max(MIN_ALPHA)
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
        .collect()
}

/// The grid the fit is made on: `(cos_o, roughness)`, n.wo every 0.01 from
/// 0.02 to 0.2, then 40 to 1; roughness 0.045 (the floor) to 1 in 40.
pub fn training_grid() -> (Vec<f64>, Vec<f64>) {
    let mut cosines = linspace(0.02, 0.2, 19);
    cosines.extend(linspace(0.22, 1.0, 40));
    (cosines, linspace(0.045, 1.0, 40))
}

/// The grid the fit is checked on, none of whose interior points it was
/// made on: the midpoints of [`training_grid`], both ends and points just
/// inside them.
pub fn check_grid() -> (Vec<f64>, Vec<f64>) {
    let (c, r) = training_grid();
    let mids = |v: &[f64]| {
        v.windows(2)
            .map(|w| 0.5 * (w[0] + w[1]))
            .collect::<Vec<_>>()
    };
    let mut cosines = vec![0.02, 0.025];
    cosines.extend(mids(&c));
    cosines.extend([0.999, 1.0]);
    let mut roughnesses = vec![0.045, 0.05];
    roughnesses.extend(mids(&r));
    roughnesses.push(1.0);
    (cosines, roughnesses)
}

/// The fit's variables `[g, s, r]` at `cos_o` (clamped to [`MIN_COS`]) and
/// `alpha`.
pub fn variables(cos_o: f64, alpha: f64) -> [f64; 3] {
    let mu = cos_o.clamp(MIN_COS, 1.0);
    let t = alpha * (1.0 - mu * mu).sqrt() / mu;
    let raw = [2.0 / (1.0 + (1.0 + t * t).sqrt()), mu.sqrt(), alpha.sqrt()];
    [0, 1, 2].map(|k| (raw[k] - f64::from(CENTRE[k])) * f64::from(SCALE[k]))
}

/// Each variable is used moved onto [-1, 1] over its range (`(x - CENTRE)
/// SCALE`): `g` over [0, 1], `sqrt(mu)` over [sqrt(0.02), 1], `r` over
/// [0.045, 1]. Raw monomials on [0, 1] take coefficients past 1500 whose
/// cancellation cost 0.0008 in f32; centred, they stay under 100.
pub const CENTRE: [f32; 3] = [0.5, 0.5707107, 0.5225];
pub const SCALE: [f32; 3] = [2.0, 2.329432, 2.0942408];

fn monomial(term: Term, v: [f64; 3]) -> f64 {
    v[0].powi(term[0] as i32) * v[1].powi(term[1] as i32) * v[2].powi(term[2] as i32)
}

/// One quantity's polynomial as the shader evaluates it: groups of equal
/// `g^a s^b`, each times a polynomial in `r` (Horner, lowest first).
#[derive(Clone, Debug, PartialEq)]
pub struct Poly {
    pub groups: Vec<Group>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub g: u8,
    pub s: u8,
    /// Coefficients of `r^0, r^1, ...`.
    pub r: Vec<f32>,
}

impl Poly {
    fn from_terms(terms: &[Term], coefficients: &[f64]) -> Poly {
        let mut groups: Vec<Group> = Vec::new();
        for (t, &c) in terms.iter().zip(coefficients) {
            let at = match groups.iter().position(|g| g.g == t[0] && g.s == t[1]) {
                Some(at) => at,
                None => {
                    groups.push(Group {
                        g: t[0],
                        s: t[1],
                        r: Vec::new(),
                    });
                    groups.len() - 1
                }
            };
            let r = &mut groups[at].r;
            if r.len() <= t[2] as usize {
                r.resize(t[2] as usize + 1, 0.0);
            }
            r[t[2] as usize] = c as f32;
        }
        groups.sort_by_key(|g| (g.g, g.s));
        Poly { groups }
    }

    /// The polynomial at `cos_o`, `alpha` in f32, operation for operation
    /// as the generated WGSL.
    pub fn eval_f32(&self, cos_o: f32, alpha: f32) -> f32 {
        let mu = cos_o.clamp(MIN_COS as f32, 1.0);
        let t = alpha * (1.0 - mu * mu).sqrt() / mu;
        let g = (2.0 / (1.0 + (1.0 + t * t).sqrt()) - CENTRE[0]) * SCALE[0];
        let s = (mu.sqrt() - CENTRE[1]) * SCALE[1];
        let r = (alpha.sqrt() - CENTRE[2]) * SCALE[2];
        let mut gp = [1.0f32; 6];
        let mut sp = [1.0f32; 6];
        gp[1] = g;
        sp[1] = s;
        for k in 2..6 {
            gp[k] = gp[k - 1] * g;
            sp[k] = sp[k - 1] * s;
        }
        let mut sum = 0.0f32;
        for group in &self.groups {
            let mut h = *group.r.last().unwrap_or(&0.0);
            for &c in group.r.iter().rev().skip(1) {
                h = c + r * h;
            }
            let m = match (group.g, group.s) {
                (0, 0) => h,
                (a, 0) => gp[a as usize] * h,
                (0, b) => sp[b as usize] * h,
                (a, b) => gp[a as usize] * sp[b as usize] * h,
            };
            sum += m;
        }
        sum
    }

    fn wgsl(&self, name: &str, out: &mut String) {
        for group in &self.groups {
            let mut mono = String::new();
            if group.g > 0 {
                mono += &format!("g{} * ", group.g);
            }
            if group.s > 0 {
                mono += &format!("s{} * ", group.s);
            }
            let mut horner = String::new();
            let last = group.r.len() - 1;
            for (k, c) in group.r.iter().enumerate() {
                if k < last {
                    horner += &format!("{} + r * (", literal(*c));
                } else {
                    horner += &literal(*c);
                }
            }
            horner += &")".repeat(last);
            out.push_str(&format!("    {name} += {mono}({horner});\n"));
        }
    }
}

fn literal(c: f32) -> String {
    format!("{c:e}")
}

/// One anisotropic residual polynomial grouped by `(g, s, r, d)` with
/// Horner evaluation in `c` (`c2`).
#[derive(Clone, Debug, PartialEq)]
pub struct AnisoPoly {
    pub groups: Vec<AnisoGroup>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnisoGroup {
    pub g: u8,
    pub s: u8,
    pub r: u8,
    pub d: u8,
    /// Coefficients of `c^0, c^1, ...`.
    pub c: Vec<f32>,
}

impl AnisoPoly {
    fn from_terms(terms: &[AnisoTerm], coefficients: &[f64]) -> AnisoPoly {
        let mut groups: Vec<AnisoGroup> = Vec::new();
        for (t, &coef) in terms.iter().zip(coefficients) {
            let at = match groups
                .iter()
                .position(|g| g.g == t[0] && g.s == t[1] && g.r == t[2] && g.d == t[3])
            {
                Some(at) => at,
                None => {
                    groups.push(AnisoGroup {
                        g: t[0],
                        s: t[1],
                        r: t[2],
                        d: t[3],
                        c: Vec::new(),
                    });
                    groups.len() - 1
                }
            };
            let cs = &mut groups[at].c;
            if cs.len() <= t[4] as usize {
                cs.resize(t[4] as usize + 1, 0.0);
            }
            cs[t[4] as usize] = coef as f32;
        }
        groups.sort_by_key(|g| (g.g, g.s, g.r, g.d));
        AnisoPoly { groups }
    }

    pub fn eval_f32(&self, v: [f32; 5]) -> f32 {
        let mut p = [[1.0f32; 6]; 4];
        for k in 0..4 {
            p[k][1] = v[k];
            for e in 2..6 {
                p[k][e] = p[k][e - 1] * v[k];
            }
        }
        let c = v[4];
        let mut sum = 0.0f32;
        for group in &self.groups {
            let mut h = *group.c.last().unwrap_or(&0.0);
            for &coef in group.c.iter().rev().skip(1) {
                h = coef + c * h;
            }
            let mut m = h;
            if group.g > 0 {
                m *= p[0][group.g as usize];
            }
            if group.s > 0 {
                m *= p[1][group.s as usize];
            }
            if group.r > 0 {
                m *= p[2][group.r as usize];
            }
            if group.d > 0 {
                m *= p[3][group.d as usize];
            }
            sum += m;
        }
        sum
    }

    fn wgsl(&self, name: &str, out: &mut String) {
        for group in &self.groups {
            let mut mono = String::new();
            if group.g > 0 {
                mono += &format!("g{} * ", group.g);
            }
            if group.s > 0 {
                mono += &format!("s{} * ", group.s);
            }
            if group.r > 0 {
                mono += &format!("r{} * ", group.r);
            }
            if group.d > 0 {
                mono += &format!("d{} * ", group.d);
            }
            let mut horner = String::new();
            let last = group.c.len() - 1;
            for (k, coef) in group.c.iter().enumerate() {
                if k < last {
                    horner += &format!("{} + c * (", literal(*coef));
                } else {
                    horner += &literal(*coef);
                }
            }
            horner += &")".repeat(last);
            out.push_str(&format!("    {name} += {mono}({horner});\n"));
        }
    }
}

/// The fitted coefficients and their proven bounds (isotropic and anisotropic).
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    pub e: Poly,
    pub b: Poly,
    /// `E_avg`, `B_avg` and `(B / E)_avg`'s coefficients of `r^0 ..
    /// r^AVERAGE_DEGREE`.
    pub averages: [[f32; AVERAGE_DEGREE + 1]; 3],
    /// The largest error of `E` and of `B`, relative to `E`, over
    /// [`check_grid`] (f32 evaluation), rounded up to 0.0001: what the
    /// shader's `BSDF_ALBEDO_FIT_ERROR` states.
    pub bound: f32,
    /// Anisotropic residual polynomials: `e_o + dr * aniso_e0 + (e_p - e_o) * aniso_e1`
    /// (and identically for `B`).
    pub aniso_e0: AnisoPoly,
    pub aniso_e1: AnisoPoly,
    pub aniso_b0: AnisoPoly,
    pub aniso_b1: AnisoPoly,
    /// Anisotropic hemispherical average residuals for `[E_avg, B_avg, (B/E)_avg]`,
    /// indexed by [`aniso_average_terms()`], multiplied by `d_a^2`.
    pub aniso_averages: [Vec<f32>; 3],
    /// Largest relative error of `bsdf_albedo_aniso_fit` over
    /// [`aniso_check_points()`] (f32 evaluation), rounded up to 0.0001.
    pub aniso_bound: f32,
}

impl Fit {
    pub fn averages_f32(&self, alpha: f32) -> [f32; 3] {
        let r = alpha.max(MIN_ALPHA as f32).sqrt();
        let mut out = [0.0f32; 3];
        for (k, o) in out.iter_mut().enumerate() {
            let c = &self.averages[k];
            let mut h = c[AVERAGE_DEGREE];
            for d in (0..AVERAGE_DEGREE).rev() {
                h = c[d] + r * h;
            }
            *o = h;
        }
        out
    }

    pub fn aniso_eval_f32(&self, lo: [f32; 3], ax: f32, ay: f32) -> [f32; 2] {
        let ax = ax.max(MIN_ALPHA as f32);
        let ay = ay.max(MIN_ALPHA as f32);
        if ax == ay {
            return [self.e.eval_f32(lo[2], ax), self.b.eval_f32(lo[2], ax)];
        }
        let mu = lo[2].clamp(MIN_COS as f32, 1.0);
        let xy2 = lo[0] * lo[0] + lo[1] * lo[1];
        let sin2 = (1.0 - mu * mu).max(0.0);
        let xy_scale = if xy2 > 1e-12 { sin2 / xy2 } else { 0.0 };
        let lx2 = lo[0] * lo[0] * xy_scale;
        let ly2 = lo[1] * lo[1] * xy_scale;
        let a2_xy = ax * ax * lx2 + ay * ay * ly2;
        let a2_yx = ay * ay * lx2 + ax * ax * ly2;
        let a_o = (a2_xy + ax * ay * mu * mu).sqrt().max(MIN_ALPHA as f32);
        let a_p = (a2_yx + ax * ay * mu * mu).sqrt().max(MIN_ALPHA as f32);
        let eo = self.e.eval_f32(mu, a_o);
        let ep = self.e.eval_f32(mu, a_p);
        let bo = self.b.eval_f32(mu, a_o);
        let bp = self.b.eval_f32(mu, a_p);
        let g = (2.0 * mu / (mu + (a2_xy + mu * mu).sqrt()) - CENTRE[0]) * SCALE[0];
        let s = (mu.sqrt() - CENTRE[1]) * SCALE[1];
        let rx = ax.sqrt();
        let ry = ay.sqrt();
        let dr = (rx - ry).abs();
        let r = (0.5 * (rx + ry) - CENTRE[2]) * SCALE[2];
        let d = dr * 2.0 - 1.0;
        let c = (lx2 - ly2) * if rx >= ry { 1.0 } else { -1.0 };
        let v = [g, s, r, d, c];
        [
            (eo + dr * self.aniso_e0.eval_f32(v) + (ep - eo) * self.aniso_e1.eval_f32(v))
                .clamp(1e-4, 1.0),
            (bo + dr * self.aniso_b0.eval_f32(v) + (bp - bo) * self.aniso_b1.eval_f32(v))
                .clamp(0.0, 1.0),
        ]
    }

    pub fn aniso_averages_f32(&self, ax: f32, ay: f32) -> [f32; 3] {
        let ax = ax.max(MIN_ALPHA as f32);
        let ay = ay.max(MIN_ALPHA as f32);
        let ag = (ax * ay).sqrt();
        let mut out = self.averages_f32(ag);
        if ax == ay {
            return out;
        }
        let rx = ax.sqrt();
        let ry = ay.sqrt();
        let d_a = (rx - ry).abs() / (rx + ry);
        let rn = ((rx * ry).sqrt() - CENTRE[2]) * SCALE[2];
        let dn = d_a * 2.0 - 1.0;
        let terms = aniso_average_terms();
        let d2 = d_a * d_a;
        for (k, o) in out.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for (t, &coef) in terms.iter().zip(&self.aniso_averages[k]) {
                sum += coef * rn.powi(t[0] as i32) * dn.powi(t[1] as i32);
            }
            *o += d2 * sum;
        }
        out
    }
}

/// Worst relative errors `[E, B]` of `fit.aniso_eval_f32` on `points`
/// against quadrature `truth`.
pub fn worst_aniso_errors(
    fit: &Fit,
    points: &[(f64, f64, f64, f64)],
    truth: &[[f64; 2]],
) -> [f64; 2] {
    let mut worst = [0.0f64; 2];
    for (&(c, p, ax, ay), &[e, b]) in points.iter().zip(truth) {
        let sin_o = (1.0 - c * c).max(0.0).sqrt();
        let lo = [(sin_o * p.cos()) as f32, (sin_o * p.sin()) as f32, c as f32];
        let [fe, fb] = fit.aniso_eval_f32(lo, ax as f32, ay as f32);
        worst[0] = worst[0].max((f64::from(fe) - e).abs() / e);
        worst[1] = worst[1].max((f64::from(fb) - b).abs() / e);
    }
    worst
}

/// Evaluate anisotropic quadrature on `points` in parallel.
pub fn table_aniso(points: &[(f64, f64, f64, f64)], n: usize) -> Vec<[f64; 2]> {
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
    let mut out = vec![[0.0; 2]; points.len()];
    std::thread::scope(|scope| {
        let per = points.len().div_ceil(threads).max(1);
        let handles: Vec<_> = out
            .chunks_mut(per)
            .enumerate()
            .map(|(k, chunk)| {
                let first = k * per;
                scope.spawn(move || {
                    for (i, dst) in chunk.iter_mut().enumerate() {
                        let (c, p, ax, ay) = points[first + i];
                        *dst = moments_aniso(ax, ay, c, p, n);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("an anisotropic quadrature thread");
        }
    });
    out
}

/// The hemispherical means `[E_avg, B_avg, (B / E)_avg]` (`2 int x mu
/// dmu`) at `alpha`: midpoints in `x = sqrt(mu)` (`2 mu dmu = 4 x^3 dx`),
/// 256 of them, each [`moments`] with `n` points.
pub fn averages(alpha: f64, n: usize) -> [f64; 3] {
    let k = 256;
    let mut out = [0.0; 3];
    for i in 0..k {
        let x = (i as f64 + 0.5) / k as f64;
        let w = 4.0 * x * x * x / k as f64;
        let [e, b] = moments(alpha, (x * x).max(1e-6), n);
        out[0] += w * e;
        out[1] += w * b;
        out[2] += w * b / e;
    }
    out
}

/// Least squares of `rows x = y` weighted by `w` (Householder QR, f64).
fn least_squares(rows: &[Vec<f64>], y: &[f64], w: &[f64]) -> Vec<f64> {
    let m = rows.len();
    let k = rows[0].len();
    let mut a: Vec<Vec<f64>> = rows
        .iter()
        .zip(w)
        .map(|(r, &w)| r.iter().map(|x| x * w.sqrt()).collect())
        .collect();
    let mut b: Vec<f64> = y.iter().zip(w).map(|(y, &w)| y * w.sqrt()).collect();
    for j in 0..k {
        let norm = (j..m).map(|i| a[i][j] * a[i][j]).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        let alpha = if a[j][j] > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = (j..m).map(|i| a[i][j]).collect();
        v[0] -= alpha;
        let vv: f64 = v.iter().map(|x| x * x).sum();
        if vv == 0.0 {
            continue;
        }
        for col in j..k {
            let d: f64 = (j..m).map(|i| v[i - j] * a[i][col]).sum::<f64>() * 2.0 / vv;
            for i in j..m {
                a[i][col] -= d * v[i - j];
            }
        }
        let d: f64 = (j..m).map(|i| v[i - j] * b[i]).sum::<f64>() * 2.0 / vv;
        for i in j..m {
            b[i] -= d * v[i - j];
        }
    }
    let mut x = vec![0.0; k];
    for j in (0..k).rev() {
        let s: f64 = ((j + 1)..k).map(|c| a[j][c] * x[c]).sum();
        x[j] = (b[j] - s) / a[j][j];
    }
    x
}

/// Minimax coefficients of `rows x ~ y` (Lawson 1961: least squares
/// reweighted by each point's error, the best maximum kept).
pub fn lawson(rows: &[Vec<f64>], y: &[f64], iterations: usize) -> Vec<f64> {
    let m = rows.len();
    let mut w = vec![1.0 / m as f64; m];
    let mut best = (f64::INFINITY, Vec::new());
    for _ in 0..iterations {
        let x = least_squares(rows, y, &w);
        let err: Vec<f64> = rows
            .iter()
            .zip(y)
            .map(|(r, y)| (r.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>() - y).abs())
            .collect();
        let worst = err.iter().cloned().fold(0.0, f64::max);
        if worst < best.0 {
            best = (worst, x);
        }
        let total: f64 = w.iter().zip(&err).map(|(w, e)| w * e).sum();
        if total <= 0.0 {
            break;
        }
        for (w, e) in w.iter_mut().zip(&err) {
            *w *= e / total;
        }
    }
    best.1
}

/// The largest errors of `fit` over [`check_grid`] against quadrature
/// `truth` (`[roughness][cos_o]`, from [`table`] on that grid): `E`'s and
/// `B`'s relative to `E`, f32 evaluation.
pub fn worst_errors(fit: &Fit, truth: &[Vec<[f64; 2]>]) -> [f64; 2] {
    let (cosines, roughnesses) = check_grid();
    let mut worst = [0.0f64; 2];
    for (ri, &r) in roughnesses.iter().enumerate() {
        let alpha = alpha_of(r) as f32;
        for (ci, &c) in cosines.iter().enumerate() {
            let [e, b] = truth[ri][ci];
            let fe = f64::from(fit.e.eval_f32(c as f32, alpha));
            let fb = f64::from(fit.b.eval_f32(c as f32, alpha));
            worst[0] = worst[0].max((fe - e).abs() / e);
            worst[1] = worst[1].max((fb - b).abs() / e);
        }
    }
    worst
}

/// Fits the coefficients and proves their bound.
pub fn fit() -> Fit {
    let (cosines, roughnesses) = training_grid();
    let truth = table(&cosines, &roughnesses, QUADRATURE);
    let terms = terms();
    let mut rows_e = Vec::new();
    let mut rows_b = Vec::new();
    let mut y_e = Vec::new();
    let mut y_b = Vec::new();
    for (ri, &r) in roughnesses.iter().enumerate() {
        for (ci, &c) in cosines.iter().enumerate() {
            let v = variables(c, alpha_of(r));
            let [e, b] = truth[ri][ci];
            // Relative to E: rows and targets over E.
            let row: Vec<f64> = terms.iter().map(|&t| monomial(t, v) / e).collect();
            rows_e.push(row.clone());
            rows_b.push(row);
            y_e.push(1.0);
            y_b.push(b / e);
        }
    }
    let e = Poly::from_terms(&terms, &lawson(&rows_e, &y_e, LAWSON_ITERATIONS));
    let b = Poly::from_terms(&terms, &lawson(&rows_b, &y_b, LAWSON_ITERATIONS));

    let average_roughnesses = linspace(0.045, 1.0, 40);
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
    let mut means = vec![[0.0; 3]; average_roughnesses.len()];
    std::thread::scope(|scope| {
        let per = average_roughnesses.len().div_ceil(threads);
        let handles: Vec<_> = means
            .chunks_mut(per)
            .enumerate()
            .map(|(k, chunk)| {
                let rs = &average_roughnesses;
                scope.spawn(move || {
                    for (i, m) in chunk.iter_mut().enumerate() {
                        *m = averages(alpha_of(rs[k * per + i]), QUADRATURE / 2);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("a quadrature thread");
        }
    });
    let rows: Vec<Vec<f64>> = average_roughnesses
        .iter()
        .map(|&r| {
            (0..=AVERAGE_DEGREE)
                .map(|d| alpha_of(r).sqrt().powi(d as i32))
                .collect()
        })
        .collect();
    let mut avg = [[0.0f32; AVERAGE_DEGREE + 1]; 3];
    for (k, a) in avg.iter_mut().enumerate() {
        let y: Vec<f64> = means.iter().map(|m| m[k]).collect();
        for (d, c) in lawson(&rows, &y, LAWSON_ITERATIONS).into_iter().enumerate() {
            a[d] = c as f32;
        }
    }

    // Anisotropic two-curve residual fit:
    //   E(lo; ax, ay) = e_o + dr * P_e0 + (e_p - e_o) * P_e1
    //   B(lo; ax, ay) = b_o + dr * P_b0 + (b_p - b_o) * P_b1
    // weighted by 1 / E so relative error wrt E is minimised over all aspect ratios and azimuths.
    let aniso_pts = aniso_training_points();
    let aniso_truth = table_aniso(&aniso_pts, ANISO_QUADRATURE);
    let a_terms = aniso_terms();
    let mut a_rows_e = Vec::with_capacity(aniso_pts.len());
    let mut a_rows_b = Vec::with_capacity(aniso_pts.len());
    let mut a_y_e = Vec::with_capacity(aniso_pts.len());
    let mut a_y_b = Vec::with_capacity(aniso_pts.len());
    for (&(c, p, ax, ay), &[ee, bb]) in aniso_pts.iter().zip(&aniso_truth) {
        let sin_o = (1.0 - c * c).max(0.0).sqrt();
        let lo = [sin_o * p.cos(), sin_o * p.sin(), c];
        let (a_o, a_p, dr, v) = aniso_variables(lo, ax, ay);
        let eo = f64::from(e.eval_f32(c as f32, a_o as f32));
        let ep = f64::from(e.eval_f32(c as f32, a_p as f32));
        let bo = f64::from(b.eval_f32(c as f32, a_o as f32));
        let bp = f64::from(b.eval_f32(c as f32, a_p as f32));
        let ms: Vec<f64> = a_terms.iter().map(|&t| aniso_monomial(t, v)).collect();
        let mut re = Vec::with_capacity(ms.len() * 2);
        let mut rb = Vec::with_capacity(ms.len() * 2);
        for &m in &ms {
            re.push(dr * m / ee);
            rb.push(dr * m / ee);
        }
        for &m in &ms {
            re.push((ep - eo) * m / ee);
            rb.push((bp - bo) * m / ee);
        }
        a_rows_e.push(re);
        a_rows_b.push(rb);
        a_y_e.push((ee - eo) / ee);
        a_y_b.push((bb - bo) / ee);
    }
    let ce = lawson(&a_rows_e, &a_y_e, ANISO_LAWSON_ITERATIONS);
    let cb = lawson(&a_rows_b, &a_y_b, ANISO_LAWSON_ITERATIONS);
    let split = a_terms.len();
    let aniso_e0 = AnisoPoly::from_terms(&a_terms, &ce[..split]);
    let aniso_e1 = AnisoPoly::from_terms(&a_terms, &ce[split..]);
    let aniso_b0 = AnisoPoly::from_terms(&a_terms, &cb[..split]);
    let aniso_b1 = AnisoPoly::from_terms(&a_terms, &cb[split..]);

    // Anisotropic hemispherical average residual: (exact - iso_avg(sqrt(ax*ay))) / d_a^2
    let avg_rs = linspace(0.045, 1.0, 9);
    let mut avg_pairs = Vec::new();
    for i in 0..avg_rs.len() {
        for j in (i + 1)..avg_rs.len() {
            avg_pairs.push((alpha_of(avg_rs[j]), alpha_of(avg_rs[i])));
        }
    }
    let mut aniso_means = vec![[0.0; 3]; avg_pairs.len()];
    std::thread::scope(|scope| {
        let per = avg_pairs.len().div_ceil(threads).max(1);
        let handles: Vec<_> = aniso_means
            .chunks_mut(per)
            .enumerate()
            .map(|(k, chunk)| {
                let first = k * per;
                let pairs = &avg_pairs;
                scope.spawn(move || {
                    for (i, dst) in chunk.iter_mut().enumerate() {
                        let (ax, ay) = pairs[first + i];
                        *dst = averages_aniso(ax, ay, 48);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("an anisotropic average thread");
        }
    });
    let avg_terms = aniso_average_terms();
    let avg_rows: Vec<Vec<f64>> = avg_pairs
        .iter()
        .map(|&(ax, ay)| {
            let rx = ax.sqrt();
            let ry = ay.sqrt();
            let d_a = (rx - ry).abs() / (rx + ry);
            let rn = ((rx * ry).sqrt() - f64::from(CENTRE[2])) * f64::from(SCALE[2]);
            let dn = d_a * 2.0 - 1.0;
            let d2 = d_a * d_a;
            avg_terms
                .iter()
                .map(|&t| d2 * rn.powi(t[0] as i32) * dn.powi(t[1] as i32))
                .collect()
        })
        .collect();

    let mut fit = Fit {
        e,
        b,
        averages: avg,
        bound: 0.0,
        aniso_e0,
        aniso_e1,
        aniso_b0,
        aniso_b1,
        aniso_averages: [Vec::new(), Vec::new(), Vec::new()],
        aniso_bound: 0.0,
    };
    for k in 0..3 {
        let y: Vec<f64> = avg_pairs
            .iter()
            .zip(&aniso_means)
            .map(|(&(ax, ay), m)| {
                let base = f64::from(fit.averages_f32((ax * ay).sqrt() as f32)[k]);
                m[k] - base
            })
            .collect();
        fit.aniso_averages[k] = lawson(&avg_rows, &y, ANISO_LAWSON_ITERATIONS)
            .into_iter()
            .map(|c| c as f32)
            .collect();
    }

    let (cc, cr) = check_grid();
    let worst = worst_errors(&fit, &table(&cc, &cr, QUADRATURE));
    fit.bound = ((worst[0].max(worst[1]) * 10000.0).ceil() / 10000.0) as f32;
    let ac = aniso_check_points();
    let aniso_worst = worst_aniso_errors(&fit, &ac, &table_aniso(&ac, ANISO_QUADRATURE));
    fit.aniso_bound = ((aniso_worst[0].max(aniso_worst[1]) * 10000.0).ceil() / 10000.0) as f32;
    fit
}

/// The generated region (from [`BEGIN`] to [`END`], both lines included).
pub fn wgsl(fit: &Fit) -> String {
    let mut out = String::new();
    out += BEGIN;
    out += " (generated by `cargo run --release -p helio-bsdf-fit`; do not edit)\n";
    out += "// The largest error of `bsdf_albedo_fit`'s two numbers against quadrature\n";
    out += "// of the lobe, relative to the lobe's albedo `E` (so of `E_s` at any f0\n";
    out += "// and f90 too), over n.wo 0.02 to 1 and every alpha from the floor to 1.\n";
    out += &format!("const BSDF_ALBEDO_FIT_ERROR: f32 = {};\n", fit.bound);
    out += "// The largest relative error of `bsdf_albedo_aniso_fit` over the\n";
    out += "// anisotropic check grid (up to 500:1 aspect ratio, all azimuths).\n";
    out += &format!(
        "const BSDF_ALBEDO_ANISO_FIT_ERROR: f32 = {};\n",
        fit.aniso_bound
    );
    out += "\n";
    out += "fn bsdf_albedo_fit(cos_o: f32, alpha: f32) -> vec2<f32> {\n";
    out += &format!("    let mu = clamp(cos_o, {}, 1.0);\n", MIN_COS);
    out += "    let t = alpha * sqrt(1.0 - mu * mu) / mu;\n";
    out += &format!(
        "    let g = (2.0 / (1.0 + sqrt(1.0 + t * t)) - {}) * {};\n",
        CENTRE[0], SCALE[0]
    );
    out += &format!("    let s = (sqrt(mu) - {}) * {};\n", CENTRE[1], SCALE[1]);
    out += &format!(
        "    let r = (sqrt(alpha) - {}) * {};\n",
        CENTRE[2], SCALE[2]
    );
    out += "    let g1 = g;\n    let g2 = g1 * g;\n    let g3 = g2 * g;\n    let g4 = g3 * g;\n    let g5 = g4 * g;\n";
    out += "    let s1 = s;\n    let s2 = s1 * s;\n    let s3 = s2 * s;\n    let s4 = s3 * s;\n    let s5 = s4 * s;\n";
    out += "    var e = 0.0;\n";
    fit.e.wgsl("e", &mut out);
    out += "    var b = 0.0;\n";
    fit.b.wgsl("b", &mut out);
    out += "    return vec2<f32>(e, b);\n}\n\n";
    out += "fn bsdf_albedo_aniso_fit(lo: vec3<f32>, alpha: vec2<f32>) -> vec2<f32> {\n";
    out += "    let ax = max(alpha.x, BSDF_MIN_ALPHA);\n";
    out += "    let ay = max(alpha.y, BSDF_MIN_ALPHA);\n";
    out += "    if ax == ay {\n";
    out += "        return bsdf_albedo_fit(lo.z, ax);\n";
    out += "    }\n";
    out += &format!("    let mu = clamp(lo.z, {}, 1.0);\n", MIN_COS);
    out += "    let xy2 = lo.x * lo.x + lo.y * lo.y;\n";
    out += "    let sin2 = max(1.0 - mu * mu, 0.0);\n";
    out += "    let xy_scale = select(0.0, sin2 / xy2, xy2 > 1e-12);\n";
    out += "    let lx2 = lo.x * lo.x * xy_scale;\n";
    out += "    let ly2 = lo.y * lo.y * xy_scale;\n";
    out += "    let a2_xy = ax * ax * lx2 + ay * ay * ly2;\n";
    out += "    let a2_yx = ay * ay * lx2 + ax * ax * ly2;\n";
    out += "    let a_o = max(sqrt(a2_xy + ax * ay * mu * mu), BSDF_MIN_ALPHA);\n";
    out += "    let a_p = max(sqrt(a2_yx + ax * ay * mu * mu), BSDF_MIN_ALPHA);\n";
    out += "    let bo = bsdf_albedo_fit(mu, a_o);\n";
    out += "    let bp = bsdf_albedo_fit(mu, a_p);\n";
    out += &format!(
        "    let g = (2.0 * mu / (mu + sqrt(a2_xy + mu * mu)) - {}) * {};\n",
        CENTRE[0], SCALE[0]
    );
    out += &format!("    let s = (sqrt(mu) - {}) * {};\n", CENTRE[1], SCALE[1]);
    out += "    let rx = sqrt(ax);\n";
    out += "    let ry = sqrt(ay);\n";
    out += "    let dr = abs(rx - ry);\n";
    out += &format!(
        "    let r = (0.5 * (rx + ry) - {}) * {};\n",
        CENTRE[2], SCALE[2]
    );
    out += "    let d = dr * 2.0 - 1.0;\n";
    out += "    let c = (lx2 - ly2) * select(-1.0, 1.0, rx >= ry);\n";
    out += "    let g1 = g;\n    let g2 = g1 * g;\n    let g3 = g2 * g;\n";
    out += "    let s1 = s;\n    let s2 = s1 * s;\n    let s3 = s2 * s;\n";
    out += "    let r1 = r;\n    let r2 = r1 * r;\n    let r3 = r2 * r;\n";
    out += "    let d1 = d;\n    let d2 = d1 * d;\n    let d3 = d2 * d;\n";
    out += "    var ae0 = 0.0;\n";
    fit.aniso_e0.wgsl("ae0", &mut out);
    out += "    var ae1 = 0.0;\n";
    fit.aniso_e1.wgsl("ae1", &mut out);
    out += "    var ab0 = 0.0;\n";
    fit.aniso_b0.wgsl("ab0", &mut out);
    out += "    var ab1 = 0.0;\n";
    fit.aniso_b1.wgsl("ab1", &mut out);
    out += "    return vec2<f32>(clamp(bo.x + dr * ae0 + (bp.x - bo.x) * ae1, 1e-4, 1.0), clamp(bo.y + dr * ab0 + (bp.y - bo.y) * ab1, 0.0, 1.0));\n}\n\n";
    out += "fn bsdf_albedo_average_fit(alpha: f32) -> vec3<f32> {\n";
    out += "    let r = sqrt(max(alpha, BSDF_MIN_ALPHA));\n";
    let column = |d: usize| {
        format!(
            "vec3<f32>({}, {}, {})",
            literal(fit.averages[0][d]),
            literal(fit.averages[1][d]),
            literal(fit.averages[2][d])
        )
    };
    let mut horner = String::new();
    for d in 0..AVERAGE_DEGREE {
        horner += &format!("{} + r * (", column(d));
    }
    horner += &column(AVERAGE_DEGREE);
    horner += &")".repeat(AVERAGE_DEGREE);
    out += &format!("    return {horner};\n}}\n\n");
    out += "fn bsdf_albedo_average_aniso_fit(alpha: vec2<f32>) -> vec3<f32> {\n";
    out += "    let ax = max(alpha.x, BSDF_MIN_ALPHA);\n";
    out += "    let ay = max(alpha.y, BSDF_MIN_ALPHA);\n";
    out += "    let base = bsdf_albedo_average_fit(sqrt(ax * ay));\n";
    out += "    if ax == ay {\n";
    out += "        return base;\n";
    out += "    }\n";
    out += "    let rx = sqrt(ax);\n";
    out += "    let ry = sqrt(ay);\n";
    out += "    let d_a = abs(rx - ry) / (rx + ry);\n";
    out += &format!(
        "    let r = (sqrt(rx * ry) - {}) * {};\n",
        CENTRE[2], SCALE[2]
    );
    out += "    let d = d_a * 2.0 - 1.0;\n";
    out += "    let r1 = r;\n    let r2 = r1 * r;\n    let r3 = r2 * r;\n    let r4 = r3 * r;\n";
    out += "    let d1 = d;\n    let d2 = d1 * d;\n    let d3 = d2 * d;\n    let d4 = d3 * d;\n";
    out += "    var am = vec3<f32>(0.0);\n";
    let avg_terms = aniso_average_terms();
    for (idx, t) in avg_terms.iter().enumerate() {
        let mut mono = String::new();
        if t[0] > 0 {
            mono += &format!("r{} * ", t[0]);
        }
        if t[1] > 0 {
            mono += &format!("d{} * ", t[1]);
        }
        out += &format!(
            "    am += {mono}vec3<f32>({}, {}, {});\n",
            literal(fit.aniso_averages[0][idx]),
            literal(fit.aniso_averages[1][idx]),
            literal(fit.aniso_averages[2][idx]),
        );
    }
    out += "    return base + (d_a * d_a) * am;\n}\n";
    out += END;
    out += "\n";
    out
}

/// The region of `file` from [`BEGIN`] to [`END`] (both lines included).
pub fn region(file: &str) -> Option<&str> {
    region_between(file, BEGIN, END)
}

fn region_between<'a>(file: &'a str, begin: &str, end_mark: &str) -> Option<&'a str> {
    let start = file.find(begin)?;
    let end = start + file[start..].find(end_mark)? + end_mark.len();
    let end = end + file[end..].find('\n').map_or(file.len() - end, |n| n + 1);
    Some(&file[start..end])
}

fn numbers(text: &str) -> Vec<f32> {
    text.split(|c: char| c.is_whitespace() || "(),;".contains(c))
        .filter_map(|t| t.parse::<f32>().ok())
        .collect()
}

/// The fit a generated region holds ([`wgsl`]'s inverse).
pub fn parse(region: &str) -> Option<Fit> {
    let mut e = Poly { groups: Vec::new() };
    let mut b = Poly { groups: Vec::new() };
    let mut aniso_e0 = AnisoPoly { groups: Vec::new() };
    let mut aniso_e1 = AnisoPoly { groups: Vec::new() };
    let mut aniso_b0 = AnisoPoly { groups: Vec::new() };
    let mut aniso_b1 = AnisoPoly { groups: Vec::new() };
    let mut aniso_averages = [Vec::new(), Vec::new(), Vec::new()];
    let mut bound = None;
    let mut aniso_bound = None;
    let mut averages = None;
    for line in region.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("const BSDF_ALBEDO_FIT_ERROR: f32 = ") {
            bound = rest.trim_end_matches(';').parse::<f32>().ok();
        } else if let Some(rest) = line.strip_prefix("const BSDF_ALBEDO_ANISO_FIT_ERROR: f32 = ") {
            aniso_bound = rest.trim_end_matches(';').parse::<f32>().ok();
        } else if line.starts_with("e += ") || line.starts_with("b += ") {
            let (head, horner) = line[5..].split_once('(')?;
            let mut group = Group {
                g: 0,
                s: 0,
                r: numbers(horner),
            };
            for factor in head.split('*').map(str::trim).filter(|f| !f.is_empty()) {
                let (name, power) = factor.split_at(1);
                let power = power.parse::<u8>().ok()?;
                match name {
                    "g" => group.g = power,
                    "s" => group.s = power,
                    _ => return None,
                }
            }
            if line.starts_with('e') {
                &mut e
            } else {
                &mut b
            }
            .groups
            .push(group);
        } else if line.starts_with("ae0 += ")
            || line.starts_with("ae1 += ")
            || line.starts_with("ab0 += ")
            || line.starts_with("ab1 += ")
        {
            let (head, horner) = line[7..].split_once('(')?;
            let mut group = AnisoGroup {
                g: 0,
                s: 0,
                r: 0,
                d: 0,
                c: numbers(horner),
            };
            for factor in head.split('*').map(str::trim).filter(|f| !f.is_empty()) {
                let (name, power) = factor.split_at(1);
                let power = power.parse::<u8>().ok()?;
                match name {
                    "g" => group.g = power,
                    "s" => group.s = power,
                    "r" => group.r = power,
                    "d" => group.d = power,
                    _ => return None,
                }
            }
            if line.starts_with("ae0") {
                &mut aniso_e0
            } else if line.starts_with("ae1") {
                &mut aniso_e1
            } else if line.starts_with("ab0") {
                &mut aniso_b0
            } else {
                &mut aniso_b1
            }
            .groups
            .push(group);
        } else if let Some(rest) = line.strip_prefix("am += ") {
            let (_, vec_part) = rest.split_once("vec3<f32>(")?;
            let vals = numbers(vec_part);
            if vals.len() != 3 {
                return None;
            }
            for k in 0..3 {
                aniso_averages[k].push(vals[k]);
            }
        } else if let Some(rest) = line.strip_prefix("return vec3<f32>(") {
            let values: Vec<f32> = rest.split("vec3<f32>").flat_map(numbers).collect();
            if values.len() != 3 * (AVERAGE_DEGREE + 1) {
                return None;
            }
            let mut avg = [[0.0f32; AVERAGE_DEGREE + 1]; 3];
            for d in 0..=AVERAGE_DEGREE {
                for k in 0..3 {
                    avg[k][d] = values[3 * d + k];
                }
            }
            averages = Some(avg);
        }
    }
    if aniso_averages[0].len() != aniso_average_terms().len() {
        return None;
    }
    Some(Fit {
        e,
        b,
        averages: averages?,
        bound: bound?,
        aniso_e0,
        aniso_e1,
        aniso_b0,
        aniso_b1,
        aniso_averages,
        aniso_bound: aniso_bound?,
    })
}
