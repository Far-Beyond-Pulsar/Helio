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

/// The fitted coefficients and their proven bound.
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

    let mut fit = Fit {
        e,
        b,
        averages: avg,
        bound: 0.0,
    };
    let (cc, cr) = check_grid();
    let worst = worst_errors(&fit, &table(&cc, &cr, QUADRATURE));
    fit.bound = ((worst[0].max(worst[1]) * 10000.0).ceil() / 10000.0) as f32;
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
    out += &format!("    return {horner};\n}}\n");
    out += END;
    out += "\n";
    out
}

/// The region of `file` from [`BEGIN`] to [`END`] (both lines included).
pub fn region(file: &str) -> Option<&str> {
    let start = file.find(BEGIN)?;
    let end = start + file[start..].find(END)? + END.len();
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
    let mut bound = None;
    let mut averages = None;
    for line in region.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("const BSDF_ALBEDO_FIT_ERROR: f32 = ") {
            bound = rest.trim_end_matches(';').parse::<f32>().ok();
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
    Some(Fit {
        e,
        b,
        averages: averages?,
        bound: bound?,
    })
}
