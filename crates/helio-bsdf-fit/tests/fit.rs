//! The committed fit (`surface_bsdf.wgsl`'s generated region) against
//! quadrature of the lobe it fits.

use helio_bsdf_fit::{
    alpha_of, aniso_check_points, averages, averages_aniso, check_grid, parse, region, table,
    table_aniso, wgsl, worst_aniso_errors, worst_errors, ANISO_QUADRATURE, QUADRATURE,
};

const COMMITTED: &str = include_str!("../../helio-frame-api/src/shaders/surface_bsdf.wgsl");

/// The generated region, line endings as written (a Windows checkout's
/// are CRLF).
fn committed() -> String {
    region(COMMITTED)
        .expect("surface_bsdf.wgsl has the generated region")
        .replace("\r\n", "\n")
}

/// On a grid the fit was not made on (n.wo 0.02 to 1, roughness from the
/// floor's 0.045 to 1, both ends included), evaluated in f32 as the shader
/// evaluates it: `E` and `B` within the stated bound relative to `E`, so
/// `E_s = f0 (E - B) + f90 B` within it for every reflectance (checked at
/// f0 0 to 1 with the BSDF's f90); the hemispherical means within it too.
#[test]
fn the_committed_fit_is_within_its_bound() {
    let region = committed();
    let fit = parse(&region).expect("the region parses");
    assert_eq!(
        wgsl(&fit),
        region,
        "the region is not what its numbers write"
    );
    let bound = f64::from(fit.bound);
    assert!(bound < 0.005, "the fit's bound {bound} is not under 0.005");

    let (cosines, roughnesses) = check_grid();
    let truth = table(&cosines, &roughnesses, QUADRATURE);
    let worst = worst_errors(&fit, &truth);
    println!(
        "E within {:.5}, B within {:.5} (relative to E), bound {bound}",
        worst[0], worst[1]
    );
    assert!(
        worst[0] <= bound && worst[1] <= bound,
        "{worst:?} past {bound}"
    );
    let mut worst_es = 0.0f64;
    for (ri, &r) in roughnesses.iter().enumerate() {
        let alpha = alpha_of(r) as f32;
        for (ci, &c) in cosines.iter().enumerate() {
            let [e, b] = truth[ri][ci];
            let fe = f64::from(fit.e.eval_f32(c as f32, alpha));
            let fb = f64::from(fit.b.eval_f32(c as f32, alpha));
            for k in 0..=20 {
                let f0 = f64::from(k) / 20.0;
                let f90 = (50.0 * f0).min(1.0);
                let exact = f0 * (e - b) + f90 * b;
                let fitted = f0 * (fe - fb) + f90 * fb;
                worst_es = worst_es.max((fitted - exact).abs());
            }
        }
    }
    println!("E_s within {worst_es:.5}");
    assert!(worst_es <= bound);

    for r in [0.045, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0] {
        let alpha = alpha_of(r);
        let exact = averages(alpha, QUADRATURE / 2);
        let fitted = fit.averages_f32(alpha as f32);
        for k in 0..3 {
            let err = (f64::from(fitted[k]) - exact[k]).abs();
            assert!(
                err <= bound,
                "roughness {r}: mean {k} {} against {}",
                fitted[k],
                exact[k]
            );
        }
    }

    let aniso_bound = f64::from(fit.aniso_bound);
    assert!(
        aniso_bound < 0.03,
        "anisotropic bound {aniso_bound} is not under 0.03"
    );
    let aniso_pts = aniso_check_points();
    let aniso_truth = table_aniso(&aniso_pts, ANISO_QUADRATURE);
    let aniso_worst = worst_aniso_errors(&fit, &aniso_pts, &aniso_truth);
    println!(
        "aniso E within {:.5}, B within {:.5} (relative to E), bound {aniso_bound}",
        aniso_worst[0], aniso_worst[1]
    );
    assert!(
        aniso_worst[0] <= aniso_bound && aniso_worst[1] <= aniso_bound,
        "aniso {aniso_worst:?} past {aniso_bound}"
    );
    for (ry, rx) in [(0.045, 0.4), (0.15, 0.6), (0.3, 0.9), (0.045, 1.0)] {
        let ax = alpha_of(rx);
        let ay = alpha_of(ry);
        let exact = averages_aniso(ax, ay, 48);
        let fitted = fit.aniso_averages_f32(ax as f32, ay as f32);
        for k in 0..3 {
            let err = (f64::from(fitted[k]) - exact[k]).abs();
            assert!(
                err <= aniso_bound,
                "aniso ({rx}, {ry}): mean {k} {} against {}",
                fitted[k],
                exact[k]
            );
        }
    }
}

/// The committed region is what the generator writes (minutes in a debug
/// build: run with `--release -- --ignored`).
#[test]
#[ignore]
fn the_committed_fit_is_the_generators() {
    assert_eq!(wgsl(&helio_bsdf_fit::fit()), committed());
}

/// The sheen layer's albedo, evaluated in f32 as the shader evaluates it,
/// within its stated bound of quadrature on points it was not made on, and
/// the quadrature itself settled (twice the points move it by less than a
/// tenth of the bound).
#[test]
fn the_committed_sheen_fit_is_within_its_bound() {
    use helio_bsdf_fit::sheen;
    let region = sheen::region(COMMITTED)
        .expect("surface_bsdf.wgsl has the sheen region")
        .replace("\r\n", "\n");
    let fit = sheen::parse(&region).expect("the region parses");
    assert_eq!(
        sheen::wgsl(&fit),
        region,
        "the region is not what its numbers write"
    );
    let bound = f64::from(fit.bound);
    assert!(bound < 0.01, "the fit's bound {bound} is not under 0.01");
    let worst = sheen::worst_error(&fit);
    assert!(worst <= bound, "{worst} past {bound}");
    for (mu, r) in [(0.02, 0.27), (0.3, 0.27), (1.0, 0.5), (0.1, 1.0)] {
        let coarse = sheen::albedo(mu, r, sheen::QUADRATURE);
        let fine = sheen::albedo(mu, r, 2 * sheen::QUADRATURE);
        assert!(
            (coarse - fine).abs() < 0.1 * bound,
            "n.wo {mu}, roughness {r}: {coarse} against {fine}"
        );
    }
}
