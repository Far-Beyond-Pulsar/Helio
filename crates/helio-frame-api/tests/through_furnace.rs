//! The light through a thin surface (`frame_bsdf`'s `bsdf_through_light`) by
//! quadrature on the CPU: under a white sky, from in front and behind, a leaf
//! or a crown with a directional share returns at most what reaches it, and
//! what an irradiance on its far side is multiplied by is the lobe's integral.
//! The constants are read out of the shader; `bsdf_gpu.rs` holds the shader's
//! own evaluation to the same bound on a device.

use std::f64::consts::PI;

const BSDF: &str = include_str!("../src/shaders/surface_bsdf.wgsl");
const SURFACE: &str = include_str!("../src/shaders/gbuffer_surface.wgsl");

/// The numbers `const NAME: type = ...;` gives in the shader.
fn constant(name: &str) -> Vec<f64> {
    let line = BSDF
        .lines()
        .find(|l| l.starts_with(&format!("const {name}:")))
        .unwrap_or_else(|| panic!("no {name}"));
    let value = line.split_once('=').unwrap().1.trim().trim_end_matches(';');
    value
        .trim_start_matches("vec2<f32>(")
        .trim_end_matches(')')
        .split(',')
        .map(|v| v.trim().parse().unwrap())
        .collect()
}

/// `BSDF_THROUGH_WRAP` and `BSDF_THROUGH_ALPHA2`.
fn shape() -> (f64, f64) {
    (
        constant("BSDF_THROUGH_WRAP")[0],
        constant("BSDF_THROUGH_ALPHA2")[0],
    )
}

/// `bsdf_through_directional`.
fn lobe(crown: bool, along: f64, cos_i: f64, (wrap, alpha2): (f64, f64)) -> f64 {
    let along = along.clamp(0.0, 1.0);
    let q = 1.0 - (1.0 - alpha2) * along * along;
    let over = 1.0 + wrap;
    let facing = if crown {
        0.25 * (1.0 - cos_i)
    } else {
        (wrap - cos_i).clamp(0.0, over) / (over * over)
    };
    facing * alpha2 / (q * q)
}

/// `bsdf_through_light`'s even glow.
fn even(crown: bool, cos_i: f64) -> f64 {
    if crown {
        0.5 * (1.0 - cos_i)
    } else {
        (-cos_i).max(0.0)
    }
}

/// The even glow and the directional lobe, over pi, integrated over every
/// direction of the light, seen at `cos_o`.
fn returned(crown: bool, cos_o: f64) -> (f64, f64) {
    let shape = shape();
    let (nz, np) = (400, 240);
    let sin_o = (1.0 - cos_o * cos_o).sqrt();
    let solid = (2.0 / nz as f64) * (2.0 * PI / np as f64);
    let (mut glow, mut toward) = (0.0, 0.0);
    for i in 0..nz {
        let z = -1.0 + 2.0 * (i as f64 + 0.5) / nz as f64;
        let s = (1.0 - z * z).sqrt();
        for j in 0..np {
            let phi = 2.0 * PI * (j as f64 + 0.5) / np as f64;
            let along = -(sin_o * s * phi.cos() + cos_o * z);
            glow += even(crown, z) / PI * solid;
            toward += lobe(crown, along, z, shape) / PI * solid;
        }
    }
    (glow, toward)
}

const VIEWS: [f64; 7] = [0.0, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0];

#[test]
fn a_white_sky_gives_back_no_more_than_it_sends() {
    // The crown's room for light through it, as `surface_as_crown` leaves it.
    assert!(SURFACE.contains("vec3<f32>(0.99) - 0.99 * s.albedo.rgb"));
    assert!(SURFACE.contains("room / (2.0 - 1.28 * directional)"));
    for crown in [false, true] {
        for cos_o in VIEWS {
            let (glow, toward) = returned(crown, cos_o);
            for share in [0.05, 0.25, 0.5, 0.75, 1.0] {
                for albedo in [0.0, 0.1, 0.5, 0.9, 1.0] {
                    // All the light the surface can let through (`surface_transmission_bound`).
                    let mut through: f64 = 1.0 - albedo;
                    if crown {
                        through = through.min(0.99 * (1.0 - albedo) / (2.0 - 1.28 * share));
                    }
                    let passed = through * ((1.0 - share) * glow + share * toward);
                    // Whatever the specular lobe takes first.
                    for specular in [0.0, 0.04, 0.3, 1.0] {
                        let all = specular + (1.0 - specular) * (albedo + passed);
                        assert!(
                            all <= 1.0 + 1e-3,
                            "crown {crown}, view {cos_o}, share {share}, albedo {albedo}: {all}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn an_irradiance_behind_is_multiplied_by_the_lobe_s_integral() {
    for (crown, name) in [
        (false, "BSDF_THROUGH_LEAF_SHARE"),
        (true, "BSDF_THROUGH_CROWN_SHARE"),
    ] {
        let fit = constant(name);
        for cos_o in VIEWS {
            let (_, toward) = returned(crown, cos_o);
            let fitted = fit[0] + fit[1] * cos_o;
            assert!(
                (toward - fitted).abs() < 3e-3,
                "crown {crown}, view {cos_o}: {toward} against {fitted}"
            );
        }
    }
}

/// A distant plant is lit as the leaves it stands for: the crown's lobe is the
/// mean of the leaf's over leaves that face every way, each turned to the view.
#[test]
fn a_crown_is_the_mean_of_its_leaves() {
    let shape = shape();
    for along in [-0.5f64, 0.0, 0.2, 0.5, 0.7, 0.9, 1.0] {
        let across = (1.0 - along * along).sqrt();
        let (nz, np) = (200, 200);
        let mut mean = 0.0;
        for i in 0..nz {
            // The leaf's normal, the view along +z; the light toward `-along`.
            let z = (i as f64 + 0.5) / nz as f64;
            let s = (1.0 - z * z).sqrt();
            for j in 0..np {
                let phi = 2.0 * PI * (j as f64 + 0.5) / np as f64;
                let cos_i = s * phi.cos() * across - z * along;
                mean += lobe(false, along, cos_i, shape) / f64::from(nz * np);
            }
        }
        let crown = lobe(true, along, -along, shape);
        assert!(
            (crown / mean - 1.0).abs() < 0.23,
            "light {along} along the view: a crown's {crown}, its leaves' {mean}"
        );
    }
}

/// Seen against the light a leaf is brighter than an even glow, and seen
/// from beside the light's way darker.
#[test]
fn the_lobe_follows_the_light() {
    let shape = shape();
    assert!(lobe(false, 1.0, -1.0, shape) > 1.5 * even(false, -1.0));
    assert!(lobe(false, 0.0, -1.0, shape) < 0.5 * even(false, -1.0));
}
