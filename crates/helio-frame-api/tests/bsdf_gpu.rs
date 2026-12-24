//! The frame's BSDF (`frame_bsdf`) on a real device, by Monte Carlo over
//! many surfaces and view angles (skipped without a device):
//!
//! - **White furnace** (`the_bsdf_conserves_energy_and_its_sampler_matches_it`):
//!   under a uniform environment of radiance 1, a surface of albedo 1
//!   reflects `integral of bsdf_eval` toward the eye. White dielectrics (F0
//!   4%) and white metals at roughness 0.05, 0.1, 0.3, 0.6 and 1.0,
//!   isotropic and anisotropic (widths 2:1 about the same area), at views
//!   n.wo 1, 0.5, 0.2, 0.05 and 0.02: at most 1 plus the albedo fit's bound
//!   (`BSDF_ALBEDO_FIT_ERROR`, relative to the lobe's albedo `E`: a white
//!   metal returns `E / E_fit`, within `1 / (1 - bound)`), and a white metal
//!   at least 1 less the bound and what reflectance 0.999 keeps back. An
//!   anisotropic lobe's albedo is the isotropic fit's of `sqrt(ax ay)`, off
//!   by up to `ANISO_BELOW` below and `ANISO_ABOVE` above at 2:1
//!   (`bsdf_albedo`): its bounds widen by those over the fitted albedo. A
//!   white Lambertian surface (F0 0) returns exactly 1; white dielectrics of
//!   F0 2%, a wrapped-diffuse (subsurface) surface at most 1 plus the bound.
//!   The function under test is the one the deferred lighting calls
//!   (`frame_bsdf`'s `bsdf_eval`).
//! - **The sampler matches the evaluation**: the mean of `bsdf_sample`'s
//!   weights is that same integral (the estimator a path tracer uses agrees
//!   with the evaluation a light uses), and `bsdf_pdf` integrates to at most
//!   one.
//! - **A specular sample's weight**: for a pure specular surface each
//!   weight is `F G2 / G1` (at most 1) times the multiple-scattering factor.
//! - **The diffuse reflectance is the diffuse lobe's integral**:
//!   `bsdf_diffuse_reflectance` (what a lighting model multiplies an
//!   irradiance by) against the integral over the hemisphere above of
//!   `bsdf_eval` less its specular lobe (the same surface with no albedo).
//! - **Reciprocity** (`the_diffuse_lobe_is_reciprocal`): for pairs of
//!   directions above the surface (n.w from 0.02), the diffuse lobe's
//!   `f(wo, wi) = f(wi, wo)` to f32 rounding, and the whole BSDF's
//!   difference is the specular lobe's compensation's alone: `f(wo, wi) -
//!   f(wi, wo) = f_s(wo, wi) (1 - c(n.wi) / c(n.wo))`.
//! - **The specular lobe is GGX** (`the_specular_lobe_is_ggx`): for a white
//!   metal at roughness 0.05, 0.1, 0.3, 0.6 and 1.0 and four views, the mean
//!   of `bsdf_sample`'s weights (each `eval / pdf`, checked per sample) over
//!   the multiple-scattering factor is the lobe's directional albedo by
//!   quadrature here of Walter's GGX with Smith's height-correlated masking
//!   (f64, over the half vector, where the distribution cancels), at most 1;
//!   and `bsdf_pdf` integrates to 1, drawn from an even mixture of the
//!   sampler and uniform directions (a density the sampler does not draw by
//!   would not integrate to 1 under it).
//!
//! - **Layers** (`a_layer_takes_from_the_base_what_it_reflects`): a sheen or a
//!   clear coat over a base, against its closed form.
//!
//! The integral is estimated without the BSDF's own sampling: from an even
//! mixture of uniform directions over the sphere and reflections about GGX
//! normals (Walter et al. 2007), both drawn and weighed by the kernel here.
//! Uniform directions alone meet a lobe of roughness 0.05 a few times in two
//! million: a handful of large values, whose spread is no standard error.
//! Tolerances: five standard errors of each estimate, from the samples'
//! spread, plus the stated bounds.

use helio_frame_api::gbuffer::{BSDF_SNIPPET, SURFACE_SNIPPET};
use helio_frame_api::sampling::HASH_SNIPPET;

const THREADS: u32 = 64 * 64;
const SAMPLES: u32 = 512;
/// Configurations (`config` in the kernel) and view angles.
const CONFIGS: u32 = 31;
const VIEWS: u32 = 5;
/// Per thread, configuration and view: sum and sum of squares of the
/// evaluated estimate (luminance), of the sampled weight, the pdf's
/// estimate, the largest weight, the pdf estimate's squares; sum and sum of
/// squares of the diffuse lobe's estimate, `bsdf_diffuse_reflectance_dir`
/// (luminance), the fitted albedo `E` at the view, the fit's bound.
const STATS: usize = 12;

/// What reflectance 0.999 keeps back of a white metal's compensated lobe:
/// `1 - E_c = 0.001 (1 - E)` at most.
const METAL_KEPT: f64 = 0.001;

const KERNEL: &str = r#"//!use frame_hash
//!use frame_surface
//!use frame_bsdf
@group(0) @binding(0) var<storage, read_write> out: array<f32>;

fn h(x: u32) -> f32 {
    return frame_unit(frame_hash(x));
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// The solid-angle density of `reflect(-wo, h)` for `h` drawn by GGX's
// distribution of widths `a` (Walter et al. 2007, eq. 14): written out here,
// so that the estimate shares no density with the BSDF under test. All in the
// surface's frame.
fn ggx_reflection_pdf(wo: vec3<f32>, wi: vec3<f32>, a: vec2<f32>) -> f32 {
    let sum = wo + wi;
    // A normal across the view reflects it to its opposite, where the density
    // has no bound: such a draw weighs nothing.
    if dot(sum, sum) < 1e-12 { return 1e12; }
    let h = normalize(sum);
    let v = vec3<f32>(a.y * h.x, a.x * h.y, a.x * a.y * h.z);
    let w = a.x * a.y / dot(v, v);
    let d = a.x * a.y * w * w / 3.14159265;
    return d * abs(h.z) / (4.0 * max(abs(dot(wo, h)), 1e-6));
}

// The configurations: 0-19 at roughness 0.05, 0.1, 0.3, 0.6, 1.0 (by fours)
// a white dielectric (F0 4%), a white metal, the two anisotropic (widths
// alpha / sqrt 2 and alpha sqrt 2, at most `BSDF_MAX_ALPHA`, turned 0.7);
// 20 a white Lambertian surface (F0 0); 21 a glossy dielectric; 22 a thin two-sided leaf; 23 and
// 24 white dielectrics of F0 2% at roughness 0.3 and 0.45; 25 a white
// subsurface surface; 28 to 30 thin surfaces that pass on all they do not
// reflect, along the light's way: a leaf, a leaf half so, a crown.
fn surface(config: u32) -> SurfaceData {
    let n = vec3<f32>(0.0, 0.0, 1.0);
    if config < 20u {
        let r = array<f32, 5>(0.05, 0.1, 0.3, 0.6, 1.0)[config / 4u];
        let kind = config % 4u;
        var s = surface_data(vec3<f32>(1.0), n, r, select(0.0, 1.0, kind % 2u == 1u), vec3<f32>(0.0));
        if kind >= 2u {
            let a = max(r * r, BSDF_MIN_ALPHA);
            s.flags = SURFACE_FLAG_ANISOTROPIC;
            s.roughness_aniso_x = a * 0.70710678;
            s.roughness_aniso_y = a * 1.41421356;
            s.aniso_rotation = 0.7;
        }
        return s;
    }
    switch config {
        case 20u: {
            var s = surface_data(vec3<f32>(1.0), n, 0.5, 0.0, vec3<f32>(0.0));
            s.specular_f0 = vec3<f32>(0.0);
            return s;
        }
        case 21u: { return surface_data(vec3<f32>(0.6, 0.3, 0.1), n, 0.45, 0.0, vec3<f32>(0.0)); }
        case 22u: {
            return surface_with_transmission(surface_data(vec3<f32>(0.5, 0.7, 0.3), n, 0.7, 0.0, vec3<f32>(0.0)), vec3<f32>(0.3, 0.45, 0.2));
        }
        case 23u: {
            var s = surface_data(vec3<f32>(1.0), n, 0.3, 0.0, vec3<f32>(0.0));
            s.specular_f0 = vec3<f32>(0.02);
            return s;
        }
        case 24u: {
            var s = surface_data(vec3<f32>(1.0), n, 0.45, 0.0, vec3<f32>(0.0));
            s.specular_f0 = vec3<f32>(0.02);
            return s;
        }
        case 25u: {
            var s = surface_data(vec3<f32>(1.0), n, 0.5, 0.0, vec3<f32>(0.0));
            s.flags = SURFACE_FLAG_SUBSURFACE;
            s.subsurface_color = vec3<f32>(1.0);
            return s;
        }
        case 26u: {
            // Extreme anisotropy (10:1 metal, rotated): verifies the anisotropic albedo fit.
            var s = surface_data(vec3<f32>(1.0), n, 0.5, 1.0, vec3<f32>(0.0));
            s.flags = SURFACE_FLAG_ANISOTROPIC;
            s.roughness_aniso_x = 0.05;
            s.roughness_aniso_y = 0.50;
            s.aniso_rotation = 0.4;
            return s;
        }
        case 28u, 29u, 30u: {
            let plain = surface_data(vec3<f32>(0.4), n, 0.4, 0.0, vec3<f32>(0.0));
            let s = surface_with_directional_transmission(surface_with_transmission(plain, vec3<f32>(1.0)), select(1.0, 0.5, config == 29u));
            if config == 30u { return surface_as_crown(s); }
            return s;
        }
        default: {
            // Extreme anisotropy (20:1 dielectric, rotated).
            var s = surface_data(vec3<f32>(1.0), n, 0.5, 0.0, vec3<f32>(0.0));
            s.flags = SURFACE_FLAG_ANISOTROPIC;
            s.roughness_aniso_x = 0.02;
            s.roughness_aniso_y = 0.40;
            s.aniso_rotation = 1.1;
            return s;
        }
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    for (var config = 0u; config < 31u; config++) {
        let s = surface(config);
        for (var view = 0u; view < 5u; view++) {
            let c = array<f32, 5>(1.0, 0.5, 0.2, 0.05, 0.02)[view];
            let wo = vec3<f32>(sqrt(1.0 - c * c), 0.0, c);
            var stats = array<f32, 12>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            // The surface's specular lobe alone: no albedo to scatter.
            var specular_only = s;
            specular_only.albedo = vec4<f32>(0.0, 0.0, 0.0, s.albedo.a);
            // A directional share comes through on the front too, and is not
            // the diffuse lobe's.
            if config < 28u { specular_only.subsurface_color = vec3<f32>(0.0); }
            let alpha = bsdf_alphas(s);
            let frame = bsdf_frame(s);
            let lo = bsdf_local_view(frame, wo);
            stats[9] = luminance(bsdf_diffuse_reflectance_dir(s, wo));
            stats[10] = bsdf_albedo_dir(lo, alpha).x;
            stats[11] = select(BSDF_ALBEDO_FIT_ERROR, BSDF_ALBEDO_ANISO_FIT_ERROR, alpha.x != alpha.y);
            for (var k = 0u; k < 512u; k++) {
                let r = ((id.x * 512u + k) * 31u + config) * 5u + view;
                // Half the directions uniform over the sphere, half reflected
                // about a GGX normal: `tan theta_h = sqrt(u / (1 - u))`,
                // stretched by the widths.
                let phi = h(r * 8u + 1u) * 6.2831853;
                var wi: vec3<f32>;
                if h(r * 8u + 5u) < 0.5 {
                    let z = h(r * 8u) * 2.0 - 1.0;
                    wi = vec3<f32>(sqrt(max(1.0 - z * z, 0.0)) * cos(phi), sqrt(max(1.0 - z * z, 0.0)) * sin(phi), z);
                } else {
                    let u = h(r * 8u);
                    let t = sqrt(u / max(1.0 - u, 1e-7));
                    let m = normalize(vec3<f32>(alpha.x * t * cos(phi), alpha.y * t * sin(phi), 1.0));
                    wi = bsdf_to_world(frame, reflect(-lo, m));
                }
                let mixture = 0.5 / 12.566371 + 0.5 * ggx_reflection_pdf(lo, bsdf_to_local(frame, wi), alpha);
                let evaluated = luminance(bsdf_eval(s, wo, wi)) / mixture;
                stats[0] += evaluated;
                stats[1] += evaluated * evaluated;
                let diffuse = select(0.0, luminance(bsdf_eval(s, wo, wi) - bsdf_eval(specular_only, wo, wi)) / mixture, wi.z > 0.0);
                stats[7] += diffuse;
                stats[8] += diffuse * diffuse;
                let sample = bsdf_sample(s, wo, vec3<f32>(h(r * 8u + 2u), h(r * 8u + 3u), h(r * 8u + 4u)));
                let w = luminance(sample.weight);
                stats[2] += w;
                stats[3] += w * w;
                let density = bsdf_pdf(s, wo, wi) / mixture;
                stats[4] += density;
                stats[6] += density * density;
                stats[5] = max(stats[5], max(sample.weight.r, max(sample.weight.g, sample.weight.b)));
            }
            let at = ((id.x * 31u + config) * 5u + view) * 12u;
            for (var j = 0u; j < 12u; j++) { out[at + j] = stats[j]; }
        }
    }
}
"#;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })
}

/// Runs `kernel` (with the frame's hash, surface and BSDF snippets) on
/// `THREADS` invocations and reads back its `floats` outputs.
fn dispatch(device: &wgpu::Device, queue: &wgpu::Queue, kernel: &str, floats: u64) -> Vec<f32> {
    let source =
        helio_core::shader::resolve_with(kernel, &[HASH_SNIPPET, SURFACE_SNIPPET, BSDF_SNIPPET]);
    #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = floats * 4;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(THREADS / 64, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().expect("mapped");
    bytemuck::cast_slice::<u8, f32>(&mapped).to_vec()
}

/// A configuration and view's totals: (mean, standard error) of the evaluated
/// estimate and of the sampled weight, (mean, standard error) of the pdf's
/// integral, the largest weight; (mean, standard error) of the diffuse
/// lobe's integral, `bsdf_diffuse_reflectance`, the fitted albedo and the
/// fit's bound.
struct Totals {
    evaluated: [f64; 2],
    sampled: [f64; 2],
    pdf: [f64; 2],
    most: f64,
    diffuse: [f64; 2],
    reflectance: f64,
    albedo: f64,
    bound: f64,
}

fn totals(values: &[f32], config: u32, view: u32) -> Totals {
    let mut sums = [0.0f64; STATS];
    let mut most = 0.0f64;
    for thread in 0..THREADS {
        let at = (((thread * CONFIGS + config) * VIEWS + view) as usize) * STATS;
        for (k, sum) in sums.iter_mut().enumerate().take(5) {
            *sum += f64::from(values[at + k]);
        }
        most = most.max(f64::from(values[at + 5]));
        for (k, sum) in sums.iter_mut().enumerate().take(9).skip(6) {
            *sum += f64::from(values[at + k]);
        }
        for k in 9..STATS {
            sums[k] = f64::from(values[at + k]);
        }
    }
    let n = f64::from(THREADS * SAMPLES);
    let stat = |sum: f64, squares: f64| {
        let mean = sum / n;
        [mean, ((squares / n - mean * mean).max(0.0) / n).sqrt()]
    };
    Totals {
        evaluated: stat(sums[0], sums[1]),
        sampled: stat(sums[2], sums[3]),
        pdf: stat(sums[4], sums[6]),
        most,
        diffuse: stat(sums[7], sums[8]),
        reflectance: sums[9],
        albedo: sums[10],
        bound: sums[11],
    }
}

#[test]
fn the_bsdf_conserves_energy_and_its_sampler_matches_it() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let values = dispatch(
        &device,
        &queue,
        KERNEL,
        u64::from(THREADS * CONFIGS * VIEWS) * STATS as u64,
    );
    for config in 0..CONFIGS {
        for view in 0..VIEWS {
            let Totals {
                evaluated,
                sampled,
                pdf,
                most,
                diffuse,
                reflectance,
                albedo,
                bound,
            } = totals(&values, config, view);
            let label = format!("config {config}, view {view}");
            println!(
                "{label}: integral {:.4} (+-{:.4}), sampled {:.4} (+-{:.4}), pdf mass {:.4} (+-{:.4}), largest weight {most:.3}, fitted albedo {albedo:.4}",
                evaluated[0], evaluated[1], sampled[0], sampled[1], pdf[0], pdf[1]
            );
            // The two estimates of the same integral agree.
            let tolerance =
                5.0 * (evaluated[1] * evaluated[1] + sampled[1] * sampled[1]).sqrt() + 1e-4;
            assert!(
                (evaluated[0] - sampled[0]).abs() <= tolerance,
                "{label}: the evaluated integral {} and the sampled estimate {} disagree",
                evaluated[0],
                sampled[0]
            );
            assert!(
                pdf[0] <= 1.0 + 5.0 * pdf[1] + 1e-3,
                "{label}: pdf mass {} (+-{})",
                pdf[0],
                pdf[1]
            );
            let noise = 5.0 * sampled[1] + 1e-4;
            let energy = sampled[0];
            let metal = (config < 20 && config % 2 == 1) || config == 26;
            // A white metal returns `E / E_fit` of what it receives, within
            // `bound / (1 - bound)` for isotropic (`BSDF_ALBEDO_FIT_ERROR`) and
            // anisotropic (`BSDF_ALBEDO_ANISO_FIT_ERROR`) alike.
            let fitted = bound / (1.0 - bound);
            let (above, below) = (fitted, fitted);
            if config == 20 {
                // A white Lambertian surface reflects all it receives.
                assert!((energy - 1.0).abs() <= 1e-3, "{label}: {energy}");
            } else if config != 21 && config != 22 {
                assert!(
                    energy <= 1.0 + above + noise,
                    "{label}: a white surface reflects {energy} of a uniform environment (at most 1 + {above})"
                );
            }
            if metal {
                assert!(
                    energy >= 1.0 - below - METAL_KEPT - noise,
                    "{label}: a white metal reflects {energy} of a uniform environment (at least 1 - {})",
                    below + METAL_KEPT
                );
                // Every specular sample's weight is `F G2 / G1` times the
                // compensation `1 + f0 (1 / E - 1)`, at most `1 / E`.
                assert!(
                    most <= 1.0 / albedo + 1e-3,
                    "{label}: a specular weight of {most}"
                );
            }
            // The diffuse reflectance an irradiance is multiplied by is the
            // diffuse lobe's integral (the normalisation's means within the
            // fit's bound).
            assert!(
                (diffuse[0] - reflectance).abs() <= 5.0 * diffuse[1] + bound * reflectance + 1e-4,
                "{label}: the diffuse lobe integrates to {} (+-{}), bsdf_diffuse_reflectance {reflectance}",
                diffuse[0],
                diffuse[1]
            );
        }
    }
}

const RECIPROCITY_KERNEL: &str = r#"//!use frame_hash
//!use frame_surface
//!use frame_bsdf
@group(0) @binding(0) var<storage, read_write> out: array<f32>;

fn h(x: u32) -> f32 {
    return frame_unit(frame_hash(x));
}

// A direction above the surface, n.w from 0.02.
fn above(r: u32) -> vec3<f32> {
    let z = 0.02 + 0.98 * h(r);
    let phi = h(r + 1u) * 6.2831853;
    return vec3<f32>(sqrt(max(1.0 - z * z, 0.0)) * cos(phi), sqrt(max(1.0 - z * z, 0.0)) * sin(phi), z);
}

// A white dielectric at roughness 0.3 and 0.8, a coloured one, an
// anisotropic one, a rough metal of colour.
fn surface(config: u32) -> SurfaceData {
    let n = vec3<f32>(0.0, 0.0, 1.0);
    switch config {
        case 0u: { return surface_data(vec3<f32>(1.0), n, 0.3, 0.0, vec3<f32>(0.0)); }
        case 1u: { return surface_data(vec3<f32>(1.0), n, 0.8, 0.0, vec3<f32>(0.0)); }
        case 2u: { return surface_data(vec3<f32>(0.6, 0.3, 0.1), n, 0.45, 0.0, vec3<f32>(0.0)); }
        case 3u: {
            var s = surface_data(vec3<f32>(0.8), n, 0.5, 0.0, vec3<f32>(0.0));
            s.flags = SURFACE_FLAG_ANISOTROPIC;
            s.roughness_aniso_x = 0.09;
            s.roughness_aniso_y = 0.4;
            s.aniso_rotation = 0.7;
            return s;
        }
        default: { return surface_data(vec3<f32>(0.9, 0.6, 0.3), n, 0.7, 1.0, vec3<f32>(0.0)); }
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    for (var config = 0u; config < 5u; config++) {
        let s = surface(config);
        var specular_only = s;
        specular_only.albedo = vec4<f32>(0.0, 0.0, 0.0, s.albedo.a);
        // The largest relative asymmetry of the diffuse lobe, and of the
        // whole BSDF against the compensation's.
        var worst = vec2<f32>(0.0);
        for (var k = 0u; k < 64u; k++) {
            let r = ((id.x * 64u + k) * 8u + config) * 4u;
            let wo = above(r * 2u);
            let wi = above(r * 2u + 2u);
            let f_oi = bsdf_eval(s, wo, wi) / wi.z;
            let f_io = bsdf_eval(s, wi, wo) / wo.z;
            let s_oi = bsdf_eval(specular_only, wo, wi) / wi.z;
            let s_io = bsdf_eval(specular_only, wi, wo) / wo.z;
            let d_oi = f_oi - s_oi;
            let d_io = f_io - s_io;
            // The diffuse lobe is the evaluation less the specular lobe's
            // (bit for bit the same in both): that subtraction rounds by
            // the whole evaluation's last bits (four of them taken off).
            let rounding = 2.4e-7 * max(abs(f_oi), abs(f_io));
            let scale = max(max(d_oi.r, max(d_oi.g, d_oi.b)), 1e-6);
            let d = max(abs(d_oi - d_io) - rounding, vec3<f32>(0.0)) / scale;
            worst.x = max(worst.x, max(d.r, max(d.g, d.b)));
            // `f(wo, wi) - f(wi, wo) = f_s(wo, wi) (1 - c(wi) / c(wo))`.
            let alpha = bsdf_alphas(s);
            let frame = bsdf_frame(s);
            let c_o = bsdf_compensation(bsdf_albedo_dir(bsdf_local_view(frame, wo), alpha), s.specular_f0);
            let c_i = bsdf_compensation(bsdf_albedo_dir(bsdf_local_view(frame, wi), alpha), s.specular_f0);
            let expected = s_oi * (1.0 - c_i / c_o);
            let whole = abs((f_oi - f_io) - expected) / max(max(f_oi.r, max(f_oi.g, f_oi.b)), 1e-6);
            worst.y = max(worst.y, max(whole.r, max(whole.g, whole.b)));
        }
        out[(id.x * 5u + config) * 2u] = worst.x;
        out[(id.x * 5u + config) * 2u + 1u] = worst.y;
    }
}
"#;

#[test]
fn the_diffuse_lobe_is_reciprocal() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let values = dispatch(
        &device,
        &queue,
        RECIPROCITY_KERNEL,
        u64::from(THREADS * 5 * 2),
    );
    for config in 0..5usize {
        let mut worst = [0.0f32; 2];
        for thread in 0..THREADS as usize {
            for (k, w) in worst.iter_mut().enumerate() {
                *w = w.max(values[(thread * 5 + config) * 2 + k]);
            }
        }
        println!(
            "config {config}: diffuse f(wo, wi) against f(wi, wo) within {:.2e}, the whole BSDF's difference the compensation's within {:.2e}",
            worst[0], worst[1]
        );
        // f32 rounding: the fit is within 2.5e-5 of its f64 value in f32
        // (`helio-bsdf-fit`), and the two directions' albedos are fitted at
        // two call sites the compiler may round differently, so `1 - E_c`
        // differs by up to 5e-5 over at least 0.22 (roughness 0.05 at n.wo
        // 0.02; these surfaces' least is 0.48).
        assert!(
            worst[0] <= 2.5e-4,
            "config {config}: the diffuse lobe is not reciprocal: {}",
            worst[0]
        );
        assert!(
            worst[1] <= 1e-4,
            "config {config}: the BSDF's asymmetry is not the compensation's: {}",
            worst[1]
        );
    }
}

const LOBE_KERNEL: &str = r#"//!use frame_hash
//!use frame_surface
//!use frame_bsdf
@group(0) @binding(0) var<storage, read_write> out: array<f32>;

fn h(x: u32) -> f32 {
    return frame_unit(frame_hash(x));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let roughness = array<f32, 5>(0.05, 0.1, 0.3, 0.6, 1.0);
    for (var config = 0u; config < 5u; config++) {
        // A white metal: reflectance 0.999, no diffuse lobe.
        let s = surface_data(vec3<f32>(1.0), vec3<f32>(0.0, 0.0, 1.0), roughness[config], 1.0, vec3<f32>(0.0));
        for (var view = 0u; view < 4u; view++) {
            let c = array<f32, 4>(1.0, 0.5, 0.2, 0.05)[view];
            let wo = vec3<f32>(sqrt(1.0 - c * c), 0.0, c);
            // The multiple-scattering factor the lobe is evaluated with.
            let compensation = bsdf_compensation(bsdf_albedo(c, bsdf_alphas(s)), s.specular_f0).g;
            var stats = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
            for (var k = 0u; k < 256u; k++) {
                let r = ((id.x * 256u + k) * 8u + config) * 4u + view;
                let sample = bsdf_sample(s, wo, vec3<f32>(h(r * 8u), h(r * 8u + 1u), h(r * 8u + 2u)));
                let w = sample.weight.g;
                stats[0] += w / compensation;
                stats[1] += (w / compensation) * (w / compensation);
                // The weight is the evaluation over the density.
                if sample.pdf > 0.0 {
                    let expected = bsdf_eval(s, wo, sample.wi).g / bsdf_pdf(s, wo, sample.wi);
                    stats[4] = max(stats[4], abs(w - expected) / max(expected, 1e-6));
                }
                // The density's integral under an even mixture of the
                // sampler and uniform directions.
                var wi: vec3<f32>;
                if h(r * 8u + 3u) < 0.5 {
                    wi = bsdf_sample(s, wo, vec3<f32>(h(r * 8u + 4u), h(r * 8u + 5u), h(r * 8u + 6u))).wi;
                } else {
                    let z = h(r * 8u + 4u) * 2.0 - 1.0;
                    let phi = h(r * 8u + 5u) * 6.2831853;
                    wi = vec3<f32>(sqrt(max(1.0 - z * z, 0.0)) * cos(phi), sqrt(max(1.0 - z * z, 0.0)) * sin(phi), z);
                }
                let p = bsdf_pdf(s, wo, wi);
                let mass = p / (0.5 * p + 0.5 / 12.566371);
                stats[2] += mass;
                stats[3] += mass * mass;
            }
            let at = ((id.x * 5u + config) * 4u + view) * 5u;
            for (var j = 0u; j < 5u; j++) { out[at + j] = stats[j]; }
        }
    }
}
"#;

/// The directional albedo of a white metal's lobe (`F` with reflectance
/// 0.999 and Schlick's grazing 1, GGX of width `roughness^2` floored at the
/// contract's 0.002025, Smith's height-correlated masking) seen from
/// `cos_o`, by quadrature over the half vector: with `t` uniform in [0, 1)
/// for `tan^2 theta_h = alpha^2 t / (1 - t)` and `phi` uniform,
/// `D cos theta_h d omega_h = dt dphi / 2 pi`, so the distribution cancels
/// and `int f cos_i d omega_i = int F V cos_i 4 (wo.h) / cos theta_h dt dphi
/// / 2 pi`.
fn ggx_albedo(roughness: f64, cos_o: f64) -> f64 {
    let alpha = (roughness * roughness).max(0.002025);
    let wo = [(1.0 - cos_o * cos_o).sqrt(), 0.0, cos_o];
    let n = 2000;
    let a = |w: [f64; 3]| (alpha * alpha * (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2]).sqrt();
    let mut sum = 0.0;
    for i in 0..n {
        // `t = 1 - u^2`: the integrand's `1 / cos theta_h` grows as
        // `1 / sqrt(1 - t)` toward the horizon, which this takes out.
        let u = (i as f64 + 0.5) / n as f64;
        let t = 1.0 - u * u;
        let tan2 = alpha * alpha * t / (1.0 - t);
        let cos_h = 1.0 / (1.0 + tan2).sqrt();
        let sin_h = (1.0 - cos_h * cos_h).max(0.0).sqrt();
        for j in 0..n {
            let phi = (j as f64 + 0.5) / n as f64 * std::f64::consts::TAU;
            let h = [sin_h * phi.cos(), sin_h * phi.sin(), cos_h];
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
            let v = 0.5 / (wi[2] * a(wo) + wo[2] * a(wi));
            let f = 0.999 + 0.001 * (1.0 - oh).powi(5);
            sum += f * v * wi[2] * 4.0 * oh / cos_h * 2.0 * u;
        }
    }
    sum / (n * n) as f64
}

#[test]
fn the_specular_lobe_is_ggx() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let values = dispatch(
        &device,
        &queue,
        LOBE_KERNEL,
        u64::from(THREADS * 5 * VIEWS_GGX) * 5,
    );
    let n = f64::from(THREADS * 256);
    for (config, roughness) in [0.05, 0.1, 0.3, 0.6, 1.0].into_iter().enumerate() {
        for (view, cos_o) in [1.0, 0.5, 0.2, 0.05].into_iter().enumerate() {
            let mut sums = [0.0f64; 4];
            let mut worst = 0.0f64;
            for thread in 0..THREADS as usize {
                let at = ((thread * 5 + config) * 4 + view) * 5;
                for (k, sum) in sums.iter_mut().enumerate() {
                    *sum += f64::from(values[at + k]);
                }
                worst = worst.max(f64::from(values[at + 4]));
            }
            let stat = |sum: f64, squares: f64| {
                let mean = sum / n;
                (mean, ((squares / n - mean * mean).max(0.0) / n).sqrt())
            };
            let (albedo, albedo_se) = stat(sums[0], sums[1]);
            let (mass, mass_se) = stat(sums[2], sums[3]);
            let expected = ggx_albedo(roughness, cos_o);
            println!(
                "roughness {roughness}, n.wo {cos_o}: albedo {albedo:.5} (+-{albedo_se:.5}) against {expected:.5}, density mass {mass:.5} (+-{mass_se:.5}), weight against eval/pdf {worst:.2e}"
            );
            assert!(
                (albedo - expected).abs() <= 5.0 * albedo_se + 1e-4,
                "roughness {roughness}, n.wo {cos_o}: sampled albedo {albedo} against GGX's {expected}"
            );
            assert!(expected <= 1.0 && albedo <= 1.0 + 5.0 * albedo_se + 1e-4);
            assert!(
                (mass - 1.0).abs() <= 5.0 * mass_se + 1e-4,
                "roughness {roughness}, n.wo {cos_o}: the density integrates to {mass} (+-{mass_se})"
            );
            assert!(
                worst <= 1e-4,
                "a sample's weight is not eval / pdf: {worst}"
            );
        }
    }
}

/// `the_specular_lobe_is_ggx`'s views.
const VIEWS_GGX: u32 = 4;

const DIRECTIONAL_ALBEDO_KERNEL: &str = r#"
//!use frame_hash
//!use frame_surface
//!use frame_bsdf

@group(0) @binding(0) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x != 0u { return; }
    // 0: black dielectric (albedo = 0, metallic = 0, specular_f0 = 0.04)
    var black_dielectric = SurfaceData(
        vec4<f32>(0.0, 0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0), 1.0, 0.05, 0.0,
        vec3<f32>(0.04), vec3<f32>(0.0), 1.0, 0u, vec3<f32>(0.0), 0.0, 0.0, 0.0, 0.0,
    );
    let bd = bsdf_directional_albedo(black_dielectric, 0.8);
    out[0] = bd.x;
    out[1] = bd.y;
    out[2] = bd.z;
    // 1: pure black metal (albedo = 0, metallic = 1, specular_f0 = 0.0)
    var black_metal = black_dielectric;
    black_metal.metallic = 1.0;
    black_metal.specular_f0 = vec3<f32>(0.0);
    let bm = bsdf_directional_albedo(black_metal, 0.8);
    out[3] = bm.x;
    out[4] = bm.y;
    out[5] = bm.z;
    // 2: coloured dielectric (diffuse + specular) vs manual diff + spec terms
    var coloured = black_dielectric;
    coloured.albedo = vec4<f32>(0.6, 0.3, 0.1, 1.0);
    coloured.roughness = 0.35;
    let cd = bsdf_directional_albedo(coloured, 0.5);
    let spec_only = bsdf_reflected(bsdf_albedo(0.5, bsdf_alphas(coloured)), coloured.specular_f0);
    let diff_only = bsdf_diffuse_reflectance(coloured, 0.5);
    out[6] = cd.x - (diff_only.x + spec_only.x);
    out[7] = cd.y - (diff_only.y + spec_only.y);
    out[8] = cd.z - (diff_only.z + spec_only.z);
}
"#;

#[test]
fn directional_albedo_includes_specular_fresnel_on_black_dielectrics() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let values = dispatch(&device, &queue, DIRECTIONAL_ALBEDO_KERNEL, 9);
    assert!(
        values[0] > 0.03 && values[1] > 0.03 && values[2] > 0.03,
        "black dielectric must keep non-zero directional albedo from specular_f0: {:?}",
        &values[0..3]
    );
    assert_eq!(
        &values[3..6],
        &[0.0, 0.0, 0.0],
        "pure black metal has zero albedo"
    );
    for (c, &err) in values[6..9].iter().enumerate() {
        assert!(err.abs() < 1e-6, "channel {c} mismatch: {err}");
    }
}

const BODY_KERNEL: &str = r#"//!use frame_hash
//!use frame_surface
//!use frame_bsdf
@group(0) @binding(0) var<storage, read_write> out: array<f32>;

fn h(x: u32) -> f32 {
    return frame_unit(frame_hash(x));
}

// A direction of the whole sphere.
fn anywhere(r: u32) -> vec3<f32> {
    let z = 2.0 * h(r) - 1.0;
    let phi = h(r + 1u) * 6.2831853;
    return vec3<f32>(sqrt(max(1.0 - z * z, 0.0)) * vec2<f32>(cos(phi), sin(phi)), z);
}

// A plain surface, a leaf, a subsurface one, a crown, a leaf black to light
// from the front, an anisotropic one, a black one, a lacquered one, a cloth,
// a leaf and a crown with a directional share.
fn surface(config: u32) -> SurfaceData {
    var s = surface_data(vec3<f32>(0.6, 0.3, 0.1), vec3<f32>(0.0, 0.0, 1.0), 0.45, 0.0, vec3<f32>(0.0));
    s.subsurface_color = vec3<f32>(0.2, 0.5, 0.0);
    switch config {
        case 0u: { s.flags = 0u; }
        case 1u: { s.flags = SURFACE_FLAG_TWO_SIDED; }
        case 2u: { s.flags = SURFACE_FLAG_SUBSURFACE; }
        case 3u: {
            s.flags = SURFACE_FLAG_TWO_SIDED | SURFACE_FLAG_BROAD_TRANSMISSION | SURFACE_FLAG_CROWN_SHEEN;
            s.subsurface_radius = 0.6;
        }
        case 4u: { s.flags = SURFACE_FLAG_TWO_SIDED; s.albedo = vec4<f32>(0.0, 0.0, 0.0, 1.0); }
        case 5u: {
            s.flags = SURFACE_FLAG_ANISOTROPIC;
            s.roughness_aniso_x = 0.09;
            s.roughness_aniso_y = 0.4;
        }
        case 6u: { s.flags = 0u; s.albedo = vec4<f32>(0.0, 0.0, 0.0, 1.0); }
        case 7u: { s.flags = SURFACE_FLAG_CLEARCOAT; s.subsurface_radius = 0.2; }
        case 8u: { s.flags = SURFACE_FLAG_SHEEN; s.subsurface_radius = 0.4; }
        case 9u: { s.flags = SURFACE_FLAG_TWO_SIDED; s.roughness_aniso_x = 0.8; }
        default: {
            s.flags = SURFACE_FLAG_TWO_SIDED | SURFACE_FLAG_BROAD_TRANSMISSION;
            s.subsurface_radius = 0.6;
            s.roughness_aniso_x = 1.0;
        }
    }
    return s;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    for (var config = 0u; config < 11u; config++) {
        var worst = 0.0;
        var least = 1e9;
        for (var k = 0u; k < 16u; k++) {
            let r = ((id.x * 16u + k) * 11u + config) * 4u;
            var wo = anywhere(r);
            wo.z = max(abs(wo.z), 0.02);
            let wi = anywhere(r + 2u);
            let p = bsdf_prepare(surface(config), normalize(wo));
            let whole = bsdf_eval_prepared(p, wi);
            let lobe = bsdf_eval_specular(p, wi);
            let light = bsdf_body_light(p, wi);
            let off = abs(bsdf_body_reflectance(p) * light / BSDF_PI + lobe - whole);
            let error = off / max(whole, vec3<f32>(1e-3));
            worst = max(worst, max(error.r, max(error.g, error.b)));
            if wi.z > 0.1 { least = min(least, min(light.r, min(light.g, light.b))); }
        }
        out[(id.x * 11u + config) * 2u] = worst;
        out[(id.x * 11u + config) * 2u + 1u] = least;
    }
}
"#;

/// The rest of the BSDF past its specular lobe and layers is a reflectance times a light
/// (`bsdf_body_reflectance`, `bsdf_body_light`), from the front and from
/// behind; a black surface still says what light reaches it, so a filter does
/// not read it as shade.
#[test]
fn the_body_and_its_light_are_the_bsdf_less_its_specular_lobe() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let values = dispatch(&device, &queue, BODY_KERNEL, u64::from(THREADS) * 22);
    for config in 0..11 {
        let at = || {
            values
                .chunks(22)
                .map(move |t| (t[2 * config], t[2 * config + 1]))
        };
        let worst = at().map(|t| t.0).fold(0.0, f32::max);
        // Rounding of the sum and of the division.
        assert!(worst < 2e-5, "configuration {config}: off by {worst}");
        if config != 4 {
            let least = at().map(|t| t.1).fold(f32::MAX, f32::min);
            assert!(
                least > 0.0,
                "configuration {config}: lit from the front by {least}"
            );
        }
    }
}

const LAYERS_KERNEL: &str = r#"//!use frame_hash
//!use frame_surface
//!use frame_bsdf
@group(0) @binding(0) var<storage, read_write> out: array<f32>;

fn h(x: u32) -> f32 {
    return frame_unit(frame_hash(x));
}

// A white sheen over a white base with no reflectance of its own, narrow and
// wide; a coloured cloth over a coloured plastic; a lacquer over a rough
// coloured plastic; a rough half-strength one over a white metal.
fn surface(config: u32) -> SurfaceData {
    let n = vec3<f32>(0.0, 0.0, 1.0);
    var s = surface_data(vec3<f32>(1.0), n, 0.5, 0.0, vec3<f32>(0.0));
    s.flags = SURFACE_FLAG_SHEEN;
    s.subsurface_color = vec3<f32>(1.0);
    switch config {
        case 0u: { s.specular_f0 = vec3<f32>(0.0); s.subsurface_radius = 0.3; }
        case 1u: { s.specular_f0 = vec3<f32>(0.0); s.subsurface_radius = 1.0; }
        case 2u: {
            s = surface_data(vec3<f32>(0.6, 0.3, 0.1), n, 0.45, 0.0, vec3<f32>(0.0));
            s.flags = SURFACE_FLAG_SHEEN;
            s.subsurface_color = vec3<f32>(0.2, 0.5, 0.9);
            s.subsurface_radius = 0.6;
        }
        case 3u: {
            s = surface_data(vec3<f32>(0.6, 0.3, 0.1), n, 0.6, 0.0, vec3<f32>(0.0));
            s.flags = SURFACE_FLAG_CLEARCOAT;
            s.subsurface_color = vec3<f32>(1.0, 0.0, 0.0);
            s.subsurface_radius = 0.05;
        }
        default: {
            s = surface_data(vec3<f32>(1.0), n, 0.5, 1.0, vec3<f32>(0.0));
            s.flags = SURFACE_FLAG_CLEARCOAT;
            s.subsurface_color = vec3<f32>(0.5, 0.0, 0.0);
            s.subsurface_radius = 0.4;
        }
    }
    return s;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    for (var config = 0u; config < 5u; config++) {
        let s = surface(config);
        for (var view = 0u; view < 5u; view++) {
            let c = array<f32, 5>(1.0, 0.5, 0.2, 0.05, 0.02)[view];
            let wo = vec3<f32>(sqrt(1.0 - c * c), 0.0, c);
            let p = bsdf_prepare(s, wo);
            var stats = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for (var k = 0u; k < 256u; k++) {
                let r = (((id.x * 256u + k) * 5u + config) * 5u + view) * 8u;
                let b = bsdf_sample(s, wo, vec3<f32>(h(r), h(r + 1u), h(r + 2u)));
                stats[0] += b.weight.g;
                stats[1] += b.weight.g * b.weight.g;
                if b.pdf > 0.0 {
                    let spec = bsdf_eval_specular(p, b.wi).g / b.pdf;
                    stats[2] += spec;
                    stats[3] += spec * spec;
                }
                // The density's integral, as `the_specular_lobe_is_ggx` does.
                var wi = bsdf_sample(s, wo, vec3<f32>(h(r + 4u), h(r + 5u), h(r + 6u))).wi;
                if h(r + 3u) < 0.5 {
                    let z = h(r + 4u) * 2.0 - 1.0;
                    let phi = h(r + 5u) * 6.2831853;
                    wi = vec3<f32>(sqrt(max(1.0 - z * z, 0.0)) * vec2<f32>(cos(phi), sin(phi)), z);
                }
                let pdf = bsdf_pdf(s, wo, wi);
                let mass = pdf / (0.5 * pdf + 0.5 / 12.566371);
                stats[4] += mass;
                stats[5] += mass * mass;
            }
            stats[6] = bsdf_body_reflectance(p).g;
            stats[7] = bsdf_specular_albedo_of(p).g;
            let at = ((id.x * 5u + config) * 5u + view) * 8u;
            for (var j = 0u; j < 8u; j++) { out[at + j] = stats[j]; }
        }
    }
}
"#;

/// A layer over a base (a sheen, a clear coat), under a uniform environment
/// of radiance 1: `bsdf_sample`'s weights and their specular share average to
/// the closed forms the lighting multiplies an irradiance and the lights'
/// specular signal by (`bsdf_body_reflectance`, `bsdf_specular_albedo_of`), so
/// the base loses what the layer reflects; and the sampler's density
/// integrates to 1 (what its lobes send below the horizon, over the sphere).
/// Tolerance: five standard errors, and the three fits' bounds.
#[test]
fn a_layer_takes_from_the_base_what_it_reflects() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let values = dispatch(&device, &queue, LAYERS_KERNEL, u64::from(THREADS) * 200);
    let n = f64::from(THREADS) * 256.0;
    for config in 0..5 {
        for view in 0..5 {
            let at = (config * 5 + view) * 8;
            let sum = |k: usize| -> f64 { values.chunks(200).map(|t| f64::from(t[at + k])).sum() };
            let stat = |k: usize| {
                let mean = sum(k) / n;
                (
                    mean,
                    ((sum(k + 1) / n - mean * mean).max(0.0) / n).sqrt() * 5.0,
                )
            };
            let (all, specular, mass) = (stat(0), stat(2), stat(4));
            let (body, albedo) = (f64::from(values[at + 6]), f64::from(values[at + 7]));
            let label = format!("configuration {config}, view {view}");
            println!(
                "{label}: {:.4} (+-{:.4}) against {:.4}, specular {:.4} (+-{:.4}) against {albedo:.4}, density {:.4}",
                all.0, all.1, body + albedo, specular.0, specular.1, mass.0
            );
            // The sheen's fit, the base's and the coat's.
            let fits = 0.0055 + 2.0 * 0.0048;
            assert!(
                (all.0 - body - albedo).abs() <= all.1 + fits,
                "{label}: reflects {} against {}",
                all.0,
                body + albedo
            );
            assert!(
                (specular.0 - albedo).abs() <= specular.1 + fits,
                "{label}: its specular light {} against {albedo}",
                specular.0
            );
            assert!(all.0 <= 1.0 + all.1 + fits, "{label}: reflects {}", all.0);
            assert!(
                (mass.0 - 1.0).abs() <= mass.1 + 1e-3,
                "{label}: the density integrates to {}",
                mass.0
            );
        }
    }
}
