//! The frame's BSDF (`frame_bsdf`) on a real device, by Monte Carlo over
//! many surfaces and view angles (skipped without a device):
//!
//! - **White furnace**: under a uniform environment of radiance 1, a
//!   surface of albedo 1 reflects `integral of bsdf_eval` toward the eye:
//!   exactly 1 for a white Lambertian surface (F0 0), at most 1 for white
//!   dielectrics (F0 2% and 4%, the roughnesses where the old coupling
//!   `1 - F(wo.h)` gained most), a white wrapped-diffuse (subsurface)
//!   surface and white metals, at every view down to n.wo 0.05
//!   (microfacet multiple scattering is not modelled, so rough surfaces
//!   return less). The function under test is the one the deferred lighting
//!   calls (`frame_bsdf`'s `bsdf_eval`).
//! - **The sampler matches the evaluation**: the mean of `bsdf_sample`'s
//!   weights is that same integral (the estimator a path tracer uses agrees
//!   with the evaluation a light uses), and `bsdf_pdf` integrates to at most
//!   one.
//! - **A specular sample never gains energy**: for a pure specular surface
//!   each weight is `F G2 / G1`, at most 1.
//! - **The diffuse reflectance is the diffuse lobe's integral**:
//!   `bsdf_diffuse_reflectance` (what a lighting model multiplies an
//!   irradiance by) against the integral over the hemisphere above of
//!   `bsdf_eval` less its specular lobe (the same surface with no albedo).
//!
//! - **The specular lobe is GGX** (`the_specular_lobe_is_ggx`): for a white
//!   metal at roughness 0.05, 0.1, 0.3, 0.6 and 1.0 and four views, the mean
//!   of `bsdf_sample`'s weights (each `eval / pdf`, checked per sample) is
//!   the lobe's directional albedo by quadrature here of Walter's GGX with
//!   Smith's height-correlated masking (f64, over the half vector, where the
//!   distribution cancels), at most 1; and `bsdf_pdf` integrates to 1, drawn
//!   from an even mixture of the sampler and uniform directions (a density the
//!   sampler does not draw by would not integrate to 1 under it).
//!
//! The integral is estimated with uniformly distributed directions over the
//! sphere (independent of the BSDF's own sampling). Tolerances: five
//! standard errors of each estimate, from the samples' spread.

use helio_frame_api::gbuffer::{BSDF_SNIPPET, SURFACE_SNIPPET};
use helio_frame_api::sampling::HASH_SNIPPET;

const THREADS: u32 = 64 * 64;
const SAMPLES: u32 = 512;
/// Configurations (`config` in the kernel) and view angles.
const CONFIGS: u32 = 12;
const VIEWS: u32 = 4;
/// Per thread, configuration and view: sum and sum of squares of the
/// uniform estimate (luminance), of the sampled weight, the pdf's uniform
/// estimate, the largest weight, the pdf estimate's squares; sum and sum of squares of the diffuse lobe's
/// uniform estimate, and `bsdf_diffuse_reflectance` (luminance).
const STATS: usize = 10;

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

// The configurations: a white rough dielectric, a white Lambertian
// surface (F0 0), white metal at three roughnesses, a white anisotropic
// metal, a glossy dielectric, a thin two-sided leaf, white dielectrics
// where the old coupling gained most (F0 4% and 2% at roughness 0.3, 2% at
// 0.45), a white subsurface surface.
fn surface(config: u32) -> SurfaceData {
    let n = vec3<f32>(0.0, 0.0, 1.0);
    switch config {
        case 0u: { return surface_data(vec3<f32>(1.0), n, 0.8, 0.0, vec3<f32>(0.0)); }
        case 1u: {
            var s = surface_data(vec3<f32>(1.0), n, 0.5, 0.0, vec3<f32>(0.0));
            s.specular_f0 = vec3<f32>(0.0);
            return s;
        }
        case 2u: { return surface_data(vec3<f32>(1.0), n, 0.3, 1.0, vec3<f32>(0.0)); }
        case 3u: { return surface_data(vec3<f32>(1.0), n, 0.6, 1.0, vec3<f32>(0.0)); }
        case 4u: { return surface_data(vec3<f32>(1.0), n, 1.0, 1.0, vec3<f32>(0.0)); }
        case 5u: {
            var s = surface_data(vec3<f32>(1.0), n, 0.5, 1.0, vec3<f32>(0.0));
            s.flags = SURFACE_FLAG_ANISOTROPIC;
            s.roughness_aniso_x = 0.09;
            s.roughness_aniso_y = 0.4;
            s.aniso_rotation = 0.7;
            return s;
        }
        case 6u: { return surface_data(vec3<f32>(0.6, 0.3, 0.1), n, 0.45, 0.0, vec3<f32>(0.0)); }
        case 7u: {
            return surface_with_transmission(surface_data(vec3<f32>(0.5, 0.7, 0.3), n, 0.7, 0.0, vec3<f32>(0.0)), vec3<f32>(0.3, 0.45, 0.2));
        }
        case 8u: { return surface_data(vec3<f32>(1.0), n, 0.3, 0.0, vec3<f32>(0.0)); }
        case 9u: {
            var s = surface_data(vec3<f32>(1.0), n, 0.3, 0.0, vec3<f32>(0.0));
            s.specular_f0 = vec3<f32>(0.02);
            return s;
        }
        case 10u: {
            var s = surface_data(vec3<f32>(1.0), n, 0.45, 0.0, vec3<f32>(0.0));
            s.specular_f0 = vec3<f32>(0.02);
            return s;
        }
        default: {
            var s = surface_data(vec3<f32>(1.0), n, 0.5, 0.0, vec3<f32>(0.0));
            s.flags = SURFACE_FLAG_SUBSURFACE;
            s.subsurface_color = vec3<f32>(1.0);
            return s;
        }
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    for (var config = 0u; config < 12u; config++) {
        let s = surface(config);
        for (var view = 0u; view < 4u; view++) {
            let c = array<f32, 4>(1.0, 0.5, 0.2, 0.05)[view];
            let wo = vec3<f32>(sqrt(1.0 - c * c), 0.0, c);
            var stats = array<f32, 10>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            // The surface's specular lobe alone: no albedo to scatter.
            var specular_only = s;
            specular_only.albedo = vec4<f32>(0.0, 0.0, 0.0, s.albedo.a);
            specular_only.subsurface_color = vec3<f32>(0.0);
            stats[9] = luminance(bsdf_diffuse_reflectance(s, c));
            for (var k = 0u; k < 512u; k++) {
                let r = ((id.x * 512u + k) * 16u + config) * 4u + view;
                // A uniform direction over the sphere.
                let z = h(r * 8u) * 2.0 - 1.0;
                let phi = h(r * 8u + 1u) * 6.2831853;
                let wi = vec3<f32>(sqrt(max(1.0 - z * z, 0.0)) * cos(phi), sqrt(max(1.0 - z * z, 0.0)) * sin(phi), z);
                let uniform = luminance(bsdf_eval(s, wo, wi)) * 12.566371;
                stats[0] += uniform;
                stats[1] += uniform * uniform;
                let diffuse = select(0.0, luminance(bsdf_eval(s, wo, wi) - bsdf_eval(specular_only, wo, wi)) * 12.566371, wi.z > 0.0);
                stats[7] += diffuse;
                stats[8] += diffuse * diffuse;
                let sample = bsdf_sample(s, wo, vec3<f32>(h(r * 8u + 2u), h(r * 8u + 3u), h(r * 8u + 4u)));
                let w = luminance(sample.weight);
                stats[2] += w;
                stats[3] += w * w;
                let density = bsdf_pdf(s, wo, wi) * 12.566371;
                stats[4] += density;
                stats[6] += density * density;
                stats[5] = max(stats[5], max(sample.weight.r, max(sample.weight.g, sample.weight.b)));
            }
            let at = ((id.x * 12u + config) * 4u + view) * 10u;
            for (var j = 0u; j < 10u; j++) { out[at + j] = stats[j]; }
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

fn run(device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<f32> {
    let source =
        helio_core::shader::resolve_with(KERNEL, &[HASH_SNIPPET, SURFACE_SNIPPET, BSDF_SNIPPET]);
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
    let size = u64::from(THREADS * CONFIGS * VIEWS) * STATS as u64 * 4;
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

/// A configuration and view's totals: (mean, standard error) of the uniform
/// estimate and of the sampled weight, (mean, standard error) of the pdf's
/// integral, the largest weight; (mean, standard error) of the diffuse
/// lobe's integral and `bsdf_diffuse_reflectance`.
struct Totals {
    uniform: [f64; 2],
    sampled: [f64; 2],
    pdf: [f64; 2],
    most: f64,
    diffuse: [f64; 2],
    reflectance: f64,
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
        sums[9] = f64::from(values[at + 9]);
    }
    let n = f64::from(THREADS * SAMPLES);
    let stat = |sum: f64, squares: f64| {
        let mean = sum / n;
        [mean, ((squares / n - mean * mean).max(0.0) / n).sqrt()]
    };
    Totals {
        uniform: stat(sums[0], sums[1]),
        sampled: stat(sums[2], sums[3]),
        pdf: stat(sums[4], sums[6]),
        most,
        diffuse: stat(sums[7], sums[8]),
        reflectance: sums[9],
    }
}

#[test]
fn the_bsdf_conserves_energy_and_its_sampler_matches_it() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let values = run(&device, &queue);
    for config in 0..CONFIGS {
        for view in 0..VIEWS {
            let Totals {
                uniform,
                sampled,
                pdf,
                most,
                diffuse,
                reflectance,
            } = totals(&values, config, view);
            let label = format!("config {config}, view {view}");
            println!(
                "{label}: integral {:.4} (+-{:.4}), sampled {:.4} (+-{:.4}), pdf mass {:.4} (+-{:.4}), largest weight {most:.3}",
                uniform[0], uniform[1], sampled[0], sampled[1], pdf[0], pdf[1]
            );
            // The two estimates of the same integral agree.
            let tolerance = 5.0 * (uniform[1] * uniform[1] + sampled[1] * sampled[1]).sqrt() + 1e-4;
            assert!(
                (uniform[0] - sampled[0]).abs() <= tolerance,
                "{label}: the evaluated integral {} and the sampled estimate {} disagree",
                uniform[0],
                sampled[0]
            );
            assert!(
                pdf[0] <= 1.0 + 5.0 * pdf[1] + 1e-3,
                "{label}: pdf mass {} (+-{})",
                pdf[0],
                pdf[1]
            );
            // A white Lambertian surface reflects all it receives; white
            // dielectrics, metals and a wrapped diffuse surface no more.
            if config == 1 {
                assert!((sampled[0] - 1.0).abs() <= 1e-3, "{label}: {}", sampled[0]);
            }
            if config <= 5 || config >= 8 {
                assert!(
                    sampled[0] <= 1.0 + 5.0 * sampled[1] + 1e-4,
                    "{label}: a white surface reflects {} of a uniform environment",
                    sampled[0]
                );
            }
            // The diffuse reflectance an irradiance is multiplied by is the
            // diffuse lobe's integral (its fit within 0.001).
            assert!(
                (diffuse[0] - reflectance).abs() <= 5.0 * diffuse[1] + 2e-3,
                "{label}: the diffuse lobe integrates to {} (+-{}), bsdf_diffuse_reflectance {reflectance}",
                diffuse[0],
                diffuse[1]
            );
            // White metals: every specular sample's weight is F G2 / G1.
            if (2..=5).contains(&config) {
                assert!(most <= 1.0 + 1e-3, "{label}: a specular weight of {most}");
            }
        }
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
            var stats = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
            for (var k = 0u; k < 256u; k++) {
                let r = ((id.x * 256u + k) * 8u + config) * 4u + view;
                let sample = bsdf_sample(s, wo, vec3<f32>(h(r * 8u), h(r * 8u + 1u), h(r * 8u + 2u)));
                let w = sample.weight.g;
                stats[0] += w;
                stats[1] += w * w;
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
    let source = helio_core::shader::resolve_with(
        LOBE_KERNEL,
        &[HASH_SNIPPET, SURFACE_SNIPPET, BSDF_SNIPPET],
    );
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
    let size = u64::from(THREADS * 5 * VIEWS) * 5 * 4;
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
    let values: Vec<f32> =
        bytemuck::cast_slice::<u8, f32>(&read.slice(..).get_mapped_range().expect("mapped"))
            .to_vec();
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
