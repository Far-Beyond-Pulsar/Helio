//! The denoiser against fields whose truth is known: the tests are the
//! producer, writing an irradiance signal (`helio_frame_api::denoise`) traced
//! over an analytic G-buffer (the history crate's fixture), and compare the
//! denoised irradiance at each pixel's own normal with the field there.
//! Skipped without a GPU. Readiness is a real signal (the history's length
//! read back) under a wall-clock guard, never a count of frames.

#[path = "../../helio-pass-history/tests/support/mod.rs"]
mod support;

use glam::{DVec2, DVec3};
use helio_frame_api::denoise::{self, Signal, SignalKind, TraceBlock};
use helio_frame_api::history;
use helio_frame_api::sampling::hash;
use helio_pass_denoise::{DenoiseProbe, DenoiseSettings, RadianceProbe};
use support::{Fixture, Quad, Scene, View};

const SIZE: [u32; 2] = [160, 112];
const MAX_HISTORY: f32 = 32.0;

/// A field of irradiance: luminance `a(x) + b . n`, a fixed colour.
#[derive(Clone, Copy)]
struct Field {
    a: f64,
    gradient: DVec3,
    b: DVec3,
}

/// The colour of every field (its luminance 1).
const COLOUR: [f64; 3] = [1.1, 1.0, 0.8];

fn luminance(c: [f64; 3]) -> f64 {
    0.25 * c[0] + 0.5 * c[1] + 0.25 * c[2]
}

impl Field {
    fn flat(a: f64) -> Self {
        Self {
            a,
            gradient: DVec3::ZERO,
            b: DVec3::ZERO,
        }
    }

    fn at(&self, x: DVec3, n: DVec3) -> f64 {
        self.a + self.gradient.dot(x) + self.b.dot(n)
    }
}

/// How a producer's samples scatter about the field (each a factor of it,
/// of mean 1).
#[derive(Clone, Copy, Debug)]
enum Noise {
    /// Uniform, of this relative standard deviation.
    Uniform(f64),
    /// One block of each group of `k` (2x2 for 4, 4x4 for 16), a new one
    /// each frame, carries the light of all `k`; the others none (a few
    /// rays that find a bright source among many that find nothing).
    OneIn(u32),
    /// Log-normal of this standard deviation of the logarithm, each 4x4
    /// group of blocks normalised to its mean.
    LogNormal(f64),
}

/// The hit distance a sample reports, from the hit it was traced at, the
/// frame, the block's index and the sample's factor of the field (`None`:
/// 3 m everywhere).
type HitDistance = std::sync::Arc<dyn Fn(&support::Hit, u64, u32, f64) -> f32>;

/// The producer: one sample at each block's traced pixel.
struct Producer {
    signal: Signal,
    textures: [wgpu::Texture; 2],
    views: [wgpu::TextureView; 2],
    noise: Noise,
    hit_distance: Option<HitDistance>,
}

/// Each block's factor of the field on `frame` (`Noise`). Over a group the
/// factors of `OneIn` and `LogNormal` average exactly 1 every frame, so a
/// whole image's input mean is the field's, frame by frame: what a test of
/// the denoiser's mean compares with.
fn factors(noise: Noise, traced: [u32; 2], frame: u32) -> Vec<f64> {
    let index = |bx: u32, by: u32| by * traced[0] + bx;
    let mut out = vec![1.0; (traced[0] * traced[1]) as usize];
    match noise {
        Noise::Uniform(sigma) => {
            for (i, f) in out.iter_mut().enumerate() {
                let u = random(frame, i as u32) * 2.0 - 1.0;
                *f = 1.0 + sigma * 3f64.sqrt() * u;
            }
        }
        Noise::OneIn(k) => {
            let g = if k == 4 { 2 } else { 4 };
            assert!(traced[0].is_multiple_of(g) && traced[1].is_multiple_of(g));
            for gy in 0..traced[1] / g {
                for gx in 0..traced[0] / g {
                    let pick =
                        (random(frame ^ 0x51ed_270b, gy * traced[0] + gx) * f64::from(k)) as u32;
                    for slot in 0..k {
                        let i = index(gx * g + slot % g, gy * g + slot / g);
                        out[i as usize] = if slot == pick { f64::from(k) } else { 0.0 };
                    }
                }
            }
        }
        Noise::LogNormal(sigma) => {
            assert!(traced[0].is_multiple_of(4) && traced[1].is_multiple_of(4));
            for gy in 0..traced[1] / 4 {
                for gx in 0..traced[0] / 4 {
                    let slots: Vec<u32> = (0..16)
                        .map(|s| index(gx * 4 + s % 4, gy * 4 + s / 4))
                        .collect();
                    // Box-Muller from two uniforms a block.
                    let v: Vec<f64> = slots
                        .iter()
                        .map(|&i| {
                            let u1 = random(frame.wrapping_mul(3) + 1, i).max(1e-12);
                            let u2 = random(frame.wrapping_mul(3) + 2, i);
                            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                            (sigma * z).exp()
                        })
                        .collect();
                    let mean = v.iter().sum::<f64>() / 16.0;
                    for (&i, v) in slots.iter().zip(&v) {
                        out[i as usize] = v / mean;
                    }
                }
            }
        }
    }
    out
}

/// A uniform in [0, 1) from `a` and `b`: the frame's hash of a mix of both.
fn random(a: u32, b: u32) -> f64 {
    let mix = a
        .wrapping_mul(747_796_405)
        .wrapping_add(b.wrapping_mul(2_891_336_453))
        ^ 0x9e37_79b9;
    f64::from(hash(mix)) / 4_294_967_296.0
}

impl Producer {
    fn new(gpu: &support::Gpu, signal: Signal, noise: f64) -> Self {
        Self::with_noise(gpu, signal, Noise::Uniform(noise))
    }

    fn with_noise(gpu: &support::Gpu, signal: Signal, noise: Noise) -> Self {
        let size = signal.traced_size(SIZE);
        let textures = [0, 1].map(|i| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(signal.input(i).name),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: signal.format(i),
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        });
        let views = textures
            .each_ref()
            .map(|t| t.create_view(&Default::default()));
        Self {
            signal,
            textures,
            views,
            noise,
            hit_distance: None,
        }
    }

    /// This frame's samples of `field` (by surface: `fields[i]` for hits on
    /// quad `i`'s depth band), `confidence` each.
    fn write(&self, f: &Fixture, field: impl Fn(&support::Hit) -> Field, confidence: f32) {
        let side = self.signal.block.side();
        let traced = self.signal.traced_size(SIZE);
        let mut texels = [Vec::new(), Vec::new()];
        let colour = COLOUR.map(|c| c / luminance(COLOUR));
        let factors = factors(self.noise, traced, f.frame as u32);
        for by in 0..traced[1] {
            for bx in 0..traced[0] {
                let t = denoise::traced_pixel([bx, by], f.frame as u32, side, SIZE);
                let hit = f.texels[(t[1] * SIZE[0] + t[0]) as usize].hit;
                let Some(hit) = hit else {
                    texels[0].push([0.0; 4]);
                    texels[1].push([0.0; 4]);
                    continue;
                };
                let e = field(&hit).at(hit.point, hit.normal);
                let index = by * traced[0] + bx;
                let scale = factors[index as usize];
                let hit_distance = self
                    .hit_distance
                    .as_ref()
                    .map_or(3.0, |h| h(&hit, f.frame, index, scale));
                let y = e * scale;
                let rgb = colour.map(|c| c * y);
                let co = 0.5 * (rgb[0] - rgb[2]);
                let cg = -0.25 * rgb[0] + 0.5 * rgb[1] - 0.25 * rgb[2];
                // The luminance-weighted direction whose first-order term is
                // the field's b (DENOISE_IRRADIANCE_SLOPE = 3/4).
                let d = field(&hit).b / 0.75 * scale;
                texels[0].push([y as f32, co as f32, cg as f32, hit_distance]);
                texels[1].push([d.x as f32, d.y as f32, d.z as f32, confidence]);
            }
        }
        for (texture, data) in self.textures.iter().zip(&texels) {
            support::write_half(f.gpu, texture, data);
        }
    }

    fn seeds(&self) -> [(&'static str, &wgpu::TextureView); 2] {
        [
            (self.signal.input(0).name, &self.views[0]),
            (self.signal.input(1).name, &self.views[1]),
        ]
    }
}

fn fixture(gpu: &'static support::Gpu, signal: Signal) -> Fixture {
    fixture_set(gpu, signal, DenoiseSettings::default())
}

/// [`fixture`] with `settings`, but for the history's length.
fn fixture_set(gpu: &'static support::Gpu, signal: Signal, settings: DenoiseSettings) -> Fixture {
    Fixture::new(
        gpu,
        SIZE,
        vec![signal.input(0), signal.input(1)],
        move |env| {
            history::offer(env, helio_pass_history::publisher());
            denoise::offer(env, helio_pass_denoise::denoiser());
            env.insert_setting(DenoiseSettings {
                max_history: MAX_HISTORY,
                ..settings
            });
        },
        move |build| {
            let filtered = denoise::filter(build, &signal)?;
            assert_eq!(filtered.denoiser, Some("helio"));
            assert_eq!(
                filtered.textures.map(|c| c.name),
                [0, 1].map(|i| signal.output(i).name)
            );
            Ok(())
        },
    )
}

/// Draws, produces and runs one frame.
fn frame(
    f: &mut Fixture,
    p: &Producer,
    scene: &Scene,
    view: &View,
    origin: DVec3,
    field: impl Fn(&support::Hit) -> Field,
    confidence: f32,
) {
    f.draw(scene, view, origin);
    p.write(f, field, confidence);
    f.run(&p.seeds());
}

/// The signal whose denoiser the fixture's graph holds (one a fixture),
/// from the name of its `probe` port's column.
fn signal_name(f: &Fixture) -> &'static str {
    f.graph
        .nodes()
        .into_iter()
        .flat_map(|(_, ports)| ports)
        .find(|port| port.label == "probe")
        .and_then(|port| port.column.strip_suffix("_denoise_probe"))
        .expect("the denoiser built")
}

fn pass(f: &Fixture) -> std::sync::Arc<DenoiseProbe> {
    let probe = helio_pass_denoise::probe(signal_name(f));
    f.graph.offered(probe).expect("the denoiser built")
}

fn radiance(f: &Fixture) -> std::sync::Arc<RadianceProbe> {
    let probe = helio_pass_denoise::radiance_probe(signal_name(f));
    f.graph.offered(probe).expect("the radiance denoiser built")
}

/// The history's length at each pixel.
fn lengths(f: &Fixture) -> Vec<f32> {
    let probe = pass(f);
    let (history, _) = probe.textures().expect("a frame ran");
    support::read(f.gpu, &history[2])
        .iter()
        .map(|t| probe.length(history[2].format(), *t))
        .collect()
}

/// The denoised luminance at each pixel's own normal (`None`: sky); the
/// chroma came through as the field's.
fn denoised(f: &Fixture) -> Vec<Option<f64>> {
    let (out, chroma) = denoised_and_chroma(f);
    assert!(chroma < 0.01, "chroma off by {chroma}");
    out
}

/// The denoised luminance at each pixel's own normal (`None`: sky), and
/// the worst difference of a lit pixel's chroma ratios from the field's.
fn denoised_and_chroma(f: &Fixture) -> (Vec<Option<f64>>, f64) {
    let (_, out) = pass(f).textures().expect("a frame ran");
    let a = support::read(f.gpu, &out[0]);
    let b = support::read(f.gpu, &out[1]);
    let c = COLOUR.map(|c| c / luminance(COLOUR));
    let expected = [0.5 * (c[0] - c[2]), -0.25 * c[0] + 0.5 * c[1] - 0.25 * c[2]];
    let mut worst: f64 = 0.0;
    let out = f
        .texels
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let hit = t.hit?;
            let n = hit.normal;
            let y = f64::from(a[i][0])
                + f64::from(b[i][0]) * n.x
                + f64::from(b[i][1]) * n.y
                + f64::from(b[i][2]) * n.z;
            if y > 1e-3 && a[i][3] >= 0.0 {
                for (got, want) in [a[i][1], a[i][2]].iter().zip(expected) {
                    worst = worst.max((f64::from(*got) - want).abs());
                }
            }
            Some(y.max(0.0))
        })
        .collect();
    (out, worst)
}

/// The mean denoised luminance over the pixels that see a surface.
fn image_mean(out: &[Option<f64>]) -> f64 {
    let lit: Vec<f64> = out.iter().flatten().copied().collect();
    lit.iter().sum::<f64>() / lit.len() as f64
}

/// Runs frames (`step`) until every pixel that sees a surface holds the full
/// history.
fn converge(f: &mut Fixture, mut step: impl FnMut(&mut Fixture)) {
    support::until(180, "the denoiser's history fills", || {
        step(f);
        lengths(f)
            .iter()
            .zip(hits(f))
            .all(|(l, hit)| !hit || *l >= MAX_HISTORY - 1e-3)
    });
}

/// The irradiance signals the filter's own tests run: every block, with the
/// pixels' own samples as history and with the filter's result
/// (`Signal::filtered_history`).
fn both_histories(name: &'static str) -> impl Iterator<Item = Signal> {
    [TraceBlock::One, TraceBlock::Four, TraceBlock::Sixteen]
        .into_iter()
        .flat_map(move |block| {
            let own = Signal::irradiance(name, block);
            [own, own.with_filtered_history()]
        })
}

/// A signal's case in a test's output.
fn case(signal: &Signal) -> String {
    let history = if signal.filtered_history {
        "filtered"
    } else {
        "own"
    };
    format!("{:?}, {history} history", signal.block)
}

fn wall_scene() -> Scene {
    Scene::new(vec![Quad::wall(
        DVec3::new(0.0, 0.0, -4.0),
        DVec2::new(20.0, 20.0),
    )])
}

fn front_view() -> View {
    View::looking(DVec3::new(0.0, 0.0, 0.0), DVec3::new(0.0, 0.0, -1.0))
}

fn hits(f: &Fixture) -> Vec<bool> {
    f.texels.iter().map(|t| t.hit.is_some()).collect()
}

/// A sample of standard deviation sigma (relative) a pixel a frame: the
/// running mean of at most N frames has a variance of at most sigma^2 / N
/// (equal weights up to N; the capped exponential mean after has
/// sigma^2 / (2N - 1)); the spatial stage only averages further. Bound: the
/// relative RMS error over the image is within sigma / sqrt(N), plus 15% for
/// the RMS estimated over the image's few independent regions; the mean
/// within a tenth of that (a bias).
#[test]
fn a_noisy_signal_converges_to_its_field_within_the_bound() {
    let Some(gpu) = support::gpu() else { return };
    let field = Field {
        a: 1.0,
        gradient: DVec3::new(0.05, 0.03, 0.0),
        b: DVec3::new(0.0, 0.0, 0.25),
    };
    let sigma = 0.5;
    for signal in both_histories("test_irradiance") {
        let case = case(&signal);
        let mut f = fixture(gpu, signal);
        let p = Producer::new(gpu, signal, sigma);
        let scene = wall_scene();
        let view = front_view();
        converge(&mut f, |f| {
            frame(f, &p, &scene, &view, DVec3::ZERO, |_| field, 1.0)
        });
        // As many frames again: the mean forgets the start.
        for _ in 0..MAX_HISTORY as usize {
            frame(&mut f, &p, &scene, &view, DVec3::ZERO, |_| field, 1.0);
        }
        let out = denoised(&f);
        let (mut sum, mut sum_sq, mut n) = (0.0, 0.0, 0.0);
        for (i, y) in out.iter().enumerate() {
            let (Some(y), Some(hit)) = (y, f.texels[i].hit) else {
                continue;
            };
            let truth = field.at(hit.point, hit.normal);
            let e = y / truth - 1.0;
            sum += e;
            sum_sq += e * e;
            n += 1.0;
        }
        let (mean, rms) = (sum / n, (sum_sq / n).sqrt());
        let bound = sigma / f64::from(MAX_HISTORY).sqrt() * 1.15;
        println!(
            "{case}: relative rms error {rms:.4} (single sample {sigma}, bound {bound:.4}), mean {mean:+.4}"
        );
        assert!(rms < bound, "{case}: rms {rms} against {bound}");
        assert!(mean.abs() < bound / 10.0, "{case}: mean {mean}");
    }
}

/// A normal map bends the light, not the surface: bumps of up to 20 degrees
/// leave a wall one plane, young and settled. What the filter still gives up is
/// the normal stop's (a sample taken at one bump holds a part of another's
/// hemisphere): an eighth more error than on the bare wall. With the plane
/// stop along the bumps it was a fifth.
#[test]
fn a_normal_mapped_wall_is_denoised_as_one_plane() {
    let Some(gpu) = support::gpu() else { return };
    let field = Field::flat(1.0);
    let view = front_view();
    let rms = |mapped: bool, frames: usize| {
        let signal = Signal::irradiance("test_irradiance", TraceBlock::Four);
        let mut f = fixture(gpu, signal);
        let p = Producer::new(gpu, signal, 0.5);
        let mut scene = wall_scene();
        if mapped {
            scene.bumps = Some(std::sync::Arc::new(stone));
        }
        for _ in 0..frames {
            frame(&mut f, &p, &scene, &view, DVec3::ZERO, |_| field, 1.0);
        }
        let out = denoised(&f);
        let lit: Vec<f64> = out.iter().flatten().map(|y| y - 1.0).collect();
        (lit.iter().map(|e| e * e).sum::<f64>() / lit.len() as f64).sqrt()
    };
    for frames in [2, 8, 48] {
        let flat = rms(false, frames);
        let mapped = rms(true, frames);
        println!("after {frames} frames: rms {flat:.4} flat, {mapped:.4} normal mapped");
        assert!(mapped < 1.15 * flat, "{frames}: {mapped} against {flat}");
    }
}

/// A normal map of stones a few centimetres apart, up to 20 degrees off.
fn stone(x: DVec3, n: DVec3) -> DVec3 {
    let tilt = 0.36 / 2f64.sqrt();
    n + DVec3::new((x.x * 37.0).sin(), (x.y * 41.0 + 1.0).sin(), 0.0) * tilt
}

/// A wall (1) behind a box (4) that moves by itself, then a camera that
/// moves: no pixel shows the other surface's light. Noise free, so what
/// remains is the half floats' rounding: 2% bounds a ghost of the other
/// surface at a hundredth of the difference.
#[test]
fn a_disocclusion_and_a_camera_move_do_not_ghost() {
    let Some(gpu) = support::gpu() else { return };
    for block in [TraceBlock::One, TraceBlock::Four, TraceBlock::Sixteen] {
        let signal = Signal::irradiance("test_ghost", block);
        let mut f = fixture(gpu, signal);
        let p = Producer::new(gpu, signal, 0.0);
        let wall = Quad::wall(DVec3::new(0.0, 0.0, -4.0), DVec2::new(20.0, 20.0));
        let box_at = |x: f64, moved: f64| Quad {
            moved: DVec3::new(moved, 0.0, 0.0),
            ..Quad::wall(DVec3::new(x, 0.0, -2.0), DVec2::new(0.35, 0.35))
        };
        let field = |hit: &support::Hit| Field::flat(if hit.point.z > -3.0 { 4.0 } else { 1.0 });
        let mut view = front_view();
        let still = Scene::new(vec![wall, box_at(-0.3, 0.0)]);
        converge(&mut f, |f| {
            frame(f, &p, &still, &view, DVec3::ZERO, field, 1.0)
        });
        let check = |f: &Fixture, what: &str| {
            let out = denoised(f);
            let mut worst: f64 = 0.0;
            for (i, y) in out.iter().enumerate() {
                let (Some(y), Some(hit)) = (y, f.texels[i].hit) else {
                    continue;
                };
                let truth = field(&hit).a;
                worst = worst.max((y / truth - 1.0).abs());
            }
            println!("{block:?} {what}: worst relative error {worst:.4}");
            assert!(worst < 0.02, "{block:?} {what}: {worst}");
        };
        // The box moves right by about 10 pixels a frame for three frames.
        let mut x = -0.3;
        for _ in 0..3 {
            x += 0.15;
            let moving = Scene::new(vec![wall, box_at(x, 0.15)]);
            frame(&mut f, &p, &moving, &view, DVec3::ZERO, field, 1.0);
            check(&f, "moving box");
        }
        // The camera pans and turns for four frames.
        let still = Scene::new(vec![wall, box_at(x, 0.0)]);
        for _ in 0..4 {
            view.eye += DVec3::new(0.12, 0.05, 0.0);
            view.forward = (view.forward + DVec3::new(-0.02, 0.0, 0.0)).normalize();
            frame(&mut f, &p, &still, &view, DVec3::ZERO, field, 1.0);
            check(&f, "moving camera");
        }
    }
}

/// A light that changes, said by the producer's confidence 0: the next
/// frame holds the new light alone. Without a confidence the history keeps
/// (1 - 1/N) of the old light, which the test shows it would have kept.
#[test]
fn confidence_zero_restarts_a_pixel() {
    let Some(gpu) = support::gpu() else { return };
    let cases = [
        (TraceBlock::One, true),
        (TraceBlock::Four, true),
        (TraceBlock::Sixteen, true),
        (TraceBlock::One, false),
    ];
    for (block, with_confidence) in cases {
        let mut signal = Signal::irradiance("test_confidence", block);
        if with_confidence {
            signal = signal.with_confidence();
        }
        let mut f = fixture(gpu, signal);
        let p = Producer::new(gpu, signal, 0.0);
        let scene = wall_scene();
        let view = front_view();
        converge(&mut f, |f| {
            frame(f, &p, &scene, &view, DVec3::ZERO, |_| Field::flat(1.0), 1.0)
        });
        frame(
            &mut f,
            &p,
            &scene,
            &view,
            DVec3::ZERO,
            |_| Field::flat(2.0),
            0.0,
        );
        let out = denoised(&f);
        let values: Vec<f64> = out.iter().flatten().copied().collect();
        let worst = values
            .iter()
            .map(|y| (y / 2.0 - 1.0).abs())
            .fold(0.0, f64::max);
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        println!("{block:?} confidence {with_confidence}: mean {mean:.4} after the change");
        if with_confidence {
            assert!(worst < 0.01, "{block:?}: {worst}");
            // The history restarted: one frame's weight (traced at every
            // pixel, 1; else the tents of the four nearest blocks' traced
            // pixels, each at most 1), where a kept history would hold 32.
            for (l, hit) in lengths(&f).iter().zip(hits(&f)) {
                let one = if block == TraceBlock::One {
                    (*l - 1.0).abs() < 1e-3
                } else {
                    *l <= 4.0 + 1e-3
                };
                assert!(!hit || one, "{block:?}: length {l}");
            }
        } else {
            let lagged = 1.0 + 1.0 / f64::from(MAX_HISTORY);
            assert!((mean - lagged).abs() < 0.01, "{mean} against {lagged}");
        }
    }
}

/// Light that grows by a constant share a frame, said by a confidence of
/// exactly that share: the history keeps the L frames where the lag and the
/// noise of a sample of half its mean are least together
/// (`denoise_history_kept`: `L = cbrt((sigma / 2r)^2) - 1/3`), so what the
/// pixel shows stays the running mean's fixed share of the light,
/// `q = alpha / (1 - (1 - alpha) / g)` for a growth `g` a frame and
/// `alpha = 1 / (L + 1)`. A length that only scales with the confidence
/// settles at `1 / r` frames and shows about half of it at every rate, which
/// the test shows is far off.
#[test]
fn light_that_keeps_changing_is_followed() {
    let Some(gpu) = support::gpu() else { return };
    let signal = Signal::irradiance("test_follow", TraceBlock::One).with_confidence();
    // Dim enough that the fastest growth stays in a half float to the end.
    const START: f64 = 0.005;
    for growth in [1.02f64, 1.08, 1.25] {
        let mut f = fixture(gpu, signal);
        let p = Producer::new(gpu, signal, 0.0);
        let (scene, view) = (wall_scene(), front_view());
        converge(&mut f, |f| {
            frame(
                f,
                &p,
                &scene,
                &view,
                DVec3::ZERO,
                |_| Field::flat(START),
                1.0,
            )
        });
        let change = 1.0 - 1.0 / growth;
        // Past the longest history twice over: the length has settled.
        let mut light = START;
        for _ in 0..2 * MAX_HISTORY as u32 {
            light *= growth;
            let field = Field::flat(light);
            let confidence = 1.0 - change;
            frame(
                &mut f,
                &p,
                &scene,
                &view,
                DVec3::ZERO,
                |_| field,
                confidence as f32,
            );
        }
        let shown: Vec<f64> = denoised(&f).iter().flatten().map(|y| y / light).collect();
        let shown = shown.iter().sum::<f64>() / shown.len() as f64;
        let of = |kept: f64| {
            let alpha = 1.0 / (kept + 1.0);
            alpha / (1.0 - (1.0 - alpha) / growth)
        };
        let expected = of((0.25 / change).powi(2).cbrt() - 1.0 / 3.0);
        let scaled = of((1.0 / change - 1.0).min(f64::from(MAX_HISTORY) - 1.0));
        println!("{growth} a frame: {shown:.4} of the light shown, {expected:.4} expected; {scaled:.4} by scaling alone");
        assert!((shown - expected).abs() < 0.01);
        assert!(expected - scaled > 0.1);
    }
}

/// Light whose producer says by how much it changed (`Signal::with_change`) is
/// shown as it is, whatever it does: the history is moved to this frame's
/// light before the frame joins it, so a mean over any length has no lag. The
/// length is still the law's for the change's share (what the producer's word
/// misses is unknown), and light that stays keeps its whole history.
#[test]
fn light_whose_change_is_said_is_shown_at_once() {
    let Some(gpu) = support::gpu() else { return };
    let signal = Signal::irradiance("test_change", TraceBlock::One).with_change();
    let mut f = fixture(gpu, signal);
    let p = Producer::new(gpu, signal, 0.0);
    let (scene, view) = (wall_scene(), front_view());
    let mut light = 1.0f64;
    converge(&mut f, |f| {
        frame(f, &p, &scene, &view, DVec3::ZERO, |_| Field::flat(1.0), 0.0)
    });
    let settled = lengths(&f);
    assert!(settled.iter().any(|&l| l == MAX_HISTORY));
    // Growing, fading, a jump up, a jump down, then light coming out of none.
    let steps = [1.02, 1.08, 0.97, 0.9, 1.0, 5.0, 0.2, 1.0, 0.0];
    for (i, factor) in steps.into_iter().enumerate() {
        let was = light;
        light *= factor;
        if light == 0.0 {
            // A half float has no smaller step to divide by: compared below.
            light = 1e-3;
        }
        let field = Field::flat(light);
        let change = (light - was) as f32;
        frame(&mut f, &p, &scene, &view, DVec3::ZERO, |_| field, change);
        let worst = denoised(&f)
            .iter()
            .flatten()
            .map(|y| (y / light - 1.0).abs())
            .fold(0.0, f64::max);
        println!("step {i}: {was:.4} to {light:.4}, off by {worst:.4} at worst");
        // Two half floats' rounding, against the change's size.
        assert!(worst < 0.005 * (was / light).max(1.0), "step {i}: {worst}");
        let share = (1.0 - was.min(light) / was.max(light)) as f32;
        let longest = lengths(&f).into_iter().fold(0.0, f32::max);
        if share > 0.0 {
            let kept = (0.25 / share).powi(2).cbrt() - 1.0 / 3.0;
            assert!(
                longest <= kept.max(0.0) + 1.05,
                "step {i}: length {longest}, {kept} kept"
            );
        }
    }
}

/// A producer that pauses for a frame leaves a history the frame's guides no
/// longer lead to: the signal starts over with what it brings, and holds
/// nothing of the light before the pause.
#[test]
fn a_history_older_than_the_view_s_last_frame_is_not_read() {
    let Some(gpu) = support::gpu() else { return };
    let signal = Signal::irradiance("test_pause", TraceBlock::One);
    let mut f = fixture(gpu, signal);
    let p = Producer::new(gpu, signal, 0.0);
    let (scene, view) = (wall_scene(), front_view());
    converge(&mut f, |f| {
        frame(f, &p, &scene, &view, DVec3::ZERO, |_| Field::flat(1.0), 1.0)
    });
    f.draw(&scene, &view, DVec3::ZERO);
    f.run(&[]);
    frame(
        &mut f,
        &p,
        &scene,
        &view,
        DVec3::ZERO,
        |_| Field::flat(2.0),
        1.0,
    );
    for ((length, light), hit) in lengths(&f).iter().zip(denoised(&f)).zip(hits(&f)) {
        if hit {
            assert!((length - 1.0).abs() < 1e-3, "length {length}");
            let light = light.unwrap();
            assert!(
                (light / 2.0 - 1.0).abs() < 0.01,
                "{light} of the new light's 2"
            );
        }
    }
}

/// A signal traced at a quarter and a sixteenth of the pixels over a
/// bumpy surface: every pixel takes the light by its own normal. The field
/// is a + b . n with a constant: what remains is the half floats' rounding
/// in the input, the history and three spatial iterations (2^-11 each:
/// 0.5% with margin). Reading each pixel at its traced neighbour's normal
/// instead would err by b . (n - n0), which the test shows is far above it.
#[test]
fn quarter_and_sixteenth_signals_resolve_to_internal_resolution() {
    let Some(gpu) = support::gpu() else { return };
    let field = Field {
        a: 1.0,
        gradient: DVec3::ZERO,
        b: DVec3::new(0.3, 0.2, 0.4),
    };
    for block in [TraceBlock::One, TraceBlock::Four, TraceBlock::Sixteen] {
        let signal = Signal::irradiance("test_resolve", block);
        let mut f = fixture(gpu, signal);
        let p = Producer::new(gpu, signal, 0.0);
        let mut scene = wall_scene();
        scene.bumps = Some(std::sync::Arc::new(|x: DVec3, n: DVec3| {
            n + DVec3::new(0.35 * (x.x * 9.0).sin(), 0.35 * (x.y * 7.0).cos(), 0.0)
        }));
        let view = front_view();
        converge(&mut f, |f| {
            frame(f, &p, &scene, &view, DVec3::ZERO, |_| field, 1.0)
        });
        let out = denoised(&f);
        let (mut worst, mut spread): (f64, f64) = (0.0, 0.0);
        for (i, y) in out.iter().enumerate() {
            let (Some(y), Some(hit)) = (y, f.texels[i].hit) else {
                continue;
            };
            let truth = field.at(hit.point, hit.normal);
            worst = worst.max((y / truth - 1.0).abs());
            // The light at the flat normal, what a block's one value gives.
            spread = spread.max((field.at(hit.point, DVec3::Z) / truth - 1.0).abs());
        }
        println!("{block:?}: worst relative error {worst:.4}; one value a block would err by {spread:.3}");
        assert!(spread > 0.05);
        assert!(worst < 0.005, "{block:?}: {worst}");
    }
}

/// Two runs of the same noisy signal, one moving the frame's origin by
/// whole cells mid-run with the camera still: their outputs differ only by
/// the f32 rounding of the reprojection (a millionth of a pixel), which can
/// flip a stochastic rounding of a stored half float by one step (2^-11):
/// once in the history (the running mean keeps no more than it) and once in
/// each of the spatial stage's four iterations. Bound: five steps at any
/// pixel, and no bias (the mean difference within one step).
#[test]
fn a_frame_origin_change_mid_run_changes_nothing() {
    let Some(gpu) = support::gpu() else { return };
    let field = Field {
        a: 1.0,
        gradient: DVec3::new(0.05, 0.0, 0.0),
        b: DVec3::new(0.1, 0.0, 0.2),
    };
    let far = DVec3::new(6_371_000.0, 0.0, 0.0);
    let scene = Scene::new(vec![Quad::wall(
        far + DVec3::new(0.0, 0.0, -4.0),
        DVec2::new(20.0, 20.0),
    )]);
    let view = View::looking(far, DVec3::new(0.0, 0.0, -1.0));
    for block in [TraceBlock::One, TraceBlock::Four, TraceBlock::Sixteen] {
        let signal = Signal::irradiance("test_origin", block);
        let mut outputs = Vec::new();
        for jump in [false, true] {
            let mut f = fixture(gpu, signal);
            let p = Producer::new(gpu, signal, 0.5);
            let origin = DVec3::new(6_370_816.0, 0.0, 0.0);
            let field = |_: &support::Hit| Field {
                gradient: field.gradient,
                // The field in the world, not the frame.
                a: field.a - field.gradient.dot(far),
                ..field
            };
            for i in 0..40 {
                let moved = jump && i >= 20;
                let origin = origin
                    + if moved {
                        DVec3::new(1024.0, 0.0, -2048.0)
                    } else {
                        DVec3::ZERO
                    };
                frame(&mut f, &p, &scene, &view, origin, |h| field(h), 1.0);
            }
            outputs.push(denoised(&f));
        }
        let (mut worst, mut sum, mut n): (f64, f64, f64) = (0.0, 0.0, 0.0);
        for (a, b) in outputs[0].iter().zip(&outputs[1]) {
            if let (Some(a), Some(b)) = (a, b) {
                let d = (b - a) / a.max(1e-3);
                worst = worst.max(d.abs());
                sum += d;
                n += 1.0;
            }
        }
        let step = 2f64.powi(-11);
        println!(
            "{block:?} origin change: worst relative difference {worst:.6}, mean {:+.6}",
            sum / n
        );
        assert!(worst <= 5.0 * step, "{worst}");
        assert!((sum / n).abs() <= step, "{}", sum / n);
    }
}

/// The noise kinds of the mean tests: one block in 4 and in 16 carrying all
/// the light (relative deviations 1.7 and 3.9), log-normal of log-deviation
/// 0.75 and 1.5.
const HEAVY_TAILED: [Noise; 4] = [
    Noise::OneIn(4),
    Noise::OneIn(16),
    Noise::LogNormal(0.75),
    Noise::LogNormal(1.5),
];

/// Heavy-tailed positive signals over a uniformly lit wall, whose input's
/// image mean is the field's every frame (`factors`): once the history has
/// settled, the denoiser's output keeps that mean, its luminance within 2%
/// (a 32-frame mean of the image mean: the output's own noise in it is under
/// a tenth of that), and its colour (chroma within 0.01, as every test
/// asks). Once more with each sample's hit distance going with its light
/// (the bright ones short). A weight that falls with a sample's own
/// estimated variance or its own ray's length, or a chroma averaged
/// without its luminance, fails here.
#[test]
fn a_heavy_tailed_signal_keeps_its_mean() {
    let Some(gpu) = support::gpu() else { return };
    let scene = wall_scene();
    let view = front_view();
    let mut failures = Vec::new();
    let cases = HEAVY_TAILED
        .map(|noise| (noise, false))
        .into_iter()
        .chain([(Noise::OneIn(16), true)]);
    for (noise, short_bright) in cases {
        for signal in both_histories("test_mean") {
            let block = case(&signal);
            let mut f = fixture(gpu, signal);
            let mut p = Producer::with_noise(gpu, signal, noise);
            if short_bright {
                // A sample's ray length going with its light: the bright
                // ones met a source 5 cm away, the others nothing within
                // 5 m (a gather's rays beside a lamp).
                p.hit_distance = Some(std::sync::Arc::new(
                    |_: &support::Hit, _, _, factor: f64| {
                        if factor > 1.0 {
                            0.05
                        } else {
                            5.0
                        }
                    },
                ));
            }
            let noise = format!(
                "{noise:?}{}",
                if short_bright {
                    " (bright rays short)"
                } else {
                    ""
                }
            );
            let field = |_: &support::Hit| Field::flat(1.0);
            converge(&mut f, |f| {
                frame(f, &p, &scene, &view, DVec3::ZERO, field, 1.0)
            });
            for _ in 0..MAX_HISTORY as usize {
                frame(&mut f, &p, &scene, &view, DVec3::ZERO, field, 1.0);
            }
            let (mut sum, mut chroma): (f64, f64) = (0.0, 0.0);
            let frames = 32;
            for _ in 0..frames {
                frame(&mut f, &p, &scene, &view, DVec3::ZERO, field, 1.0);
                let (out, c) = denoised_and_chroma(&f);
                sum += image_mean(&out) / f64::from(frames);
                chroma = chroma.max(c);
            }
            println!(
                "{noise} {block}: output mean over input mean {sum:.4}, chroma off by {chroma:.4}"
            );
            if (sum - 1.0).abs() >= 0.02 || chroma >= 0.01 {
                failures.push(format!("{noise} {block}: {sum:.4} (chroma {chroma:.4})"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// The output reports the samples' worth behind each estimate (output 0's
/// w), what a reader leans its prior on where it is short of
/// `denoise::SETTLED_SAMPLES`: on the plain wall with a full history every
/// pixel rests on at least that many; on the first frame after the wall
/// jumps from 4 to 6 m (its history rejected everywhere) the worth is what
/// this frame's samples and the spatial stage's widening give, less than
/// the settled worth.
#[test]
fn the_output_reports_the_samples_it_rests_on() {
    let Some(gpu) = support::gpu() else { return };
    let near = wall_scene();
    let far = Scene::new(vec![Quad::wall(
        DVec3::new(0.0, 0.0, -6.0),
        DVec2::new(30.0, 30.0),
    )]);
    let view = front_view();
    let field = |_: &support::Hit| Field::flat(1.0);
    for block in [TraceBlock::One, TraceBlock::Four, TraceBlock::Sixteen] {
        let signal = Signal::irradiance("test_samples", block);
        let mut f = fixture(gpu, signal);
        let p = Producer::new(gpu, signal, 0.5);
        converge(&mut f, |f| {
            frame(f, &p, &near, &view, DVec3::ZERO, field, 1.0)
        });
        let worth = |f: &Fixture| -> Vec<f32> {
            let (_, out) = pass(f).textures().expect("a frame ran");
            support::read(f.gpu, &out[0])
                .iter()
                .zip(hits(f))
                .filter(|(_, hit)| *hit)
                .map(|(t, _)| t[3])
                .collect()
        };
        let settled = worth(&f);
        frame(&mut f, &p, &far, &view, DVec3::ZERO, field, 1.0);
        // Pixels with light (a pixel none of whose samples hold its
        // surface yet reports none: below 0).
        let young: Vec<f32> = worth(&f).into_iter().filter(|w| *w >= 0.0).collect();
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let least = |v: &[f32]| v.iter().copied().fold(f32::MAX, f32::min);
        println!(
            "{block:?}: settled worth mean {:.2} least {:.2}; after the jump mean {:.2} least {:.2}",
            mean(&settled),
            least(&settled),
            mean(&young),
            least(&young)
        );
        assert!(
            least(&settled) >= denoise::SETTLED_SAMPLES - 1e-2,
            "{block:?}: a settled pixel rests on {}",
            least(&settled)
        );
        assert!(mean(&young) < mean(&settled), "{block:?}");
    }
}

/// The top of a ledge thinner than a pixel, aslant across a wall: the jitter
/// takes it in and out of the image, so few of a frame's samples lie on it.
/// The light found on the wall right beside them makes up what its pixels
/// lack: all but a few (whose nearest records lie off the wall) rest on half a
/// settled estimate's samples at least (the wall's normal is square to
/// theirs, so its samples hold half their hemisphere), not on their reader's
/// prior.
#[test]
fn a_surface_thinner_than_a_pixel_takes_the_light_beside_it() {
    let Some(gpu) = support::gpu() else { return };
    let ledge = 1;
    let scene = Scene::new(vec![
        Quad::wall(DVec3::new(0.0, 0.0, -4.0), DVec2::new(30.0, 30.0)),
        Quad::ground(DVec3::new(0.0, 0.0, -3.98), DVec2::new(20.0, 0.02)),
    ]);
    let jittered = |frame: u32| {
        let at = |k: u32| random(frame, k) - 0.5;
        let mut view = View::looking(DVec3::new(0.0, 2.0, 0.0), DVec3::new(0.0, -0.5, -1.0))
            .with_jitter(DVec2::new(at(0), at(1)));
        view.up = DVec3::new(0.3, 1.0, 0.0).normalize();
        view
    };
    for block in [TraceBlock::Four, TraceBlock::Sixteen] {
        let signal = Signal::irradiance("test_ledge", block);
        let mut f = fixture(gpu, signal);
        let p = Producer::new(gpu, signal, 0.5);
        let mut worths = Vec::new();
        let mut off = 0.0f64;
        for n in 0..60 {
            frame(
                &mut f,
                &p,
                &scene,
                &jittered(n),
                DVec3::ZERO,
                |_| Field::flat(1.0),
                1.0,
            );
            if n < 40 {
                continue;
            }
            let (_, out) = pass(&f).textures().expect("a frame ran");
            let worth = support::read(f.gpu, &out[0]);
            for (i, y) in denoised(&f).iter().enumerate() {
                if f.texels[i].hit.is_some_and(|h| h.quad == ledge) {
                    worths.push(worth[i][3]);
                    off = off.max((y.unwrap() - 1.0).abs());
                }
            }
        }
        worths.sort_by(f32::total_cmp);
        let seen = worths.len();
        assert!(seen > 500, "{block:?}: only {seen} pixels of the ledge");
        let most = worths[seen / 20];
        println!("{block:?}: {seen} pixels, 95% rest on {most} samples, off by {off}");
        assert!(
            most >= 0.5 * denoise::SETTLED_SAMPLES,
            "{block:?}: a pixel of the ledge in twenty rests on {most} samples"
        );
        assert!(off < 0.5, "{block:?}: off by {off}");
    }
}

/// The same signals in the first frames after a disocclusion: the wall
/// jumps between 4 and 6 m every 12 frames, so its history is rejected
/// everywhere (checked: no pixel keeps more than one frame's weight) and
/// the output rests on one to four frames of samples, filtered wide. 32
/// jumps a case; the output's image mean on each of the four frames after
/// a jump, averaged over the jumps, within 3% of the input's: a frame's
/// stratified samples have the field's mean exactly, and what the filter's
/// renormalisation at the image's edges and its residual noise leave in an
/// image mean of one to four frames' samples is under that.
#[test]
fn a_heavy_tailed_signal_keeps_its_mean_after_a_disocclusion() {
    let Some(gpu) = support::gpu() else { return };
    let near = wall_scene();
    let far = Scene::new(vec![Quad::wall(
        DVec3::new(0.0, 0.0, -6.0),
        DVec2::new(30.0, 30.0),
    )]);
    let view = front_view();
    let field = |_: &support::Hit| Field::flat(1.0);
    let mut failures = Vec::new();
    for noise in [Noise::OneIn(16), Noise::LogNormal(1.5)] {
        for block in [TraceBlock::One, TraceBlock::Four, TraceBlock::Sixteen] {
            let signal = Signal::irradiance("test_mean_short", block);
            let mut f = fixture(gpu, signal);
            let p = Producer::with_noise(gpu, signal, noise);
            converge(&mut f, |f| {
                frame(f, &p, &near, &view, DVec3::ZERO, field, 1.0)
            });
            let jumps = 32;
            let mut ratios = vec![Vec::new(); 4];
            for jump in 0..jumps {
                let scene = if jump % 2 == 0 { &far } else { &near };
                for (k, ratio) in ratios.iter_mut().enumerate() {
                    frame(&mut f, &p, scene, &view, DVec3::ZERO, field, 1.0);
                    if k == 0 {
                        let kept = lengths(&f)
                            .iter()
                            .zip(hits(&f))
                            .filter(|(_, hit)| *hit)
                            .map(|(l, _)| *l)
                            .fold(0.0f32, f32::max);
                        assert!(kept <= 4.0 + 1e-3, "{block:?}: history kept ({kept})");
                    }
                    ratio.push(image_mean(&denoised_and_chroma(&f).0));
                }
                for _ in 0..8 {
                    frame(&mut f, &p, scene, &view, DVec3::ZERO, field, 1.0);
                }
            }
            for (k, r) in ratios.iter().enumerate() {
                let mean = r.iter().sum::<f64>() / r.len() as f64;
                let sd = (r.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (r.len() - 1) as f64)
                    .sqrt();
                println!("{noise:?} {block:?}: frame {} after the jump, output over input {mean:.4} (jumps' sd {sd:.4})", k + 1);
                if (mean - 1.0).abs() >= 0.03 {
                    failures.push(format!("{noise:?} {block:?} frame {}: {mean:.4}", k + 1));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// An occluder's foot: a wall 1 m tall and 2 cm thick standing on a floor,
/// seen from right above it, so the floor either side of it lies two or
/// three pixels apart in the image (the wall's top between them), on the
/// same plane with the same normal: the geometry weight cannot tell them
/// apart. The floor before the wall is lit (1), behind it dark (0.2), the
/// wall 0.5; 50% noise a sample. The producer reports each sample's hit
/// distance as a gather does: one cosine-distributed ray traced into the
/// scene, no nearer than a block's footprint. Measured on the denoiser's
/// own output over 256 frames, so a level common to a side does not count:
/// the light carried behind (the floor within 10 cm behind the wall, the
/// reach of a block's footprint and its filter there, against the floor
/// more than 60 cm behind, as a share of the two far floors' difference)
/// and the dark carried before it, each under 2% (a ghost at a fiftieth of
/// the difference, as the disocclusion test bounds one; the bands' own
/// noise is under a third of that), and the far floors' noise
/// reduced as on the plain wall (relative RMS within sigma / sqrt(N), plus
/// 15%).
#[test]
fn light_is_not_carried_past_an_occluder_s_foot() {
    let Some(gpu) = support::gpu() else { return };
    let (wall_z, height, half_thickness) = (-3.0, 1.0, 0.01);
    let scene = Scene::new(vec![
        Quad::ground(DVec3::new(0.0, 0.0, -10.0), DVec2::new(30.0, 30.0)),
        // Its top, and its two faces (seen edge-on from the eye above it).
        Quad::ground(
            DVec3::new(0.0, height, wall_z),
            DVec2::new(30.0, half_thickness),
        ),
        Quad::wall(
            DVec3::new(0.0, 0.5 * height, wall_z + half_thickness),
            DVec2::new(30.0, 0.5 * height),
        ),
        Quad::wall(
            DVec3::new(0.0, 0.5 * height, wall_z - half_thickness),
            DVec2::new(30.0, 0.5 * height),
        ),
    ]);
    let view = View::looking(DVec3::new(0.0, 2.5, wall_z), DVec3::new(0.0, -1.0, -0.15));
    let (lit, dark, wall) = (1.0, 0.2, 0.5);
    let field = move |hit: &support::Hit| {
        Field::flat(if hit.quad != 0 {
            wall
        } else if hit.point.z > wall_z {
            lit
        } else {
            dark
        })
    };
    let sigma = 0.5;
    let mut failures = Vec::new();
    for signal in both_histories("test_foot") {
        let case = case(&signal);
        let mut f = fixture(gpu, signal);
        let mut p = Producer::new(gpu, signal, sigma);
        // A block's footprint at the hit: its side in pixels at the view's
        // pixel width a metre of depth.
        let traced_scene = scene.clone();
        let side = f64::from(signal.block.side());
        let pixel = 2.0 * (view.fov * 0.5).tan() / f64::from(SIZE[1]);
        let (eye, forward) = (view.eye, view.forward);
        p.hit_distance = Some(std::sync::Arc::new(
            move |hit: &support::Hit, frame: u64, index: u32, _: f64| {
                let n = hit.normal;
                let t = if n.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
                let u = n.cross(t).normalize();
                let v = n.cross(u);
                let r1 = random(frame as u32 ^ 0x2545_f491, index);
                let r2 = random(frame as u32 ^ 0x9e37_79b9, index);
                let (r, phi) = (r1.sqrt(), std::f64::consts::TAU * r2);
                let dir = u * (r * phi.cos()) + v * (r * phi.sin()) + n * (1.0 - r1).sqrt();
                let origin = hit.point + n * 1e-6;
                let footprint = side * pixel * (hit.point - eye).dot(forward);
                let t = traced_scene
                    .cast(origin, dir.normalize())
                    .map_or(1e9, |h| (h.point - origin).length());
                t.max(footprint) as f32
            },
        ));
        converge(&mut f, |f| {
            frame(f, &p, &scene, &view, DVec3::ZERO, field, 1.0)
        });
        for _ in 0..MAX_HISTORY as usize {
            frame(&mut f, &p, &scene, &view, DVec3::ZERO, field, 1.0);
        }
        // Sums and counts: behind near, behind far, before near, before
        // far; the far floors' squared relative error.
        let mut bands = [(0.0, 0.0); 4];
        let (mut sum_sq, mut n) = (0.0, 0.0);
        for _ in 0..256 {
            frame(&mut f, &p, &scene, &view, DVec3::ZERO, field, 1.0);
            let out = denoised(&f);
            for (y, t) in out.iter().zip(&f.texels) {
                let (Some(y), Some(hit)) = (y, t.hit) else {
                    continue;
                };
                if hit.quad != 0 {
                    continue;
                }
                let d = hit.point.z - wall_z;
                let band = match d {
                    d if d < 0.0 && d > -0.1 => 0,
                    d if d < -0.6 => 1,
                    d if d > 0.0 && d < 0.1 => 2,
                    d if d > 0.6 => 3,
                    _ => continue,
                };
                bands[band].0 += y;
                bands[band].1 += 1.0;
                if band == 1 || band == 3 {
                    let truth = if band == 1 { dark } else { lit };
                    sum_sq += (y / truth - 1.0).powi(2);
                    n += 1.0;
                }
            }
        }
        let mean = bands.map(|(s, n)| s / n);
        let difference = mean[3] - mean[1];
        let carried = (mean[0] - mean[1]) / difference;
        let darkened = (mean[3] - mean[2]) / difference;
        let rms = (sum_sq / n).sqrt();
        let bound = sigma / f64::from(MAX_HISTORY).sqrt() * 1.15;
        println!(
            "{case}: carried behind the wall {carried:+.4}, dark carried before it {darkened:+.4} (far floors {:.4} / {:.4}; pixel-frames {:?}), far floors' relative rms {rms:.4} (bound {bound:.4})",
            mean[1],
            mean[3],
            bands.map(|b| b.1)
        );
        if carried.abs() >= 0.02 || darkened.abs() >= 0.02 || rms >= bound {
            failures.push(format!("{case}: {carried:+.4} {darkened:+.4} rms {rms:.4}"));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// The first pixel column of the wall's unlit half in the edge tests: the
/// light ends at the wall's middle, an edge no guide shows.
const EDGE: usize = SIZE[0] as usize / 2;

/// The most luminance in the columns from `EDGE + reach` on, and the least
/// in the columns as far on the lit side.
fn beyond_edge(columns: impl Iterator<Item = (usize, f64)>, reach: usize) -> (f64, f64) {
    columns.fold((0.0, f64::MAX), |(dark, lit), (x, y)| {
        if x >= EDGE + reach {
            (dark.max(y), lit)
        } else if x + reach < EDGE {
            (dark, lit.min(y))
        } else {
            (dark, lit)
        }
    })
}

/// A wall lit on its left half (a lamp's cutoff: same plane, same normal,
/// same hit distance either side). A settled output reaches a sample through
/// the pixel's tent (under a block), two spatial steps of a block and the
/// record's tent (under a block), under four blocks in all, and the history
/// adds nothing: from four blocks past the edge the wall is black after
/// eight histories. (Fed back into the history, the spatial stage carried
/// light another three blocks a frame.)
#[test]
fn light_does_not_creep_past_its_own_edge() {
    let Some(gpu) = support::gpu() else { return };
    let field = |hit: &support::Hit| Field::flat(if hit.point.x < 0.0 { 1.0 } else { 0.0 });
    let (scene, view) = (wall_scene(), front_view());
    for block in [TraceBlock::One, TraceBlock::Four, TraceBlock::Sixteen] {
        let signal = Signal::irradiance("test_edge", block);
        let mut f = fixture(gpu, signal);
        let p = Producer::new(gpu, signal, 0.0);
        converge(&mut f, |f| {
            frame(f, &p, &scene, &view, DVec3::ZERO, field, 1.0)
        });
        for _ in 0..7 * MAX_HISTORY as usize {
            frame(&mut f, &p, &scene, &view, DVec3::ZERO, field, 1.0);
        }
        let out = denoised(&f);
        let columns = out
            .iter()
            .enumerate()
            .filter_map(|(i, y)| Some((i % SIZE[0] as usize, (*y)?)));
        let (dark, lit) = beyond_edge(columns, 4 * block.side() as usize);
        println!("{block:?}: most light past the edge {dark:.6}, least before it {lit:.4}");
        assert!(dark < 1e-6, "{block:?}: {dark} past the light's edge");
        assert!((lit - 1.0).abs() < 2e-3, "{block:?}: {lit} before the edge");
    }
}

/// A wall with a tenth of the light on its right half, traced at rare bright
/// samples (one in 16 brings all of it), its history the filter's result
/// (`Signal::filtered_history`), whose reach adds up over the history. The
/// light's edge stops it: from four blocks past the edge, where a settled
/// output's own reach ends, the wall is within a quarter of its own light after
/// eight histories, and the lit side keeps its light. (By the surface alone it
/// was 2.3 times its own light there, traced at every pixel.) The noise is still the filter's: away
/// from the edge under half of what a signal that keeps its own samples has.
#[test]
fn light_fed_back_stops_at_its_own_edge() {
    let Some(gpu) = support::gpu() else { return };
    let field = |hit: &support::Hit| Field::flat(if hit.point.x < 0.0 { 1.0 } else { 0.1 });
    let (scene, view) = (wall_scene(), front_view());
    for block in [TraceBlock::One, TraceBlock::Four, TraceBlock::Sixteen] {
        let own = Signal::irradiance("test_edge_fed_back", block);
        let [(near, lit, noise), (_, _, own_noise)] = [own.with_filtered_history(), own].map(|signal| {
            let mut f = fixture(gpu, signal);
            let p = Producer::with_noise(gpu, signal, Noise::OneIn(16));
            for _ in 0..8 * MAX_HISTORY as usize {
                frame(&mut f, &p, &scene, &view, DVec3::ZERO, field, 1.0);
            }
            let side = block.side() as usize;
            let middle = SIZE[0] as usize / 2;
            let mean = |out: &[Option<f64>], columns: std::ops::Range<usize>| {
                let v: Vec<f64> = (0..out.len())
                    .filter(|i| columns.contains(&(i % SIZE[0] as usize)))
                    .filter_map(|i| out[i])
                    .collect();
                let m = v.iter().sum::<f64>() / v.len() as f64;
                let s = v.iter().map(|y| (y - m).powi(2)).sum::<f64>() / v.len() as f64;
                (m, s.sqrt() / m)
            };
            let (mut near, mut lit, mut noise) = (0.0, 0.0, 0.0);
            let frames = 32;
            for _ in 0..frames {
                frame(&mut f, &p, &scene, &view, DVec3::ZERO, field, 1.0);
                let out = denoised(&f);
                near += mean(&out, middle + 4 * side..middle + 6 * side).0 / 0.1 / f64::from(frames);
                lit += mean(&out, middle - 6 * side..middle - 4 * side).0 / f64::from(frames);
                noise += mean(&out, 0..middle - 8 * side).1 / f64::from(frames);
            }
            println!("{}: {near:.3} of its own light past the edge, {lit:.3} before it, noise {noise:.4}", case(&signal));
            (near, lit, noise)
        });
        assert!(
            (near - 1.0).abs() < 0.25,
            "{block:?}: {near} of its light past the edge"
        );
        assert!(
            (lit - 1.0).abs() < 0.05,
            "{block:?}: {lit} of its light before the edge"
        );
        assert!(
            noise < 0.5 * own_noise,
            "{block:?}: noise {noise}, {own_noise} without the filter's history"
        );
    }
}

/// The visibility of [`the_stages_cost_at_1080p`] that is even but for an edge.
const COST_SHADOW: &str = "test_cost_shadow";

/// The stages' GPU cost at 1920x1080 internal, pipelined (two frames in
/// flight, as a renderer runs), from the graph's GPU timings: the history's
/// pixels pass and each denoiser stage, medians over 200 frames after 100.
/// A measurement, not a check: run on demand
/// (`--ignored --nocapture the_stages_cost`).
#[test]
#[ignore = "a measurement at 1920x1080, run on demand"]
fn the_stages_cost_at_1080p() {
    let Some(gpu) = support::gpu() else { return };
    let size = [1920u32, 1080];
    let irradiance = |block| Signal::irradiance("test_cost", block);
    let visibility = |block| Signal::visibility("test_cost_vis", block, 0.0047);
    let shadow = |block| Signal::visibility(COST_SHADOW, block, 0.0047);
    for signal in [
        irradiance(TraceBlock::One),
        irradiance(TraceBlock::Four),
        irradiance(TraceBlock::Sixteen).with_filtered_history(),
        visibility(TraceBlock::One),
        visibility(TraceBlock::Four),
        shadow(TraceBlock::One),
        shadow(TraceBlock::Four),
        Signal::radiance_lobe("test_cost_lobe", TraceBlock::One).with_confidence(),
        Signal::radiance("test_cost_rays", TraceBlock::One),
        Signal::radiance("test_cost_rays", TraceBlock::Four),
    ] {
        let light = signal.angular_radius().is_some();
        let mut f = Fixture::new(
            gpu,
            size,
            vec![signal.input(0), signal.input(1)],
            |env| {
                history::offer(env, helio_pass_history::publisher());
                denoise::offer(env, helio_pass_denoise::denoiser());
            },
            move |build| denoise::filter(build, &signal).map(|_| ()),
        );
        // A lobe wider than its pixel, so a radiance's spatial stage works.
        f.roughness = 0.4;
        // Ground and a wall with a box: disocclusion at its edges, every
        // pixel a surface.
        let scene = Scene::new(vec![
            Quad::ground(DVec3::new(0.0, -1.0, -10.0), DVec2::new(100.0, 100.0)),
            Quad::wall(DVec3::new(0.0, 0.0, -30.0), DVec2::new(100.0, 40.0)),
            Quad::wall(DVec3::new(0.5, 0.0, -4.0), DVec2::new(0.5, 0.5)),
        ]);
        let view = View::looking(DVec3::new(0.0, 0.5, 0.0), DVec3::new(0.0, -0.1, -1.0));
        f.draw(&scene, &view, DVec3::ZERO);
        let traced = signal.traced_size(size);
        let texels = (traced[0] * traced[1]) as usize;
        let textures = [0, 1].map(|i| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: traced[0],
                    height: traced[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: signal.format(i),
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        });
        // A noisy signal, a new draw of its noise each frame (four, cycled):
        // the stages see a pixel's variance, as under a real producer. Of a
        // visibility, the most work: every pixel in a penumbra; and a frame's
        // usual: lit and shadowed halves, an eighth of the image between them
        // in the penumbra.
        let half_lit = signal.name == COST_SHADOW;
        let draws: Vec<Vec<u16>> = (0..4u32)
            .map(|k| {
                (0..texels)
                    .flat_map(|i| {
                        let noise = random(i as u32, k) as f32;
                        if light {
                            let across = (i as u32 % traced[0]) as f32 / traced[0] as f32;
                            let share = if half_lit {
                                (4.5 - 8.0 * across).clamp(0.0, 1.0)
                            } else {
                                0.5
                            };
                            let open = f32::from(noise < share);
                            [open, open, open, 5.0]
                        } else {
                            [0.5 + noise, 0.05, 0.02, 2.0]
                        }
                    })
                    .map(support::f32_to_f16)
                    .collect()
            })
            .collect();
        // An irradiance's first band; a radiance's direction, off the ground
        // away from the eye.
        let s1 = if matches!(signal.kind, SignalKind::Radiance(_)) {
            [0.0f32, 0.28, -0.96, 1.0]
        } else {
            [0.0f32, 0.1, 0.3, 1.0]
        };
        support::write_half(gpu, &textures[1], &vec![s1; texels]);
        let views = textures
            .each_ref()
            .map(|t| t.create_view(&Default::default()));
        let seeds = [
            (signal.input(0).name, &views[0]),
            (signal.input(1).name, &views[1]),
        ];
        let done = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let mut samples: std::collections::BTreeMap<&'static str, Vec<f64>> = Default::default();
        for i in 0..300 {
            gpu.queue.write_texture(
                textures[0].as_image_copy(),
                bytemuck::cast_slice(&draws[i % 4]),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(traced[0] * 8),
                    rows_per_image: Some(traced[1]),
                },
                textures[0].size(),
            );
            f.run_pipelined(&seeds, &done, 2);
            if i >= 100 {
                for t in f.graph.profiler().get_gpu_timings() {
                    if t.name.starts_with("Denoise") || t.name.starts_with("History") {
                        samples
                            .entry(t.name)
                            .or_default()
                            .push(t.duration_ns as f64 / 1e6);
                    }
                }
            }
        }
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        for (name, mut ms) in samples {
            ms.sort_by(f64::total_cmp);
            println!(
                "{} {:?} {name}: median {:.3} ms (p10 {:.3}, p90 {:.3}, {} samples)",
                signal.name,
                signal.block,
                ms[ms.len() / 2],
                ms[ms.len() / 10],
                ms[ms.len() * 9 / 10],
                ms.len()
            );
        }
    }
}

fn vis_fixture(gpu: &'static support::Gpu, signal: Signal) -> Fixture {
    vis_fixture_of(gpu, signal, SIZE, helio_pass_denoise::denoiser())
}

fn vis_fixture_of(
    gpu: &'static support::Gpu,
    signal: Signal,
    size: [u32; 2],
    denoiser: denoise::Denoiser,
) -> Fixture {
    Fixture::new(
        gpu,
        size,
        vec![signal.input(0), signal.input(1)],
        |env| {
            history::offer(env, helio_pass_history::publisher());
            denoise::offer(env, denoiser);
            env.insert_setting(DenoiseSettings {
                max_history: MAX_HISTORY,
                ..Default::default()
            });
        },
        move |build| {
            let filtered = denoise::filter(build, &signal)?;
            assert_eq!(filtered.denoiser, Some("helio"));
            assert_eq!(
                filtered.textures.map(|c| c.name),
                [0, 1].map(|i| signal.output(i).name)
            );
            Ok(())
        },
    )
}

fn make_half_tex(
    gpu: &support::Gpu,
    size: [u32; 2],
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&Default::default());
    (tex, view)
}

/// `denoise_visibility`'s decode (`shaders/denoise_visibility.wgsl`).
fn visibility(out0: [f32; 4]) -> [f32; 3] {
    if out0[3] < 0.0 {
        return [1.0; 3];
    }
    [out0[0], out0[1], out0[2]].map(|c| c.clamp(0.0, 1.0))
}

/// What a pixel that says nothing of the light writes (`DENOISE_VISIBILITY_NONE`).
const NO_VISIBILITY: [f32; 4] = [0.0, 0.0, 0.0, -1.0];

/// A visibility sample that lets the share `v` of every channel through.
fn grey(v: f32, blocker: f32) -> [f32; 4] {
    [v, v, v, blocker]
}

/// A light seen half through a coloured glass and half not at all arrives in
/// the glass's colour: every channel's share is its samples' mean, and as the
/// weights are one set for all three, a pixel's colour is the glass's however
/// noisy its share is.
#[test]
fn visibility_keeps_the_colour_of_what_the_light_came_through() {
    const GLASS: [f32; 3] = [0.9, 0.3, 0.1];
    let Some(gpu) = support::gpu() else { return };
    let scene = wall_scene();
    let view = front_view();
    for block in [TraceBlock::One, TraceBlock::Four] {
        let signal = Signal::visibility("test_vis_colour", block, 0.05);
        let mut f = vis_fixture(gpu, signal);
        let traced = signal.traced_size(SIZE);
        let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
        for _ in 0..(MAX_HISTORY as usize * 2) {
            f.draw(&scene, &view, DVec3::ZERO);
            let data: Vec<[f32; 4]> = (0..traced[0] * traced[1])
                .map(|i| {
                    let open = f32::from(random(i, f.frame as u32) < 0.5);
                    [GLASS[0] * open, GLASS[1] * open, GLASS[2] * open, 12.0]
                })
                .collect();
            support::write_half(gpu, &tex0, &data);
            f.run(&[(signal.input(0).name, &view0)]);
        }
        let (_, out) = pass(&f).textures().expect("visibility denoiser ran");
        let mut sum = [0.0f64; 3];
        let mut n = 0.0f64;
        for (px, _) in support::read(gpu, &out[0])
            .iter()
            .zip(hits(&f))
            .filter(|(_, hit)| *hit)
        {
            let v = visibility(*px);
            for c in 0..3 {
                sum[c] += f64::from(v[c]);
                let of_red = v[c] / v[0].max(1e-3);
                let glass = GLASS[c] / GLASS[0];
                assert!(
                    (of_red - glass).abs() < 0.02,
                    "{block:?}: channel {c} is {of_red:.3} of red, the glass's {glass:.3} ({v:?})"
                );
            }
            n += 1.0;
        }
        for c in 0..3 {
            let mean = sum[c] / n;
            let truth = 0.5 * f64::from(GLASS[c]);
            assert!(
                (mean - truth).abs() < 0.03 * f64::from(GLASS[c]),
                "{block:?}: channel {c} lets {mean:.4} through, not {truth:.4}"
            );
        }
    }
}

/// `SignalKind::Visibility`: where no pixel says anything of the light, the
/// output holds none either, and reads as all of it.
#[test]
fn visibility_no_pixel_holds_reads_as_unoccluded() {
    let Some(gpu) = support::gpu() else { return };
    let scene = wall_scene();
    let view = front_view();
    let signal = Signal::visibility("test_vis_none", TraceBlock::One, 0.05);
    let mut f = vis_fixture(gpu, signal);
    let traced = signal.traced_size(SIZE);
    let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
    f.draw(&scene, &view, DVec3::ZERO);
    let none = vec![NO_VISIBILITY; (traced[0] * traced[1]) as usize];
    support::write_half(gpu, &tex0, &none);
    f.run(&[(signal.input(0).name, &view0)]);
    let (_, out) = pass(&f).textures().expect("visibility denoiser ran");
    for (px, hit) in support::read(gpu, &out[0]).iter().zip(hits(&f)) {
        if hit {
            assert!(px[3] < 0.0, "expected no visibility, got {px:?}");
            assert_eq!(visibility(*px), [1.0; 3]);
        }
    }
}

/// The tiles and the even pixels the filter does not run at show what it would
/// have made of them (`denoiser_without_shortcuts`): one noisy band between a shadow and full light,
/// pixels without a sample strewn over all three, the image's size no whole
/// number of tiles.
#[test]
fn visibility_shortcuts_change_nothing_the_filter_shows() {
    const SIZE: [u32; 2] = [444, 204];
    // The band is wide enough that its two sides' tiles are far from one
    // another, and leaves tiles on both sides out of its reach.
    const BAND: std::ops::Range<u32> = 180..240;
    let Some(gpu) = support::gpu() else { return };
    let (scene, view) = (wall_scene(), front_view());
    let signal = Signal::visibility("test_vis_tiles", TraceBlock::One, 0.05);
    // Two shadow casters a pixel apart: the filter averages their nearness, a
    // pixel it leaves alone keeps its own.
    let blocker = |x: u32, y: u32| if (x + y) % 2 == 0 { 4.0 } else { 16.0 };
    let run = |denoiser| {
        let mut f = vis_fixture_of(gpu, signal, SIZE, denoiser);
        let (tex0, view0) = make_half_tex(gpu, SIZE, signal.input(0).name);
        for _ in 0..12 {
            f.draw(&scene, &view, DVec3::ZERO);
            let data: Vec<[f32; 4]> = (0..SIZE[0] * SIZE[1])
                .map(|i| {
                    let (x, y) = (i % SIZE[0], i / SIZE[0]);
                    let lit = if BAND.contains(&x) {
                        random(i, f.frame as u32) < 0.5
                    } else {
                        x >= BAND.end
                    };
                    if random(i, 77) < 0.1 {
                        NO_VISIBILITY
                    } else if lit {
                        grey(1.0, denoise::VISIBILITY_MISS)
                    } else {
                        grey(0.0, blocker(x, y))
                    }
                })
                .collect();
            support::write_half(gpu, &tex0, &data);
            f.run(&[(signal.input(0).name, &view0)]);
        }
        let (_, out) = pass(&f).textures().expect("visibility denoiser ran");
        (support::read(gpu, &out[0]), lengths(&f), hits(&f))
    };
    let (with, with_lengths, hit) = run(helio_pass_denoise::denoiser());
    let (without, without_lengths, _) = run(helio_pass_denoise::denoiser_without_shortcuts());
    assert_eq!(with_lengths, without_lengths, "the history changed");
    let mut left_alone = 0;
    let mut beyond = 0;
    for (i, (a, b)) in with.iter().zip(&without).enumerate() {
        let (x, y) = (i as u32 % SIZE[0], i as u32 / SIZE[0]);
        assert_eq!(a[3] < 0.0, b[3] < 0.0, "a sample at {x}, {y}: {a:?}, {b:?}");
        for (a, b) in visibility(*a).into_iter().zip(visibility(*b)) {
            let apart = (a - b).abs();
            assert!(apart <= 1.0 / 64.0, "at {x}, {y}: {a} for {b}");
            beyond += usize::from(apart > 2.0 / 1024.0);
        }
        let own = 1.0 / blocker(x, y);
        if hit[i] && x < BAND.start && (a[3] - own).abs() < 1e-3 && (b[3] - own).abs() > 1e-2 {
            left_alone += 1;
        }
    }
    // The two are pipelines of their own, whose rounding may put a value on
    // either side of one of the filter's thresholds: two pixels on a software
    // adapter, the same two with nothing skipped.
    let pixels = with.len();
    assert!(beyond <= 3 * pixels / 10_000, "{beyond} of {pixels} pixels");
    // Most of the shadow is out of the band's reach (five tiles and a part).
    let shadow = ((BAND.start - 48) * SIZE[1]) as usize;
    println!("{left_alone} of {shadow} pixels in the dark tiles kept their own");
    assert!(left_alone > shadow / 2, "{left_alone} of {shadow}");
}

/// A shadow with no history is filled in from its neighbours over its own
/// penumbra at most (`2 * d * tan(alpha)`): one of a contact (`d = 0.02 m`)
/// stays sharp in its first frame, one of a far blocker (`d = 12 m`) is spread,
/// also where the light's angle comes from `signal1`.
#[test]
fn a_young_shadow_is_filled_in_over_its_own_penumbra() {
    let Some(gpu) = support::gpu() else { return };
    let scene = wall_scene();
    let view = front_view();
    let measure_leak = |static_alpha: f32, live_scale: Option<f32>, blocker_dist: f32| -> f32 {
        let signal = Signal::visibility("test_vis_penumbra", TraceBlock::One, static_alpha);
        let mut f = vis_fixture(gpu, signal);
        let traced = signal.traced_size(SIZE);
        let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
        let (tex1, view1) = make_half_tex(gpu, [1, 1], signal.input(1).name);
        if let Some(s) = live_scale {
            support::write_half(gpu, &tex1, &[[s, 1.0, 0.0, 0.0]]);
        }
        let half_x = SIZE[0] / 2;
        {
            f.draw(&scene, &view, DVec3::ZERO);
            let mut data = Vec::with_capacity((traced[0] * traced[1]) as usize);
            for _by in 0..traced[1] {
                for bx in 0..traced[0] {
                    if bx < half_x {
                        data.push(grey(0.0, blocker_dist));
                    } else {
                        data.push(grey(1.0, denoise::VISIBILITY_MISS));
                    }
                }
            }
            support::write_half(gpu, &tex0, &data);
            if live_scale.is_some() {
                f.run(&[
                    (signal.input(0).name, &view0),
                    (signal.input(1).name, &view1),
                ]);
            } else {
                f.run(&[(signal.input(0).name, &view0)]);
            }
        }
        let (_, out) = pass(&f).textures().expect("visibility denoiser ran");
        let pixels = support::read(gpu, &out[0]);
        // Measure shadow darkening (`1 - vis`) in the second and third lit columns past the edge.
        let y = SIZE[1] as usize / 2;
        let row = &pixels[y * SIZE[0] as usize..(y + 1) * SIZE[0] as usize];
        let band: Vec<f32> = (half_x as usize + 1..half_x as usize + 3)
            .map(|x| 1.0 - visibility(row[x])[0])
            .collect();
        band.iter().sum::<f32>() / band.len() as f32
    };

    let near_leak = measure_leak(0.25, None, 0.02);
    let far_leak = measure_leak(0.25, None, 12.0);
    // Static angle 0 overridden by live signal1 = 2 * tan(0.25).
    let live_far_leak = measure_leak(0.0, Some(2.0 * 0.25f32.tan()), 12.0);
    println!(
        "shadow in the second and third lit columns: near={near_leak:.4}, far={far_leak:.4}, live_far={live_far_leak:.4}"
    );
    assert!(
        near_leak < 0.02,
        "near contact shadow leaked too far: {near_leak}"
    );
    assert!(
        far_leak > near_leak + 0.05,
        "far blocker did not widen penumbra relative to near contact (near={near_leak}, far={far_leak})"
    );
    assert!(
        (live_far_leak - far_leak).abs() < 0.03,
        "live signal1 penumbra override differed from static angle (far={far_leak}, live={live_far_leak})"
    );
}

/// A settled shadow is as wide as it is drawn: of a strip across the wall,
/// its two penumbras `width` pixels each, every column's mean is the share its
/// samples were drawn with. A blur of the penumbra's own width (what NRD's
/// SIGMA filters a frame's samples with) would leave the 8 pixel umbra lit by a
/// quarter and shadow a ring as wide as the penumbra outside.
///
/// The bound: the 3x3 that is left at most (variance 1/2 pixel^2, twice, and
/// the pixel's own share beside it) moves a ramp's ends, where its slope 1 /
/// width sets in, by under 0.4 / width; the columns' noise is under a
/// hundredth (112 rows of 32 frames and more).
#[test]
fn a_settled_shadow_is_as_wide_as_it_is_drawn() {
    const UMBRA: f64 = 8.0;
    let Some(gpu) = support::gpu() else { return };
    let scene = wall_scene();
    let view = front_view();
    let centre = f64::from(SIZE[0]) / 2.0;
    for width in [4.0f64, 24.0] {
        let share = |x: u32| {
            let from_edge = (f64::from(x) + 0.5 - centre).abs() - (UMBRA + width) / 2.0;
            (from_edge / width + 0.5).clamp(0.0, 1.0)
        };
        let signal = Signal::visibility("test_vis_width", TraceBlock::One, 0.05);
        let mut f = vis_fixture(gpu, signal);
        let traced = signal.traced_size(SIZE);
        let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
        for _ in 0..(MAX_HISTORY as usize * 2) {
            f.draw(&scene, &view, DVec3::ZERO);
            let x_of = |i: usize| f.texels[i].hit.expect("the wall fills the view").point.x;
            let pixel = x_of(1) - x_of(0);
            let blocker = (width * pixel / (2.0 * 0.05f64.tan())) as f32;
            let data: Vec<[f32; 4]> = (0..traced[0] * traced[1])
                .map(|i| {
                    if random(i, f.frame as u32) < share(i % traced[0]) {
                        grey(1.0, denoise::VISIBILITY_MISS)
                    } else {
                        grey(0.0, blocker)
                    }
                })
                .collect();
            support::write_half(gpu, &tex0, &data);
            f.run(&[(signal.input(0).name, &view0)]);
        }
        let (_, out) = pass(&f).textures().expect("visibility denoiser ran");
        let pixels = support::read(gpu, &out[0]);
        for x in 0..SIZE[0] {
            let mean = (0..SIZE[1])
                .map(|y| f64::from(visibility(pixels[(y * SIZE[0] + x) as usize])[0]))
                .sum::<f64>()
                / f64::from(SIZE[1]);
            let truth = share(x);
            assert!(
                (mean - truth).abs() < 0.4 / width + 0.02,
                "a penumbra of {width} pixels: column {x} is lit {mean:.3}, not {truth:.3}"
            );
        }
    }
}

/// A shadow's edge stays as sharp as its penumbra while the view moves. Each
/// frame reads its history between pixels, and a bilinear read a fraction f
/// between two spreads what it reads by f (1 - f) pixel^2: over a full history
/// (N frames: N - 1 times that) an edge would be several pixels wide however
/// near its blocker. A history is kept while that spread is within the
/// penumbra's own, a ramp's: its width squared over 12.
///
/// The view moves 0.37 pixel a frame past an edge whose penumbra is `width`
/// pixels, drawn as the samples of its share. The bound, on the edge's
/// variance along the rows: the penumbra's own, the history's (the same again;
/// a ramp never counts as narrower than a pixel's diagonal), the two 3x3 of
/// the spatial stage (1/2 pixel^2 each) and the pixel's own width (1/12).
#[test]
fn a_moving_view_keeps_a_shadow_as_sharp_as_its_penumbra() {
    const STEP: f64 = 0.37;
    let Some(gpu) = support::gpu() else { return };
    let scene = wall_scene();
    for width in [1.0f64, 4.0, 12.0] {
        let signal = Signal::visibility("test_vis_moving", TraceBlock::One, 0.05);
        let mut f = vis_fixture(gpu, signal);
        let traced = signal.traced_size(SIZE);
        let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
        let frames = MAX_HISTORY as usize * 2;
        let mut pixel = 0.0;
        for k in 0..frames {
            // The edge (world x = 0) crosses the view's centre at the end.
            let eye = DVec3::new((k as f64 - frames as f64) * STEP * pixel, 0.0, 0.0);
            f.draw(&scene, &View::looking(eye, -DVec3::Z), DVec3::ZERO);
            let x_of = |i: usize| f.texels[i].hit.expect("the wall fills the view").point.x;
            pixel = x_of(1) - x_of(0);
            let blocker = (width * pixel / (2.0 * 0.05f64.tan())) as f32;
            let data: Vec<[f32; 4]> = (0..traced[0] * traced[1])
                .map(|i| {
                    let share = (x_of(i as usize) / (width * pixel) + 0.5).clamp(0.0, 1.0);
                    if random(i, f.frame as u32) < share {
                        grey(1.0, denoise::VISIBILITY_MISS)
                    } else {
                        grey(0.0, blocker)
                    }
                })
                .collect();
            support::write_half(gpu, &tex0, &data);
            f.run(&[(signal.input(0).name, &view0)]);
        }
        let (_, out) = pass(&f).textures().expect("visibility denoiser ran");
        let pixels = support::read(gpu, &out[0]);
        let lit: Vec<f64> = (0..SIZE[0])
            .map(|x| {
                (0..SIZE[1])
                    .map(|y| f64::from(visibility(pixels[(y * SIZE[0] + x) as usize])[0]))
                    .sum::<f64>()
                    / f64::from(SIZE[1])
            })
            .collect();
        let (mut first, mut second) = (0.0, 0.0);
        for (x, w) in lit.windows(2).enumerate() {
            first += (w[1] - w[0]) * x as f64;
            second += (w[1] - w[0]) * (x as f64).powi(2);
        }
        let variance = second - first * first;
        let bound = width * width / 12.0 + width.max(2f64.sqrt()).powi(2) / 12.0 + 1.0 + 1.0 / 12.0;
        println!("a penumbra of {width} pixels: variance {variance:.2} (bound {bound:.2})");
        assert!(
            variance <= bound,
            "a penumbra of {width} pixels is {variance:.2} pixel^2 wide past a moving view (bound {bound:.2})"
        );
    }
}

/// `SignalKind::Visibility`: backface-culled taps (`NO_VISIBILITY`) and
/// unoccluded miss taps (`d == VISIBILITY_MISS`, `pooled_inv == 0`) must keep
/// a finite minimum radius and never bleed dark shadow into neighbouring lit
/// pixels.
#[test]
fn visibility_culled_pixels_and_miss_do_not_bleed_dark_into_lit_neighbors() {
    let Some(gpu) = support::gpu() else { return };
    let scene = wall_scene();
    let view = front_view();
    for block in [TraceBlock::One, TraceBlock::Four] {
        let signal = Signal::visibility("test_vis_culled", block, 0.25);
        let mut f = vis_fixture(gpu, signal);
        let traced = signal.traced_size(SIZE);
        let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
        let half_x = traced[0] / 2;
        for _ in 0..8 {
            f.draw(&scene, &view, DVec3::ZERO);
            let mut data = Vec::with_capacity((traced[0] * traced[1]) as usize);
            for _by in 0..traced[1] {
                for bx in 0..traced[0] {
                    if bx < half_x {
                        data.push(NO_VISIBILITY);
                    } else {
                        data.push(grey(1.0, denoise::VISIBILITY_MISS));
                    }
                }
            }
            support::write_half(gpu, &tex0, &data);
            f.run(&[(signal.input(0).name, &view0)]);
        }
        let (_, out) = pass(&f).textures().expect("visibility denoiser ran");
        let pixels = support::read(gpu, &out[0]);
        let lit_start_x = (SIZE[0] / 2) as usize;
        let mut min_vis = 1.0f32;
        for (i, (px, hit)) in pixels.iter().zip(hits(&f)).enumerate() {
            let x = i % SIZE[0] as usize;
            if hit && x >= lit_start_x {
                assert!(
                    px.iter().all(|c| c.is_finite()),
                    "non-finite output at {x}: {px:?}"
                );
                min_vis = min_vis.min(visibility(*px)[0]);
            }
        }
        assert!(
            min_vis >= 0.99,
            "{block:?}: culled/miss neighbor darkened lit surface to {min_vis}"
        );
    }
}

/// `SignalKind::Visibility`: a sudden step change from fully shadowed (`0.0`)
/// to fully lit (`1.0`) after converging to `MAX_HISTORY` must clamp history
/// and reset length so it converges within 2 frames without 32-frame smearing.
#[test]
fn visibility_step_change_converges_without_32_frame_smear() {
    let Some(gpu) = support::gpu() else { return };
    let scene = wall_scene();
    let view = front_view();
    for block in [TraceBlock::One, TraceBlock::Four] {
        let signal = Signal::visibility("test_vis_step", block, 0.05);
        let mut f = vis_fixture(gpu, signal);
        let traced = signal.traced_size(SIZE);
        let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
        let count = (traced[0] * traced[1]) as usize;
        let run_uniform = |f: &mut Fixture, vis: f32, dist: f32| {
            f.draw(&scene, &view, DVec3::ZERO);
            let data = vec![grey(vis, dist); count];
            support::write_half(gpu, &tex0, &data);
            f.run(&[(signal.input(0).name, &view0)]);
        };
        converge(&mut f, |f| run_uniform(f, 0.0, 12.0));
        // Step from fully occluded to fully unoccluded for 2 frames.
        for _ in 0..2 {
            run_uniform(&mut f, 1.0, denoise::VISIBILITY_MISS);
        }
        let (_, out) = pass(&f).textures().expect("visibility denoiser ran");
        let pixels = support::read(gpu, &out[0]);
        let lens = lengths(&f);
        let mut sum_vis = 0.0f64;
        let mut hit_count = 0usize;
        let mut max_len = 0.0f32;
        for ((px, len), hit) in pixels.iter().zip(lens.iter()).zip(hits(&f)) {
            if hit {
                sum_vis += f64::from(visibility(*px)[0]);
                hit_count += 1;
                max_len = max_len.max(*len);
            }
        }
        let mean_vis = sum_vis / hit_count as f64;
        assert!(
            mean_vis >= 0.95,
            "{block:?}: visibility smeared after step change (mean={mean_vis:.4}, max_len={max_len:.2})"
        );
        assert!(
            max_len <= 3.0 + 1e-3,
            "{block:?}: history length did not reset after step change (max_len={max_len:.2})"
        );
    }
}

/// `SignalKind::Visibility`: 1-SPP binary Bernoulli shadows (`p = 0.2` and
/// `p = 0.5`) must accumulate temporal history without collapsing `length -> 0`
/// when a small local neighborhood happens to agree.
#[test]
fn visibility_bernoulli_penumbra_accumulates_without_binary_collapse() {
    let Some(gpu) = support::gpu() else { return };
    let scene = wall_scene();
    let view = front_view();
    for block in [TraceBlock::One, TraceBlock::Four] {
        for p in [0.2f64, 0.5] {
            let signal = Signal::visibility("test_vis_bernoulli", block, 0.05);
            let mut f = vis_fixture(gpu, signal);
            let traced = signal.traced_size(SIZE);
            let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
            for _ in 0..(MAX_HISTORY as usize * 2) {
                f.draw(&scene, &view, DVec3::ZERO);
                let mut data = Vec::with_capacity((traced[0] * traced[1]) as usize);
                for by in 0..traced[1] {
                    for bx in 0..traced[0] {
                        let u = random(by * traced[0] + bx, f.frame as u32);
                        let vis = if u < p { 1.0f32 } else { 0.0 };
                        data.push(grey(vis, 12.0));
                    }
                }
                support::write_half(gpu, &tex0, &data);
                f.run(&[(signal.input(0).name, &view0)]);
            }
            let (_, out) = pass(&f).textures().expect("visibility denoiser ran");
            let pixels = support::read(gpu, &out[0]);
            let mut lens: Vec<f32> = lengths(&f)
                .into_iter()
                .zip(hits(&f))
                .filter_map(|(l, hit)| hit.then_some(l))
                .collect();
            lens.sort_by(f32::total_cmp);
            let median_len = lens[lens.len() / 2];
            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;
            let mut n = 0.0f64;
            for (px, hit) in pixels.iter().zip(hits(&f)) {
                if hit {
                    let v = f64::from(visibility(*px)[0]);
                    sum += v;
                    sum_sq += (v - p) * (v - p);
                    n += 1.0;
                }
            }
            let mean = sum / n;
            let rms = (sum_sq / n).sqrt();
            assert!(
                median_len >= 24.0,
                "{block:?} p={p}: temporal history collapsed (median_len={median_len:.2})"
            );
            assert!(
                (mean - p).abs() < 0.03,
                "{block:?} p={p}: biased visibility mean={mean:.4}"
            );
            assert!(
                rms < 0.12,
                "{block:?} p={p}: noisy Bernoulli output rms={rms:.4}"
            );
        }
    }
}

/// `Signal::radiance_lobe(...).with_confidence()` denoises off-peak lobe
/// estimates (without dividing by `lobe_density`) and honors `signal1.w`
/// producer confidence for immediate history resets.
#[test]
fn radiance_lobe_form_filters_neighbours_and_honors_confidence() {
    let Some(gpu) = support::gpu() else { return };
    let scene = wall_scene();
    let view = front_view();
    let signal = Signal::radiance_lobe("test_rad_lobe", TraceBlock::One).with_confidence();
    let mut f = Fixture::new(
        gpu,
        SIZE,
        vec![signal.input(0), signal.input(1)],
        |env| {
            history::offer(env, helio_pass_history::publisher());
            denoise::offer(env, helio_pass_denoise::denoiser());
            env.insert_setting(DenoiseSettings {
                max_history: MAX_HISTORY,
                ..Default::default()
            });
        },
        move |build| {
            let filtered = denoise::filter(build, &signal)?;
            assert_eq!(filtered.denoiser, Some("helio"));
            assert_eq!(
                filtered.textures.map(|c| c.name),
                [0, 1].map(|i| signal.output(i).name)
            );
            Ok(())
        },
    );
    let traced = signal.traced_size(SIZE);
    let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
    let (tex1, view1) = make_half_tex(gpu, traced, signal.input(1).name);
    let texels = (traced[0] * traced[1]) as usize;
    // Grazing off-peak direction (+X,+Z normalized) where GGX lobe density is near zero,
    // yet in the wall's upper hemisphere (`normal = +Z`).
    let dir = DVec3::new(0.85, 0.0, 0.5267827).normalize();
    let write_frame = |val: f32, confidence: f32, d: [f32; 3]| {
        let s0 = vec![[val, val * 0.8, val * 0.5, 2.5f32]; texels];
        let s1 = vec![[d[0], d[1], d[2], confidence]; texels];
        support::write_half(gpu, &tex0, &s0);
        support::write_half(gpu, &tex1, &s1);
    };

    // Converge 12 frames at 0.2 with confidence = 1.0.
    for _ in 0..12 {
        f.draw(&scene, &view, DVec3::ZERO);
        write_frame(0.2, 1.0, [dir.x as f32, dir.y as f32, dir.z as f32]);
        f.run(&[
            (signal.input(0).name, &view0),
            (signal.input(1).name, &view1),
        ]);
    }
    let out_settled = {
        let rad_pass = radiance(&f);
        support::read(gpu, &rad_pass.textures().unwrap()[0])
    };
    let mut settled_mean = 0.0f64;
    let mut hit_count = 0usize;
    for (px, hit) in out_settled.iter().zip(hits(&f)) {
        if hit {
            settled_mean += f64::from(px[0]);
            hit_count += 1;
        }
    }
    settled_mean /= hit_count as f64;
    assert!(
        (settled_mean - 0.2).abs() < 0.02,
        "lobe radiance converged far from 0.2: {settled_mean}"
    );

    // Next frame: jump to 1.0 with confidence = 0.0 -> history resets immediately.
    f.draw(&scene, &view, DVec3::ZERO);
    write_frame(1.0, 0.0, [dir.x as f32, dir.y as f32, dir.z as f32]);
    f.run(&[
        (signal.input(0).name, &view0),
        (signal.input(1).name, &view1),
    ]);
    let out_reset = {
        let rad_pass = radiance(&f);
        support::read(gpu, &rad_pass.textures().unwrap()[0])
    };
    let mut reset_mean = 0.0f64;
    let mut max_len = 0.0f32;
    for (px, hit) in out_reset.iter().zip(hits(&f)) {
        if hit {
            reset_mean += f64::from(px[0]);
            max_len = max_len.max(px[3]);
        }
    }
    reset_mean /= hit_count as f64;
    assert!(
        (reset_mean - 1.0).abs() < 0.02,
        "confidence=0 did not reset lobe radiance to 1.0: got {reset_mean}"
    );
    assert!(
        max_len <= 1.0 + 1e-2,
        "confidence=0 did not reset lobe history length to ~1: {max_len}"
    );
}

/// `denoise.visibility_passes` at 1: a penumbra of random samples keeps its
/// mean, what is all light or all shadow stays that, and the second pass is
/// what takes the rest of the grain out.
#[test]
fn one_visibility_pass_keeps_the_mean_and_more_grain() {
    let Some(gpu) = support::gpu() else { return };
    let (scene, view) = (wall_scene(), front_view());
    let signal = Signal::visibility("test_vis_passes", TraceBlock::One, 0.05);
    let run = |visibility_passes| {
        let settings = DenoiseSettings {
            visibility_passes,
            ..Default::default()
        };
        let mut f = fixture_set(gpu, signal, settings);
        let (tex0, view0) = make_half_tex(gpu, SIZE, signal.input(0).name);
        for _ in 0..4 {
            f.draw(&scene, &view, DVec3::ZERO);
            let data: Vec<[f32; 4]> = (0..SIZE[0] * SIZE[1])
                .map(|i| match random(i, f.frame as u32) < 0.5 {
                    true => grey(1.0, denoise::VISIBILITY_MISS),
                    false => grey(0.0, 8.0),
                })
                .collect();
            support::write_half(gpu, &tex0, &data);
            f.run(&[(signal.input(0).name, &view0)]);
        }
        let (_, out) = pass(&f).textures().expect("visibility denoiser ran");
        let lit: Vec<f64> = support::read(gpu, &out[0])
            .iter()
            .zip(hits(&f))
            .filter(|(_, hit)| *hit)
            .map(|(t, _)| f64::from(visibility(*t)[0]))
            .collect();
        let mean = lit.iter().sum::<f64>() / lit.len() as f64;
        let spread = lit.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / lit.len() as f64;
        (mean, spread.sqrt())
    };
    let ((one, grain), (two, settled)) = (run(1), run(2));
    println!("one pass: {one:.4} +- {grain:.4}, two: {two:.4} +- {settled:.4}");
    assert!(
        (one - 0.5).abs() < 0.01 && (two - 0.5).abs() < 0.01,
        "{one}, {two}"
    );
    // A sample's own deviation is 0.5.
    assert!(settled < grain && grain < 0.25, "{settled}, {grain}");
}

/// `denoise.reflection_roughness`, and the roughness the producer stops at: a
/// surface past either holds no reflection (its reader takes the probes'), one
/// under it holds what it held.
#[test]
fn a_reflection_past_the_roughness_limit_is_not_filtered() {
    let Some(gpu) = support::gpu() else { return };
    let (scene, view) = (wall_scene(), front_view());
    let signal = Signal::radiance("test_reflection_limit", TraceBlock::One);
    let run_signal = |signal: Signal, roughness: f32, reflection_roughness| {
        let settings = DenoiseSettings {
            reflection_roughness,
            ..Default::default()
        };
        let mut f = fixture_set(gpu, signal, settings);
        f.roughness = roughness;
        let (tex0, view0) = make_half_tex(gpu, SIZE, signal.input(0).name);
        let (tex1, view1) = make_half_tex(gpu, SIZE, signal.input(1).name);
        let texels = (SIZE[0] * SIZE[1]) as usize;
        support::write_half(gpu, &tex0, &vec![[0.5, 0.5, 0.5, 2.0]; texels]);
        support::write_half(gpu, &tex1, &vec![[0.0, 0.0, 1.0, 1.0]; texels]);
        for _ in 0..4 {
            f.draw(&scene, &view, DVec3::ZERO);
            f.run(&[
                (signal.input(0).name, &view0),
                (signal.input(1).name, &view1),
            ]);
        }
        let pass = radiance(&f);
        support::read(gpu, &pass.textures().unwrap()[0])
    };
    let run = |roughness, limit| run_signal(signal, roughness, limit);
    assert_eq!(run(0.4, 0.5), run(0.4, 1.0), "a surface under the limit");
    let stops = |roughness| run_signal(signal.up_to_roughness(0.5), roughness, 1.0);
    assert_eq!(stops(0.4), run(0.4, 1.0), "a surface the producer draws at");
    assert_eq!(stops(0.8), run(0.8, 0.5), "one it does not");
    assert!(run(0.8, 1.0).iter().any(|t| t[3] > 0.0));
    assert!(run(0.8, 0.5).iter().all(|t| t[3] < 0.0));
}

/// The same edge in a lobe estimate (a lamp's specular): a pixel takes it
/// from the traced pixels under a block away and no lobe's width blurs it,
/// so once the short history's reach is forgotten (eight histories: its
/// share is under e^-7) the wall is black from a block past the edge.
#[test]
fn a_lobe_estimate_keeps_its_edge() {
    let Some(gpu) = support::gpu() else { return };
    let (scene, view) = (wall_scene(), front_view());
    for block in [TraceBlock::One, TraceBlock::Four, TraceBlock::Sixteen] {
        let signal = Signal::radiance_lobe("test_lobe_edge", block).with_confidence();
        let mut f = fixture(gpu, signal);
        let traced = signal.traced_size(SIZE);
        let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
        let (tex1, view1) = make_half_tex(gpu, traced, signal.input(1).name);
        for _ in 0..8 * MAX_HISTORY as usize {
            f.draw(&scene, &view, DVec3::ZERO);
            let s0: Vec<[f32; 4]> = (0..traced[0] * traced[1])
                .map(|i| {
                    let b = [i % traced[0], i / traced[0]];
                    let t = denoise::traced_pixel(b, f.frame as u32, block.side(), SIZE);
                    let y = if (t[0] as usize) < EDGE { 1.0 } else { 0.0 };
                    [y, y, y, 2.5]
                })
                .collect();
            let s1 = vec![[0.0, 0.0, 1.0, 1.0]; s0.len()];
            support::write_half(gpu, &tex0, &s0);
            support::write_half(gpu, &tex1, &s1);
            f.run(&[
                (signal.input(0).name, &view0),
                (signal.input(1).name, &view1),
            ]);
        }
        let pass = radiance(&f);
        let out = support::read(gpu, &pass.textures().unwrap()[0]);
        let columns = out
            .iter()
            .enumerate()
            .map(|(i, t)| (i % SIZE[0] as usize, f64::from(t[0])));
        let (dark, lit) = beyond_edge(columns, block.side() as usize);
        println!("{block:?}: most light past the edge {dark:.6}, least before it {lit:.4}");
        assert!(dark < 2e-3, "{block:?}: {dark} past the light's edge");
        assert!(lit > 1.0 - 2e-3, "{block:?}: {lit} before the edge");
    }
}

/// The same edge on a wall seen through the jittered camera of a view that
/// anti-aliases over time, standing still: what a pixel keeps is its mean over
/// the jitter, so the edge is at most a pixel's box wide (a standard deviation
/// of 1/sqrt(12) pixels). A history read where the jitter left the surface is
/// resampled every frame: its variance grew by 0.19 pixels^2 a frame here, to
/// 2.4 pixels wide over 32 frames.
#[test]
fn a_still_view_s_jitter_does_not_blur_its_history() {
    let Some(gpu) = support::gpu() else { return };
    let scene = wall_scene();
    let signal = Signal::radiance_lobe("test_jitter_edge", TraceBlock::One).with_confidence();
    let mut f = fixture(gpu, signal);
    let traced = signal.traced_size(SIZE);
    let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
    let (tex1, view1) = make_half_tex(gpu, traced, signal.input(1).name);
    support::write_half(
        gpu,
        &tex1,
        &vec![[0.0, 0.0, 1.0, 1.0]; (traced[0] * traced[1]) as usize],
    );
    for frame in 0..8 * MAX_HISTORY as u64 {
        let [x, y] = helio_core::temporal::r1_r2_jitter(frame).map(f64::from);
        let view = front_view().with_jitter(glam::DVec2::new(x, y));
        f.draw(&scene, &view, DVec3::ZERO);
        let s0: Vec<[f32; 4]> = f
            .texels
            .iter()
            .map(|t| {
                let lit = t.hit.is_some_and(|h| h.point.x < 0.0);
                let y = f32::from(u8::from(lit));
                [y, y, y, 2.5]
            })
            .collect();
        support::write_half(gpu, &tex0, &s0);
        f.run(&[
            (signal.input(0).name, &view0),
            (signal.input(1).name, &view1),
        ]);
    }
    let pass = radiance(&f);
    let out = support::read(gpu, &pass.textures().unwrap()[0]);
    let width = edge_width(&out);
    println!("an edge under the jitter: {width:.3} pixels wide");
    // Twice the box's.
    assert!(width < 2.0 / 12.0f64.sqrt(), "{width} pixels wide");
}

/// An edge seen in a mirror through the jittered camera, at the angle a pixel
/// of a 1080p view spans: a pixel takes the samples whose point it sees within
/// about a pixel, so the edge is at most half as wide as the box of the 3x3
/// blocks its samples come from (a standard deviation of 3 / sqrt(12) blocks),
/// and half a pixel for its own reach (measured: 0.62, 0.99 and 1.65 pixels
/// for blocks of 1, 2 and 4). The narrowest lobe neighbours were weighed with
/// was a constant, 20 times a pixel's angle here, and with the jitter's
/// resampling an edge was 2.5 pixels wide where every pixel is traced.
#[test]
fn a_mirror_keeps_an_edge_within_its_pixels() {
    let Some(gpu) = support::gpu() else { return };
    let scene = wall_scene();
    for block in [TraceBlock::One, TraceBlock::Four, TraceBlock::Sixteen] {
        let signal = Signal::radiance("test_mirror_edge", block);
        let mut f = fixture(gpu, signal);
        f.roughness = 0.0;
        let traced = signal.traced_size(SIZE);
        let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
        let (tex1, view1) = make_half_tex(gpu, traced, signal.input(1).name);
        for frame in 0..8 * MAX_HISTORY as u64 {
            let [x, y] = helio_core::temporal::r1_r2_jitter(frame).map(f64::from);
            let mut view = front_view().with_jitter(glam::DVec2::new(x, y));
            view.fov = 0.001 * f64::from(SIZE[1]);
            f.draw(&scene, &view, DVec3::ZERO);
            let (mut s0, mut s1) = (Vec::new(), Vec::new());
            for i in 0..traced[0] * traced[1] {
                let b = [i % traced[0], i / traced[0]];
                let t = denoise::traced_pixel(b, f.frame as u32, block.side(), SIZE);
                let dir = support::ray(&view, SIZE, t);
                // Three metres on, the light ends in the middle.
                let y = f32::from(u8::from(dir.x < 0.0));
                s0.push([y, y, y, (3.0 / -dir.z) as f32]);
                s1.push([dir.x as f32, dir.y as f32, -dir.z as f32, 1.0]);
            }
            support::write_half(gpu, &tex0, &s0);
            support::write_half(gpu, &tex1, &s1);
            f.run(&[
                (signal.input(0).name, &view0),
                (signal.input(1).name, &view1),
            ]);
        }
        let pass = radiance(&f);
        let out = support::read(gpu, &pass.textures().unwrap()[0]);
        let width = edge_width(&out);
        let side = f64::from(block.side());
        let bound = 0.5 + 0.5 * 3.0 * side / 12.0f64.sqrt();
        println!("{block:?}: {width:.3} pixels wide");
        assert!(width < bound, "{block:?}: {width} pixels wide");
    }
}

/// The standard deviation, in pixels, of the slope of the edge `out` shows
/// down its middle row: the profile of the filter that blurred it.
fn edge_width(out: &[[f32; 4]]) -> f64 {
    let row = &out[(SIZE[1] / 2 * SIZE[0]) as usize..][..SIZE[0] as usize];
    let (mut total, mut first, mut second) = (0.0, 0.0, 0.0);
    for (x, w) in row.windows(2).enumerate() {
        let d = f64::from(w[0][0] - w[1][0]);
        total += d;
        first += d * x as f64;
        second += d * (x as f64).powi(2);
    }
    (second / total - (first / total).powi(2)).max(0.0).sqrt()
}

/// A walk along a rough wall that reflects a small bright source: one sample
/// in 64 finds it and carries the light of all. At the slow pace the
/// reflected image stays within the lobe for a history's length, at the fast
/// one for a quarter of it: the light keeps its mean at both, and no pixel
/// shows one sample as a dot. (A history held to a frame's nine samples, which
/// mostly all miss, lost most of the light and showed the next hit in full.)
///
/// And a wall that rides along with the camera, a metre a frame (a ship's
/// cabin): both stand still to each other, and so does what the wall reflects, so it
/// is as even as at no pace.
#[test]
fn a_rough_reflection_keeps_rare_light_through_a_walk() {
    let Some(gpu) = support::gpu() else { return };
    const ONE_IN: f64 = 64.0;
    for block in [TraceBlock::One, TraceBlock::Four] {
        for (step, rides) in [(0.0, false), (0.015, false), (0.06, false), (1.0, true)] {
            let signal = Signal::radiance("test_walk_reflection", block);
            let mut f = fixture(gpu, signal);
            f.roughness = 0.4;
            let traced = signal.traced_size(SIZE);
            let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
            let (tex1, view1) = make_half_tex(gpu, traced, signal.input(1).name);
            let (mut sum, mut count, mut brightest) = (0.0, 0.0, 0.0f64);
            let settled = 2 * MAX_HISTORY as u32;
            for n in 0..2 * settled {
                let mut view = front_view();
                // A pixel of a 1080p view.
                view.fov = 0.001 * f64::from(SIZE[1]);
                view.eye.x = step * f64::from(n) - 4.0;
                let scene = if rides {
                    Scene::new(vec![Quad {
                        moved: DVec3::new(step, 0.0, 0.0),
                        ..Quad::wall(DVec3::new(view.eye.x, 0.0, -4.0), DVec2::new(20.0, 20.0))
                    }])
                } else {
                    wall_scene()
                };
                f.draw(&scene, &view, DVec3::ZERO);
                let (mut s0, mut s1) = (Vec::new(), Vec::new());
                for i in 0..traced[0] * traced[1] {
                    let b = [i % traced[0], i / traced[0]];
                    let t = denoise::traced_pixel(b, f.frame as u32, block.side(), SIZE);
                    let dir = support::ray(&view, SIZE, t);
                    let found = random(n, i) * ONE_IN < 1.0;
                    let y = if found { ONE_IN as f32 } else { 0.0 };
                    s0.push([y, y, y, 4.0]);
                    s1.push([dir.x as f32, dir.y as f32, -dir.z as f32, 1.0]);
                }
                support::write_half(gpu, &tex0, &s0);
                support::write_half(gpu, &tex1, &s1);
                f.run(&[
                    (signal.input(0).name, &view0),
                    (signal.input(1).name, &view1),
                ]);
                if n < settled {
                    continue;
                }
                let pass = radiance(&f);
                let out = support::read(gpu, &pass.textures().unwrap()[0]);
                // Away from the edges the walk uncovers.
                for (i, texel) in out.iter().enumerate() {
                    let x = i as u32 % SIZE[0];
                    if (SIZE[0] / 4..3 * SIZE[0] / 4).contains(&x) {
                        sum += f64::from(texel[0]);
                        count += 1.0;
                        brightest = brightest.max(f64::from(texel[0]));
                    }
                }
            }
            let mean = sum / count;
            println!("{block:?}, {step} m a frame: mean {mean:.3}, brightest {brightest:.2}");
            assert!(
                (mean - 1.0).abs() < 0.05,
                "{block:?}, {step} m a frame: {mean} of the light"
            );
            assert!(
                brightest < if rides { 1.5 } else { 3.5 },
                "{block:?}, {step} m a frame: a dot of {brightest} times the light"
            );
        }
    }
}

/// The same edge in a traced reflection: a settled one is blurred to the
/// width its lobe has on screen, once. Each frame's two B-splines (steps of a
/// quarter and half the lobe's radius r over the root of the history's n
/// frames, each of variance step^2 / 2) add up over the n frames a history
/// averages: r^2 (1/16 + 1/4) / 2 in all, with the 3x3 pixels a sample is
/// shared between, 2/3. Within a tenth: the shares of a lobe's density. (With
/// each frame's blur the lobe's own width it was the root of n as wide; with
/// steps rounded to whole pixels it was none.)
#[test]
fn a_settled_reflection_is_as_wide_as_its_lobe() {
    let Some(gpu) = support::gpu() else { return };
    let (scene, view) = (wall_scene(), front_view());
    // The wall's: 4 m away, of roughness 0.5.
    let pixel = 2.0 * (0.5 * view.fov).tan() / f64::from(SIZE[1]);
    for radius in [2.0f64, 4.0, 8.0] {
        let share = radius * pixel / 0.25;
        let hit = 4.0 * share / (1.0 - share);
        let signal = Signal::radiance("test_reflection_edge", TraceBlock::One);
        let mut f = fixture(gpu, signal);
        let traced = signal.traced_size(SIZE);
        let (tex0, view0) = make_half_tex(gpu, traced, signal.input(0).name);
        let (tex1, view1) = make_half_tex(gpu, traced, signal.input(1).name);
        let s0: Vec<[f32; 4]> = (0..traced[0] * traced[1])
            .map(|i| {
                let y = if ((i % traced[0]) as usize) < EDGE {
                    1.0
                } else {
                    0.0
                };
                [y, y, y, hit as f32]
            })
            .collect();
        support::write_half(gpu, &tex0, &s0);
        support::write_half(gpu, &tex1, &vec![[0.0, 0.0, 1.0, 1.0]; s0.len()]);
        for _ in 0..8 * MAX_HISTORY as usize {
            f.draw(&scene, &view, DVec3::ZERO);
            f.run(&[
                (signal.input(0).name, &view0),
                (signal.input(1).name, &view1),
            ]);
        }
        let pass = radiance(&f);
        let out = support::read(gpu, &pass.textures().unwrap()[0]);
        let width = edge_width(&out);
        let expected = (radius * radius * (1.0 / 16.0 + 1.0 / 4.0) / 2.0 + 2.0 / 3.0).sqrt();
        println!("lobe of {radius} pixels: {width:.3} wide, {expected:.3} expected");
        assert!(
            (width / expected - 1.0).abs() < 0.1,
            "a lobe of {radius} pixels: {width} wide, not {expected}"
        );
    }
}

/// A frame whose samples found no light says nothing of how far the light
/// came from: the hit distance, which the reflected image is followed by and
/// the blur stops at, stays the lit frames'. A traced direction that saw the
/// sky does say it, and the distance follows.
#[test]
fn an_unlit_frame_keeps_the_hit_distance() {
    let Some(gpu) = support::gpu() else { return };
    let (scene, view) = (wall_scene(), front_view());
    const FAR: f32 = 65504.0;
    let lit = ([1.0, 1.0, 1.0, 2.5], [0.0, 0.0, 1.0, 1.0]);
    let sky = ([1.0, 1.0, 1.0, FAR], [0.0, 0.0, 1.0, 1.0]);
    let unlit = ([0.0, 0.0, 0.0, FAR], [0.0, 0.0, 0.0, 1.0]);
    let lobe = Signal::radiance_lobe("test_unlit", TraceBlock::One).with_confidence();
    let traced = Signal::radiance("test_sky", TraceBlock::One);
    for (signal, other, kept) in [(lobe, unlit, true), (traced, sky, false)] {
        let mut f = fixture(gpu, signal);
        let size = signal.traced_size(SIZE);
        let (tex0, view0) = make_half_tex(gpu, size, signal.input(0).name);
        let (tex1, view1) = make_half_tex(gpu, size, signal.input(1).name);
        let mut run = |sample: ([f32; 4], [f32; 4])| {
            f.draw(&scene, &view, DVec3::ZERO);
            let texels = (size[0] * size[1]) as usize;
            support::write_half(gpu, &tex0, &vec![sample.0; texels]);
            support::write_half(gpu, &tex1, &vec![sample.1; texels]);
            f.run(&[
                (signal.input(0).name, &view0),
                (signal.input(1).name, &view1),
            ]);
            let pass = radiance(&f);
            let distances = support::read(gpu, &pass.textures().unwrap()[1]);
            let seen = distances.iter().zip(hits(&f)).filter(|(_, hit)| *hit);
            seen.map(|(t, _)| t[0]).fold((f32::MAX, 0f32), |range, d| {
                (range.0.min(d), range.1.max(d))
            })
        };
        // Unlit from the first frame on: the first light sets it at once (its
        // average is of nearness, where "far" is nothing).
        run(other);
        for _ in 0..24 {
            run(lit);
        }
        let (nearest, farthest) = run(lit);
        assert!(nearest > 2.49 && farthest < 2.52, "{nearest}..{farthest}");
        for _ in 0..24 {
            let (nearest, farthest) = run(other);
            if kept {
                assert!(nearest > 2.49 && farthest < 2.52, "{nearest}..{farthest}");
            }
        }
        let (nearest, _) = run(other);
        assert_eq!(kept, nearest < 100.0, "{nearest}");
    }
}
