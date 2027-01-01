//! "Where a pixel's history is" against positions computed in f64 on the CPU
//! (the surface's previous position less the jitter's step between the
//! frames; with it where only the texels around that held the surface): a
//! still camera (its jitter moving), a moving camera, an object that moves by
//! itself, and a frame-origin change. Skipped without a GPU.
//!
//! The bound: a previous position is stored as an offset in a half float,
//! whose step is 2^-10 of its magnitude (2^-7 px under 16 px of motion); the
//! reprojection is the f64 composition rounded to f32 and evaluated in f32
//! (1e-6 of the raster, 1e-4 px at 128). 0.02 px holds both with margin and
//! is a fiftieth of what TSR or a denoiser would notice.

mod support;

use glam::{DVec2, DVec3};
use helio_frame_api::history::{self, pixel_flags, Need};
use support::{Fixture, Quad, Scene, View};

const SIZE: [u32; 2] = [96, 64];
const BOUND: f64 = 0.02;

fn fixture(gpu: &'static support::Gpu) -> Fixture {
    fixture_of(gpu, SIZE)
}

fn fixture_of(gpu: &'static support::Gpu, size: [u32; 2]) -> Fixture {
    Fixture::new(
        gpu,
        size,
        Vec::new(),
        |env| history::offer(env, helio_pass_history::publisher()),
        |build| {
            assert!(history::request(build, Need::Pixels)?);
            // A second reader adds nothing.
            assert!(history::request(build, Need::Reprojection)?);
            Ok(())
        },
    )
}

fn probe(f: &Fixture) -> std::sync::Arc<helio_pass_history::HistoryProbe> {
    f.graph
        .offered(helio_pass_history::PROBE)
        .expect("the graph holds the history")
}

/// The `PIXELS` texture of the frame just run.
fn pixels(f: &Fixture) -> Vec<[f32; 4]> {
    let probe = probe(f);
    support::read(f.gpu, &probe.pixels_texture().expect("a frame ran"))
}

/// Checks every pixel of the frame just run against `expected` (given the
/// pixel, its surface and the previous position the GPU found: the previous
/// position of its surface in pixels; whether the 2x2 the GPU read there
/// should all hold the same surface (`Some(true)`), none of it
/// (`Some(false)`) or is mixed (`None`); whether it moves by itself),
/// returning the worst error. The taps are judged around the GPU's position:
/// a pixel centre reprojected onto itself lies on a texel boundary, where
/// rounding picks either 2x2.
fn check(
    f: &Fixture,
    mut expected: impl FnMut([u32; 2], &support::Hit, DVec2) -> (DVec2, Option<bool>, bool),
    explain: impl Fn([u32; 2], DVec2) -> String,
) -> f64 {
    let texels = pixels(f);
    let mut worst = 0.0f64;
    let mut checked = 0;
    for y in 0..SIZE[1] {
        for x in 0..SIZE[0] {
            let i = (y * SIZE[0] + x) as usize;
            let Some(hit) = f.texels[i].hit else {
                continue;
            };
            let t = texels[i];
            let got = DVec2::new(
                f64::from(x) + 0.5 + f64::from(t[0]),
                f64::from(y) + 0.5 + f64::from(t[1]),
            );
            let (previous, all_taps, moves) = expected([x, y], &hit, got);
            let flags = t[3] as u32;
            assert_eq!(
                flags & pixel_flags::MOVES != 0,
                moves,
                "pixel {x},{y}: flags {flags}"
            );
            assert!(
                flags & pixel_flags::HAS_PREVIOUS != 0,
                "pixel {x},{y}: no previous"
            );
            let inside = previous.x > 1.0
                && previous.y > 1.0
                && previous.x < f64::from(SIZE[0]) - 1.0
                && previous.y < f64::from(SIZE[1]) - 1.0;
            if inside {
                worst = worst.max(got.distance(previous));
                // The taps the position leans on: one it weighs by its
                // rounding alone may say either.
                let f = got - 0.5 - (got - 0.5).floor();
                let leans = (0..4u32)
                    .filter(|i| {
                        let corner = DVec2::new(f64::from(i & 1), f64::from(i >> 1));
                        let w = DVec2::ONE - (corner - f).abs();
                        w.x * w.y > 1e-3
                    })
                    .fold(0, |bits, i| bits | 1 << i);
                let want = match all_taps {
                    Some(true) => Some(leans),
                    Some(false) => Some(0),
                    None => None,
                };
                if let Some(want) = want {
                    assert_eq!(
                        t[2] as u32 & leans,
                        want,
                        "pixel {x},{y} (quad {}, previous {previous}, gpu {got}): taps {}; {}",
                        hit.quad,
                        t[2],
                        explain([x, y], got)
                    );
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 1000, "only {checked} pixels checked");
    worst
}

/// Ground and a wall, a camera looking down at them at an angle.
fn scene() -> Scene {
    Scene::new(vec![
        Quad::ground(DVec3::new(0.0, 0.0, -10.0), DVec2::new(50.0, 50.0)),
        Quad::wall(DVec3::new(0.0, 2.0, -14.0), DVec2::new(20.0, 4.0)),
    ])
}

fn camera(eye: DVec3, jitter: DVec2) -> View {
    View::looking(eye, DVec3::new(0.0, -0.4, -1.0)).with_jitter(jitter)
}

/// Whether the four texels around `p` (the previous position the GPU found)
/// lie on the surface (quad) the pixel's does: `None` where the 2x2 straddles
/// two surfaces or the sky.
fn interior(previous: &View, p: DVec2, hit: &support::Hit, scene: &Scene) -> Option<bool> {
    let base = (p - 0.5).floor();
    for i in 0..4u32 {
        let t = base + DVec2::new(f64::from(i & 1), f64::from(i >> 1));
        let dir = support::ray(previous, SIZE, [t.x as u32, t.y as u32]);
        if scene.cast(previous.eye, dir)?.quad != hit.quad {
            return None;
        }
    }
    Some(true)
}

/// The previous frame's jitter minus this frame's, on the raster (pixels, y
/// down).
fn jitter_step(previous: &View, now: &View) -> DVec2 {
    (previous.jitter - now.jitter) * DVec2::new(1.0, -1.0)
}

/// Where a pixel whose surface was at `seen` reads its history: without the
/// jitter's `step`. A pixel the GPU read at `seen` itself has a tap there that
/// held the surface and none at its own place that did as much.
fn history_place(
    seen: DVec2,
    step: DVec2,
    got: DVec2,
    hit: &support::Hit,
    previous: &View,
    scene: &Scene,
) -> DVec2 {
    let own = seen - step;
    if got.distance(seen) > BOUND || got.distance(own) < BOUND {
        return own;
    }
    let share = |at: DVec2| -> f64 {
        let base = (at - 0.5).floor();
        let f = at - 0.5 - base;
        (0..4u32)
            .filter_map(|i| {
                let corner = DVec2::new(f64::from(i & 1), f64::from(i >> 1));
                let t = base + corner;
                let size = DVec2::new(f64::from(SIZE[0]), f64::from(SIZE[1]));
                if t.min_element() < 0.0 || t.cmpge(size).any() {
                    return None;
                }
                let dir = support::ray(previous, SIZE, [t.x as u32, t.y as u32]);
                (scene.cast(previous.eye, dir)?.quad == hit.quad).then(|| {
                    let w = DVec2::ONE - (corner - f).abs();
                    w.x * w.y
                })
            })
            .sum()
    };
    let (at_own, at_seen) = (share(own), share(seen));
    assert!(
        at_seen > at_own,
        "read at {seen} (share {at_seen}) and not at its own {own} ({at_own})"
    );
    seen
}

/// What the previous frame held around `got` and at the pixel's
/// neighbours: each tap's quad and view depth along the previous camera,
/// the pixel's own previous depth and its neighbours' quads (a failure's
/// message).
fn explain(f: &Fixture, previous: &View, scene: &Scene, px: [u32; 2], got: DVec2) -> String {
    let mut out = String::new();
    let depth = |p: DVec3| (p - previous.eye).dot(previous.forward);
    let base = (got - 0.5).floor();
    for i in 0..4u32 {
        let t = base + DVec2::new(f64::from(i & 1), f64::from(i >> 1));
        let dir = support::ray(previous, SIZE, [t.x as u32, t.y as u32]);
        if let Some(h) = scene.cast(previous.eye, dir) {
            out += &format!("tap {t}: quad {} depth {:.5}; ", h.quad, depth(h.point));
        }
    }
    let at = |x: i64, y: i64| {
        let i = (y * i64::from(SIZE[0]) + x) as usize;
        f.texels[i].hit
    };
    let (x, y) = (i64::from(px[0]), i64::from(px[1]));
    if let Some(h) = at(x, y) {
        out += &format!("own previous depth {:.5}; ", depth(h.point));
    }
    for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
        if let Some(h) = at(x + dx, y + dy) {
            out += &format!(
                "neighbour {dx},{dy}: quad {} previous depth {:.5}; ",
                h.quad,
                depth(h.point)
            );
        }
    }
    out
}

/// A still camera's pixel reads itself, whatever its jitter did.
#[test]
fn a_still_camera_s_pixels_read_themselves() {
    let Some(gpu) = support::gpu() else { return };
    let mut f = fixture(gpu);
    let scene = scene();
    let eye = DVec3::new(0.3, 3.0, 2.0);
    let jitters = [DVec2::new(0.25, -0.125), DVec2::new(-0.375, 0.3125)];
    f.draw(&scene, &camera(eye, jitters[0]), DVec3::ZERO);
    f.run(&[]);
    let previous = camera(eye, jitters[0]);
    let now = camera(eye, jitters[1]);
    f.draw(&scene, &now, DVec3::ZERO);
    f.run(&[]);
    let worst = check(
        &f,
        |px, hit, got| {
            let (seen, _) = support::project(&previous, SIZE, hit.point);
            let p = history_place(
                seen,
                jitter_step(&previous, &now),
                got,
                hit,
                &previous,
                &scene,
            );
            let own = DVec2::new(f64::from(px[0]), f64::from(px[1])) + 0.5;
            assert!(p == seen || p.distance(own) < 1e-6, "{px:?}: {p}");
            (p, interior(&previous, got, hit, &scene), false)
        },
        |px, got| explain(&f, &previous, &scene, px, got),
    );
    println!("still camera: worst {worst} px");
    assert!(worst < BOUND, "{worst}");
}

/// A bar thinner than a pixel, aslant: the jitter puts it under a texel one
/// frame and beside it the next. Its pixels read the nearest texel that held
/// it, not nothing (a denoiser would start over there every other frame), and
/// never the ground behind it.
#[test]
fn a_surface_thinner_than_a_pixel_keeps_its_history() {
    let Some(gpu) = support::gpu() else { return };
    let mut f = fixture(gpu);
    let bar = 0;
    let scene = Scene::new(vec![
        Quad::wall(DVec3::new(0.0, 0.0, -8.0), DVec2::new(20.0, 0.03)),
        Quad::ground(DVec3::new(0.0, -0.5, -10.0), DVec2::new(50.0, 50.0)),
    ]);
    let view = |jitter| {
        let mut view = View::looking(DVec3::new(0.3, 3.0, 2.0), DVec3::new(0.0, -0.3, -1.0))
            .with_jitter(jitter);
        view.up = DVec3::new(0.3, 1.0, 0.0).normalize();
        view
    };
    let previous = view(DVec2::new(0.25, -0.125));
    f.draw(&scene, &previous, DVec3::ZERO);
    f.run(&[]);
    f.draw(&scene, &view(DVec2::new(-0.375, 0.3125)), DVec3::ZERO);
    f.run(&[]);
    let held = |t: DVec2| {
        let size = DVec2::new(f64::from(SIZE[0]), f64::from(SIZE[1]));
        t.min_element() >= 0.0
            && t.cmplt(size).all()
            && scene
                .cast(
                    previous.eye,
                    support::ray(&previous, SIZE, [t.x as u32, t.y as u32]),
                )
                .is_some_and(|h| h.quad == bar)
    };
    let texels = pixels(&f);
    let mut found = 0;
    for y in 0..SIZE[1] {
        // (The image's first and last columns lack a neighbour to tell a
        // surface's slope by.)
        for x in 1..SIZE[0] - 1 {
            let i = (y * SIZE[0] + x) as usize;
            if f.texels[i].hit.is_none_or(|h| h.quad != bar) {
                continue;
            }
            let own = DVec2::new(f64::from(x), f64::from(y));
            let near =
                (0..16).any(|k| held(own + DVec2::new(f64::from(k % 4 - 1), f64::from(k / 4 - 1))));
            let t = texels[i];
            let at = own + DVec2::new(f64::from(t[0]), f64::from(t[1]));
            let (base, f) = (at.floor(), at - at.floor());
            let mut weight = 0.0;
            for k in 0..4u32 {
                let corner = DVec2::new(f64::from(k & 1), f64::from(k >> 1));
                let w = DVec2::ONE - (corner - f).abs();
                if t[2] as u32 >> k & 1 != 0 && w.x * w.y > 1e-3 {
                    assert!(
                        held(base + corner),
                        "pixel {x},{y}: tap {k} at {at} is the ground's"
                    );
                    weight += w.x * w.y;
                }
            }
            assert!(
                !near || weight > 1e-3,
                "pixel {x},{y}: no history, one was near"
            );
            found += usize::from(near);
        }
    }
    assert!(found > 20, "only {found} pixels of the bar had it near");
}

#[test]
fn a_moving_camera_finds_each_pixel_by_its_depth() {
    let Some(gpu) = support::gpu() else { return };
    let mut f = fixture(gpu);
    let scene = scene();
    let before = camera(DVec3::new(0.3, 3.0, 2.0), DVec2::new(0.25, -0.125));
    let mut after = camera(DVec3::new(0.9, 2.7, 1.4), DVec2::new(-0.375, 0.3125));
    after.forward = DVec3::new(0.15, -0.35, -1.0).normalize();
    f.draw(&scene, &before, DVec3::ZERO);
    f.run(&[]);
    f.draw(&scene, &after, DVec3::ZERO);
    f.run(&[]);
    let worst = check(
        &f,
        |_, hit, got| {
            let (seen, _) = support::project(&before, SIZE, hit.point);
            let p = history_place(
                seen,
                jitter_step(&before, &after),
                got,
                hit,
                &before,
                &scene,
            );
            (p, interior(&before, got, hit, &scene), false)
        },
        |px, got| explain(&f, &before, &scene, px, got),
    );
    println!("moving camera: worst {worst} px");
    assert!(worst < BOUND, "{worst}");
}

#[test]
fn an_object_that_moves_by_itself_is_found_by_its_motion_and_uncovers_what_it_hid() {
    let Some(gpu) = support::gpu() else { return };
    let mut f = fixture(gpu);
    let eye = DVec3::new(0.0, 1.0, 4.0);
    let view = View::looking(eye, DVec3::new(0.0, 0.0, -1.0));
    let wall = Quad::wall(DVec3::new(0.0, 1.0, -6.0), DVec2::new(30.0, 20.0));
    let box_at = |x: f64, moved: DVec3| Quad {
        moved,
        ..Quad::wall(DVec3::new(x, 1.0, 0.0), DVec2::new(0.6, 0.6))
    };
    let step = DVec3::new(0.35, 0.0, 0.0);
    let before = Scene::new(vec![wall, box_at(-0.2, DVec3::ZERO)]);
    let after = Scene::new(vec![wall, box_at(-0.2 + step.x, step)]);
    f.draw(&before, &view, DVec3::ZERO);
    f.run(&[]);
    f.draw(&after, &view, DVec3::ZERO);
    f.run(&[]);
    let (mut uncovered, mut beside) = (0, 0);
    let worst = check(
        &f,
        |_, hit, got| match hit.previous {
            Some(was) => {
                let (q, _) = support::project(&view, SIZE, was);
                (q, None, true)
            }
            None => {
                let (q, _) = support::project(&view, SIZE, hit.point);
                // Uncovered beside wall that was seen: read there, a texel or
                // two over.
                if got.distance(q) > BOUND {
                    let t = got - 0.5;
                    assert!(
                        (t - q).abs().max_element() <= 2.0 + BOUND && t == t.floor(),
                        "{q}: read at {got}"
                    );
                    let dir = support::ray(&view, SIZE, [t.x as u32, t.y as u32]);
                    let held = before
                        .cast(eye, dir)
                        .is_some_and(|h| (h.point.z + 6.0).abs() < 1e-6);
                    assert!(held, "{q}: read at {got}, the box");
                    beside += 1;
                    return (got, Some(true), false);
                }
                // Wall the box covered last frame (all four taps on it).
                let covered = (0..4u32).all(|i| {
                    let t = (got - 0.5).floor() + DVec2::new(f64::from(i & 1), f64::from(i >> 1));
                    let dir = support::ray(&view, SIZE, [t.x as u32, t.y as u32]);
                    before
                        .cast(eye, dir)
                        .is_some_and(|h| (h.point.z - 0.0).abs() < 1e-6)
                });
                let free = (0..4u32).all(|i| {
                    let t = (got - 0.5).floor() + DVec2::new(f64::from(i & 1), f64::from(i >> 1));
                    let dir = support::ray(&view, SIZE, [t.x as u32, t.y as u32]);
                    before
                        .cast(eye, dir)
                        .is_some_and(|h| (h.point.z + 6.0).abs() < 1e-6)
                });
                if covered {
                    uncovered += 1;
                }
                (
                    q,
                    if covered {
                        Some(false)
                    } else if free {
                        Some(true)
                    } else {
                        None
                    },
                    false,
                )
            }
        },
        |px, got| explain(&f, &view, &before, px, got),
    );
    println!("moving object: worst {worst} px, {uncovered} pixels uncovered");
    assert!(
        uncovered > 20 && beside > 20,
        "{uncovered}, {beside} beside the wall seen"
    );
    assert!(worst < BOUND, "{worst}");
}

/// For each pixel of what moves by itself in `after`: where its point was, and
/// the taps of the 2x2 that held it in `before`.
fn taps_of_the_moving(f: &mut Fixture, before: Vec<Quad>, after: Vec<Quad>) -> Vec<(DVec3, u32)> {
    let view = View::looking(DVec3::new(0.0, 1.0, 4.0), DVec3::new(0.0, 0.0, -1.0));
    f.draw(&Scene::new(before), &view, DVec3::ZERO);
    f.run(&[]);
    f.draw(&Scene::new(after), &view, DVec3::ZERO);
    f.run(&[]);
    pixels(f)
        .iter()
        .zip(&f.texels)
        .filter_map(|(t, texel)| Some((texel.hit?.previous?, t[2] as u32)))
        .collect()
}

/// A surface that comes at the camera or leaves it keeps its history however
/// fast: its motion says how deep it was.
#[test]
fn a_surface_that_changes_its_depth_fast_keeps_its_history() {
    let Some(gpu) = support::gpu() else { return };
    let wall = Quad::wall(DVec3::new(0.0, 1.0, -30.0), DVec2::new(60.0, 40.0));
    let plate = |z: f64, moved: DVec3| Quad {
        moved,
        ..Quad::wall(DVec3::new(0.0, 1.0, z), DVec2::new(0.6, 0.6))
    };
    // It is four metres away, and was up to six and as little as one.
    for step in [0.5, 2.0, -2.0, -3.0] {
        let mut f = fixture(gpu);
        let taps = taps_of_the_moving(
            &mut f,
            vec![wall, plate(-step, DVec3::ZERO)],
            vec![wall, plate(0.0, DVec3::new(0.0, 0.0, step))],
        );
        // Away from its edges, where the 2x2 reaches past it.
        let inner: Vec<_> = taps
            .iter()
            .filter(|(p, _)| p.x.abs() < 0.3 && (p.y - 1.0).abs() < 0.3)
            .collect();
        assert!(inner.len() > 20, "{} pixels", inner.len());
        let found = inner.iter().filter(|(_, taps)| *taps == 0xf).count();
        assert_eq!(found, inner.len(), "at {step} m a frame");
    }
}

/// What a moving surface was hidden behind is not its history, though it stood
/// only a fiftieth of the distance before it.
#[test]
fn a_moving_surface_takes_no_history_from_what_hid_it() {
    let Some(gpu) = support::gpu() else { return };
    let mut f = fixture(gpu);
    let post = Quad::wall(DVec3::new(-0.6, 1.0, 0.08), DVec2::new(0.5, 2.0));
    let plate = |x: f64, moved: DVec3| Quad {
        moved,
        ..Quad::wall(DVec3::new(x, 1.0, 0.0), DVec2::new(0.4, 0.6))
    };
    let step = DVec3::new(0.7, 0.0, 0.0);
    let taps = taps_of_the_moving(
        &mut f,
        vec![post, plate(-0.4, DVec3::ZERO)],
        vec![post, plate(-0.4 + step.x, step)],
    );
    // Seen now, behind the post before (well inside its edge).
    let hidden: Vec<_> = taps.iter().filter(|(p, _)| p.x < -0.35).collect();
    assert!(hidden.len() > 20, "{} pixels", hidden.len());
    assert!(hidden.iter().all(|(_, taps)| *taps == 0), "{hidden:?}");
}

#[test]
fn a_frame_origin_change_moves_no_pixel() {
    let Some(gpu) = support::gpu() else { return };
    let mut f = fixture(gpu);
    let scene = scene();
    // Far from the world's origin, as on a planet: the frame origin jumps
    // by whole cells between the frames while the camera holds still.
    let eye = DVec3::new(6_371_000.3, 3.0, 2.0);
    let scene = Scene::new(
        scene
            .quads
            .iter()
            .map(|q| Quad {
                centre: q.centre + DVec3::new(6_371_000.0, 0.0, 0.0),
                ..*q
            })
            .collect(),
    );
    let jitters = [DVec2::new(0.25, -0.125), DVec2::new(-0.375, 0.3125)];
    let origin = DVec3::new(6_370_816.0, 0.0, 0.0);
    f.draw(&scene, &camera(eye, jitters[0]), origin);
    f.run(&[]);
    let previous = camera(eye, jitters[0]);
    let now = camera(eye, jitters[1]);
    f.draw(&scene, &now, origin + DVec3::new(1024.0, 0.0, -2048.0));
    f.run(&[]);
    let worst = check(
        &f,
        |_, hit, got| {
            let (seen, _) = support::project(&previous, SIZE, hit.point);
            let p = history_place(
                seen,
                jitter_step(&previous, &now),
                got,
                hit,
                &previous,
                &scene,
            );
            (p, interior(&previous, got, hit, &scene), false)
        },
        |px, got| explain(&f, &previous, &scene, px, got),
    );
    println!("origin change: worst {worst} px");
    assert!(worst < BOUND, "{worst}");
}

/// A view's first frame has no previous one: nothing matches.
#[test]
fn a_first_frame_has_no_history() {
    let Some(gpu) = support::gpu() else { return };
    let mut f = fixture(gpu);
    f.draw(
        &scene(),
        &camera(DVec3::new(0.3, 3.0, 2.0), DVec2::ZERO),
        DVec3::ZERO,
    );
    f.run(&[]);
    for t in pixels(&f) {
        assert_eq!(t[2], 0.0);
        assert_eq!(t[3] as u32 & pixel_flags::HAS_PREVIOUS, 0);
    }
}

/// A camera cut starts the view over, as its first frame does: a still camera
/// that would keep every pixel keeps none, and the frame after has history
/// again.
#[test]
fn a_camera_cut_has_no_history() {
    let Some(gpu) = support::gpu() else { return };
    let mut f = fixture(gpu);
    let view = camera(DVec3::new(0.3, 3.0, 2.0), DVec2::ZERO);
    let has_previous = |f: &mut Fixture| {
        f.draw(&scene(), &view, DVec3::ZERO);
        f.run(&[]);
        pixels(f)
            .iter()
            .any(|t| t[3] as u32 & pixel_flags::HAS_PREVIOUS != 0)
    };
    assert!(!has_previous(&mut f));
    assert!(has_previous(&mut f));
    f.cuts += 1;
    assert!(!has_previous(&mut f), "a cut drops the history");
    assert!(has_previous(&mut f), "and the new shot builds its own");
}

/// Frames drawn at another size are no history: the first frame after a resize
/// keeps nothing, larger or smaller, and the one after it has history of the
/// new size again. A resize to the size a view has already changes nothing.
#[test]
fn a_resize_has_no_history() {
    let Some(gpu) = support::gpu() else { return };
    let mut f = fixture(gpu);
    let view = camera(DVec3::new(0.3, 3.0, 2.0), DVec2::ZERO);
    let kept = |f: &mut Fixture| {
        f.draw(&scene(), &view, DVec3::ZERO);
        f.run(&[]);
        let pixels = pixels(f);
        assert_eq!(pixels.len() as u32, f.size[0] * f.size[1]);
        pixels
            .iter()
            .filter(|t| t[3] as u32 & pixel_flags::HAS_PREVIOUS != 0)
            .count()
    };
    assert_eq!(kept(&mut f), 0);
    assert!(kept(&mut f) > 0);
    for size in [[144, 96], [48, 32]] {
        f.resize_to(fixture_of(gpu, size));
        assert_eq!(kept(&mut f), 0, "{size:?}: the old size's frame");
        assert!(kept(&mut f) > 0, "{size:?}: its own history");
    }
    f.resize_to(fixture_of(gpu, [48, 32]));
    assert!(kept(&mut f) > 0, "the same size keeps what there is");
}

/// The roughness a filter of reflected light keeps apart by is the sharpest
/// lobe's: a clear coat's where one lies over the base (here over the left
/// half of the image), the base's elsewhere and where no surface extension is
/// drawn. A sheen's spread, in the same fields, is no sharp lobe.
#[test]
fn a_clear_coat_s_roughness_guides_the_filters() {
    let Some(gpu) = support::gpu() else { return };
    let target = |format: wgpu::TextureFormat, texel: &dyn Fn(u32) -> Vec<u8>| {
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("surface extension"),
            size: wgpu::Extent3d {
                width: SIZE[0],
                height: SIZE[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let texels: Vec<u8> = (0..SIZE[0] * SIZE[1])
            .flat_map(|i| texel(i % SIZE[0]))
            .collect();
        gpu.queue.write_texture(
            texture.as_image_copy(),
            &texels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE[0] * format.block_copy_size(None).unwrap()),
                rows_per_image: None,
            },
            texture.size(),
        );
        texture.create_view(&Default::default())
    };
    // `SURFACE_FLAG_CLEARCOAT` and `SURFACE_FLAG_SHEEN` in the ORM's alpha, over
    // the fixture's roughness of 0.5; the lobes' strength 1 and
    // roughness 0.125, a ninth as r / (1 + r) (`surface_pack_lobes`).
    let ninth = 28u32;
    let coat = ninth as f32 / (255 - ninth) as f32;
    let orm = target(wgpu::TextureFormat::Rgba32Float, &|x| {
        let flags = if x < SIZE[0] / 2 { 32.0 } else { 16.0 };
        bytemuck::cast_slice(&[1.0f32, 0.5, 0.0, flags / 255.0]).to_vec()
    });
    let lobes = target(helio_frame_api::gbuffer::LOBES_FORMAT, &|_| {
        let strength = helio_frame_api::rays::stream::pack_radiance([1.0, 0.0, 0.0]);
        bytemuck::cast_slice(&[strength, ninth << 24]).to_vec()
    });
    for coated in [false, true] {
        let mut f = fixture(gpu);
        f.draw(
            &scene(),
            &camera(DVec3::new(0.3, 3.0, 2.0), DVec2::ZERO),
            DVec3::ZERO,
        );
        if coated {
            f.run(&[
                (helio_frame_api::gbuffer::ORM.name, &orm),
                (helio_frame_api::gbuffer::LOBES.name, &lobes),
            ]);
        } else {
            f.run(&[]);
        }
        let probe = probe(&f);
        let guides = support::read(gpu, &probe.normal_texture().expect("a frame ran"));
        for (i, (texel, guide)) in f.texels.iter().zip(&guides).enumerate() {
            if texel.hit.is_none() {
                continue;
            }
            let left = (i as u32 % SIZE[0]) < SIZE[0] / 2;
            let expected = if coated && left { coat } else { 0.5 };
            // The guide is a half float.
            assert!(
                (guide[3] - expected).abs() < 1e-4,
                "texel {i}, coated {coated}: {} for {expected}",
                guide[3]
            );
        }
    }
}

/// The face guide is the drawn surface's own normal wherever a pixel has a
/// neighbour on its surface along each axis, however a normal map bends the
/// shading normal (up to 40 degrees here) and however far the scene is.
#[test]
fn the_face_guide_is_the_surface_s_own_normal() {
    let Some(gpu) = support::gpu() else { return };
    let origin = DVec3::new(4096.0, 0.0, -8192.0);
    let mut bumped = scene();
    for q in &mut bumped.quads {
        q.centre += origin;
    }
    let bare = bumped.clone();
    bumped.bumps = Some(std::sync::Arc::new(|x: DVec3, n: DVec3| {
        n + DVec3::new((x.x * 31.0).sin(), (x.y * 37.0).sin(), (x.z * 29.0).sin()) * 0.45
    }));
    let mut f = fixture(gpu);
    let view = camera(origin + DVec3::new(0.3, 3.0, 2.0), DVec2::ZERO);
    f.draw(&bumped, &view, origin);
    f.run(&[]);
    let faces = support::read(gpu, &probe(&f).face_texture().expect("a frame ran"));
    let quad = |x: i64, y: i64| {
        let inside = x >= 0 && y >= 0 && x < i64::from(SIZE[0]) && y < i64::from(SIZE[1]);
        let i = (y * i64::from(SIZE[0]) + x) as usize;
        inside
            .then(|| f.texels[i].hit.as_ref().map(|h| h.quad))
            .flatten()
    };
    let (mut checked, mut worst) = (0, 1.0f64);
    for (i, face) in faces.iter().enumerate() {
        let p = [i as u32 % SIZE[0], i as u32 / SIZE[0]];
        let (x, y) = (i64::from(p[0]), i64::from(p[1]));
        let own = quad(x, y);
        let whole = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            .iter()
            .all(|(dx, dy)| quad(x + dx, y + dy) == own);
        if own.is_none() || !whole {
            continue;
        }
        let truth = bare
            .cast(view.eye, support::ray(&view, SIZE, p))
            .expect("the pixel's ray meets its surface")
            .normal;
        // `history_face`: octahedral, 16 bits an axis.
        let bits = face[0].to_bits();
        let e = [0, 16].map(|s| f64::from((bits >> s) as u16 as i16) / 32767.0);
        let z = 1.0 - e[0].abs() - e[1].abs();
        let fold = |a: f64, b: f64| (1.0 - b.abs()) * if a < 0.0 { -1.0 } else { 1.0 };
        let n = if z < 0.0 {
            DVec3::new(fold(e[0], e[1]), fold(e[1], e[0]), z)
        } else {
            DVec3::new(e[0], e[1], z)
        };
        worst = worst.min(n.normalize().dot(truth));
        checked += 1;
    }
    let worst = worst.min(1.0).acos().to_degrees();
    println!("face guide: {checked} pixels, the worst {worst:.3} degrees off");
    assert!(checked > 1000, "only {checked} pixels");
    assert!(worst < 1.0, "{worst} degrees");
}
