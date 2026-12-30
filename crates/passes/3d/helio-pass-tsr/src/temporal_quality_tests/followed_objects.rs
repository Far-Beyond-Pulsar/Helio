//! An object that moves with the camera: what a chase camera's vehicle is.
//! The fixture's camera flies forward, and the picture flies ahead of it at
//! the same distance and writes motion vectors, so the camera's motion alone
//! says that it was farther away last frame than it was.

use super::*;

/// World units a frame. The surface is 3 away, so the depth expected of it
/// from the camera's motion is off by more than the resolve's tolerance.
const FLIGHT: f32 = 0.05;

fn flying(quality: TsrQuality) -> Option<Fixture> {
    let mut fixture = Fixture::new(quality, [128, 128])?;
    fixture.flight = FLIGHT;
    Some(fixture)
}

/// It must keep its history: taken as uncovered, it was drawn from one raw
/// sample every frame.
#[test]
fn an_object_the_camera_follows_is_as_smooth_as_a_still_one() {
    for quality in [TsrQuality::Native, TsrQuality::Quality] {
        let Some(fixture) = flying(quality) else {
            return;
        };
        let m = still_metrics_of(fixture, Content::DETAIL);
        println!(
            "TSR {quality:?}: followed flicker {:.5} (edges {:.5}, input {:.5}) mean |dL|/frame, error vs truth {:.5}",
            m.flicker, m.edge_flicker, m.input_flicker, m.error
        );
        // The limits of `still_jittered_wires_do_not_flicker`.
        assert!(
            m.flicker < 0.001,
            "{quality:?}: a followed object flickers: {:.5} mean |dL| per frame",
            m.flicker
        );
        assert!(
            m.error < 0.023,
            "{quality:?}: a followed object strays from ground truth (blur?): {:.5}",
            m.error
        );
    }
}

/// The trail pixels a frame of a bar `width` output pixels wide without motion
/// vectors, passing at `speed` output pixels a frame foliage that the camera
/// follows.
fn passing_trail_pixels(quality: TsrQuality, width: f32, speed: f32) -> Option<f32> {
    let mut fixture = flying(quality)?;
    let mut plain = flying(quality)?;
    let px = world_per_pixel(fixture.output);
    const WARMUP: usize = 32;
    let measured = ((100.0 / speed) as usize).min(32);
    let mut trails = 0;
    for frame in 0..WARMUP + measured {
        let bar = -0.9 + frame.saturating_sub(WARMUP) as f32 * speed * px;
        let output = fixture.frame(Content {
            bar: Some(bar),
            bar_width: width,
            ..Content::FOLIAGE
        });
        let without = plain.frame(Content::FOLIAGE);
        if frame >= WARMUP {
            trails += lit_trail_pixels(&output, &without, (bar + 1.0) / px, width);
        }
    }
    Some(trails as f32 / measured as f32)
}

/// The bar leaves just the depth of what it uncovers, so only the box and the
/// change detectors can drop its light: a thin-feature lock that spared it
/// left 9 px (Native) and 49 px (Balanced) a frame.
#[test]
fn a_followed_object_keeps_no_trail_of_what_it_passes() {
    for quality in [TsrQuality::Native, TsrQuality::Balanced] {
        for speed in [1.0, 2.0, 4.0] {
            let Some(trails) = passing_trail_pixels(quality, 6.0, speed) else {
                return;
            };
            println!("TSR {quality:?}: bar passing a followed object at {speed} px/frame, trails {trails:.1} px/frame");
            assert!(
                trails <= 6.0,
                "{quality:?}: a bar passing a followed object at {speed} px/frame trails {trails:.1} px per frame"
            );
        }
    }
}
