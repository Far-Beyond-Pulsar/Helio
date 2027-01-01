//! Lit bevels thinner than a pixel on dark metal (Pulsar-Native#2462): a frame's
//! one sample a pixel hits them now and then, at full brightness, and what is
//! left of that in the picture shows as white dots.

use super::*;

const BEVELS: Content = Content {
    bevels: true,
    ..Content::DETAIL
};

/// Luminance as a display shows it, of 255.
fn shown(l: f32) -> f32 {
    255.0 * display(l.max(0.0)).powf(1.0 / 2.2)
}

/// The dots of a picture as #2462 counts them: at least 40 of 255, and at
/// least 16 brighter than all eight neighbours.
fn dots(picture: &[f32], width: usize) -> usize {
    let height = picture.len() / width;
    let mut count = 0;
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let here = shown(picture[y * width + x]);
            let around = (0..9)
                .filter(|i| *i != 4)
                .map(|i| shown(picture[(y + i / 3 - 1) * width + x + i % 3 - 1]));
            count += usize::from(here >= 40.0 && here >= around.fold(0.0, f32::max) + 16.0);
        }
    }
    count
}

/// In a still view history averages the hits to the light the bevel gives its
/// pixels: no more dots are left than the exact picture has.
#[test]
fn still_bevels_leave_no_dots() {
    for quality in [TsrQuality::Native, TsrQuality::Quality] {
        let Some(mut fixture) = Fixture::new(quality, [128, 128]) else {
            return;
        };
        let truth = dots(&fixture.reference(BEVELS), 128);
        const MEASURED: usize = 8;
        let (mut left, mut input) = (0, 0);
        for frame in 0..128 + MEASURED {
            let output = fixture.frame(BEVELS);
            if frame >= 128 {
                left += dots(&output, 128);
                let raw: Vec<f32> = fixture.read(&fixture.color).iter().map(luma).collect();
                input += dots(&raw, fixture.internal[0] as usize);
            }
        }
        let [left, input] = [left, input].map(|n| n as f32 / MEASURED as f32);
        println!("TSR {quality:?}: {left} dots a frame on thin bevels, {input} in the input, {truth} in the exact picture");
        assert!(
            left < 1.3 * truth as f32,
            "{quality:?}: {left} dots a frame, {truth} in the exact picture"
        );
    }
}
