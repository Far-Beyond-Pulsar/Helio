//! The share of the display's resolution frames render at, by the upscaling
//! settings of [`RENDERER`](crate::RENDERER).

use crate::Resolved;

/// `tsr_quality` = `performance`.
pub const PERFORMANCE: f32 = 0.50;
/// `tsr_quality` = `balanced`.
pub const BALANCED: f32 = 0.67;
/// `tsr_quality` = `quality`.
pub const QUALITY: f32 = 0.75;
/// `tsr_quality` = `native`.
pub const NATIVE: f32 = 1.0;

/// What `rendering` (the values of [`RENDERER`](crate::RENDERER)) renders at.
/// `auto` is counted as off: the preset it takes is the scene's.
pub fn render_scale(rendering: &Resolved) -> f32 {
    match rendering.text("tsr_quality") {
        "performance" => PERFORMANCE,
        "balanced" => BALANCED,
        "quality" => QUALITY,
        "native" => NATIVE,
        _ => rendering.number("render_scale") as f32,
    }
}
