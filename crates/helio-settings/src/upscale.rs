//! The share of the display's resolution frames render at, by the upscaling
//! settings of [`RENDERER`](crate::RENDERER).

use crate::Resolved;

/// `tsr_quality` = `ultra_performance`: a ninth of the pixels.
pub const ULTRA_PERFORMANCE: f32 = 1.0 / 3.0;
/// `tsr_quality` = `performance`.
pub const PERFORMANCE: f32 = 0.50;
/// `tsr_quality` = `balanced`.
pub const BALANCED: f32 = 0.67;
/// `tsr_quality` = `quality`.
pub const QUALITY: f32 = 0.75;
/// `tsr_quality` = `native`.
pub const NATIVE: f32 = 1.0;
/// `tsr_quality` = `auto`: the `balanced` preset, four fifths of the pixels the
/// render scale's default draws without a temporal resolve, which pays for the
/// resolve.
pub const AUTOMATIC: f32 = BALANCED;
/// `tsr_quality` = `dynamic`, before the first frames are measured.
pub const DYNAMIC_START: f32 = AUTOMATIC;

/// What `rendering` (the values of [`RENDERER`](crate::RENDERER)) renders at:
/// under `dynamic`, what it starts at.
pub fn render_scale(rendering: &Resolved) -> f32 {
    match rendering.text("tsr_quality") {
        "ultra_performance" => ULTRA_PERFORMANCE,
        "performance" => PERFORMANCE,
        "balanced" => BALANCED,
        "quality" => QUALITY,
        "native" => NATIVE,
        "auto" => AUTOMATIC,
        "dynamic" => DYNAMIC_START,
        _ => rendering.number("render_scale") as f32,
    }
}
