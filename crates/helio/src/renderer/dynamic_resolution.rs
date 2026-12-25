//! Dynamic resolution: the render scale that keeps the GPU inside the host's
//! frame budget ([`Renderer::set_frame_budget`](super::Renderer::set_frame_budget)),
//! for [`TsrQuality::Dynamic`](helio_settings::upscale::TsrQuality).
//!
//! The scale moves along a ladder of scales a fifth to a quarter of the
//! pixels apart, not freely: the graph resizes in place and keeps drawing,
//! but its histories at the internal resolution start again there, so a step
//! has to be worth taking. It goes down as soon as a
//! quarter of the recent frames miss the budget, straight to the step where
//! they should fit, and up one step at a time, after a longer look, when the
//! next one's pixels fit as well. Both predict with all of the time taken to
//! be per pixel. That overstates what a step up costs, and understates what is
//! left after a step down, which the next look corrects.

use std::collections::VecDeque;

/// The scales, by step. Next to each other they are 19 to 25 % of the pixels
/// apart; the presets' are among them, but for Ultra Performance's third,
/// which is a choice of its own: the ladder ends at half.
const SCALES: [f32; 8] = [0.5, 0.55, 0.6, 0.67, 0.75, 0.82, 0.9, 1.0];
/// The share of the budget a step is chosen to fill: the rest is for what
/// the graph's own time leaves out (the host's drawing, presentation) and
/// for frames above the typical one.
const FILL: f32 = 0.9;
/// Frames looked at before going down, and before going up: a fifth of a
/// second and one and a half at 165 frames a second.
const DOWN_FRAMES: usize = 32;
const UP_FRAMES: usize = 256;
/// The first frames at a step: they rebuild histories, and the times of the
/// ones before it still arrive.
const SETTLE_FRAMES: usize = 8;

/// The controller of one renderer.
#[derive(Debug, Clone)]
pub(crate) struct DynamicResolution {
    step: usize,
    /// GPU frame times at this step, milliseconds, oldest first; at most
    /// [`UP_FRAMES`].
    times: VecDeque<f32>,
    settle: usize,
    /// The measured frame last looked at: its graph's profiler and its index.
    seen: Option<(u64, u64)>,
}

impl DynamicResolution {
    /// Starting at the ladder's step nearest `scale`.
    pub(crate) fn starting_at(scale: f32) -> Self {
        let distance = |step: &usize| (SCALES[*step] - scale).abs();
        let step = (0..SCALES.len())
            .min_by(|a, b| distance(a).total_cmp(&distance(b)))
            .expect("the ladder has steps");
        Self {
            step,
            times: VecDeque::with_capacity(UP_FRAMES),
            settle: SETTLE_FRAMES,
            seen: None,
        }
    }

    pub(crate) fn scale(&self) -> f32 {
        SCALES[self.step]
    }

    /// Takes the GPU time of `frame`, if it is not the one last given, and
    /// returns the scale to move to when the step changes. `frame` names the
    /// graph's profiler and the frame's index, so a graph swapped in starts
    /// a new look.
    pub(crate) fn observe(
        &mut self,
        frame: (u64, u64),
        gpu_ms: f32,
        budget_ms: f32,
    ) -> Option<f32> {
        if self.seen == Some(frame) || !gpu_ms.is_finite() {
            return None;
        }
        if self.seen.is_none_or(|(graph, _)| graph != frame.0) {
            self.restart();
        }
        self.seen = Some(frame);
        if self.settle > 0 {
            self.settle -= 1;
            return None;
        }
        if self.times.len() == UP_FRAMES {
            self.times.pop_front();
        }
        self.times.push_back(gpu_ms);
        let step = self.next_step(budget_ms);
        if step == self.step {
            return None;
        }
        self.step = step;
        self.restart();
        Some(self.scale())
    }

    fn restart(&mut self) {
        self.times.clear();
        self.settle = SETTLE_FRAMES;
    }

    fn next_step(&self, budget_ms: f32) -> usize {
        let pixels = |step: usize| (SCALES[step] / self.scale()).powi(2);
        if let Some(ms) = self.typical(DOWN_FRAMES) {
            if ms > budget_ms {
                return (0..self.step)
                    .rev()
                    .find(|&step| ms * pixels(step) <= budget_ms * FILL)
                    .unwrap_or(0);
            }
        }
        let above = self.step + 1;
        match self.typical(UP_FRAMES) {
            Some(ms) if above < SCALES.len() && ms * pixels(above) <= budget_ms * FILL => above,
            _ => self.step,
        }
    }

    /// The time three of four of the last `frames` frames stay under, once
    /// there are that many.
    fn typical(&self, frames: usize) -> Option<f32> {
        let from = self.times.len().checked_sub(frames)?;
        let mut times: Vec<f32> = self.times.range(from..).copied().collect();
        let at = frames * 3 / 4;
        Some(*times.select_nth_unstable_by(at, f32::total_cmp).1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUDGET: f32 = 1000.0 / 165.0;

    /// Runs `frames` frames of a scene that costs `fixed` ms and `full` ms
    /// more at scale 1; the steps it took.
    fn run(d: &mut DynamicResolution, frames: usize, cost: impl Fn(usize, f32) -> f32) -> Vec<f32> {
        let start = d.seen.map_or(0, |(_, frame)| frame + 1);
        let mut steps = Vec::new();
        for frame in 0..frames {
            let ms = cost(frame, d.scale());
            steps.extend(d.observe((0, start + frame as u64), ms, BUDGET));
        }
        steps
    }

    fn scene(fixed: f32, full: f32) -> impl Fn(usize, f32) -> f32 {
        move |_, scale| fixed + full * scale * scale
    }

    #[test]
    fn a_heavy_scene_ends_inside_the_budget_and_stays_there() {
        let cost = scene(0.8, 14.0);
        let mut d = DynamicResolution::starting_at(0.75);
        assert!(cost(0, d.scale()) > BUDGET);
        let steps = run(&mut d, 600, &cost);
        assert!(!steps.is_empty() && steps.len() <= 2, "{steps:?}");
        assert!(cost(0, d.scale()) <= BUDGET, "{}", d.scale());
        assert!(run(&mut d, 5000, &cost).is_empty());
    }

    #[test]
    fn a_light_scene_climbs_to_every_pixel() {
        let mut d = DynamicResolution::starting_at(0.75);
        let steps = run(&mut d, 2000, scene(0.5, 3.0));
        assert_eq!(steps, [0.82, 0.9, 1.0]);
    }

    #[test]
    fn every_cost_settles_on_one_step() {
        // Four long looks: more than the steps up from the start. A
        // steady cost that fills one more without a move never moves again.
        let settles = SCALES.len() * (SETTLE_FRAMES + UP_FRAMES) / 2;
        let look = SETTLE_FRAMES + UP_FRAMES + 1;
        for tenths in (0..300).step_by(3) {
            for fixed in [0.0, 1.0, 3.0, 5.5] {
                let cost = scene(fixed, tenths as f32 / 10.0);
                let mut d = DynamicResolution::starting_at(0.75);
                run(&mut d, settles, &cost);
                assert!(
                    run(&mut d, look, &cost).is_empty(),
                    "fixed {fixed} full {tenths}/10 keeps moving"
                );
                let fits = cost(0, d.scale()) <= BUDGET;
                assert!(fits || d.scale() == SCALES[0]);
            }
        }
    }

    #[test]
    fn a_few_slow_frames_move_nothing() {
        let mut d = DynamicResolution::starting_at(0.75);
        let steps = run(&mut d, 3000, |frame, _| {
            if frame % 8 == 0 {
                4.0 * BUDGET
            } else {
                0.8 * BUDGET
            }
        });
        assert!(steps.is_empty(), "{steps:?}");
    }

    #[test]
    fn one_measurement_counts_once() {
        let mut d = DynamicResolution::starting_at(0.75);
        for _ in 0..1000 {
            assert_eq!(d.observe((0, 7), 100.0, BUDGET), None);
        }
    }

    #[test]
    fn the_presets_scales_are_steps() {
        use helio_settings::upscale::TsrQuality;
        for quality in TsrQuality::ALL {
            if quality == TsrQuality::UltraPerformance {
                continue;
            }
            let scale = quality.render_scale();
            assert_eq!(DynamicResolution::starting_at(scale).scale(), scale);
        }
    }
}
