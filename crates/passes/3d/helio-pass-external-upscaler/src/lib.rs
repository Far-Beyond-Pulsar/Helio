//! An upscaler from outside the engine as one of Helio's
//! (`helio_frame_api::upscale`): a vendor's library that records its own
//! commands and keeps its own history.
//!
//! Such libraries read the same frame and differ in how they are called:
//!
//! - [`ExternalUpscalerPass`] turns the frame into what they read (motion for
//!   every texel without the camera's jitter, the jitter as the picture's
//!   shift, the reactive mask, when to forget the history) and publishes what
//!   they write.
//! - [`Evaluator`] is the library for one view. A plugin implements it and
//!   registers an [`ExternalUpscaler`] with the [`Engine`] it comes from.
//!
//! One runs in a graph that asks for it by name (`UpscalerChoice`) on a device
//! its engine supports. Otherwise the frame keeps Helio's own.
//!
//! `conformance` (a feature, for a plugin's tests) measures whether a library
//! upscales what it is handed.
//!
//! Cost: one full-screen draw at the render resolution (a depth read, a motion
//! read and a projection a texel) into an `Rg16Float` target, and the library.
//! The pass holds that target and the output picture.

use std::sync::Arc;

use helio_feature_api::{Feature, FeatureRegistrar};
use helio_frame_api::history::{self, Need};
use helio_frame_api::upscale::{CameraSampling, RegisterUpscaler, Upscaler, UpscalerChoice};

#[cfg(feature = "conformance")]
pub mod conformance;
mod pass;
pub use pass::ExternalUpscalerPass;

/// One frame of one view, ready for the library.
pub struct Frame<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    /// Scene-linear light times `pre_exposure`, at `render_size`.
    pub color: &'a wgpu::TextureView,
    /// What `color` holds light times, and `output` is to hold it times: a
    /// power of two near the exposure the picture is shown with
    /// (`helio_frame_api::color`). It differs from frame to frame, so a
    /// library that keeps a history of the colour has to be told.
    pub pre_exposure: f32,
    /// Reversed (1 near, 0 at infinity).
    pub depth: &'a wgpu::TextureView,
    /// Where each texel's surface was last frame minus where it is, in render
    /// pixels (y down), without jitter.
    pub motion: &'a wgpu::TextureView,
    /// How much of each texel must not accumulate, where a pass wrote any.
    pub reactive: Option<&'a wgpu::TextureView>,
    /// Storage and sampled, at `output_size`.
    pub output: &'a wgpu::TextureView,
    pub render_size: [u32; 2],
    pub output_size: [u32; 2],
    /// `render_size` moves by itself, to stay in a frame budget, and is not one
    /// the user chose: a library made for a size keeps the one it has while
    /// that takes this size.
    pub follows_budget: bool,
    /// How far the jitter moved the picture, in render pixels (y down).
    pub jitter: [f32; 2],
    /// Nothing of the last frame is to be used.
    pub reset: bool,
    /// Since the last frame.
    pub seconds: f32,
    /// The near plane's distance; there is no far plane.
    pub near: f32,
    /// The vertical field of view, in radians.
    pub fov_y: f32,
}

/// The library for one view, with that view's history.
pub trait Evaluator: Send + Sync {
    /// Commands that write all of `frame.output`, for the graph to submit in
    /// order after what this frame has drawn so far. An error leaves the frame
    /// to be stretched instead; the evaluator is not asked again.
    fn evaluate(&mut self, frame: &Frame<'_>) -> Result<Vec<wgpu::CommandBuffer>, String>;
}

/// Where the evaluators come from.
pub trait Engine: Send + Sync {
    /// Whether the library runs on this device. Asked at every graph build
    /// that names it.
    fn supports(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool;
    /// The library for one more view.
    fn evaluator(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Box<dyn Evaluator>, String>;
}

/// An upscaler from outside the engine, as a feature.
#[derive(Clone)]
pub struct ExternalUpscaler {
    /// What [`UpscalerChoice`] names.
    pub id: &'static str,
    /// Its pass's name, in the profiler and the log.
    pub name: &'static str,
    pub engine: Arc<dyn Engine>,
}

impl Feature for ExternalUpscaler {
    fn id(&self) -> &'static str {
        self.id
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.upscaler(self.upscaler());
    }
}

impl ExternalUpscaler {
    /// For graphs of one flat view that ask for it by name: a headset's eyes
    /// keep Helio's, and the library is not loaded for a project that did not
    /// choose it.
    pub fn upscaler(&self) -> Upscaler {
        let (id, name, engine, runs) =
            (self.id, self.name, self.engine.clone(), self.engine.clone());
        Upscaler {
            id,
            supports: Arc::new(move |env| {
                !env.frame.xr
                    && env
                        .setting::<UpscalerChoice>()
                        .is_some_and(|choice| choice.asks_for(id))
                    && runs.supports(env.device, env.queue)
            }),
            build: Arc::new(move |build| {
                if !history::request(build, Need::Reprojection)? {
                    return Err("it needs the frame's history, which the spine publishes".into());
                }
                let frame = build.env.frame;
                let evaluator = engine.evaluator(build.env.device, build.env.queue)?;
                build.graph.add_pass(Box::new(ExternalUpscalerPass::new(
                    build.env.device,
                    name,
                    [frame.width, frame.height],
                    evaluator,
                )));
                Ok(())
            }),
        }
    }
}

/// What these libraries reconstruct from: a Halton (2, 3) sequence long enough
/// that every output pixel is sampled eight times (at least 32 frames), and
/// textures read a level sharper than the output's.
pub const SAMPLING: CameraSampling = CameraSampling {
    jitter: halton_jitter,
    texture_bias: -1.0,
};
/// Frames before the jitter repeats at a render scale.
pub fn jitter_phases(scale: f32) -> u32 {
    let ratio = 1.0 / scale.clamp(0.1, 1.0);
    ((8.0 * ratio * ratio).ceil() as u32).max(32)
}

fn halton_jitter(frame: u64, scale: f32) -> [f32; 2] {
    let index = (frame % u64::from(jitter_phases(scale))) as u32 + 1;
    [2, 3].map(|base| halton(index, base) - 0.5)
}

fn halton(mut index: u32, base: u32) -> f32 {
    let (mut share, mut sum) = (1.0, 0.0);
    while index > 0 {
        share /= base as f32;
        sum += share * (index % base) as f32;
        index /= base;
    }
    sum
}
