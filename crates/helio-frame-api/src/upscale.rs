//! The upscaler contract: whatever turns the frame's jittered colour at the
//! render resolution into a stable one at the output's.
//!
//! An upscaler is a temporal resolve: it reads the frame's colour, depth,
//! motion and reactive mask ([`UpscalePorts`]), keeps a history of its own at
//! the output resolution and publishes the colour chain's next link. A feature
//! registers one ([`RegisterUpscaler`]); the frame's anti-aliasing adds the
//! one [`chosen`], and nothing else names it:
//!
//! - **The choice** is [`UpscalerChoice`]: the first of the ones it asks for
//!   that is registered and supports the graph. Without any, it is the first
//!   registered that supports it: Helio's own (`helio-pass-tsr`), which runs
//!   anywhere.
//! - **The resolution** is the renderer's
//!   (`helio_settings::upscale`): an upscaler reads what it is given.
//! - **The camera** follows the running upscaler: its projection jitter and
//!   how much sharper than the render resolution textures are read are the
//!   upscaler's ([`CameraSampling`]), offered with its [`UpscaleControl`]
//!   under [`CONTROL`]. A pass that needs the jitter says so
//!   (`RenderPass::requires_camera_jitter`).
//!
//! Cost: one upscaler a graph. The registered ones that were not chosen add
//! no pass and hold nothing.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use helio_core::graph::ports::{Buffer, Contract, Io, Port, Ports, Texture, Value};
use helio_feature_api::{BuildEnv, FeatureRegistrar, NodeBuild};

use crate::{color, gbuffer, history};

/// What an upscaler reads and writes.
#[derive(Clone, Copy)]
pub struct UpscalePorts {
    /// The scene colour at the render resolution, scene-linear.
    pub color: Port<Texture>,
    /// The next link of the chain, at the output resolution.
    pub out: Port<Texture>,
    pub depth: Port<Texture>,
    /// Each texel's motion, where the graph's geometry writes it; without it
    /// the reprojection's camera motion.
    pub velocity: Port<Texture>,
    /// Coverage that must not accumulate. Written only in frames whose writers
    /// have content (water, transparency a lighting model leaves to the
    /// resolve).
    pub reactive: Port<Texture>,
    pub reprojection: Port<Buffer>,
    pub control: Port<Value<UpscaleControl>>,
}

impl Ports for UpscalePorts {
    fn declare(io: &mut Io) -> Self {
        let color = io.read(color::SCENE_COLOR.name, color::SCENE_COLOR);
        io.any_extent();
        let out = io.publish("upscaled_color", color::SCENE_COLOR_OUTPUT);
        io.bypass(color, out);
        Self {
            color,
            out,
            depth: io.read("depth", gbuffer::DEPTH),
            velocity: io.optional(gbuffer::VELOCITY.name, gbuffer::VELOCITY),
            reactive: io.optional(color::REACTIVE_MASK.name, color::REACTIVE_MASK),
            reprojection: io.read(history::REPROJECTION.name, history::REPROJECTION),
            control: io.offer("control", CONTROL),
        }
    }
}

/// How the camera samples the scene for an upscaler. The default is what
/// Helio's temporal passes reconstruct from.
#[derive(Clone, Copy, Debug)]
pub struct CameraSampling {
    /// The projection's offset in render pixels, each axis in `-0.5..0.5`, on
    /// a frame rendered at a scale (render width over output width).
    pub jitter: fn(frame: u64, scale: f32) -> [f32; 2],
    /// Levels added to `log2(scale)`, the bias at which a render pixel reads
    /// the texture level an output pixel would: negative is sharper.
    pub texture_bias: f32,
}

impl Default for CameraSampling {
    fn default() -> Self {
        Self {
            jitter: |frame, _| helio_core::temporal::r1_r2_jitter(frame),
            texture_bias: 0.0,
        }
    }
}

/// What a host controls of the running upscaler ([`CONTROL`]), and the camera
/// it asks for. The XR eyes of one pass share it.
#[derive(Clone)]
pub struct UpscaleControl(Arc<ControlState>);

struct ControlState {
    sampling: CameraSampling,
    /// History frames still and moving, filter sigma, sharpening.
    tuning: Mutex<[f32; 4]>,
    /// Fraction of history confidence dropped per frame (f32 bits).
    reactivity: AtomicU32,
    /// Counts `reset_history` calls.
    resets: AtomicU32,
    follows_budget: AtomicBool,
}

impl UpscaleControl {
    /// The control of an upscaler that reconstructs from `sampling`.
    pub fn new(sampling: CameraSampling) -> Self {
        Self(Arc::new(ControlState {
            sampling,
            tuning: Mutex::new([64.0, 2.0, 0.4, 1.0]),
            reactivity: AtomicU32::new(0f32.to_bits()),
            resets: AtomicU32::new(0),
            follows_budget: AtomicBool::new(false),
        }))
    }

    pub fn sampling(&self) -> CameraSampling {
        self.0.sampling
    }

    /// Discards all temporal history, on the next frame.
    pub fn reset_history(&self) {
        self.0.resets.fetch_add(1, Ordering::Relaxed);
    }

    /// The fraction of history that a frame's sample drops where history
    /// disagrees with it, `0` (none, the default) to `1` (the current frame
    /// alone, whether it disagrees or not).
    pub fn set_reactivity(&self, factor: f32) {
        self.0
            .reactivity
            .store(factor.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    /// History length in frames while still and at speed, the reconstruction
    /// filter's sigma in output pixels, and the sharpening's share. An
    /// upscaler reads the ones it has.
    pub fn set_tuning(&self, history: f32, moving: f32, sigma: f32, sharpening: f32) {
        let history = history.clamp(2.0, 256.0);
        *self.0.tuning.lock().unwrap() = [
            history,
            moving.clamp(1.0, history),
            sigma.clamp(0.2, 1.0),
            sharpening.clamp(0.0, 1.0),
        ];
    }

    /// The values of [`Self::set_tuning`], in its order.
    pub fn tuning(&self) -> [f32; 4] {
        *self.0.tuning.lock().unwrap()
    }

    pub fn reactivity(&self) -> f32 {
        f32::from_bits(self.0.reactivity.load(Ordering::Relaxed))
    }

    /// Whether the render scale follows a frame budget, and so moves by itself,
    /// or is the one the user chose.
    pub fn set_follows_budget(&self, follows: bool) {
        self.0.follows_budget.store(follows, Ordering::Relaxed);
    }

    /// The value of [`Self::set_follows_budget`]. An upscaler that is made for
    /// a scale keeps the one it has, and its history, while this holds.
    pub fn follows_budget(&self) -> bool {
        self.0.follows_budget.load(Ordering::Relaxed)
    }

    /// How often [`Self::reset_history`] was called: an upscaler starts again
    /// when it has not seen the last one.
    pub fn resets(&self) -> u32 {
        self.0.resets.load(Ordering::Relaxed)
    }
}

/// The handle to the graph's [`UpscaleControl`]: `None` from
/// `RenderGraph::offered` in a graph without an upscaler.
pub const CONTROL: Contract<Value<UpscaleControl>> =
    Contract::<Value<UpscaleControl>>::value("upscale_control", "helio.upscale.control");

/// Adds an upscaler's passes, which take [`UpscalePorts`].
pub type UpscaleBuild = Arc<dyn Fn(&mut NodeBuild<'_, '_>) -> Result<(), String> + Send + Sync>;

/// Whether an upscaler runs in a graph.
pub type SupportsFn = Arc<dyn Fn(&BuildEnv<'_>) -> bool + Send + Sync>;

/// An upscaler (module docs).
#[derive(Clone)]
pub struct Upscaler {
    /// What [`UpscalerChoice`] names (`helio.tsr`).
    pub id: &'static str,
    /// Whether it runs in this graph (its device, its view).
    pub supports: SupportsFn,
    pub build: UpscaleBuild,
}

/// The upscalers a graph's builder asks for, by id and in order: a setting of
/// the build environment. Each one is asked by who registers it, and several
/// vendors' can be, so that each card gets what runs on it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UpscalerChoice(Vec<&'static str>);

impl UpscalerChoice {
    /// Asks for `id` before the others: one made for some cards alone.
    pub fn prefer(&mut self, id: &'static str) {
        self.0.retain(|asked| *asked != id);
        self.0.insert(0, id);
    }

    /// Asks for `id` where none of the others runs: one made for any card.
    pub fn otherwise(&mut self, id: &'static str) {
        self.0.retain(|asked| *asked != id);
        self.0.push(id);
    }

    pub fn asks_for(&self, id: &str) -> bool {
        self.0.contains(&id)
    }
}

#[derive(Default)]
struct Upscalers(Vec<Upscaler>);

/// What a feature registers its upscaler through.
pub trait RegisterUpscaler {
    /// Registers `upscaler` for every graph built with this feature.
    fn upscaler(&mut self, upscaler: Upscaler);
}

impl RegisterUpscaler for FeatureRegistrar<'_> {
    fn upscaler(&mut self, upscaler: Upscaler) {
        self.prepare(Arc::new(move |env| offer(env, upscaler.clone())));
    }
}

/// Offers `upscaler` to the graph being built ([`RegisterUpscaler`] does it
/// for a feature; a test or a host without features calls it directly).
pub fn offer(env: &mut BuildEnv<'_>, upscaler: Upscaler) {
    env.shared(Upscalers::default).0.push(upscaler);
}

/// The upscaler this graph resolves with (module docs, "The choice"). One is
/// asked whether it runs only once those before it do not.
pub fn chosen(env: &mut BuildEnv<'_>) -> Option<Upscaler> {
    let registered = env.shared(Upscalers::default).0.clone();
    let choice = env.setting::<UpscalerChoice>().cloned().unwrap_or_default();
    let asked = choice
        .0
        .iter()
        .filter_map(|id| registered.iter().find(|upscaler| upscaler.id == *id));
    let others = registered
        .iter()
        .filter(|upscaler| !choice.asks_for(upscaler.id));
    let found = asked
        .chain(others)
        .find(|upscaler| (upscaler.supports)(env))?;
    if !choice.0.is_empty() && !choice.asks_for(found.id) {
        log::warn!("{} draws: none of {:?} runs here", found.id, choice.0);
    }
    Some(found.clone())
}

/// Adds the passes of the upscaler this graph resolves with here.
pub fn add(build: &mut NodeBuild<'_, '_>) -> Result<(), String> {
    let upscaler = chosen(build.env).ok_or("no upscaler registered runs in this graph")?;
    (upscaler.build)(build).map_err(|e| format!("the upscaler `{}`: {e}", upscaler.id))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn upscaler(id: &'static str, supports: bool) -> Upscaler {
        Upscaler {
            id,
            supports: Arc::new(move |_| supports),
            build: Arc::new(|_| Ok(())),
        }
    }

    #[test]
    fn the_choice_is_the_first_asked_that_runs_else_the_first_that_does() {
        crate::test_env::with_env(|env| {
            let id = |env: &mut BuildEnv<'_>| chosen(env).map(|u| u.id);
            assert_eq!(id(env), None);
            offer(env, upscaler("elsewhere", false));
            offer(env, upscaler("own", true));
            offer(env, upscaler("vendor", true));
            assert_eq!(id(env), Some("own"));
            let mut choice = UpscalerChoice::default();
            for missing in ["elsewhere", "nowhere"] {
                choice.prefer(missing);
                env.insert_setting(choice.clone());
                assert_eq!(id(env), Some("own"), "{missing}");
            }
            choice.otherwise("vendor");
            env.insert_setting(choice.clone());
            assert_eq!(id(env), Some("vendor"));
            offer(env, upscaler("card's", true));
            choice.prefer("card's");
            env.insert_setting(choice);
            assert_eq!(id(env), Some("card's"));
        });
    }

    #[test]
    fn a_control_keeps_the_camera_and_the_tuning_it_was_given() {
        let control = UpscaleControl::new(CameraSampling {
            jitter: |frame, scale| [frame as f32, scale],
            texture_bias: -1.0,
        });
        assert_eq!((control.sampling().jitter)(3, 0.5), [3.0, 0.5]);
        assert_eq!(control.sampling().texture_bias, -1.0);
        control.set_tuning(8.0, 32.0, 0.0, 2.0);
        assert_eq!(control.tuning(), [8.0, 8.0, 0.2, 1.0]);
        control.reset_history();
        assert_eq!(control.clone().resets(), 1);
    }
}
