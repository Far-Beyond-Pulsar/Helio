//! The frame's denoiser contract: one way for every noisy signal (the
//! pixels' indirect diffuse and traced reflections; visibility in r5) to be
//! filtered, by whichever denoiser the frame has (`docs/architecture/
//! rendering.md`, section 5).
//!
//! A **producer** describes its [`Signal`] (its kind, the block of pixels
//! one traced sample stands for, what it says of light that changes), writes its
//! inputs each frame under the signal's resource names, and calls
//! [`filter`] right after the passes that write them. A **denoiser** (a
//! feature: `helio-pass-denoise`, a vendor's reconstruction later) registers
//! once ([`RegisterDenoiser::denoiser`]); [`filter`] adds its passes there,
//! as `rays::stream::trace` adds the tracers'. With none registered the
//! signal passes through: [`Filtered`] names the producer's own inputs, at
//! their traced resolution, so a producer needs no denoiser to build.
//!
//! **Irradiance** ([`SignalKind::Irradiance`]): the
//! light arriving at a surface from its hemisphere, as first-order harmonics
//! of its luminance and two chroma terms. A sample of incident light gives
//! `c = L cos / pdf` (an unbiased irradiance estimate at the traced normal
//! `n0`, as RGB) from direction `w`; the producer writes, summed over its
//! samples of a traced pixel ([`IRRADIANCE_SNIPPET`]'s
//! `denoise_irradiance_add`):
//!
//! | input | format | x | y | z | w |
//! |---|---|---|---|---|---|
//! | 0 | `Rgba16Float` | luminance `Y(c)` | chroma `Co(c)` | chroma `Cg(c)` | hit distance (m; past `f16::MAX` or infinite: none) |
//! | 1 | `Rgba16Float` | `Y(c) w.x` | `Y(c) w.y` | `Y(c) w.z` | confidence in [0, 1] ([`Signal::confidence`]), or the light's change ([`Signal::change`]) |
//!
//! (YCoCg: `Y = (r + 2g + b) / 4`, `Co = (r - b) / 2`, `Cg = (-r + 2g - b)
//! / 4`.) The denoiser turns a sample into the linear irradiance
//! `E(n) = a + b . n` exact at `n0` (`b` = 3/4 of the luminance-weighted direction:
//! the first-order harmonics' cosine convolution over a uniformly lit
//! hemisphere; `a = Y - b . n0`), so samples traced at other normals
//! average and a pixel takes its light by its own normal. Its output, at
//! the internal resolution:
//!
//! | output | format | x | y | z | w |
//! |---|---|---|---|---|---|
//! | 0 | `Rgba16Float` | `a` | `Co / Y` | `Cg / Y` | the samples' worth `N` behind the estimate (below 0: no light yet) |
//! | 1 | `Rgba16Float` | `b.x` | `b.y` | `b.z` | 1 / hit distance (harmonic mean) |
//!
//! read with `denoise_irradiance(out0, out1, normal)` (RGB irradiance). A
//! pass-through signal is read with `denoise_irradiance_input(in0, in1,
//! normal0, normal)`.
//!
//! **A short estimate leans on a prior.** `N` counts the producer's samples
//! (a traced pixel's estimate is one, whatever it summed) the output rests
//! on: its history's and its neighbours'. An estimate is settled at
//! [`SETTLED_SAMPLES`]; short of it (a disocclusion, a view that turned,
//! detail the camera's jitter moves under a pixel every frame) one heavy
//! tailed sample shows nearly in full. A reader that holds a low-variance
//! estimate of the same quantity, its **prior** (the GI probes' irradiance
//! for indirect diffuse; for r5's shadows, the shadow pages' filtered
//! visibility; for direct light, the light's unshadowed term times that
//! visibility), reads `denoise_irradiance_with_prior(out0, out1, normal,
//! prior, hold)`: the output and the prior weighted by the samples each is
//! worth, the prior `hold * max(SETTLED_SAMPLES - N, 0)` (`hold` in [0, 1]:
//! how much of the prior is there, 0 where the reader has none), so a
//! settled estimate is the output alone and a young one the prior, filled
//! by its samples as they come (James-Stein shrinkage with the prior's
//! worth the settled estimate's deficit). The prior is applied at the
//! reader, after the denoiser, and never enters its history: fed back each
//! frame, a prior worth `k` samples holds a running mean of light `mu` at
//! `(mu + k p) / (1 + k)` whatever its length, a bias that never settles.
//!
//! **Which pixel is traced.** One in each block of `side x side` internal
//! pixels ([`TraceBlock`]), rotating over the block's pixels so every pixel is
//! traced once in `side^2` frames, neighbouring blocks out of phase (the
//! Bayer order of the block's place in its own `side x side` group):
//! [`traced_offset`] / `denoise_traced_offset(block, frame, side)`, frame
//! being the frame number (`PassContext::frame_num`, truncated).
//!
//! **Radiance** ([`SignalKind::Radiance`]): the light arriving along one
//! sampled direction of a surface's specular lobe (a reflection ray), before
//! Fresnel. The producer draws the direction from the GGX visible normals of
//! the pixel's roughness (`bsdf_sample_visible_normal`) and writes, a traced
//! pixel:
//!
//! | input | format | x | y | z | w |
//! |---|---|---|---|---|---|
//! | 0 | `Rgba16Float` | radiance r | g | b | hit distance (m; [`RADIANCE_MISS`]: nothing met; below 0: no sample) |
//! | 1 | `Rgba16Float` | direction x (frame space, unit) | y | z | 0 |
//!
//! The direction lets the denoiser take a neighbour's sample into a pixel's
//! own lobe (BRDF-weighted reuse, as Stachowiak's "Stochastic Screen-Space
//! Reflections", SIGGRAPH 2015): the weight is the pixel's lobe toward that
//! sample over the lobe it was drawn from, which holds nothing of the light.
//! Its output, at the internal resolution:
//!
//! | output | format | x | y | z | w |
//! |---|---|---|---|---|---|
//! | 0 | `Rgba16Float` | radiance r | g | b | the samples' worth behind it (below 0: no light yet) |
//! | 1 | `R32Float` | hit distance (m) | | | |
//!
//! A pass-through signal's radiance is input 0 at the pixel's block.
//!
//! What a later kind adds: a [`SignalKind`] variant with its two tables and
//! its snippet; [`Signal`], [`filter`] and the registration stay.
//!
//! **Visibility** ([`SignalKind::Visibility`]): the share of a light that
//! arrives over its cone of half-angle `alpha` (an infinite light's disc), per
//! channel: what stands in the way may let some colours through (stained
//! glass, a leaf). One sample a traced pixel:
//!
//! | input | format | x, y, z | w |
//! |---|---|---|---|
//! | 0 | `Rgba16Float` | the share that arrives, per channel | blocker distance (m; `VISIBILITY_MISS`: none; `< 0`: the pixel says nothing, excluded from filtering) |
//! | 1 | `Rgba16Float` | optional `1x1`: x `2 * tan(alpha)`, y override active (> 0) | 0 |
//!
//! The denoiser runs a single-texture pipeline (`A`, `M`, `N`) that spreads a
//! short history no farther than the penumbra it is of,
//! `max(2 * d * tan(alpha), RADIUS_MIN_PIXELS * footprint)` (a settled one
//! already has its samples' penumbra), `d` a mean over the samples that met a
//! blocker, the channels by the same weights, and no `a + b . n` normal
//! reconstruction. It takes no [`Signal::confidence`]. Its single output, at
//! the internal resolution:
//!
//! | output | format | x, y, z | w |
//! |---|---|---|---|
//! | 0 | `Rgba16Float` | the share that arrives, per channel | 1 / blocker distance (harmonic mean over the samples that met one, 0 where none did; `< 0`: no sample) |
//!
//! Read either with [`VISIBILITY_SNIPPET`]'s `denoise_visibility`.

use std::sync::Arc;

use helio_core::graph::ports::{Contract, Extent, Texture, TextureType};
use helio_core::shader::ShaderSnippet;
use helio_feature_api::{BuildEnv, FeatureRegistrar, NodeBuild};

/// The samples' worth at which a denoised estimate is settled: the
/// spatial stage widens until a record rests on this many frames' worth
/// (`helio-pass-denoise`), and a reader leans its prior on the deficit
/// below it (`denoise_irradiance_with_prior`; WGSL
/// `DENOISE_SETTLED_SAMPLES`). Sixteen samples bring a heavy-tailed
/// sample's excess to a sixteenth (a sample of a sunlit leaf among shaded
/// ones, 30 times their light, to twice it), and are a block of 16 pixels'
/// samples over its 16 frames of rotation.
pub const SETTLED_SAMPLES: f32 = 16.0;

/// Marker opting a shader into [`IRRADIANCE_SNIPPET`].
pub const IRRADIANCE_MARKER: &str = "//!use frame_denoise_irradiance";
/// The irradiance signal's encodings (`shaders/denoise_irradiance.wgsl`):
/// `denoise_traced_offset`, `denoise_irradiance_add` (a producer's sample),
/// `denoise_irradiance` (a reader's output decode),
/// `denoise_irradiance_samples` and `denoise_irradiance_with_prior` (a
/// reader with a prior of its own),
/// `denoise_irradiance_input` (the pass-through decode), the YCoCg pair.
pub const IRRADIANCE_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(IRRADIANCE_MARKER, "shaders/denoise_irradiance.wgsl");

/// What a signal holds.
/// Blocker distance meaning "unoccluded" in [`SignalKind::Visibility`]
/// (`DENOISE_VISIBILITY_MISS` in WGSL).
pub const VISIBILITY_MISS: f32 = 65504.0;

/// Conservative finite blocker distance for far-field occlusion answers where
/// no exact hit distance was recorded (`DENOISE_VISIBILITY_FAR` in WGSL).
pub const VISIBILITY_FAR: f32 = 256.0;

/// Marker opting a shader into [`VISIBILITY_SNIPPET`].
pub const VISIBILITY_MARKER: &str = "//!use frame_denoise_visibility";
/// The visibility signal's encodings (`shaders/denoise_visibility.wgsl`):
/// `denoise_visibility` (the share that arrives, 1 where a pixel holds none)
/// and `DENOISE_VISIBILITY_NONE`, what such a pixel writes.
pub const VISIBILITY_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(VISIBILITY_MARKER, "shaders/denoise_visibility.wgsl");

/// A kind of signal a denoiser handles (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SignalKind {
    /// Irradiance as first-order harmonics of luminance and two chroma terms
    /// (module docs).
    Irradiance,
    /// The radiance along a sampled direction or lobe estimate (module docs).
    Radiance(RadianceSample),
    /// The share of a light that arrives, per channel, and its blocker's
    /// distance, over a cone of half-angle `alpha` (module docs).
    Visibility {
        /// Cone half-angle `alpha` in radians stored via `f32::to_bits`.
        angular_radius_bits: u32,
    },
}

/// How a [`SignalKind::Radiance`] producer generated its direction (`signal1.xyz`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RadianceSample {
    /// Sample drawn from the surface's own specular lobe (e.g. GI reflections).
    /// Neighbours reweight via `lobe_density(g, toward) / lobe_density(theirs, wi)`.
    #[default]
    Direction,
    /// Lobe estimate (e.g. ReSTIR DI direct specular): `signal1.xyz` is a light
    /// direction or zero, not drawn from `lobe_density(theirs, wi)`. Neighbours
    /// reject below `g`'s horizon and weight by geometric lobe likeness.
    Lobe,
}

/// A radiance sample's hit distance where its ray met nothing: the largest a
/// half float holds.
pub const RADIANCE_MISS: f32 = 65504.0;

/// How many internal pixels one traced sample stands for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TraceBlock {
    /// Every pixel traced.
    #[default]
    One,
    /// One pixel of each 2x2.
    Four,
    /// One pixel of each 4x4.
    Sixteen,
}

impl TraceBlock {
    /// The block's side in pixels.
    pub const fn side(self) -> u32 {
        match self {
            Self::One => 1,
            Self::Four => 2,
            Self::Sixteen => 4,
        }
    }

    /// The block of `pixels` per traced sample: 1, 4 or 16.
    pub fn of_pixels(pixels: u32) -> Option<Self> {
        match pixels {
            1 => Some(Self::One),
            4 => Some(Self::Four),
            16 => Some(Self::Sixteen),
            _ => None,
        }
    }
}

/// The Bayer rank of `(x, y)` within a `side x side` group (side 1, 2 or 4).
fn bayer_rank(x: u32, y: u32, side: u32) -> u32 {
    let a = x ^ y;
    match side {
        2 => ((a & 1) << 1) | (y & 1),
        4 => ((a & 1) << 3) | ((y & 1) << 2) | (((a >> 1) & 1) << 1) | ((y >> 1) & 1),
        _ => 0,
    }
}

/// The place of Bayer rank `r` within a `side x side` group.
fn bayer_place(r: u32, side: u32) -> [u32; 2] {
    let (a, y) = match side {
        2 => ((r >> 1) & 1, r & 1),
        4 => (
            ((r >> 3) & 1) | (((r >> 1) & 1) << 1),
            ((r >> 2) & 1) | ((r & 1) << 1),
        ),
        _ => (0, 0),
    };
    [a ^ y, y]
}

/// The pixel of block `block` traced on frame `frame`, within the block
/// (`denoise_traced_offset`).
pub fn traced_offset(block: [u32; 2], frame: u32, side: u32) -> [u32; 2] {
    let n = side * side;
    let phase = bayer_rank(block[0] % side, block[1] % side, side);
    bayer_place(frame.wrapping_add(phase) % n, side)
}

/// The internal pixel block `block` traces on frame `frame`
/// (`denoise_traced_pixel`): the last row and column of blocks of an
/// internal image of `size` clamped into it.
pub fn traced_pixel(block: [u32; 2], frame: u32, side: u32, size: [u32; 2]) -> [u32; 2] {
    let o = traced_offset(block, frame, side);
    [
        (block[0] * side + o[0]).min(size[0] - 1),
        (block[1] * side + o[1]).min(size[1] - 1),
    ]
}

/// A noisy signal a producer writes every frame (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Signal {
    /// Unique in a graph: its resources are `<name>_signal0`, `_signal1`
    /// (the producer's) and `<name>_denoised0`, `_denoised1` (the
    /// denoiser's).
    pub name: &'static str,
    pub kind: SignalKind,
    pub block: TraceBlock,
    /// The producer writes a confidence (input 1's w) that the signal's
    /// history still describes the light: 1 where nothing it knows of
    /// changed, toward 0 where a revalidated sample or a cache entry it
    /// read changed. One less it is the share of the light that changed
    /// this frame, which says how much history is worth keeping
    /// (`denoise_history_kept`). Without one the denoiser keeps history by
    /// geometry alone.
    pub confidence: bool,
    /// An irradiance signal's producer writes, in the confidence's place, by
    /// how much the luminance `Y(c)` arriving at the pixel changed since the
    /// last frame (signed, an average over the lights around it). The
    /// denoiser moves its history by that, so what it keeps is this frame's
    /// light, and keeps the length `denoise_history_kept` gives the change's
    /// share: what the producer's average misses is of its own size. Exactly 0
    /// where no light changed: a still scene keeps its whole history.
    pub change: bool,
    /// An irradiance signal's next history is the filter's result, not the
    /// pixel's own samples: the filter's work accumulates over frames, so
    /// fewer samples settle, and so does its reach. The light's own edges
    /// stop it, as far as the history has found them: an edge fainter than
    /// the noise of as many samples as the history holds still softens. For
    /// light few of whose samples find it (indirect light), not for direct
    /// light, whose edges (a lamp's range, its cone) are sharp and whose own
    /// samples settle it.
    pub filtered_history: bool,
    /// The roughest surface a radiance signal's producer draws a sample at
    /// ([`Signal::up_to_roughness`]), as its bits; 1 draws at all of them.
    roughest_bits: u32,
    /// The columns' names: [`Signal::input`] and [`Signal::output`] are
    /// their contracts.
    inputs: [&'static str; 2],
    outputs: [&'static str; 2],
}

impl Signal {
    /// An irradiance signal `name` traced at one pixel of each `block`.
    pub fn irradiance(name: &'static str, block: TraceBlock) -> Self {
        let resource = |suffix: &str| crate::static_name(&format!("{name}_{suffix}"));
        Self {
            name,
            kind: SignalKind::Irradiance,
            block,
            confidence: false,
            change: false,
            filtered_history: false,
            roughest_bits: 1.0_f32.to_bits(),
            inputs: [resource("signal0"), resource("signal1")],
            outputs: [resource("denoised0"), resource("denoised1")],
        }
    }

    /// A radiance signal `name` traced at one pixel of each `block` with
    /// directions drawn from the pixel's specular lobe (`RadianceSample::Direction`).
    pub fn radiance(name: &'static str, block: TraceBlock) -> Self {
        Self {
            kind: SignalKind::Radiance(RadianceSample::Direction),
            ..Self::irradiance(name, block)
        }
    }

    /// A radiance signal `name` traced at one pixel of each `block` as a lobe
    /// estimate (`RadianceSample::Lobe`, e.g. ReSTIR DI direct specular).
    pub fn radiance_lobe(name: &'static str, block: TraceBlock) -> Self {
        Self {
            kind: SignalKind::Radiance(RadianceSample::Lobe),
            ..Self::irradiance(name, block)
        }
    }

    /// A visibility signal `name` traced at one pixel of each `block` for a
    /// light cone of half-angle `angular_radius` (radians).
    pub fn visibility(name: &'static str, block: TraceBlock, angular_radius: f32) -> Self {
        let clamped = if angular_radius.is_finite() {
            angular_radius.max(0.0)
        } else {
            0.0
        };
        Self {
            kind: SignalKind::Visibility {
                angular_radius_bits: clamped.to_bits(),
            },
            ..Self::irradiance(name, block)
        }
    }

    /// Cone half-angle `alpha` (radians) if this is a visibility signal.
    pub fn angular_radius(&self) -> Option<f32> {
        match self.kind {
            SignalKind::Visibility {
                angular_radius_bits,
            } => Some(f32::from_bits(angular_radius_bits)),
            _ => None,
        }
    }

    /// The signal with a producer's confidence ([`Self::confidence`]).
    pub fn with_confidence(mut self) -> Self {
        assert!(!self.change, "{}: writes its light's change", self.name);
        self.confidence = true;
        self
    }

    /// The irradiance signal with its producer's word on how much its light
    /// changed ([`Self::change`]).
    pub fn with_change(mut self) -> Self {
        assert!(
            self.kind == SignalKind::Irradiance && !self.confidence,
            "{}: input 1's w is an irradiance's change or a confidence, not both",
            self.name
        );
        self.change = true;
        self
    }

    /// The signal with the filter's result as its history
    /// ([`Self::filtered_history`]).
    pub fn with_filtered_history(mut self) -> Self {
        self.filtered_history = true;
        self
    }

    /// The radiance signal of a producer that draws no sample at a surface
    /// rougher than `roughness` and reads no result there: the denoiser does
    /// nothing at those pixels, and their output is as the sky's (-1 in w).
    pub fn up_to_roughness(mut self, roughness: f32) -> Self {
        assert!(
            self.kind == SignalKind::Radiance(RadianceSample::Direction),
            "{}: only drawn radiance stops at a roughness",
            self.name
        );
        self.roughest_bits = roughness.to_bits();
        self
    }

    /// The roughest surface the signal has light for.
    pub fn roughest(&self) -> f32 {
        f32::from_bits(self.roughest_bits)
    }

    /// The traced resolution of an internal `size`: a texel a block, the
    /// last row and column of blocks possibly partial.
    pub fn traced_size(&self, size: [u32; 2]) -> [u32; 2] {
        let side = self.block.side();
        [size[0].div_ceil(side), size[1].div_ceil(side)]
    }

    /// The format of input `i`, and of output `i` but a radiance's hit distance
    /// ([`Self::output`]).
    pub fn format(&self, _i: usize) -> wgpu::TextureFormat {
        match self.kind {
            SignalKind::Irradiance | SignalKind::Radiance(_) | SignalKind::Visibility { .. } => {
                wgpu::TextureFormat::Rgba16Float
            }
        }
    }

    /// What the kind traces into: one value a traced block.
    pub fn input(&self, i: usize) -> Contract<Texture> {
        let ty = TextureType::internal(self.format(i)).extent(Extent::Internal(self.block.side()));
        Contract::texture(self.inputs[i], ty)
    }

    /// What a denoiser resolves: one value a pixel.
    pub fn output(&self, i: usize) -> Contract<Texture> {
        let format = match (self.kind, i) {
            (SignalKind::Radiance(_), 1) => wgpu::TextureFormat::R32Float,
            _ => self.format(i),
        };
        Contract::texture(self.outputs[i], TextureType::internal(format))
    }
}

/// What a producer reads after [`filter`]: the textures and the block they
/// are at (1 when denoised, the signal's own when passed through).
#[derive(Clone, Copy, Debug)]
pub struct Filtered {
    pub textures: [Contract<Texture>; 2],
    pub block: TraceBlock,
    /// The denoiser that filtered it, if any.
    pub denoiser: Option<&'static str>,
}

/// Adds a denoiser's passes for one signal to the graph being built.
pub type DenoiseBuild =
    Arc<dyn Fn(&mut NodeBuild<'_, '_>, &Signal) -> Result<(), String> + Send + Sync>;

/// Whether a denoiser filters a signal in a graph.
pub type SupportsFn = Arc<dyn Fn(&BuildEnv<'_>, &Signal) -> bool + Send + Sync>;

/// A denoiser (module docs).
#[derive(Clone)]
pub struct Denoiser {
    /// For diagnostics (`helio`).
    pub name: &'static str,
    /// Whether it filters `signal` in this graph (its kind, the device).
    pub supports: SupportsFn,
    /// Adds the passes that read the signal's inputs (and what the frame
    /// offers: its history, the G-buffer) and write its outputs, every
    /// frame the producer's passes ran.
    pub filter: DenoiseBuild,
}

#[derive(Default)]
struct Denoisers(Vec<Denoiser>);

/// What a feature registers its denoiser through.
pub trait RegisterDenoiser {
    /// Registers `denoiser` for every graph built with this feature.
    fn denoiser(&mut self, denoiser: Denoiser);
}

impl RegisterDenoiser for FeatureRegistrar<'_> {
    fn denoiser(&mut self, denoiser: Denoiser) {
        self.prepare(Arc::new(move |env| offer(env, denoiser.clone())));
    }
}

/// Offers `denoiser` to the graph being built ([`RegisterDenoiser`] does it
/// for a feature; a test or a host without features calls it directly).
pub fn offer(env: &mut BuildEnv<'_>, denoiser: Denoiser) {
    env.shared(Denoisers::default).0.push(denoiser);
}

/// The denoiser that would filter `signal` in this graph: the first
/// registered that supports it.
pub fn denoiser_for(env: &mut BuildEnv<'_>, signal: &Signal) -> Option<&'static str> {
    chosen(env, signal).map(|d| d.name)
}

fn chosen(env: &mut BuildEnv<'_>, signal: &Signal) -> Option<Denoiser> {
    let denoisers = env.shared(Denoisers::default).0.clone();
    denoisers.into_iter().find(|d| (d.supports)(env, signal))
}

/// Adds the frame's denoiser's passes for `signal` here, after the
/// producer's passes that write its inputs; returns what to read. With no
/// denoiser for it, adds nothing: the inputs pass through.
pub fn filter(build: &mut NodeBuild<'_, '_>, signal: &Signal) -> Result<Filtered, String> {
    build.hidden(|build| add_filter(build, signal))
}

/// [`filter`]'s passes: the requesting node's pins are not theirs.
fn add_filter(build: &mut NodeBuild<'_, '_>, signal: &Signal) -> Result<Filtered, String> {
    match chosen(build.env, signal) {
        Some(denoiser) => {
            (denoiser.filter)(build, signal)
                .map_err(|e| format!("{} denoising `{}`: {e}", denoiser.name, signal.name))?;
            Ok(Filtered {
                textures: [signal.output(0), signal.output(1)],
                block: TraceBlock::One,
                denoiser: Some(denoiser.name),
            })
        }
        None => Ok(Filtered {
            textures: [signal.input(0), signal.input(1)],
            block: signal.block,
            denoiser: None,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pixel of a block is traced once in `side^2` frames, and the
    /// blocks of a group start at different pixels.
    #[test]
    fn the_traced_pixel_visits_its_whole_block() {
        for side in [1u32, 2, 4] {
            for by in 0..side {
                for bx in 0..side {
                    let mut seen = vec![false; (side * side) as usize];
                    for frame in 0..side * side {
                        let [x, y] = traced_offset([bx, by], frame + 1000, side);
                        assert!(x < side && y < side);
                        seen[(y * side + x) as usize] = true;
                    }
                    assert!(seen.iter().all(|s| *s), "side {side} block {bx},{by}");
                }
            }
            let mut first: Vec<_> = (0..side * side)
                .map(|i| traced_offset([i % side, i / side], 0, side))
                .collect();
            first.sort();
            first.dedup();
            assert_eq!(first.len() as u32, side * side, "side {side}");
        }
        // The Bayer order: the rank and the place are inverse.
        for side in [2u32, 4] {
            for r in 0..side * side {
                let [x, y] = bayer_place(r, side);
                assert_eq!(bayer_rank(x, y, side), r);
            }
        }
        assert_eq!(bayer_rank(1, 0, 4), 8);
        assert_eq!(bayer_rank(0, 1, 4), 12);
    }

    #[test]
    fn the_settled_samples_are_the_snippet_s() {
        let text = include_str!("shaders/denoise_irradiance.wgsl");
        assert!(text.contains(&format!(
            "const DENOISE_SETTLED_SAMPLES: f32 = {:.1};",
            SETTLED_SAMPLES
        )));
    }

    #[test]
    fn a_visibility_signal_carries_its_angle_and_names() {
        let s = Signal::visibility("direct_vis_0", TraceBlock::One, 0.01);
        assert_eq!(s.angular_radius(), Some(0.01));
        assert_eq!(s.inputs, ["direct_vis_0_signal0", "direct_vis_0_signal1"]);
        assert_eq!(
            s.outputs,
            ["direct_vis_0_denoised0", "direct_vis_0_denoised1"]
        );
        assert_eq!(s.format(0), wgpu::TextureFormat::Rgba16Float);
        assert_eq!(
            Signal::irradiance("test", TraceBlock::One).angular_radius(),
            None
        );
        let text = include_str!("shaders/denoise_visibility.wgsl");
        assert!(text.contains(&format!(
            "const DENOISE_VISIBILITY_MISS: f32 = {:.1};",
            VISIBILITY_MISS
        )));
    }

    #[test]
    fn a_radiance_lobe_signal_distinguishes_its_kind_and_confidence() {
        let dir = Signal::radiance("refl", TraceBlock::Four);
        let lobe = Signal::radiance_lobe("direct_specular", TraceBlock::One).with_confidence();
        assert_eq!(dir.kind, SignalKind::Radiance(RadianceSample::Direction));
        assert_eq!(lobe.kind, SignalKind::Radiance(RadianceSample::Lobe));
        assert!(!dir.confidence && lobe.confidence);
        assert_eq!(
            lobe.inputs,
            ["direct_specular_signal0", "direct_specular_signal1"]
        );
        assert_eq!(
            lobe.outputs,
            ["direct_specular_denoised0", "direct_specular_denoised1"]
        );
        assert_eq!(lobe.format(0), wgpu::TextureFormat::Rgba16Float);
    }

    #[test]
    fn a_signal_names_its_resources_and_sizes() {
        let s = Signal::irradiance("test_diffuse", TraceBlock::Sixteen);
        assert_eq!(s.inputs, ["test_diffuse_signal0", "test_diffuse_signal1"]);
        assert_eq!(
            s.outputs,
            ["test_diffuse_denoised0", "test_diffuse_denoised1"]
        );
        assert_eq!(s.traced_size([1920, 1081]), [480, 271]);
        assert!(!s.confidence && s.with_confidence().confidence);
        assert!(!s.change && s.with_change().change);
        assert!(!s.filtered_history && s.with_filtered_history().filtered_history);
        assert_eq!(TraceBlock::of_pixels(4), Some(TraceBlock::Four));
        assert_eq!(TraceBlock::of_pixels(3), None);
    }

    #[test]
    fn without_a_denoiser_the_signal_passes_through() {
        crate::test_env::with_env(|env| {
            let s = Signal::irradiance("test_pass", TraceBlock::Four);
            assert_eq!(denoiser_for(env, &s), None);
            offer(
                env,
                Denoiser {
                    name: "test",
                    supports: Arc::new(|_, s| s.kind == SignalKind::Irradiance),
                    filter: Arc::new(|_, _| Ok(())),
                },
            );
            assert_eq!(denoiser_for(env, &s), Some("test"));
        });
    }
}
