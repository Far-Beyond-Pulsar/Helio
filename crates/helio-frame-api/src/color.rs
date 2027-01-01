//! The scene colour chain: scene-linear -> media -> anti-aliasing -> lens ->
//! tone map -> output.
//!
//! Post features never name each other's outputs. [`SCENE_COLOR`] is a chain
//! contract: a node that works on the scene colour has a port of it, and a
//! node that writes a new image declares an output of it. Default wiring
//! gives each port the image the latest earlier node wrote, so the chain is
//! the order the preset placed them in, and the graph file can wire it
//! otherwise. A node that may leave the image as it is declares its output
//! with `Io::forward`.
//!
//! **Pre-exposure.** Every link of the chain holds the scene's light times the
//! view's pre-exposure (`GpuCameraUniforms::pre_exposure`): a power of two near
//! the exposure the tone map will show the frame with. A half float has the
//! same few bits for a value at every size but the smallest, where it has
//! fewer, and none above 65504; scaled so, a night's shadows and a desert's
//! noon both lie in its middle. A node that writes light into the chain
//! multiplies by it (the prelude's `helio_scene_color`), one that reads light
//! out of it divides (`helio_scene_light`), and one that keeps the chain's
//! colour for another frame either keeps the light, or remembers the value it
//! was written with ([`PreExposure`] moves between frames). Light everywhere
//! else (the G-buffer's emission, the lighting's inputs, media, probes, what a
//! capture draws) is in scene units. The tone map divides it out.
//!
//! **Alpha.** The chain's alpha is the scene's coverage and nothing else:
//! 1 wherever anything is drawn, the background colour's alpha elsewhere
//! (opaque unless a host clears to a transparent background on purpose). So
//! the frame's output is opaque by default, and a host that composites it by
//! alpha (the editor's viewport) shows exactly the frame. A pass on the chain
//! forwards the alpha it read or writes 1; it never puts a mask or its own
//! bookkeeping there (TSR keeps its transparency coverage in its history,
//! not in its output). A pass that put a mask in alpha once made every frame
//! transparent: the editor's viewport showed the UI behind it.

use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;

use helio_core::camera::MAX_PRE_EXPOSURE_EV;
use helio_core::graph::ports::{Contract, Extent, Format, Texture, TextureType, Value};

const fn chain(extent: Extent) -> Contract<Texture> {
    let mut ty = TextureType::internal(wgpu::TextureFormat::Rgba16Float).extent(extent);
    ty.format = Format::SceneColor;
    Contract::texture("pre_aa", ty).chain()
}

/// The lit scene-linear colour: cleared by the background, written by the
/// lighting model, drawn over by overlays. A reader that samples by UV
/// declares `any_extent`, so it also takes an upscaled link.
pub const SCENE_COLOR: Contract<Texture> = chain(Extent::Internal(1));
/// The chain at the output resolution: what an upscaling resolve writes and
/// what runs after it reads.
pub const SCENE_COLOR_OUTPUT: Contract<Texture> = chain(Extent::Output(1));

/// Light, times the view's pre-exposure like the chain it is made from, that an
/// optical effect adds to the image inside the tone map (a lens's
/// flares, ghosts, halo and streaks): a scene-linear `Rgba16Float` texture
/// at any resolution, composited after exposure is metered and with the
/// scene's exposure, so it never brightens its own metering. A post feature
/// publishes its own; the tone map's input is optional and black without one.
pub const GLARE: Contract<Texture> = Contract::texture(
    "glare",
    TextureType::internal(wgpu::TextureFormat::Rgba16Float),
);

/// The pre-exposure the frame's next views are drawn with (module docs),
/// offered under [`PRE_EXPOSURE`] by the pass that exposes the image. The
/// renderer reads it when it uploads a frame's camera, so that one value holds
/// for the whole frame.
///
/// It follows the exposure in whole stops. Scaling a float by a power of two
/// loses nothing, so neither the picture nor a history that is scaled from one
/// value to the next changes with it, and an exposure read back some frames
/// late costs precision for those frames, never brightness.
#[derive(Clone, Default)]
pub struct PreExposure(Arc<PreExposureState>);

struct PreExposureState {
    ev: AtomicI32,
    /// [`PreExposure::hold`]'s, or [`FOLLOWS`].
    held: AtomicI32,
}

const FOLLOWS: i32 = i32::MIN;

impl Default for PreExposureState {
    fn default() -> Self {
        Self {
            ev: AtomicI32::new(0),
            held: AtomicI32::new(FOLLOWS),
        }
    }
}

impl PreExposure {
    /// Stops of a half float's range kept above what the exposure alone would
    /// leave: a lamp in a night adapted to starlight is a million times its
    /// middle grey, and still has to bloom by how bright it is.
    pub const HEADROOM_EV: i32 = 3;
    /// How far the exposure has to be from the value held before it moves, in
    /// stops: more than half of one, so that an exposure that hovers between
    /// two does not switch them.
    const SLACK_EV: f32 = 0.75;

    /// The stops to draw the next frame with.
    pub fn ev(&self) -> i32 {
        match self.0.held.load(Ordering::Relaxed) {
            FOLLOWS => self.0.ev.load(Ordering::Relaxed),
            held => held,
        }
    }

    /// The image was last exposed by two to the power of `exposure_ev`.
    pub fn follow(&self, exposure_ev: f32) {
        let wanted = exposure_ev - Self::HEADROOM_EV as f32;
        let current = self.0.ev.load(Ordering::Relaxed);
        // Not a number compares false: the value stays.
        if (wanted - current as f32).abs() > Self::SLACK_EV {
            let limit = MAX_PRE_EXPOSURE_EV as f32;
            let ev = wanted.clamp(-limit, limit).round() as i32;
            self.0.ev.store(ev, Ordering::Relaxed);
        }
    }

    /// Draws with `ev` stops whatever the exposure is; `None` follows it.
    /// For a host or a test whose frames may not differ in their last bit.
    pub fn hold(&self, ev: Option<i32>) {
        let held = ev.map_or(FOLLOWS, |ev| {
            ev.clamp(-MAX_PRE_EXPOSURE_EV, MAX_PRE_EXPOSURE_EV)
        });
        self.0.held.store(held, Ordering::Relaxed);
    }
}

/// The handle to the graph's [`PreExposure`]: `None` from
/// `RenderGraph::offered` in a graph that exposes no image, whose scene colour
/// is the light itself.
pub const PRE_EXPOSURE: Contract<Value<PreExposure>> =
    Contract::<Value<PreExposure>>::value("pre_exposure", "helio.color.pre_exposure");

/// Set by the frame setup when the frame resolves temporally: what draws
/// over the scene colour with no motion vectors of its own (water's animated
/// surface) tells the resolve where, through [`REACTIVE_MASK`].
#[derive(Clone, Copy, Debug)]
pub struct TemporalResolve;

/// Set by the frame setup when the lighting model leaves transparency to the
/// temporal resolve (a light-field model): transparent drawers write their
/// coverage into [`REACTIVE_MASK`] every frame. Implies [`TemporalResolve`].
#[derive(Clone, Copy, Debug)]
pub struct ReactiveMask;

/// The reactive mask: per-pixel coverage (1 = do not accumulate, less = drop
/// that share of the history where it disagrees with the frame) that what
/// draws over the scene colour after lighting writes and the temporal resolve
/// reads.
///
/// Every writer declares it with `Io::contribute` and loads it with
/// `ctx.load_op`, so the first writer of a frame clears it; the resolve reads
/// it optionally and does no coverage work in frames without a writer.
pub const REACTIVE_MASK: Contract<Texture> = Contract::texture(
    "transparency_reactivity",
    TextureType::internal(wgpu::TextureFormat::R8Unorm),
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pre_exposure_follows_in_whole_stops_and_does_not_hover() {
        let pre = PreExposure::default();
        let ev = |exposure: f32| {
            pre.follow(exposure + PreExposure::HEADROOM_EV as f32);
            pre.ev()
        };
        assert_eq!(ev(0.7), 0);
        assert_eq!(ev(5.4), 5);
        for hovering in [5.45, 5.55, 4.45, 5.6] {
            assert_eq!(ev(hovering), 5);
        }
        assert_eq!(ev(-9.0), -9);
        assert_eq!(ev(f32::NAN), -9);
        assert_eq!(ev(f32::INFINITY), MAX_PRE_EXPOSURE_EV);
    }

    #[test]
    fn shaders_know_what_the_chain_holds_of_white() {
        let white = (-PreExposure::HEADROOM_EV as f32).exp2();
        let line = format!("const HELIO_SCENE_COLOR_WHITE: f32 = {white};");
        assert!(helio_core::shader::PRELUDE.contains(&line), "{line}");
    }

    #[test]
    fn a_held_pre_exposure_lets_go_to_where_the_exposure_is() {
        let pre = PreExposure::default();
        pre.hold(Some(4));
        pre.follow(-10.0 + PreExposure::HEADROOM_EV as f32);
        assert_eq!(pre.ev(), 4);
        pre.hold(None);
        assert_eq!(pre.ev(), -10);
    }
}
