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
//! **Alpha.** The chain's alpha is the scene's coverage and nothing else:
//! 1 wherever anything is drawn, the background colour's alpha elsewhere
//! (opaque unless a host clears to a transparent background on purpose). So
//! the frame's output is opaque by default, and a host that composites it by
//! alpha (the editor's viewport) shows exactly the frame. A pass on the chain
//! forwards the alpha it read or writes 1; it never puts a mask or its own
//! bookkeeping there (TSR keeps its transparency coverage in its history,
//! not in its output). A pass that put a mask in alpha once made every frame
//! transparent: the editor's viewport showed the UI behind it.

use helio_core::graph::ports::{Contract, Extent, Format, Texture, TextureType};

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

/// Light an optical effect adds to the image inside the tone map (a lens's
/// flares, ghosts, halo and streaks): a scene-linear `Rgba16Float` texture
/// at any resolution, composited after exposure is metered and with the
/// scene's exposure, so it never brightens its own metering. A post feature
/// publishes its own; the tone map's input is optional and black without one.
pub const GLARE: Contract<Texture> = Contract::texture(
    "glare",
    TextureType::internal(wgpu::TextureFormat::Rgba16Float),
);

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
