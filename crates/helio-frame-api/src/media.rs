//! Participating media: how a frame's media reach the picture, and what
//! something drawn after them reads to put the medium between the eye and
//! itself.
//!
//! A medium joins in one of two ways, and none composites itself:
//! - **The grid** ([`GRID`]): soft media integrated over the view frustum
//!   (the froxel fog).
//! - **A layer** ([`LAYER`]): a detailed medium with its own march (clouds,
//!   smoke, light shafts), as a picture: the light it adds, how much it hides,
//!   and how far away it is on average.
//!
//! One pass (`helio-pass-media-composite`, last at [`crate::Slot::Media`])
//! puts them over the scene colour in depth order, with the grid's medium in
//! front of, between and behind the layers, and writes [`GRID`] again with the
//! layers in it. What draws at its own depth after it (transparency) reads
//! [`GRID`] and [`FRONT`] through optional ports; default wiring takes the
//! latest grid written before it.
//!
//! Everything a medium hands on is a column: the grid and the layers are
//! values holding the publisher's views, the surface and the opening are
//! textures. A node that makes a medium also [`join_soft`]s (or
//! [`join_layer`], [`join_surface`]) while it builds, so the composite exists
//! and is a member only while the scene holds one.
//!
//! The grid's contract ([`MediaGrid`]):
//! - `grid`: a 3D texture over the view frustum (`Rgba16Float`): `rgb` the
//!   light scattered toward the eye between the eye and the slice, `a` the
//!   transmittance over that distance. Its X and Y are the unjittered
//!   screen; its Z slices are logarithmic in view depth from 0.5 m to the
//!   far distance (each slice holds its value at its far face).
//! - `parameters`: a uniform buffer whose second `vec4`'s `y` is that far
//!   distance; 0.5 or less means the grid holds no medium this frame.
//!
//! A surface at depth `d` and colour `c` is seen as `c * a + rgb`, sampled
//! at `d`. What covers many pixels and shows its detail (glass) also reads
//! [`FRONT`]: the layers in front of it at the picture's own resolution.
//!
//! The grid's depth mapping and that composite are [`SNIPPET`]'s WGSL
//! (`MEDIA_NEAR`, `media_slice_from_view_depth`, `media_view_depth_from_slice`,
//! `media_grid_w`, `media_seen`, `media_before`): the publisher writes slices
//! by it and every reader samples by it, so none keeps its own copy.

use helio_core::graph::ports::{Contract, Tag, Texture, TextureType, Value};
use helio_feature_api::BuildEnv;

/// Marker opting a shader into [`SNIPPET`].
pub const MARKER: &str = "//!use frame_media";
/// The grid's depth mapping and the composite (see the module).
pub const SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(MARKER, "shaders/media.wgsl");

/// The frame's integrated medium (see the module).
#[derive(Clone, Debug)]
pub struct MediaGrid {
    /// The integrated medium (a 3D texture view).
    pub grid: wgpu::TextureView,
    /// Its parameters.
    pub parameters: wgpu::Buffer,
}

/// The frame's medium. A chain: the composite writes it again with the layers
/// in it, and what is wired after reads that.
pub const GRID: Contract<Value<MediaGrid>> =
    Contract::<Value<MediaGrid>>::value("media_grid", "helio.media_grid").chain();

/// A medium's own picture, at any resolution (see the module). Its pass
/// publishes it in the frames it draws; in the others the layer is empty.
#[derive(Clone, Debug)]
pub struct MediaLayer {
    /// `rgb` the light the medium adds (already dimmed by what of it lies in
    /// front), `a` its opacity (0: it only adds light). Over the unjittered
    /// screen, like the grid.
    pub colour: wgpu::TextureView,
    /// `x` the mean distance of that light from the eye along the ray, `y`
    /// the distance of the surface the march stopped at (the sky: anything
    /// past [`LAYER_FAR`]), both in units of `metres`.
    pub info: wgpu::TextureView,
    /// Metres per unit of `info`.
    pub metres: f32,
    /// The scene colour already holds this layer, over everything the scene's
    /// depth holds (clouds are part of the sky that water reflects). The
    /// composite then only puts the other media at their place around it.
    pub in_scene_colour: bool,
}

/// The layers, one entry per node that makes one (`Io::entry` in the
/// publisher, `Io::list` in the composite).
pub const LAYER: Contract<Value<MediaLayer>> =
    Contract::<Value<MediaLayer>>::value("media_layer", "helio.media_layer");

/// The composited media in front of each pixel, at the picture's resolution.
/// The grid the composite writes holds the layers too, but in froxels: smoke
/// read from it is a blur. With this a surface sees the layers in front of it
/// as sharp as the picture around it does ([`SNIPPET`]'s `media_before`).
///
/// Present in the frames a layer is; bind a 1x1 stand-in of zeros in the
/// others, and `media_before` reads the grid.
#[derive(Clone, Debug)]
pub struct MediaFront {
    /// An array of two. The first slice: `rgb` the light of everything up to
    /// and with the nearest layer, `a` what that layer lets through. The
    /// second: the same up to the last layer.
    pub light: wgpu::TextureView,
    /// `x` the nearest layer's distance along the ray, `y` the last one's,
    /// metres ([`FRONT_EMPTY`] in both: no layer at this pixel). `y` is
    /// negative where more layers stand between the two: what draws among
    /// those reads the grid.
    pub reach: wgpu::TextureView,
    /// The soft media's grid without the layers, with the composited grid's
    /// parameters. `None` (or a stand-in of one slice): no soft medium.
    pub soft: Option<wgpu::TextureView>,
}

pub const FRONT: Contract<Value<MediaFront>> =
    Contract::<Value<MediaFront>>::value("media_front", "helio.media_front");

/// An opaque surface drawn over the lit scene that the scene's depth does not
/// hold (water): the media end at it. `Depth32Float`, the scene depth's size
/// and convention, cleared where the surface is not.
pub const SURFACE: Contract<Texture> = Contract::texture(
    "media_surface",
    TextureType::internal(wgpu::TextureFormat::Depth32Float).tag(Tag::Depth),
);

/// The mask of the openings the view passes through into another space
/// (`Rg32Uint`: `r` not 0 in an opening, `g` its depth's bits): this camera's
/// media end there.
pub const OPENING: Contract<Texture> = Contract::texture(
    "media_opening",
    TextureType::internal(wgpu::TextureFormat::Rg32Uint).tag(Tag::SurfaceId),
);

/// The distance in [`MediaFront::reach`] where a pixel holds no layer: a half
/// float's largest value, past any surface.
pub const FRONT_EMPTY: f32 = 65_504.0;

/// The distance from which a layer's surface counts as the sky, metres
/// (below a half float's largest value).
pub const LAYER_FAR: f32 = 60_000.0;

/// The most layers a frame composites.
pub const MAX_LAYERS: usize = 4;

/// The scene buffers a medium lives in: with no live row in any, it is empty.
pub type Rows = &'static [&'static str];

/// A layer as the composite's membership sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerRows {
    pub rows: Rows,
    pub in_scene_colour: bool,
}

/// What the graph being built has that makes a medium.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Media {
    /// The rows of every medium that fills the grid.
    pub soft: Vec<Rows>,
    pub layers: Vec<LayerRows>,
    /// The rows of the surface drawn over the lit scene.
    pub surface: Option<Rows>,
}

impl Media {
    pub fn is_empty(&self) -> bool {
        self.soft.is_empty() && self.layers.is_empty()
    }
}

#[derive(Default)]
struct Joining {
    media: Media,
    composited: bool,
}

fn joining<'a>(env: &'a mut BuildEnv<'_>) -> &'a mut Joining {
    env.shared(Joining::default)
}

/// A node that fills the grid says so.
pub fn join_soft(env: &mut BuildEnv<'_>, rows: Rows) {
    joining(env).media.soft.push(rows);
}

/// A node that makes a layer says so. An error once the media are composited,
/// or past [`MAX_LAYERS`].
pub fn join_layer(env: &mut BuildEnv<'_>, layer: LayerRows) -> Result<(), String> {
    let state = joining(env);
    if state.composited {
        return Err("a media layer must be placed before the media composite".into());
    }
    let media = &mut state.media;
    if media.layers.len() == MAX_LAYERS {
        return Err(format!(
            "one media layer too many: a frame composites {MAX_LAYERS}"
        ));
    }
    media.layers.push(layer);
    Ok(())
}

/// A node that draws the surface over the lit scene says so. An error when
/// another node did.
pub fn join_surface(env: &mut BuildEnv<'_>, rows: Rows) -> Result<(), String> {
    let media = &mut joining(env).media;
    if media.surface.is_some_and(|other| other != rows) {
        return Err("two nodes draw a surface over the lit scene".into());
    }
    media.surface = Some(rows);
    Ok(())
}

/// Takes the frame's media to composite them: no layer joins after this.
pub fn composite(env: &mut BuildEnv<'_>) -> Media {
    let state = joining(env);
    state.composited = true;
    state.media.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_env::with_env;

    #[test]
    fn layers_join_only_before_the_composite_and_up_to_the_limit() {
        with_env(|env| {
            let layer = LayerRows {
                rows: &["rows"],
                in_scene_colour: false,
            };
            for _ in 0..MAX_LAYERS {
                join_layer(env, layer).unwrap();
            }
            assert!(join_layer(env, layer).is_err());
            assert_eq!(composite(env).layers.len(), MAX_LAYERS);
        });
        with_env(|env| {
            composite(env);
            let layer = LayerRows {
                rows: &["rows"],
                in_scene_colour: false,
            };
            assert!(join_layer(env, layer).is_err());
        });
    }
}
