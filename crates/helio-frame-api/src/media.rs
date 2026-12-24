//! Participating media: how a frame's media reach the picture, and what
//! something drawn after them reads to put the medium between the eye and
//! itself.
//!
//! A medium joins in one of two ways, and none composites itself:
//! - **The grid** ([`publish`]): soft media integrated over the view frustum
//!   (the froxel fog).
//! - **A layer** ([`publish_layer`]): a detailed medium with its own march
//!   (clouds, smoke, light shafts), as a picture: the light it adds, how much
//!   it hides, and how far away it is on average.
//!
//! One pass (`helio-pass-media-composite`, last at [`crate::Slot::Media`])
//! puts them over the scene colour in depth order, with the grid's medium in
//! front of, between and behind the layers, and publishes the grid again with
//! the layers in it. What draws at its own depth after it (transparency)
//! asks [`current`] when it builds and binds a stand-in when nothing
//! published. Publishers name their resources; no side knows another.
//!
//! The grid's contract ([`MediaResources`]):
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
//! [`front`]: the layers in front of it at the picture's own resolution.
//!
//! The grid's depth mapping and that composite are [`SNIPPET`]'s WGSL
//! (`MEDIA_NEAR`, `media_slice_from_view_depth`, `media_view_depth_from_slice`,
//! `media_grid_w`, `media_seen`, `media_before`): the publisher writes slices by it and every
//! reader samples by it, so none keeps its own copy.
//!
//! What hides the media without being in the scene's depth is published too:
//! [`publish_surface`] and [`publish_opening`].

use helio_feature_api::BuildEnv;

/// Marker opting a shader into [`SNIPPET`].
pub const MARKER: &str = "//!use frame_media";
/// The grid's depth mapping and the composite (see the module).
pub const SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(MARKER, "shaders/media.wgsl");

/// The resources of the frame's integrated medium (see the module).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaResources {
    /// The integrated medium (a pass-published 3D texture view).
    pub grid: &'static str,
    /// Its parameters (a buffer).
    pub parameters: &'static str,
    /// The scene buffers that can hold its media: with no live row in any,
    /// the grid is empty.
    pub rows: &'static [&'static str],
}

/// A medium's own picture, at any resolution (see the module). Its pass
/// publishes the two textures in the frames it draws; without them the layer
/// is empty.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MediaLayer {
    /// `rgb` the light the medium adds (already dimmed by what of it lies in
    /// front), `a` its opacity (0: it only adds light). Over the unjittered
    /// screen, like the grid.
    pub colour: &'static str,
    /// `x` the mean distance of that light from the eye along the ray, `y`
    /// the distance of the surface the march stopped at (the sky: anything
    /// past [`LAYER_FAR`]), both in units of `metres`.
    pub info: &'static str,
    /// Metres per unit of `info`.
    pub metres: f32,
    /// The scene colour already holds this layer, over everything the scene's
    /// depth holds (clouds are part of the sky that water reflects). The
    /// composite then only puts the other media at their place around it.
    pub in_scene_colour: bool,
    /// The scene buffers that can hold it: with no live row in any, there is
    /// no layer.
    pub rows: &'static [&'static str],
}

/// The composited media in front of each pixel, at the picture's resolution
/// ([`publish_front`]). The grid a composite publishes holds the layers too,
/// but in froxels: smoke read from it is a blur. With this a surface sees the
/// layers in front of it as sharp as the picture around it does
/// ([`SNIPPET`]'s `media_before`).
///
/// Its textures are there in the frames a layer is; bind a 1x1 stand-in of
/// zeros in the others, and `media_before` reads the grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaFront {
    /// An array of two. The first slice: `rgb` the light of everything up to
    /// and with the nearest layer, `a` what that layer lets through. The
    /// second: the same up to the last layer.
    pub light: &'static str,
    /// `x` the nearest layer's distance along the ray, `y` the last one's,
    /// metres ([`FRONT_EMPTY`] in both: no layer at this pixel). `y` is
    /// negative where more layers stand between the two: what draws among
    /// those reads the grid.
    pub reach: &'static str,
    /// The soft media's grid without the layers, with the composited grid's
    /// parameters. `None` (or a stand-in of one slice): no soft medium.
    pub soft: Option<&'static str>,
}

/// The distance in [`MediaFront::reach`] where a pixel holds no layer: a half
/// float's largest value, past any surface.
pub const FRONT_EMPTY: f32 = 65_504.0;

/// The distance from which a layer's surface counts as the sky, metres
/// (below a half float's largest value).
pub const LAYER_FAR: f32 = 60_000.0;

/// The most layers a frame composites.
pub const MAX_LAYERS: usize = 4;

/// An opaque surface drawn over the lit scene that the scene's depth does not
/// hold (water): the media end at it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaSurface {
    /// Its depth (`Depth32Float`, the scene depth's size and convention;
    /// cleared where it is not).
    pub depth: &'static str,
    /// The scene buffers that can hold it.
    pub rows: &'static [&'static str],
}

#[derive(Default)]
struct Published {
    medium: Option<MediaResources>,
    front: Option<MediaFront>,
    layers: Vec<MediaLayer>,
    surface: Option<MediaSurface>,
    opening: Option<&'static str>,
    composited: bool,
}

fn published<'a>(env: &'a mut BuildEnv<'_>) -> &'a mut Published {
    env.shared(Published::default)
}

/// Publishes the frame's integrated medium for the nodes built after this
/// one.
pub fn publish(env: &mut BuildEnv<'_>, media: MediaResources) {
    published(env).medium = Some(media);
}

/// The integrated medium nodes built so far published, if any.
pub fn current(env: &mut BuildEnv<'_>) -> Option<MediaResources> {
    published(env).medium
}

/// Publishes the composited media in front of each pixel, for the nodes built
/// after this one. [`current`] is then the grid they were composited with.
pub fn publish_front(env: &mut BuildEnv<'_>, front: MediaFront) {
    published(env).front = Some(front);
}

/// The composited media in front of each pixel, if a node built so far
/// published them.
pub fn front(env: &mut BuildEnv<'_>) -> Option<MediaFront> {
    published(env).front
}

/// Adds a layer to the frame's media. An error once they are composited, or
/// past [`MAX_LAYERS`].
pub fn publish_layer(env: &mut BuildEnv<'_>, layer: MediaLayer) -> Result<(), String> {
    let media = published(env);
    if media.composited {
        return Err(format!(
            "`{}` is a layer of the frame's media: place this node before the media composite",
            layer.colour
        ));
    }
    if media.layers.len() == MAX_LAYERS {
        return Err(format!(
            "`{}` is one media layer too many: a frame composites {MAX_LAYERS}",
            layer.colour
        ));
    }
    media.layers.push(layer);
    Ok(())
}

/// Publishes the surface drawn over the lit scene. An error when another
/// node published one.
pub fn publish_surface(env: &mut BuildEnv<'_>, surface: MediaSurface) -> Result<(), String> {
    let media = published(env);
    match media.surface {
        Some(other) if other != surface => Err(format!(
            "`{}` and `{}` both hold the surface drawn over the lit scene",
            other.depth, surface.depth
        )),
        _ => {
            media.surface = Some(surface);
            Ok(())
        }
    }
}

/// Publishes the mask of the openings the view passes through into another
/// space (`Rg32Uint`: `r` not 0 in an opening, `g` its depth's bits): this
/// camera's media end there.
pub fn publish_opening(env: &mut BuildEnv<'_>, mask: &'static str) {
    published(env).opening = Some(mask);
}

/// Everything a composite puts together.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameMedia {
    pub medium: Option<MediaResources>,
    pub layers: Vec<MediaLayer>,
    pub surface: Option<MediaSurface>,
    pub opening: Option<&'static str>,
}

/// Takes the frame's media to composite them: no layer joins after this.
pub fn composite(env: &mut BuildEnv<'_>) -> FrameMedia {
    let media = published(env);
    media.composited = true;
    FrameMedia {
        medium: media.medium,
        layers: std::mem::take(&mut media.layers),
        surface: media.surface,
        opening: media.opening,
    }
}
