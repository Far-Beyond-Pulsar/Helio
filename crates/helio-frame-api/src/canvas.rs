//! The canvas (`Slot::Canvas`, a 2D world drawn straight into the image) and
//! how what draws on it tells what lights it what to leave alone: the **lit
//! mask**.
//!
//! Canvas lighting multiplies the finished image, so it cannot tell one draw
//! from another. A drawer that lets some of what it draws be unlit, or lit by
//! only some lights, also draws its **class** into [`LIT_MASK`]: a light
//! layer (0 to [`LIGHT_LAYERS`] - 1) or unlit. Lights say which layers they
//! light. Shadows are not filtered by layer: every occluder blocks every
//! light.
//!
//! # Allocated only when used
//!
//! A drawer publishes rows ([`MASK_USERS`], [`LAYER_USERS`]) while something
//! it draws is not of the default class, joins its mask pass to the frame only
//! then, and the graph allocates the mask only for a pass that is in the
//! frame. A consumer reads it with `Io::maybe`: absent, every pixel is of
//! layer 0 and lit.
//!
//! # Blended edges
//!
//! The mask is cleared to zero (layer 0, lit) and blended as the colour is
//! (source-over, premultiplied by the pixel's coverage). Each channel holds
//! the share of the pixel's final colour drawn by its class: R unlit, G layer
//! 1, B layer 2, and the rest (`1 - R - G - B`) layer 0. A lighting pass
//! weighs each class's light by its share, so an edge half covered by an unlit
//! draw is lit half as much. ([`canvas_mask.wgsl`](MASK_WGSL) writes it.)

use helio_core::graph::ports::{Contract, Extent, Texture, TextureType};
use helio_core::BufferContract;

/// The lit mask ([`LIT_MASK_FORMAT`], the output resolution), graph-owned:
/// drawers `contribute` to it, the lighting reads it with `maybe`.
pub const LIT_MASK: Contract<Texture> = Contract::texture(
    "canvas_lit_mask",
    TextureType::internal(LIT_MASK_FORMAT).extent(Extent::Output(1)),
);
pub const LIT_MASK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// How many light layers there are: draws are on one, lights light any set.
pub const LIGHT_LAYERS: u32 = 3;
/// Every layer's bit: what a light lights unless told otherwise.
pub const ALL_LIGHT_LAYERS: u32 = (1 << LIGHT_LAYERS) - 1;
/// The class word's unlit bit.
pub const UNLIT_CLASS: u32 = 1;

/// A draw's class word: zero is the default (lit, layer 0), [`UNLIT_CLASS`]
/// unlit (whatever the layer), else bit `layer`. A layer past the last is the
/// last.
pub const fn class_word(unlit: bool, layer: u32) -> u32 {
    if unlit {
        return UNLIT_CLASS;
    }
    let layer = if layer < LIGHT_LAYERS {
        layer
    } else {
        LIGHT_LAYERS - 1
    };
    if layer == 0 {
        0
    } else {
        1 << layer
    }
}

/// One `u32` (a class word) while something on the canvas is not of the
/// default class; zero or absent otherwise.
pub const MASK_USERS: BufferContract<u32> = BufferContract::new("canvas_mask_users");
/// One `u32` while something on the canvas is on layer 1 (`[0]`) or layer 2
/// (`[1]`).
pub const LAYER_USERS: [BufferContract<u32>; 2] = [
    BufferContract::new("canvas_layer1_users"),
    BufferContract::new("canvas_layer2_users"),
];

/// `//!use canvas_mask`: `canvas_mask_fragment(class_word, coverage)`, what a
/// mask drawer's fragment returns (blended as the module doc says). Declares
/// no global.
pub const MASK_WGSL: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use canvas_mask", "shaders/canvas_mask.wgsl");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_words_are_one_bit_and_the_default_is_zero() {
        assert_eq!(class_word(false, 0), 0);
        assert_eq!(class_word(false, 1), 2);
        assert_eq!(class_word(false, 2), 4);
        assert_eq!(class_word(false, 9), 4);
        assert_eq!(class_word(true, 2), UNLIT_CLASS);
    }
}
