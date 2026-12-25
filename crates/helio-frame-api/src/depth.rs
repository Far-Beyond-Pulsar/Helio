//! The frame's depth resources besides the G-buffer's depth
//! ([`crate::gbuffer::DEPTH`]): what the renderer and the spine publish for
//! every kind to read.

use helio_core::graph::ports::{Contract, Extent, Tag, Texture, TextureType, Value};

pub use crate::gbuffer::DEPTH;

/// The scene depth at output resolution when the frame renders at a lower
/// internal resolution (published by the renderer; absent otherwise, when
/// readers fall back to [`DEPTH`]). Overlays drawn after the upscale test
/// against it.
pub const FULL_RES_DEPTH: Contract<Texture> = Contract::texture(
    "full_res_depth",
    TextureType::internal(wgpu::TextureFormat::Depth32Float)
        .extent(Extent::Output(1))
        .tag(Tag::Depth),
);

const fn pyramid(name: &'static str) -> Contract<Texture> {
    let mut ty = TextureType::internal(wgpu::TextureFormat::R32Float);
    ty.mips = TextureType::FULL_MIPS;
    Contract::texture(name, ty)
}

/// The depth pyramid (Hi-Z) the spine builds at [`crate::Slot::Visibility`]
/// from the previous frame's [`DEPTH`]: each texel the farthest depth in its
/// footprint (`helio_hiz_occludes` in the prelude tests against it; the
/// spine's `hiz_trace` snippet marches it).
pub const HIZ: Contract<Texture> = pyramid("hiz");
/// The same pyramid holding the nearest depth below each texel.
pub const HIZ_NEAREST: Contract<Texture> = pyramid("hiz_nearest");
/// The sampler the pyramid is read with.
pub const HIZ_SAMPLER: Contract<Value<wgpu::Sampler>> =
    Contract::<Value<wgpu::Sampler>>::value("hiz_sampler", "helio.hiz_sampler");
