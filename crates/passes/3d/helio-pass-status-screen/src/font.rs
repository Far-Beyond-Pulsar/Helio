//! The status screen's type: IBM Plex Sans, the editor's UI font, as a signed
//! distance field of printable ASCII in two weights, so text is anti-aliased
//! and proportional at any size. Baked by `tools/bake_font.py`; the font is
//! under the SIL Open Font License (`assets/OFL.txt`).
//!
//! The debug overlays draw a fixed 8x8 grid of their own
//! (`helio_pass_debug_overlay`): diagnostics, not interface text.

pub use crate::font_data::{ATLAS_SIZE, EM, GLYPHS, SPREAD};

/// The atlas, one byte a texel: the distance to the glyph's edge, 0.5 on it,
/// reaching [`SPREAD`] texels to either side.
pub const ATLAS: &[u8] = include_bytes!("../assets/status_font.r8");

/// The first and last character the font holds.
pub const FIRST: u8 = b' ';
pub const LAST: u8 = b'~';

/// Where the baseline is below the top of a line of size 1.
pub const BASELINE: f32 = 0.85;

/// One character in one weight.
#[derive(Clone, Copy, Debug)]
pub struct Glyph {
    /// How far the pen moves, in ems.
    pub advance: f32,
    /// x, y, width, height in the atlas; no width for a blank.
    pub atlas: [u16; 4],
    /// Left and top of that box from the pen on the baseline, in atlas texels.
    pub offset: [i16; 2],
}

pub const fn g(advance: f32, atlas: [u16; 4], offset: [i16; 2]) -> Glyph {
    Glyph {
        advance,
        atlas,
        offset,
    }
}

/// `ch` in the regular or bold weight; a character the font lacks is `?`.
pub fn glyph(ch: u8, bold: bool) -> &'static Glyph {
    let ch = if (FIRST..=LAST).contains(&ch) {
        ch
    } else {
        b'?'
    };
    let weight = usize::from(bold) * (GLYPHS.len() / 2);
    &GLYPHS[weight + usize::from(ch - FIRST)]
}

/// The atlas as a texture.
pub fn create_texture(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::Texture {
    let size = wgpu::Extent3d {
        width: ATLAS_SIZE[0],
        height: ATLAS_SIZE[1],
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("StatusScreen Font Atlas"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        texture.as_image_copy(),
        ATLAS,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(ATLAS_SIZE[0]),
            rows_per_image: Some(ATLAS_SIZE[1]),
        },
        size,
    );
    texture
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_glyph_lies_in_the_atlas() {
        assert_eq!(ATLAS.len(), (ATLAS_SIZE[0] * ATLAS_SIZE[1]) as usize);
        assert_eq!(GLYPHS.len(), 2 * usize::from(LAST - FIRST + 1));
        for glyph in GLYPHS {
            let [x, y, w, h] = glyph.atlas.map(u32::from);
            assert!(x + w <= ATLAS_SIZE[0] && y + h <= ATLAS_SIZE[1]);
            assert!(glyph.advance > 0.0);
        }
    }

    #[test]
    fn the_font_is_proportional() {
        assert!(glyph(b'i', false).advance < glyph(b'M', false).advance);
    }
}
