//! The frame's target: the picture a host shows.
//!
//! It holds display-linear colour where 1 is the white of the user interface.
//! What draws on it after the tone map (widgets, overlays, transitions) writes
//! that light and lets the format encode it.

/// Whether a target of `format` takes linear light: its format encodes on write
/// (an `*Srgb` one), or it is a float one that holds the light itself (an HDR
/// display's). A plain UNORM target is shown as it is written, so what draws on
/// it writes sRGB values.
pub fn takes_linear(format: wgpu::TextureFormat) -> bool {
    use wgpu::TextureFormat as Format;
    format.has_srgb_suffix()
        || matches!(
            format,
            Format::Rgba16Float | Format::Rgba32Float | Format::Rg11b10Ufloat
        )
}

#[cfg(test)]
mod tests {
    use super::takes_linear;
    use wgpu::TextureFormat as Format;

    #[test]
    fn a_plain_unorm_target_takes_encoded_values() {
        for format in [
            Format::Bgra8UnormSrgb,
            Format::Rgba8UnormSrgb,
            Format::Rgba16Float,
        ] {
            assert!(takes_linear(format), "{format:?}");
        }
        for format in [Format::Bgra8Unorm, Format::Rgba8Unorm, Format::Rgb10a2Unorm] {
            assert!(!takes_linear(format), "{format:?}");
        }
    }
}
