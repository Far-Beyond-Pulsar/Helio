//! Baked AgX contrast curve lookup texture (`1024 × 2` `R16Float`, 4 KiB).
//!
//! Row 0 holds the base AgX view curve; row 1 holds the punchy look curve.
//! Baking the Catmull-Rom interpolation of the 129 reference knots on the CPU
//! replaces dynamic indexing into `const array<f32, 129>` tables in WGSL
//! (which spills to local/stack memory on DXC/FXC/SPIR-V/MSL) with a single
//! hardware-filtered texture fetch per channel.

const AGX_KNOTS: usize = 129;

/// Baked texels along the encoded `[0, 1]` range per curve row.
pub const AGX_LUT_WIDTH: u32 = 1024;
/// Row 0: base AgX. Row 1: AgX Punchy.
pub const AGX_LUT_HEIGHT: u32 = 2;

const AGX_BASE_LUT: [f32; AGX_KNOTS] = [
    0.000000, 0.000000, 0.002021, 0.002021, 0.003330, 0.004200, 0.005201, 0.006253, 0.007326,
    0.008405, 0.009626, 0.010809, 0.012178, 0.013478, 0.014812, 0.016243, 0.017742, 0.019226,
    0.020809, 0.022516, 0.024173, 0.025920, 0.027854, 0.029749, 0.031678, 0.033822, 0.035988,
    0.038197, 0.040491, 0.042968, 0.045481, 0.048003, 0.050819, 0.053692, 0.056578, 0.059614,
    0.062922, 0.066244, 0.069587, 0.073344, 0.077185, 0.081042, 0.085159, 0.089615, 0.094076,
    0.098568, 0.103743, 0.108953, 0.114171, 0.119845, 0.125940, 0.132059, 0.138255, 0.145402,
    0.152578, 0.159796, 0.167720, 0.176168, 0.184663, 0.193356, 0.203298, 0.213293, 0.223328,
    0.234464, 0.246219, 0.258007, 0.270207, 0.283931, 0.297697, 0.311530, 0.326822, 0.342709,
    0.358657, 0.375145, 0.393006, 0.410935, 0.428916, 0.447697, 0.466706, 0.485796, 0.504650,
    0.522995, 0.541408, 0.559874, 0.577125, 0.594237, 0.611391, 0.627917, 0.643536, 0.659187,
    0.674854, 0.689021, 0.703136, 0.717259, 0.730668, 0.743312, 0.755959, 0.768592, 0.779868,
    0.791156, 0.802459, 0.813045, 0.823084, 0.833149, 0.843084, 0.852033, 0.860974, 0.869922,
    0.878238, 0.886201, 0.894171, 0.901990, 0.909094, 0.916187, 0.923301, 0.929870, 0.936208,
    0.942565, 0.948753, 0.954425, 0.960116, 0.965794, 0.971035, 0.976135, 0.981238, 0.986139,
    0.990552, 0.994984, 0.999416,
];

const AGX_PUNCHY_LUT: [f32; AGX_KNOTS] = [
    0.015548, 0.015627, 0.015705, 0.015784, 0.015939, 0.016015, 0.016092, 0.016168, 0.016243,
    0.016319, 0.016468, 0.016541, 0.016615, 0.016688, 0.016833, 0.016905, 0.016977, 0.017119,
    0.017190, 0.017260, 0.017399, 0.017468, 0.017606, 0.017810, 0.017944, 0.018209, 0.018470,
    0.018726, 0.019040, 0.019410, 0.019830, 0.020298, 0.020865, 0.021468, 0.022156, 0.022919,
    0.023796, 0.024681, 0.025748, 0.026970, 0.028362, 0.029858, 0.031509, 0.033412, 0.035608,
    0.038008, 0.040717, 0.043893, 0.047362, 0.051447, 0.055864, 0.060756, 0.066174, 0.072058,
    0.078448, 0.085018, 0.092199, 0.099375, 0.107420, 0.115370, 0.124228, 0.133152, 0.142609,
    0.152672, 0.162587, 0.173903, 0.185075, 0.196716, 0.209301, 0.221658, 0.234967, 0.248845,
    0.262492, 0.277176, 0.292352, 0.307251, 0.322785, 0.339117, 0.355167, 0.371351, 0.389314,
    0.407347, 0.425476, 0.444259, 0.463450, 0.482751, 0.501953, 0.520558, 0.539235, 0.557980,
    0.575648, 0.593074, 0.610543, 0.627446, 0.643384, 0.659400, 0.675434, 0.689893, 0.704347,
    0.718840, 0.732405, 0.745391, 0.758410, 0.771109, 0.782727, 0.794375, 0.806053, 0.816566,
    0.826951, 0.837362, 0.847161, 0.856424, 0.865712, 0.874805, 0.883078, 0.891357, 0.899659,
    0.907169, 0.914590, 0.922000, 0.928976, 0.935612, 0.942251, 0.948737, 0.954677, 0.960635,
    0.966613, 0.972011, 0.977364,
];

fn catmull_rom(table: &[f32; AGX_KNOTS], t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0) * (AGX_KNOTS - 1) as f32;
    let i = (x.floor() as usize).min(AGX_KNOTS - 2);
    let f = x - i as f32;
    let p0 = table[i.saturating_sub(1)];
    let p1 = table[i];
    let p2 = table[i + 1];
    let p3 = table[(i + 2).min(AGX_KNOTS - 1)];
    p1 + 0.5
        * f
        * (p2 - p0 + f * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + f * (3.0 * (p1 - p2) + p3 - p0)))
}

/// Round-to-nearest-even IEEE-754 binary32 -> binary16 bit pattern (no extra crate dep).
fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | if mant != 0 { 0x7e00 } else { 0x7c00 };
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 0x1f {
        return sign | 0x7c00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let shifted = mant | 0x0080_0000;
        let shift = (14 - unbiased) as u32;
        let half = shifted >> shift;
        let rem = shifted & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round_up = rem > halfway || (rem == halfway && (half & 1) != 0);
        return sign | (half + u32::from(round_up)) as u16;
    }
    let half_exp = (unbiased as u16) << 10;
    let half_mant = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0);
    sign | (half_exp + half_mant + u16::from(round_up))
}

/// Baked `R16Float` texels (`AGX_LUT_WIDTH * AGX_LUT_HEIGHT` elements, row-major).
/// Each row only rises: Catmull-Rom dips where flat knots meet a step (below
/// zero in the toe), and a tone curve must not.
pub fn agx_lut_f16() -> Vec<u16> {
    let w = AGX_LUT_WIDTH as usize;
    let mut out = Vec::with_capacity(w * AGX_LUT_HEIGHT as usize);
    for table in [&AGX_BASE_LUT, &AGX_PUNCHY_LUT] {
        let mut highest = 0.0f32;
        for x in 0..w {
            let t = x as f32 / (w - 1) as f32;
            highest = highest.max(catmull_rom(table, t));
            out.push(f32_to_f16_bits(highest));
        }
    }
    out
}

/// Creates and uploads the `1024 × 2` `R16Float` AgX contrast LUT texture.
pub fn create_agx_lut_texture(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::Texture {
    let texels = agx_lut_f16();
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("PostProcess AgX LUT"),
        size: wgpu::Extent3d {
            width: AGX_LUT_WIDTH,
            height: AGX_LUT_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(AGX_LUT_WIDTH * 2),
            rows_per_image: Some(AGX_LUT_HEIGHT),
        },
        wgpu::Extent3d {
            width: AGX_LUT_WIDTH,
            height: AGX_LUT_HEIGHT,
            depth_or_array_layers: 1,
        },
    );
    tex
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = ((bits & 0x8000) as u32) << 16;
        let exp = (bits >> 10) & 0x1f;
        let mant = (bits & 0x03ff) as u32;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let val = (mant as f32) * 2.0f32.powi(-24);
            return if sign != 0 { -val } else { val };
        }
        if exp == 0x1f {
            return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
        }
        let e = ((exp as i32) - 15 + 127) as u32;
        f32::from_bits(sign | (e << 23) | (mant << 13))
    }

    #[test]
    fn agx_lut_matches_catmull_rom_and_stays_monotone() {
        let baked = agx_lut_f16();
        let w = AGX_LUT_WIDTH as usize;
        assert_eq!(baked.len(), w * 2);
        for (row, table) in [&AGX_BASE_LUT, &AGX_PUNCHY_LUT].iter().enumerate() {
            let mut prev = -1.0f32;
            for x in 0..w {
                let t = x as f32 / (w - 1) as f32;
                let exact = catmull_rom(table, t);
                let got = f16_to_f32(baked[row * w + x]);
                assert!(
                    (got - exact).abs() < 6e-4,
                    "row {row} x {x}: got {got} vs exact {exact}"
                );
                assert!(
                    got >= prev - 1e-6,
                    "row {row} x {x}: non-monotone {prev} -> {got}"
                );
                prev = got;
            }
        }
        // Bytes per row is 256-byte aligned for wgpu write_texture.
        assert_eq!((AGX_LUT_WIDTH * 2) % 256, 0);
    }
}
