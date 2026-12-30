//! What an HDR display is sent, on a GPU: the tone map's highlights above
//! white, and the display encoder's values, drawn into a float target (no
//! rounding, no dither) and read back.

use super::*;
use crate::tonemap_tests::curve_with;

const OPERATORS: [TonemapOperator; 7] = [
    TonemapOperator::Aces,
    TonemapOperator::Filmic,
    TonemapOperator::Reinhard,
    TonemapOperator::Uncharted2,
    TonemapOperator::Lottes,
    TonemapOperator::Agx,
    TonemapOperator::AgxPunchy,
];

/// What the display shows of scene-linear greys, as `fs_uber` works it out.
fn shown(operator: TonemapOperator, headroom: f32, greys: &[f32]) -> Vec<f32> {
    let settings = PostProcessSettings {
        tonemap_operator: operator,
        display_headroom: headroom,
        ..Default::default()
    };
    let inputs: Vec<[f32; 3]> = greys.iter().map(|&v| [v; 3]).collect();
    curve_with(
        &settings,
        &inputs,
        "min(apply_tonemap(x) * highlight_gain(x, grey_anchor()), vec3<f32>(display_headroom()))",
    )
    .iter()
    .map(|c| c[1])
    .collect()
}

/// Up to middle grey an HDR display shows the SDR picture; from there it is
/// never darker, always rises, and ends at the display's peak and not above.
#[test]
fn highlights_rise_to_the_peak_and_the_rest_is_the_sdr_picture() {
    if crate::test_gpu::no_adapter("highlights_rise_to_the_peak_and_the_rest_is_the_sdr_picture") {
        return;
    }
    let ramp: Vec<f32> = (0..72)
        .map(|i| 0.18 * 2f32.powf((i as f32 - 24.0) / 4.0))
        .collect();
    for operator in OPERATORS {
        let sdr = shown(operator, 1.0, &ramp);
        assert!(sdr.iter().all(|&v| v <= 1.0), "{operator:?}: {sdr:?}");
        for headroom in [1.5, 4.0, 12.5] {
            let hdr = shown(operator, headroom, &ramp);
            for (i, (sdr, hdr)) in sdr.iter().zip(&hdr).enumerate() {
                if i <= 24 {
                    assert!((sdr - hdr).abs() < 1e-5, "{operator:?} {headroom}: {i}");
                }
                assert!(hdr >= sdr, "{operator:?} {headroom}: {i} is darker");
            }
            let rises = hdr.windows(2).all(|w| w[1] >= w[0] - 1e-4);
            assert!(rises, "{operator:?} {headroom} falls: {hdr:?}");
            let peak = shown(operator, headroom, &[1e4])[0];
            assert!(
                peak <= headroom && peak > 0.95 * headroom,
                "{operator:?} {headroom}: ends at {peak}"
            );
        }
    }
}

/// `values` as greys or colours through the encoder.
fn sent(output: DisplayOutput, picture: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        adapter.request_device(&Default::default()).await.unwrap()
    });
    let size = wgpu::Extent3d {
        width: picture.len() as u32,
        height: 1,
        depth_or_array_layers: 1,
    };
    let texture = |format, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    // Full floats in and out, so that only the encoder's own error is left.
    let format = wgpu::TextureFormat::Rgba32Float;
    let source = texture(
        format,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    let texels: Vec<[f32; 4]> = picture.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect();
    queue.write_texture(
        source.as_image_copy(),
        bytemuck::cast_slice(&texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size.width * 16),
            rows_per_image: None,
        },
        size,
    );
    let surface = texture(
        format,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let row = (size.width * 16).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    DisplayEncoder::new(&device, format).encode(
        &device,
        &queue,
        &mut encoder,
        &source.create_view(&Default::default()),
        &surface.create_view(&Default::default()),
        output,
    );
    encoder.copy_texture_to_buffer(
        surface.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    let texels: &[[f32; 4]] = bytemuck::cast_slice(&mapped[..size.width as usize * 16]);
    texels.iter().map(|c| [c[0], c[1], c[2]]).collect()
}

fn assert_near(got: &[[f32; 3]], want: &[[f32; 3]]) {
    for (g, w) in got.iter().flatten().zip(want.iter().flatten()) {
        assert!((g - w).abs() < 1e-3, "{got:?}, not {want:?}");
    }
}

/// HDR10's code values for 100, 203 and 1000 cd/m² (ITU-R BT.2408, table 1:
/// 51, 58 and 75 %), and for red its place in BT.2020 (BT.2087). Light above
/// the headroom ends there.
#[test]
fn hdr10_gets_the_code_values_of_the_standard() {
    if crate::test_gpu::no_adapter("hdr10_gets_the_code_values_of_the_standard") {
        return;
    }
    let output = DisplayOutput {
        encoding: DisplayEncoding::Pq,
        white: 203.0,
        headroom: 1000.0 / 203.0,
    };
    let picture = [[0.0; 3], [100.0 / 203.0; 3], [1.0; 3], [20.0; 3]];
    let want = [[0.0; 3], [0.5081; 3], [0.5807; 3], [0.7518; 3]];
    assert_near(&sent(output, &picture), &want);

    let pq = |nits: f32| {
        let y = (nits / 10000.0).powf(0.159_301_76);
        ((0.835_937_5 + 18.851_563 * y) / (1.0 + 18.6875 * y)).powf(78.84375)
    };
    let red = sent(output, &[[1.0, 0.0, 0.0]]);
    assert_near(&red, &[[0.6274f32, 0.0691, 0.0164].map(|v| pq(v * 203.0))]);
}

/// scRGB holds linear light whose 1 is 80 cd/m²; an SDR surface without a curve
/// of its own gets sRGB values, and none above white.
#[test]
fn scrgb_is_scaled_and_sdr_is_srgb() {
    if crate::test_gpu::no_adapter("scrgb_is_scaled_and_sdr_is_srgb") {
        return;
    }
    let scrgb = DisplayOutput {
        encoding: DisplayEncoding::ExtendedLinear,
        white: 240.0 / SCRGB_WHITE_NITS,
        headroom: 4.0,
    };
    let picture = [[0.5, 1.0, -1.0], [2.0, 4.0, 9.0]];
    assert_near(
        &sent(scrgb, &picture),
        &[[1.5, 3.0, 0.0], [6.0, 12.0, 12.0]],
    );
    let sdr = sent(DisplayOutput::SDR, &[[0.0, 0.214_04, 1.0], [2.0; 3]]);
    assert_near(&sdr, &[[0.0, 0.5, 1.0], [1.0; 3]]);
}
