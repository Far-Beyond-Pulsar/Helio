//! The dither on a GPU: the production `dither` drawn into real 8 bit
//! targets, which do the rounding themselves, and read back. (10 bits are left
//! out: the software card cuts those off instead of rounding.)

use super::*;
use wgpu::TextureFormat as Format;

/// Each column has one colour. The rows are what its dither spreads it over.
const COLUMNS: u32 = 512;
const ROWS: u32 = 128;

/// What a target of `format` holds, in its own steps, where column `x` is given
/// the value `value` (WGSL, in steps of the format as it is shown).
fn drawn(format: Format, value: &str) -> Vec<[u32; 3]> {
    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&Default::default())
            .await
            .expect("GPU adapter required for the dither tests");
        adapter.request_device(&Default::default()).await.unwrap()
    });
    let steps = output_steps(format);
    let source = format!(
        "{}
@fragment
fn fs_column(in: VOut) -> @location(0) vec4<f32> {{
    let x = floor(in.pos.x);
    let shown = vec3<f32>({value}) / {steps:.1};
    let color = select(shown, srgb_decode(shown), OUTPUT_IS_SRGB);
    return vec4<f32>(dither(color, in.pos.xy), 1.0);
}}
",
        PostProcessPass::build_shader_source(&[])
    );
    let module = helio_core::shader::module(&device, "Dither test", &source);
    let pipeline = helio_core::shader::create_render_pipeline(
        &device,
        wgpu::RenderPipelineDescriptor {
            label: Some("Dither test"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_column"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &output_constants(format),
                    ..Default::default()
                },
                targets: &[Some(format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        },
    );
    let size = wgpu::Extent3d {
        width: COLUMNS,
        height: ROWS,
        depth_or_array_layers: 1,
    };
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(COLUMNS * ROWS * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let view = target.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations::default(),
            })],
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(COLUMNS * 4),
                rows_per_image: None,
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the device finishes");
    let data = readback.slice(..).get_mapped_range().unwrap();
    let texels = data
        .chunks_exact(4)
        .map(|texel| [0, 1, 2].map(|channel| u32::from(texel[channel])));
    texels.collect()
}

const FORMATS: [Format; 2] = [Format::Rgba8UnormSrgb, Format::Rgba8Unorm];

/// How far off the card's own way from linear light to `format` may be, in steps.
/// Cards approximate the sRGB curve, and Direct3D lets them be 0.6 off. The
/// software one is up to 0.17, evenly along the curve.
fn conversion(format: Format) -> f64 {
    if format == Format::Rgba8UnormSrgb {
        0.2
    } else {
        0.0
    }
}

/// A gradient of 8 steps over 512 pixels has no bands: each column shows its own
/// value as the mean of its pixels, by night as by day, and no pixel is further
/// off than the step next to it.
#[test]
fn a_slow_gradient_has_no_bands() {
    if crate::test_gpu::no_adapter("a_slow_gradient_has_no_bands") {
        return;
    }
    for format in FORMATS {
        for from in [0.0, 60.0, 240.0] {
            let texels = drawn(format, &format!("{from:.1} + x / 64.0"));
            for x in 0..COLUMNS {
                let value = from + f64::from(x) / 64.0;
                let column = || (0..ROWS).map(|y| texels[(y * COLUMNS + x) as usize]);
                for channel in 0..3 {
                    let sum: f64 = column().map(|texel| f64::from(texel[channel])).sum();
                    let off = (sum / f64::from(ROWS) - value).abs();
                    // 128 pixels say how much there is between two steps to 1/64.
                    let most = 1.0 / 40.0 + conversion(format);
                    assert!(off < most, "{format:?} {value}: {off} off");
                    let most = 1.0 + conversion(format);
                    let near = |texel: [u32; 3]| (f64::from(texel[channel]) - value).abs() < most;
                    assert!(column().all(near), "{format:?} {value}");
                }
            }
        }
    }
}

/// What is a step of the output already is left alone: black, white, and a flat
/// colour that somebody chose, but for where the card itself is off.
#[test]
fn a_colour_of_the_output_stays_what_it_is() {
    if crate::test_gpu::no_adapter("a_colour_of_the_output_stays_what_it_is") {
        return;
    }
    for format in FORMATS {
        let last = output_steps(format) as u32;
        let texels = drawn(format, &format!("min(x, {last}.0)"));
        for x in 0..COLUMNS {
            let is = x.min(last);
            let column = (0..ROWS).map(|y| texels[(y * COLUMNS + x) as usize]);
            let others = column.filter(|texel| *texel != [is; 3]).count() as f64;
            // Each of the three channels is off in its own pixels.
            let most = 3.0 * conversion(format) * f64::from(ROWS);
            assert!(others <= most, "{format:?} {is}: {others} pixels");
            let is_end = is == 0 || is == last;
            assert!(others == 0.0 || !is_end, "{format:?}: black and white");
        }
    }
}

/// The dither is as fine as the output, and a float one holds what it is given.
#[test]
fn the_steps_are_those_of_the_format() {
    assert_eq!(output_steps(Format::Bgra8UnormSrgb), 255.0);
    assert_eq!(output_steps(Format::Rgb10a2Unorm), 1023.0);
    assert_eq!(output_steps(Format::Rgba16Float), 0.0);
}
