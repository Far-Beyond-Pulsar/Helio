//! The dither on a GPU: the production `dither` drawn into real 8 bit
//! targets, which do the rounding themselves, and read back. (10 bits are left
//! out: the software card cuts those off instead of rounding.)

use super::*;
use wgpu::TextureFormat as Format;

/// Each column has one colour. The rows are what its dither spreads it over.
const COLUMNS: u32 = 512;
const ROWS: u32 = 128;

/// What a target of `format` holds, in its own steps, where the pixel at `x`, `y`
/// is given the value `value` (WGSL, in steps of the format as it is shown),
/// after `written`: the dither, or `color` for what the card does on its own.
fn drawn(format: Format, value: &str, written: &str) -> Vec<[u32; 3]> {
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
    let y = floor(in.pos.y);
    let shown = vec3<f32>({value}) / {steps:.1};
    let color = select(shown, srgb_decode(shown), OUTPUT_IS_SRGB);
    return vec4<f32>({written}, 1.0);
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

const DITHERED: &str = "dither(color, in.pos.xy)";

/// How far from the middle between two steps a card may go over to the next one.
/// Cards approximate the sRGB curve, each in its own way: Direct3D asks for 0.1,
/// which an RTX 4090 just keeps, and the software one is up to 0.17 off.
const FURTHEST: f64 = 0.2;

/// Where this card goes over from each step of `format` to the next, measured
/// without the dither, to 1/200 of a step. The ideal is the middle, `step + 0.5`.
fn card_steps(format: Format) -> Vec<f64> {
    let last = output_steps(format) as u32;
    // Two columns for each step, half a row apart, over 0.64 around the middle.
    let texels = drawn(
        format,
        &format!("min(floor(x / 2.0), {last}.0 - 1.0) + 0.18 + (y + 0.5 * (x % 2.0)) / 200.0"),
        "color",
    );
    let steps = (0..last).map(|step| {
        let pixels = (0..ROWS).flat_map(|y| [0, 1].map(|half| y * COLUMNS + 2 * step + half));
        let below = pixels.filter(|at| texels[*at as usize][1] <= step).count();
        f64::from(step) + 0.18 + below as f64 / 400.0
    });
    steps.collect()
}

/// How far the dither moves `value` at most, of `last` steps: as `dithered` does.
fn reach(value: f64, last: usize) -> f64 {
    (value.min(last as f64 - value) + 0.399).min(0.499)
}

/// The mean of a dithered `value` on a card that goes over at `steps`: how much
/// of the dither's range lies beyond each of them.
fn mean_on(steps: &[f64], value: f64) -> f64 {
    let reach = reach(value, steps.len());
    let beyond = |step: &f64| ((value + reach - step) / (2.0 * reach)).clamp(0.0, 1.0);
    steps.iter().map(beyond).sum()
}

/// The card's own rounding is close to the middle between two steps, which is
/// what the other tests, and the dither, build on.
#[test]
fn a_card_rounds_near_the_middle_between_two_steps() {
    if crate::test_gpu::no_adapter("a_card_rounds_near_the_middle_between_two_steps") {
        return;
    }
    for format in FORMATS {
        let steps = card_steps(format);
        let off = |(step, at): (usize, &f64)| (at - step as f64 - 0.5, step);
        let most = steps
            .iter()
            .enumerate()
            .map(off)
            .fold(
                (0.0_f64, 0),
                |a, b| {
                    if b.0.abs() > a.0.abs() {
                        b
                    } else {
                        a
                    }
                },
            );
        assert!(most.0.abs() < FURTHEST, "{format:?}: {most:?}");
    }
}

/// A gradient of 8 steps over 512 pixels has no bands: each column shows its own
/// value as the mean of its pixels, by night as by day, as exactly as the card
/// itself rounds, and no pixel is further off than the step next to it.
#[test]
fn a_slow_gradient_has_no_bands() {
    if crate::test_gpu::no_adapter("a_slow_gradient_has_no_bands") {
        return;
    }
    for format in FORMATS {
        let steps = card_steps(format);
        for from in [0.0, 60.0, 240.0] {
            let texels = drawn(format, &format!("{from:.1} + x / 64.0"), DITHERED);
            for x in 0..COLUMNS {
                let value = from + f64::from(x) / 64.0;
                let mean = mean_on(&steps, value);
                let column = || (0..ROWS).map(|y| texels[(y * COLUMNS + x) as usize]);
                for channel in 0..3 {
                    let sum: f64 = column().map(|texel| f64::from(texel[channel])).sum();
                    let off = (sum / f64::from(ROWS) - mean).abs();
                    // 128 pixels say how much there is between two steps to 1/64,
                    // and the card's own steps are known to 1/200.
                    let most = 1.0 / 32.0;
                    assert!(off < most, "{format:?} {value}: {off} off {mean}");
                    let near = |texel: [u32; 3]| {
                        (f64::from(texel[channel]) - value).abs() < 1.0 + FURTHEST
                    };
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
        let steps = card_steps(format);
        let texels = drawn(format, &format!("min(x, {last}.0)"), DITHERED);
        for x in 0..COLUMNS {
            let is = x.min(last);
            // How far the card's own steps reach into the dither's range, as
            // exactly as they are known.
            let far = reach(f64::from(is), steps.len()) + 0.005;
            let over = |at: &f64| (far - (at - f64::from(is)).abs()).max(0.0);
            let over: f64 = steps.iter().map(over).sum();
            for channel in 0..3 {
                let column = (0..ROWS).map(|y| texels[(y * COLUMNS + x) as usize][channel]);
                let others = column.filter(|step| *step != is).count() as f64 / f64::from(ROWS);
                let most = if over > 0.0 { over + 1.0 / 20.0 } else { 0.0 };
                assert!(others <= most, "{format:?} {is}: {others} of {most}");
                let is_end = is == 0 || is == last;
                assert!(others == 0.0 || !is_end, "{format:?}: black and white");
            }
        }
    }
}

/// Black and white stay what they are on every card that Direct3D allows, also on
/// one that goes over to the next step a tenth of a step early. A GeForce does so
/// in sRGB. Here the shader adds that tenth, so that any card shows it.
#[test]
fn black_and_white_stay_where_a_card_rounds_early() {
    if crate::test_gpu::no_adapter("black_and_white_stay_where_a_card_rounds_early") {
        return;
    }
    let texels = drawn(
        Format::Rgba8Unorm,
        "select(0.0, 255.0, x >= 256.0)",
        "dither(color, in.pos.xy) + select(0.1, -0.1, x >= 256.0) / 255.0",
    );
    for (at, texel) in texels.iter().enumerate() {
        let is = if at as u32 % COLUMNS < 256 { 0 } else { 255 };
        assert_eq!(*texel, [is; 3], "pixel {at}");
    }
}

/// The dither is as fine as the output, and a float one holds what it is given.
#[test]
fn the_steps_are_those_of_the_format() {
    assert_eq!(output_steps(Format::Bgra8UnormSrgb), 255.0);
    assert_eq!(output_steps(Format::Rgb10a2Unorm), 1023.0);
    assert_eq!(output_steps(Format::Rgba16Float), 0.0);
}
