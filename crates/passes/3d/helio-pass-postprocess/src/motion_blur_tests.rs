//! Motion blur on a GPU: the production `apply_motion_blur` at each quality,
//! read back per pixel (an adapter is required; the tests fail rather than
//! skip).

use super::*;
use wgpu::util::DeviceExt;

const PROBE: &str = "
@group(0) @binding(30) var<storage, read_write> probe_out: array<f32>;
@compute @workgroup_size(8, 8)
fn probe_motion_blur(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = textureDimensions(hdr_input);
    if any(id.xy >= dims) { return; }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
    let color = textureLoad(hdr_input, vec2<i32>(id.xy), 0).rgb;
    probe_out[id.y * dims.x + id.x] =
        apply_motion_blur(color, uv, vec2<f32>(dims)).r;
}
";

const WIDTH: u32 = 64;
const HEIGHT: u32 = 8;
/// Every pixel moved this far right since last frame, in image pixels.
const SPEED: u32 = 32;
/// The one lit column of [`impulse`].
const SPOT: u32 = 24;

/// The bits of a half float holding the small whole number `n`.
fn half(n: u32) -> u16 {
    if n == 0 {
        return 0;
    }
    let exponent = n.ilog2();
    (((exponent + 15) << 10) | ((n << (10 - exponent)) & 0x3ff)) as u16
}

fn gpu() -> (wgpu::Device, wgpu::Queue) {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&Default::default())
            .await
            .expect("GPU adapter required for motion blur tests");
        adapter.request_device(&Default::default()).await.unwrap()
    })
}

/// The blurred red channel of the top row of `image` (a value per column),
/// with velocity `SPEED / reduced` in a velocity texture `reduced` times
/// smaller than the image.
fn blur(max_samples: u32, enabled: bool, image: fn(u32) -> u8, reduced: u32) -> Vec<f32> {
    let settings = PostProcessSettings {
        motion_blur_enabled: enabled,
        ..Default::default()
    };
    blur_with(max_samples, &settings, image, reduced)
}

/// [`blur`] with these settings.
fn blur_with(
    max_samples: u32,
    settings: &PostProcessSettings,
    image: fn(u32) -> u8,
    reduced: u32,
) -> Vec<f32> {
    let (device, queue) = gpu();
    let texture = |width: u32, height: u32, format, bytes: &[u8]| {
        device
            .create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                bytes,
            )
            .create_view(&Default::default())
    };
    let pixels: Vec<u8> = (0..HEIGHT)
        .flat_map(|_| (0..WIDTH).flat_map(move |x| [image(x); 4]))
        .collect();
    let hdr = texture(WIDTH, HEIGHT, wgpu::TextureFormat::Rgba8Unorm, &pixels);
    let (vw, vh) = (WIDTH / reduced, HEIGHT / reduced);
    let velocity: Vec<u16> = (0..vw * vh)
        .flat_map(|_| [half(SPEED / reduced), 0, 0, 0])
        .collect();
    let velocity = texture(
        vw,
        vh,
        wgpu::TextureFormat::Rgba16Float,
        bytemuck::cast_slice(&velocity),
    );
    let settings = settings.to_gpu();
    let settings = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&settings),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let bytes = u64::from(WIDTH * HEIGHT) * 4;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let readback = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let source = PostProcessPass::build_shader_source(&[]) + PROBE;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Motion blur probe"),
        source: wgpu::ShaderSource::Wgsl(helio_core::shader::resolve(&source).into_owned().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("probe_motion_blur"),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &[("MOTION_BLUR_MAX_SAMPLES", f64::from(max_samples))],
            ..Default::default()
        },
        cache: None,
    });
    let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            entry(0, settings.as_entire_binding()),
            entry(2, wgpu::BindingResource::TextureView(&hdr)),
            entry(4, wgpu::BindingResource::Sampler(&sampler)),
            entry(18, wgpu::BindingResource::TextureView(&velocity)),
            entry(30, out.as_entire_binding()),
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, bytes);
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the device finishes");
    let data = readback.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice::<u8, f32>(&data)[..WIDTH as usize].to_vec()
}

fn impulse(x: u32) -> u8 {
    if x == SPOT {
        255
    } else {
        0
    }
}

fn flat(_: u32) -> u8 {
    255
}

/// The columns the impulse was smeared over.
fn lit(row: &[f32]) -> usize {
    row.iter().filter(|v| **v > 1e-3).count()
}

/// Each quality gathers its number of taps along the motion: the same smear,
/// resolved more finely.
#[test]
fn quality_sets_the_taps_along_the_motion() {
    if crate::test_gpu::no_adapter("quality_sets_the_taps_along_the_motion") {
        return;
    }
    // 8 taps over 32 pixels reach every fourth column; 16, every second.
    for taps in [8, 16] {
        let row = blur(taps, true, impulse, 1);
        assert_eq!(lit(&row), taps as usize, "{taps}: {row:?}");
        for (x, value) in (0..).zip(&row) {
            let on = x >= SPOT && x < SPOT + SPEED && (x - SPOT) % (SPEED / taps) == 0;
            let expected = if on { 1.0 / taps as f32 } else { 0.0 };
            assert!(
                (value - expected).abs() < 2e-3,
                "{taps} taps, x {x}: {value}"
            );
        }
    }
}

/// A blurred pixel is the mean of its taps: a flat image keeps its
/// brightness at every quality.
#[test]
fn blur_keeps_the_images_brightness() {
    if crate::test_gpu::no_adapter("blur_keeps_the_images_brightness") {
        return;
    }
    for max_samples in [6, 10, 16, 32] {
        for value in blur(max_samples, true, flat, 1) {
            assert!((value - 1.0).abs() < 1e-3, "{max_samples}: {value}");
        }
    }
}

#[test]
fn off_and_a_camera_without_motion_blur_leave_the_image() {
    if crate::test_gpu::no_adapter("off_and_a_camera_without_motion_blur_leave_the_image") {
        return;
    }
    for (max_samples, enabled) in [(0, true), (16, false)] {
        let row = blur(max_samples, enabled, impulse, 1);
        assert_eq!(lit(&row), 1, "{max_samples} {enabled}: {row:?}");
        assert!((row[SPOT as usize] - 1.0).abs() < 1e-3);
    }
}

/// Velocity rendered below the image's resolution (temporal upscaling) smears
/// as far as the same motion at full resolution.
#[test]
fn reduced_resolution_velocity_moves_the_same_distance() {
    if crate::test_gpu::no_adapter("reduced_resolution_velocity_moves_the_same_distance") {
        return;
    }
    assert_eq!(blur(16, true, impulse, 1), blur(16, true, impulse, 2));
}

/// The amount is the share of the motion that is smeared, and the per-effect
/// weight fades it: half of either is the whole blur of half the motion, and
/// none leaves the image.
#[test]
fn the_amount_is_the_share_of_the_motion_smeared() {
    if crate::test_gpu::no_adapter("the_amount_is_the_share_of_the_motion_smeared") {
        return;
    }
    let row = |amount, weight| {
        let settings = PostProcessSettings {
            motion_blur_enabled: true,
            motion_blur_amount: amount,
            blend_weight_motion_blur: weight,
            ..Default::default()
        };
        blur_with(8, &settings, impulse, 1)
    };
    let last = |row: &[f32]| row.iter().rposition(|v| *v > 1e-3).unwrap() as u32;
    // 8 taps: over 32 pixels every fourth column, over 16 every second.
    assert_eq!(last(&row(1.0, 1.0)), SPOT + 28);
    let half = row(0.5, 1.0);
    assert_eq!(last(&half), SPOT + 14, "{half:?}");
    assert_eq!(half, row(1.0, 0.5));
    let none = row(0.0, 1.0);
    assert_eq!(lit(&none), 1, "{none:?}");
}
