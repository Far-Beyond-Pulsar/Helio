//! The whole pass from scene light to the bytes of the picture: a ramp of HDR
//! light goes in through the graph, and what is in the target is what exposure,
//! grade, tone curve and output encoding make of it, in that order. The parts
//! have tests of their own; this one fails when they are put together another
//! way. Skipped without a GPU.

use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Texture};
use helio_core::{GpuCameraUniforms, PassContext, PassIo, RenderGraph, RenderPass, SceneInput};
use helio_pass_postprocess::{
    PostProcessPass, PostProcessSettings, TonemapOperator, POST_SETTINGS,
};
use std::sync::Arc;

/// Pixels of the ramp, from black to 16 times white.
const RAMP: u32 = 64;

fn ramp(x: u32) -> f32 {
    16.0 * (x as f32 / (RAMP - 1) as f32).powi(3)
}

/// Publishes the ramp as the scene's colour, and the settings.
struct Source {
    ports: Vec<PortDecl>,
    color: Port<Texture>,
    settings: Port<Buffer>,
    ramp: wgpu::TextureView,
    uniforms: wgpu::Buffer,
}

impl RenderPass for Source {
    fn name(&self) -> &'static str {
        "ramp"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_view(self.color, &self.ramp);
        ports.publish_buffer(self.settings, &self.uniforms);
    }
    fn execute(&mut self, _ctx: &mut PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

struct Frame {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    camera_data: GpuCameraUniforms,
    buffers: helio_core::SceneBufferProjection,
}

impl SceneInput for Frame {
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
    fn frame_count(&self) -> u64 {
        0
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.camera_data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn scene_buffers(&self) -> &helio_core::SceneBufferProjection {
        &self.buffers
    }
}

fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    Some((Arc::new(device), Arc::new(queue)))
}

/// A half float of `v`, which is 0 or in its normal range.
fn half(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    (((bits >> 23) as u16 + 15 - 127) << 10) | ((bits >> 13) & 0x3ff) as u16
}

/// The bytes a target of `format` holds for the ramp under `settings`.
fn drawn(format: wgpu::TextureFormat, settings: &PostProcessSettings) -> Option<Vec<[u8; 4]>> {
    let (device, queue) = gpu()?;
    let extent = wgpu::Extent3d {
        width: RAMP,
        height: 8,
        depth_or_array_layers: 1,
    };
    let texture = |format, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let buffer = |contents: &[u8], usage| {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: contents.len() as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, contents);
        buffer
    };
    let sampled = wgpu::TextureUsages::TEXTURE_BINDING;
    let light = texture(
        wgpu::TextureFormat::Rgba16Float,
        sampled | wgpu::TextureUsages::COPY_DST,
    );
    let row: Vec<[u16; 4]> = (0..RAMP)
        .map(|x| [half(ramp(x)), half(ramp(x)), half(ramp(x)), half(1.0)])
        .collect();
    queue.write_texture(
        light.as_image_copy(),
        bytemuck::cast_slice(&row.repeat(extent.height as usize)),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(RAMP * 8),
            rows_per_image: None,
        },
        extent,
    );
    let depth = texture(
        wgpu::TextureFormat::Depth32Float,
        sampled | wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let target = texture(
        format,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );

    let camera_data: GpuCameraUniforms = bytemuck::Zeroable::zeroed();
    let camera = buffer(
        bytemuck::cast_slice(&[camera_data, camera_data]),
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM,
    );
    let mut io = Io::default();
    let color = io.publish("color", helio_frame_api::color::SCENE_COLOR);
    let post = io.publish("settings", POST_SETTINGS);
    let mut graph = RenderGraph::new(&device, &queue);
    graph.add_pass(Box::new(Source {
        ports: io.into_ports(),
        color,
        settings: post,
        ramp: light.create_view(&Default::default()),
        uniforms: buffer(
            bytemuck::bytes_of(&settings.to_gpu()),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE,
        ),
    }));
    graph.add_pass(Box::new(PostProcessPass::new(
        &device,
        &queue,
        extent.width,
        extent.height,
        format,
    )));
    graph.lock(extent.width, extent.height);
    let frame = Frame {
        device: device.clone(),
        queue: queue.clone(),
        camera,
        camera_data,
        buffers: helio_core::SceneBufferProjection::empty(),
    };
    graph
        .execute(
            &frame,
            &target.create_view(&Default::default()),
            &depth.create_view(&Default::default()),
        )
        .expect("the frame renders");

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(RAMP * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(RAMP * 4),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            height: 1,
            ..extent
        },
    );
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("the picture maps"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the GPU finishes");
    let mapped = readback.slice(..).get_mapped_range().expect("it is mapped");
    Some(bytemuck::cast_slice(&mapped).to_vec())
}

fn srgb(linear: f32) -> f32 {
    if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

/// Exposure (one stop up) and the grade's gain act on scene light, the tone
/// curve (`x / (1 + x)`) takes their product, and the encoding comes last and
/// once: sRGB for a target that is, plain for one that is not. Exposure after
/// the curve would double the picture; a second encoding would lift its darks
/// by tens of steps.
#[test]
fn light_is_exposed_graded_tone_mapped_and_then_encoded_once() {
    const GAIN: [f32; 3] = [1.0, 0.5, 0.25];
    let settings = PostProcessSettings {
        exposure_compensation: 1.0,
        color_gain: GAIN,
        tonemap_operator: TonemapOperator::Reinhard,
        local_exposure_highlight_contrast: 1.0,
        local_exposure_shadow_contrast: 1.0,
        local_exposure_detail_strength: 1.0,
        ..Default::default()
    };
    for (format, encode) in [
        (wgpu::TextureFormat::Rgba8UnormSrgb, srgb as fn(f32) -> f32),
        (wgpu::TextureFormat::Rgba8Unorm, |linear| linear),
    ] {
        let Some(picture) = drawn(format, &settings) else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: display order");
            return;
        };
        for (x, pixel) in picture.iter().enumerate() {
            for (channel, gain) in GAIN.iter().enumerate() {
                let light = ramp(x as u32) * 2.0 * gain;
                let want = encode(light / (1.0 + light)) * 255.0;
                let got = f32::from(pixel[channel]);
                // The dither moves a value by less than a step, rounding by half.
                assert!(
                    (got - want).abs() <= 1.5,
                    "{format:?}, pixel {x}, channel {channel}: {got}, not {want}"
                );
            }
        }
    }
}
