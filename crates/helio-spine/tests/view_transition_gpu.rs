//! The view transition on a real device (skipped without one): the fade mixes
//! the target toward the colour; a dissolve holds the image it first sees and
//! mixes it over the next ones; a weight of 0 releases it.

use helio_frame_api::view::ViewTransition;
use helio_spine::view_transition::ViewTransitionBlend;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SIZE: u32 = 4;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    target: wgpu::Texture,
}

fn gpu() -> Option<Gpu> {
    let instance = wgpu::Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: Default::default(),
    });
    Some(Gpu {
        device,
        queue,
        target,
    })
}

/// Draws a frame of `world` (linear), then the transition, and reads a pixel.
fn frame(
    gpu: &Gpu,
    blend: &mut ViewTransitionBlend,
    world: [f64; 3],
    transition: ViewTransition,
) -> [u8; 4] {
    let view = gpu.target.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: world[0],
                    g: world[1],
                    b: world[2],
                    a: 1.0,
                }),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    }));
    blend.set(transition);
    let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
    blend.encode(&gpu.device, &mut cmds, &view, |buffer, bytes| {
        gpu.queue.write_buffer(buffer, 0, bytes);
    });
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256 * u64::from(SIZE),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        gpu.target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        gpu.target.size(),
    );
    gpu.queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let data = readback.slice(..).get_mapped_range().unwrap();
    [data[0], data[1], data[2], data[3]]
}

fn near(got: [u8; 4], want: [u8; 3]) {
    let ok = (0..3).all(|i| got[i].abs_diff(want[i]) <= 2);
    assert!(ok, "{got:?} is not {want:?}");
    assert_eq!(got[3], 255, "the frame stays opaque");
}

#[test]
fn a_fade_mixes_the_target_toward_the_colour() {
    let Some(gpu) = gpu() else { return };
    let mut blend = ViewTransitionBlend::new(&gpu.device, FORMAT);
    let red = [1.0, 0.0, 0.0];
    near(
        frame(&gpu, &mut blend, red, ViewTransition::default()),
        [255, 0, 0],
    );
    let half = ViewTransition {
        fade: 0.5,
        ..Default::default()
    };
    near(frame(&gpu, &mut blend, red, half), [128, 0, 0]);
    let white = ViewTransition {
        fade: 1.0,
        fade_color: [1.0; 3],
        ..Default::default()
    };
    near(frame(&gpu, &mut blend, red, white), [255, 255, 255]);
}

#[test]
fn a_dissolve_holds_the_first_image_and_mixes_it_over_the_next() {
    let Some(gpu) = gpu() else { return };
    let mut blend = ViewTransitionBlend::new(&gpu.device, FORMAT);
    let (red, blue) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let at = |hold, dissolve| ViewTransition {
        hold,
        dissolve,
        ..Default::default()
    };
    near(frame(&gpu, &mut blend, red, at(1, 1.0)), [255, 0, 0]);
    near(frame(&gpu, &mut blend, blue, at(1, 0.75)), [191, 0, 64]);
    near(frame(&gpu, &mut blend, blue, at(1, 0.25)), [64, 0, 191]);
    // A new hold takes the image of its first frame.
    near(frame(&gpu, &mut blend, blue, at(2, 1.0)), [0, 0, 255]);
    near(frame(&gpu, &mut blend, red, at(2, 0.5)), [128, 0, 128]);
    // Released: the same hold later takes a fresh image.
    near(frame(&gpu, &mut blend, red, at(2, 0.0)), [255, 0, 0]);
    near(frame(&gpu, &mut blend, red, at(2, 1.0)), [255, 0, 0]);
    near(frame(&gpu, &mut blend, blue, at(2, 1.0)), [255, 0, 0]);
    // A fade covers the dissolved image.
    let faded = ViewTransition {
        fade: 1.0,
        ..at(2, 0.5)
    };
    near(frame(&gpu, &mut blend, blue, faded), [0, 0, 0]);
}
