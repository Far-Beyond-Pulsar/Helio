//! [`helio_capture::settle`] against a pass that draws like a material's: its
//! pipeline is asked for a few frames in (as the object batch's material keys
//! arrive from the GPU), compiles off the frame, and nothing is drawn until it
//! is there.
//!
//! Needs a GPU device; without one the test skips.

use std::sync::Arc;
use std::time::Duration;

use helio::{Camera, PassBuildContext, Renderer, RendererBuilder, RendererConfig};
use helio_core::compile::Compiling;
use helio_core::{PassContext, RenderGraph, RenderPass};
use pulsar_scenedb::gpu::{EngineGpuContext, GpuMirrorHandle, SceneGpuConfig, SceneGpuStore};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SIZE: u32 = 16;
/// The frame that asks for the pipeline.
const ASKS_AT: u32 = 3;

#[derive(Default)]
struct Late {
    frames: u32,
    pipeline: Option<Compiling<()>>,
}

impl RenderPass for Late {
    fn name(&self) -> &'static str {
        "Late"
    }

    fn needs_frame(&self) -> bool {
        self.pipeline.as_ref().is_some_and(Compiling::is_pending)
    }

    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        self.frames += 1;
        if self.frames == ASKS_AT {
            self.pipeline = Some(Compiling::start(ctx.device, "late", |_| {
                std::thread::sleep(Duration::from_millis(300));
            }));
        }
        let drawn = self.pipeline.as_ref().and_then(Compiling::ready).is_some();
        let colour = if drawn {
            wgpu::Color::RED
        } else {
            wgpu::Color::BLACK
        };
        let target = ctx.target;
        ctx.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Late"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(colour),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        Ok(())
    }
}

struct Host {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    target: wgpu::Texture,
}

impl Host {
    fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: helio::required_wgpu_features(adapter.features()),
            required_limits: helio::required_wgpu_limits(adapter.limits()),
            experimental_features: helio::required_experimental_features(adapter.features()),
            ..Default::default()
        }))
        .ok()?;
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("settle target"),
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
            texture_binding_view_dimension: None,
        });
        Some(Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            target,
        })
    }

    fn renderer(&self) -> Renderer {
        let context = EngineGpuContext::new(self.device.clone(), self.queue.clone());
        let store = SceneGpuStore::new(
            &context,
            SceneGpuConfig {
                classes: Vec::new(),
                tombstone_headroom: 0,
                max_cells_metadata: 0,
            },
        );
        let mirror = GpuMirrorHandle::new(Arc::new(store), self.queue.clone());
        RendererBuilder::new(RendererConfig::new(SIZE, SIZE, FORMAT), mirror)
            .with_external_device()
            .with_pipeline("late", |ctx: PassBuildContext<'_>| {
                let mut graph = RenderGraph::new_with_external_device(ctx.device, ctx.queue);
                graph.add_pass(Box::new(Late::default()));
                graph.lock_sized(ctx.config.render_size());
                graph
            })
            .build(self.device.clone(), self.queue.clone(), SIZE, SIZE, FORMAT)
    }

    fn draw(&self, renderer: &mut Renderer) -> helio_core::Result<()> {
        let camera = Camera::perspective_look_at(
            glam::Vec3::Z,
            glam::Vec3::ZERO,
            glam::Vec3::Y,
            1.0,
            1.0,
            0.1,
            10.0,
        );
        renderer.render(&camera, &self.target.create_view(&Default::default()))
    }

    /// The first pixel of the picture.
    fn pixel(&self) -> [u8; 4] {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("settle readback"),
            size: u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT * SIZE),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    rows_per_image: Some(SIZE),
                },
            },
            self.target.size(),
        );
        self.queue.submit([encoder.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |mapped| mapped.expect("map"));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the GPU");
        let bytes = buffer.slice(..).get_mapped_range().expect("mapped");
        [bytes[0], bytes[1], bytes[2], bytes[3]]
    }
}

#[test]
fn a_picture_taken_after_settling_has_what_its_pipelines_draw() {
    let Some(host) = Host::new() else {
        eprintln!("no GPU device: skipped");
        return;
    };
    // A fixed number of frames, quicker than the compile: black.
    let mut renderer = host.renderer();
    for _ in 0..=ASKS_AT {
        host.draw(&mut renderer).expect("frame");
    }
    assert_eq!(host.pixel(), [0, 0, 0, 255], "drawn without the pipeline");

    let mut renderer = host.renderer();
    helio_capture::settle(&mut renderer, |renderer| host.draw(renderer)).expect("settles");
    assert_eq!(host.pixel(), [255, 0, 0, 255]);
}
