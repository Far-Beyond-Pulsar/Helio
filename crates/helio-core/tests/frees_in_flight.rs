//! Resources the engine lets go of while GPU work that uses them is still
//! pending: recorded and not yet submitted, and submitted and not yet waited
//! for. The work must finish as recorded, with no validation error.
//!
//! The engine never destroys a buffer or texture in use. It drops references
//! (a pool that grows, a resize, a cache or pass that goes) and wgpu keeps the
//! resource for the work that names it. These tests hold every path that drops
//! to that, through the code that does the dropping.

use helio_core::gpu_cache::{release_replaced, release_replaced_buffer, GpuCache};
use pulsar_scenedb::gpu::{on_buffer_replaced, DynamicGpuBuffer};

const ROWS: u32 = 1024;
const BYTES: u64 = ROWS as u64 * 4;

fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    // An uncaptured error panics (wgpu's default), which fails the test.
    pollster::block_on(adapter.request_device(&Default::default())).ok()
}

fn values(from: u32) -> Vec<u32> {
    (from..from + ROWS).collect()
}

fn buffer(device: &wgpu::Device, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: BYTES,
        usage,
        mapped_at_creation: false,
    })
}

/// A compute pass that copies `source` to an output through a bind group the
/// cache holds, and the copy of that output to a buffer to read.
struct Copy {
    pipeline: wgpu::ComputePipeline,
    output: wgpu::Buffer,
}

impl Copy {
    fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var<storage, read> source: array<u32>;
                 @group(0) @binding(1) var<storage, read_write> output: array<u32>;
                 @compute @workgroup_size(64)
                 fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                     output[id.x] = source[id.x];
                 }"
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let output = buffer(
            device,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        Self { pipeline, output }
    }

    fn record(
        &self,
        device: &wgpu::Device,
        cache: &GpuCache,
        source: &wgpu::Buffer,
    ) -> (wgpu::CommandBuffer, wgpu::Buffer) {
        let group = cache.bind_group(
            device,
            &wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: source,
                            offset: 0,
                            size: wgpu::BufferSize::new(BYTES),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.output.as_entire_binding(),
                    },
                ],
            },
        );
        let read = buffer(
            device,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(ROWS / 64, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.output, 0, &read, 0, BYTES);
        (encoder.finish(), read)
    }
}

fn read_back(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u32> {
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = buffer.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice(&data).to_vec()
}

/// A scene pool holding `data`, whose growth the caches hear of as in the
/// engine.
fn pool(device: &wgpu::Device, queue: &wgpu::Queue, data: &[u32]) -> DynamicGpuBuffer<u32> {
    on_buffer_replaced(release_replaced_buffer);
    let pool = DynamicGpuBuffer::new(device, "in flight pool", ROWS);
    pool.write(queue, 0, data);
    pool
}

#[test]
fn a_pool_grown_under_recorded_work_leaves_it_the_old_rows() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let (copy, cache) = (Copy::new(&device), GpuCache::new());
    let mut pool = pool(&device, &queue, &values(7));
    let (commands, read) = copy.record(&device, &cache, pool.buffer());

    // Grown before the work is submitted: the old buffer has no owner left.
    assert!(pool.ensure_capacity(&device, &queue, ROWS * 4).unwrap());
    assert!(
        cache.is_empty(),
        "the group over the old buffer was let go of"
    );
    pool.write(&queue, 0, &values(900));

    queue.submit([commands]);
    assert_eq!(read_back(&device, &read), values(7));
    // And the grown pool holds what was written since.
    let (commands, read) = copy.record(&device, &cache, pool.buffer());
    queue.submit([commands]);
    assert_eq!(read_back(&device, &read), values(900));
}

#[test]
fn everything_that_named_submitted_work_can_go_before_it_finishes() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let (copy, cache) = (Copy::new(&device), GpuCache::new());
    let mut pool = pool(&device, &queue, &values(3));
    let (commands, read) = copy.record(&device, &cache, pool.buffer());
    queue.submit([commands]);

    // Nothing was waited for. The pool grows twice and goes, and so do the
    // cache, the pipeline and the output, as when a renderer is freed.
    assert!(pool.ensure_capacity(&device, &queue, ROWS * 4).unwrap());
    assert!(pool.ensure_capacity(&device, &queue, ROWS * 16).unwrap());
    drop((pool, cache, copy));

    assert_eq!(read_back(&device, &read), values(3));
}

#[test]
fn a_target_replaced_under_recorded_work_is_still_drawn_to() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let size = wgpu::Extent3d {
        width: 64,
        height: 4,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let cache = GpuCache::new();
    let view = cache.view(&texture);
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256 * 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::GREEN),
                store: wgpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    }));
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &read,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        size,
    );
    let commands = encoder.finish();

    // A resize, before the frame is submitted.
    release_replaced(std::slice::from_ref(&texture), &[[64, 4]]);
    assert!(cache.is_empty());
    drop((view, texture));

    queue.submit([commands]);
    assert!(read_back(&device, &read)
        .iter()
        .all(|texel| *texel == u32::from_le_bytes([0, 255, 0, 255])));
}
