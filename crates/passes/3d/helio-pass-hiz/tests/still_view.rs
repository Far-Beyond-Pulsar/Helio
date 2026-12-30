//! The pyramid follows a depth that changes while neither the camera nor the
//! scene does (a mesh's detail arrives, a plant sways).

use std::sync::{Arc, Mutex};

use bytemuck::Zeroable;
use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Texture};
use helio_core::graph::Demands;
use helio_core::{
    GpuCameraUniforms, PassContext, PortReads, PrepareContext, RenderGraph, RenderPass,
    SceneBufferProjection, SceneInput,
};
use helio_frame_api::{
    depth::{HIZ, HIZ_NEAREST},
    gbuffer::DEPTH,
};

const SIZE: u32 = 16;

#[derive(Clone, Copy)]
struct ProbePorts {
    pyramid: Port<Texture>,
    nearest: Port<Texture>,
}

impl Ports for ProbePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            pyramid: io.read("pyramid", HIZ),
            nearest: io.read("nearest", HIZ_NEAREST),
        }
    }
}

/// Asks for both pyramids and takes their textures out of the graph.
struct Probe {
    decls: Vec<PortDecl>,
    io: ProbePorts,
    out: Arc<Mutex<Vec<wgpu::Texture>>>,
}

impl RenderPass for Probe {
    fn name(&self) -> &'static str {
        "Probe"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, demands: &mut Demands<'_>) {
        demands.demand(self.io.nearest);
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        *self.out.lock().unwrap() = [self.io.pyramid, self.io.nearest]
            .map(|port| ctx.texture(port).expect("a pyramid"))
            .into();
        Ok(())
    }
}

/// The same camera and the same scene every frame.
struct Still {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera_buffer: wgpu::Buffer,
    camera: GpuCameraUniforms,
    buffers: SceneBufferProjection,
    frame: u64,
}

impl SceneInput for Still {
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
    fn frame_count(&self) -> u64 {
        self.frame
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera_buffer
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.camera
    }
    fn camera_generation(&self) -> u64 {
        1
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
}

fn target(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("still view"),
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// Fills the depth, as the frame's draws do after the pyramid is built.
fn draw(device: &wgpu::Device, queue: &wgpu::Queue, depth: &wgpu::TextureView, value: f32) {
    let mut encoder = device.create_command_encoder(&Default::default());
    drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("still view depth"),
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(value),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    }));
    queue.submit([encoder.finish()]);
}

/// The first texel of the pyramid's level `level`, read as its users do.
fn texel(device: &wgpu::Device, queue: &wgpu::Queue, pyramid: &wgpu::Texture, level: u32) -> f32 {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("still view read"),
        source: wgpu::ShaderSource::Wgsl(
            "@group(0) @binding(0) var pyramid: texture_2d<f32>;
             @group(0) @binding(1) var<storage, read_write> texel: f32;
             @compute @workgroup_size(1) fn main() { texel = textureLoad(pyramid, vec2<i32>(0), 0).r; }"
                .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("still view read"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("still view texel"),
            size: 4,
            usage,
            mapped_at_creation: false,
        })
    };
    let value = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let readback = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let view = pyramid.create_view(&wgpu::TextureViewDescriptor {
        base_mip_level: level,
        mip_level_count: Some(1),
        ..Default::default()
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("still view read"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: value.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&value, 0, &readback, 0, 4);
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let bytes = readback.slice(..).get_mapped_range().expect("mapped");
    bytemuck::cast_slice::<u8, f32>(&bytes)[0]
}

#[test]
fn a_still_view_follows_a_depth_that_changes() {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("skipping: no adapter");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .expect("device");
    let (device, queue) = (Arc::new(device), Arc::new(queue));

    let color = target(
        &device,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::empty(),
    );
    let depth = target(
        &device,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let (color_view, depth_view) = (
        color.create_view(&Default::default()),
        depth.create_view(&Default::default()),
    );

    let pyramid = Arc::new(Mutex::new(Vec::new()));
    let mut graph = RenderGraph::new(&device, &queue);
    graph.add_pass(Box::new(helio_pass_hiz::HiZBuildPass::new(
        &device, &queue, SIZE, SIZE,
    )));
    let (decls, io) = ProbePorts::declared(Vec::new());
    graph.add_pass(Box::new(Probe {
        decls,
        io,
        out: pyramid.clone(),
    }));
    graph.lock(SIZE, SIZE);
    let host_depth = graph.host(DEPTH).expect("the pyramid reads the depth");

    let mut scene = Still {
        camera_buffer: device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("still view camera"),
            size: 2 * std::mem::size_of::<GpuCameraUniforms>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        camera: GpuCameraUniforms::zeroed(),
        buffers: SceneBufferProjection::default(),
        frame: 0,
        device: device.clone(),
        queue: queue.clone(),
    };
    // Sky for a while (the view settles), then a surface arrives, then a nearer one.
    for (frame, value) in [0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.5]
        .into_iter()
        .enumerate()
    {
        draw(&device, &queue, &depth_view, value);
        scene.frame = frame as u64;
        graph.set_texture(host_depth, &depth, &depth_view);
        graph
            .execute(&scene, &color_view, &depth_view)
            .expect("frame");
        let pyramids = pyramid.lock().unwrap().clone();
        for (texture, name) in pyramids.iter().zip(["farthest", "nearest"]) {
            for level in [0, 2] {
                assert_eq!(
                    texel(&device, &queue, texture, level),
                    value,
                    "frame {frame}, {name}, level {level}"
                );
            }
        }
    }
}
