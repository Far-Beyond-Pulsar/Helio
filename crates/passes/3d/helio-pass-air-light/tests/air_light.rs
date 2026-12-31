//! The air's light as a graph builds it: two media ask, one volume is filled,
//! and what they read of it with the frame's snippet. Skips without a GPU
//! adapter.

use std::sync::Arc;

use glam::{Mat4, Vec3};
use helio_core::graph::ports::{Contract, Io, Port, PortDecl, Texture};
use helio_core::render_environment::{RenderEnvironment, ENVIRONMENT};
use helio_core::{
    BufferHandle, BufferKey, FrameStats, GpuCameraUniforms, PassContext, PortReads, RenderGraph,
    RenderPass, SceneBufferProjection, SceneInput,
};
use helio_feature_api::{BuildEnv, FeatureSet, FrameDesc, NodeBuild, NodeRegistry};
use helio_frame_api::air_light::{self, FORMAT, SIZE, VOLUME};
use helio_frame_api::lighting::sky;
use helio_frame_api::media;
use helio_pass_air_light::AirLightFeature;

const AMBIENT: [f32; 3] = [0.5, 1.0, 2.0];
/// The sky's mean radiance over all directions, where there is one.
const SKY: [f32; 3] = [0.25, 0.5, 1.5];
/// The scene buffers of two media: only the smoke's holds a row.
const FOG: &str = "air_light_test_fog";
const SMOKE: &str = "air_light_test_smoke";
/// What a source knows: the left half of the screen, half of it.
const KNOWN: Contract<Texture> = {
    let mut contract = VOLUME;
    contract.name = "air_light_test_source";
    contract
};
const KNOWN_LIGHT: [f32; 3] = [4.0, 2.0, 1.0];
const KNOWN_SHARE: f32 = 0.5;

struct Scene {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    data: GpuCameraUniforms,
    projection: SceneBufferProjection,
    frame: u64,
}

impl SceneInput for Scene {
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn frame_count(&self) -> u64 {
        self.frame
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.projection
    }
}

fn declared<P>(declare: impl FnOnce(&mut Io) -> P) -> (Vec<PortDecl>, P) {
    let mut io = Io::default();
    let handles = declare(&mut io);
    (io.into_ports(), handles)
}

/// Stands for a source's pass.
struct Known {
    decls: Vec<PortDecl>,
    out: Port<Texture>,
    view: wgpu::TextureView,
}

impl Known {
    fn new(view: wgpu::TextureView) -> Self {
        let (decls, out) = declared(|io| io.publish("air_light_test_source", KNOWN));
        Self { decls, out, view }
    }
}

impl RenderPass for Known {
    fn name(&self) -> &'static str {
        "Known"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        ctx.publish_view(self.out, &self.view);
        Ok(())
    }
}

/// Stands for the sky's pass, which publishes its frame and table.
struct Sky {
    decls: Vec<PortDecl>,
    frame: Port<helio_core::graph::ports::Buffer>,
    table: Port<helio_core::graph::ports::Buffer>,
    buffers: [wgpu::Buffer; 2],
}

impl Sky {
    fn new(buffers: [wgpu::Buffer; 2]) -> Self {
        let (decls, (frame, table)) = declared(|io| {
            (
                io.publish("sky_frame", sky::SKY_FRAME),
                io.publish("sky_table", sky::SKY_TABLE),
            )
        });
        Self {
            decls,
            frame,
            table,
            buffers,
        }
    }
}

impl RenderPass for Sky {
    fn name(&self) -> &'static str {
        "Sky"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        ctx.publish_buffer(self.frame, &self.buffers[0]);
        ctx.publish_buffer(self.table, &self.buffers[1]);
        Ok(())
    }
}

/// Stands for a medium: reads the volume near and far on both halves of the
/// screen.
struct Read {
    decls: Vec<PortDecl>,
    volume: Port<Texture>,
    pipeline: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    out: wgpu::Buffer,
}

const READ: &str = r#"
//!use helio_prelude
//!use frame_media
//!use frame_air_light
@group(0) @binding(0) var volume: texture_3d<f32>;
@group(0) @binding(1) var linear: sampler;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>, 4>;
@compute @workgroup_size(1)
fn main() {
    for (var i = 0u; i < 4u; i++) {
        let uv = vec2<f32>(select(0.25, 0.75, (i & 1u) == 1u), 0.4);
        let depth = select(2.0, 700.0, i >= 2u);
        out[i] = vec4<f32>(air_light_at(volume, linear, uv, depth), 1.0);
    }
}
"#;

impl RenderPass for Read {
    fn name(&self) -> &'static str {
        "Read"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let volume = ctx.view(self.volume);
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, wgpu::BindingResource::TextureView(&volume)),
                entry(1, wgpu::BindingResource::Sampler(&self.sampler)),
                entry(2, self.out.as_entire_binding()),
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        Ok(())
    }
}

/// Which parts take part in a graph.
#[derive(Clone, Copy)]
struct Setup {
    published: bool,
    source: bool,
    sky: bool,
    /// Whether the smoke is in the scene.
    smoke: bool,
}

/// The graph's passes, and what a medium read at the four points.
fn run(setup: Setup) -> Option<(Vec<String>, [[f32; 3]; 4])> {
    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        let descriptor = wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        };
        adapter.request_device(&descriptor).await.ok()
    })?;
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let buffer = |bytes: &[u8], usage| {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.len() as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytes);
        buffer
    };
    let proj = helio_core::depth::perspective(0.75, 16.0 / 9.0, 0.1);
    let data = GpuCameraUniforms::new(
        Mat4::IDENTITY,
        proj,
        Vec3::ZERO,
        0.1,
        1000.0,
        0,
        [0.0; 2],
        proj,
    );
    let camera = buffer(
        bytemuck::cast_slice(&[data; 2]),
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM,
    );
    let handle = BufferHandle {
        buffer: buffer(&[1; 64], wgpu::BufferUsages::STORAGE),
        epoch: 1,
        row_bytes: 64,
        content_generation: 1,
    };
    let rows = setup.smoke.then(|| (BufferKey::of(SMOKE), handle));

    let stats = FrameStats::new(&device);
    let frame = FrameDesc {
        width: 16,
        height: 16,
        internal_width: 16,
        internal_height: 16,
        surface_format: wgpu::TextureFormat::Rgba8Unorm,
        xr: false,
    };
    let mut env = BuildEnv::new(&device, &queue, frame, &camera, &camera, &stats, true);
    let mut registry = NodeRegistry::new();
    let features = FeatureSet::new();
    let features = if setup.published {
        features.with(AirLightFeature)
    } else {
        features
    };
    features.register_into(&mut registry);
    for prepare in registry.preparers().to_vec() {
        prepare(&mut env);
    }
    if setup.source {
        let known = known(&device, &queue);
        air_light::offer_source(
            &mut env,
            Arc::new(move |build, _| {
                build.graph.add_pass(Box::new(Known::new(known.clone())));
                Ok(Some(KNOWN))
            }),
        );
    }
    let [sky_frame, sky_table] =
        sky().map(|words| buffer(bytemuck::cast_slice(&words), wgpu::BufferUsages::UNIFORM));
    let mut graph = RenderGraph::new(&device, &queue);
    if setup.sky {
        graph.add_pass(Box::new(Sky::new([sky_frame, sky_table])));
    }
    let mut build = NodeBuild {
        graph: &mut graph,
        env: &mut env,
        params: &Default::default(),
        node_id: "media",
    };
    let answers = [FOG, SMOKE].map(|rows| air_light::request(&mut build, &[rows]).unwrap());
    let expected = setup.published.then_some(VOLUME.name);
    assert_eq!(answers.map(|a| a.map(|c| c.name)), [expected; 2]);
    let names = graph
        .nodes()
        .into_iter()
        .map(|(name, _)| name)
        .filter(|name| name != "Sky")
        .collect();

    let shader = helio_core::shader::module_with(
        &device,
        "read",
        READ,
        &[media::SNIPPET, air_light::SNIPPET],
    );
    let out = buffer(&[0; 64], wgpu::BufferUsages::STORAGE);
    let (decls, volume) = declared(|io| io.optional("air_light", VOLUME));
    graph.add_pass(Box::new(Read {
        decls,
        volume,
        pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        }),
        sampler: device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        }),
        out: out.clone(),
    }));
    graph.lock(16, 16);
    let mut scene = Scene {
        device: device.clone(),
        queue: queue.clone(),
        camera,
        data,
        projection: SceneBufferProjection::from_handles(rows),
        frame: 0,
    };
    let target = |format| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 16,
                    height: 16,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default())
    };
    let colour = target(wgpu::TextureFormat::Rgba8Unorm);
    let depth = target(wgpu::TextureFormat::Depth32Float);
    let environment = graph.host(ENVIRONMENT);
    for _ in 0..2 {
        if let Some(environment) = environment {
            graph.set_value(
                environment,
                RenderEnvironment {
                    clear_color: [0.0; 4],
                    // Its strength apart from its colour.
                    ambient_color: AMBIENT.map(|c| c * 0.5),
                    ambient_intensity: 2.0,
                    tlas: None,
                },
            );
        }
        graph.execute(&scene, &colour, &depth).unwrap();
        // The pass joins once a readback says that the smoke has a row
        // (`SceneContent::holds_rows`), and a slow one would miss both frames.
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        scene.frame += 1;
    }
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&out, 0, &staging, 0, 64);
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = staging.slice(..).get_mapped_range().unwrap();
    let read: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
    Some((
        names,
        std::array::from_fn(|i| [read[i][0], read[i][1], read[i][2]]),
    ))
}

/// A planet's sky as the frame publishes it (`SkyFrame`, `sky_table`): the
/// same everywhere, twice as bright facing up as its mean ([`SKY`]) and dark
/// facing down.
fn sky() -> [Vec<f32>; 2] {
    let mut frame = vec![0.0f32; sky::SKY_FRAME_BYTES as usize / 4];
    // The planet's centre from the camera, km, and that there is one.
    frame[..4].copy_from_slice(&[0.0, -6361.0, 0.0, 1.0]);
    // `SkyMedium`'s bottom and top radius.
    frame[40..42].copy_from_slice(&[6360.0, 6460.0]);
    // One sun: its direction and its light; how many there are.
    frame[80..83].copy_from_slice(&[0.6, 0.8, 0.0]);
    frame[84..87].copy_from_slice(&[1.0; 3]);
    frame[464] = f32::from_bits(1);
    let [r, g, b] = SKY;
    let mut entry = [[0.0f32; 4]; 6];
    // The harmonics' constant and their one along up.
    entry[0] = [r, g, b, 0.0].map(|c| c / 0.282_095);
    entry[1] = [r, g, b, 0.0].map(|c| c / 0.488_603);
    let table = entry.repeat(sky::SKY_TABLE_ENTRIES as usize);
    [frame, table.into_flattened()]
}

/// The source's volume: [`KNOWN_LIGHT`] on the left half of the screen.
fn known(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let half = |v: f32| -> u16 {
        if v == 0.0 {
            0
        } else {
            ((v.log2() as i32 + 15) as u16) << 10
        }
    };
    let [r, g, b] = KNOWN_LIGHT.map(half);
    let texels: Vec<[u16; 4]> = (0..SIZE[0] * SIZE[1] * SIZE[2])
        .map(|i| {
            if i % SIZE[0] < SIZE[0] / 2 {
                [r, g, b, half(KNOWN_SHARE)]
            } else {
                [0; 4]
            }
        })
        .collect();
    use wgpu::util::DeviceExt;
    device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("known"),
                size: wgpu::Extent3d {
                    width: SIZE[0],
                    height: SIZE[1],
                    depth_or_array_layers: SIZE[2],
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&texels),
        )
        .create_view(&Default::default())
}

fn close(seen: [f32; 3], want: [f32; 3], what: &str) {
    for (seen, want) in seen.into_iter().zip(want) {
        assert!(
            (seen - want).abs() <= 0.002 * want.max(1.0),
            "{what}: {seen}, want {want}"
        );
    }
}

/// Without a sky the air takes the ambient light a surface does, over every
/// direction: `surface_ambient`'s hemisphere from the colour above to 0.15 of
/// it below, a mean of 0.575.
#[test]
fn without_a_sky_the_air_holds_the_ambient_light() {
    let Some((passes, read)) = run(Setup {
        published: true,
        source: false,
        sky: false,
        smoke: true,
    }) else {
        return;
    };
    assert_eq!(passes, ["AirLight"], "two media share one volume");
    for (i, seen) in read.into_iter().enumerate() {
        close(seen, AMBIENT.map(|c| c * 0.575), &format!("point {i}"));
    }
}

/// Under a sky the air takes its light from all sides, and none of the
/// ambient light.
#[test]
fn under_a_sky_the_air_holds_its_light() {
    let Some((_, read)) = run(Setup {
        published: true,
        source: false,
        sky: true,
        smoke: true,
    }) else {
        return;
    };
    for (i, seen) in read.into_iter().enumerate() {
        close(seen, SKY, &format!("point {i}"));
    }
}

/// Where a source answers for a share of the light, the volume is mixed
/// towards it by that share.
#[test]
fn a_source_takes_its_share() {
    let Some((passes, read)) = run(Setup {
        published: true,
        source: true,
        sky: false,
        smoke: true,
    }) else {
        return;
    };
    assert_eq!(passes, ["Known", "AirLight"]);
    for (i, seen) in read.into_iter().enumerate() {
        let share = if i & 1 == 0 { KNOWN_SHARE } else { 0.0 };
        let want =
            std::array::from_fn(|c| KNOWN_LIGHT[c] * share + AMBIENT[c] * 0.575 * (1.0 - share));
        close(seen, want, &format!("point {i}"));
    }
}

/// With no medium in the scene the pass does not run; without a publisher a
/// medium is told so and binds the stand-in. Either way it reads no light.
#[test]
fn no_medium_or_no_publisher_costs_nothing() {
    for (published, smoke) in [(true, false), (false, true)] {
        let setup = Setup {
            published,
            source: false,
            sky: false,
            smoke,
        };
        let Some((passes, read)) = run(setup) else {
            return;
        };
        assert_eq!(passes.len(), usize::from(published));
        assert_eq!(read, [[0.0; 3]; 4]);
    }
}
