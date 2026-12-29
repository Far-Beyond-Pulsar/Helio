//! The shelter map as a graph makes it and a shader reads it, over a scene of
//! the test's own: a roof over the ground. Skips without a GPU adapter.

use std::sync::Arc;

use glam::{DVec3, Mat4, Vec3};
use helio_core::graph::ports::{Access, Buffer, Io, Port, PortDecl, Texture};
use helio_core::{
    FrameStats, GpuCameraUniforms, PassContext, PortReads, RenderGraph, RenderPass,
    SceneBufferProjection, SceneInput,
};
use helio_feature_api::{BuildEnv, FeatureSet, FrameDesc, NodeBuild, NodeRegistry};
use helio_frame_api::rays::stream::{self, Stream, Tracer, TracerId};
use helio_frame_api::shelter::{self, Level, PARTS};
use helio_pass_shelter::ShelterFeature;

/// Places asked in a frame.
const PLACES: usize = 64;

struct Scene {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    data: GpuCameraUniforms,
    projection: SceneBufferProjection,
    origin: DVec3,
    frame: u64,
}

impl SceneInput for Scene {
    fn world_origin(&self) -> DVec3 {
        self.origin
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

/// A roof 4 m over the ground at 0, 8 m along each side, its middle at `x`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Roof {
    lo: [f32; 4],
    hi: [f32; 4],
}

impl Roof {
    const HEIGHT: f64 = 4.0;
    const HALF: f64 = 4.0;

    fn at(middle: DVec3, origin: DVec3) -> Self {
        let half = DVec3::new(Self::HALF, 0.0, Self::HALF);
        let up = DVec3::Y * Self::HEIGHT;
        let to = |p: DVec3| (p + up - origin).as_vec3().extend(0.0).to_array();
        Self {
            lo: to(middle - half),
            hi: to(middle + half),
        }
    }
}

/// Answers rays that go straight down.
const TRACER: &str = r#"//!use frame_ray_stream
struct Roof { lo: vec4<f32>, hi: vec4<f32> }
@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> rays: array<SceneRay>;
@group(0) @binding(2) var<storage, read_write> hits: array<SceneHit>;
@group(0) @binding(3) var<uniform> roof: Roof;
@compute @workgroup_size(RAY_STREAM_GROUP)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count { return; }
    let ray = rays[row];
    let o = ray.origin;
    let is_under = all(o.xz > roof.lo.xz) && all(o.xz < roof.hi.xz) && o.y > roof.lo.y;
    let t = o.y - select(roof.lo.y - 4.0, roof.lo.y, is_under);
    if t <= 0.0 || t >= scene_hit_reach(ray, hits[row]) { return; }
    hits[row] = scene_nearest(1u, t, false, 0u, 0u, 0u);
}
"#;

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn pipeline(
    device: &wgpu::Device,
    source: &str,
    snippet: helio_core::shader::ShaderSnippet,
) -> wgpu::ComputePipeline {
    let module = helio_core::shader::module_with(device, "test", source, &[snippet]);
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: None,
        compilation_options: Default::default(),
        cache: None,
    })
}

struct Trace {
    decls: Vec<PortDecl>,
    bound: [Port<Buffer>; 3],
    pipeline: wgpu::ComputePipeline,
    roof: wgpu::Buffer,
}

impl RenderPass for Trace {
    fn name(&self) -> &'static str {
        "TestTrace"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let [header, rays, hits] = self.bound.map(|port| ctx.buffer(port));
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, &header),
                entry(1, &rays),
                entry(2, &hits),
                entry(3, &self.roof),
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups_indirect(&header, 0);
        Ok(())
    }
}

fn tracer(roof: wgpu::Buffer) -> Tracer {
    Tracer {
        name: "test",
        supported: Arc::new(|_| true),
        trace: Arc::new(move |build, stream: &Stream, _: TracerId| {
            let mut io = Io::default();
            let of = [stream.header_contract(), stream.rays_contract()];
            let [header, rays] = of.map(|c| io.read(c.name, c));
            let hits = stream.hits_contract();
            let hits = io.modify(hits.name, hits, Access::StorageReadWrite);
            build.graph.add_pass(Box::new(Trace {
                decls: io.into_ports(),
                bound: [header, rays, hits],
                pipeline: pipeline(build.env.device, TRACER, stream::SNIPPET),
                roof: roof.clone(),
            }));
            Ok(())
        }),
        surface: Arc::new(|_, _, _| Ok(())),
        way: stream::no_way(),
    }
}

/// Stands for what falls: how far each place is under a roof, and how much of
/// the sky over it is open.
struct Falls {
    decls: Vec<PortDecl>,
    /// Of the near map and of the far one.
    frames: [Port<Buffer>; 2],
    maps: [Port<Texture>; 2],
    pipeline: wgpu::ComputePipeline,
    places: wgpu::Buffer,
    out: wgpu::Buffer,
}

const FALLS: &str = r#"
//!use frame_shelter
@group(0) @binding(0) var<uniform> shelter: FrameShelter;
@group(0) @binding(1) var<storage, read> places: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec2<f32>>;
@group(0) @binding(3) var map: texture_2d<f32>;
@group(0) @binding(4) var<uniform> far: FrameShelter;
@group(0) @binding(5) var far_map: texture_2d<f32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = places[id.x].xyz;
    out[id.x] = vec2<f32>(shelter_over(shelter, map, p), shelter_open_far(shelter, map, far, far_map, p, 0.1, 0.0));
}
"#;

impl RenderPass for Falls {
    fn name(&self) -> &'static str {
        "Falls"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let [frame, far] = self.frames.map(|port| ctx.buffer(port));
        let [map, far_map] = self.maps.map(|port| ctx.view(port));
        let view = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, &frame),
                entry(1, &self.places),
                entry(2, &self.out),
                view(3, &map),
                entry(4, &far),
                view(5, &far_map),
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(PLACES as u32, 1, 1);
        Ok(())
    }
}

/// A graph whose only reader is [`Falls`].
struct Stage {
    graph: RenderGraph,
    scene: Scene,
    roof: wgpu::Buffer,
    places: wgpu::Buffer,
    out: wgpu::Buffer,
    targets: [wgpu::TextureView; 2],
}

impl Stage {
    fn new(traced: bool) -> Option<Self> {
        Self::with(traced, &[Level::Near])
    }

    /// Whose reader asks for the maps of `levels`.
    fn with(traced: bool, levels: &[Level]) -> Option<Self> {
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
        let buffer = |size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let proj = helio_core::depth::perspective(0.75, 1.0, 0.1);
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
        let camera = buffer(size_of_val(&[data; 2]));
        queue.write_buffer(&camera, 0, bytemuck::cast_slice(&[data; 2]));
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
        let roof = buffer(size_of::<Roof>());
        if traced {
            stream::offer(&mut env, tracer(roof.clone()));
        }
        let mut registry = NodeRegistry::new();
        FeatureSet::new()
            .with(ShelterFeature)
            .register_into(&mut registry);
        for prepare in registry.preparers().to_vec() {
            prepare(&mut env);
        }
        let mut graph = RenderGraph::new(&device, &queue);
        let mut build = NodeBuild {
            graph: &mut graph,
            env: &mut env,
            params: &Default::default(),
            node_id: "falls",
        };
        // Two readers, one map.
        for level in levels.iter().chain(levels) {
            assert_eq!(level.request(&mut build).unwrap(), traced);
        }
        // The rays, who answers them, and the map; none without an answer.
        let nodes = if traced { 3 * levels.len() } else { 0 };
        assert_eq!(graph.nodes().len(), nodes);

        let (places, out) = (buffer(PLACES * 16), buffer(PLACES * 8));
        let mut io = Io::default();
        let both = [Level::Near, Level::Far];
        let frames = both.map(|level| io.optional(level.frame().name, level.frame()));
        let maps = both.map(|level| io.optional(level.map().name, level.map()));
        graph.add_pass(Box::new(Falls {
            decls: io.into_ports(),
            frames,
            maps,
            pipeline: pipeline(&device, FALLS, shelter::SNIPPET),
            places: places.clone(),
            out: out.clone(),
        }));
        graph.lock(16, 16);
        let target = |format| {
            let size = wgpu::Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
            };
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size,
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
        let targets = [
            target(wgpu::TextureFormat::Rgba8Unorm),
            target(wgpu::TextureFormat::Depth32Float),
        ];
        let scene = Scene {
            device,
            queue,
            camera,
            data,
            projection: SceneBufferProjection::default(),
            origin: DVec3::ZERO,
            frame: 0,
        };
        Some(Self {
            graph,
            scene,
            roof,
            places,
            out,
            targets,
        })
    }

    /// A frame at `origin`, where the eye is too, with the roof over `roof`:
    /// what is said of `places`.
    fn frame(&mut self, origin: DVec3, roof: DVec3, places: &[DVec3]) -> Vec<[f32; 2]> {
        let rows: Vec<[f32; 4]> = places
            .iter()
            .map(|p| (*p - origin).as_vec3().extend(0.0).to_array())
            .collect();
        let (device, queue) = (self.scene.device.clone(), self.scene.queue.clone());
        queue.write_buffer(&self.places, 0, bytemuck::cast_slice(&rows));
        let roof = Roof::at(roof, origin);
        queue.write_buffer(&self.roof, 0, bytemuck::bytes_of(&roof));
        self.scene.origin = origin;
        self.graph
            .execute(&self.scene, &self.targets[0], &self.targets[1])
            .unwrap();
        self.scene.frame += 1;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: self.out.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.out, 0, &staging, 0, self.out.size());
        queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bytes = staging.slice(..).get_mapped_range().unwrap();
        let out: &[[f32; 2]] = bytemuck::cast_slice(&bytes);
        out[..places.len()].to_vec()
    }

    /// Frames until a map begun now is shown.
    fn settle(&mut self, eye: DVec3, roof: DVec3) {
        for _ in 0..2 * PARTS {
            self.frame(eye, roof, &[eye]);
        }
    }
}

/// Whether nothing is over any of the places, as far as anyone knows.
fn is_open(said: &[[f32; 2]]) -> bool {
    said.iter().all(|[over, open]| *over < 0.0 && *open == 1.0)
}

fn is_sheltered(said: &[[f32; 2]]) -> bool {
    said.iter().all(|[over, open]| *over > 0.0 && *open == 0.0)
}

/// Along a line from the roof's middle outward, 1 m over the ground.
fn line(roof: DVec3) -> Vec<DVec3> {
    (0..PLACES)
        .map(|i| roof + DVec3::new(i as f64 * 0.2 + 0.05, 1.0, 0.3))
        .collect()
}

/// Whether `said` of [`line`] is what a roof of [`Roof`] does: 3 m under it,
/// and open a column's width past its edge.
fn is_under_the_roof(said: &[[f32; 2]]) -> Result<(), String> {
    for (i, [over, open]) in said.iter().enumerate() {
        let x = i as f64 * 0.2 + 0.05;
        let edge = Roof::HALF;
        let right = if x < edge - shelter::STEP {
            (over - 3.0).abs() < 0.01 && *open == 0.0
        } else if x > edge + shelter::STEP {
            (over + 1.0).abs() < 0.01 && *open == 1.0
        } else {
            true
        };
        if !right {
            return Err(format!("{x} m out: {over} m under it, {open} open"));
        }
    }
    Ok(())
}

#[test]
fn all_lies_open_where_nothing_answers() {
    let Some(mut stage) = Stage::new(false) else {
        return;
    };
    let said = stage.frame(DVec3::ZERO, DVec3::ZERO, &line(DVec3::ZERO));
    assert!(is_open(&said));
}

/// When it begins to rain and when the eye is put elsewhere: not a drop falls
/// under the roof while nobody knows of it.
#[test]
fn nothing_falls_round_the_eye_until_the_map_is_whole() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    for roof in [DVec3::ZERO, DVec3::new(500.0, 0.0, 80.0)] {
        let mut places = line(roof);
        places[0] = roof + DVec3::X * shelter::REACH;
        for frame in 0..PARTS {
            let said = stage.frame(roof, roof, &places);
            assert!(is_open(&said[..1]), "past the map in frame {frame}");
            assert!(is_sheltered(&said[1..]), "frame {frame}");
        }
        is_under_the_roof(&stage.frame(roof, roof, &line(roof))).unwrap();
    }
}

/// It rains round an eye that no map keeps up with.
#[test]
fn all_lies_open_round_an_eye_that_is_too_fast() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    let eye = |frame: u32| DVec3::new(f64::from(frame) * 5.0, 100.0, 0.0);
    for frame in 0..4 * PARTS {
        let said = stage.frame(eye(frame), DVec3::ZERO, &[eye(frame)]);
        assert!(is_open(&said) || frame < PARTS, "frame {frame}");
    }
}

/// By the world's origin and on a planet of the Earth's size.
#[test]
fn a_roof_shelters_what_is_under_it_and_nothing_else() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    for roof in [DVec3::ZERO, DVec3::new(-3.1e6, 4.9e6, 2.6e6)] {
        let eye = roof + DVec3::new(2.3, 1.7, -5.1);
        stage.settle(eye, roof);
        is_under_the_roof(&stage.frame(eye, roof, &line(roof))).unwrap();
        // On the roof it rains, and past the map all is open.
        let on = roof + DVec3::Y * (Roof::HEIGHT + 0.05);
        let far = roof + DVec3::X * shelter::REACH;
        let said = stage.frame(eye, roof, &[on, far]);
        assert!(said[0][0] < 0.0 && said[0][1] == 1.0, "{:?}", said[0]);
        assert!(is_open(&said[1..]));
    }
}

/// While the eye goes, each map is of the place where it was begun, and what
/// is said of the roof is the same in every frame.
#[test]
fn a_roof_stays_where_it_is_as_the_eye_goes() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    let roof = DVec3::new(120.0, 3.0, -40.0);
    let eye = |i: u32| roof + DVec3::new(-3.0 + f64::from(i) * 0.12, 1.7, 0.4);
    stage.settle(eye(0), roof);
    for i in 0..3 * PARTS {
        let said = stage.frame(eye(i), roof, &line(roof));
        is_under_the_roof(&said).unwrap_or_else(|e| panic!("frame {i}: {e}"));
    }
}

#[test]
fn the_map_follows_what_moves() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    let eye = DVec3::Y * 1.7;
    let (here, there) = (DVec3::ZERO, DVec3::X * 12.0);
    stage.settle(eye, here);
    stage.settle(eye, there);
    is_under_the_roof(&stage.frame(eye, there, &line(there))).unwrap();
    let said = stage.frame(eye, there, &[DVec3::Y]);
    assert_eq!(said[0][1], 1.0, "it is no longer over here");
}

/// A roof across the road, where only the far map reaches, and one close by,
/// where the near map says it to a column of its own.
#[test]
fn the_far_map_goes_on_where_the_near_one_ends() {
    let Some(mut stage) = Stage::with(true, &[Level::Near, Level::Far]) else {
        return;
    };
    let eye = DVec3::Y * 1.7;
    let middle = |x: f64| DVec3::new(x, 1.0, 0.3);
    for x in [100.0, 30.0, -180.0] {
        let roof = DVec3::X * x;
        stage.settle(eye, roof);
        let places = [x, x + 7.0, x - 7.0, x + 300.0].map(middle);
        let said = stage.frame(eye, roof, &places);
        let open: Vec<f32> = said.iter().map(|said| said[1]).collect();
        assert_eq!(open, [0.0, 1.0, 1.0, 1.0], "a roof {x} m off");
    }
    let roof = DVec3::ZERO;
    stage.settle(eye, roof);
    is_under_the_roof(&stage.frame(eye, roof, &line(roof))).unwrap();
}
