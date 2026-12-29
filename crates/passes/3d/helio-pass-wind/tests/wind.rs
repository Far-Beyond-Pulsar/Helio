//! The frame's wind as a graph makes it and a shader reads it. Skips without a
//! GPU adapter.

use std::sync::Arc;

use glam::{DVec3, Mat4, Vec3};
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl};
use helio_core::{
    BufferHandle, FrameStats, GpuCameraUniforms, PassContext, PortReads, RenderGraph, RenderPass,
    SceneBufferProjection, SceneInput,
};
use helio_feature_api::{BuildEnv, FeatureSet, FrameDesc, NodeBuild, NodeRegistry};
use helio_frame_api::wind::{self, WindRow};
use helio_pass_wind::WindFeature;

const PLACES: usize = 256;
/// `WindAir`.
type Air = [f32; 8];
/// The air at the places and, in the last, how far the wind has taken it.
const OUT: usize = PLACES + 1;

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

/// Stands for what is blown: the air at each place.
struct Blown {
    decls: Vec<PortDecl>,
    wind: Port<Buffer>,
    pipeline: wgpu::ComputePipeline,
    places: wgpu::Buffer,
    out: wgpu::Buffer,
}

const BLOWN: &str = r#"
//!use frame_wind
@group(0) @binding(0) var<uniform> wind: FrameWind;
@group(0) @binding(1) var<storage, read> places: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out: array<WindAir>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    out[id.x] = wind_air(wind, places[id.x].xyz);
    out[arrayLength(&out) - 1u].velocity = wind.blown;
}
"#;

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

impl RenderPass for Blown {
    fn name(&self) -> &'static str {
        "Blown"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let wind = ctx.buffer(self.wind);
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[entry(0, &wind), entry(1, &self.places), entry(2, &self.out)],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(PLACES as u32, 1, 1);
        Ok(())
    }
}

/// A graph whose only reader is [`Blown`].
struct Stage {
    graph: RenderGraph,
    scene: Scene,
    level: wgpu::Buffer,
    places: wgpu::Buffer,
    out: wgpu::Buffer,
    targets: [wgpu::TextureView; 2],
    time: f32,
    /// How far the wind has taken the air in the last frame.
    blown: Vec3,
}

impl Stage {
    fn new(published: bool) -> Option<Self> {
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
        let mut registry = NodeRegistry::new();
        let mut features = FeatureSet::new();
        if published {
            features = features.with(WindFeature);
        }
        features.register_into(&mut registry);
        for prepare in registry.preparers().to_vec() {
            prepare(&mut env);
        }
        let mut graph = RenderGraph::new(&device, &queue);
        let mut build = NodeBuild {
            graph: &mut graph,
            env: &mut env,
            params: &Default::default(),
            node_id: "blown",
        };
        // Two readers, one wind.
        for _ in 0..2 {
            assert_eq!(wind::request(&mut build).unwrap(), published);
        }
        assert_eq!(graph.nodes().len(), usize::from(published));

        let shader = helio_core::shader::module_with(&device, "blown", BLOWN, &[wind::SNIPPET]);
        let (places, out) = (buffer(PLACES * 16), buffer(OUT * size_of::<Air>()));
        let mut io = Io::default();
        let port = io.optional(wind::FRAME.name, wind::FRAME);
        graph.add_pass(Box::new(Blown {
            decls: io.into_ports(),
            wind: port,
            pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            }),
            places: places.clone(),
            out: out.clone(),
        }));
        graph.lock(16, 16);
        let level = buffer(size_of::<WindRow>());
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
            level,
            places,
            out,
            targets,
            time: 0.0,
            blown: Vec3::ZERO,
        })
    }

    /// What is said of the level's wind from now on.
    fn say(&mut self, row: WindRow) {
        self.scene
            .queue
            .write_buffer(&self.level, 0, bytemuck::bytes_of(&row));
        let handle = BufferHandle {
            buffer: self.level.clone(),
            epoch: 1,
            row_bytes: size_of::<WindRow>() as u64,
            content_generation: u64::from(row.epoch) + 1,
        };
        self.scene.projection = SceneBufferProjection::from_handles([(wind::LEVEL.key(), handle)]);
    }

    /// The air at `places` in a frame `passed` seconds on, seen from `origin`.
    fn frame(&mut self, origin: DVec3, passed: f32, places: &[DVec3]) -> Vec<Air> {
        let rows: Vec<[f32; 4]> = places
            .iter()
            .map(|p| (*p - origin).as_vec3().extend(0.0).to_array())
            .collect();
        let (device, queue) = (self.scene.device.clone(), self.scene.queue.clone());
        queue.write_buffer(&self.places, 0, bytemuck::cast_slice(&rows));
        self.time += passed;
        self.graph.set_frame_clock(self.time, passed);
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
        let out: &[Air] = bytemuck::cast_slice(&bytes);
        self.blown = Vec3::from_slice(&out[PLACES]);
        out[..places.len()].to_vec()
    }

    /// Frames until the pass knows that the level has a wind.
    fn settle(&mut self) {
        for _ in 0..4 {
            self.frame(self.scene.origin, 0.0, &[DVec3::ZERO]);
        }
    }
}

fn row() -> WindRow {
    WindRow {
        velocity: [4.0, 0.0, 1.0],
        gusts: 1.5,
        travel: [6.0, 0.0, 1.5],
        size: 20.0,
        ..WindRow::default()
    }
}

/// Places a few metres apart, from `corner` on.
fn field(corner: DVec3) -> Vec<DVec3> {
    (0..PLACES)
        .map(|i| corner + DVec3::new((i % 16) as f64 * 3.7, 0.25, (i / 16) as f64 * 5.3))
        .collect()
}

fn furthest(a: &[Air], b: &[Air], of: impl Fn(&Air, &Air) -> f32) -> f32 {
    a.iter().zip(b).map(|(a, b)| of(a, b)).fold(0.0, f32::max)
}

#[test]
fn the_air_is_still_without_a_wind_and_even_without_gusts() {
    let Some(mut stage) = Stage::new(false) else {
        return;
    };
    let places = field(DVec3::ZERO);
    let still = stage.frame(DVec3::ZERO, 0.1, &places);
    assert!(still.iter().all(|air| *air == [0.0; 8]));

    let mut stage = Stage::new(true).unwrap();
    let still = stage.frame(DVec3::ZERO, 0.1, &places);
    assert!(still.iter().all(|air| *air == [0.0; 8]), "no level wind");
    stage.say(WindRow { size: 0.0, ..row() });
    stage.settle();
    let even = stage.frame(DVec3::ZERO, 0.1, &places);
    assert!(even
        .iter()
        .all(|air| *air == [4.0, 0.0, 1.0, 0.0, 4.0, 0.0, 1.0, 0.0]));
}

#[test]
fn a_gust_adds_its_share_and_most_places_have_none() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    stage.say(row());
    stage.settle();
    let speed = Vec3::from_array(row().velocity).length();
    let (mut calm, mut strong, mut all) = (0, 0, 0);
    for i in 0..16 {
        let places = field(DVec3::new(f64::from(i) * 200.0, 0.0, 0.0));
        for air in stage.frame(DVec3::ZERO, 0.0, &places) {
            let v = Vec3::new(air[0], air[1], air[2]);
            let along = v.dot(Vec3::from_array(row().velocity)) / speed;
            assert!((0.0..=1.0).contains(&air[3]));
            // What goes round is square to the wind and adds nothing along it.
            assert!((along - speed * (1.0 + 1.5 * air[3])).abs() < 1e-3);
            calm += i32::from(air[3] < 0.05);
            strong += i32::from(air[3] > 0.6);
            all += 1;
        }
    }
    let (calm, strong) = (
        f64::from(calm) / f64::from(all),
        f64::from(strong) / f64::from(all),
    );
    assert!((0.3..0.7).contains(&calm), "{calm} of it is calm");
    assert!((0.05..0.3).contains(&strong), "{strong} of it is in a gust");
}

#[test]
fn the_frame_before_is_what_it_was() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    for said in [row(), WindRow { epoch: 3, ..row() }] {
        stage.say(said);
        stage.settle();
        let places = field(DVec3::ZERO);
        let mut last = stage.frame(DVec3::ZERO, 1.0 / 60.0, &places);
        for _ in 0..5 {
            let now = stage.frame(DVec3::ZERO, 1.0 / 60.0, &places);
            // It goes a tenth of a metre a frame, half a hundredth of a gust.
            let moved = furthest(&now, &last, |a, b| (a[3] - b[3]).abs());
            let off = furthest(&now, &last, |a, b| (a[7] - b[3]).abs());
            assert!(moved > 1e-2, "the gusts go on: {moved}");
            assert!(off < 0.05 * moved, "{off} of {moved}");
            let off = furthest(&now, &last, |a, b| {
                (0..3).map(|i| (a[4 + i] - b[i]).abs()).fold(0.0, f32::max)
            });
            assert!(off < 0.02, "{off} m/s");
            last = now;
        }
    }
}

#[test]
fn a_place_has_one_wind_wherever_the_frame_begins() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    stage.say(WindRow { epoch: 1, ..row() });
    stage.settle();
    // On a planet of the Earth's size, and by the world's origin.
    for corner in [DVec3::ZERO, DVec3::new(-3.1e6, 4.9e6, 2.6e6)] {
        let places = field(corner);
        let from = stage.frame(corner, 0.0, &places);
        let aside = stage.frame(corner + DVec3::new(-731.3, 40.7, 1003.9), 0.0, &places);
        let off = furthest(&from, &aside, |a, b| (a[3] - b[3]).abs());
        assert!(off < 1e-3, "{off}");
        assert!(from.iter().any(|air| air[3] > 0.3));
    }
}

#[test]
fn a_word_puts_the_gusts_where_it_says() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    let places = field(DVec3::ZERO);
    stage.say(WindRow { epoch: 1, ..row() });
    stage.settle();
    let mut on = Vec::new();
    for _ in 0..20 {
        on = stage.frame(DVec3::ZERO, 0.1, &places);
    }
    // The game reckoned the same two seconds.
    stage.say(WindRow {
        epoch: 2,
        carried: row().travel.map(|v| v * 2.0),
        ..row()
    });
    let word = stage.frame(DVec3::ZERO, 0.0, &places);
    let off = furthest(&on, &word, |a, b| (a[3] - b[3]).abs());
    assert!(off < 1e-3, "{off}");
}

#[test]
fn the_air_goes_on_from_where_it_is_when_the_wind_changes() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    let places = field(DVec3::ZERO);
    let wind = Vec3::from_array(row().velocity);
    stage.say(WindRow { epoch: 1, ..row() });
    stage.settle();
    for _ in 0..20 {
        stage.frame(DVec3::ZERO, 0.1, &places);
    }
    let gone = stage.blown;
    assert!((gone - wind * 2.0).length() < 1e-3, "{gone}");
    // It turns about. What had drifted so far drifts back from there.
    stage.say(WindRow {
        epoch: 2,
        velocity: (-wind).to_array(),
        blown: gone.to_array(),
        ..row()
    });
    stage.frame(DVec3::ZERO, 0.0, &places);
    assert!((stage.blown - gone).length() < 1e-3, "{}", stage.blown);
    stage.frame(DVec3::ZERO, 0.5, &places);
    let back = gone - wind * 0.5;
    assert!((stage.blown - back).length() < 1e-3, "{}", stage.blown);
}
