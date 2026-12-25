//! The frame's light tree on a real device, through the frame's contract
//! (`light_samples::sample` with a test light kind whose records the tests
//! write and whose evaluation leaves the tree's choice in the rows), its
//! buffers read back after each frame. Skipped without a GPU.
//!
//! - **The choice's probability is its frequency**: at points near and far
//!   from the lights, lit from one side and from every side, of one space
//!   and of every space, `light_tree_probability` of every record sums to at
//!   most 1 (the rest: no light), is the probability the choice wrote with
//!   each record it chose, is
//!   nonzero exactly where the record's own importance is, and the choices'
//!   counts over 200,000 queries a point match it by a chi-square test.
//! - **A build, a refit, a shift, nothing**: an unchanged frame records no
//!   work; a moved light refits its ancestors (the leaves' order kept, every
//!   ancestor holding it); an origin move shifts every node by the move; a
//!   light appearing in an unused slot is chosen at once (a refit) and the
//!   tree is rebuilt a few frames later from the read-back counters; more
//!   slots rebuild at once.

use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Vec3};
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl};
use helio_core::{
    GpuCameraUniforms, PassContext, PassIo, PrepareContext, RenderGraph, RenderPass,
    Result as HelioResult, SceneBufferProjection, SceneInput,
};
use helio_feature_api::{BuildEnv, FrameDesc, NodeBuild};
use helio_frame_api::rays::light_samples::{
    self, LightBatch, LightBatchBuffers, LightBatchPorts, LightQuery, LightRecord, LightRecords,
    LightSample, LightSampler, LightTreeInfo, LightTreeNode, RecordsFrame, LIGHT_TREE_INFO,
    LIGHT_TREE_LEAVES, LIGHT_TREE_NODES, QUERY_ANY_SIDE, RECORD_INFINITE, RECORD_TWO_SIDED,
};
use helio_frame_api::rays::stream::{pack_unit, StreamHeader};
use helio_frame_api::sampling::{hash, unit};

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
}

fn gpu() -> Option<&'static Gpu> {
    static GPU: std::sync::OnceLock<Option<Gpu>> = std::sync::OnceLock::new();
    GPU.get_or_init(|| {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).ok()?;
        Some(Gpu {
            device: Arc::new(device),
            queue: Arc::new(queue),
        })
    })
    .as_ref()
}

fn read<T: Pod>(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<T> {
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    gpu.queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec()
}

/// A light as the test writes it; the GPU packs it into a `LightRecord`
/// with the frame's own functions (`light_record_cones`, `scene_pack_unit`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct Raw {
    lo: [f32; 3],
    power: f32,
    hi: [f32; 3],
    range: f32,
    axis: [f32; 3],
    cos_o: f32,
    cos_e: f32,
    local: u32,
    flags: u32,
    slot: u32,
}

const PACK: &str = r#"//!use frame_ray_stream
//!use frame_hash
//!use frame_light_samples
//!use frame_light_records
struct Raw { lo: vec3<f32>, power: f32, hi: vec3<f32>, range: f32, axis: vec3<f32>, cos_o: f32, cos_e: f32, local: u32, flags: u32, slot: u32 }
@group(0) @binding(0) var<storage, read> raw: array<Raw>;
@group(0) @binding(1) var<storage, read_write> records: array<LightRecord>;
@group(0) @binding(2) var<uniform> sampler_id: vec4<u32>;
@compute @workgroup_size(64)
fn pack(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&raw) { return; }
    let r = raw[id.x];
    records[id.x] = LightRecord(r.lo, r.power, r.hi, r.range, scene_pack_unit(normalize(r.axis)), light_record_cones(r.cos_o, r.cos_e), light_id(sampler_id.x, r.local), light_record_info(r.flags, r.slot));
}
"#;

/// What the test's records pass writes on its next frame.
#[derive(Default)]
struct Kind {
    lights: Vec<Raw>,
    changes: Vec<u32>,
    written: bool,
    generation: u64,
}

type Shared = Arc<Mutex<Kind>>;

/// The test kind's records pass: the lights packed into records on a frame
/// the test wrote them, with the changes it listed.
struct TestRecords {
    decls: Vec<PortDecl>,
    ports: [Port<Buffer>; 2],
    kind: Shared,
    published: LightRecords,
    sampler: u32,
    pipeline: wgpu::ComputePipeline,
    records: Option<wgpu::Buffer>,
    changes: Option<wgpu::Buffer>,
    write: bool,
}

impl RenderPass for TestRecords {
    fn name(&self) -> &'static str {
        "TestRecords"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let kind = self.kind.lock().unwrap();
        let n = kind.lights.len() as u64;
        let fits = self
            .records
            .as_ref()
            .is_some_and(|b| b.size() >= n.max(1) * LightRecord::BYTES);
        if !fits {
            let usage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC;
            self.records = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("test records"),
                size: n.max(1) * LightRecord::BYTES,
                usage,
                mapped_at_creation: false,
            }));
            self.changes = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("test record changes"),
                size: (n + 4) * 4,
                usage,
                mapped_at_creation: false,
            }));
        }
        self.write = kind.written;
        *self.published.frame.lock().unwrap() = RecordsFrame {
            capacity: n as u32,
            written: kind.written,
            generation: kind.generation,
        };
        Ok(())
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let mut kind = self.kind.lock().unwrap();
        if !self.write {
            return Ok(());
        }
        kind.written = false;
        use wgpu::util::DeviceExt;
        let records = self.records.as_ref().unwrap();
        let changes = self.changes.as_ref().unwrap();
        let mut words = vec![kind.changes.len() as u32, 0, 0, 0];
        words.extend(&kind.changes);
        ctx.queue
            .write_buffer(changes, 0, bytemuck::cast_slice(&words));
        let raw = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("test raw lights"),
                contents: bytemuck::cast_slice(&kind.lights),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let id = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("test sampler id"),
                contents: bytemuck::cast_slice(&[self.sampler, 0, 0, 0]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test records"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: raw.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: records.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: id.as_entire_binding(),
                },
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("test records"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipeline);
        pass.dispatch_workgroups((kind.lights.len() as u32).div_ceil(64).max(1), 1, 1);
        Ok(())
    }
    fn publish(&self, io: &mut PassIo<'_>) {
        if let (Some(records), Some(changes)) = (&self.records, &self.changes) {
            io.publish_buffer(self.ports[0], records);
            io.publish_buffer(self.ports[1], changes);
        }
    }
}

fn test_kind(kind: Shared) -> LightSampler {
    LightSampler {
        name: "test",
        supported: Arc::new(|_| true),
        records: Arc::new(move |build, published: &LightRecords, id| {
            let module = helio_core::shader::module_with(
                build.env.device,
                "test records",
                PACK,
                &helio_pass_light_tree::SNIPPETS,
            );
            let pipeline =
                build
                    .env
                    .device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("test records"),
                        layout: None,
                        module: &module,
                        entry_point: Some("pack"),
                        compilation_options: Default::default(),
                        cache: None,
                    });
            let mut io = Io::default();
            let ports = [published.records_contract(), published.changes_contract()]
                .map(|c| io.publish(c.name, c));
            build.graph.add_pass(Box::new(TestRecords {
                decls: io.into_ports(),
                ports,
                kind: kind.clone(),
                published: published.clone(),
                sampler: id.0,
                pipeline,
                records: None,
                changes: None,
                write: false,
            }));
            Ok(())
        }),
        // The rows keep the tree's choice: the light id, the record slot
        // and the probability.
        evaluation: light_samples::SamplerEvaluation {
            prefix: "test",
            parts: false,
            source: "fn test_draw(q: LightQuery, light: u32) -> LightDraw {\n\
                     return LightDraw(vec3<f32>(1.0), 1.0, vec3<f32>(0.0, 1.0, 0.0), 1.0, light_tree_record(light_id_sampler(light), light_id_local(light)), false);\n\
                     }\n\
                     fn test_at(q: LightQuery, light: u32, point: u32) -> LightDraw {\n\
                     return LightDraw(vec3<f32>(1.0), 1.0, vec3<f32>(0.0, 1.0, 0.0), 1.0, point, false);\n\
                     }\n\
                     fn test_density(q: LightQuery, light: u32, point: u32) -> f32 {\n\
                     return 1.0;\n\
                     }\n",
            snippets: &[],
            bindings: &[],
            make_binder: Arc::new(|_, _| {
                struct Noop;
                impl light_samples::SamplerBinder for Noop {
                    fn bind<'a>(
                        &'a mut self,
                        _: &'a helio_core::PassContext<'_>,
                        _: u32,
                    ) -> Vec<wgpu::BindGroupEntry<'a>> {
                        Vec::new()
                    }
                }
                Box::new(Noop)
            }),
        },
        resolve: None,
        pdf: None,
        met_by_surface_rays: false,
        content: Arc::new(|_| true),
    }
}

/// The batch's queries, the same each frame.
struct Queries {
    decls: Vec<PortDecl>,
    ports: LightBatchPorts,
    buffers: LightBatchBuffers,
    rows: Vec<LightQuery>,
}

impl RenderPass for Queries {
    fn name(&self) -> &'static str {
        "TestQueries"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        ctx.queue.write_buffer(
            &self.buffers.header,
            0,
            bytemuck::bytes_of(&StreamHeader::of(self.rows.len() as u32)),
        );
        ctx.queue
            .write_buffer(&self.buffers.queries, 0, bytemuck::cast_slice(&self.rows));
        let mut cmds = ctx.graphics_cmds();
        self.buffers.clear(&mut cmds);
        Ok(())
    }
    fn publish(&self, io: &mut PassIo<'_>) {
        self.buffers.publish(&self.ports, io);
    }
}

struct Input {
    gpu: &'static Gpu,
    camera: wgpu::Buffer,
    camera_data: GpuCameraUniforms,
    buffers: SceneBufferProjection,
    origin: DVec3,
    frame: u64,
}

impl SceneInput for Input {
    fn world_origin(&self) -> DVec3 {
        self.origin
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.gpu.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.gpu.queue
    }
    fn frame_count(&self) -> u64 {
        self.frame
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
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
}

/// A point of a test: where, its normal, its space, lit from every side.
#[derive(Clone, Copy)]
struct Point {
    at: Vec3,
    normal: Vec3,
    space: u32,
    any_side: bool,
}

fn query(p: &Point, pick: u32) -> LightQuery {
    LightQuery {
        position: p.at.to_array(),
        width: 0.0,
        normal: pack_unit(p.normal.to_array()),
        random: 0,
        pick,
        space: p.space | if p.any_side { QUERY_ANY_SIDE } else { 0 },
    }
}

/// The tree's state after a frame.
struct Tree {
    info: LightTreeInfo,
    nodes: Vec<LightTreeNode>,
    leaves: Vec<u32>,
    samples: Vec<LightSample>,
    /// `(probability, leaf importance)` of every record at every point.
    probabilities: Vec<[f32; 2]>,
}

/// A graph of the test kind, the frame's tree and one batch of `samples`
/// queries a point.
struct Harness {
    gpu: &'static Gpu,
    graph: RenderGraph,
    input: Input,
    kind: Shared,
    points: Vec<Point>,
    samples_buffer: wgpu::Buffer,
    target: wgpu::TextureView,
    depth: wgpu::TextureView,
}

impl Harness {
    fn new(gpu: &'static Gpu, lights: Vec<Raw>, points: Vec<Point>, samples: u32) -> Self {
        let kind: Shared = Arc::new(Mutex::new(Kind {
            changes: (0..lights.len() as u32).collect(),
            lights,
            written: true,
            generation: 1,
        }));
        let mut rows = Vec::new();
        for (k, p) in points.iter().enumerate() {
            for s in 0..samples {
                rows.push(query(p, hash((k as u32) * samples + s)));
            }
        }
        let batch = LightBatch::new("tree_test", rows.len() as u32);
        let buffers = LightBatchBuffers::new(&gpu.device, &batch);
        let samples_buffer = buffers.samples.clone();
        let stats = helio_core::FrameStats::new(&gpu.device);
        let camera = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test camera"),
            size: std::mem::size_of::<GpuCameraUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame = FrameDesc {
            width: 16,
            height: 16,
            internal_width: 16,
            internal_height: 16,
            surface_format: wgpu::TextureFormat::Rgba8Unorm,
            xr: false,
        };
        let mut env = BuildEnv::new(
            &gpu.device,
            &gpu.queue,
            frame,
            &camera,
            &camera,
            &stats,
            true,
        );
        light_samples::offer(&mut env, test_kind(kind.clone()));
        light_samples::offer_tree(&mut env, helio_pass_light_tree::tree());
        let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
        let mut io = Io::default();
        let ports = batch.declare_owner(&mut io);
        graph.add_pass(Box::new(Queries {
            decls: io.into_ports(),
            ports,
            buffers,
            rows,
        }));
        let params = helio_feature_api::Params::default();
        let answered = light_samples::sample(
            &mut NodeBuild {
                graph: &mut graph,
                env: &mut env,
                params: &params,
                node_id: "test",
            },
            &batch,
        )
        .unwrap();
        assert_eq!(answered, 1);
        graph.lock(16, 16);
        let texture = |format| {
            gpu.device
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
        Self {
            gpu,
            graph,
            input: Input {
                gpu,
                camera,
                camera_data: GpuCameraUniforms::zeroed(),
                buffers: SceneBufferProjection::empty(),
                origin: DVec3::ZERO,
                frame: 0,
            },
            kind,
            points,
            samples_buffer,
            target: texture(wgpu::TextureFormat::Rgba8Unorm),
            depth: texture(wgpu::TextureFormat::Depth32Float),
        }
    }

    /// One frame, then the tree's buffers read back.
    fn frame(&mut self) -> Tree {
        self.graph
            .execute(&self.input, &self.target, &self.depth)
            .expect("the frame renders");
        self.gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        self.input.frame += 1;
        let graph = &self.graph;
        let get = |contract: helio_core::graph::ports::Contract<Buffer>| {
            graph
                .host(contract)
                .and_then(|h| graph.buffer_of(h))
                .unwrap_or_else(|| panic!("`{}` is published", contract.name))
                .clone()
        };
        let (nodes, leaves, info) = (
            get(LIGHT_TREE_NODES),
            get(LIGHT_TREE_LEAVES),
            get(LIGHT_TREE_INFO),
        );
        let records = self.kind.lock().unwrap().lights.len() as u32;
        let probabilities = probabilities(self.gpu, &self.points, records, &nodes, &leaves, &info);
        Tree {
            info: read::<LightTreeInfo>(self.gpu, &info)[0],
            nodes: read(self.gpu, &nodes),
            leaves: read(self.gpu, &leaves),
            samples: read(self.gpu, &self.samples_buffer),
            probabilities,
        }
    }

    /// The test kind writes `lights` next frame, with `changes` listed.
    fn write(&self, lights: Vec<Raw>, changes: Vec<u32>) {
        let mut kind = self.kind.lock().unwrap();
        if lights.len() != kind.lights.len() {
            kind.generation += 1;
        }
        kind.lights = lights;
        kind.changes = changes;
        kind.written = true;
    }
}

const PROBABILITY: &str = r#"//!use frame_ray_stream
//!use frame_hash
//!use frame_light_samples
//!use frame_light_records
//!use frame_light_tree
@group(0) @binding(0) var<storage, read> queries: array<LightQuery>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> counts: vec4<u32>;
@group(0) @binding(3) var<storage, read> light_tree_nodes: array<LightTreeNode>;
@group(0) @binding(4) var<storage, read> light_tree_leaves: array<u32>;
@group(0) @binding(5) var<storage, read> light_tree_info: LightTreeInfo;
@compute @workgroup_size(64)
fn probability(@builtin(global_invocation_id) id: vec3<u32>) {
    let records = counts.x;
    if id.x >= records * counts.y { return; }
    let q = queries[id.x / records];
    let g = id.x % records;
    let leaf = light_tree_leaves[g];
    var own = 0.0;
    if leaf != LIGHT_TREE_NONE { own = light_tree_importance(q, light_tree_nodes[leaf]); }
    out[id.x] = vec2<f32>(light_tree_probability(q, g), own);
}
"#;

/// `light_tree_probability` and the record's own leaf importance of every
/// record at every point, from the tree's published buffers.
fn probabilities(
    gpu: &Gpu,
    points: &[Point],
    records: u32,
    nodes: &wgpu::Buffer,
    leaves: &wgpu::Buffer,
    info: &wgpu::Buffer,
) -> Vec<[f32; 2]> {
    use wgpu::util::DeviceExt;
    let device = &gpu.device;
    let queries: Vec<LightQuery> = points.iter().map(|p| query(p, 0)).collect();
    let queries = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("probability queries"),
        contents: bytemuck::cast_slice(&queries),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let n = u64::from(records) * points.len() as u64;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probabilities"),
        size: n.max(1) * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let counts = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("probability counts"),
        contents: bytemuck::cast_slice(&[records, points.len() as u32, 0, 0]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let module = helio_core::shader::module_with(
        device,
        "probabilities",
        PROBABILITY,
        &helio_pass_light_tree::SNIPPETS,
    );
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("probabilities"),
        layout: None,
        module: &module,
        entry_point: Some("probability"),
        compilation_options: Default::default(),
        cache: None,
    });
    let entries: Vec<_> = [&queries, &out, &counts, nodes, leaves, info]
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("probabilities"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
    }
    gpu.queue.submit([encoder.finish()]);
    read::<[f32; 2]>(gpu, &out)[..n as usize].to_vec()
}

fn u01(n: u32, k: u32) -> f32 {
    unit(hash(
        n.wrapping_mul(0x9e37_79b9) ^ k.wrapping_mul(0x85eb_ca6b),
    ))
}

/// `count` lights over a 5 km square: three quarters in two towns, points,
/// spots, one- and two-sided rects, a few in space slot 2, a few unused
/// slots, and three suns.
fn lights(count: u32) -> Vec<Raw> {
    let towns = [
        Vec3::new(-1200.0, 0.0, 300.0),
        Vec3::new(1500.0, 0.0, -900.0),
    ];
    (0..count)
        .map(|i| {
            let r = |k| u01(i, k);
            let mut raw = Raw {
                local: i,
                power: 50.0 + 400.0 * r(1),
                range: 15.0 + 60.0 * r(2),
                axis: [0.0, -1.0, 0.0],
                cos_o: -1.0,
                cos_e: 0.0,
                ..Default::default()
            };
            if i < 3 {
                let d = Vec3::new(r(3) - 0.5, 0.3 + r(4), r(5) - 0.5).normalize();
                raw.axis = d.to_array();
                raw.cos_o = (0.01 * i as f32).cos();
                raw.power = 0.5 + r(6);
                raw.range = 3.0e38;
                raw.flags = RECORD_INFINITE;
                // The third sun lights space slot 2 alone.
                raw.slot = if i == 2 { 2 } else { 0 };
                return raw;
            }
            let at = if r(7) < 0.75 {
                let town = towns[(r(8) * 2.0) as usize % 2];
                town + Vec3::new(
                    (r(9) - 0.5) * 600.0,
                    4.0 + 6.0 * r(10),
                    (r(11) - 0.5) * 600.0,
                )
            } else {
                Vec3::new((r(9) - 0.5) * 5000.0, 6.0, (r(11) - 0.5) * 5000.0)
            };
            let size = if r(12) < 0.2 { 0.5 + r(13) } else { 0.0 };
            raw.lo = (at - Vec3::splat(size)).to_array();
            raw.hi = (at + Vec3::splat(size)).to_array();
            match (r(14) * 4.0) as u32 {
                0 => {
                    // A spot pointing down.
                    raw.cos_o = 1.0;
                    raw.cos_e = 0.6 + 0.35 * r(15);
                }
                1 => {
                    // A rect facing sideways, a third of them two-sided.
                    let a = r(16) * std::f32::consts::TAU;
                    raw.axis = [a.cos(), 0.0, a.sin()];
                    raw.cos_o = 1.0;
                    raw.cos_e = 0.0;
                    if r(17) < 0.33 {
                        raw.flags = RECORD_TWO_SIDED;
                    }
                }
                _ => {}
            }
            if r(18) < 0.03 {
                raw.slot = 2;
            }
            if r(19) < 0.02 {
                raw.power = 0.0;
            }
            raw
        })
        .collect()
}

/// `light_query_known`'s bits: 2^`light` arrives by `samples` samples.
fn known(light: i32, samples: u32) -> u32 {
    ((light + 14) as u32) << 16 | ((samples + 1).ilog2().min(3) + 1) << 21
}

fn points() -> Vec<Point> {
    let p = |at: Vec3, normal: Vec3, space: u32, any_side: bool| Point {
        at,
        normal: normal.normalize(),
        space,
        any_side,
    };
    vec![
        // In a town, on the ground.
        p(Vec3::new(-1190.0, 0.0, 310.0), Vec3::Y, 1, false),
        // A roof between the towns, tilted toward one.
        p(
            Vec3::new(200.0, 5.0, -300.0),
            Vec3::new(0.3, 1.0, -0.2),
            1,
            false,
        ),
        // In the other town, in a medium, every space.
        p(Vec3::new(1480.0, 8.0, -920.0), Vec3::Y, 0, true),
        // Far out, slot 2's space (its sun and its few lamps).
        p(Vec3::new(-2400.0, 2.0, -2400.0), Vec3::Y, 3, false),
        // In the first town under a roof: little arrives, by many samples.
        p(
            Vec3::new(-1190.0, 0.0, 310.0),
            Vec3::Y,
            1 | known(-10, 255),
            false,
        ),
        // The same place with nothing sampled yet.
        p(
            Vec3::new(-1190.0, 0.0, 310.0),
            Vec3::Y,
            1 | known(-10, 0),
            false,
        ),
    ]
}

/// The choices' counts against `light_tree_probability` (chi-square, the
/// queries the descent gave no light one more bin), the probabilities
/// summing to at most 1, each choice's written probability equal to the
/// record's, and nonzero exactly where the leaf's importance is.
fn check_choice(tree: &Tree, records: usize, points: &[Point], samples: usize) {
    for (k, point) in points.iter().enumerate() {
        let p = &tree.probabilities[k * records..(k + 1) * records];
        let sum: f64 = p.iter().map(|v| f64::from(v[0])).sum();
        println!("point {k}: probabilities sum to {sum}");
        assert!(
            sum > 0.5 && sum < 1.0 + 1e-4,
            "point {k} at {}: probabilities sum to {sum}",
            point.at
        );
        for (g, v) in p.iter().enumerate() {
            assert_eq!(v[0] > 0.0, v[1] > 0.0, "point {k}, record {g}: {v:?}");
        }
        let rows = &tree.samples[k * samples..(k + 1) * samples];
        let mut counts = vec![0u32; records];
        let mut none = 0u32;
        for s in rows {
            if !s.found() {
                none += 1;
                continue;
            }
            let g = s.point as usize;
            counts[g] += 1;
            let expected = p[g][0];
            assert!(
                (s.pdf - expected).abs() <= 1e-4 * expected,
                "point {k}, record {g}: chosen with {} against {expected}",
                s.pdf
            );
            assert_eq!(s.light & 0x0fff_ffff, g as u32);
        }
        // Bins of at least 5 expected choices, the rest pooled.
        let n = samples as f64;
        let (mut chi, mut bins, mut pooled_o, mut pooled_e) = (0.0f64, 0u32, 0.0f64, 0.0f64);
        let mut bin = |o: f64, e: f64| {
            if e >= 5.0 {
                chi += (o - e) * (o - e) / e;
                bins += 1;
            } else {
                pooled_o += o;
                pooled_e += e;
            }
        };
        for g in 0..records {
            bin(f64::from(counts[g]), f64::from(p[g][0]) * n);
        }
        bin(f64::from(none), (1.0 - sum).max(0.0) * n);
        if pooled_e >= 5.0 {
            chi += (pooled_o - pooled_e) * (pooled_o - pooled_e) / pooled_e;
            bins += 1;
        }
        let dof = f64::from(bins.max(2) - 1);
        println!("point {k}: chi-square {chi:.1} over {dof} degrees of freedom");
        assert!(
            chi < dof + 5.0 * (2.0 * dof).sqrt(),
            "point {k} at {}: chi-square {chi} over {dof} degrees",
            point.at
        );
    }
}

/// The choice's probability is its frequency, at four points of different
/// sides and spaces, among 3,000 records.
#[test]
fn the_choice_is_drawn_with_the_probability_it_states() {
    let Some(gpu) = gpu() else { return };
    let records = 3_000;
    let points = points();
    let samples = 200_000;
    let kinds = lights(records);
    let mut h = Harness::new(gpu, kinds.clone(), points.clone(), samples);
    let tree = h.frame();
    assert_eq!(tree.info.builds, 1);
    assert_eq!(tree.info.infinite, 3);
    check_choice(&tree, records as usize, &points, samples as usize);
    // The two suns' share of the choice in the town: nearly all of it where
    // nothing is said of what arrives, as much each as all lamps where nothing is
    // sampled yet, and an eighth of that each under the roof.
    let suns = |point: usize| -> f32 {
        let of = &tree.probabilities[point * records as usize..][..records as usize];
        kinds
            .iter()
            .zip(of)
            .filter(|(raw, _)| raw.flags & RECORD_INFINITE != 0)
            .map(|(_, p)| p[0])
            .sum()
    };
    let (open, roof, new) = (suns(0), suns(4), suns(5));
    println!("the suns' share: {open} in the open, {roof} under a roof, {new} not sampled yet");
    assert!(open > 0.9, "{open}");
    assert!((new - 2.0 / 3.0).abs() < 1e-3, "{new}");
    assert!((roof - 0.2).abs() < 1e-3, "{roof}");
}

/// Whether node `n`'s bounds hold `lo..hi`.
fn holds(n: &LightTreeNode, lo: [f32; 3], hi: [f32; 3]) -> bool {
    (0..3).all(|k| n.lo[k] <= lo[k] && n.hi[k] >= hi[k])
}

/// An unchanged frame does nothing; a moved light refits; an origin move
/// shifts; a light in an unused slot is chosen at once and rebuilt later;
/// more slots rebuild at once.
#[test]
fn the_tree_is_built_refitted_and_shifted_as_its_lights_change() {
    let Some(gpu) = gpu() else { return };
    let count = 1_000u32;
    let mut set = lights(count);
    let points = points();
    let samples = 4_096;
    let mut h = Harness::new(gpu, set.clone(), points.clone(), samples);
    let first = h.frame();
    assert_eq!(
        (first.info.builds, first.info.refits, first.info.shifts),
        (1, 0, 0)
    );
    let root = first.info.root as usize;
    for (g, raw) in set.iter().enumerate() {
        if raw.power > 0.0 && raw.flags & RECORD_INFINITE == 0 {
            assert!(
                holds(&first.nodes[root], raw.lo, raw.hi),
                "the root holds record {g}"
            );
        }
    }

    // Nothing changed: no work at all.
    let same = h.frame();
    assert_eq!(same.info, first.info);

    // One light moved 40 m: a refit, the leaves' order kept, every node
    // above it holding its new place.
    let moved = 17usize;
    for k in [0, 2] {
        set[moved].lo[k] += 40.0;
        set[moved].hi[k] += 40.0;
    }
    h.write(set.clone(), vec![moved as u32]);
    let refit = h.frame();
    assert_eq!((refit.info.builds, refit.info.refits), (1, 1));
    assert_eq!(refit.leaves, first.leaves);
    let mut at = refit.leaves[moved] as usize;
    assert!(holds(&refit.nodes[at], set[moved].lo, set[moved].hi));
    while refit.nodes[at].parent != LightTreeNode::NONE {
        at = refit.nodes[at].parent as usize;
        assert!(
            holds(&refit.nodes[at], set[moved].lo, set[moved].hi),
            "node {at} above the moved light holds it"
        );
    }
    check_sums(&refit, count as usize, &points);

    // The origin moves: frame positions move by the opposite; the kind
    // compares against its shifted records (no change listed).
    let shift = DVec3::new(2048.0, 0.0, -1024.0);
    h.input.origin += shift;
    for raw in &mut set {
        if raw.flags & RECORD_INFINITE == 0 {
            for k in 0..3 {
                raw.lo[k] -= shift[k] as f32;
                raw.hi[k] -= shift[k] as f32;
            }
        }
    }
    h.write(set.clone(), Vec::new());
    let shifted = h.frame();
    assert_eq!(
        (
            shifted.info.builds,
            shifted.info.refits,
            shifted.info.shifts
        ),
        (1, 1, 1)
    );
    let live = 2 * refit.info.leaf_base as usize;
    for (a, b) in refit.nodes[..live].iter().zip(&shifted.nodes[..live]) {
        if a.power > 0.0 && a.info & RECORD_INFINITE == 0 {
            for k in 0..3 {
                let moved = a.lo[k] - shift[k] as f32;
                assert!((b.lo[k] - moved).abs() <= 1e-6 * moved.abs().max(1.0));
            }
        }
    }

    // A light appears in an unused slot: chosen at once (a refit), the
    // tree rebuilt within a few frames from the read-back.
    let slot = set
        .iter()
        .position(|r| r.power == 0.0 && r.flags & RECORD_INFINITE == 0)
        .expect("the set has unused slots");
    let near = h.points[0].at;
    set[slot].lo = (near + Vec3::new(2.0, 3.0, 0.0)).to_array();
    set[slot].hi = set[slot].lo;
    set[slot].power = 1.0e4;
    set[slot].slot = 0;
    h.write(set.clone(), vec![slot as u32]);
    let appeared = h.frame();
    assert_eq!(appeared.info.builds, 1);
    assert!(appeared.info.set_changes >= 1);
    let at_once = appeared.probabilities[slot][0];
    assert!(
        at_once > 0.0,
        "the new light near point 0 is chosen at once"
    );
    check_sums(&appeared, count as usize, &points);
    let mut builds = 1;
    for _ in 0..6 {
        let later = h.frame();
        builds = later.info.builds;
        if builds == 2 {
            check_sums(&later, count as usize, &points);
            check_choice(&later, count as usize, &points, samples as usize);
            // Placed by its own key now: no less likely than before.
            let rebuilt = later.probabilities[slot][0];
            println!("the new light: {at_once} at once, {rebuilt} rebuilt");
            assert!(rebuilt >= at_once * 0.999);
            break;
        }
    }
    assert_eq!(
        builds, 2,
        "a set change rebuilds the tree within a few frames"
    );

    // More slots: a build that frame.
    set.extend(lights(count + 300).split_off(count as usize));
    h.write(set.clone(), (count..count + 300).collect());
    let grown = h.frame();
    assert_eq!(grown.info.builds, 3);
    assert_eq!(grown.info.records, count + 300);
    check_sums(&grown, (count + 300) as usize, &points);
}

/// A light that blinks costs refits, never a build: a light that went out
/// keeps its place in the tree, a build made while it is out included, and it
/// is chosen again the frame it is back. One that comes back far from there is
/// placed anew.
#[test]
fn a_light_that_blinks_does_not_rebuild_the_tree() {
    let Some(gpu) = gpu() else { return };
    let count = 1_000u32;
    let mut set = lights(count);
    let points = points();
    let mut h = Harness::new(gpu, set.clone(), points.clone(), 1);
    let near = h.points[0].at;
    let is_finite = |r: &Raw| r.flags & RECORD_INFINITE == 0;
    let lamp = set
        .iter()
        .position(|r| r.power > 0.0 && is_finite(r))
        .expect("the set has lights");
    let sun = set
        .iter()
        .position(|r| r.power > 0.0 && !is_finite(r))
        .expect("the set has directional lights");
    set[lamp].lo = (near + Vec3::new(2.0, 3.0, 0.0)).to_array();
    set[lamp].hi = set[lamp].lo;
    (set[lamp].cos_o, set[lamp].cos_e) = (-1.0, 0.0);
    set[lamp].range = 20.0;
    set[lamp].slot = 0;
    h.write(set.clone(), vec![lamp as u32]);
    let first = h.frame();
    let lit = first.probabilities[lamp][0];
    assert!(lit > 0.0);

    // Out as the lights' join leaves it: the whole row zeroed.
    let out = |set: &[Raw], slots: &[usize]| {
        let mut dark = set.to_vec();
        for &slot in slots {
            dark[slot].lo = [0.0; 3];
            dark[slot].hi = [0.0; 3];
            dark[slot].range = 0.0;
            dark[slot].power = 0.0;
            dark[slot].flags &= !RECORD_INFINITE;
        }
        dark
    };
    let both = [lamp, sun];
    let listed = || both.iter().map(|&s| s as u32).collect::<Vec<_>>();
    for _ in 0..6 {
        h.write(out(&set, &both), listed());
        let dark = h.frame();
        assert_eq!(dark.probabilities[lamp][0], 0.0, "no light, no choice");
        check_sums(&dark, count as usize, &points);
        h.write(set.clone(), listed());
        let back = h.frame();
        assert_eq!(back.probabilities[lamp][0], lit, "chosen as before");
        assert_eq!((back.info.builds, back.info.set_changes), (1, 0));
    }

    // A build while they are out (a light appears in a slot never used).
    h.write(out(&set, &both), listed());
    h.frame();
    let slot = set
        .iter()
        .position(|r| r.power == 0.0 && is_finite(r))
        .expect("the set has unused slots");
    set[slot] = set[lamp];
    set[slot].local = slot as u32;
    set[slot].lo[0] += 5.0;
    set[slot].hi[0] += 5.0;
    h.write(out(&set, &both), vec![slot as u32]);
    let mut builds = 1;
    for _ in 0..8 {
        builds = h.frame().info.builds;
    }
    assert_eq!(
        builds, 2,
        "a light in a slot never used is placed by a build"
    );
    h.write(set.clone(), listed());
    let back = h.frame();
    assert_eq!((back.info.builds, back.info.set_changes), (2, 1));
    assert!(back.probabilities[lamp][0] > 0.0);
    check_sums(&back, count as usize, &points);

    // Out, and back a kilometre away: placed anew.
    h.write(out(&set, &[lamp]), vec![lamp as u32]);
    h.frame();
    set[lamp].lo[0] += 1_000.0;
    set[lamp].hi[0] += 1_000.0;
    h.write(set.clone(), vec![lamp as u32]);
    let far = h.frame();
    assert_eq!(far.info.set_changes, 2);
    check_sums(&far, count as usize, &points);
}

/// A heavily skewed light set (one bright light + many faint ones across
/// several octaves) exercises the single-uniform rescaling's precision
/// refresh (`scale < 1e-4`) and still matches `light_tree_probability`.
#[test]
fn skewed_tree_descent_remains_unbiased() {
    let Some(gpu) = gpu() else { return };
    let mut set = Vec::with_capacity(65);
    for i in 0..65u32 {
        let angle = (i as f32) * std::f32::consts::TAU / 65.0;
        let radius = 8.0 + (i % 7) as f32 * 4.0;
        let at = Vec3::new(radius * angle.cos(), 4.0, radius * angle.sin());
        let power = if i == 0 {
            1.0e5
        } else if i <= 8 {
            10.0
        } else {
            1.0
        };
        set.push(Raw {
            lo: at.to_array(),
            power,
            hi: at.to_array(),
            range: 100.0,
            axis: [0.0, -1.0, 0.0],
            cos_o: -1.0,
            cos_e: 0.0,
            local: i,
            flags: 0,
            slot: 0,
        });
    }
    let pts = vec![Point {
        at: Vec3::ZERO,
        normal: Vec3::Y,
        space: 1,
        any_side: false,
    }];
    let samples = 200_000;
    let mut h = Harness::new(gpu, set, pts.clone(), samples);
    let tree = h.frame();
    check_choice(&tree, 65, &pts, samples as usize);
}

fn check_sums(tree: &Tree, records: usize, points: &[Point]) {
    for k in 0..points.len() {
        let sum: f64 = tree.probabilities[k * records..(k + 1) * records]
            .iter()
            .map(|v| f64::from(v[0]))
            .sum();
        assert!(
            sum > 0.5 && sum < 1.0 + 1e-4,
            "point {k}: probabilities sum to {sum}"
        );
    }
}
