//! The reference path tracer against analytic answers, independent of the
//! engine's own lighting: the tests offer their own tracer (a closed room or
//! a ground plane, analytic intersections) and their own light kind (a
//! point light and a directional light, published as records to the frame's
//! light tree and evaluated here where it chose them), through the frame's
//! contracts, and read the accumulated image back. Skipped without a GPU.
//!
//! - **Furnace**: inside a closed room of albedo `a` whose walls emit `E`,
//!   every path sees `E (1 - a^D) / (1 - a)` with at most `D` surfaces (no
//!   light sample: no light). Checked at depths 1, 2, 3 (energy across bounce
//!   depth, before Russian roulette) and 12 (with it).
//! - **Direct light**: ground of albedo `rho` under a point light and a sun,
//!   one surface a path: each pixel's radiance is
//!   `rho / pi (I cos / d^2 window + E cos_sun)`.
//! - **Convergence**: the furnace's RMS error over the image falls as
//!   1 / sqrt(N): four times the frames, half the error.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use bytemuck::Zeroable;
use glam::{DVec3, Mat4, Vec3};
use helio_core::graph::ports::{Access, Buffer, Io, Port, PortDecl};
use helio_core::{
    GpuCameraUniforms, PassContext, PassIo, PortReads, RenderGraph, RenderPass,
    Result as HelioResult, SceneBufferProjection, SceneInput,
};
use helio_feature_api::{BuildEnv, FeatureSet, FrameDesc, NodeBuild, NodeRegistry};
use helio_frame_api::lighting::LightingSettings;
use helio_frame_api::rays::light_samples::{
    self, LightPdfBatch, LightRecords, LightSampler, RecordsFrame,
};
use helio_frame_api::rays::stream::{self, RayClass, Stream, Tracer, TracerId};
use helio_pass_reference::{
    PathStart, PathStarts, ReferenceFeature, ReferenceSettings, REFERENCE_HANDLE, REFERENCE_VIEW,
};

const SIZE: u32 = 32;

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
}

fn gpu() -> Option<&'static Gpu> {
    static GPU: std::sync::OnceLock<Option<Gpu>> = std::sync::OnceLock::new();
    GPU.get_or_init(|| {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        // The adapter's limits, as the engine's device asks for them (the
        // reference binds more storage buffers than WebGPU's baseline).
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits {
                max_buffer_size: limits.max_buffer_size.min(u32::MAX as u64),
                ..limits
            },
            ..Default::default()
        }))
        .ok()?;
        Some(Gpu {
            device: Arc::new(device),
            queue: Arc::new(queue),
        })
    })
    .as_ref()
}

fn read(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<[f32; 4]> {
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

/// The scene the test's tracer and sampler see (`kind` 0: a room from
/// `lo` to `hi`; 1: ground at `lo.y`), and its lights. `lo.w` tilts the faces
/// its surfaces report, toward -x, by that tangent off the normal they are
/// lit by (as a step's side stands off its slope); `hi.w` 1 says that normal
/// is a filtered one.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Scene {
    lo: [f32; 4],
    hi: [f32; 4],
    /// rgb albedo, w the kind.
    albedo: [f32; 4],
    emission: [f32; 4],
    /// A point light: position, intensity (w); its range, and (yzw) the share
    /// of the light each ray's way stops, as glass in front of every hit.
    point: [f32; 4],
    range: [f32; 4],
    /// A directional light: toward it (xyz), illuminance (w).
    sun: [f32; 4],
}

const TRACER: &str = r#"//!use frame_ray_stream
//!use frame_ray_surface
//!use frame_surface
struct Scene { lo: vec4<f32>, hi: vec4<f32>, albedo: vec4<f32>, emission: vec4<f32>, point: vec4<f32>, range: vec4<f32>, sun: vec4<f32> }
@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> rays: array<SceneRay>;
@group(0) @binding(2) var<storage, read_write> hits: array<SceneHit>;
@group(0) @binding(3) var<storage, read_write> surfaces: array<SceneSurface>;
@group(0) @binding(4) var<uniform> scene: Scene;
// x: the tracer's id, y: 1 for an occlusion stream.
@group(0) @binding(5) var<uniform> info: vec4<u32>;

@compute @workgroup_size(RAY_STREAM_GROUP)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count { return; }
    let ray = rays[row];
    if ray.t_max <= 0.0 { return; }
    var t = -1.0;
    var n = vec3<f32>(0.0, 1.0, 0.0);
    if scene.albedo.w < 0.5 {
        // The room from inside: where the ray leaves the box.
        let inv = 1.0 / ray.dir;
        let t0 = (scene.lo.xyz - ray.origin) * inv;
        let t1 = (scene.hi.xyz - ray.origin) * inv;
        let far = max(t0, t1);
        t = min(far.x, min(far.y, far.z));
        if t == far.x { n = vec3<f32>(-sign(ray.dir.x), 0.0, 0.0); } else if t == far.y { n = vec3<f32>(0.0, -sign(ray.dir.y), 0.0); } else { n = vec3<f32>(0.0, 0.0, -sign(ray.dir.z)); }
    } else if ray.dir.y < 0.0 && ray.origin.y > scene.lo.y {
        t = (scene.lo.y - ray.origin.y) / ray.dir.y;
    }
    if t <= 0.0 || t >= scene_hit_reach(ray, hits[row]) { return; }
    if info.y == 1u {
        hits[row] = scene_occlusion(hits[row], vec3<f32>(0.0));
        return;
    }
    hits[row] = scene_nearest(info.x, t, false, 0u, 0u, 0u);
    // Pure Lambert: no specular reflectance at all (F0 0, so F90 0 too).
    var s = surface_data(scene.albedo.rgb, n, 1.0, 0.0, scene.emission.rgb);
    s.specular_f0 = vec3<f32>(0.0);
    // Tilted along the surface, where the ray still meets the face's front.
    let along = vec3<f32>(-1.0, 0.0, 0.0) + n * n.x;
    let tilted = normalize(n + along * scene.lo.w);
    surfaces[row] = scene_surface_pack(s, select(n, tilted, dot(tilted, ray.dir) < 0.0));
    if scene.hi.w > 0.5 { surfaces[row] = scene_surface_filtered(surfaces[row]); }
    surfaces[row].way = scene_stopped(surfaces[row].way, 1.0 - scene.range.yzw);
}
"#;

/// An even medium in a box.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Fog {
    lo: [f32; 3],
    extinction: f32,
    hi: [f32; 3],
    /// The mean cosine of the scattering.
    g: f32,
    albedo: [f32; 4],
    emission: [f32; 4],
}

const MEDIUM_TRACER: &str = r#"//!use frame_hash
//!use frame_ray_stream
//!use frame_surface
//!use frame_ray_surface
//!use frame_ray_medium
//!use frame_ray_medium_track
struct Fog { lo: vec3<f32>, extinction: f32, hi: vec3<f32>, g: f32, albedo: vec4<f32>, emission: vec4<f32> }
@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> rays: array<SceneRay>;
@group(0) @binding(2) var<storage, read_write> hits: array<SceneHit>;
@group(0) @binding(3) var<storage, read_write> surfaces: array<SceneSurface>;
@group(0) @binding(4) var<uniform> fog: Fog;
@group(0) @binding(5) var<uniform> info: vec4<u32>;

fn medium_extinction(p: vec3<f32>) -> f32 {
    return fog.extinction;
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count { return; }
    let ray = rays[row];
    if ray.t_max <= 0.0 || (info.y == 1u && hits[row].t > 0.0) { return; }
    let t0 = (fog.lo - ray.origin) / ray.dir;
    let t1 = (fog.hi - ray.origin) / ray.dir;
    let near = min(t0, t1);
    let far = max(t0, t1);
    let from_t = max(max(near.x, max(near.y, near.z)), 0.0);
    // A nearest hit bounds the walk; what an occlusion row holds does not.
    let end = select(scene_hit_reach(ray, hits[row]), ray.t_max, info.y == 1u);
    let to_t = min(min(far.x, min(far.y, far.z)), end);
    // Twice the density it has: the walk is as right for a loose bound.
    let t = medium_track(ray, from_t, to_t, 2.0 * fog.extinction, medium_seed(ray, info.x));
    if t < 0.0 { return; }
    if info.y == 1u {
        hits[row] = scene_occlusion_at(hits[row], vec3<f32>(0.0), t);
        return;
    }
    hits[row] = scene_nearest(info.x, t, false, 0u, 0u, 0u);
    surfaces[row] = scene_medium_pack(SceneMedium(fog.albedo.rgb, fog.g, fog.emission.rgb));
}
"#;

const SAMPLER_EVAL: &str = r#"
struct TestLightScene { lo: vec4<f32>, hi: vec4<f32>, albedo: vec4<f32>, emission: vec4<f32>, point: vec4<f32>, range: vec4<f32>, sun: vec4<f32> }

fn test_draw(q: LightQuery, light: u32) -> LightDraw {
    if light_id_local(light) == 0u {
        let to_light = test_scene.point.xyz - q.position;
        let d = length(to_light);
        let x = d / test_scene.range.x;
        let point = test_scene.point.w * max(0.0, 1.0 - x * x * x * x) / (d * d);
        return LightDraw(vec3<f32>(point), d, to_light / d, 0.0, 0u, false);
    }
    return LightDraw(vec3<f32>(test_scene.sun.w), LIGHT_SAMPLE_FAR, test_scene.sun.xyz, 0.0, 0u, false);
}

fn test_at(q: LightQuery, light: u32, point: u32) -> LightDraw {
    return test_draw(q, light);
}

fn test_density(q: LightQuery, light: u32, point: u32) -> f32 {
    return 0.0;
}
"#;

/// The test kind's records: the point light (its position, power its
/// intensity, its range) and the sun (infinite, toward it), none where its
/// intensity is 0.
const RECORDS: &str = r#"//!use frame_ray_stream
//!use frame_hash
//!use frame_light_samples
//!use frame_light_records
struct Scene { lo: vec4<f32>, hi: vec4<f32>, albedo: vec4<f32>, emission: vec4<f32>, point: vec4<f32>, range: vec4<f32>, sun: vec4<f32> }
@group(0) @binding(0) var<storage, read_write> records: array<LightRecord>;
@group(0) @binding(1) var<storage, read_write> changes: array<u32>;
@group(0) @binding(2) var<uniform> scene: Scene;
@group(0) @binding(3) var<uniform> info: vec4<u32>;

@compute @workgroup_size(1)
fn publish() {
    let p = scene.point.xyz;
    records[0] = LightRecord(p, max(scene.point.w, 0.0), p, scene.range.x, scene_pack_unit(vec3<f32>(0.0, -1.0, 0.0)), light_record_cones(-1.0, 0.0), light_id(info.x, 0u), light_record_info(LIGHT_RECORD_DELTA, 0u));
    records[1] = LightRecord(vec3<f32>(0.0), max(scene.sun.w, 0.0), vec3<f32>(0.0), LIGHT_RECORD_FAR, scene_pack_unit(scene.sun.xyz), light_record_cones(1.0, 0.0), light_id(info.x, 1u), light_record_info(LIGHT_RECORD_DELTA | LIGHT_RECORD_INFINITE, 0u));
    changes[0] = 2u;
    changes[4] = 0u;
    changes[5] = 1u;
}
"#;

/// The test kind's records pass: its two records written on the first
/// frame, under the names the frame gave it.
struct TestRecords {
    decls: Vec<PortDecl>,
    ports: [Port<Buffer>; 2],
    published: LightRecords,
    pipeline: wgpu::ComputePipeline,
    records: wgpu::Buffer,
    changes: wgpu::Buffer,
    group: wgpu::BindGroup,
    written: bool,
}

impl TestRecords {
    fn new(device: &wgpu::Device, published: LightRecords, scene: &wgpu::Buffer, id: u32) -> Self {
        use wgpu::util::DeviceExt;
        let module = helio_core::shader::module_with(
            device,
            "TestRecords",
            RECORDS,
            &[
                helio_frame_api::sampling::HASH_SNIPPET,
                stream::SNIPPET,
                light_samples::SNIPPET,
                light_samples::RECORDS_SNIPPET,
            ],
        );
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("TestRecords"),
            layout: None,
            module: &module,
            entry_point: Some("publish"),
            compilation_options: Default::default(),
            cache: None,
        });
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let records = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test records"),
            size: 2 * light_samples::LightRecord::BYTES,
            usage,
            mapped_at_creation: false,
        });
        let changes = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test record changes"),
            size: 8 * 4,
            usage,
            mapped_at_creation: false,
        });
        let info = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("TestRecords"),
            contents: bytemuck::cast_slice(&[id, 0, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("TestRecords"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: records.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: changes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scene.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: info.as_entire_binding(),
                },
            ],
        });
        let mut io = Io::default();
        let ports = [published.records_contract(), published.changes_contract()]
            .map(|c| io.publish(c.name, c));
        Self {
            decls: io.into_ports(),
            ports,
            published,
            pipeline,
            records,
            changes,
            group,
            written: false,
        }
    }
}

impl RenderPass for TestRecords {
    fn name(&self) -> &'static str {
        "TestRecords"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn prepare(&mut self, _: &helio_core::PrepareContext) -> HelioResult<()> {
        *self.published.frame.lock().unwrap() = RecordsFrame {
            capacity: 2,
            written: !self.written,
            generation: 1,
        };
        Ok(())
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if std::mem::replace(&mut self.written, true) {
            return Ok(());
        }
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("TestRecords"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&self.group), &[]);
        pass.set_pipeline(&self.pipeline);
        pass.dispatch_workgroups(1, 1, 1);
        Ok(())
    }
    fn publish(&self, io: &mut PassIo<'_>) {
        io.publish_buffer(self.ports[0], &self.records);
        io.publish_buffer(self.ports[1], &self.changes);
    }
}

/// A compute pass of the test's tracer: one indirect dispatch over its
/// stream's header, its buffers in binding order.
struct TestPass {
    name: &'static str,
    pipeline: wgpu::ComputePipeline,
    decls: Vec<PortDecl>,
    bound: Vec<Port<Buffer>>,
    scene: wgpu::Buffer,
    info: wgpu::Buffer,
}

impl TestPass {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        name: &'static str,
        source: &str,
        entry: &str,
        stream: &Stream,
        scene: &wgpu::Buffer,
        info: [u32; 4],
    ) -> Self {
        use wgpu::util::DeviceExt;
        let module = helio_core::shader::module_with(
            device,
            name,
            source,
            &[
                helio_frame_api::sampling::HASH_SNIPPET,
                stream::SNIPPET,
                stream::SURFACE_SNIPPET,
                stream::MEDIUM_SNIPPET,
                stream::MEDIUM_TRACK_SNIPPET,
                helio_frame_api::gbuffer::SURFACE_SNIPPET,
                light_samples::SNIPPET,
                light_samples::RECORDS_SNIPPET,
            ],
        );
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut io = Io::default();
        let header = stream.header_contract();
        let rays = stream.rays_contract();
        let hits = stream.hits_contract();
        let header = io.read(header.name, header);
        let rays = io.read(rays.name, rays);
        let hits = io.modify(hits.name, hits, Access::StorageReadWrite);
        // Occlusion streams have no surfaces: bind the hits twice.
        let surfaces = stream
            .surfaces_contract()
            .map_or(hits, |c| io.modify(c.name, c, Access::StorageReadWrite));
        Self {
            name,
            pipeline,
            info: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents: bytemuck::cast_slice(&info),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            scene: scene.clone(),
            decls: io.into_ports(),
            bound: vec![header, rays, hits, surfaces],
        }
    }
}

impl RenderPass for TestPass {
    fn name(&self) -> &'static str {
        self.name
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let buffers: Vec<wgpu::Buffer> = self.bound.iter().map(|&p| ctx.buffer(p)).collect();
        let header = buffers[0].clone();
        let mut entries = Vec::new();
        for (i, b) in buffers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            });
        }
        let n = buffers.len() as u32;
        entries.push(wgpu::BindGroupEntry {
            binding: n,
            resource: self.scene.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: n + 1,
            resource: self.info.as_entire_binding(),
        });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(self.name),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(self.name),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipeline);
        pass.dispatch_workgroups_indirect(&header, 0);
        Ok(())
    }
}

fn tracer(scene: wgpu::Buffer) -> Tracer {
    tracer_of("test", TRACER, scene)
}

/// The tracer whose shader is `source`, over `scene`.
fn tracer_of(name: &'static str, source: &'static str, scene: wgpu::Buffer) -> Tracer {
    Tracer {
        name,
        supported: Arc::new(|_| true),
        trace: Arc::new(move |build, s: &Stream, id: TracerId| {
            let occlusion = s.class == RayClass::Occlusion;
            let pass = TestPass::new(
                build.env.device,
                "TestTracer",
                source,
                "trace",
                s,
                &scene,
                [id.0, u32::from(occlusion), 0, 0],
            );
            build.graph.add_pass(Box::new(pass));
            Ok(())
        }),
        surface: Arc::new(|_, _, _| Ok(())),
        way: helio_frame_api::rays::stream::no_way(),
    }
}

fn sampler(scene: wgpu::Buffer) -> LightSampler {
    let records_scene = scene.clone();
    let walls = scene.clone();
    LightSampler {
        name: "test",
        supported: Arc::new(|_| true),
        records: Arc::new(move |build, records: &LightRecords, id| {
            let pass = TestRecords::new(build.env.device, records.clone(), &records_scene, id.0);
            build.graph.add_pass(Box::new(pass));
            Ok(())
        }),
        evaluation: light_samples::SamplerEvaluation {
            prefix: "test",
            parts: false,
            source: SAMPLER_EVAL,
            snippets: &[],
            bindings: &[light_samples::SamplerBinding {
                name: "test_scene",
                wgsl: "var<uniform> test_scene: TestLightScene",
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            }],
            make_binder: Arc::new(move |_, _| {
                struct SceneBinder(wgpu::Buffer);
                impl light_samples::SamplerBinder for SceneBinder {
                    fn bind<'a>(
                        &'a mut self,
                        _: &'a helio_core::PassContext<'_>,
                        first: u32,
                    ) -> Vec<wgpu::BindGroupEntry<'a>> {
                        vec![wgpu::BindGroupEntry {
                            binding: first,
                            resource: self.0.as_entire_binding(),
                        }]
                    }
                }
                Box::new(SceneBinder(scene.clone()))
            }),
        },
        resolve: None,
        pdf: Some(Arc::new(move |build, batch: &LightPdfBatch, _| {
            let pass = TestDensity::new(build.env.device, batch, &walls);
            build.graph.add_pass(Box::new(pass));
            Ok(true)
        })),
        met_by_surface_rays: false,
        content: Arc::new(|_| true),
    }
}

/// Answers every density question with the scene's `emission.w`: the walls'
/// glow is a sampler's light where that is above 0.
struct TestDensity {
    pipeline: wgpu::ComputePipeline,
    decls: Vec<PortDecl>,
    densities: Port<Buffer>,
    scene: wgpu::Buffer,
}

impl TestDensity {
    fn new(device: &wgpu::Device, batch: &LightPdfBatch, scene: &wgpu::Buffer) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "TestDensity",
            r#"
struct Scene { lo: vec4<f32>, hi: vec4<f32>, albedo: vec4<f32>, emission: vec4<f32>, point: vec4<f32>, range: vec4<f32>, sun: vec4<f32> }
@group(0) @binding(0) var<storage, read_write> densities: array<f32>;
@group(0) @binding(1) var<uniform> scene: Scene;

@compute @workgroup_size(64)
fn answer(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&densities) { densities[id.x] = scene.emission.w; }
}
"#,
            &[],
        );
        let mut io = Io::default();
        let densities = batch.densities_contract();
        let densities = io.modify(densities.name, densities, Access::StorageReadWrite);
        Self {
            pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("TestDensity"),
                layout: None,
                module: &module,
                entry_point: Some("answer"),
                compilation_options: Default::default(),
                cache: None,
            }),
            decls: io.into_ports(),
            densities,
            scene: scene.clone(),
        }
    }
}

impl RenderPass for TestDensity {
    fn name(&self) -> &'static str {
        "TestDensity"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let densities = ctx.buffer(self.densities);
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("TestDensity"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: densities.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.scene.as_entire_binding(),
                },
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("TestDensity"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipeline);
        pass.dispatch_workgroups((SIZE * SIZE).div_ceil(64), 1, 1);
        Ok(())
    }
}

struct Input {
    gpu: &'static Gpu,
    camera: wgpu::Buffer,
    camera_data: GpuCameraUniforms,
    buffers: SceneBufferProjection,
    frame: u64,
}

impl SceneInput for Input {
    fn world_origin(&self) -> DVec3 {
        DVec3::ZERO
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

/// The camera at `eye` looking at `target`, 60 degrees, reversed infinite
/// depth.
fn camera(eye: Vec3, target: Vec3, up: Vec3) -> (GpuCameraUniforms, Mat4) {
    let view = glam::camera::rh::view::look_at_mat4(eye, target, up);
    let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(
        60f32.to_radians(),
        1.0,
        0.05,
    );
    let view_proj = proj * view;
    let mut c = GpuCameraUniforms::zeroed();
    c.view = view.to_cols_array();
    c.proj = proj.to_cols_array();
    c.view_proj = view_proj.to_cols_array();
    c.inv_view_proj = view_proj.inverse().to_cols_array();
    c.position_near = [eye.x, eye.y, eye.z, 0.05];
    (c, view_proj.inverse())
}

/// The image after `frames` frames (a path a pixel each) of `scene` seen
/// from `camera`: each pixel's mean, and the frames summed.
fn render(
    gpu: &'static Gpu,
    scene: Scene,
    camera: GpuCameraUniforms,
    depth: u32,
    frames: u32,
) -> (Vec<Vec3>, u32) {
    render_with(gpu, scene, camera, depth, frames, true, true)
}

fn render_with(
    gpu: &'static Gpu,
    scene: Scene,
    camera: GpuCameraUniforms,
    depth: u32,
    frames: u32,
    light_samples: bool,
    bsdf_samples: bool,
) -> (Vec<Vec3>, u32) {
    render_in(
        gpu,
        scene,
        &[],
        camera,
        depth,
        frames,
        light_samples,
        bsdf_samples,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_in(
    gpu: &'static Gpu,
    scene: Scene,
    media: &[Fog],
    camera: GpuCameraUniforms,
    depth: u32,
    frames: u32,
    light_samples: bool,
    bsdf_samples: bool,
) -> (Vec<Vec3>, u32) {
    let ([sums, _], summed) = render_held(
        gpu,
        scene,
        media,
        camera,
        depth,
        &[(frames, false)],
        light_samples,
        bsdf_samples,
    );
    let means = sums
        .iter()
        .map(|s| Vec3::new(s[0], s[1], s[2]) / s[3].max(1.0))
        .collect();
    (means, summed)
}

/// A pass marking its stream answered short while `short` is set, as a kind
/// whose surfaces are not ready does.
struct Short {
    short: Arc<AtomicBool>,
    answers: Arc<stream::Answers>,
    decls: Vec<PortDecl>,
}

impl RenderPass for Short {
    fn name(&self) -> &'static str {
        "TestShort"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        if self.short.load(Ordering::Relaxed) {
            self.answers.short();
        }
        Ok(())
    }
}

/// The reference's sums (rgb, and the paths summed), the image's and its
/// indirect diffuse's, after `runs` of frames, each run's frames answered short
/// or not, and the frames it counts.
#[allow(clippy::too_many_arguments)]
fn render_held(
    gpu: &'static Gpu,
    scene: Scene,
    media: &[Fog],
    camera: GpuCameraUniforms,
    depth: u32,
    runs: &[(u32, bool)],
    light_samples: bool,
    bsdf_samples: bool,
) -> ([Vec<[f32; 4]>; 2], u32) {
    let settings = ReferenceSettings {
        resolution_scale: 1.0,
        paths_per_frame: SIZE * SIZE,
        max_depth: depth,
        roulette_depth: 3,
        light_samples,
        bsdf_samples,
        starts: false,
    };
    render_from(gpu, scene, media, camera, settings, runs, None)
}

/// [`render_held`] with the reference's `settings`, its paths from `starts`
/// where the settings ask for some.
fn render_from(
    gpu: &'static Gpu,
    scene: Scene,
    media: &[Fog],
    camera: GpuCameraUniforms,
    settings: ReferenceSettings,
    runs: &[(u32, bool)],
    starts: Option<PathStarts>,
) -> ([Vec<[f32; 4]>; 2], u32) {
    use wgpu::util::DeviceExt;
    let scene_buffer = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test scene"),
            contents: bytemuck::bytes_of(&scene),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let camera_buffer = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test camera"),
            contents: bytemuck::bytes_of(&camera),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE,
        });
    let stats = helio_core::FrameStats::new(&gpu.device);
    let frame = FrameDesc {
        width: SIZE,
        height: SIZE,
        internal_width: SIZE,
        internal_height: SIZE,
        surface_format: wgpu::TextureFormat::Rgba8Unorm,
        xr: false,
    };
    let mut env = BuildEnv::new(
        &gpu.device,
        &gpu.queue,
        frame,
        &camera_buffer,
        &camera_buffer,
        &stats,
        true,
    )
    .with_setting(settings)
    .with_setting(LightingSettings {
        debug_mode: REFERENCE_VIEW,
        ..Default::default()
    });
    let short = Arc::new(AtomicBool::new(false));
    let mut test_tracer = tracer(scene_buffer.clone());
    let held = short.clone();
    test_tracer.surface = Arc::new(move |build: &mut NodeBuild<'_, '_>, s: &Stream, _| {
        let answers = stream::answers(build.env, s);
        let mut io = Io::default();
        if let Some(c) = s.surfaces_contract() {
            io.modify(c.name, c, Access::StorageReadWrite);
        }
        build.graph.add_pass(Box::new(Short {
            short: held.clone(),
            answers,
            decls: io.into_ports(),
        }));
        Ok(())
    });
    // The media before the surfaces: the contract puts them after.
    for fog in media {
        let buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("test medium"),
                contents: bytemuck::bytes_of(fog),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        stream::offer_medium_tracer(&mut env, tracer_of("medium", MEDIUM_TRACER, buffer));
    }
    stream::offer(&mut env, test_tracer);
    light_samples::offer(&mut env, sampler(scene_buffer));
    light_samples::offer_tree(&mut env, helio_pass_light_tree::tree());
    let mut registry = NodeRegistry::new();
    FeatureSet::new()
        .with(ReferenceFeature)
        .register_into(&mut registry);
    let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
    for id in ["helio.pass.reference", "helio.pass.reference_display"] {
        let node = registry.get(id).expect("the node is registered");
        let params = node.effective_params(&Default::default());
        node.run(&mut NodeBuild {
            graph: &mut graph,
            env: &mut env,
            params: &params,
            node_id: id,
        })
        .expect("the reference builds");
    }
    graph.lock(SIZE, SIZE);
    if let Some(starts) = starts {
        // Given to a reference no view shows, as a bake does.
        let handle = graph
            .offered(REFERENCE_HANDLE)
            .expect("the reference offers its handle");
        assert!(handle.trace_starts(Some(starts)));
    } else {
        graph.set_debug_mode(REFERENCE_VIEW);
    }
    let mut input = Input {
        gpu,
        camera: camera_buffer,
        camera_data: camera,
        buffers: SceneBufferProjection::empty(),
        frame: 0,
    };
    let texture = |format| {
        gpu.device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: SIZE,
                    height: SIZE,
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
    let (target, depth_view) = (
        texture(wgpu::TextureFormat::Rgba8Unorm),
        texture(wgpu::TextureFormat::Depth32Float),
    );
    for held in runs
        .iter()
        .flat_map(|&(frames, held)| std::iter::repeat_n(held, frames as usize))
    {
        short.store(held, Ordering::Relaxed);
        graph
            .execute(&input, &target, &depth_view)
            .expect("the frame renders");
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        input.frame += 1;
    }
    let image = graph
        .offered(REFERENCE_HANDLE)
        .and_then(|reference| reference.image())
        .expect("the reference holds its image while its view is shown");
    let sums = [&image.image, &image.diffuse].map(|sums| {
        let mut sums = read(gpu, sums);
        sums.truncate((SIZE * SIZE) as usize);
        sums
    });
    (sums, image.frames)
}

/// A frame a kind answered short is not summed, and once it answers in full
/// the image is summed again.
#[test]
fn a_held_image_is_summed_again_once_answered_in_full() {
    let Some(gpu) = gpu() else {
        skipped("a_held_image_is_summed_again_once_answered_in_full");
        return;
    };
    let sums = |runs: &[(u32, bool)]| {
        render_held(
            gpu,
            furnace(0.5, 1.0),
            &[],
            room_camera(),
            2,
            runs,
            true,
            true,
        )
        .0[0]
            .clone()
    };
    let held = sums(&[(4, true)]);
    assert!(held.iter().all(|s| s[3] == 0.0), "held frames were summed");
    let resumed = sums(&[(4, true), (3, false)]);
    assert!(resumed.iter().all(|s| s[3] == 3.0 && s[0] > 0.0));
}

/// Each start's sum, the whole light's and the indirect diffuse's, after
/// `frames` frames of `rows`, given from `origin`.
fn trace(
    gpu: &'static Gpu,
    scene: Scene,
    origin: DVec3,
    rows: &[PathStart],
    depth: u32,
    frames: u32,
) -> [Vec<[f32; 4]>; 2] {
    let starts = PathStarts {
        origin,
        rows: rows.into(),
        paths_per_frame: u32::MAX,
        fixed_only: true,
    };
    let settings = ReferenceSettings {
        paths_per_frame: SIZE * SIZE,
        max_depth: depth,
        starts: true,
        ..Default::default()
    };
    let ([mut all, mut diffuse], _) = render_from(
        gpu,
        scene,
        &[],
        room_camera(),
        settings,
        &[(frames, false)],
        Some(starts),
    );
    all.truncate(rows.len());
    diffuse.truncate(rows.len());
    [all, diffuse]
}

/// In a furnace every start sees the furnace's radiance, a wall's point by its
/// irradiance over pi and a point of the air along its direction, wherever the
/// starts' origin is; and the light of walls a sampler draws is apart from the
/// rest of what arrives at the wall.
#[test]
fn starts_see_the_furnace_as_the_camera_does() {
    let Some(gpu) = gpu() else {
        skipped("starts_see_the_furnace_as_the_camera_does");
        return;
    };
    let origin = DVec3::new(0.5, -1.5, 0.25);
    let rows: Vec<PathStart> = (0..SIZE * SIZE / 2)
        .flat_map(|_| {
            [
                PathStart::surface([0.1, 0.0, -0.3], [0.0, 1.0, 0.0]),
                PathStart::look([0.0, 1.0, 0.0], [0.6, 0.0, -0.8], 0.1),
            ]
        })
        .collect();
    for (depth, expected) in [(1, 1.0), (3, 1.75)] {
        let [all, diffuse] = trace(gpu, furnace(0.5, 1.0), origin, &rows, depth, 8);
        for kind in 0..2 {
            let mean = |sums: &[[f32; 4]]| {
                let own = || sums.iter().skip(kind).step_by(2);
                own().map(|s| s[0]).sum::<f32>() / own().map(|s| s[3]).sum::<f32>()
            };
            let error = (mean(&all) - expected).abs();
            assert!(error < 0.01, "start {kind}, depth {depth}: {}", mean(&all));
            // A look has no diffuse surface.
            let own = [expected, 0.0][kind];
            assert!(
                (mean(&diffuse) - own).abs() < 0.01,
                "start {kind}, depth {depth}: {} of the diffuse",
                mean(&diffuse)
            );
        }
    }
    let mut sampled = furnace(0.5, 1.0);
    sampled.emission[3] = 1.0;
    let [all, diffuse] = trace(gpu, sampled, origin, &rows[..1], 1, 4);
    assert_eq!((all[0][0], all[0][3]), (4.0, 4.0));
    assert_eq!((diffuse[0][0], diffuse[0][3]), (0.0, 4.0));
}

/// What the lights shine on a start itself is not in it, and what they shine
/// on the surface a start looks at is.
#[test]
fn a_start_leaves_out_its_own_direct_light() {
    let Some(gpu) = gpu() else {
        skipped("a_start_leaves_out_its_own_direct_light");
        return;
    };
    let scene = Scene {
        lo: [0.0; 4],
        hi: [0.0; 4],
        albedo: [0.4, 0.4, 0.4, 1.0],
        emission: [0.0; 4],
        point: [0.0; 4],
        range: [1.0, 0.0, 0.0, 0.0],
        sun: [0.0, 1.0, 0.0, 3.0],
    };
    let rows = [
        PathStart::surface([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        PathStart::look([0.0, 2.0, 0.0], [0.0, -1.0, 0.0], 0.0),
    ];
    let [all, _] = trace(gpu, scene, DVec3::ZERO, &rows, 2, 4);
    let mean: Vec<f32> = all.iter().map(|s| s[0] / s[3]).collect();
    assert_eq!(mean[0], 0.0, "the ground's point holds the sun's own light");
    let expected = 0.4 / std::f32::consts::PI * 3.0;
    assert!(
        (mean[1] - expected).abs() < 1e-3 * expected,
        "{} against {expected}",
        mean[1]
    );
}

/// Says a test did not run. Not `eprintln!`: the harness captures it.
fn skipped(test: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "SKIPPED (no GPU adapter): {test}");
}

fn furnace(albedo: f32, emission: f32) -> Scene {
    Scene {
        lo: [-2.0, -1.5, -3.0, 0.0],
        hi: [2.5, 2.0, 1.5, 0.0],
        albedo: [albedo, albedo, albedo, 0.0],
        emission: [emission, emission, emission, 0.0],
        point: [0.0; 4],
        range: [1.0, 0.0, 0.0, 0.0],
        sun: [0.0; 4],
    }
}

fn room_camera() -> GpuCameraUniforms {
    camera(
        Vec3::new(0.3, 0.2, -0.4),
        Vec3::new(1.0, 0.5, -2.0),
        Vec3::Y,
    )
    .0
}

/// A closed white-ish room glowing everywhere: each depth adds a^k E.
#[test]
fn the_furnace_converges_to_its_analytic_radiance_at_every_depth() {
    let Some(gpu) = gpu() else { return };
    let (a, e) = (0.5f32, 1.0f32);
    for (depth, frames) in [(1u32, 8u32), (2, 64), (3, 64), (12, 256)] {
        let (image, summed) = render(gpu, furnace(a, e), room_camera(), depth, frames);
        assert_eq!(summed, frames);
        // The albedo as a surface row holds it (8 bits).
        let a8 = (a * 255.0).round() / 255.0;
        let expected = e * (1.0 - a8.powi(depth as i32)) / (1.0 - a8);
        let mean: f32 = image.iter().map(|c| c.x).sum::<f32>() / image.len() as f32;
        // Depths 1 to 3 have no roulette: every path carries exactly
        // a^k of each bounce's emission (a Lambertian sample's weight is its
        // albedo), so the mean is exact up to f32 and the packing. Depth 12 is a Monte
        // Carlo estimate: 1% over 1024 x 256 paths.
        let tolerance = if depth <= 3 { 1e-3 } else { 0.01 } * expected;
        println!("depth {depth}: mean {mean}, analytic {expected}");
        assert!(
            (mean - expected).abs() <= tolerance,
            "depth {depth}: {mean} against {expected}"
        );
        for c in &image {
            assert!(
                c.is_finite() && (c.x - c.y).abs() < 1e-4 && (c.x - c.z).abs() < 1e-4,
                "{c}"
            );
        }
    }
}

/// In the furnace, a wall's glow a first bounce meets is the camera's hit's
/// direct light where the walls are a light the samplers draw (the BSDF
/// samples' share of it), and so not in the indirect diffuse; it is there
/// where nothing draws them. By BSDF samples alone each bounce brings
/// `a^k e` exactly, and the image is the same either way.
#[test]
fn a_sampled_light_the_first_bounce_meets_is_direct_light() {
    let Some(gpu) = gpu() else {
        skipped("a_sampled_light_the_first_bounce_meets_is_direct_light");
        return;
    };
    let (a, e) = (0.5f32, 1.0f32);
    let a8 = (a * 255.0).round() / 255.0;
    for (density, indirect) in [(0.0f32, a8 + a8 * a8), (0.5, a8 * a8)] {
        let mut scene = furnace(a, e);
        scene.emission[3] = density;
        let (sums, _) = render_held(
            gpu,
            scene,
            &[],
            room_camera(),
            3,
            &[(8, false)],
            false,
            true,
        );
        let [image, diffuse] =
            sums.map(|sums| sums.iter().map(|s| s[0] / s[3]).sum::<f32>() / sums.len() as f32);
        println!("density {density}: image {image}, indirect diffuse {diffuse}");
        assert!((image - e * (1.0 + a8 + a8 * a8)).abs() < 2e-3, "{image}");
        assert!(
            (diffuse - e * indirect).abs() < 2e-3,
            "{diffuse} against {indirect}"
        );
    }
}

/// The mean radiance of the image.
fn mean(image: &[Vec3]) -> f32 {
    image.iter().map(|c| c.x).sum::<f32>() / image.len() as f32
}

/// A face turned from the sun, lit by a slope that faces it: where the tracer
/// says the normal is a filtered one (a terrain's step standing for its
/// slope) it takes the slope's light, `rho / pi E cos`, and where it does not
/// (a wall whose normal map or bevel leans into the sun) it stays black.
#[test]
fn a_step_turned_from_the_sun_is_lit_as_its_slope_and_a_wall_is_not() {
    let Some(gpu) = gpu() else {
        return skipped("a step turned from the sun");
    };
    let rho = 153.0f32 / 255.0;
    let sun = Vec3::new(3f32.sqrt() / 2.0, 0.5, 0.0);
    let e_sun = 2.0f32;
    let (camera, _) = camera(
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::new(0.0, 0.0, -0.01),
        Vec3::NEG_Z,
    );
    let lit = |tilt: f32, filtered: f32| {
        let scene = Scene {
            lo: [0.0, 0.0, 0.0, tilt],
            hi: [0.0, 0.0, 0.0, filtered],
            albedo: [rho, rho, rho, 1.0],
            emission: [0.0; 4],
            point: [0.0; 4],
            range: [1.0, 0.0, 0.0, 0.0],
            sun: [sun.x, sun.y, sun.z, e_sun],
        };
        render(gpu, scene, camera, 1, 64).0
    };
    let analytic = rho / std::f32::consts::PI * e_sun * sun.y;
    let near = |image: &[Vec3]| {
        image
            .iter()
            .all(|c| (c.x - analytic).abs() < 0.02 * analytic)
    };
    // The sun stands 30 degrees up: a face leaning 45 away is turned from it.
    assert!(near(&lit(0.0, 0.0)), "a level face is lit");
    let step = lit(1.0, 1.0);
    assert!(near(&step), "a step: {} for {analytic}", mean(&step));
    let wall = lit(1.0, 0.0);
    assert!(
        wall.iter().all(|c| *c == Vec3::ZERO),
        "a wall turned from the sun: {}",
        mean(&wall)
    );
}

/// Bounced light keeps the same rule: a furnace whose faces lean off their
/// filtered normals holds the furnace's energy, no sample lost to the face
/// (`E (1 + a)` with two surfaces); with the same normals bent, not filtered,
/// the samples past the face are lost.
#[test]
fn a_furnace_of_steps_holds_its_energy() {
    let Some(gpu) = gpu() else {
        return skipped("a furnace of steps");
    };
    let (albedo, emission) = (153.0f32 / 255.0, 1.0f32);
    let of = |filtered: f32| {
        let mut scene = furnace(albedo, emission);
        scene.lo[3] = 1.0;
        scene.hi[3] = filtered;
        mean(&render(gpu, scene, room_camera(), 2, 256).0)
    };
    let analytic = emission * (1.0 + albedo);
    let (steps, bent) = (of(1.0), of(0.0));
    println!("furnace of steps: {steps} for {analytic}; of bent normals {bent}");
    assert!(
        (steps - analytic).abs() < 0.01 * analytic,
        "{steps} for {analytic}"
    );
    assert!(bent < 0.97 * analytic, "the leak guard: {bent}");
}

/// In the furnace with glass on every ray's way, which lets `T` through per
/// channel: a path's k-th hit is seen through k + 1 panes, so its emission
/// arrives as `T^(k + 1) a^k e`. Exact at depths without roulette, as the
/// clear furnace is.
#[test]
fn every_segment_is_tinted_by_the_glass_on_its_way() {
    let Some(gpu) = gpu() else { return };
    let (a, e) = (0.5f32, 1.0f32);
    let tint = [1.0f32, 0.6, 0.1];
    let mut scene = furnace(a, e);
    scene.range[1..].copy_from_slice(&tint.map(|t| 1.0 - t));
    let a8 = (a * 255.0).round() / 255.0;
    for depth in [1u32, 3] {
        let (image, _) = render(gpu, scene, room_camera(), depth, 8);
        let mean = image.iter().sum::<Vec3>() / image.len() as f32;
        for (channel, t) in tint.iter().enumerate() {
            let expected: f32 = (0..depth as i32)
                .map(|k| t.powi(k + 1) * a8.powi(k) * e)
                .sum();
            // The way's share is held in 10 bits, up to `depth` times over.
            let tolerance = depth as f32 * 0.5 / 1023.0 + 1e-3 * expected;
            println!(
                "depth {depth} channel {channel}: {} for {expected}",
                mean[channel]
            );
            assert!(
                (mean[channel] - expected).abs() <= tolerance,
                "depth {depth} channel {channel}: {} against {expected}",
                mean[channel]
            );
        }
    }
}

/// Ground of albedo rho under a point light and a sun, direct light only.
#[test]
fn direct_light_matches_the_analytic_irradiance() {
    let Some(gpu) = gpu() else { return };
    let rho = 153.0f32 / 255.0;
    let light = Vec3::new(0.4, 2.0, -0.3);
    let (intensity, range) = (30.0f32, 8.0f32);
    let sun = Vec3::new(0.3, 1.0, 0.5).normalize();
    let e_sun = 2.0f32;
    let scene = Scene {
        lo: [0.0; 4],
        hi: [0.0; 4],
        albedo: [rho, rho, rho, 1.0],
        emission: [0.0; 4],
        point: [light.x, light.y, light.z, intensity],
        range: [range, 0.0, 0.0, 0.0],
        sun: [sun.x, sun.y, sun.z, e_sun],
    };
    let eye = Vec3::new(0.0, 3.0, 0.0);
    let (camera, clip_to_frame) = camera(eye, Vec3::new(0.0, 0.0, -0.01), Vec3::NEG_Z);
    let frames = 512;
    let (image, _) = render(gpu, scene, camera, 1, frames);
    // The analytic radiance at the ground point under each pixel's centre
    // (the light varies smoothly over a pixel's jitter).
    let mut worst = 0.0f32;
    let mut sum_error = 0.0f32;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let ndc = glam::Vec2::new(
                (x as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0,
                1.0 - (y as f32 + 0.5) / SIZE as f32 * 2.0,
            );
            let near = clip_to_frame * ndc.extend(1.0).extend(1.0);
            let mid = clip_to_frame * ndc.extend(0.5).extend(1.0);
            let dir = (mid.truncate() / mid.w - near.truncate() / near.w).normalize();
            let p = eye + dir * (-eye.y / dir.y);
            let to_light = light - p;
            let d = to_light.length();
            let win = (1.0 - (d / range).powi(4)).max(0.0);
            let analytic = rho / std::f32::consts::PI
                * (intensity * win * (to_light.y / d) / (d * d) + e_sun * sun.y);
            let got = image[(y * SIZE + x) as usize].x;
            let error = (got - analytic).abs() / analytic;
            worst = worst.max(error);
            sum_error += error;
        }
    }
    let mean_error = sum_error / (SIZE * SIZE) as f32;
    println!("direct light: mean relative error {mean_error}, worst {worst}");
    // 512 samples a pixel, one of two lights each: a few percent a pixel,
    // well under 1% on average (the pixel's jitter adds its gradient's
    // second order).
    assert!(mean_error < 0.01, "mean relative error {mean_error}");
    assert!(worst < 0.08, "worst relative error {worst}");
}

/// Each pixel's ray through its centre, from `clip_to_frame`.
fn rays(clip_to_frame: Mat4) -> Vec<Vec3> {
    let mut rays = Vec::new();
    for y in 0..SIZE {
        for x in 0..SIZE {
            let at = |v: u32| (v as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
            let ndc = glam::Vec2::new(at(x), -at(y));
            let near = clip_to_frame * ndc.extend(1.0).extend(1.0);
            let mid = clip_to_frame * ndc.extend(0.5).extend(1.0);
            rays.push((mid.truncate() / mid.w - near.truncate() / near.w).normalize());
        }
    }
    rays
}

/// The distances a ray from `eye` along `dir` enters and leaves `fog`'s box
/// at (equal: it misses it).
fn crossing(fog: &Fog, eye: Vec3, dir: Vec3) -> (f32, f32) {
    let a = (Vec3::from(fog.lo) - eye) / dir;
    let b = (Vec3::from(fog.hi) - eye) / dir;
    let from = a.min(b).max_element().max(0.0);
    (from, a.max(b).min_element().max(from))
}

/// Two boxes of the same white-lit room, one overlapping the other's far
/// half.
fn two_fogs(albedo: f32) -> [Fog; 2] {
    let fog = |lo: [f32; 3], hi: [f32; 3], extinction, g| Fog {
        lo,
        hi,
        extinction,
        g,
        albedo: [albedo; 4],
        emission: [0.0; 4],
    };
    [
        fog([-0.6, -0.8, -2.0], [1.6, 1.4, -1.0], 0.9, 0.7),
        fog([-0.2, -0.6, -2.6], [2.0, 1.6, -1.5], 1.3, -0.4),
    ]
}

/// Black media before a glowing wall: each ray keeps `exp(-depth)` of it,
/// over both media where they overlap, whichever traces first.
#[test]
fn media_dim_what_lies_behind_them_by_their_depth() {
    let Some(gpu) = gpu() else { return };
    let eye = Vec3::new(0.3, 0.2, -0.4);
    let (camera, clip_to_frame) = camera(eye, Vec3::new(1.0, 0.5, -2.0), Vec3::Y);
    let [a, b] = two_fogs(0.0);
    let frames = 1024;
    for media in [vec![a], vec![a, b], vec![b, a]] {
        let (image, _) = render_in(
            gpu,
            furnace(0.0, 1.0),
            &media,
            camera,
            1,
            frames,
            true,
            true,
        );
        let (mut bias, mut most) = (0.0f32, 0.0f32);
        for (got, dir) in image.iter().zip(rays(clip_to_frame)) {
            let depth: f32 = media
                .iter()
                .map(|fog| {
                    let (from, to) = crossing(fog, eye, dir);
                    fog.extinction * (to - from)
                })
                .sum();
            let error = got.x - (-depth).exp();
            bias += error / image.len() as f32;
            most = most.max(error.abs());
        }
        println!("{} media: bias {bias}, most {most}", media.len());
        // A pixel is a coin thrown 1024 times: a deviation of at most 0.016,
        // and of 0.0005 over the image's 1024 pixels. A pixel on a box's
        // edge sees both sides of it.
        assert!(bias.abs() < 0.002, "bias {bias}");
        assert!(most < 0.12, "{most}");
    }
}

/// White media in an even light look like that light, whatever their density
/// and phase: nothing is lost or made in the scattering, the choice of the
/// next ray or the shadow rays.
#[test]
fn white_media_in_an_even_light_are_not_seen() {
    let Some(gpu) = gpu() else { return };
    let render = |media: &[Fog]| {
        let black_walls = furnace(0.0, 1.0);
        let (image, _) = render_in(gpu, black_walls, media, room_camera(), 12, 256, true, true);
        image.iter().map(|c| c.x).sum::<f32>() / image.len() as f32
    };
    // Half as dense as the other tests' media: one path in 4000 is still
    // inside after its 12 depths, and what it would bring is not counted.
    let thin = |albedo| {
        two_fogs(albedo).map(|fog| Fog {
            extinction: fog.extinction * 0.5,
            ..fog
        })
    };
    let white = render(&thin(1.0));
    let grey = render(&thin(0.5));
    println!("white {white}, grey {grey}");
    assert!((white - 1.0).abs() < 1e-3, "{white}");
    assert!(grey < 0.9, "{grey}");
}

/// A sun over a grey medium above black ground, light scattered once: the
/// radiance of each pixel against its integral along the ray, whose shadow
/// rays the medium dims too.
#[test]
fn light_scattered_once_matches_its_integral() {
    let Some(gpu) = gpu() else { return };
    let sun = Vec3::new(0.3, 1.0, 0.5).normalize();
    let e_sun = 2.0f32;
    let ground = Scene {
        lo: [0.0; 4],
        hi: [0.0; 4],
        albedo: [0.0, 0.0, 0.0, 1.0],
        emission: [0.0; 4],
        point: [0.0; 4],
        range: [1.0, 0.0, 0.0, 0.0],
        sun: [sun.x, sun.y, sun.z, e_sun],
    };
    let fog = Fog {
        lo: [-50.0, 0.5, -50.0],
        hi: [50.0, 2.0, 50.0],
        extinction: 0.8,
        g: 0.6,
        albedo: [0.75, 0.5, 0.25, 0.0],
        emission: [0.0; 4],
    };
    let eye = Vec3::new(0.0, 3.0, 0.0);
    let (camera, clip_to_frame) = camera(eye, Vec3::new(0.0, 0.0, -0.01), Vec3::NEG_Z);
    let (image, _) = render_in(gpu, ground, &[fog], camera, 1, 512, true, true);
    let (mut got, mut expected) = (Vec3::ZERO, Vec3::ZERO);
    for (pixel, dir) in image.iter().zip(rays(clip_to_frame)) {
        let (from, to) = crossing(&fog, eye, dir);
        let cosine = dir.dot(sun);
        let g = fog.g;
        let phase = (1.0 - g * g)
            / (4.0 * std::f32::consts::PI * (1.0 + g * g - 2.0 * g * cosine).powf(1.5));
        const STEPS: u32 = 256;
        let dt = (to - from) / STEPS as f32;
        let mut seen = 0.0;
        for i in 0..STEPS {
            let t = from + (i as f32 + 0.5) * dt;
            let to_top = (fog.hi[1] - (eye + dir * t).y) / sun.y;
            seen += (-fog.extinction * (t - from + to_top)).exp() * dt;
        }
        let albedo = Vec3::new(fog.albedo[0], fog.albedo[1], fog.albedo[2]);
        expected += albedo * (fog.extinction * phase * e_sun * seen);
        got += *pixel;
    }
    let ratio = got / expected;
    println!("scattered once: {ratio} of the integral");
    // Half a million paths, of which about two thirds scatter.
    assert!((ratio - 1.0).abs().max_element() < 0.01, "{ratio}");
}

/// Four times the paths, half the error.
#[test]
fn the_error_falls_as_one_over_the_square_root_of_the_samples() {
    let Some(gpu) = gpu() else { return };
    let (a, e) = (0.7f32, 1.0f32);
    let depth = 12;
    let a8 = (a * 255.0).round() / 255.0;
    let expected = e * (1.0 - a8.powi(depth as i32)) / (1.0 - a8);
    let rms = |frames| {
        let (image, _) = render(gpu, furnace(a, e), room_camera(), depth, frames);
        (image.iter().map(|c| (c.x - expected).powi(2)).sum::<f32>() / image.len() as f32).sqrt()
    };
    let (coarse, fine) = (rms(16), rms(64));
    let ratio = coarse / fine;
    println!("rms error {coarse} at 16 paths a pixel, {fine} at 64: ratio {ratio}");
    assert!((1.6..2.5).contains(&ratio), "ratio {ratio}");
}

#[test]
fn reference_technique_settings_parse_and_converge() {
    let light_only = ReferenceSettings::default().with_choices(|k| match k {
        "bsdf_samples" => Some("0".to_string()),
        _ => None,
    });
    assert!(light_only.light_samples && !light_only.bsdf_samples);
    let bsdf_only = ReferenceSettings::default().with_choices(|k| match k {
        "light_samples" => Some("0".to_string()),
        _ => None,
    });
    assert!(!bsdf_only.light_samples && bsdf_only.bsdf_samples);

    let Some(gpu) = gpu() else { return };
    let (a, e) = (0.5f32, 1.0f32);
    let a8 = (a * 255.0).round() / 255.0;
    let expected = e * (1.0 - a8.powi(3)) / (1.0 - a8);
    for (name, ls, bs) in [
        ("light_only", true, false),
        ("bsdf_only", false, true),
        ("mis", true, true),
    ] {
        let (image, _) = render_with(gpu, furnace(a, e), room_camera(), 3, 32, ls, bs);
        let mean: f32 = image.iter().map(|c| c.x).sum::<f32>() / image.len() as f32;
        assert!(
            (mean - expected).abs() <= 1e-3 * expected,
            "{name}: {mean} against {expected}"
        );
    }
}

/// The reference is what other techniques are compared against: it declares
/// every nearest stream and light batch exact (`rays::exact`) before the
/// kinds build their passes, so none shades a hit with a stand-in.
#[test]
fn the_reference_asks_for_exact_surfaces_and_light_samples() {
    use wgpu::util::DeviceExt;
    let Some(gpu) = gpu() else {
        skipped("the_reference_asks_for_exact_surfaces_and_light_samples");
        return;
    };
    let buffer = |usage| {
        gpu.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &[0; 512],
                usage,
            })
    };
    let scene = buffer(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE);
    let camera = buffer(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE);
    let stats = helio_core::FrameStats::new(&gpu.device);
    let frame = FrameDesc {
        width: SIZE,
        height: SIZE,
        internal_width: SIZE,
        internal_height: SIZE,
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
    )
    .with_setting(ReferenceSettings {
        max_depth: 3,
        ..Default::default()
    });

    let streams = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = streams.clone();
    let mut test_tracer = tracer(scene.clone());
    test_tracer.surface = Arc::new(move |build: &mut NodeBuild<'_, '_>, stream: &Stream, _| {
        let exact = helio_frame_api::rays::exact::required(build.env, stream.header);
        seen.lock().unwrap().push((stream.name, exact));
        Ok(())
    });
    let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = batches.clone();
    let mut test_sampler = sampler(scene);
    test_sampler.resolve = Some(Arc::new(
        move |build: &mut NodeBuild<'_, '_>, batch: &light_samples::LightBatch, _| {
            let exact = helio_frame_api::rays::exact::required(build.env, batch.header);
            seen.lock().unwrap().push(exact);
            Ok(())
        },
    ));
    stream::offer(&mut env, test_tracer);
    light_samples::offer(&mut env, test_sampler);
    light_samples::offer_tree(&mut env, helio_pass_light_tree::tree());

    let mut registry = NodeRegistry::new();
    FeatureSet::new()
        .with(ReferenceFeature)
        .register_into(&mut registry);
    let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
    let node = registry
        .get("helio.pass.reference")
        .expect("the node is registered");
    let params = node.effective_params(&Default::default());
    node.run(&mut NodeBuild {
        graph: &mut graph,
        env: &mut env,
        params: &params,
        node_id: "reference",
    })
    .expect("the reference builds");

    let streams = streams.lock().unwrap();
    assert_eq!(streams.len(), 3, "a nearest stream a depth");
    assert!(streams.iter().all(|(_, exact)| *exact), "{streams:?}");
    let batches = batches.lock().unwrap();
    assert_eq!(batches.len(), 3, "a light batch a depth");
    assert!(batches.iter().all(|exact| *exact), "{batches:?}");
}
