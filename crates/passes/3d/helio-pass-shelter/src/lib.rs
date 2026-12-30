//! What lies open to the sky round the eye (`helio_frame_api::shelter`): a
//! ray straight down each column of a map, a part of them in every frame. The
//! near map and the far one are made alike, each for who asks for it.
//!
//! A map is made in [`shelter::PARTS`] frames and shown when it is whole, so
//! what is shown is of one place and up to twice that many frames old. Until
//! the first one of a place is whole, all of it is sheltered. The
//! first reader's request adds the passes; they run in the frames that hold a
//! reader, and there are none where nothing answers the rays.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use helio_core::gpu_cache::GpuCache;
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Texture, Value};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_feature_api::{Feature, FeatureRegistrar};
use helio_frame_api::rays::stream::{
    self, Answers, RayClass, SceneHit, SceneRay, Stream, StreamBuffers, StreamPorts, SurfaceDetail,
};
use helio_frame_api::shelter::{self, Level, Place, RegisterShelter, ShelterFrame, PARTS, SIDE};

/// Metres over the eye where the rays begin: over what stands round it, and in
/// a cave in the rock over it, which is shelter as well.
const ABOVE: f32 = 500.0;
/// Metres under the eye where they end, in the near map and in the far one.
const BELOW: [f32; 2] = [100.0, 500.0];
/// Rays in a frame.
const RAYS: u32 = SIDE * SIDE / PARTS;
/// A smaller turn of up is not followed: over the map it is a few centimetres.
const LEAST_TURN: f64 = 1.0e-3;

/// The stream of the rays of `level`'s map.
pub fn rays(level: Level) -> Stream {
    let name = match level {
        Level::Near => "shelter",
        Level::Far => "shelter far",
    };
    Stream::new(name, RayClass::Nearest, RAYS).with_detail(SurfaceDetail::Diffuse)
}

/// `Ask` (`shelter_rays.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ask {
    first: [f32; 3],
    part: u32,
    along: [f32; 3],
    above: f32,
    across: [f32; 3],
    reach: f32,
    up: [f32; 3],
    cone: u32,
}

/// How far the eye may go while a map is made, as a share of its width. The map
/// is shown for as long again, and the eye is still in it then.
const GOES: f64 = 0.2;
/// Maps begun one after the other, none of them whole, after which the eye is
/// too fast for any: then all is open, as it mostly is where one goes so fast.
const TOO_FAST: u32 = 2;

/// Which map is shown and which is being made.
struct Maps {
    level: Level,
    views: [wgpu::TextureView; 2],
    /// The one that is being made, and how many parts of it are there.
    making: usize,
    parts: u32,
    place: Option<Place>,
    shown: Option<Place>,
    /// Maps left before they were whole, since the last that was.
    left: u32,
}

impl Maps {
    /// The map to go on with for an eye at `eye`: a new one when the last is
    /// whole, or when the eye is elsewhere before it is.
    fn place(&mut self, eye: DVec3, up: DVec3) -> Place {
        let held = self
            .place
            .filter(|place| place.up.distance(up) < LEAST_TURN);
        let here = Place::round(eye, held.map_or(up, |place| place.up), self.level);
        let near = |place: &Place| place.middle.distance(here.middle) < GOES * self.level.reach();
        if self.parts > 0 {
            if let Some(place) = held.filter(near) {
                return place;
            }
            self.left += 1;
        }
        self.parts = 0;
        self.place = Some(here);
        here
    }

    /// One more part of it is there.
    fn went_on(&mut self) {
        self.parts += 1;
        if self.parts == PARTS {
            self.shown = self.place;
            self.making = 1 - self.making;
            self.parts = 0;
            self.left = 0;
        }
    }

    /// What an eye at `eye` is told in a frame at `origin`, while the map of
    /// `place` is being made.
    fn told(&self, eye: DVec3, place: Place, origin: DVec3) -> ShelterFrame {
        let is_in = |shown: &Place| shown.middle.distance(eye) < self.level.reach() * 0.5;
        match self.shown.filter(is_in) {
            Some(shown) => shown.frame(origin),
            None if self.left < TOO_FAST => place.frame_to_come(origin),
            None => ShelterFrame::default(),
        }
    }
}

type Shared = Arc<Mutex<Maps>>;

fn held(maps: &Shared) -> MutexGuard<'_, Maps> {
    maps.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What both passes draw on.
struct Kernels {
    layouts: [wgpu::BindGroupLayout; 2],
    ask: wgpu::ComputePipeline,
    keep: wgpu::ComputePipeline,
}

impl Kernels {
    fn new(device: &wgpu::Device) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let buffer = |ty, bytes| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: std::num::NonZeroU64::new(bytes),
        };
        let ask = || {
            let bytes = size_of::<Ask>() as u64;
            entry(0, buffer(wgpu::BufferBindingType::Uniform, bytes))
        };
        let rows = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Shelter"),
                entries,
            })
        };
        let layouts = [
            layout(&[ask(), entry(1, buffer(rows(false), SceneRay::BYTES))]),
            layout(&[
                ask(),
                entry(2, buffer(rows(true), SceneHit::BYTES)),
                entry(
                    3,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: shelter::FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                ),
            ]),
        ];
        let module = helio_core::shader::module_with(
            device,
            "Shelter",
            helio_core::include_wgsl!("../shaders/shelter_rays.wgsl"),
            &[stream::SNIPPET],
        );
        let pipeline = |layout, kernel| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Shelter"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some("Shelter"),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(kernel),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        Self {
            ask: pipeline(&layouts[0], "cs_ask"),
            keep: pipeline(&layouts[1], "cs_keep"),
            layouts,
        }
    }
}

fn uniform<T>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size_of::<T>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn bound(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn run(
    ctx: &mut PassContext,
    label: &'static str,
    pipeline: &wgpu::ComputePipeline,
    group: &wgpu::BindGroup,
) {
    let mut cmds = ctx.graphics_cmds();
    let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_bind_group(0, Some(group), &[]);
    pass.set_pipeline(pipeline);
    pass.dispatch_workgroups(RAYS / 64, 1, 1);
}

/// Sends a part of the map's rays, and publishes the map that is whole.
pub struct ShelterRaysPass {
    level: Level,
    decls: Vec<PortDecl>,
    up: Opt<Value<DVec3>>,
    frame_out: Port<Buffer>,
    map_out: Port<Texture>,
    ports: StreamPorts,
    stream: Stream,
    maps: Shared,
    kernels: Arc<Kernels>,
    ask: wgpu::Buffer,
    header: wgpu::Buffer,
    frame: wgpu::Buffer,
    /// The map that is shown in this frame.
    shown: Option<wgpu::TextureView>,
    buffers: Option<StreamBuffers>,
    answers: Arc<Answers>,
    cache: GpuCache,
}

impl RenderPass for ShelterRaysPass {
    fn name(&self) -> &'static str {
        match self.level {
            Level::Near => "ShelterRays",
            Level::Far => "ShelterFarRays",
        }
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        // What was open then may not be when it is asked again.
        let mut maps = held(&self.maps);
        (maps.parts, maps.left) = (0, 0);
        (maps.place, maps.shown) = (None, None);
        self.shown = None;
        self.buffers = None;
        self.cache = GpuCache::new();
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let eye = glam::Vec4::from(ctx.camera_data.position_near).truncate();
        let up = ctx.try_value(self.up).map_or(DVec3::Y, |up| *up);
        let mut maps = held(&self.maps);
        let eye = ctx.world_origin + eye.as_dvec3();
        let place = maps.place(eye, up);
        let (first, [along, across]) = place.columns(ctx.world_origin);
        // As wide as a column, so a tree stops its share of them.
        let cone = SceneRay::cone(self.level.step() as f32, 0.0, stream::MASK_ALL);
        let ray =
            SceneRay::new([0.0; 3], 0.0, [0.0; 3], cone).in_space(ctx.camera_data.view_info[3]);
        let ask = Ask {
            first: first.to_array(),
            part: maps.parts,
            along: along.to_array(),
            above: ABOVE,
            across: across.to_array(),
            reach: ABOVE + BELOW[self.level as usize],
            up: place.up.as_vec3().to_array(),
            cone: ray.cone,
        };
        let write = |buffer: &wgpu::Buffer, bytes: &[u8]| {
            helio_core::upload::write_buffer(ctx.queue, buffer, 0, bytes);
        };
        write(&self.ask, bytemuck::bytes_of(&ask));
        let told = maps.told(eye, place, ctx.world_origin);
        write(&self.frame, bytemuck::bytes_of(&told));
        self.shown = Some(maps.views[1 - maps.making].clone());
        stream::set_count(ctx.queue, &self.header, RAYS);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let buffers = StreamBuffers::of_frame(ctx, &self.stream, &self.ports, &self.header);
        self.answers.begin();
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Shelter Rays"),
                layout: &self.kernels.layouts[0],
                entries: &[bound(0, &self.ask), bound(1, &buffers.rays)],
            },
        );
        buffers.clear(&mut ctx.graphics_cmds());
        run(ctx, "Shelter Rays", &self.kernels.ask, &group);
        self.buffers = Some(buffers);
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        if let Some(buffers) = &self.buffers {
            buffers.publish(&self.ports, ports);
        }
        if let Some(shown) = &self.shown {
            ports.publish_buffer(self.frame_out, &self.frame);
            ports.publish_view(self.map_out, shown);
        }
    }
}

/// Keeps what the rays found.
pub struct ShelterMapPass {
    level: Level,
    decls: Vec<PortDecl>,
    ports: StreamPorts,
    maps: Shared,
    kernels: Arc<Kernels>,
    ask: wgpu::Buffer,
    answers: Arc<Answers>,
    cache: GpuCache,
}

impl RenderPass for ShelterMapPass {
    fn name(&self) -> &'static str {
        match self.level {
            Level::Near => "ShelterMap",
            Level::Far => "ShelterFarMap",
        }
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.cache = GpuCache::new();
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        // Something is there that a tracer does not know yet: ask again.
        if !self.answers.complete() {
            return Ok(());
        }
        let hits = ctx.buffer(self.ports.hits);
        let mut maps = held(&self.maps);
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Shelter Map"),
                layout: &self.kernels.layouts[1],
                entries: &[
                    bound(0, &self.ask),
                    bound(2, &hits),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&maps.views[maps.making]),
                    },
                ],
            },
        );
        run(ctx, "Shelter Map", &self.kernels.keep, &group);
        maps.went_on();
        Ok(())
    }
}

/// The frame's shelter as a feature: who makes it, where a reader asks.
pub struct ShelterFeature;

impl Feature for ShelterFeature {
    fn id(&self) -> &'static str {
        "helio.shelter"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.shelter(Arc::new(|build, level| {
            if stream::traced(build.env) == 0 {
                return Ok(false);
            }
            let stream = rays(level);
            let device = build.env.device.clone();
            let view = |_| {
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("Shelter"),
                    size: wgpu::Extent3d {
                        width: SIDE,
                        height: SIDE,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: shelter::FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                texture.create_view(&Default::default())
            };
            let maps: Shared = Arc::new(Mutex::new(Maps {
                level,
                views: [0, 1].map(view),
                making: 0,
                parts: 0,
                place: None,
                shown: None,
                left: 0,
            }));
            let kernels = Arc::new(Kernels::new(&device));
            let ask = uniform::<Ask>(&device, "Shelter Ask");
            let answers = stream::answers(build.env, &stream);

            let mut io = Io::default();
            let up = io.payload(shelter::UP);
            let frame_out = io.publish(level.frame().name, level.frame());
            let map_out = io.publish(level.map().name, level.map());
            let ports = stream.declare_owner(&mut io);
            build.graph.add_pass(Box::new(ShelterRaysPass {
                level,
                decls: io.into_ports(),
                up,
                frame_out,
                map_out,
                ports,
                stream,
                maps: maps.clone(),
                kernels: kernels.clone(),
                ask: ask.clone(),
                header: stream::header_buffer(&device, "Shelter ray header"),
                frame: uniform::<ShelterFrame>(&device, "Frame Shelter"),
                shown: None,
                buffers: None,
                answers: answers.clone(),
                cache: GpuCache::new(),
            }));
            stream::trace(build, &stream)?;
            let mut io = Io::default();
            let ports = stream.declare_reader(&mut io);
            build.graph.add_pass(Box::new(ShelterMapPass {
                level,
                decls: io.into_ports(),
                ports,
                maps,
                kernels,
                ask,
                answers,
                cache: GpuCache::new(),
            }));
            Ok(true)
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_have_the_shaders_layout() {
        assert_eq!(size_of::<Ask>(), 64);
        assert_eq!(std::mem::offset_of!(Ask, across), 32);
        assert_eq!(RAYS % 64, 0);
        let shader = include_str!("../shaders/shelter_rays.wgsl");
        assert!(shader.contains(&format!("const SIDE: u32 = {SIDE}u;")));
        let apart = PARTS.isqrt();
        assert_eq!(apart * apart, PARTS);
        assert!(shader.contains(&format!("const APART: u32 = {apart}u;")));
    }
}
