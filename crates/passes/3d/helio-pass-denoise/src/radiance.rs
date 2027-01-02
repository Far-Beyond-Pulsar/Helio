//! The denoiser's radiance signals (a specular lobe's sampled directions:
//! traced reflections; `shaders/radiance.wgsl`, which documents the stages).
//!
//! What differs from irradiance: a specular lobe's light moves with the view,
//! so history is read where the reflected image was (the virtual point behind
//! the surface), a neighbour's sample counts by how likely the pixel's own
//! lobe was to draw it, and the spatial stage's width is the lobe's on screen
//! (nothing for a mirror). This is the specular path of ReBLUR and of Lumen's
//! reflection resolve, over the frame's history alone.
//!
//! **Cost** (internal pixels `P`): temporal 9 samples (of a lobe estimate
//! those whose tent reaches the pixel, one where every pixel is traced, and the
//! 9 where its history moved on the screen) and up to 8 history taps a pixel; spatial 2 x 9 taps where the lobe is wider than a pixel. An
//! 8x8 workgroup of the temporal stage loads its samples, their guides and
//! the density of the lobes they were drawn from once into workgroup memory
//! (100 loads where its pixels read 576), but a lobe estimate's. The spatial
//! stage loads its own:
//! shared, it took 60 to 80% longer (docs/architecture/rendering.md, "What a
//! workgroup shares").
//! Memory: the radiance three times (history, temporal result, the spatial
//! stage's ping: `Rgba16Float`) and the hit distance twice (last frame's and
//! this one's: `R32Float`), 32 bytes a pixel. A view keeps the history and the
//! hit distances (16 bytes a pixel); the temporal result and the ping are the
//! graph's transient textures, which signals use one after another. Nothing
//! scales with the scene.

use std::sync::{Arc, Mutex};

use helio_core::graph::ports::{Buffer, Contract, Io, Opt, Port, PortDecl, Texture, Value};
use helio_core::graph::TransientTexture;
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::denoise::{self, RadianceSample, Signal, SignalKind};
use helio_frame_api::history;

use crate::{
    buffer_entry, signal_constants, texture_desc, texture_entry, DenoiseSettings, Params, HALF,
    IDLE_VIEW_FRAMES, PARAMS_BYTES,
};

/// The snippets `radiance.wgsl` is built with.
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 8] = [
    history::SNIPPET,
    history::SURFACE_STOPS_SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::BSDF_SNIPPET,
    denoise::IRRADIANCE_SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
    helio_frame_api::sampling::HALF_SNIPPET,
    crate::HALF_SNIPPET,
];

/// Views kept history for at once.
const MAX_VIEWS: usize = 8;
const SPATIAL_ITERATIONS: usize = 2;

/// A pixel's hit distance: what `temporal` makes of it, which the spatial stage
/// reads and does not change.
const HIT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// The keys of the textures that live within one signal's pass.
const SCRATCH: [&str; 2] = ["denoise.radiance_temp", "denoise.radiance_ping"];

/// What one view keeps for its next frame.
struct Targets {
    size: [u32; 2],
    /// Radiance and length: the signal's output and the next frame's history.
    history: TransientTexture,
    /// Hit distances, one the last frame's and the other this one's (an
    /// output, too).
    hits: [TransientTexture; 2],
    /// The one of `hits` the last frame wrote.
    latest: usize,
    primed: bool,
}

impl Targets {
    fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        let texture = |label, format| texture_desc(label, size, format).create(device);
        Self {
            size,
            history: texture("Denoise radiance history", HALF),
            hits: [
                texture("Denoise radiance hits A", HIT),
                texture("Denoise radiance hits B", HIT),
            ],
            latest: 0,
            primed: false,
        }
    }
}

struct View {
    id: u32,
    used: u64,
    size: [u32; 2],
    targets: Option<Targets>,
}

struct Kernels {
    shared_layout: wgpu::BindGroupLayout,
    temporal_layout: wgpu::BindGroupLayout,
    spatial_layout: wgpu::BindGroupLayout,
    temporal: helio_core::shader::DeferredCompute,
    spatial: helio_core::shader::DeferredCompute,
    params: wgpu::Buffer,
    /// A uniform each spatial iteration (its index), written once.
    iterations: [wgpu::Buffer; SPATIAL_ITERATIONS],
}

impl Kernels {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, signal: &Signal) -> Self {
        let entry =
            |binding, ty| helio_core::bindings::entry(binding, wgpu::ShaderStages::COMPUTE, ty);
        let texture = |binding| {
            entry(
                binding,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            )
        };
        let storage = |binding, format| {
            entry(
                binding,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
            )
        };
        let uniform = |binding| {
            entry(
                binding,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            )
        };
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        // The drawn face (`history::FACE`).
        let face = |binding| {
            helio_core::bindings::texture(
                binding,
                wgpu::ShaderStages::COMPUTE,
                wgpu::TextureSampleType::Uint,
            )
        };
        let shared_layout = layout(
            "Denoise radiance shared",
            &[texture(0), texture(1), texture(2), uniform(3), face(4)],
        );
        let temporal_layout = layout(
            "Denoise radiance temporal",
            &[
                texture(0),
                texture(1),
                texture(2),
                texture(3),
                texture(4),
                texture(5),
                uniform(6),
                storage(7, HALF),
                storage(8, HIT),
            ],
        );
        let spatial_layout = layout(
            "Denoise radiance spatial",
            &[texture(9), texture(10), storage(11, HALF), uniform(13)],
        );
        let module = helio_core::shader::module_with(
            device,
            "Denoise radiance",
            helio_core::include_wgsl!("../shaders/radiance.wgsl"),
            &SNIPPETS,
        );
        let [side, confidence] = signal_constants(signal);
        let lobe = signal.kind == SignalKind::Radiance(RadianceSample::Lobe);
        let constants = [
            side,
            confidence,
            ("DENOISE_LOBE", f64::from(u8::from(lobe))),
        ];
        let pipeline = |name: &str, stage: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(&shared_layout), Some(stage)],
                immediate_size: 0,
            });
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        // All of it is written before it is read.
                        zero_initialize_workgroup_memory: false,
                    },
                    cache: None,
                },
            )
        };
        let buffer = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let iterations = std::array::from_fn(|i| {
            let b = buffer("Denoise radiance iteration", 16);
            helio_core::upload::write_buffer(
                queue,
                &b,
                0,
                bytemuck::cast_slice(&[i as u32, 0, 0, 0]),
            );
            b
        });
        Self {
            temporal: pipeline("temporal", &temporal_layout),
            spatial: pipeline("spatial", &spatial_layout),
            shared_layout,
            temporal_layout,
            spatial_layout,
            params: buffer("Denoise radiance params", PARAMS_BYTES),
            iterations,
        }
    }
}

/// What a test or a tool reads back of one radiance signal's denoiser: the
/// active view's outputs. The pass offers it under [`radiance_probe`].
#[derive(Clone, Default)]
pub struct RadianceProbe(Arc<Mutex<Option<[wgpu::Texture; 2]>>>);

impl RadianceProbe {
    pub fn textures(&self) -> Option<[wgpu::Texture; 2]> {
        self.0.lock().unwrap().clone()
    }
}

/// The handle to the radiance signal `name`'s [`RadianceProbe`]
/// (`graph.offered(radiance_probe(name))`).
pub fn radiance_probe(name: &str) -> Contract<Value<RadianceProbe>> {
    Contract::<Value<RadianceProbe>>::value(
        helio_frame_api::static_name(&format!("{name}_denoise_probe")),
        "helio.denoise.radiance_probe",
    )
}

/// What one signal's pass reads and writes: the signal's inputs, the
/// frame's history, and its outputs.
#[derive(Clone, Copy)]
struct RadiancePorts {
    signal: [Opt<Texture>; 2],
    pixels: Opt<Texture>,
    depth: Opt<Texture>,
    normal: Opt<Texture>,
    face: Opt<Texture>,
    previous_depth: Opt<Texture>,
    previous_normal: Opt<Texture>,
    reprojection: Opt<Buffer>,
    out: [Port<Texture>; 2],
    probe: Port<Value<RadianceProbe>>,
}

impl RadiancePorts {
    fn declare(io: &mut Io, signal: &Signal) -> Self {
        let read = |io: &mut Io, c: Contract<Texture>| io.maybe(c.name, c);
        Self {
            signal: [read(io, signal.input(0)), read(io, signal.input(1))],
            pixels: read(io, history::PIXELS),
            depth: read(io, history::DEPTH),
            normal: read(io, history::NORMAL),
            face: read(io, history::FACE),
            previous_depth: read(io, history::PREVIOUS_DEPTH),
            previous_normal: read(io, history::PREVIOUS_NORMAL),
            reprojection: io.maybe(history::REPROJECTION.name, history::REPROJECTION),
            out: [0, 1].map(|i| {
                let c = signal.output(i);
                io.publish(c.name, c)
            }),
            probe: io.offer("probe", radiance_probe(signal.name)),
        }
    }
}

/// The denoiser's pass for one radiance signal (module docs), its stages
/// under the GPU scopes `Denoise <signal>: temporal` and `...: spatial`.
pub struct RadianceDenoisePass {
    decls: Vec<PortDecl>,
    io: RadiancePorts,
    signal: Signal,
    probe: RadianceProbe,
    settings: DenoiseSettings,
    kernels: Kernels,
    views: Mutex<Vec<View>>,
    active: Option<usize>,
    cache: helio_core::gpu_cache::GpuCache,
}

impl RadianceDenoisePass {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        signal: Signal,
        settings: DenoiseSettings,
    ) -> Self {
        let mut declare = Io::default();
        let io = RadiancePorts::declare(&mut declare, &signal);
        Self {
            decls: declare.into_ports(),
            io,
            probe: RadianceProbe::default(),
            signal,
            settings,
            kernels: Kernels::new(device, queue, &signal),
            views: Mutex::new(Vec::new()),
            active: None,
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }
}

impl RenderPass for RadianceDenoisePass {
    /// As an irradiance signal's: three histories.
    fn settling_frames(&self) -> u32 {
        3 * self.settings.max_history.ceil() as u32
    }

    fn name(&self) -> &'static str {
        "DenoiseRadiance"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn offer(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.io.probe, self.probe.clone());
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::graph::RenderSize) {
        *self.probe.0.lock().unwrap() = None;
        for view in self.views.get_mut().unwrap() {
            view.targets = None;
        }
    }

    /// As an irradiance signal's: every view's textures go with the signal.
    fn on_leave(&mut self, _device: &wgpu::Device) {
        *self.probe.0.lock().unwrap() = None;
        self.views.get_mut().unwrap().clear();
        self.active = None;
        self.cache = helio_core::gpu_cache::GpuCache::new();
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let id = ctx.camera_data.jitter_frame[3].to_bits();
        let size = [ctx.width.max(1), ctx.height.max(1)];
        let views = self.views.get_mut().unwrap();
        // Evict idle views (closed/background editor tabs or inactive signals).
        views.retain(|v| ctx.frame_num.saturating_sub(v.used) <= IDLE_VIEW_FRAMES);
        let index = match views.iter().position(|v| v.id == id) {
            Some(i) => i,
            None => {
                if views.len() >= MAX_VIEWS {
                    let oldest = (0..views.len()).min_by_key(|&i| views[i].used).unwrap();
                    views.swap_remove(oldest);
                }
                views.push(View {
                    id,
                    used: ctx.frame_num,
                    size,
                    targets: None,
                });
                views.len() - 1
            }
        };
        let view = &mut views[index];
        view.size = size;
        if view.targets.as_ref().is_some_and(|t| t.size != size) {
            view.targets = None;
        }
        self.active = Some(index);
        let primed = view.targets.as_ref().is_some_and(|t| t.primed);
        let params = Params::of(ctx, &self.signal, &self.settings, primed);
        ctx.write_buffer(&self.kernels.params, 0, bytemuck::bytes_of(&params));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let (
            Some(signal0),
            Some(signal1),
            Some(pixels),
            Some(depth),
            Some(normal),
            Some(face),
            Some(previous_depth),
            Some(previous_normal),
            Some(reprojection),
        ) = (
            ctx.try_view(self.io.signal[0]),
            ctx.try_view(self.io.signal[1]),
            ctx.try_view(self.io.pixels),
            ctx.try_view(self.io.depth),
            ctx.try_view(self.io.normal),
            ctx.try_view(self.io.face),
            ctx.try_view(self.io.previous_depth),
            ctx.try_view(self.io.previous_normal),
            ctx.try_buffer(self.io.reprojection),
        )
        else {
            // The producer or the history wrote nothing this frame: history
            // is kept.
            return Ok(());
        };
        let mut views = self.views.lock().unwrap();
        let Some(view) = self.active.and_then(|i| views.get_mut(i)) else {
            return Ok(());
        };
        view.used = ctx.frame_num;
        let size = view.size;
        let targets = view
            .targets
            .get_or_insert_with(|| Targets::new(ctx.device, size));
        let k = &self.kernels;
        let (had, has) = (targets.latest, targets.latest ^ 1);
        let pool = ctx.transient_buffers;
        let [temp, ping] = SCRATCH
            .map(|key| pool.acquire_texture(ctx.device, key, texture_desc("Denoise", size, HALF)));
        self.cache.end_frame();
        let device = ctx.device;
        let group = |layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry<'_>]| {
            self.cache.bind_group(
                device,
                &wgpu::BindGroupDescriptor {
                    label: Some("Denoise radiance"),
                    layout,
                    entries,
                },
            )
        };
        let shared = group(
            &k.shared_layout,
            &[
                texture_entry(0, &depth),
                texture_entry(1, &normal),
                texture_entry(2, &pixels),
                buffer_entry(3, &k.params),
                texture_entry(4, &face),
            ],
        );
        let temporal_group = group(
            &k.temporal_layout,
            &[
                texture_entry(0, &signal0),
                texture_entry(1, &signal1),
                texture_entry(2, &targets.history.view),
                texture_entry(3, &targets.hits[had].view),
                texture_entry(4, &previous_depth),
                texture_entry(5, &previous_normal),
                buffer_entry(6, &reprojection),
                texture_entry(7, &temp.view),
                texture_entry(8, &targets.hits[has].view),
            ],
        );
        let step = |i: usize, input: &wgpu::TextureView, output: &wgpu::TextureView| {
            group(
                &k.spatial_layout,
                &[
                    texture_entry(9, input),
                    texture_entry(10, &targets.hits[has].view),
                    texture_entry(11, output),
                    buffer_entry(13, &k.iterations[i]),
                ],
            )
        };
        let spatial_groups = [
            step(0, &temp.view, &ping.view),
            step(1, &ping.view, &targets.history.view),
        ];
        let groups = [targets.size[0].div_ceil(8), targets.size[1].div_ceil(8)];
        let mut cmds = ctx.graphics_cmds();
        for (stage, pipeline, group) in [
            ("temporal", &k.temporal, &temporal_group),
            ("spatial", &k.spatial, &spatial_groups[0]),
            ("spatial", &k.spatial, &spatial_groups[1]),
        ] {
            let scope = crate::stage_scope(self.signal.name, stage);
            ctx.begin_gpu_scope(&mut cmds, scope);
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(scope),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, Some(&shared), &[]);
                pass.set_bind_group(1, Some(group), &[]);
                pass.dispatch_workgroups(groups[0], groups[1], 1);
            }
            ctx.end_gpu_scope(&mut cmds, scope);
        }
        targets.primed = true;
        targets.latest = has;
        let outputs = [targets.history.view.clone(), targets.hits[has].view.clone()];
        let textures = [&targets.history, &targets.hits[has]].map(|t| t.texture.clone());
        // All of it is recorded: the next signal may write over these.
        for key in SCRATCH {
            pool.release_texture(key);
        }
        drop(views);
        for (port, view) in self.io.out.into_iter().zip(&outputs) {
            ctx.publish_view(port, view);
        }
        *self.probe.0.lock().unwrap() = Some(textures);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_that_leaves_keeps_no_view_and_no_probe_texture() {
        let (device, queue) = wgpu::Device::noop(&Default::default());
        let signal = Signal::radiance("test_radiance", helio_frame_api::denoise::TraceBlock::One);
        let mut pass = RadianceDenoisePass::new(&device, &queue, signal, Default::default());
        let targets = Targets::new(&device, [64, 64]);
        let t = targets.history.texture.clone();
        *pass.probe.0.lock().unwrap() = Some([t.clone(), t]);
        pass.views.get_mut().unwrap().push(View {
            id: 0,
            used: 1,
            size: [64, 64],
            targets: Some(targets),
        });
        pass.active = Some(0);
        pass.on_leave(&device);
        // No view: the one the next `prepare` makes has no history to read.
        assert!(pass.views.get_mut().unwrap().is_empty());
        assert!(pass.active.is_none());
        assert!(pass.probe.textures().is_none());
    }
}
