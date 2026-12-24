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
//! **Cost** (internal pixels `P`): temporal 9 samples and up to 8 history
//! taps a pixel; spatial 2 x 9 taps where the lobe is wider than a pixel. An
//! 8x8 workgroup of the temporal stage loads its samples, their guides and
//! the density of the lobes they were drawn from once into workgroup memory
//! (100 loads where its pixels read 576). The spatial stage loads its own:
//! shared, it took 60 to 80% longer (docs/architecture/rendering.md, "What a
//! workgroup shares").
//! Memory: three `Rgba16Float` pairs (history, temporal result, the spatial
//! stage's ping), 48 bytes a pixel a view. Nothing scales with the scene.

use std::sync::Mutex;

use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::denoise::{self, RadianceSample, Signal, SignalKind};
use helio_frame_api::history;

use crate::{
    buffer_entry, signal_constants, texture_entry, DenoiseSettings, Params, HALF, IDLE_VIEW_FRAMES,
    PARAMS_BYTES,
};

/// The snippets `radiance.wgsl` is built with.
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 7] = [
    history::SNIPPET,
    history::SURFACE_STOPS_SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::BSDF_SNIPPET,
    denoise::IRRADIANCE_SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
    crate::HALF_SNIPPET,
];

/// Views kept history for at once.
const MAX_VIEWS: usize = 8;
const SPATIAL_ITERATIONS: usize = 2;

/// One view's textures, each a pair (radiance and length, hit distance).
struct Targets {
    size: [u32; 2],
    /// The signal's outputs, and the next frame's history.
    history: [wgpu::TextureView; 2],
    temp: [wgpu::TextureView; 2],
    ping: [wgpu::TextureView; 2],
    primed: bool,
    textures: [wgpu::Texture; 2],
}

impl Targets {
    fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        let make = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HALF,
                // Copies: tests read the output back.
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let pair = |labels: [&str; 2]| labels.map(|l| make(l).create_view(&Default::default()));
        let textures = [
            make("Denoise radiance history A"),
            make("Denoise radiance history B"),
        ];
        Self {
            size,
            history: [0, 1].map(|i| textures[i].create_view(&Default::default())),
            temp: pair(["Denoise radiance temporal A", "Denoise radiance temporal B"]),
            ping: pair(["Denoise radiance ping A", "Denoise radiance ping B"]),
            primed: false,
            textures,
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
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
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
        let storage = |binding| {
            entry(
                binding,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: HALF,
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
        let face = |binding| wgpu::BindGroupLayoutEntry {
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            ..texture(binding)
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
                storage(7),
                storage(8),
            ],
        );
        let spatial_layout = layout(
            "Denoise radiance spatial",
            &[
                texture(9),
                texture(10),
                storage(11),
                storage(12),
                uniform(13),
            ],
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

/// The denoiser's pass for one radiance signal (module docs), its stages
/// under the GPU scopes `Denoise reflections: temporal` and `...: spatial`.
pub struct RadianceDenoisePass {
    signal: Signal,
    settings: DenoiseSettings,
    kernels: Kernels,
    views: Mutex<Vec<View>>,
    active: Option<usize>,
    cache: helio_core::gpu_cache::GpuCache,
    /// This frame filtered the signal (its inputs were there).
    ran: bool,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl RadianceDenoisePass {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        signal: Signal,
        settings: DenoiseSettings,
    ) -> Self {
        let mut reads = signal.inputs.to_vec();
        reads.extend([
            history::PIXELS,
            history::DEPTH,
            history::NORMAL,
            history::FACE,
            history::PREVIOUS_DEPTH,
            history::PREVIOUS_NORMAL,
            history::REPROJECTION,
        ]);
        Self {
            signal,
            settings,
            kernels: Kernels::new(device, queue, &signal),
            views: Mutex::new(Vec::new()),
            active: None,
            cache: helio_core::gpu_cache::GpuCache::new(),
            ran: false,
            reads: helio_frame_api::static_names(&reads),
            writes: helio_frame_api::static_names(&signal.outputs),
        }
    }

    /// The signal this pass filters.
    pub fn signal(&self) -> &Signal {
        &self.signal
    }

    /// The active view's outputs (for tests and tools that read them back).
    pub fn textures(&self) -> Option<[wgpu::Texture; 2]> {
        let views = self.views.lock().unwrap();
        Some(views.get(self.active?)?.targets.as_ref()?.textures.clone())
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

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::graph::RenderSize) {
        for view in self.views.get_mut().unwrap() {
            view.targets = None;
        }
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
        self.ran = false;
        let view = |name| {
            ctx.registry
                .texture_view(helio_core::ResourceKey::new(name))
        };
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
            view(self.signal.inputs[0]),
            view(self.signal.inputs[1]),
            view(history::PIXELS),
            view(history::DEPTH),
            view(history::NORMAL),
            view(history::FACE),
            view(history::PREVIOUS_DEPTH),
            view(history::PREVIOUS_NORMAL),
            ctx.registry.buffer_binding(history::REPROJECTION),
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
                texture_entry(0, depth),
                texture_entry(1, normal),
                texture_entry(2, pixels),
                buffer_entry(3, &k.params),
                texture_entry(4, face),
            ],
        );
        let temporal_group = group(
            &k.temporal_layout,
            &[
                texture_entry(0, signal0),
                texture_entry(1, signal1),
                texture_entry(2, &targets.history[0]),
                texture_entry(3, &targets.history[1]),
                texture_entry(4, previous_depth),
                texture_entry(5, previous_normal),
                buffer_entry(6, reprojection),
                texture_entry(7, &targets.temp[0]),
                texture_entry(8, &targets.temp[1]),
            ],
        );
        let step = |i: usize, input: &[wgpu::TextureView; 2], output: &[wgpu::TextureView; 2]| {
            group(
                &k.spatial_layout,
                &[
                    texture_entry(9, &input[0]),
                    texture_entry(10, &input[1]),
                    texture_entry(11, &output[0]),
                    texture_entry(12, &output[1]),
                    buffer_entry(13, &k.iterations[i]),
                ],
            )
        };
        let spatial_groups = [
            step(0, &targets.temp, &targets.ping),
            step(1, &targets.ping, &targets.history),
        ];
        let groups = [targets.size[0].div_ceil(8), targets.size[1].div_ceil(8)];
        let mut cmds = ctx.graphics_cmds();
        for (scope, pipeline, group) in [
            (
                "Denoise reflections: temporal",
                &k.temporal,
                &temporal_group,
            ),
            (
                "Denoise reflections: spatial",
                &k.spatial,
                &spatial_groups[0],
            ),
            (
                "Denoise reflections: spatial",
                &k.spatial,
                &spatial_groups[1],
            ),
        ] {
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
        drop(views);
        self.ran = true;
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        if !self.ran {
            return;
        }
        let views = self.views.lock().unwrap();
        let Some(targets) = self
            .active
            .and_then(|i| views.get(i))
            .and_then(|v| v.targets.as_ref())
        else {
            return;
        };
        for (name, texture) in self.signal.outputs.iter().zip(&targets.history) {
            frame.write_texture_binding(*name, texture, "DenoiseRadiance");
        }
    }
}
