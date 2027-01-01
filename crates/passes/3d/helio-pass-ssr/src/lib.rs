//! Hybrid screen-space reflections.
//!
//! A single compute dispatch with two execution paths:
//!
//! **Default path** (no RT): Deterministic Hi-Z ray march against the `hiz_nearest`
//! pyramid. One mirror ray per pixel, stable frame to frame. This is the
//! original SSR behaviour.
//!
//! **RT path** (EXPERIMENTAL_RAY_QUERY available): The Hi-Z march is augmented
//! with hardware ray queries from the TLAS. When the Hi-Z march finds no hit or
//! returns low confidence, a ray query is issued against the scene TLAS. The two
//! results are blended by confidence.
//!
//! Writes Rgba16Float at half internal resolution: RGB = colour, A = hit
//! confidence. The composite pass reconstructs it onto the full-resolution
//! lighting target. This keeps the expensive RT query budget proportional to
//! reflection detail rather than display pixels.

pub mod feature;
pub use feature::{SsrFeature, SsrSettings};

mod compose;
pub use compose::{SsrCompositePass, SsrCompositePorts};

use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::gpu_cache::GpuCache;
use helio_core::graph::Demands;
use helio_core::shader::ShaderSnippet;
use helio_core::render_environment::{RenderEnvironment, ENVIRONMENT};
use helio_core::{PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::{color, depth, gbuffer, history, lighting};

/// The marker and source of what both traces read at a hit.
pub const RADIANCE_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!("//!use ssr_radiance", "../shaders/ssr_radiance.wgsl");

/// What the trace reads of the frame, and the indirect-specular layer it
/// adds to the frame's list.
#[derive(Clone, Copy)]
pub struct SsrPorts {
    normal: Port<Texture>,
    orm: Port<Texture>,
    depth: Port<Texture>,
    color: Port<Texture>,
    /// The view's last lit frame and where each pixel was in it: what a trace
    /// before the lighting reads at a hit.
    previous_lit: Opt<Texture>,
    history_pixels: Opt<Texture>,
    hiz_nearest: Port<Texture>,
    environment: Port<Value<RenderEnvironment>>,
    /// Per-instance thin-sheet transmission of the TLAS; without it every
    /// hit is opaque.
    transmission: Opt<Buffer>,
    layer: Port<Texture>,
}

impl Ports for SsrPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            normal: io.read("gbuffer_normal", gbuffer::NORMAL),
            orm: io.read("gbuffer_orm", gbuffer::ORM),
            depth: io.read("depth", gbuffer::DEPTH),
            color: io.read("pre_aa", color::SCENE_COLOR),
            previous_lit: io.maybe("history_previous_lit", history::PREVIOUS_LIT),
            history_pixels: io.maybe("history_pixels", history::PIXELS),
            hiz_nearest: io.read("hiz_nearest", depth::HIZ_NEAREST),
            environment: io.host("render_environment", ENVIRONMENT),
            transmission: io.maybe("ray_transmission", helio_frame_api::rays::RAY_TRANSMISSION),
            layer: io.entry("indirect_specular", lighting::INDIRECT_SPECULAR_LAYERS),
        }
    }
}

/// The trace's half-resolution image.
fn trace_target(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("SSR layer"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default())
}

/// The colour a trace reads at a hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Radiance {
    /// This frame's, lit: a trace that runs after the lighting.
    Current,
    /// The view's last lit frame: a trace the lighting composites, which runs
    /// before this frame has a lit colour.
    LastFrame,
}

pub struct SsrPass {
    decls: Vec<PortDecl>,
    io: SsrPorts,
    // Default (Hi-Z only) pipeline
    default_pipeline: wgpu::ComputePipeline,
    // RT pipeline (Hi-Z + ray query)
    rt_pipeline: Option<wgpu::ComputePipeline>,

    bgl_1: wgpu::BindGroupLayout,
    // Optional BGL2 for RT resources (TLAS, ray transmission)
    bgl_2: Option<wgpu::BindGroupLayout>,

    bg_0: wgpu::BindGroup,
    /// BG1 by what it binds: the history's textures trade places each frame.
    groups: GpuCache,
    /// One texel of zero: what is bound while no history is published.
    no_history: wgpu::TextureView,
    bg_2: Option<wgpu::BindGroup>,
    bg_2_key: Option<(std::sync::Arc<wgpu::Tlas>, wgpu::Buffer)>,

    linear_sampler: wgpu::Sampler,
    /// Bound while nothing publishes transmission: its zero header disables
    /// it.
    transmission_fallback: wgpu::Buffer,
    use_rt: bool,

    width: u32,
    height: u32,
    /// The layer the trace writes.
    target: wgpu::TextureView,
}

impl SsrPass {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera_buf: &wgpu::Buffer,
        width: u32,
        height: u32,
    ) -> Self {
        let use_rt = device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        Self::new_with_ray_queries(
            device,
            queue,
            camera_buf,
            width,
            height,
            use_rt,
            Radiance::Current,
        )
    }

    pub fn new_with_ray_queries(
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        camera_buf: &wgpu::Buffer,
        width: u32,
        height: u32,
        hardware_ray_queries: bool,
        radiance: Radiance,
    ) -> Self {
        let constants = [(
            "FROM_HISTORY",
            f64::from(u8::from(radiance == Radiance::LastFrame)),
        )];
        let (decls, io) = SsrPorts::declared(Vec::new());
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("SSR Linear Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let use_rt = hardware_ray_queries
            && device
                .features()
                .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);

        // Zero-initialized header disables transmission when metadata is absent.
        let transmission_fallback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SSR absent transmission"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let shader = helio_core::shader::module_with(
            device,
            "SSR Trace Shader",
            helio_core::include_wgsl!("../shaders/ssr_trace.wgsl"),
            &[
                helio_pass_hiz::HIZ_SNIPPET,
                history::SNIPPET,
                RADIANCE_SNIPPET,
            ],
        );

        let bgl_0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SSR BGL0"),
            entries: &[buffer_uniform_entry(0)],
        });

        // Binds `hiz_nearest`, not `hiz`: the shared pyramid is farthest-reduced
        // for occlusion culling, and a ray march needs nearest depth. Both are
        // built by HiZBuildPass. See the header comment in ssr_trace.wgsl.
        let bgl_1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SSR BGL1"),
            entries: &[
                texture_uint_entry(0),
                texture_float_entry(1),
                texture_depth_entry(2),
                texture_float_entry(3),
                texture_unfiltered_entry(4), // hiz_nearest (R32Float, not filterable)
                sampler_entry(5),
                storage_entry(6),
                texture_float_entry(7), // previous_lit
                texture_float_entry(8), // history_pixels
            ],
        });

        // Optional BGL2: TLAS and ray transmission (for RT path)
        let bgl_2 = use_rt.then(|| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("SSR BGL2 (RT)"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::AccelerationStructure {
                            vertex_return: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            })
        });

        // ── Default pipeline (Hi-Z only) ────────────────────────────────
        let default_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("SSR PL"),
            bind_group_layouts: &[Some(&bgl_0), Some(&bgl_1)],
            immediate_size: 0,
        });

        let default_pipeline = helio_core::shader::create_compute_pipeline(
            &device,
            wgpu::ComputePipelineDescriptor {
                label: Some("SSR Trace Pipeline"),
                layout: Some(&default_pl),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                cache: None,
            },
        );

        // ── RT pipeline (Hi-Z + ray query) ──────────────────────────────
        let rt_pipeline = use_rt.then(|| {
            // The shared resolver hoists ray-query directives ahead of the
            // prelude, keeping RT and raster G-buffer conventions identical.
            let rt_shader = helio_core::shader::module_with(
                device,
                "SSR RT Trace Shader",
                helio_core::include_wgsl!("../shaders/ssr_trace_rt.wgsl"),
                &[
                    helio_pass_hiz::HIZ_SNIPPET,
                    helio_frame_api::rays::RAY_TRANSMISSION_SNIPPET,
                    history::SNIPPET,
                    RADIANCE_SNIPPET,
                ],
            );

            let rt_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("SSR RT PL"),
                bind_group_layouts: &[Some(&bgl_0), Some(&bgl_1), Some(bgl_2.as_ref().unwrap())],
                immediate_size: 0,
            });
            helio_core::shader::create_compute_pipeline(
                &device,
                wgpu::ComputePipelineDescriptor {
                    label: Some("SSR Hybrid Trace Pipeline"),
                    layout: Some(&rt_pl),
                    module: &rt_shader,
                    entry_point: Some("cs_rt"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                    cache: None,
                },
            )
        });

        let bg_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SSR BG0"),
            layout: &bgl_0,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buf.as_entire_binding(),
            }],
        });

        Self {
            decls,
            io,
            default_pipeline,
            rt_pipeline,
            bgl_1,
            bgl_2,
            bg_0,
            groups: GpuCache::new(),
            no_history: device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("SSR no history"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: history::PREVIOUS_LIT_FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default()),
            bg_2: None,
            bg_2_key: None,
            linear_sampler,
            transmission_fallback,
            use_rt,
            width: width.div_ceil(2),
            height: height.div_ceil(2),
            target: trace_target(device, width.div_ceil(2), height.div_ceil(2)),
        }
    }
}

impl RenderPass for SsrPass {
    /// The trace marches the min-depth pyramid every frame.
    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, demands: &mut Demands<'_>) {
        demands.demand(self.io.hiz_nearest);
    }

    fn name(&self) -> &'static str {
        "SsrPass"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn on_resize(&mut self, device: &wgpu::Device, size: helio_core::RenderSize) {
        let [width, height] = size.internal;
        self.width = width.div_ceil(2);
        self.height = height.div_ceil(2);
        self.target = trace_target(device, self.width, self.height);
        self.groups.clear();
        self.bg_2 = None;
        self.bg_2_key = None;
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let normal_view = ctx.view(self.io.normal);
        let orm_view = ctx.view(self.io.orm);
        let depth_view = ctx.view(self.io.depth);
        let pre_aa_view = ctx.view(self.io.color);
        let hiz_nearest_view = ctx.view(self.io.hiz_nearest);
        let ssr_trace = self.target.clone();
        ctx.publish_view(self.io.layer, &ssr_trace);

        // ── BG1: always bound ───────────────────────────────────────────
        let previous_lit = ctx
            .try_view(self.io.previous_lit)
            .unwrap_or_else(|| self.no_history.clone());
        let history_pixels = ctx
            .try_view(self.io.history_pixels)
            .unwrap_or_else(|| self.no_history.clone());
        self.groups.end_frame();
        let bg_1 = self.groups.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("SSR BG1"),
                layout: &self.bgl_1,
                entries: &[
                    texture_view_entry(0, &normal_view),
                    texture_view_entry(1, &orm_view),
                    texture_view_entry(2, &depth_view),
                    texture_view_entry(3, &pre_aa_view),
                    texture_view_entry(4, &hiz_nearest_view),
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    texture_view_entry(6, &ssr_trace),
                    texture_view_entry(7, &previous_lit),
                    texture_view_entry(8, &history_pixels),
                ],
            },
        );

        // ── Decide between default and RT path ──────────────────────────
        if self.use_rt {
            let tlas = ctx.value(self.io.environment).tlas.clone();

            if let Some(tlas_binding) = tlas {
                let transmission = ctx
                    .try_buffer(self.io.transmission)
                    .unwrap_or_else(|| self.transmission_fallback.clone());
                let rt_key = (tlas_binding.clone(), transmission.clone());

                if self.bg_2_key.as_ref() != Some(&rt_key) {
                    self.bg_2 = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("SSR BG2 (RT)"),
                        layout: self.bgl_2.as_ref().unwrap(),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: tlas_binding.as_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: transmission.as_entire_binding(),
                            },
                        ],
                    }));
                    self.bg_2_key = Some(rt_key);
                }

                // RT path
                let mut cmds = ctx.graphics_cmds();
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("SSR Hybrid Trace"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(self.rt_pipeline.as_ref().unwrap());
                pass.set_bind_group(0, &self.bg_0, &[]);
                pass.set_bind_group(1, &bg_1, &[]);
                pass.set_bind_group(2, self.bg_2.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);

                return Ok(());
            }
        }

        // ── Default: Hi-Z only ──────────────────────────────────────────
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("SSR Trace"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.default_pipeline);
        pass.set_bind_group(0, &self.bg_0, &[]);
        pass.set_bind_group(1, &bg_1, &[]);
        pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);

        Ok(())
    }
}

fn buffer_uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_float_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn texture_depth_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn texture_uint_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn texture_unfiltered_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn texture_view_entry<'a>(binding: u32, view: &'a wgpu::TextureView) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}
