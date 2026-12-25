//! Temporal Super-Resolution (TSR) pass.
//!
//! Temporal upscaling and anti-aliasing. Given the pre-AA HDR frame at
//! internal resolution, jittered by the camera, and its own history at output
//! resolution, it produces a stable, sharp image at display resolution.
//! `shaders/tsr_main.wgsl` documents the algorithm.
//!
//! ## Quality presets
//!
//! [`TsrQuality`] selects the recommended `render_scale`.  Select a preset via
//! [`RendererConfig::with_tsr_quality`] when building the render graph.
//!
//! ## Reactivity API
//!
//! A host holds the pass's [`TsrControl`] (`graph.offered(CONTROL)`):
//! `reset_history` discards the temporal history (camera cuts, level loads,
//! teleports), `set_reactivity` drops a fraction of the history's confidence
//! every frame, `set_tuning` sets the history lengths, filter and sharpening.
//!
//! ## Producer masks
//!
//! Like FSR 2's reactive mask, passes can tell the resolve about their
//! shading: the frame's reactive mask (`helio_frame_api::color::REACTIVE_MASK`:
//! coverage that must not accumulate) is read in the frames a pass wrote it.
//! The G-buffer's motion vectors
//! (`helio_frame_api::gbuffer::VELOCITY`) give each texel's motion, so moving objects reproject with themselves
//! ([`TsrPass::with_motion_vectors`]); without them the camera's motion is
//! used for every texel.
//!
//! ## O(1) guarantee
//!
//! `execute()` records exactly:
//! 1. With motion vectors, one buffer clear and one compute dispatch over
//!    the input texels (TSR reconstruct: where moving objects were last
//!    frame, for disocclusion).
//! 2. One compute dispatch over 8x8 tiles of output pixels (TSR resolve)
//!    into one of two ping-pong histories.
//! 3. One fullscreen draw (RCAS sharpening of that resolve) into
//!    `output_texture`, published as the next link of the scene colour chain
//!    (`tsr_color`).
//!
//! All are constant-time GPU operations regardless of scene complexity.

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Buffer, Contract, Io, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::{color, gbuffer, history};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

#[cfg(test)]
mod camera_sampling_tests;
#[cfg(test)]
mod depth_history_tests;
#[cfg(test)]
mod temporal_quality_tests;

// ── Quality presets ───────────────────────────────────────────────────────────

/// Temporal Super-Resolution quality presets: the internal / display
/// resolution ratio. The resolve is the same for all of them; fewer input
/// samples per output pixel make it integrate proportionally more frames.
///
/// Set `RendererConfig::render_scale` to `preset.render_scale()` for the
/// recommended operating point.
///
/// ## Example
/// ```rust,ignore
/// let quality = TsrQuality::Quality;
/// let config  = RendererConfig::new(1920, 1080, surface_format)
///     .with_render_scale(quality.render_scale())
///     .with_tsr_quality(quality);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TsrQuality {
    /// 0.33× internal resolution: a large display, or a frame rate the GPU
    /// does not reach otherwise. What a move uncovers takes longest to sharpen.
    UltraPerformance,

    /// 0.50× internal resolution.
    Performance,

    /// 0.67× internal resolution: suitable for mid-range GPUs.
    Balanced,

    /// 0.75× internal resolution, matching Karis-style TSR "Quality". **Default.**
    #[default]
    Quality,

    /// 1.0× internal resolution: no upscaling, TSR still runs for temporal AA.
    Native,

    /// 0.50× to 1.0×: the renderer moves the resolution to keep the GPU
    /// within the host's frame budget (`helio::Renderer::set_frame_budget`).
    Dynamic,
}

impl TsrQuality {
    /// Every preset, the fewest pixels first.
    pub const ALL: [Self; 6] = [
        Self::UltraPerformance,
        Self::Performance,
        Self::Balanced,
        Self::Quality,
        Self::Native,
        Self::Dynamic,
    ];

    /// Its value of the `tsr_quality` setting and of the graph node's
    /// `quality`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::UltraPerformance => "ultra_performance",
            Self::Performance => "performance",
            Self::Balanced => "balanced",
            Self::Quality => "quality",
            Self::Native => "native",
            Self::Dynamic => "dynamic",
        }
    }

    /// The preset [`Self::name`] calls `name`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|quality| quality.name() == name)
    }

    /// Recommended `render_scale` (internal / display) for this preset; for
    /// [`Self::Dynamic`], the one it starts at.
    pub fn render_scale(self) -> f32 {
        match self {
            Self::UltraPerformance => helio_settings::upscale::ULTRA_PERFORMANCE,
            Self::Performance => helio_settings::upscale::PERFORMANCE,
            Self::Balanced => helio_settings::upscale::BALANCED,
            Self::Quality => helio_settings::upscale::QUALITY,
            Self::Native => helio_settings::upscale::NATIVE,
            Self::Dynamic => helio_settings::upscale::DYNAMIC_START,
        }
    }
}

// ── Ports and control ────────────────────────────────────────────────────────

/// What TSR reads and writes.
#[derive(Clone, Copy)]
pub struct TsrPorts {
    /// The anti-alias input: the scene colour at the internal resolution.
    color: Port<Texture>,
    /// The next link of the chain, at the output resolution.
    out: Port<Texture>,
    depth: Port<Texture>,
    velocity: Port<Texture>,
    /// Written only in frames whose writers have content (water,
    /// transparency a lighting model leaves to TSR).
    reactive: Port<Texture>,
    reprojection: Port<Buffer>,
    control: Port<Value<TsrControl>>,
}

impl Ports for TsrPorts {
    fn declare(io: &mut Io) -> Self {
        let color = io.read(color::SCENE_COLOR.name, color::SCENE_COLOR);
        io.any_extent();
        let out = io.publish("tsr_color", color::SCENE_COLOR_OUTPUT);
        io.bypass(color, out);
        Self {
            color,
            out,
            depth: io.read("depth", gbuffer::DEPTH),
            velocity: io.optional(gbuffer::VELOCITY.name, gbuffer::VELOCITY),
            reactive: io.optional(color::REACTIVE_MASK.name, color::REACTIVE_MASK),
            reprojection: io.read(history::REPROJECTION.name, history::REPROJECTION),
            control: io.offer("control", CONTROL),
        }
    }
}

/// What a host controls of a running TSR ([`CONTROL`]); the XR eyes of one
/// pass share it.
#[derive(Clone)]
pub struct TsrControl(Arc<ControlState>);

struct ControlState {
    /// History frames still and moving, filter sigma, sharpening.
    tuning: Mutex<[f32; 4]>,
    /// Fraction of history confidence dropped per frame (f32 bits).
    reactivity: AtomicU32,
    /// Counts `reset_history` calls.
    resets: AtomicU32,
}

impl Default for TsrControl {
    fn default() -> Self {
        Self(Arc::new(ControlState {
            tuning: Mutex::new([64.0, 2.0, 0.4, 1.0]),
            reactivity: AtomicU32::new(0f32.to_bits()),
            resets: AtomicU32::new(0),
        }))
    }
}

impl TsrControl {
    /// Discards all temporal history, on the next frame.
    pub fn reset_history(&self) {
        self.0.resets.fetch_add(1, Ordering::Relaxed);
    }

    /// The fraction of history confidence dropped every frame, `0` (full
    /// history, the default) to `1` (the current frame alone).
    pub fn set_reactivity(&self, factor: f32) {
        self.0
            .reactivity
            .store(factor.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    /// History length in frames while still and at speed, the reconstruction
    /// filter's sigma in output pixels, and the sharpening's share.
    pub fn set_tuning(&self, history: f32, moving: f32, sigma: f32, sharpening: f32) {
        let history = history.clamp(2.0, 256.0);
        *self.0.tuning.lock().unwrap() = [
            history,
            moving.clamp(1.0, history),
            sigma.clamp(0.2, 1.0),
            sharpening.clamp(0.0, 1.0),
        ];
    }

    fn tuning(&self) -> [f32; 4] {
        *self.0.tuning.lock().unwrap()
    }

    fn reactivity(&self) -> f32 {
        f32::from_bits(self.0.reactivity.load(Ordering::Relaxed))
    }

    fn resets(&self) -> u32 {
        self.0.resets.load(Ordering::Relaxed)
    }
}

/// The handle to the graph's [`TsrControl`].
pub const CONTROL: Contract<Value<TsrControl>> =
    Contract::<Value<TsrControl>>::value("tsr_control", "helio.tsr.control");

// ── GPU uniform ───────────────────────────────────────────────────────────────

/// `TsrUniform` (tsr_main.wgsl). The reprojection is the frame's
/// (`helio_frame_api::history::REPROJECTION`, bound beside it).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TsrUniform {
    jitter_offset: [f32; 2], // this frame's jitter in input pixels
    reactivity: f32,         // fraction of history confidence dropped per frame
    flags: u32,              // bit 0: reset, bit 1: transparency coverage, bit 2: motion vectors
    previous_jitter_uv: [f32; 2],
    history_frames: f32,
    moving_history_frames: f32,
    filter_sigma: f32,
    sharpening: f32,
    _pad: [f32; 2],
}

/// The snippets `tsr_main.wgsl` is built with.
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 1] = [helio_frame_api::history::SNIPPET];

// ── History ───────────────────────────────────────────────────────────────────

/// Every history target: written as storage by the resolve, so a core
/// storage format (`Rg16Float` is not one).
const HISTORY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// `tsr_color`: the sharpened resolve, scene-linear HDR.
const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// One frame's resolve, read back by the next: accumulated linear HDR colour
/// (alpha: transparency coverage), view depths for disocclusion (dilated and
/// the pixel's own), accumulation state (weight, thin-feature lock, the fine
/// change detector's mean distance and its spread), the learnt deviations
/// (the input's about history, the coarse detector's) with the
/// shading-change reference, and the coarse detector's mean log luminances, which share a target with the depths.
/// `shaders/tsr_main.wgsl` documents each channel. Four targets at 32 bytes a
/// pixel. Half precision depth (0.05 %) is well inside the disocclusion
/// tolerance (0.4 %). The views keep the textures alive; the handles are for
/// tests to seed and read history.
#[cfg_attr(not(test), allow(dead_code))]
struct History {
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_coarse: wgpu::Texture,
    depth_coarse_view: wgpu::TextureView,
    state: wgpu::Texture,
    state_view: wgpu::TextureView,
    noise: wgpu::Texture,
    noise_view: wgpu::TextureView,
}

impl History {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let make = |label| {
            let texture = output_texture(
                device,
                label,
                width,
                height,
                HISTORY_FORMAT,
                wgpu::TextureUsages::STORAGE_BINDING,
            );
            let view = texture.create_view(&Default::default());
            (texture, view)
        };
        let (color, color_view) = make("TSR History");
        let (depth_coarse, depth_coarse_view) = make("TSR History Depth and Coarse Luma");
        let (state, state_view) = make("TSR History State");
        let (noise, noise_view) = make("TSR History Noise");
        Self {
            color,
            color_view,
            depth_coarse,
            depth_coarse_view,
            state,
            state_view,
            noise,
            noise_view,
        }
    }
}

fn output_texture(
    device: &wgpu::Device,
    label: &'static str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    written: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        // Copies: tests seed and read back history and output.
        usage: written
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

// ── Pass ──────────────────────────────────────────────────────────────────────

/// What the resolve and reconstruction bind groups were made for: colour,
/// depth, coverage, motion vectors and the frame's
/// reprojection.
type ResolveKey = (
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::Buffer,
);

/// The reconstruction's buffer for `texels` input texels.
fn nearest_buffer(device: &wgpu::Device, texels: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("TSR Reconstructed Nearest Depth"),
        size: texels.max(1) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Temporal Super-Resolution pass.
///
/// Reads the scene colour and publishes the upsampled, temporally accumulated
/// image as the chain's next link ([`TsrPorts`]).
pub struct TsrPass {
    /// A private second instance used only by the right eye in sequential XR.
    /// It owns independent history textures and camera/jitter tracking; the
    /// normal instance remains the mono and left-eye path.
    xr_right: Option<Box<TsrPass>>,
    active_xr_right: bool,
    xr_mode: bool,
    decls: Vec<PortDecl>,
    io: TsrPorts,
    timing_query: Option<wgpu::QuerySet>,
    // ── Resolve ───────────────────────────────────────────────────────────────
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    /// Per write index: the resolve writing `histories[i]` reads the other.
    bind_groups: [Option<wgpu::BindGroup>; 2],
    bind_group_key: Option<ResolveKey>,
    control: TsrControl,
    /// [`TsrControl`]'s reset count this instance has seen.
    seen_resets: u32,
    /// Read the G-buffer's motion vectors (`helio_frame_api::gbuffer::VELOCITY`) (none when off: the camera's motion).
    motion_vectors: bool,
    /// The uniform's flags as `prepare` set them; `execute` adds bit 2 when
    /// this frame's graph published motion vectors.
    flags: u32,
    uniform_buf: wgpu::Buffer,

    // ── Reconstruction (last frame's nearest depth per input texel) ──────────
    reconstruct_pipeline: wgpu::ComputePipeline,
    reconstruct_bgl: wgpu::BindGroupLayout,
    reconstruct_bind_group: Option<wgpu::BindGroup>,
    /// One word per input texel, at least; grown with the internal size.
    nearest: wgpu::Buffer,

    // ── Sharpening (history → output_texture) ─────────────────────────────────
    sharpen_pipeline: wgpu::RenderPipeline,
    sharpen_bgl: wgpu::BindGroupLayout,
    sharpen_bind_groups: [wgpu::BindGroup; 2],

    // ── Temporal history (ping-pong) ──────────────────────────────────────────
    histories: [History; 2],
    /// The history this frame's resolve writes; it reads the other one.
    write: usize,
    /// This frame's sharpened resolve at display resolution (`tsr_color`).
    pub output_texture: wgpu::Texture,
    pub output_view: wgpu::TextureView,

    // ── Samplers ──────────────────────────────────────────────────────────────
    linear_sampler: wgpu::Sampler,

    // ── Dimensions ────────────────────────────────────────────────────────────
    output_width: u32,
    output_height: u32,

    // ── Reactivity state ──────────────────────────────────────────────────────
    /// `true` until the first frame (or after `reset_history()`).
    first_frame: bool,
    previous_jitter_uv: [f32; 2],
    previous_view_id: Option<u32>,
    quality: TsrQuality,
}

impl TsrPass {
    /// Create a new TSR pass.
    ///
    /// - `internal_*` — pre-AA (geometry) render resolution; the resolve reads
    ///   it from the bound textures, so it may change without a rebuild.
    /// - `output_*`   — display resolution; history/output textures live here.
    /// - `quality`    — the preset this pass was configured for.
    pub fn new(
        device: &wgpu::Device,
        _internal_width: u32,
        _internal_height: u32,
        output_width: u32,
        output_height: u32,
        quality: TsrQuality,
    ) -> Self {
        Self::new_inner(
            device,
            output_width,
            output_height,
            quality,
            TsrControl::default(),
        )
    }

    fn new_inner(
        device: &wgpu::Device,
        output_width: u32,
        output_height: u32,
        quality: TsrQuality,
        control: TsrControl,
    ) -> Self {
        let tsr_shader = helio_core::shader::module_with(
            device,
            "TSR Shader",
            helio_core::include_wgsl!("../shaders/tsr_main.wgsl"),
            &SNIPPETS,
        );

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("TSR Uniform"),
            size: std::mem::size_of::<TsrUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("TSR Linear Sampler"),
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let output_width = output_width.max(1);
        let output_height = output_height.max(1);
        let histories = [
            History::new(device, output_width, output_height),
            History::new(device, output_width, output_height),
        ];
        let output_texture = output_texture(
            device,
            "TSR Output",
            output_width,
            output_height,
            OUTPUT_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let output_view = output_texture.create_view(&Default::default());

        // ── TSR BGL ───────────────────────────────────────────────────────────
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("TSR BGL"),
            entries: &[
                tex_entry(0, wgpu::TextureSampleType::Float { filterable: true }), // current_frame
                tex_entry(1, wgpu::TextureSampleType::Float { filterable: true }), // history_frame
                tex_entry(2, wgpu::TextureSampleType::Depth),                      // depth_tex
                sampler_entry(3, wgpu::SamplerBindingType::Filtering),             // linear_sampler
                camera_storage_entry(5),                                           // cameras
                uniform_entry(6),                                                  // tsr
                tex_entry(7, wgpu::TextureSampleType::Float { filterable: true }), // history_depth_coarse
                tex_entry(8, wgpu::TextureSampleType::Float { filterable: true }), // transparency_reactivity
                tex_entry(9, wgpu::TextureSampleType::Float { filterable: true }), // history_state
                tex_entry(11, wgpu::TextureSampleType::Float { filterable: true }), // history_noise
                tex_entry(14, wgpu::TextureSampleType::Float { filterable: true }), // motion_vectors
                buffer_entry(15, true), // previous_nearest
                storage_entry(16),      // out_color
                storage_entry(17),      // out_depth_coarse
                storage_entry(18),      // out_state
                storage_entry(19),      // out_noise
                uniform_entry(21),      // history (the frame's reprojection)
            ],
        });
        let reconstruct_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("TSR Reconstruct BGL"),
            entries: &[
                tex_entry(2, wgpu::TextureSampleType::Depth), // depth_tex
                uniform_entry(6),                             // tsr
                tex_entry(14, wgpu::TextureSampleType::Float { filterable: true }), // motion_vectors
                buffer_entry(20, false), // reconstructed_nearest
            ],
        });
        let sharpen_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("TSR Sharpen BGL"),
            entries: &[
                tex_entry(10, wgpu::TextureSampleType::Float { filterable: true }),
                // tsr (the sharpening's share), read by the draw.
                wgpu::BindGroupLayoutEntry {
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ..uniform_entry(6)
                },
            ],
        });
        let sharpen_bind_groups = histories
            .each_ref()
            .map(|history| make_sharpen_bg(device, &sharpen_bgl, history, &uniform_buf));

        // ── Pipelines ─────────────────────────────────────────────────────────
        let fullscreen = |label: &'static str,
                          layout: &wgpu::BindGroupLayout,
                          module: &wgpu::ShaderModule,
                          vs: &'static str,
                          fs: &'static str,
                          targets: &[Option<wgpu::ColorTargetState>]| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            helio_core::shader::create_render_pipeline(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module,
                        entry_point: Some(vs),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module,
                        entry_point: Some(fs),
                        compilation_options: Default::default(),
                        targets,
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let target = |format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("TSR Resolve Pipeline"),
                layout: Some(
                    &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("TSR Resolve Pipeline"),
                        bind_group_layouts: &[Some(&bgl)],
                        immediate_size: 0,
                    }),
                ),
                module: &tsr_shader,
                entry_point: Some("cs_main"),
                // Every invocation fills its share of the tile before the barrier;
                // naga would otherwise zero it from a single invocation first.
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            },
        );
        let reconstruct_pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("TSR Reconstruct Pipeline"),
                layout: Some(
                    &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("TSR Reconstruct Pipeline"),
                        bind_group_layouts: &[Some(&reconstruct_bgl)],
                        immediate_size: 0,
                    }),
                ),
                module: &tsr_shader,
                entry_point: Some("cs_reconstruct"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let sharpen_pipeline = fullscreen(
            "TSR Sharpen Pipeline",
            &sharpen_bgl,
            &tsr_shader,
            "vs_main",
            "fs_sharpen",
            &[target(OUTPUT_FORMAT)],
        );
        let (decls, io) = TsrPorts::declared(Vec::new());
        Self {
            xr_right: None,
            active_xr_right: false,
            xr_mode: false,
            decls,
            io,
            timing_query: None,
            pipeline,
            bgl,
            bind_groups: [None, None],
            bind_group_key: None,
            motion_vectors: false,
            flags: 0,
            uniform_buf,
            reconstruct_pipeline,
            reconstruct_bgl,
            reconstruct_bind_group: None,
            nearest: nearest_buffer(device, u64::from(output_width) * u64::from(output_height)),
            sharpen_pipeline,
            sharpen_bgl,
            sharpen_bind_groups,
            histories,
            write: 0,
            output_texture,
            output_view,
            linear_sampler,
            output_width,
            output_height,
            first_frame: true,
            previous_jitter_uv: [0.0; 2],
            previous_view_id: None,
            seen_resets: control.resets(),
            control,
            quality,
        }
    }

    // ── Public reactivity API ─────────────────────────────────────────────────

    /// The pass's control ([`CONTROL`]), for a test or a host that holds the
    /// pass itself.
    pub fn control(&self) -> TsrControl {
        self.control.clone()
    }

    /// Optional GPU timestamps: before the resolve, after it and after the
    /// sharpening draw.
    pub fn enable_timing(&mut self, device: &wgpu::Device) -> bool {
        if !device.features().contains(
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
        ) {
            return false;
        }
        self.timing_query = Some(device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("TSR timings"),
            ty: wgpu::QueryType::Timestamp,
            count: 3,
        }));
        if let Some(right) = &mut self.xr_right {
            right.enable_timing(device);
        }
        true
    }

    pub fn timing_query(&self) -> Option<&wgpu::QuerySet> {
        self.timing_query.as_ref()
    }

    /// Read the G-buffer's motion vectors (`helio_frame_api::gbuffer::VELOCITY`), which a graph's geometry passes write. Off,
    /// every texel moves with the camera.
    pub fn with_motion_vectors(mut self) -> Self {
        self.motion_vectors = true;
        if let Some(right) = &mut self.xr_right {
            right.motion_vectors = true;
        }
        self
    }

    /// The quality preset this pass was constructed with.
    pub fn quality(&self) -> TsrQuality {
        self.quality
    }
}

// ── BGL entry helpers ─────────────────────────────────────────────────────────

// The resolve is a compute shader; sharpening and blit are fragment shaders.
const VISIBILITY: wgpu::ShaderStages =
    wgpu::ShaderStages::COMPUTE.union(wgpu::ShaderStages::FRAGMENT);

fn tex_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: VISIBILITY,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32, ty: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: VISIBILITY,
        ty: wgpu::BindingType::Sampler(ty),
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

// The engine-wide camera buffer (`GpuCameraBuffer`, label "Camera Storage") is a
// storage buffer sized for 2 cameras (mono/stereo), matching every other pass's
// `var<storage, read> cameras: array<CameraUniforms, 2>`. Bindings that reference
// it must use this, not `uniform_entry`.
fn camera_storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn buffer_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: HISTORY_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn make_sharpen_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    history: &History,
    uniform: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("TSR Sharpen BG"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(&history.color_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: uniform.as_entire_binding(),
            },
        ],
    })
}

/// The resolve bind group reading `previous` and writing `next`.
#[allow(clippy::too_many_arguments)]
fn make_resolve_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    previous: &History,
    next: &History,
    color: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    reactive: &wgpu::TextureView,
    motion: &wgpu::TextureView,
    nearest: &wgpu::Buffer,
    sampler: &wgpu::Sampler,
    camera: &wgpu::Buffer,
    uniform: &wgpu::Buffer,
    reprojection: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let view = wgpu::BindingResource::TextureView;
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("TSR BG"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: view(color),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: view(&previous.color_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: view(depth),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: camera.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: view(&previous.depth_coarse_view),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: view(reactive),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: view(&previous.state_view),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: view(&previous.noise_view),
            },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: view(motion),
            },
            wgpu::BindGroupEntry {
                binding: 15,
                resource: nearest.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 16,
                resource: view(&next.color_view),
            },
            wgpu::BindGroupEntry {
                binding: 17,
                resource: view(&next.depth_coarse_view),
            },
            wgpu::BindGroupEntry {
                binding: 18,
                resource: view(&next.state_view),
            },
            wgpu::BindGroupEntry {
                binding: 19,
                resource: view(&next.noise_view),
            },
            wgpu::BindGroupEntry {
                binding: 21,
                resource: reprojection.as_entire_binding(),
            },
        ],
    })
}

/// The reconstruction bind group, writing `nearest`.
fn make_reconstruct_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    depth: &wgpu::TextureView,
    motion: &wgpu::TextureView,
    nearest: &wgpu::Buffer,
    uniform: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let view = wgpu::BindingResource::TextureView;
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("TSR Reconstruct BG"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 2,
                resource: view(depth),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: view(motion),
            },
            wgpu::BindGroupEntry {
                binding: 20,
                resource: nearest.as_entire_binding(),
            },
        ],
    })
}

/// Input texels per reconstruction workgroup (`cs_reconstruct`).
const RECONSTRUCT_GROUP: [u32; 2] = [8, 8];

/// Output pixels per resolve workgroup (`TILE` in tsr_main.wgsl).
const RESOLVE_TILE: [u32; 2] = [8, 8];

/// The resolve over `width` x `height` output pixels, in tiles.
fn dispatch_resolve(
    cmds: &mut helio_core::CommandRecorder<'_>,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    width: u32,
    height: u32,
) {
    let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("TSR Resolve"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(
        width.div_ceil(RESOLVE_TILE[0]),
        height.div_ceil(RESOLVE_TILE[1]),
        1,
    );
}

/// Fullscreen draw of `pipeline` into `targets` (all cleared first).
fn draw_fullscreen(
    cmds: &mut helio_core::CommandRecorder<'_>,
    label: &'static str,
    targets: &[&wgpu::TextureView],
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let attachments: Vec<_> = targets
        .iter()
        .map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })
        })
        .collect();
    let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &attachments,
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

// ── RenderPass impl ───────────────────────────────────────────────────────────

impl RenderPass for TsrPass {
    /// TSR accumulates history at about 4% a frame: three time constants
    /// (about 75 frames) bring a moving view's softer history to its still
    /// sharpness; after 32 frames the editor held a half-converged, blurred
    /// frame.
    fn settling_frames(&self) -> u32 {
        90
    }

    fn set_frame_inputs(&mut self, inputs: &helio_core::RenderFrameInputs<'_>) {
        self.xr_mode = inputs.xr_mode;
    }

    fn name(&self) -> &'static str {
        "TSR"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn offer(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.io.control, self.control.clone());
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        let tsr = if self.active_xr_right {
            self.xr_right.as_deref().expect("right-eye TSR state")
        } else {
            self
        };
        let (texture, view) = (&tsr.output_texture, &tsr.output_view);
        ports.publish_texture(self.io.out, texture, view);
    }

    fn requires_camera_jitter(&self) -> bool {
        true
    }

    /// The picture accumulated so far outlives the graph: a rebuild (another
    /// render scale, a changed setting) goes on from it. The right eye of
    /// sequential XR starts again.
    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        if (self.output_width, self.output_height)
            != (previous.output_width, previous.output_height)
        {
            return false;
        }
        // The bind groups are over these histories and this uniform.
        std::mem::swap(&mut self.histories, &mut previous.histories);
        std::mem::swap(&mut self.uniform_buf, &mut previous.uniform_buf);
        std::mem::swap(
            &mut self.sharpen_bind_groups,
            &mut previous.sharpen_bind_groups,
        );
        self.write = previous.write;
        self.first_frame = previous.first_frame;
        self.previous_jitter_uv = previous.previous_jitter_uv;
        self.previous_view_id = previous.previous_view_id;
        true
    }

    fn on_resize(&mut self, device: &wgpu::Device, size: helio_core::RenderSize) {
        // Histories and the resolve are at the output resolution; the input
        // is read at whatever size the graph renders it.
        let [width, height] = size.output;
        if let Some(right) = &mut self.xr_right {
            right.on_resize(device, size);
        }
        if (self.output_width, self.output_height) == (width.max(1), height.max(1)) {
            return;
        }
        self.output_width = width.max(1);
        self.output_height = height.max(1);

        self.histories = [
            History::new(device, self.output_width, self.output_height),
            History::new(device, self.output_width, self.output_height),
        ];
        self.output_texture = output_texture(
            device,
            "TSR Output",
            self.output_width,
            self.output_height,
            OUTPUT_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        self.output_view = self.output_texture.create_view(&Default::default());
        self.sharpen_bind_groups = self
            .histories
            .each_ref()
            .map(|history| make_sharpen_bg(device, &self.sharpen_bgl, history, &self.uniform_buf));
        // The resolve bind groups reference the replaced histories.
        self.bind_groups = [None, None];
        self.bind_group_key = None;

        // History is stale after resize — prime the next frame.
        self.first_frame = true;
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.active_xr_right = self.xr_mode && ctx.camera_data.jitter_frame[3].to_bits() == 2;
        if self.active_xr_right {
            if self.xr_right.is_none() {
                let mut right = Self::new_inner(
                    ctx.device,
                    self.output_width,
                    self.output_height,
                    self.quality,
                    self.control.clone(),
                );
                right.motion_vectors = self.motion_vectors;
                if self.timing_query.is_some() {
                    right.enable_timing(ctx.device);
                }
                self.xr_right = Some(Box::new(right));
            }
            if let Some(right) = &mut self.xr_right {
                return right.prepare(ctx);
            }
        }
        // The camera is the sample authority. Reconstructing a separate
        // sequence here breaks manual offsets and externally owned frame clocks.
        let ndc = ctx.camera_data.jitter_frame;
        let jitter = [
            ndc[0] * ctx.width as f32 * 0.5,
            ndc[1] * ctx.height as f32 * 0.5,
        ];
        let view_id = ndc[3].to_bits();
        let view_changed = self
            .previous_view_id
            .is_some_and(|previous| previous != view_id);
        let resets = self.control.resets();
        let reset_asked = std::mem::replace(&mut self.seen_resets, resets) != resets;
        let reset = u32::from(self.first_frame || view_changed || reset_asked);
        // Coverage that must not accumulate, where a pass of this frame wrote
        // the reactive mask (passes run in order: its writers are done). A
        // frame without one skips the coverage path; history alpha holds the
        // coverage either way (zero without), so the mask coming and going
        // keeps the history.
        let coverage = ctx.written(self.io.reactive);
        self.first_frame = false;
        let tuning = self.control.tuning();
        let u = TsrUniform {
            jitter_offset: jitter,
            reactivity: self.control.reactivity(),
            flags: reset | (u32::from(coverage) << 1),
            previous_jitter_uv: self.previous_jitter_uv,
            history_frames: tuning[0],
            moving_history_frames: tuning[1],
            filter_sigma: tuning[2],
            sharpening: tuning[3],
            _pad: [0.0; 2],
        };

        ctx.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
        self.flags = u.flags;
        self.previous_jitter_uv = [ndc[0] * 0.5, -ndc[1] * 0.5];
        self.previous_view_id = Some(view_id);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if self.active_xr_right {
            if let Some(right) = &mut self.xr_right {
                return right.execute(ctx);
            }
        }
        // ── 1. Lazy bind groups ────────────────────────────────────────────────
        let pre_aa_view = ctx.view(self.io.color);
        let depth = ctx.view(self.io.depth);
        // An optional input: blank in frames whose writers have no content.
        let reactive_view = ctx.view(self.io.reactive);
        let motion_bound = self.motion_vectors && ctx.written(self.io.velocity);
        let motion_view = ctx.view(self.io.velocity);
        // The frame's reprojection of this view (the spine's history).
        let reprojection = ctx.buffer(self.io.reprojection);
        // Queue writes land before this frame's commands run.
        ctx.write_buffer(
            &self.uniform_buf,
            std::mem::offset_of!(TsrUniform, flags) as u64,
            bytemuck::bytes_of(&(self.flags | (u32::from(motion_bound) << 2))),
        );
        // The reconstruction holds a word per input texel.
        let texels = u64::from(ctx.width) * u64::from(ctx.height);
        if self.nearest.size() < texels * 4 {
            self.nearest = nearest_buffer(ctx.device, texels);
            self.bind_group_key = None;
        }
        let key = (
            pre_aa_view.clone(),
            depth.clone(),
            reactive_view.clone(),
            motion_view.clone(),
            reprojection.clone(),
        );
        if self.bind_group_key.as_ref() != Some(&key) {
            self.bind_groups = [1, 0].map(|read| {
                Some(make_resolve_bg(
                    ctx.device,
                    &self.bgl,
                    &self.histories[read],
                    &self.histories[read ^ 1],
                    &pre_aa_view,
                    &depth,
                    &reactive_view,
                    &motion_view,
                    &self.nearest,
                    &self.linear_sampler,
                    ctx.camera,
                    &self.uniform_buf,
                    &reprojection,
                ))
            });
            self.reconstruct_bind_group = Some(make_reconstruct_bg(
                ctx.device,
                &self.reconstruct_bgl,
                &depth,
                &motion_view,
                &self.nearest,
                &self.uniform_buf,
            ));
            self.bind_group_key = Some(key);
        }
        let write = self.write;
        // The next frame reads what this one writes.
        self.write ^= 1;

        let mut cmds = ctx.graphics_cmds();
        if let Some(query) = &self.timing_query {
            cmds.write_timestamp(query, 0);
        }

        // ── 2. Reconstruct where moving objects were ──────────────────────────
        if motion_bound {
            ctx.begin_gpu_scope(&mut cmds, "TSR: reconstruct");
            cmds.clear_buffer(&self.nearest, 0, Some(texels * 4));
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("TSR Reconstruct"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.reconstruct_pipeline);
                pass.set_bind_group(0, self.reconstruct_bind_group.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(
                    ctx.width.div_ceil(RECONSTRUCT_GROUP[0]),
                    ctx.height.div_ceil(RECONSTRUCT_GROUP[1]),
                    1,
                );
            }
            ctx.end_gpu_scope(&mut cmds, "TSR: reconstruct");
        }

        // ── 3. Resolve → histories[write] ─────────────────────────────────────
        ctx.begin_gpu_scope(&mut cmds, "TSR: resolve");
        dispatch_resolve(
            &mut cmds,
            &self.pipeline,
            self.bind_groups[write].as_ref().unwrap(),
            self.output_width,
            self.output_height,
        );
        ctx.end_gpu_scope(&mut cmds, "TSR: resolve");
        if let Some(query) = &self.timing_query {
            cmds.write_timestamp(query, 1);
        }

        // ── 4. Sharpen → output_view (tsr_color) ──────────────────────────────
        ctx.begin_gpu_scope(&mut cmds, "TSR: sharpen");
        draw_fullscreen(
            &mut cmds,
            "TSR Sharpen",
            &[&self.output_view],
            &self.sharpen_pipeline,
            &self.sharpen_bind_groups[write],
        );
        ctx.end_gpu_scope(&mut cmds, "TSR: sharpen");
        if let Some(query) = &self.timing_query {
            cmds.write_timestamp(query, 2);
        }

        Ok(())
    }
}
