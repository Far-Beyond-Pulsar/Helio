//! The reference path tracer: the image every lighting technique is judged
//! against (`docs/architecture/rendering.md`, section 4, "Direct light
//! samples and the reference").
//!
//! A consumer of the frame's ray streams (`helio_frame_api::rays::stream`)
//! and light samples (`rays::light_samples`) that knows no kind: whatever
//! kinds registered a tracer are its geometry, whatever kinds registered a
//! light sampler are its lights, and every surface is lit through the
//! frame's BSDF (`gbuffer::BSDF_SNIPPET`), the one the lighting models use.
//!
//! **A frame** (`reference.wgsl`) traces one path for each pixel of a window
//! of the image ([`ReferenceSettings::paths_per_frame`]; the window moves
//! on each frame, so a pixel gets a sample every `pixels / paths` frames),
//! as unrolled stages of the graph ([`ReferenceSettings::max_depth`]):
//!
//! 1. [`ReferenceBegin`]: camera rays from the eye, jittered within their
//!    pixel, as one run of the depth-0 stream (`Stream::with_run`: every ray
//!    shares the eye's origin, so a tracer that places an origin in its own
//!    structure does it once).
//! 2. At each depth: the kinds' tracers (`stream::trace`: nearest hits and
//!    their `Full` surfaces); [`ReferenceStage`] `Shade` (emission, or the
//!    sky on a miss; a light query a hit; the BSDF's sample for the next ray,
//!    Russian roulette from [`ReferenceSettings::roulette_depth`], live
//!    paths compacted into the next depth's stream); the frame's light
//!    choice and the kinds' evaluation of it (`light_samples::sample`);
//!    `Shadow` (the sample weighted by the BSDF and by the power heuristic
//!    against the BSDF's density of its direction, a shadow ray toward it);
//!    the tracers again (occlusion); `Resolve` (what got through). Past the
//!    camera's depth, before `Shade`, `Ask` asks the samplers the density
//!    their light technique gave each hit's direction at the point its ray
//!    left (`light_samples::pdf`), which weighs the emission `Shade` adds: a
//!    light both techniques find (an emitter, a shaped light, a sun's disc;
//!    the streams meet lights, `Stream::meeting_lights`) is counted once.
//!    Its streams cross media (`Stream::through_media`): a hit may be a point
//!    in a medium, which scatters by its phase function where a surface does
//!    by its BSDF, and a medium stops a shadow ray by its density (so the
//!    light samples hold none of the media's published shadow,
//!    `LightBatch::through_media`).
//! 3. [`ReferenceAccumulate`]: each path's radiance into its pixel's 32-bit
//!    float sum and count. No cache, no denoiser, no clamp.
//! 4. [`ReferenceDisplay`] (a node of its own, after anti-aliasing): the mean
//!    over the resolved scene colour, where the host chose the reference's
//!    debug view ([`REFERENCE_VIEW`], [`REFERENCE_DIFFUSE_VIEW`]).
//!
//! The sum restarts when the camera (`camera_generation`), the frame's
//! origin, the image or what
//! the scene's buffers hold changes (`SceneBufferProjection::content_signature`).
//! A frame a tracer answered short of (`stream::Answers`: a kind's
//! geometry it could not trace yet, a terrain's kernels still compiling, a
//! hit's material program not ready) is traced but not summed. Its streams
//! and batches are exact (`rays::exact`): a kind shades no hit with a
//! stand-in for its material.
//!
//! **From a host's points.** Built with [`ReferenceSettings::starts`], its
//! paths leave points a host gives ([`ReferenceHandle::trace_starts`])
//! instead of the eye: a lightmap's texels, a reflection capture's
//! directions. The image is then a row of sums a start, over the same kinds,
//! lights and surfaces as every other view of the scene, and neither the camera
//! nor a change of the scene restarts it: the host says when it has enough.
//!
//! **Only while shown.** The node's passes, and the passes it brings in
//! through its contracts (each kind's tracer passes for its streams, the
//! samplers' passes for its batches), are under one member gate
//! (`RenderGraph::set_member_gate`): open while one of its views is shown,
//! closed otherwise, when none of them is scheduled and its buffers are
//! freed (`on_leave`).
//!
//! **Why here.** A Helio pass crate (the feature layer): it needs only frame
//! contracts (streams, light samples, the surface and its BSDF, the sky, the
//! scene colour), so it can live below every plugin, and every host that
//! builds Helio's presets has it.

use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4, Vec3, Vec4};
use helio_core::graph::ports::{
    Buffer, Contract, Io, Layout, Opt, Port, PortDecl, Ports, Texture, Value,
};
use helio_core::render_environment::{RenderEnvironment, ENVIRONMENT};
use helio_core::shader::DeferredCompute;
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_feature_api::{
    BuildEnv, Feature, FeatureRegistrar, NodeBuild, NodeDescriptor, ParamDesc,
};
use helio_frame_api::color::SCENE_COLOR;
use helio_frame_api::lighting::sky::{
    sky_radiance_sampler, SKY_FRAME, SKY_FRAME_BYTES, SKY_RADIANCE, SKY_RADIANCE_SNIPPET,
    SKY_SNIPPET,
};
use helio_frame_api::rays::exact;
use helio_frame_api::rays::light_samples::{
    self, LightBatch, LightBatchBuffers, LightBatchPorts, LightPdfBatch, LightPdfBatchBuffers,
    LightPdfBatchPorts, LightPdfQuery,
};
use helio_frame_api::rays::stream::{
    self, RayClass, Stream, StreamBuffers, StreamPorts, SurfaceDetail,
};
use helio_frame_api::{FrameNode, Slot};
use helio_settings::{number, Group, Resolved};

mod stages;
use stages::{DisplayPorts, ReferenceSnapshot};
pub use stages::{
    ReferenceAccumulate, ReferenceDisplay, ReferenceHandle, ReferenceImage, ReferenceStage, Step,
    REFERENCE_HANDLE,
};

/// The debug view of the reference's image.
pub const REFERENCE_VIEW: u32 = 62;
/// The debug view of its indirect diffuse: the light that reached the
/// camera's hit by a first bounce off a diffuse lobe, each first bounce
/// weighted by the diffuse lobe's share of the BSDF in its direction (what a
/// real-time indirect diffuse, the deferred lighting's own debug view 23,
/// holds: irradiance times the diffuse lobe's reflectance). A light the
/// frame's samplers draw that the first bounce meets is the camera's hit's
/// direct light, and not in it.
pub const REFERENCE_DIFFUSE_VIEW: u32 = 63;

/// The most stages a graph unrolls.
pub const MAX_DEPTH: u32 = 12;

/// The reference's settings (a renderer config's `features`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReferenceSettings {
    /// The image's size against the frame's internal resolution (0.1..1).
    pub resolution_scale: f32,
    /// Paths a frame (its rays budget: about three rays a path a depth).
    pub paths_per_frame: u32,
    /// Surfaces a path meets at most (1: direct light only).
    pub max_depth: u32,
    /// The depth from which Russian roulette ends paths by their throughput.
    pub roulette_depth: u32,
    /// Whether a path takes a light sample at each surface (weighed with the
    /// emission its BSDF rays meet by multiple importance sampling); false:
    /// BSDF sampling alone, every emission at weight 1 (pbrt-v4's
    /// `simplepath` with `samplelights` off): the image the two techniques
    /// together must equal (`emitter_mis_box`).
    pub light_samples: bool,
    /// Whether BSDF rays hitting sampled lights contribute (with multiple
    /// importance sampling when `light_samples` is also true; false: light
    /// sampling alone, suppressing BSDF-hit emission on lights samplers own).
    pub bsdf_samples: bool,
    /// Its paths leave a host's points ([`ReferenceHandle::trace_starts`]),
    /// never the eye: for a renderer made to bake.
    pub starts: bool,
}

/// A point paths leave in place of the eye ([`PathStarts`]), 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PathStart {
    /// Metres from [`PathStarts::origin`].
    pub position: [f32; 3],
    /// [`Self::SURFACE`], or the tangent of the half-angle about `direction`
    /// the paths spread over.
    pub cone: f32,
    /// The surface's unit normal, or the unit direction looked in.
    pub direction: [f32; 3],
    pub _pad: f32,
}

impl PathStart {
    /// [`Self::cone`] of a diffuse surface's point.
    pub const SURFACE: f32 = -1.0;

    /// A point of a diffuse surface facing `normal`: the mean of its paths is
    /// the light that arrives there less what the lights shine on it directly
    /// (its irradiance over pi), and [`ReferenceImage::diffuse`] that less the
    /// emitting surfaces a light sampler draws.
    pub fn surface(position: [f32; 3], normal: [f32; 3]) -> Self {
        Self {
            position,
            cone: Self::SURFACE,
            direction: normal,
            _pad: 0.0,
        }
    }

    /// A look from `position` along `direction`, `spread` (a tangent) to each
    /// side: the mean of its paths is the radiance from there, the lights' own
    /// shapes left out.
    pub fn look(position: [f32; 3], direction: [f32; 3], spread: f32) -> Self {
        Self {
            position,
            cone: spread.max(0.0),
            direction,
            _pad: 0.0,
        }
    }
}

/// What a host has traced in place of the camera's image
/// ([`ReferenceHandle::trace_starts`]).
#[derive(Clone, Debug)]
pub struct PathStarts {
    /// The world point the starts' positions are measured from.
    pub origin: DVec3,
    pub rows: Arc<[PathStart]>,
    /// The most paths a frame (at most one a start and
    /// [`ReferenceSettings::paths_per_frame`]): what keeps a frame short on a
    /// GPU something else draws with.
    pub paths_per_frame: u32,
    /// Only what never moves: no caster and no light that may.
    pub fixed_only: bool,
}

impl Default for ReferenceSettings {
    fn default() -> Self {
        Self {
            resolution_scale: 1.0,
            paths_per_frame: 1 << 19,
            max_depth: 6,
            roulette_depth: 3,
            light_samples: true,
            bsdf_samples: true,
            starts: false,
        }
    }
}

/// The reference's host settings.
pub static REFERENCE: Group = Group {
    key: "reference",
    title: "Reference Path Tracer",
    description: "The brute-force path tracer shown by the reference debug views: no cache, no \
                  denoiser, accumulated while the camera and the scene hold still",
    settings: &[
        number(
            "resolution_scale",
            "Reference Resolution Scale",
            "Reference Path Tracer",
            (0.1, 1.0, 0.05),
            1.0,
            "The reference image's size against the frame's internal resolution",
        ),
        number(
            "paths_per_frame",
            "Reference Paths a Frame",
            "Reference Path Tracer",
            (1024.0, 4194304.0, 1024.0),
            524288.0,
            "Paths traced a frame (a pixel each): fewer keep the editor responsive, more converge faster",
        ),
        number(
            "max_depth",
            "Reference Bounces",
            "Reference Path Tracer",
            (1.0, 12.0, 1.0),
            6.0,
            "Surfaces a path meets at most (1: direct light only)",
        ),
        number(
            "light_samples",
            "Reference Light Samples",
            "Reference Path Tracer",
            (0.0, 1.0, 1.0),
            1.0,
            "1: a light sample at each surface, weighed with what BSDF rays meet; 0: BSDF sampling alone",
        ),
        number(
            "bsdf_samples",
            "Reference BSDF Samples",
            "Reference Path Tracer",
            (0.0, 1.0, 1.0),
            1.0,
            "1: BSDF rays sample lights (MIS when light samples are on); 0: light sampling alone",
        ),
    ],
};

impl ReferenceSettings {
    /// The settings `settings` (of [`REFERENCE`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        let mut out = Self::default();
        for setting in REFERENCE.settings {
            if let Some(value) = settings.optional(setting.key) {
                out.set(setting.key, value);
            }
        }
        out
    }

    /// `self` with a run's choices of [`REFERENCE`]'s settings over it (text
    /// by setting key, from an environment or a command line:
    /// `helio_settings::Group::choices`), as a host's measurement asks for a
    /// direct-light-only reference (`max_depth` 1).
    pub fn with_choices(mut self, choice: impl Fn(&str) -> Option<String>) -> Self {
        for (key, value) in REFERENCE.choices(choice) {
            let number = value
                .number()
                .unwrap_or_else(|| panic!("reference.{key} does not hold {value:?}"));
            self.set(key, number);
        }
        self
    }

    /// Sets the field [`REFERENCE`]'s setting `key` holds to `value`: the one
    /// place a key meets its field.
    fn set(&mut self, key: &str, value: f64) {
        match key {
            "resolution_scale" => self.resolution_scale = value as f32,
            "paths_per_frame" => self.paths_per_frame = value as u32,
            "max_depth" => self.max_depth = value as u32,
            "light_samples" => self.light_samples = value != 0.0,
            "bsdf_samples" => self.bsdf_samples = value != 0.0,
            _ => panic!("reference.{key} is not a setting"),
        }
    }

    fn clamped(self) -> Self {
        Self {
            resolution_scale: self.resolution_scale.clamp(0.1, 1.0),
            paths_per_frame: self.paths_per_frame.clamp(64, 1 << 22),
            max_depth: self.max_depth.clamp(1, MAX_DEPTH),
            roulette_depth: self.roulette_depth.max(1),
            light_samples: self.light_samples,
            bsdf_samples: self.bsdf_samples,
            starts: self.starts,
        }
    }
}

/// The snippets `reference.wgsl` is built with.
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 9] = [
    helio_frame_api::sampling::HASH_SNIPPET,
    stream::SNIPPET,
    stream::SURFACE_SNIPPET,
    stream::MEDIUM_SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::BSDF_SNIPPET,
    light_samples::SNIPPET,
    SKY_SNIPPET,
    SKY_RADIANCE_SNIPPET,
];

/// `ReferenceFrame` (`reference.wgsl`) up to its `stage`, written each frame.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuFrame {
    clip_to_frame: [f32; 16],
    eye: [f32; 4],
    size: [u32; 4],
    info: [u32; 4],
    sky: [f32; 4],
    ground: [f32; 4],
    start: [f32; 4],
    casters: [u32; 4],
}

/// Where a depth's uniform holds its stage's four words, after the frame.
const STAGE_OFFSET: u64 = std::mem::size_of::<GpuFrame>() as u64;
/// The uniform of one depth (`ReferenceFrame`).
const FRAME_BYTES: u64 = STAGE_OFFSET + 16;
const PATH_BYTES: u64 = 64;
const OWNER_BYTES: u64 = 32;

/// The streams and batches of a graph's stages (names `reference_d<d>`,
/// `reference_shadow_d<d>`).
#[derive(Clone)]
struct Streams {
    nearest: Vec<Stream>,
    shadows: Vec<Stream>,
    batches: Vec<LightBatch>,
    /// The density questions about each depth's hits (none at depth 0: the
    /// camera takes no light sample).
    pdfs: Vec<LightPdfBatch>,
}

impl Streams {
    fn new(settings: &ReferenceSettings) -> Self {
        let capacity = settings.paths_per_frame;
        let name = |what: String| helio_frame_api::static_name(&what);
        let mut nearest = Vec::new();
        let mut shadows = Vec::new();
        let mut batches = Vec::new();
        let mut pdfs = Vec::new();
        for d in 0..settings.max_depth {
            // Its rays meet the lights' own surfaces: it weighs what they
            // meet against its light samples.
            let mut s = Stream::new(name(format!("reference_d{d}")), RayClass::Nearest, capacity)
                .with_detail(SurfaceDetail::Full)
                .with_origins()
                .meeting_lights()
                .through_media();
            if d == 0 && !settings.starts {
                // Every camera ray leaves the eye: one run.
                s = s.with_run(capacity);
            }
            pdfs.push(LightPdfBatch::new(
                name(format!("reference_d{d}")),
                capacity,
                s,
            ));
            nearest.push(s);
            let shadow = name(format!("reference_shadow_d{d}"));
            shadows.push(Stream::new(shadow, RayClass::Occlusion, capacity).through_media());
            let lights = LightBatch::new(name(format!("reference_d{d}")), capacity);
            batches.push(lights.through_media());
        }
        Self {
            nearest,
            shadows,
            batches,
            pdfs,
        }
    }
}

/// The reference's buffers while one of its views is shown.
struct Buffers {
    capacity: u32,
    size: [u32; 2],
    /// Pixels the image has room for.
    room: u32,
    paths: wgpu::Buffer,
    /// The two nearest streams the stages alternate, their rows' paths.
    rays: [StreamBuffers; 2],
    rows: wgpu::Buffer,
    lights: LightBatchBuffers,
    /// Each path's last light query, and the density questions about a
    /// stage's hits.
    prev: wgpu::Buffer,
    pdfs: LightPdfBatchBuffers,
    owners: wgpu::Buffer,
    shadows: StreamBuffers,
    pending: wgpu::Buffer,
    image: wgpu::Buffer,
    diffuse: wgpu::Buffer,
    snapshot: wgpu::Buffer,
    /// [`PathStart`] rows, one a pixel (one zero row in the camera's image).
    starts: wgpu::Buffer,
}

impl Buffers {
    fn new(
        device: &wgpu::Device,
        streams: &Streams,
        capacity: u32,
        size: [u32; 2],
        room: u32,
        starts: u32,
    ) -> Self {
        let storage = |label: &str, bytes: u64, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(16),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
                mapped_at_creation: false,
            })
        };
        let rows = u64::from(capacity);
        let pixels = u64::from(room);
        let copy = wgpu::BufferUsages::COPY_SRC;
        Self {
            capacity,
            size,
            room,
            paths: storage(
                "Reference paths",
                rows * PATH_BYTES,
                wgpu::BufferUsages::empty(),
            ),
            rays: [
                StreamBuffers::new(device, &streams.nearest[0]),
                StreamBuffers::new(device, &streams.nearest[0]),
            ],
            rows: storage("Reference rows", rows * 2 * 4, wgpu::BufferUsages::empty()),
            lights: LightBatchBuffers::new(device, &streams.batches[0]),
            prev: storage(
                "Reference last queries",
                rows * LightPdfQuery::BYTES,
                wgpu::BufferUsages::empty(),
            ),
            pdfs: LightPdfBatchBuffers::new(device, &streams.pdfs[0]),
            owners: storage(
                "Reference owners",
                rows * OWNER_BYTES,
                wgpu::BufferUsages::empty(),
            ),
            shadows: StreamBuffers::new(device, &streams.shadows[0]),
            pending: storage("Reference pending", rows * 16, wgpu::BufferUsages::empty()),
            image: storage("Reference image", pixels * 16, copy),
            diffuse: storage("Reference indirect diffuse", pixels * 16, copy),
            snapshot: storage("Reference snapshot", pixels * 16, copy),
            starts: storage(
                "Reference starts",
                u64::from(starts.max(1)) * std::mem::size_of::<PathStart>() as u64,
                wgpu::BufferUsages::empty(),
            ),
        }
    }
}

/// What the reference's passes share, kept over graph rebuilds.
struct State {
    buffers: Option<Arc<Buffers>>,
    /// What the sum was taken under (camera, origin, image, scene); a
    /// change restarts it.
    key: Option<Vec<u64>>,
    /// Frames since the sum restarted, the paths in it, and the window's
    /// first pixel.
    frames: u32,
    summed: u64,
    cursor: u32,
    /// Paths this frame (0: nothing to do).
    paths: u32,
    clear: bool,
    /// The debug view shown.
    mode: u32,
    /// A host's request for a snapshot of the real-time scene colour.
    snapshot_requested: bool,
    snapshot_taken: bool,
    /// A host measuring against it ([`ReferenceHandle::keep_tracing`]):
    /// traced and summed while no view shows it.
    measuring: bool,
    /// The host's starts ([`ReferenceHandle::trace_starts`]), and how many
    /// times it gave some.
    starts: Option<PathStarts>,
    given: u64,
}

impl State {
    fn active(&self) -> bool {
        self.shown() || self.measuring || self.starts.is_some()
    }

    /// A new sum.
    fn restart(&mut self) {
        self.frames = 0;
        self.summed = 0;
        self.cursor = 0;
        self.clear = true;
    }

    /// Whether one of its views covers the scene colour.
    fn shown(&self) -> bool {
        self.mode == REFERENCE_VIEW || self.mode == REFERENCE_DIFFUSE_VIEW
    }
}

/// The pipelines every pass of a graph's reference shares.
struct Kernels {
    layout: wgpu::BindGroupLayout,
    /// The first rays: the camera's, or the starts'.
    begin: DeferredCompute,
    shade: DeferredCompute,
    shade_headers: DeferredCompute,
    shadow: DeferredCompute,
    shadow_header: DeferredCompute,
    resolve: DeferredCompute,
    accumulate: DeferredCompute,
    ask: DeferredCompute,
    /// A uniform a depth: the frame, then the stage's depth and the samplers
    /// its rays meet.
    frames: Vec<wgpu::Buffer>,
    no_sky: wgpu::Buffer,
    sky_radiance_sampler: wgpu::Sampler,
    stats: wgpu::Buffer,
    stat: helio_core::StatSlot,
    stats_handle: helio_core::FrameStats,
}

struct Shared {
    settings: ReferenceSettings,
    streams: Streams,
    /// The streams' answers this frame (`stream::answers`): a frame any
    /// tracer answered short of is not summed.
    answers: Vec<Arc<stream::Answers>>,
    /// The tracers that are media (`stream::media`).
    media: u32,
    kernels: Kernels,
    state: Mutex<State>,
    cache: helio_core::gpu_cache::GpuCache,
}

fn layout_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

impl Kernels {
    fn new(
        device: &wgpu::Device,
        settings: &ReferenceSettings,
        stats: &helio_core::FrameStats,
    ) -> Self {
        let storage =
            |b, read_only| layout_entry(b, wgpu::BufferBindingType::Storage { read_only });
        let uniform = |b| layout_entry(b, wgpu::BufferBindingType::Uniform);
        let mut entries = vec![uniform(0)];
        for b in (1..=20).filter(|&b| b != 10) {
            entries.push(storage(b, b == 5 || b == 13));
        }
        entries.extend([uniform(21), storage(23, false)]);
        entries.extend([
            storage(26, false),
            storage(27, false),
            storage(28, false),
            storage(29, true),
            storage(30, true),
            storage(31, false),
            storage(32, false),
        ]);
        // The sky a miss takes (`sky_radiance_eval`): the radiance table and
        // its sampler.
        entries.extend([
            wgpu::BindGroupLayoutEntry {
                binding: 22,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 25,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ]);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Reference"),
            entries: &entries,
        });
        let module = helio_core::shader::module_with(
            device,
            "Reference",
            helio_core::include_wgsl!("../shaders/reference.wgsl"),
            &SNIPPETS,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Reference"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let constants = stats.slot_constants(&[("REFERENCE_STAT", "rays.reference")]);
        let pipeline = |entry: &str| {
            // Compiled with the build's other pipelines: the tracer's own
            // compile one after another on the build thread otherwise.
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    cache: None,
                },
            )
        };
        let uniform_buffer = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            begin: pipeline(if settings.starts {
                "reference_start"
            } else {
                "reference_camera"
            }),
            shade: pipeline("reference_shade"),
            shade_headers: pipeline("reference_shade_headers"),
            shadow: pipeline("reference_shadow"),
            shadow_header: pipeline("reference_shadow_header"),
            resolve: pipeline("reference_resolve"),
            accumulate: pipeline("reference_accumulate"),
            ask: pipeline("reference_ask"),
            layout,
            frames: (0..settings.max_depth)
                .map(|_| uniform_buffer("Reference frame", FRAME_BYTES))
                .collect(),
            no_sky: uniform_buffer("Reference no sky", SKY_FRAME_BYTES),
            sky_radiance_sampler: sky_radiance_sampler(device),
            stats: stats.buffer().clone(),
            stat: stats.slot("rays.reference"),
            stats_handle: stats.clone(),
        }
    }
}

impl Shared {
    /// The first rays' bind group: depth 0's, a host's starts in the surfaces'
    /// slot (`reference_start`).
    fn begin_group(&self, device: &wgpu::Device, b: &Buffers, sky: &Sky) -> wgpu::BindGroup {
        self.group_reading(device, b, 0, sky, &b.starts)
    }

    /// Depth `d`'s bind group: its stream (`d % 2`) current, the other next.
    fn group(&self, device: &wgpu::Device, b: &Buffers, d: u32, sky: &Sky) -> wgpu::BindGroup {
        let surfaces = b.rays[(d % 2) as usize]
            .surfaces
            .as_ref()
            .expect("nearest streams have surfaces");
        self.group_reading(device, b, d, sky, surfaces)
    }

    fn group_reading(
        &self,
        device: &wgpu::Device,
        b: &Buffers,
        d: u32,
        sky: &Sky,
        surfaces: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let k = &self.kernels;
        let (cur, next) = ((d % 2) as usize, ((d + 1) % 2) as usize);
        let cur_origins = b.rays[cur]
            .origins
            .as_ref()
            .expect("reference streams have origins");
        let next_origins = b.rays[next]
            .origins
            .as_ref()
            .expect("reference streams have origins");
        self.cache.bind_group(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("Reference"),
                layout: &k.layout,
                entries: &[
                    entry(0, &k.frames[d as usize]),
                    entry(1, &b.paths),
                    entry(2, &b.rays[cur].header),
                    entry(3, &b.rays[cur].rays),
                    entry(4, &b.rays[cur].hits),
                    entry(5, surfaces),
                    entry(6, &b.rows),
                    entry(7, &b.rays[next].header),
                    entry(8, &b.rays[next].rays),
                    entry(9, &b.rays[next].hits),
                    entry(11, &b.lights.header),
                    entry(12, &b.lights.queries),
                    entry(13, &b.lights.samples),
                    entry(14, &b.owners),
                    entry(15, &b.shadows.header),
                    entry(16, &b.shadows.rays),
                    entry(17, &b.shadows.hits),
                    entry(18, &b.pending),
                    entry(19, &b.image),
                    entry(20, &b.diffuse),
                    entry(21, &sky.frame),
                    wgpu::BindGroupEntry {
                        binding: 22,
                        resource: wgpu::BindingResource::TextureView(&sky.radiance),
                    },
                    entry(23, &k.stats),
                    wgpu::BindGroupEntry {
                        binding: 25,
                        resource: wgpu::BindingResource::Sampler(&k.sky_radiance_sampler),
                    },
                    entry(26, &b.prev),
                    entry(27, &b.pdfs.header),
                    entry(28, &b.pdfs.queries),
                    entry(29, &b.pdfs.densities),
                    entry(30, &b.pdfs.radiances),
                    entry(31, cur_origins),
                    entry(32, next_origins),
                ],
            },
        )
    }

    fn sky(&self, ctx: &PassContext, ports: SkyPorts) -> Sky {
        Sky {
            frame: ctx
                .try_buffer(ports.frame)
                .unwrap_or_else(|| self.kernels.no_sky.clone()),
            radiance: ctx.view(ports.radiance),
        }
    }
}

/// The frame's sky a stage binds: the sky frame and the radiance table (or
/// their stand-ins).
struct Sky {
    frame: wgpu::Buffer,
    radiance: wgpu::TextureView,
}

/// The sky's frame and radiance table, where a kind publishes them.
#[derive(Clone, Copy)]
struct SkyPorts {
    frame: Opt<Buffer>,
    radiance: Port<Texture>,
}

impl SkyPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            frame: io.maybe("sky_frame", SKY_FRAME),
            radiance: io.optional("sky_radiance", SKY_RADIANCE),
        }
    }
}

/// What the reference's node reads of the frame (its pins; the passes' own
/// ports are its streams and batches).
pub struct ReferenceNodePorts {
    _environment: Port<Value<RenderEnvironment>>,
    _sky: SkyPorts,
    _color: Opt<Texture>,
}

impl Ports for ReferenceNodePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            _environment: io.host("render_environment", ENVIRONMENT),
            _sky: SkyPorts::declare(io),
            _color: io.maybe("pre_aa", SCENE_COLOR),
        }
    }
}

/// The reference as a feature: its node, its views, its settings.
pub struct ReferenceFeature;

impl Feature for ReferenceFeature {
    fn id(&self) -> &'static str {
        "helio.reference"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.node(
            NodeDescriptor::new(
                "helio.pass.reference",
                "Debug: Reference Path Tracer",
                "Passes: Debug",
                "A brute-force path tracer over every kind's ray tracer and light sampler, shown \
                 by its debug views (62: the image, 63: its indirect diffuse). Records nothing \
                 while neither is shown; builds nothing where nothing traces rays.",
                build,
            )
            .with_param(ParamDesc::boolean("enabled", "Enabled", true))
            .with_ports::<ReferenceNodePorts>()
            .once_per_frame()
            .in_slot(Slot::Lighting, 900),
        );
        registrar.node(
            NodeDescriptor::new(
                "helio.pass.reference_display",
                "Debug: Reference Display",
                "Passes: Debug",
                "The reference path tracer's image over the resolved scene colour while one of \
                 its debug views is shown. Builds nothing without the reference.",
                build_display,
            )
            .with_ports::<DisplayPorts>()
            .once_per_frame()
            // Before the camera's lens, which bends the image it replaces too.
            .in_slot(Slot::Resolved, -900),
        );
    }
}

fn settings(env: &BuildEnv<'_>) -> ReferenceSettings {
    env.setting::<ReferenceSettings>()
        .copied()
        .unwrap_or_default()
        .clamped()
}

/// The reference's passes (module docs).
fn build(build: &mut NodeBuild<'_, '_>) -> Result<(), String> {
    if stream::traced(build.env) == 0 {
        return Ok(());
    }
    let settings = settings(build.env);
    let streams = Streams::new(&settings);
    let device = build.env.device.clone();
    let stats = build.env.stats.clone();
    let answers = streams
        .nearest
        .iter()
        .chain(&streams.shadows)
        .map(|s| stream::answers(build.env, s))
        .collect();
    // The image is what other techniques are judged against: every hit and
    // every light sample with its own material, or the frame is not summed
    // (`rays::exact`). Before the tracers and samplers build their passes.
    for stream in &streams.nearest {
        exact::require(build.env, stream.header);
    }
    for batch in &streams.batches {
        exact::require(build.env, batch.header);
    }
    let shared = Arc::new(Shared {
        media: stream::media(build.env),
        kernels: Kernels::new(&device, &settings, &stats),
        streams: streams.clone(),
        answers,
        settings,
        state: Mutex::new(State {
            buffers: None,
            key: None,
            frames: 0,
            summed: 0,
            cursor: 0,
            paths: 0,
            clear: true,
            mode: helio_frame_api::lighting::lighting_settings(build.env).debug_mode,
            snapshot_requested: false,
            snapshot_taken: false,
            measuring: false,
            starts: None,
            given: 0,
        }),
        cache: helio_core::gpu_cache::GpuCache::new(),
    });

    // Every pass from here on, the tracers' and samplers' included, is
    // scheduled only while a view shows the reference (module docs).
    gated(build, &shared, |build| {
        build.hidden(|build| build_stages(build, &shared, &streams, &device))
    })?;
    build.env.shared(|| Built(shared));
    Ok(())
}

/// The reference built so far, for its display's node.
struct Built(Arc<Shared>);

/// The display's node: see [`ReferenceDisplay`] for why it is apart.
fn build_display(build: &mut NodeBuild<'_, '_>) -> Result<(), String> {
    let Some(shared) = build
        .env
        .shared_existing::<Built>()
        .map(|built| built.0.clone())
    else {
        return Ok(());
    };
    let device = build.env.device.clone();
    gated(build, &shared, |build| {
        build
            .graph
            .add_pass(Box::new(ReferenceDisplay::new(&device, shared.clone())));
        Ok(())
    })
}

/// Builds passes that are members only while the reference is active.
fn gated(
    build: &mut NodeBuild<'_, '_>,
    shared: &Arc<Shared>,
    passes: impl FnOnce(&mut NodeBuild<'_, '_>) -> Result<(), String>,
) -> Result<(), String> {
    let gate: helio_core::MemberGate = {
        let shared = shared.clone();
        Arc::new(move || shared.state.lock().unwrap().active())
    };
    let outer = build.graph.member_gate();
    let gate = match outer.clone() {
        Some(outer) => Arc::new(move || outer() && gate()) as helio_core::MemberGate,
        None => gate,
    };
    build.graph.set_member_gate(Some(gate));
    let built = passes(build);
    build.graph.set_member_gate(outer);
    built
}

/// The reference's passes, under its gate. Their stream and batch columns
/// run between the stages only, so they are added as the node's own
/// ([`NodeBuild::hidden`]); the node's pins are [`ReferenceNodePorts`].
fn build_stages(
    build: &mut NodeBuild<'_, '_>,
    shared: &Arc<Shared>,
    streams: &Streams,
    device: &wgpu::Device,
) -> Result<(), String> {
    let settings = shared.settings;
    build
        .graph
        .add_pass(Box::new(ReferenceBegin::new(shared.clone())));
    // The samplers whose lights each stage's rays can meet (including depth 0,
    // so camera rays hitting a light take its sampler's linear `f32` radiance).
    let mut met = vec![0u32; settings.max_depth as usize + 1];
    for d in 0..settings.max_depth {
        let d_usize = d as usize;
        stream::trace(build, &streams.nearest[d_usize])?;
        build
            .graph
            .add_pass(Box::new(ReferenceStage::new(shared.clone(), d, Step::Ask)));
        met[d_usize] = light_samples::pdf(build, &streams.pdfs[d_usize])?;
        build.graph.add_pass(Box::new(ReferenceStage::new(
            shared.clone(),
            d,
            Step::Shade,
        )));
        light_samples::sample(build, &streams.batches[d_usize])?;
        build.graph.add_pass(Box::new(ReferenceStage::new(
            shared.clone(),
            d,
            Step::Shadow,
        )));
        stream::trace(build, &streams.shadows[d_usize])?;
        build.graph.add_pass(Box::new(ReferenceStage::new(
            shared.clone(),
            d,
            Step::Resolve,
        )));
    }
    // A stage's words of its depth's uniform: its depth, the samplers its rays meet (its hits'
    // emission is weighed against them), those the next stage's rays meet
    // (its light samples are weighed against the BSDF ray it sends there),
    // and technique bits (bit 0: no light samples, bit 1: no BSDF light hits).
    let technique = u32::from(!settings.light_samples) | (u32::from(!settings.bsdf_samples) << 1);
    for d in 0..settings.max_depth {
        let d_usize = d as usize;
        let next = met[d_usize + 1];
        helio_core::upload::write_buffer(
            build.env.queue,
            &shared.kernels.frames[d_usize],
            STAGE_OFFSET,
            bytemuck::cast_slice(&[d, met[d_usize], next, technique]),
        );
    }
    build
        .graph
        .add_pass(Box::new(ReferenceAccumulate::new(shared.clone())));
    build
        .graph
        .add_pass(Box::new(ReferenceSnapshot::new(device, shared.clone())));
    Ok(())
}

/// The path rows every stage modifies: what orders the reference's passes.
const PATHS: Contract<Buffer> = Contract::buffer(
    "reference_paths",
    Layout {
        id: "helio.reference.path",
        stride: PATH_BYTES,
    },
);
/// Each pixel's sum of paths.
const IMAGE: Contract<Buffer> = Contract::buffer(
    "reference_image",
    Layout {
        id: "helio.reference.pixel",
        stride: 16,
    },
);
/// The real-time scene colour at the image's pixels.
const SNAPSHOT: Contract<Buffer> = Contract::buffer(
    "reference_snapshot",
    Layout {
        id: "helio.reference.pixel",
        stride: 16,
    },
);

/// The frame's start: buffers while a view is shown, the sum restarted on
/// change, the camera rays.
pub struct ReferenceBegin {
    decls: Vec<PortDecl>,
    paths: Port<Buffer>,
    environment: Port<Value<RenderEnvironment>>,
    sky: SkyPorts,
    /// Each depth's nearest and shadow streams and light batches, which this
    /// pass owns and publishes.
    nearest: Vec<StreamPorts>,
    shadows: Vec<StreamPorts>,
    lights: Vec<LightBatchPorts>,
    pdfs: Vec<LightPdfBatchPorts>,
    shared: Arc<Shared>,
}

impl ReferenceBegin {
    fn new(shared: Arc<Shared>) -> Self {
        let mut io = Io::default();
        let paths = io.publish("reference_paths", PATHS);
        let environment = io.host("render_environment", ENVIRONMENT);
        let sky = SkyPorts::declare(&mut io);
        let s = &shared.streams;
        let nearest = s.nearest.iter().map(|x| x.declare_owner(&mut io)).collect();
        let shadows = s.shadows.iter().map(|x| x.declare_owner(&mut io)).collect();
        let lights = s.batches.iter().map(|x| x.declare_owner(&mut io)).collect();
        let pdfs = s.pdfs.iter().map(|x| x.declare_owner(&mut io)).collect();
        Self {
            decls: io.into_ports(),
            paths,
            environment,
            sky,
            nearest,
            shadows,
            lights,
            pdfs,
            shared,
        }
    }
}

/// The camera's clip-to-frame transform without its jitter.
fn clip_to_frame(camera: &helio_core::GpuCameraUniforms) -> Mat4 {
    let view_proj = Mat4::from_cols_array(&camera.view_proj);
    let jitter = Mat4::from_translation(Vec3::new(
        camera.jitter_frame[0],
        camera.jitter_frame[1],
        0.0,
    ));
    (jitter.inverse() * view_proj).inverse()
}

impl RenderPass for ReferenceBegin {
    fn name(&self) -> &'static str {
        "ReferenceBegin"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        if previous.shared.settings != self.shared.settings {
            return false;
        }
        let mut old = previous.shared.state.lock().unwrap();
        let mut new = self.shared.state.lock().unwrap();
        std::mem::swap(&mut *old, &mut *new);
        true
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.shared.state.lock().unwrap().mode = mode;
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        let mut state = self.shared.state.lock().unwrap();
        state.buffers = None;
        state.key = None;
        state.paths = 0;
    }

    fn debug_views(&self) -> &'static [helio_core::DebugViewDescriptor] {
        static VIEWS: &[helio_core::DebugViewDescriptor] = &[
            helio_core::DebugViewDescriptor {
                name: "Reference Path Tracer",
                debug_mode: REFERENCE_VIEW,
                description: "The brute-force path tracer's image over every kind's tracer and light sampler, accumulated while the camera and scene hold still",
            },
            helio_core::DebugViewDescriptor {
                name: "Reference Indirect Diffuse",
                debug_mode: REFERENCE_DIFFUSE_VIEW,
                description: "The reference's light reaching the camera's hit by a first bounce off a diffuse lobe",
            },
        ];
        VIEWS
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let shared = &self.shared;
        for answers in &shared.answers {
            answers.begin();
        }
        let mut state = shared.state.lock().unwrap();
        state.paths = 0;
        let starts = state.starts.clone();
        if !state.active() || (shared.settings.starts && starts.is_none()) {
            state.buffers = None;
            state.key = None;
            return Ok(());
        }
        let scale = shared.settings.resolution_scale;
        let size = match &starts {
            Some(starts) => [starts.rows.len() as u32, 1],
            None => [
                ((ctx.width as f32 * scale).round() as u32).max(1),
                ((ctx.height as f32 * scale).round() as u32).max(1),
            ],
        };
        let capacity = shared.settings.paths_per_frame;
        let needed = size[0] * size[1];
        // A host gives other starts every few frames: their image has room for
        // the next. The camera's is as large as the frame.
        let has_room = |b: &Buffers| match &starts {
            Some(_) => needed <= b.room,
            None => size == b.size,
        };
        // No stage holds them between frames.
        let held = state.buffers.as_mut().and_then(Arc::get_mut);
        if let Some(held) = held.filter(|b| b.capacity == capacity && has_room(b)) {
            if held.size != size {
                held.size = size;
                state.key = None;
            }
        } else {
            let room = if starts.is_some() {
                needed.max(capacity)
            } else {
                needed
            };
            let starts = if starts.is_some() { room } else { 0 };
            let buffers = Buffers::new(ctx.device, &shared.streams, capacity, size, room, starts);
            state.buffers = Some(Arc::new(buffers));
            state.key = None;
        }
        let camera = ctx.camera_data;
        let clip = clip_to_frame(camera);
        let origin = ctx.world_origin;
        // The camera as its host supplied it (`camera_generation`: the
        // renderer's jitter moves the uploaded matrices every frame and is
        // not a camera change; unjittering them on the GPU's side rounds
        // differently each frame).
        let mut key: Vec<u64> = vec![ctx.camera_generation];
        key.extend([origin.x, origin.y, origin.z].map(f64::to_bits));
        key.extend([
            u64::from(size[0]),
            u64::from(size[1]),
            u64::from(camera.view_info[3]),
        ]);
        key.push(ctx.scene_signature);
        if starts.is_some() {
            key = vec![state.given];
        }
        if state.key.as_ref() != Some(&key) {
            if let Some(old) = &state.key {
                let scene = old.last() != key.last();
                log::debug!(
                    "reference: the sum restarts after {} frames ({})",
                    state.frames,
                    if scene {
                        "the scene's buffers changed"
                    } else {
                        "the camera or image changed"
                    }
                );
            }
            state.key = Some(key);
            state.restart();
            if let (Some(starts), Some(buffers)) = (&starts, &state.buffers) {
                helio_core::upload::write_buffer(
                    ctx.queue,
                    &buffers.starts,
                    0,
                    bytemuck::cast_slice(&starts.rows),
                );
            }
        }
        let pixels = size[0] * size[1];
        let paths = capacity.min(pixels).min(
            starts
                .as_ref()
                .map_or(u32::MAX, |starts| starts.paths_per_frame.max(1)),
        );
        // A pixel's spread: the angle between neighbouring pixels' rays at
        // the image's centre.
        let ray = |ndc: Vec4| {
            let near = clip * ndc.with_z(1.0);
            let mid = clip * ndc.with_z(0.5);
            (mid.truncate() / mid.w - near.truncate() / near.w).normalize()
        };
        let spread = ray(Vec4::new(0.0, 0.0, 1.0, 1.0)).angle_between(ray(Vec4::new(
            0.0,
            2.0 / size[1] as f32,
            1.0,
            1.0,
        )));
        let environment = ctx.ports.value(self.environment);
        let sky = Vec3::from(environment.ambient_color) * environment.ambient_intensity;
        let gpu = GpuFrame {
            clip_to_frame: clip.to_cols_array(),
            eye: [
                camera.position_near[0],
                camera.position_near[1],
                camera.position_near[2],
                spread,
            ],
            size: [size[0], size[1], pixels, state.cursor],
            info: [
                paths,
                state.frames.wrapping_mul(0x9e37_79b9) ^ 0x6a09_e667,
                camera.view_info[3],
                shared.settings.max_depth - 1,
            ],
            sky: sky.extend(shared.settings.roulette_depth as f32).to_array(),
            ground: (sky * 0.15).extend(shared.media as f32).to_array(),
            start: starts.as_ref().map_or([0.0; 4], |starts| {
                (starts.origin - origin).as_vec3().extend(1.0).to_array()
            }),
            casters: if starts.as_ref().is_some_and(|starts| starts.fixed_only) {
                [
                    u32::from(stream::MASK_STATIC | stream::MASK_PARTIAL),
                    light_samples::QUERY_FIXED_LIGHTS,
                    0,
                    0,
                ]
            } else {
                [u32::from(stream::MASK_ALL), 0, 0, 0]
            },
        };
        for frame in &shared.kernels.frames {
            helio_core::upload::write_buffer(ctx.queue, frame, 0, bytemuck::bytes_of(&gpu));
        }
        let buffers = state.buffers.as_ref().unwrap();
        buffers.rays[0].set_count(ctx.queue, paths);
        shared
            .kernels
            .stats_handle
            .add(shared.kernels.stat, u64::from(paths));
        state.paths = paths;
        state.frames += 1;
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let shared = &self.shared;
        let mut state = shared.state.lock().unwrap();
        if state.paths == 0 {
            return Ok(());
        }
        let sky = shared.sky(ctx, self.sky);
        let buffers = state.buffers.as_ref().unwrap();
        shared.cache.end_frame();
        let group = shared.begin_group(ctx.device, buffers, &sky);
        let mut cmds = ctx.graphics_cmds();
        if state.clear {
            cmds.clear_buffer(&buffers.image, 0, None);
            cmds.clear_buffer(&buffers.diffuse, 0, None);
        }
        let paths = state.paths;
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Reference first rays"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, Some(&group), &[]);
            pass.set_pipeline(&shared.kernels.begin);
            let [x, y, z] = stream::groups(paths);
            pass.dispatch_workgroups(x, y, z);
        }
        drop(cmds);
        state.clear = false;
        Ok(())
    }

    fn publish(&self, io: &mut PassIo<'_>) {
        let state = self.shared.state.lock().unwrap();
        let (Some(b), true) = (state.buffers.as_ref(), state.paths > 0) else {
            return;
        };
        io.publish_buffer(self.paths, &b.paths);
        for d in 0..self.nearest.len() {
            // The stages run in order, each reading the stream its previous
            // stage wrote: two nearest streams, one batch and one shadow
            // stream serve every depth.
            b.rays[d % 2].publish(&self.nearest[d], io);
            b.lights.publish(&self.lights[d], io);
            b.pdfs.publish(&self.pdfs[d], io);
            b.shadows.publish(&self.shadows[d], io);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str, snippets: &[helio_core::shader::ShaderSnippet]) {
        let text = helio_core::shader::resolve_with(source, snippets);
        let module = wgpu::naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
    }

    #[test]
    fn the_shaders_validate() {
        validate(include_str!("../shaders/reference.wgsl"), &SNIPPETS);
        validate(include_str!("../shaders/reference_display.wgsl"), &[]);
    }

    /// The shader's rows are the sizes the buffers are made for.
    #[test]
    fn rows_have_their_sizes() {
        assert_eq!(STAGE_OFFSET, 176);
        let module = wgpu::naga::front::wgsl::parse_str(&helio_core::shader::resolve_with(
            include_str!("../shaders/reference.wgsl"),
            &SNIPPETS,
        ))
        .unwrap();
        let mut layouter = wgpu::naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        for (name, bytes) in [
            ("Path", PATH_BYTES),
            ("Owner", OWNER_BYTES),
            ("ReferenceFrame", FRAME_BYTES),
            ("PathStart", std::mem::size_of::<PathStart>() as u64),
        ] {
            let (handle, _) = module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some(name))
                .unwrap();
            assert_eq!(u64::from(layouter[handle].size), bytes, "{name}");
        }
    }

    /// With more, the pipeline layout is invalid on a Mac and no kernel builds.
    #[test]
    fn the_kernels_bind_no_more_buffers_than_metal_gives() {
        let module = wgpu::naga::front::wgsl::parse_str(&helio_core::shader::resolve_with(
            include_str!("../shaders/reference.wgsl"),
            &SNIPPETS,
        ))
        .unwrap();
        // The slots, as the layout has them: `starts` shares the surfaces'.
        let buffers = module
            .global_variables
            .iter()
            .filter(|(_, v)| {
                matches!(
                    v.space,
                    wgpu::naga::AddressSpace::Uniform | wgpu::naga::AddressSpace::Storage { .. }
                )
            })
            .filter_map(|(_, v)| v.binding.as_ref().map(|b| (b.group, b.binding)))
            .collect::<std::collections::HashSet<_>>()
            .len();
        assert!(
            buffers <= helio_core::METAL_STAGE_BUFFERS as usize,
            "{buffers} buffers"
        );
    }

    #[test]
    fn a_run_chooses_the_settings_by_key() {
        let chosen = ReferenceSettings::default().with_choices(|key| match key {
            "max_depth" => Some("1".into()),
            "paths_per_frame" => Some("65536".into()),
            _ => None,
        });
        assert_eq!(chosen.max_depth, 1);
        assert_eq!(chosen.paths_per_frame, 65536);
        assert_eq!(
            chosen.resolution_scale,
            ReferenceSettings::default().resolution_scale
        );
    }

    #[test]
    fn host_defaults_are_the_default_settings() {
        let host = ReferenceSettings::from_settings(&REFERENCE.defaults());
        let default = ReferenceSettings::default();
        assert_eq!(host.max_depth, default.max_depth);
        assert_eq!(host.paths_per_frame, default.paths_per_frame);
    }

    /// Every depth's streams are their own resources; the camera's is one
    /// run.
    #[test]
    fn the_stages_name_their_streams() {
        let s = Streams::new(&ReferenceSettings::default());
        assert_eq!(s.nearest.len(), 6);
        assert_eq!(
            s.nearest[0].run,
            ReferenceSettings::default().paths_per_frame
        );
        assert_eq!(s.nearest[1].run, 1);
        assert_ne!(s.nearest[0].rays, s.nearest[1].rays);
        assert_eq!(s.shadows[2].class, RayClass::Occlusion);
    }
}
