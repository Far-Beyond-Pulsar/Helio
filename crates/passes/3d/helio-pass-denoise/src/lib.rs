//! Helio's denoiser: the frame's `helio_frame_api::denoise` contract (its
//! irradiance signals here, its radiance signals in [`radiance`]),
//! implemented over frame contracts alone (the signal's inputs, the frame's
//! history, the G-buffer's depth and normals), so it serves any producer of
//! any kind and lives below every plugin.
//!
//! **Stages** (`shaders/irradiance.wgsl`), for a signal traced at one pixel
//! of each block of `side x side` internal pixels. Light is spread where the
//! information is, once a traced sample; only what needs a pixel's own
//! geometry runs once a pixel:
//!
//! 1. **Temporal accumulation through the frame's history** (a pixel). A
//!    pixel's new sample is the traced pixels of its four nearest blocks,
//!    each weighted by a tent of one block over its distance (a partition of
//!    unity in expectation: one sample a block's area) times the geometry
//!    weight's surface and occluder stops (below; no hit-distance radius:
//!    a sample's own ray length goes with the light it found, and contact
//!    detail finer than a block is the producer's, a gather's near field);
//!    their sum is how much this frame says about the pixel.
//!    Its history is read where the frame's history says it was, from the
//!    bilinear taps that held the same surface, renormalised, with the
//!    samples those taps hold (how much of the footprint held the surface
//!    says where the history is read, not how many samples it rests on: a
//!    pixel under sub-pixel detail the camera's jitter moves, a canopy's
//!    leaves, keeps part of its taps every frame, and a length scaled by
//!    that part each frame never grew past one or two). Where the producer
//!    says by how much its light changed (`Signal::change`) the history is
//!    moved by that first, and so has no lag. The length falls to the frames
//!    the change's share, or the producer's confidence, leaves worth keeping
//!    (`denoise_history_kept`: the least sum of what changing light lags and
//!    what a shorter history leaves of the noise), then grows by this
//!    frame's weight up to [`DenoiseSettings::max_history`]; the running
//!    mean blends by weight over length. A visibility is read between
//!    texels wherever its surface moves on the screen, and each such read
//!    blurs it a little: its history falls to the frames after which that
//!    blur would be its penumbra's own width (`resampled_kept`), so a
//!    shadow stays as sharp in a moving view as in a still one. Where the
//!    frame's samples and the history agree nothing blurs, and it stays.
//! 2. **Records** (a block; blocks of 4 and 16): the temporal result at the
//!    block's representative pixel (its centre). Traced at every pixel, the
//!    pixels are the records.
//! 3. **Spatial** (a block), twice: the linear B-spline's 3x3 over the
//!    records. A record of a short history first takes a disc of 12 taps,
//!    `sqrt(SETTLED_SAMPLES / length)` blocks wide while that is past the
//!    3x3 (4 at the first frame; it holds about its square of records, so
//!    every estimate rests on a settled estimate's worth, 16 frames, where
//!    the geometry lets it: the history fix). The disc is turned a quarter
//!    from block to block, so the 3x3 after it joins 48 taps: a sparse 3x3
//!    of that reach left a pattern of dots around each bright record. A
//!    visibility's disc is no wider than its penumbra. Each tap weighted by geometry alone (below). Each record also
//!    carries how many samples' worth it holds: a weighted mean of
//!    estimates of `n_q` samples holds `(sum w)^2 / sum (w^2 / n_q)`.
//! 4. **Reconstruction** (a pixel): the filtered records of the pixel's
//!    nearest 2x2 blocks (a tent of the block times the geometry weight; a
//!    4x4 where none holds the pixel's surface), at the pixel's own normal,
//!    combined with the pixel's own temporal result by the samples each
//!    rests on (the pixel's own its length; the records' what the spatial
//!    stage left them, times the share of the pixel's tent their geometry
//!    lets them serve, so at a contact the pixel keeps its own). The result
//!    is the output. The next frame's history is the temporal result, a
//!    pixel's own samples: the geometry weight stops the spatial stage at
//!    edges of the surface, not at edges of the light (a lamp's range or
//!    cone, a shadow's), and a filter fed back into the history carries
//!    light another footprint past them every frame. A signal too noisy for
//!    that asks for the feedback (`Signal::filtered_history`, the pixels'
//!    indirect light), and its history is the output, as ReBLUR's post-blur
//!    history. There the light's edges stop the filter too: what passes
//!    between two places falls with how far apart the light is that their
//!    histories held before the frame's samples came, against the noise of as
//!    many samples (Perona and Malik's diffusion, 1990, its tolerance the
//!    estimate's own). The samples of this frame have no say in it (a rare
//!    bright one would wall itself in, a dot), the weight is the same from
//!    either side, and what is stopped stays where it was: no light is made or
//!    lost. The output reports the
//!    samples' worth behind each estimate (the two mixed: their sum), which
//!    a reader with a prior of its own leans on where it is short of
//!    `denoise::SETTLED_SAMPLES` (`helio_frame_api::denoise`); the prior
//!    never enters the history.
//!    Before that prior, a pixel short of them (a surface thinner than a
//!    pixel, which the jitter takes in and out of the image) borrows what it
//!    misses from the records right beside it on other surfaces, turned to
//!    its normal.
//!
//! **Outliers.** One sample past `DENOISE_OUTLIER` (64) times what the
//! histories of its pixel and those around it hold is held to that, once, before it is kept or
//! spread. Light that comes in one sample in 64 or more is untouched; the
//! rule is a ratio, so it is the same at any exposure. (Neighbours that
//! differed by as much used to skip one another in the filters: a bright
//! record stayed a dot, and left a hole in the ones around it.)
//!
//! **The mean is kept** but for that. No weight that decides how much a sample counts
//! depends on the light it carries: tents, geometry, the hit distance's
//! radius, history lengths and sample counts. Every stage is then a
//! normalised linear filter with weights independent of the values, whose
//! expectation for a stationary signal is the signal's mean, and chroma is
//! averaged weighted by the luminance it scales (a ratio's mean so weighted
//! is the ratio of the means). A luminance stop or an inverse-variance
//! combination with the variance estimated from the samples themselves (the
//! first version's) weighs a positive heavy-tailed signal's bright samples
//! down, since those are the ones whose estimated variance is high.
//!
//! **Geometry weight** (one function in every stage): irradiance caching's
//! error bound (Ward, Rubinstein and Clear 1988; Tabellion and Lamorlette
//! 2004): a record holds over its harmonic mean hit distance (the producer's
//! hit distance, accumulated as its inverse), so near occluders keep contact
//! detail and open ground filters wide; never narrower than its pixel's
//! diagonal. The spatial stage takes one radius for all its taps, the
//! harmonic mean over the footprint's records counted alike: a record's own
//! ray lengths go with its light (a near source is short), so a radius of
//! its own would weigh it by its light. Times a normal stop (the share of the hemisphere a tilted
//! normal sees that the sample never did) and a plane stop (a step leaves
//! the plane by its whole separation), in view space. And an occluder
//! stop: nothing the frame's depth shows between the two pixels may stand
//! out of both receivers' tangent planes by more than the plane stop
//! accepts, which tells the floor either side of a wall's foot apart (same
//! plane, same normal, close; a hit distance cannot, the two sides' rays
//! meeting the wall alike). Positions and normals are the frame's guides
//! (`helio_frame_api::history::DEPTH`, `NORMAL`), one copy a view.
//!
//! **Tiles.** A visibility traced at every pixel is all light or all shadow
//! over most of an image. Each 8x8 tile's temporal results say what it holds;
//! where all the tiles a pixel's filter reaches (four around its own) hold one
//! of the two, a mean of them is it, so the spatial stage does not run there
//! and the reconstruction writes the pixel's own value, within 1/1024 of the
//! filter's. A pixel without a sample there takes the tile's light, unless no
//! tile around holds any. The history is the temporal result either way.
//!
//! **Cost** (internal pixels `P`, blocks `P / side^2`): temporal 4 sample and
//! 4 history taps a pixel, reconstruction 4 record taps a pixel, records and
//! 2 x 9 spatial taps a block, each tap that passes the geometry weight also
//! reading the depth of the pixels between (the occluder stop: under a
//! block's side a tap in the temporal stage and the reconstruction, the
//! step in the spatial stage). Memory: a pixel's outputs 16 bytes (A and
//! B), its temporal result 2 x 16, last frame's and this one's, swapped, never
//! copied (16 where the outputs are the history, and 2 x 4 for its length):
//! 48 bytes a pixel (40); records 16 bytes a block in two or three sets. The
//! stages' time is mostly these bytes' (rendering.md, "What the denoiser
//! moves"): a value one texel holds is not kept in a second.
//!
//! **Sharing.** A view keeps only what its next frame reads: the history's
//! pairs, or the outputs where they are the history. The rest (records, tiles,
//! the temporal result of a filtered history, the other signals' outputs) comes
//! from the graph's transient textures, which signals use one after another;
//! an output is held until its last reader has recorded.
//!
//! Pixels side by side read the same few blocks. For an irradiance traced in
//! blocks of 4 or 16 pixels, an 8x8 workgroup of the two pixel stages loads
//! the blocks nearest any of its pixels once into workgroup memory (36, or 16)
//! and its pixels read that. Nothing else shares: measured, the texture cache
//! is cheaper for a block a pixel, for a visibility and for the spatial stage
//! (docs/architecture/rendering.md, "What a workgroup shares").
//!
//! A visibility is one value over most of a frame (lit, or in shadow), and
//! a normalised filter over values alike returns the value whatever its
//! weights: where the samples, the records or both are the same to a
//! quarter of an 8-bit display's step, the stage writes that value and takes
//! no geometry weight (`even_samples`, `even_records`, `even_around`). The full cost is paid
//! along penumbrae and where the light changes.
//!
//! What a signal says (its block, its confidence, what its samples are) is a
//! constant of its pipelines (`signal_constants`): a loop over the nearest
//! blocks has its length and a branch for another signal is gone.
//! Nothing scales with the scene.

pub mod radiance;

pub use radiance::{radiance_probe, RadianceDenoisePass, RadianceProbe};

use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Contract, Io, Opt, Port, PortDecl, Texture, Value};
use helio_core::graph::{TransientTexture, TransientTextureDesc};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_feature_api::{BuildEnv, Feature, FeatureRegistrar, NodeBuild};
use helio_frame_api::denoise::{
    self, Denoiser, RadianceSample, RegisterDenoiser, Signal, SignalKind,
};
use helio_frame_api::history::{self, Need};
use helio_settings::{Resolved, DENOISE};

/// The least history a setting may ask: a 2x2 block's traced pixel comes
/// back every four frames, so a shorter history would never hold a sample
/// of a pixel's own.
pub const MIN_HISTORY: f32 = 4.0;

/// The denoiser's settings (a renderer config's `features`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenoiseSettings {
    /// The most frames of history a pixel keeps. The running mean's noise
    /// falls as the square root of it (32: a factor of 5.7, NRD's 30 alike);
    /// light that changes without the producer saying so lags by it (32
    /// frames: half a second at 60 Hz). A producer that says so may take more.
    pub max_history: f32,
    /// Iterations of a visibility's spatial stage (1 or 2). The second, a 3x3,
    /// joins the four turns of the first one's disc: without it the grain a
    /// disc of 12 taps leaves in a penumbra stays.
    pub visibility_passes: u32,
    /// The roughest surface whose drawn radiance (a traced reflection) is
    /// filtered, where its producer draws them that far
    /// (`Signal::up_to_roughness`); a rougher one's output holds none, as the
    /// sky's. A lobe estimate is filtered everywhere.
    pub reflection_roughness: f32,
}

impl Default for DenoiseSettings {
    fn default() -> Self {
        Self {
            max_history: 32.0,
            visibility_passes: SPATIAL_ITERATIONS as u32,
            reflection_roughness: 1.0,
        }
    }
}

impl DenoiseSettings {
    /// The settings `settings` (of [`DENOISE`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert_eq!(settings.group().key, DENOISE.key);
        Self {
            max_history: settings.number("max_history") as f32,
            visibility_passes: settings.number("visibility_passes") as u32,
            reflection_roughness: settings.number("reflection_roughness") as f32,
        }
    }

    fn clamped(self) -> Self {
        Self {
            max_history: self.max_history.clamp(MIN_HISTORY, 1024.0),
            visibility_passes: self.visibility_passes.clamp(1, SPATIAL_ITERATIONS as u32),
            reflection_roughness: self.reflection_roughness.clamp(0.1, 1.0),
        }
    }
}

/// The denoiser as a feature: it registers itself with the frame's
/// denoiser contract.
pub struct DenoiseFeature;

impl Feature for DenoiseFeature {
    fn id(&self) -> &'static str {
        "helio.denoise"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.denoiser(denoiser());
    }
}

/// The denoiser with the filter run at every pixel, also where nothing it reads
/// differs (module docs, "Tiles" and "Cost"): what a test holds [`denoiser`]'s
/// result against.
#[doc(hidden)]
pub fn denoiser_without_shortcuts() -> Denoiser {
    Denoiser {
        filter: Arc::new(|build, signal| filter(build, signal, false)),
        ..denoiser()
    }
}

/// The denoiser this crate registers (a test or a host without features
/// offers it with `denoise::offer`).
pub fn denoiser() -> Denoiser {
    Denoiser {
        name: "helio",
        supports: Arc::new(|_, signal| {
            matches!(
                signal.kind,
                SignalKind::Irradiance | SignalKind::Radiance(_) | SignalKind::Visibility { .. }
            )
        }),
        filter: Arc::new(|build, signal| filter(build, signal, true)),
    }
}

fn settings(env: &BuildEnv<'_>) -> DenoiseSettings {
    env.setting::<DenoiseSettings>()
        .copied()
        .unwrap_or_default()
        .clamped()
}

fn filter(build: &mut NodeBuild<'_, '_>, signal: &Signal, shortcuts: bool) -> Result<(), String> {
    // The guides, history and where each pixel was are the frame's.
    if !history::request(build, Need::Pixels)? {
        return Err("the denoiser reads the frame's history, which no publisher offers".into());
    }
    let (device, queue, settings) = (build.env.device, build.env.queue, settings(build.env));
    match signal.kind {
        SignalKind::Irradiance | SignalKind::Visibility { .. } => build.graph.add_pass(Box::new(
            DenoisePass::new(device, queue, *signal, settings, shortcuts),
        )),
        SignalKind::Radiance(_) => build.graph.add_pass(Box::new(RadianceDenoisePass::new(
            device, queue, *signal, settings,
        ))),
    }
    Ok(())
}

/// What a test or a tool reads back of one signal's denoiser: the active
/// view's textures, as its last filtered frame left them. The pass offers it
/// under [`probe`].
#[derive(Clone, Default)]
pub struct DenoiseProbe {
    textures: Arc<Mutex<Option<([wgpu::Texture; 3], [wgpu::Texture; 2])>>>,
    /// Whether M is a filtered history's (`held_pack` in irradiance.wgsl).
    fed_back: bool,
}

impl DenoiseProbe {
    /// `[A, B, M]` (A and B are the outputs; M, or the temporal result's A
    /// (`Rgba16Float`), holds the history's length: [`Self::length`]) and the
    /// outputs `[out0, out1]`. Outputs that are not the history are shared
    /// (module docs): a pass after their last reader may write over them.
    pub fn textures(&self) -> Option<([wgpu::Texture; 3], [wgpu::Texture; 2])> {
        self.textures.lock().unwrap().clone()
    }

    /// The history's length in `texel` of [`Self::textures`]' third, whose
    /// format is `format`.
    pub fn length(&self, format: wgpu::TextureFormat, texel: [f32; 4]) -> f32 {
        if format == HALF {
            // (-1: no light.)
            texel[3].max(0.0)
        } else if self.fed_back {
            // The upper half float: 0, or a normal one.
            let bits = texel[0].to_bits() >> 16;
            if bits == 0 {
                return 0.0;
            }
            f32::from_bits((bits << 13) + ((127 - 15) << 23))
        } else {
            texel[0]
        }
    }
}

/// The handle to the irradiance or visibility signal `name`'s
/// [`DenoiseProbe`] (`graph.offered(probe(name))`).
pub fn probe(name: &str) -> Contract<Value<DenoiseProbe>> {
    Contract::<Value<DenoiseProbe>>::value(
        helio_frame_api::static_name(&format!("{name}_denoise_probe")),
        "helio.denoise.probe",
    )
}

/// The GPU scope of signal `signal`'s stage `stage`: a frame denoises several
/// signals, whose costs differ.
fn stage_scope(signal: &str, stage: &str) -> &'static str {
    helio_frame_api::static_name(&format!("Denoise {signal}: {stage}"))
}

/// The rounding every stored state goes through (`shaders/half_unbiased.wgsl`).
pub const HALF_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use denoise_half", "../shaders/half_unbiased.wgsl");

/// The snippets `irradiance.wgsl` is built with.
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 8] = [
    history::SNIPPET,
    history::SURFACE_STOPS_SNIPPET,
    history::SURFACE_SEEN_SNIPPET,
    denoise::IRRADIANCE_SNIPPET,
    denoise::VISIBILITY_SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
    helio_frame_api::sampling::HALF_SNIPPET,
    HALF_SNIPPET,
];

/// `DenoiseParams` (irradiance.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    view_x: [f32; 4],
    view_y: [f32; 4],
    view_rotation: [f32; 16],
    proj_zw: [f32; 4],
    size: [u32; 2],
    traced: [u32; 2],
    frame: u32,
    primed: u32,
    max_history: f32,
    pixel_scale: f32,
    penumbra_scale: f32,
    roughest: f32,
    _pad: [f32; 2],
}

/// The pipeline constants both shaders take from `signal`: what it says never
/// changes from frame to frame, so the compiler drops the branches and the
/// loops it does not need.
fn signal_constants(signal: &Signal) -> [(&'static str, f64); 2] {
    [
        ("DENOISE_SIDE", f64::from(signal.block.side())),
        ("DENOISE_CONFIDENCE", f64::from(u8::from(signal.confidence))),
    ]
}

const PARAMS_BYTES: u64 = std::mem::size_of::<Params>() as u64;

/// View-space x and y of projection `p` (column-major) as the shaders read
/// them: `[a, b, c, d]` with `ndc * (a * depth + b) + c * depth + d`. The
/// first two rows of `p` solved for x and y at a known view depth, for a
/// perspective, an off-axis and an orthographic projection alike; the inverse
/// matrix and its divide a texel would give the same point for four times the
/// arithmetic, at every tap and every step between two taps.
fn view_from_ndc(p: &[f32; 16]) -> [[f32; 4]; 2] {
    [0, 1].map(|axis| {
        let at = |i: usize| f64::from(p[i]);
        let scale = at(5 * axis);
        [-at(11), at(15), at(8 + axis), -at(12 + axis)].map(|v| (v / scale) as f32)
    })
}

impl Params {
    /// The frame's parameters for `signal` in the view `ctx` prepares
    /// (`primed`: its history is there).
    fn of(ctx: &PrepareContext, signal: &Signal, settings: &DenoiseSettings, primed: bool) -> Self {
        let camera = ctx.camera_data;
        let size = [ctx.width.max(1), ctx.height.max(1)];
        let p = camera.proj;
        let [view_x, view_y] = view_from_ndc(&p);
        // The view matrix's rotation alone (frame space to view space).
        let v = camera.view;
        let lobe_estimate = matches!(signal.kind, SignalKind::Radiance(RadianceSample::Lobe));
        let penumbra_scale = signal
            .angular_radius()
            .map_or(0.0, |alpha| 2.0 * alpha.clamp(0.0, 1.56).tan());
        Self {
            view_x,
            view_y,
            view_rotation: [
                v[0], v[1], v[2], 0.0, v[4], v[5], v[6], 0.0, v[8], v[9], v[10], 0.0, 0.0, 0.0,
                0.0, 1.0,
            ],
            // P[2][2], P[2][3], P[3][2], P[3][3] (column-major).
            proj_zw: [p[10], p[11], p[14], p[15]],
            size,
            traced: signal.traced_size(size),
            frame: ctx.frame_num as u32,
            primed: u32::from(primed),
            max_history: settings.max_history,
            // A pixel's width a metre of view depth (the projection's
            // vertical scale: 2 / (P[1][1] h)).
            pixel_scale: 2.0 / (p[5].abs().max(1e-12) * size[1] as f32),
            penumbra_scale,
            roughest: if lobe_estimate {
                1.0
            } else {
                settings.reflection_roughness.min(signal.roughest())
            },
            _pad: [0.0; 2],
        }
    }
}

/// Iterations of the spatial stage (steps of s and 2s blocks).
const SPATIAL_ITERATIONS: usize = 2;

const HALF: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const LENGTHS: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const LENGTH: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;
const TILE: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

/// The shape of every texture of the denoiser, so that any signal's can serve
/// any other's (copies: tests read the outputs and lengths back).
fn texture_desc(
    label: &'static str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
) -> TransientTextureDesc {
    TransientTextureDesc {
        label,
        size: size.map(|s| s.max(1)),
        format,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
    }
}

/// The keys of the textures that live within one signal's pass: the outputs' B
/// of a visibility, the temporal A and B of a filtered history, the records
/// (A, B, N) and the tiles.
const SCRATCH_OUTPUT_B: &str = "denoise.output_b";
const SCRATCH_TEMPORAL: [&str; 2] = ["denoise.temporal_a", "denoise.temporal_b"];
const SCRATCH_RECORDS: [[&str; 3]; 3] = [
    [
        "denoise.records0_a",
        "denoise.records0_b",
        "denoise.records0_n",
    ],
    [
        "denoise.records1_a",
        "denoise.records1_b",
        "denoise.records1_n",
    ],
    [
        "denoise.records2_a",
        "denoise.records2_b",
        "denoise.records2_n",
    ],
];
const SCRATCH_TILES: [&str; 2] = ["denoise.tiles", "denoise.tiles_around"];

/// What one view keeps for its next frame.
struct Targets {
    size: [u32; 2],
    /// The signal's outputs (internal size) where they are its history
    /// (`Signal::filtered_history`): A (a, Co / Y, Cg / Y, samples' worth), B
    /// (b, 1 / hit).
    outputs: Option<[TransientTexture; 2]>,
    /// Otherwise the temporal result, the same layout: two, of which the
    /// temporal stage reads the last frame's and writes the other.
    temporal: Option<[[TransientTexture; 2]; 2]>,
    /// M (length), two, one read and the other written (1x1 where A holds it,
    /// [`holds_lengths`]).
    lengths: [TransientTexture; 2],
    /// The one of `lengths` (and of `temporal`) the last frame wrote.
    latest: usize,
    /// The frame the history was written in.
    written: Option<u64>,
}

impl Targets {
    fn new(device: &wgpu::Device, size: [u32; 2], signal: &Signal) -> Self {
        let visibility = matches!(signal.kind, SignalKind::Visibility { .. });
        let texture = |label, size, format| texture_desc(label, size, format).create(device);
        // Visibility signals carry their colour and `1 / blocker distance` in A alone;
        // allocate 1x1 dummy B textures (~8 B each) so unused B bindings never
        // alias `dummy_half` across read and write usages in the same pass.
        let b_size = if visibility { [1, 1] } else { size };
        // Nor do lengths that A holds already (irradiance.wgsl, "Layouts").
        let m_size = if holds_lengths(signal) { size } else { [1, 1] };
        let outputs = signal.filtered_history.then(|| {
            [
                texture("Denoise output A", size, HALF),
                texture("Denoise output B", b_size, HALF),
            ]
        });
        let temporal = (!signal.filtered_history).then(|| {
            std::array::from_fn(|_| {
                [
                    texture("Denoise temporal A", size, HALF),
                    texture("Denoise temporal B", b_size, HALF),
                ]
            })
        });
        let lengths = [
            texture("Denoise lengths A", m_size, LENGTHS),
            texture("Denoise lengths B", m_size, LENGTHS),
        ];
        Self {
            size,
            outputs,
            temporal,
            lengths,
            latest: 0,
            written: None,
        }
    }
}

/// Whether `signal`'s history keeps its length apart from its A
/// (`DENOISE_LENGTHS` in irradiance.wgsl).
fn holds_lengths(signal: &Signal) -> bool {
    matches!(signal.kind, SignalKind::Visibility { .. }) || signal.filtered_history
}

struct View {
    id: u32,
    used: u64,
    /// The view's latest frame, whether or not its signal came.
    frame: Option<u64>,
    size: [u32; 2],
    targets: Option<Targets>,
}

/// Views a denoiser keeps history for at once.
const MAX_VIEWS: usize = 8;

/// Frames an inactive view (closed tab or skipped visibility slot) keeps its
/// allocated GPU targets before eviction releases VRAM.
pub(crate) const IDLE_VIEW_FRAMES: u64 = 60;

struct Kernels {
    shared_layout: wgpu::BindGroupLayout,
    temporal_layout: wgpu::BindGroupLayout,
    tiles_layout: wgpu::BindGroupLayout,
    records_layout: wgpu::BindGroupLayout,
    spatial_layout: wgpu::BindGroupLayout,
    reconstruct_layout: wgpu::BindGroupLayout,
    temporal: wgpu::ComputePipeline,
    /// The tiles' stage (a signal with tiles).
    tiles: Option<wgpu::ComputePipeline>,
    records: wgpu::ComputePipeline,
    spatial: wgpu::ComputePipeline,
    reconstruct: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    /// A uniform each spatial iteration (its index), written once.
    iterations: Vec<wgpu::Buffer>,
    /// Shared `1x1` zeroed `Rgba16Float` texture for absent `signal1` /
    /// `visibility_scale` reads.
    _dummy_half: wgpu::Texture,
    dummy_half_view: wgpu::TextureView,
}

impl Kernels {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        signal: &Signal,
        shortcuts: bool,
        tiles: bool,
    ) -> Self {
        let visibility = matches!(signal.kind, SignalKind::Visibility { .. });
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let tile = |binding| wgpu::BindGroupLayoutEntry {
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            ..texture(binding)
        };
        let storage = |binding, format| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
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
            "Denoise shared",
            &[
                texture(0),
                texture(1),
                texture(2),
                uniform(3),
                texture(4),
                face(5),
            ],
        );
        let temporal_layout = layout(
            "Denoise temporal",
            &[
                texture(0),
                texture(1),
                texture(2),
                texture(3),
                texture(4),
                storage(5, HALF),
                storage(6, HALF),
                storage(7, LENGTHS),
                storage(29, TILE),
            ],
        );
        let tiles_layout = layout("Denoise tiles", &[storage(29, TILE), tile(30)]);
        let records_layout = layout(
            "Denoise records",
            &[
                texture(8),
                texture(9),
                texture(10),
                storage(11, HALF),
                storage(12, HALF),
                storage(13, LENGTH),
            ],
        );
        let spatial_layout = layout(
            "Denoise spatial",
            &[
                texture(14),
                texture(15),
                texture(16),
                storage(17, HALF),
                storage(18, HALF),
                storage(19, LENGTH),
                uniform(20),
                tile(30),
                texture(31),
            ],
        );
        let reconstruct_layout = layout(
            "Denoise reconstruct",
            &[
                texture(21),
                texture(22),
                texture(23),
                texture(24),
                texture(25),
                storage(26, HALF),
                storage(27, HALF),
                texture(28),
                tile(30),
            ],
        );
        let module = helio_core::shader::module_with(
            device,
            "Denoise irradiance",
            helio_core::include_wgsl!("../shaders/irradiance.wgsl"),
            &SNIPPETS,
        );
        let [side, confidence] = signal_constants(signal);
        let constants = [
            side,
            confidence,
            ("DENOISE_CHANGE", f64::from(u8::from(signal.change))),
            (
                "DENOISE_LENGTHS",
                f64::from(u8::from(holds_lengths(signal))),
            ),
            ("DENOISE_VISIBILITY", f64::from(u8::from(visibility))),
            ("DENOISE_EVEN", f64::from(u8::from(shortcuts))),
            ("DENOISE_TILES", f64::from(u8::from(tiles))),
        ];
        let pipeline = |entry: &str, stage: &wgpu::BindGroupLayout| {
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(
                        &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some(entry),
                            bind_group_layouts: &[Some(&shared_layout), Some(stage)],
                            immediate_size: 0,
                        }),
                    ),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        // All of it is written before it is read.
                        zero_initialize_workgroup_memory: false,
                    },
                    cache: None,
                },
            )
        };
        let dummy_half = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Denoise dummy half"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HALF,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        helio_core::upload::write_texture(
            queue,
            wgpu::TexelCopyTextureInfo {
                texture: &dummy_half,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 8],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let dummy_half_view = dummy_half.create_view(&Default::default());
        let buffer = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let iterations: Vec<_> = (0..SPATIAL_ITERATIONS)
            .map(|i| {
                let b = buffer("Denoise iteration", 16);
                helio_core::upload::write_buffer(
                    queue,
                    &b,
                    0,
                    bytemuck::cast_slice(&[i as u32, 0, 0, 0]),
                );
                b
            })
            .collect();
        Self {
            temporal: pipeline(
                if tiles { "temporal_tiles" } else { "temporal" },
                &temporal_layout,
            ),
            tiles: tiles.then(|| pipeline("tiles", &tiles_layout)),
            records: pipeline("records", &records_layout),
            spatial: pipeline("spatial", &spatial_layout),
            reconstruct: pipeline("reconstruct", &reconstruct_layout),
            shared_layout,
            temporal_layout,
            tiles_layout,
            records_layout,
            spatial_layout,
            reconstruct_layout,
            params: buffer("Denoise params", PARAMS_BYTES),
            iterations,
            _dummy_half: dummy_half,
            dummy_half_view,
        }
    }
}

/// The denoiser's passes for one signal (module docs): one pass, its stages
/// dispatches of their own, each under a GPU scope (`Denoise <signal>: temporal`,
/// `...: tiles`, `...: records`, `...: spatial`, `...: reconstruct`).
pub struct DenoisePass {
    decls: Vec<PortDecl>,
    io: DenoisePorts,
    probe: DenoiseProbe,
    signal: Signal,
    visibility: bool,
    settings: DenoiseSettings,
    kernels: Kernels,
    views: Mutex<Vec<View>>,
    active: Option<usize>,
    cache: helio_core::gpu_cache::GpuCache,
}

/// What one signal's pass reads and writes: the signal's inputs, the
/// frame's history, and its filtered outputs.
#[derive(Clone, Copy)]
struct DenoisePorts {
    signal0: Opt<Texture>,
    signal1: Opt<Texture>,
    pixels: Opt<Texture>,
    depth: Opt<Texture>,
    normal: Opt<Texture>,
    face: Opt<Texture>,
    out0: Port<Texture>,
    /// `None` for a visibility, which has one output.
    out1: Option<Port<Texture>>,
    probe: Port<Value<DenoiseProbe>>,
}

impl DenoisePorts {
    fn declare(io: &mut Io, signal: &Signal, visibility: bool) -> Self {
        let read = |io: &mut Io, c: Contract<Texture>| io.maybe(c.name, c);
        let write = |io: &mut Io, c: Contract<Texture>| io.publish(c.name, c);
        Self {
            signal0: read(io, signal.input(0)),
            signal1: read(io, signal.input(1)),
            pixels: read(io, history::PIXELS),
            depth: read(io, history::DEPTH),
            normal: read(io, history::NORMAL),
            face: read(io, history::FACE),
            out0: write(io, signal.output(0)),
            out1: (!visibility).then(|| write(io, signal.output(1))),
            probe: io.offer("probe", probe(signal.name)),
        }
    }
}

impl DenoisePass {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        signal: Signal,
        settings: DenoiseSettings,
        shortcuts: bool,
    ) -> Self {
        let visibility = matches!(signal.kind, SignalKind::Visibility { .. });
        // The records are the pixels, and the history is not what is skipped.
        let tiles = shortcuts && visibility && signal.block.side() == 1 && !signal.filtered_history;
        let mut declare = Io::default();
        let io = DenoisePorts::declare(&mut declare, &signal, visibility);
        Self {
            decls: declare.into_ports(),
            io,
            probe: DenoiseProbe {
                fed_back: signal.filtered_history && !visibility,
                ..Default::default()
            },
            signal,
            visibility,
            settings,
            kernels: Kernels::new(device, queue, &signal, shortcuts, tiles),
            views: Mutex::new(Vec::new()),
            active: None,
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }
}

fn texture_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

impl RenderPass for DenoisePass {
    /// A history fills in `max_history` frames, and a pixel's own sample
    /// comes once a block's side squared: three histories settle it.
    fn settling_frames(&self) -> u32 {
        3 * self.settings.max_history.ceil() as u32
    }

    fn name(&self) -> &'static str {
        "Denoise"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn offer(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.io.probe, self.probe.clone());
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::graph::RenderSize) {
        *self.probe.textures.lock().unwrap() = None;
        for view in self.views.get_mut().unwrap() {
            view.targets = None;
        }
    }

    /// Its signal stopped: `prepare` and `execute` no longer run to age
    /// anything out, so every view's textures go now. It joins again with a
    /// history that starts over.
    fn on_leave(&mut self, _device: &wgpu::Device) {
        *self.probe.textures.lock().unwrap() = None;
        self.views.get_mut().unwrap().clear();
        self.active = None;
        self.cache = helio_core::gpu_cache::GpuCache::new();
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let id = ctx.camera_data.jitter_frame[3].to_bits();
        let size = [ctx.width.max(1), ctx.height.max(1)];
        let views = self.views.get_mut().unwrap();
        // Evict idle views (closed/background editor tabs and inactive
        // visibility slots) so their VRAM is returned promptly.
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
                    frame: None,
                    size,
                    targets: None,
                });
                views.len() - 1
            }
        };
        views[index].size = size;
        if views[index]
            .targets
            .as_ref()
            .is_some_and(|t| t.size != size)
        {
            views[index].targets = None;
        }
        self.active = Some(index);
        // `history::PIXELS` leads one frame of the view back. A history written
        // before that (the signal's producer paused) is of other places and,
        // after a longer pause, of light long gone.
        let previous = views[index].frame.replace(ctx.frame_num);
        let primed =
            previous.is_some() && views[index].targets.as_ref().and_then(|t| t.written) == previous;
        let params = Params::of(ctx, &self.signal, &self.settings, primed);
        ctx.write_buffer(&self.kernels.params, 0, bytemuck::bytes_of(&params));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let (Some(signal0), Some(pixels), Some(depth), Some(normal), Some(face)) = (
            ctx.try_view(self.io.signal0),
            ctx.try_view(self.io.pixels),
            ctx.try_view(self.io.depth),
            ctx.try_view(self.io.normal),
            ctx.try_view(self.io.face),
        ) else {
            // The producer or the history wrote nothing this frame: the
            // signal's own history starts over with its next frame.
            return Ok(());
        };
        let signal1_opt = ctx.try_view(self.io.signal1);
        let signal1 = if self.visibility {
            &self.kernels.dummy_half_view
        } else {
            let Some(s1) = signal1_opt.as_ref() else {
                return Ok(());
            };
            s1
        };
        let visibility_scale = if self.visibility {
            signal1_opt
                .as_ref()
                .unwrap_or(&self.kernels.dummy_half_view)
        } else {
            &self.kernels.dummy_half_view
        };
        let k = &self.kernels;
        let mut views = self.views.lock().unwrap();
        let Some(entry) = self.active.and_then(|i| views.get_mut(i)) else {
            return Ok(());
        };
        entry.used = ctx.frame_num;
        let size = entry.size;
        let targets = entry
            .targets
            .get_or_insert_with(|| Targets::new(ctx.device, size, &self.signal));
        // What lives only within the frame, shared between the signals.
        let traced = self.signal.traced_size(targets.size);
        let visibility = self.visibility;
        let pool = ctx.transient_buffers;
        let take = |key: &'static str, size: [u32; 2], format| {
            pool.acquire_texture(ctx.device, key, texture_desc("Denoise", size, format))
        };
        let b_size = if visibility { [1, 1] } else { targets.size };
        let outputs = match &targets.outputs {
            Some(history) => history.clone(),
            None => {
                let lease = |port, size| {
                    ctx.lease_texture(port, texture_desc("Denoise output", size, HALF))
                };
                [
                    lease(self.io.out0, targets.size),
                    match self.io.out1 {
                        Some(out1) => lease(out1, targets.size),
                        None => take(SCRATCH_OUTPUT_B, b_size, HALF),
                    },
                ]
            }
        };
        let temporal_scratch = targets.temporal.is_none().then(|| {
            [
                take(SCRATCH_TEMPORAL[0], targets.size, HALF),
                take(SCRATCH_TEMPORAL[1], b_size, HALF),
            ]
        });
        // The blocks' records first (none for a signal traced at every pixel:
        // its pixels are its records), then the spatial stage's ping-pong.
        let b_traced = if visibility { [1, 1] } else { traced };
        let n_traced = if visibility { traced } else { [1, 1] };
        let sets = if self.signal.block.side() == 1 { 2 } else { 3 };
        let record_sets: Vec<[TransientTexture; 3]> = SCRATCH_RECORDS[..sets]
            .iter()
            .map(|[a, b, n]| {
                [
                    take(a, traced, HALF),
                    take(b, b_traced, HALF),
                    take(n, n_traced, LENGTH),
                ]
            })
            .collect();
        // What each tile holds, and the tiles around it (1x1 for a signal
        // without tiles).
        let tile_size = if k.tiles.is_some() {
            targets.size.map(|s| s.div_ceil(8))
        } else {
            [1, 1]
        };
        let tile_textures = SCRATCH_TILES.map(|key| take(key, tile_size, TILE));
        self.cache.end_frame();
        let device = ctx.device;
        let group = |layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry<'_>]| {
            self.cache.bind_group(
                device,
                &wgpu::BindGroupDescriptor {
                    label: Some("Denoise"),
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
                texture_entry(4, visibility_scale),
                texture_entry(5, &face),
            ],
        );
        // What the next frame reads: the temporal result, or the outputs
        // (module docs, stage 4).
        let latest = targets.latest;
        let ([ha, hb], [ta, tb]) = match (&targets.temporal, &temporal_scratch) {
            (Some(two), _) => (&two[latest], &two[latest ^ 1]),
            (None, Some(one)) => (&outputs, one),
            (None, None) => unreachable!("taken above where the view keeps none"),
        };
        let [ha, hb, ta, tb] = [ha, hb, ta, tb].map(|t| &t.view);
        let (hm, tm) = (
            &targets.lengths[latest].view,
            &targets.lengths[latest ^ 1].view,
        );
        let [oa, ob] = [&outputs[0].view, &outputs[1].view];
        let temporal = group(
            &k.temporal_layout,
            &[
                texture_entry(0, &signal0),
                texture_entry(1, signal1),
                texture_entry(2, ha),
                texture_entry(3, hb),
                texture_entry(4, hm),
                texture_entry(5, ta),
                texture_entry(6, tb),
                texture_entry(7, tm),
                texture_entry(29, &tile_textures[0].view),
            ],
        );
        let [holds, around] = [&tile_textures[0].view, &tile_textures[1].view];
        let record_views: Vec<[&wgpu::TextureView; 3]> = record_sets
            .iter()
            .map(|set| [&set[0].view, &set[1].view, &set[2].view])
            .collect();
        let tiles = k.tiles.as_ref().map(|pipeline| {
            let entries = [texture_entry(29, around), texture_entry(30, holds)];
            (pipeline, group(&k.tiles_layout, &entries))
        });
        // The records: the blocks' (a pass of their own), or the pixels'
        // temporal result itself.
        let (records, ping, pong) = if record_views.len() == 3 {
            let [ra, rb, rn] = record_views[0];
            let g = group(
                &k.records_layout,
                &[
                    texture_entry(8, ta),
                    texture_entry(9, tb),
                    texture_entry(10, tm),
                    texture_entry(11, ra),
                    texture_entry(12, rb),
                    texture_entry(13, rn),
                ],
            );
            (Some(g), 1, 2)
        } else {
            (None, 0, 1)
        };
        let first: [&wgpu::TextureView; 3] = if records.is_some() {
            record_views[0]
        } else {
            [ta, tb, tm]
        };
        // What says a record's length: a visibility's N, or the temporal
        // result's A at the records.
        let lengths = |n| if self.visibility { n } else { first[0] };
        let iteration =
            |i: usize, input: [&wgpu::TextureView; 3], output: [&wgpu::TextureView; 3]| {
                group(
                    &k.spatial_layout,
                    &[
                        texture_entry(14, input[0]),
                        texture_entry(15, input[1]),
                        texture_entry(16, input[2]),
                        texture_entry(17, output[0]),
                        texture_entry(18, output[1]),
                        texture_entry(19, output[2]),
                        buffer_entry(20, &k.iterations[i]),
                        texture_entry(30, around),
                        texture_entry(31, tm),
                    ],
                )
            };
        let [pa, pb, pn] = record_views[ping];
        let spatial = [
            iteration(
                0,
                [first[0], first[1], lengths(first[2])],
                record_views[ping],
            ),
            iteration(1, [pa, pb, lengths(pn)], record_views[pong]),
        ];
        // A visibility may be left as the first iteration has it.
        let passes = if self.visibility {
            self.settings.visibility_passes as usize
        } else {
            SPATIAL_ITERATIONS
        };
        let [fa, fb, fn_] = record_views[if passes == 1 { ping } else { pong }];
        let reconstruct = group(
            &k.reconstruct_layout,
            &[
                texture_entry(21, ta),
                texture_entry(22, tb),
                texture_entry(23, tm),
                texture_entry(24, fa),
                texture_entry(25, fb),
                texture_entry(26, oa),
                texture_entry(27, ob),
                texture_entry(28, fn_),
                texture_entry(30, around),
            ],
        );
        let pixel_groups = [targets.size[0].div_ceil(8), targets.size[1].div_ceil(8)];
        let traced = self.signal.traced_size(targets.size);
        let traced_groups = [traced[0].div_ceil(8), traced[1].div_ceil(8)];
        let mut cmds = ctx.graphics_cmds();
        let stage = |cmds: &mut helio_core::CommandRecorder<'_>,
                     ctx: &mut PassContext,
                     name: &str,
                     pipeline: &wgpu::ComputePipeline,
                     group: &wgpu::BindGroup,
                     groups: [u32; 2]| {
            let scope = stage_scope(self.signal.name, name);
            ctx.begin_gpu_scope(cmds, scope);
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
            ctx.end_gpu_scope(cmds, scope);
        };
        stage(
            &mut cmds,
            ctx,
            "temporal",
            &k.temporal,
            &temporal,
            pixel_groups,
        );
        if let Some((pipeline, group)) = &tiles {
            stage(
                &mut cmds,
                ctx,
                "tiles",
                pipeline,
                group,
                pixel_groups.map(|g| g.div_ceil(8)),
            );
        }
        if let Some(records) = &records {
            stage(
                &mut cmds,
                ctx,
                "records",
                &k.records,
                records,
                traced_groups,
            );
        }
        for group in &spatial[..passes] {
            stage(&mut cmds, ctx, "spatial", &k.spatial, group, traced_groups);
        }
        stage(
            &mut cmds,
            ctx,
            "reconstruct",
            &k.reconstruct,
            &reconstruct,
            pixel_groups,
        );
        targets.written = Some(ctx.frame_num);
        targets.latest = latest ^ 1;
        let length = match &targets.temporal {
            Some(two) if !holds_lengths(&self.signal) => &two[targets.latest][0],
            _ => &targets.lengths[targets.latest],
        };
        let out = [&outputs[0].texture, &outputs[1].texture].map(Clone::clone);
        let textures = (
            [out[0].clone(), out[1].clone(), length.texture.clone()],
            out,
        );
        // All of it is recorded: the next signal may write over the rest.
        for key in [SCRATCH_OUTPUT_B]
            .iter()
            .chain(&SCRATCH_TEMPORAL)
            .chain(SCRATCH_RECORDS.iter().flatten())
            .chain(&SCRATCH_TILES)
        {
            pool.release_texture(*key);
        }
        drop(views);
        ctx.publish_view(self.io.out0, &outputs[0].view);
        if let Some(out1) = self.io.out1 {
            ctx.publish_view(out1, &outputs[1].view);
        }
        *self.probe.textures.lock().unwrap() = Some(textures);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) -> wgpu::naga::Module {
        let text = helio_core::shader::resolve_with(source, &SNIPPETS);
        let module = wgpu::naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        module
    }

    #[test]
    fn the_radiance_shader_validates_over_the_same_params() {
        let text = helio_core::shader::resolve_with(
            include_str!("../shaders/radiance.wgsl"),
            &radiance::SNIPPETS,
        );
        let module = wgpu::naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        let mut layouter = wgpu::naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (handle, _) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("DenoiseParams"))
            .unwrap();
        assert_eq!(u64::from(layouter[handle].size), PARAMS_BYTES);
    }

    #[test]
    fn the_shader_validates_and_its_params_have_their_size() {
        let module = validate(include_str!("../shaders/irradiance.wgsl"));
        let mut layouter = wgpu::naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (handle, _) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("DenoiseParams"))
            .unwrap();
        assert_eq!(u64::from(layouter[handle].size), PARAMS_BYTES);
    }

    /// The shaders' view-space point is the inverse projection's, for a
    /// jittered perspective (a finite and an infinite far plane), an off-axis
    /// one (a headset's eye) and an orthographic view.
    #[test]
    fn a_view_point_is_the_inverse_projection_s() {
        let jitter = glam::DMat4::from_translation(glam::DVec3::new(3.1e-4, -2.2e-4, 0.0));
        let projections = [
            jitter
                * glam::dcamera::rh::proj::directx::perspective_infinite_reverse(
                    1.0,
                    16.0 / 9.0,
                    0.05,
                ),
            jitter * glam::dcamera::rh::proj::directx::perspective(0.6, 2.1, 500.0, 0.1),
            glam::dcamera::rh::proj::directx::frustum(-0.12, 0.07, -0.06, 0.09, 0.1, 400.0),
            jitter
                * glam::dcamera::rh::proj::directx::orthographic(
                    -30.0, 26.0, -11.0, 17.0, 200.0, 0.1,
                ),
        ];
        for proj in projections {
            let [kx, ky] =
                view_from_ndc(&proj.to_cols_array().map(|v| v as f32)).map(|k| k.map(f64::from));
            for (x, y, depth) in [(0.0, 0.0, 1.0), (-0.9, 0.7, 3.5), (0.99, -0.99, 150.0)] {
                let of = |k: [f64; 4], ndc: f64| ndc * (k[0] * depth + k[1]) + k[2] * depth + k[3];
                let point = glam::DVec3::new(of(kx, x), of(ky, y), -depth);
                let back = proj.project_point3(point);
                assert!((back.x - x).abs() < 1e-5, "{proj}: {} for {x}", back.x);
                assert!((back.y - y).abs() < 1e-5, "{proj}: {} for {y}", back.y);
            }
        }
    }

    #[test]
    fn host_defaults_are_the_default_settings() {
        let host = DenoiseSettings::from_settings(&DENOISE.defaults());
        assert_eq!(host, DenoiseSettings::default());
    }

    #[test]
    fn a_pass_that_leaves_keeps_no_view_and_no_probe_texture() {
        let (device, queue) = wgpu::Device::noop(&Default::default());
        let signal =
            Signal::visibility("test_vis", helio_frame_api::denoise::TraceBlock::Four, 0.01);
        let mut pass = DenoisePass::new(&device, &queue, signal, Default::default(), true);
        let targets = Targets::new(&device, [64, 64], &signal);
        let t = targets.lengths[0].texture.clone();
        *pass.probe.textures.lock().unwrap() =
            Some(([t.clone(), t.clone(), t.clone()], [t.clone(), t]));
        pass.views.get_mut().unwrap().push(View {
            id: 0,
            used: 1,
            frame: Some(1),
            size: [64, 64],
            targets: Some(targets),
        });
        pass.active = Some(0);
        pass.on_leave(&device);
        assert!(pass.views.get_mut().unwrap().is_empty());
        assert!(pass.active.is_none());
        assert!(pass.probe.textures().is_none());
    }

    #[test]
    fn the_visibility_pipeline_specializes_without_extra_b_targets() {
        let (device, _queue) = wgpu::Device::noop(&Default::default());
        let signal =
            Signal::visibility("test_vis", helio_frame_api::denoise::TraceBlock::Four, 0.01);
        // Only the history stays with the view: two lengths and the temporal
        // result's two A and B, where a visibility's B are 1x1 dummies.
        let targets = Targets::new(&device, [64, 64], &signal);
        assert!(targets.outputs.is_none());
        let temporal = targets.temporal.as_ref().unwrap();
        assert!(temporal.iter().all(|[_, b]| b.texture.width() == 1));
        // The outputs where they are the history.
        let signal = Signal::irradiance("test_gi", helio_frame_api::denoise::TraceBlock::Four)
            .with_filtered_history();
        let targets = Targets::new(&device, [64, 64], &signal);
        assert!(targets.outputs.is_some() && targets.temporal.is_none());
    }
}
