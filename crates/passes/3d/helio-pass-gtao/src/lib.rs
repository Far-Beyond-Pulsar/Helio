//! Ground-truth ambient occlusion: the frame's `indirect_occlusion` texture
//! (`helio_frame_api::lighting::indirect_occlusion`), from the depth and
//! normals of the G-buffer alone.
//!
//! It adds the occlusion the indirect diffuse cannot resolve: the creases,
//! contacts and clumps finer than a probe grid, the bark's grooves, the
//! shade between two blades of a clump. The G-buffer is the same whoever
//! drew a surface (classic meshes, virtual geometry, impostors, foliage), so
//! the term has no kind in it: a surface that has an occlusion of its own
//! (`gbuffer_own_occlusion`) gets none, and every other pixel is found by
//! the depth it wrote.
//!
//! **Stages** (`shaders/gtao.wgsl`):
//!
//! 1. `trace`, one texel per 2x2 pixels (half resolution): the horizon
//!    search of Jimenez, Wu, Pesce and Jarabo (2016, "Practical Real-Time
//!    Strategies for Accurate Indirect Occlusion", GTAO): along `slices`
//!    directions through the pixel, `steps` depth samples to each side, the
//!    horizons found are integrated over the cosine-weighted hemisphere in
//!    closed form, with the bent normal (the mean open direction). The slice
//!    angles and the step offsets are rotated per pixel and per frame
//!    (interleaved gradient noise, Jimenez 2014), so what a frame leaves
//!    unsampled the next one finds. The estimate is folded into the pixel's
//!    history where the frame's reprojection
//!    (`helio_frame_api::history::REPROJECTION`) says the surface was: the
//!    history's taps are kept where their stored depth is the surface's
//!    (the history's own depth and slope tolerances), the blend weight is
//!    one over the frames the history holds (capped by
//!    [`MAX_HISTORY`]), and a pixel with no history starts over.
//! 2. `resolve`, a pixel of the internal resolution: a bilateral filter
//!    (the 3x3 texels around it, a tent over their distance, stopped by
//!    depth and by normal) writes the texture the lighting reads. Where no
//!    texel holds the pixel's surface the nearest texel's estimate stands.
//!
//! **Thin surfaces** (leaf cards, blades): a horizon that drops behind a
//! sample falls back toward it by [`THIN_OCCLUDER`] of the drop (an occluder
//! narrower than the search does not hide what is behind it; XeGTAO's
//! thin occluder compensation), more for a two-sided receiver, whose normal
//! is the one that faces the eye and whose occlusion is halved (it is lit
//! from both sides, so half of the hemisphere's occluders sit on the side
//! whose light it also takes through itself).
//!
//! **No occluder darkens a surface twice.** The radius is capped by the
//! distance at which the frame's indirect diffuse resolves occlusion
//! (`indirect_occlusion::distance`: probes offer twice their spacing); where
//! that is under [`MIN_RADIUS`] (GI's per-pixel gather, whose rays start
//! millimetres off the surface) the pass is not built.
//!
//! **Cost** (internal pixels `P`): the trace `P / 4 x slices x steps x 2`
//! depth reads and the history's 4 texel reads, the resolve `P x 9` texel
//! reads and 9 normal reads. Memory: a half-resolution history of 8 bytes
//! plus a length of 4 bytes a texel, twice (a ping-pong), and the 4-byte
//! output at the internal resolution. Nothing scales with the scene.

use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::{ResourceBuilder, ResourceSize};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_feature_api::{pass_node, BuildEnv, Feature, FeatureRegistrar, NodeBuild};
use helio_frame_api::history::{self, Need};
use helio_frame_api::lighting::{indirect_occlusion, lighting_model, model};
use helio_frame_api::{FrameNode, Slot};
use helio_settings::Resolved;

/// The most frames of history a texel keeps: the running mean's noise falls
/// as the square root of it (16: a factor of 4 on a slice or two a frame),
/// and a change the reprojection does not catch (a surface that moved by
/// itself) lags by it.
pub const MAX_HISTORY: f32 = 16.0;

/// The least reach (metres) worth a pass. Below it the frame's indirect
/// diffuse already resolves the occlusion (GI's per-pixel gather).
pub const MIN_RADIUS: f32 = 0.1;

/// How far a horizon may fall back toward a lower sample, the share of the
/// drop (`THIN_OCCLUDER` in the shader).
pub const THIN_OCCLUDER: f32 = 0.5;

const CATEGORY: &str = "Passes: Lighting";

/// How many slices and steps a frame searches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AoQuality {
    /// No pass.
    Off,
    /// 1 slice of 4 steps a side.
    Low,
    /// 2 slices of 6 steps.
    #[default]
    Medium,
    /// 3 slices of 8 steps.
    High,
    /// 4 slices of 12 steps.
    Ultra,
}

impl AoQuality {
    /// Slice directions a pixel and steps a side, `None` for [`Self::Off`].
    pub fn search(self) -> Option<(u32, u32)> {
        match self {
            Self::Off => None,
            Self::Low => Some((1, 4)),
            Self::Medium => Some((2, 6)),
            Self::High => Some((3, 8)),
            Self::Ultra => Some((4, 12)),
        }
    }
}

/// The ambient occlusion's settings in a graph build
/// ([`helio_settings::AMBIENT_OCCLUSION`] describes them).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AoSettings {
    pub quality: AoQuality,
    /// The reach of the occlusion, metres.
    pub radius: f32,
    /// The exponent of the visibility.
    pub intensity: f32,
}

impl Default for AoSettings {
    fn default() -> Self {
        Self::from_settings(&helio_settings::AMBIENT_OCCLUSION.defaults())
    }
}

impl AoSettings {
    /// The settings `settings` (of [`helio_settings::AMBIENT_OCCLUSION`])
    /// hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(
            settings.group(),
            &helio_settings::AMBIENT_OCCLUSION
        ));
        Self {
            quality: match settings.text("quality") {
                "off" => AoQuality::Off,
                "low" => AoQuality::Low,
                "high" => AoQuality::High,
                "ultra" => AoQuality::Ultra,
                _ => AoQuality::Medium,
            },
            radius: (settings.number("radius") as f32).clamp(MIN_RADIUS, 16.0),
            intensity: (settings.number("intensity") as f32).clamp(0.0, 4.0),
        }
    }
}

/// `GtaoParams` (gtao.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    inv_proj: [f32; 16],
    proj: [f32; 16],
    view_rotation: [f32; 16],
    size: [u32; 2],
    half_size: [u32; 2],
    slices: u32,
    steps: u32,
    frame: u32,
    flags: u32,
    radius: f32,
    intensity: f32,
    max_history: f32,
    pixel_scale: f32,
}

/// `GtaoParams`' size in gtao.wgsl.
pub const PARAMS_BYTES: u64 = std::mem::size_of::<Params>() as u64;
const PRIMED: u32 = 1;

/// The reach after the indirect diffuse's (`None`: the pass is not worth
/// building).
pub fn reach(settings: &AoSettings, resolved_by_indirect: Option<f32>) -> Option<f32> {
    let radius = resolved_by_indirect.map_or(settings.radius, |d| settings.radius.min(d));
    (radius >= MIN_RADIUS).then_some(radius)
}

impl Params {
    fn of(
        ctx: &PrepareContext,
        search: (u32, u32),
        radius: f32,
        intensity: f32,
        primed: bool,
    ) -> Self {
        let camera = ctx.camera_data;
        let size = [ctx.width.max(1), ctx.height.max(1)];
        let p = camera.proj;
        let proj = glam::DMat4::from_cols_array(&p.map(f64::from));
        let v = camera.view;
        Self {
            inv_proj: proj.inverse().to_cols_array().map(|v| v as f32),
            proj: p,
            // The view matrix's rotation alone (frame space to view space).
            view_rotation: [
                v[0], v[1], v[2], 0.0, v[4], v[5], v[6], 0.0, v[8], v[9], v[10], 0.0, 0.0, 0.0,
                0.0, 1.0,
            ],
            size,
            half_size: [size[0].div_ceil(2), size[1].div_ceil(2)],
            slices: search.0,
            steps: search.1,
            frame: ctx.frame_num as u32,
            flags: u32::from(primed) * PRIMED,
            radius,
            intensity,
            max_history: MAX_HISTORY,
            // A pixel's width a metre of view depth (the projection's
            // vertical scale: 2 / (P[1][1] h)).
            pixel_scale: 2.0 / (p[5].abs().max(1e-12) * size[1] as f32),
        }
    }
}

const ESTIMATE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const LENGTH: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// One view's history: two half-resolution estimates and lengths, the
/// frame's written over the last one's.
struct Targets {
    size: [u32; 2],
    estimate: [wgpu::TextureView; 2],
    length: [wgpu::TextureView; 2],
    /// The pair index the last frame wrote (the next frame's history).
    latest: usize,
    /// A frame has written this history.
    primed: bool,
}

impl Targets {
    fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        let half = [size[0].div_ceil(2).max(1), size[1].div_ceil(2).max(1)];
        let texture = |label: &str, format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: half[0],
                        height: half[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        Self {
            size,
            estimate: [
                texture("GTAO estimate A", ESTIMATE),
                texture("GTAO estimate B", ESTIMATE),
            ],
            length: [
                texture("GTAO length A", LENGTH),
                texture("GTAO length B", LENGTH),
            ],
            latest: 1,
            primed: false,
        }
    }
}

struct View {
    id: u32,
    used: u64,
    targets: Option<Targets>,
}

/// Views a pass keeps history for at once.
const MAX_VIEWS: usize = 4;

/// Ground-truth ambient occlusion ([`crate`]).
pub struct GtaoPass {
    search: (u32, u32),
    radius: f32,
    intensity: f32,
    trace: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    shared_layout: wgpu::BindGroupLayout,
    trace_layout: wgpu::BindGroupLayout,
    resolve_layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    /// Bound while the frame has no reprojection (`info.x` 0: no history).
    no_reprojection: wgpu::Buffer,
    /// 1x1 zeros bound where the G-buffer has no surface or extra channel.
    no_surface: wgpu::TextureView,
    views: Mutex<Vec<View>>,
    active: Option<usize>,
    cache: helio_core::gpu_cache::GpuCache,
    has_reprojection: bool,
}

fn texture_entry(binding: u32, depth: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: if depth {
                wgpu::TextureSampleType::Depth
            } else {
                wgpu::TextureSampleType::Float { filterable: false }
            },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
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

fn view_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

/// The snippets `gtao.wgsl` is built with.
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 2] = [
    history::SNIPPET,
    indirect_occlusion::SNIPPET,
];

impl GtaoPass {
    pub fn new(
        device: &wgpu::Device,
        search: (u32, u32),
        radius: f32,
        intensity: f32,
        has_reprojection: bool,
    ) -> Self {
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let shared_layout = layout(
            "GTAO shared",
            &[
                uniform_entry(0),
                texture_entry(1, true),
                texture_entry(2, false),
                texture_entry(3, false),
                texture_entry(4, false),
                uniform_entry(5),
            ],
        );
        let trace_layout = layout(
            "GTAO trace",
            &[
                texture_entry(0, false),
                texture_entry(1, false),
                storage_entry(2, ESTIMATE),
                storage_entry(3, LENGTH),
            ],
        );
        let resolve_layout = layout(
            "GTAO resolve",
            &[
                texture_entry(4, false),
                storage_entry(5, indirect_occlusion::FORMAT.to_wgpu()),
            ],
        );
        let module = helio_core::shader::module_with(
            device,
            "GTAO",
            helio_core::include_wgsl!("../shaders/gtao.wgsl"),
            &SNIPPETS,
        );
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
                    compilation_options: Default::default(),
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
        let no_surface = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("GTAO no surface channel"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        Self {
            search,
            radius,
            intensity,
            trace: pipeline("trace", &trace_layout),
            resolve: pipeline("resolve", &resolve_layout),
            shared_layout,
            trace_layout,
            resolve_layout,
            params: buffer("GTAO params", PARAMS_BYTES),
            no_reprojection: buffer("GTAO no reprojection", history::HistoryReprojection::BYTES),
            no_surface,
            views: Mutex::new(Vec::new()),
            active: None,
            cache: helio_core::gpu_cache::GpuCache::new(),
            has_reprojection,
        }
    }
}

impl RenderPass for GtaoPass {
    /// The history fills in [`MAX_HISTORY`] frames.
    fn settling_frames(&self) -> u32 {
        MAX_HISTORY as u32
    }

    fn name(&self) -> &'static str {
        "GtaoPass"
    }

    fn reads(&self) -> &'static [&'static str] {
        &[
            helio_frame_api::gbuffer::GROUP,
            helio_frame_api::gbuffer::DEPTH,
            helio_frame_api::gbuffer::SURFACE,
            helio_frame_api::gbuffer::EXTRA,
        ]
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.write_color_raw(
            indirect_occlusion::TEXTURE,
            indirect_occlusion::FORMAT.to_wgpu(),
            ResourceSize::ScaledInternal { divisor: 1 },
        );
        builder.with_extra_usage(
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        if self.has_reprojection {
            builder.read(history::REPROJECTION);
        }
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        _resources: &'a helio_core::ResourceRegistry<'a>,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        for view in self.views.get_mut().unwrap() {
            view.targets = None;
        }
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let id = ctx.camera_data.jitter_frame[3].to_bits();
        let size = [ctx.width.max(1), ctx.height.max(1)];
        let views = self.views.get_mut().unwrap();
        let index = match views.iter().position(|v| v.id == id) {
            Some(i) => i,
            None => {
                if views.len() >= MAX_VIEWS {
                    let oldest = (0..views.len()).min_by_key(|&i| views[i].used).unwrap();
                    views.swap_remove(oldest);
                }
                views.push(View {
                    id,
                    used: 0,
                    targets: None,
                });
                views.len() - 1
            }
        };
        views[index].used = ctx.frame_num;
        if views[index].targets.as_ref().is_none_or(|t| t.size != size) {
            views[index].targets = Some(Targets::new(ctx.device, size));
        }
        self.active = Some(index);
        let primed = views[index].targets.as_ref().is_some_and(|t| t.primed);
        let params = Params::of(ctx, self.search, self.radius, self.intensity, primed);
        ctx.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(gbuffer) = ctx.registry.read::<helio_core::ViewGroup<'_, 4>>(
            helio_core::ResourceKey::new(helio_frame_api::gbuffer::GROUP),
            "GtaoPass",
        ) else {
            return Ok(());
        };
        let Some(output) = ctx.resource_pool.get_view(indirect_occlusion::TEXTURE) else {
            return Ok(());
        };
        let key = |name| helio_core::ResourceKey::new(name);
        let surface = ctx
            .registry
            .get(key(helio_frame_api::gbuffer::SURFACE))
            .unwrap_or(&self.no_surface);
        let extra = ctx
            .registry
            .get(key(helio_frame_api::gbuffer::EXTRA))
            .unwrap_or(&self.no_surface);
        let reprojection = ctx
            .registry
            .buffer_binding(history::REPROJECTION)
            .unwrap_or(&self.no_reprojection);
        let mut views = self.views.lock().unwrap();
        let Some(targets) = self
            .active
            .and_then(|i| views.get_mut(i))
            .and_then(|v| v.targets.as_mut())
        else {
            return Ok(());
        };
        self.cache.end_frame();
        let device = ctx.device;
        let group = |layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry<'_>]| {
            self.cache.bind_group(
                device,
                &wgpu::BindGroupDescriptor {
                    label: Some("GTAO"),
                    layout,
                    entries,
                },
            )
        };
        let shared = group(
            &self.shared_layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params.as_entire_binding(),
                },
                view_entry(1, ctx.depth),
                view_entry(2, gbuffer.views[1]),
                view_entry(3, extra),
                view_entry(4, surface),
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: reprojection.as_entire_binding(),
                },
            ],
        );
        // The frame writes the pair the last one did not.
        let (before, now) = (targets.latest, targets.latest ^ 1);
        let trace = group(
            &self.trace_layout,
            &[
                view_entry(0, &targets.estimate[before]),
                view_entry(1, &targets.length[before]),
                view_entry(2, &targets.estimate[now]),
                view_entry(3, &targets.length[now]),
            ],
        );
        let resolve = group(
            &self.resolve_layout,
            &[view_entry(4, &targets.estimate[now]), view_entry(5, output)],
        );
        let size = targets.size;
        let half = [size[0].div_ceil(2), size[1].div_ceil(2)];
        let mut cmds = ctx.graphics_cmds();
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("GTAO trace"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.trace);
            pass.set_bind_group(0, &shared, &[]);
            pass.set_bind_group(1, &trace, &[]);
            pass.dispatch_workgroups(half[0].div_ceil(8), half[1].div_ceil(8), 1);
        }
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("GTAO resolve"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.resolve);
            pass.set_bind_group(0, &shared, &[]);
            pass.set_bind_group(1, &resolve, &[]);
            pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
        targets.latest = now;
        targets.primed = true;
        Ok(())
    }

    fn publish<'a>(&self, _frame: &mut helio_core::ResourceRegistry<'a>) {}
}

fn enabled(env: &BuildEnv<'_>) -> Option<AoSettings> {
    let settings = env.setting::<AoSettings>().copied().unwrap_or_default();
    // The deferred lighting is what multiplies the indirect light by it; and a
    // capture's view (a reflection, a mirror) has no use for the term.
    (settings.quality.search().is_some()
        && lighting_model(env) == Some(model::DEFERRED)
        && helio_frame_api::view::view_of(env).is_primary())
    .then_some(settings)
}

fn build(build: &mut NodeBuild<'_, '_>) -> Result<(), String> {
    let Some(settings) = enabled(build.env) else {
        return Ok(());
    };
    let Some(search) = settings.quality.search() else {
        return Ok(());
    };
    let resolved = indirect_occlusion::distance(build.env);
    let Some(radius) = reach(&settings, resolved) else {
        log::info!(
            "ambient occlusion: the indirect diffuse resolves occlusion from {resolved:?} m, \
             so the screen-space term adds none"
        );
        return Ok(());
    };
    let has_reprojection = history::request(build, Need::Reprojection)?;
    build.graph.add_pass(Box::new(GtaoPass::new(
        build.env.device,
        search,
        radius,
        settings.intensity,
        has_reprojection,
    )));
    Ok(())
}

/// Ground-truth ambient occlusion as a feature ([`crate`]).
pub struct GtaoFeature;

impl Feature for GtaoFeature {
    fn id(&self) -> &'static str {
        "helio.gtao"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.node(
            pass_node(
                "ambient_occlusion",
                "Ambient Occlusion: GTAO",
                CATEGORY,
                "Horizon-based screen-space occlusion of the indirect light at half resolution, \
                 with a temporal and a bilateral filter: the frame's indirect occlusion, which \
                 lighting multiplies the indirect diffuse and specular by. Builds nothing while \
                 the quality is off.",
                build,
            )
            .in_slot(Slot::LightingInputs, -30),
        );
    }
}
