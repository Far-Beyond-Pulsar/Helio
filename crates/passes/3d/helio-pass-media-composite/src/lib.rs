//! The frame's participating media over the scene colour, in depth order: the
//! froxel grid's soft media and every layer (clouds, smoke, light shafts)
//! wired to it ([`helio_frame_api::media`]).
//!
//! Last at [`Slot::Media`], in place on the scene colour (`dst * alpha + src`,
//! no copy of the image), before transparency, anti-aliasing, exposure, bloom
//! and the lens, so all of them see the media's light once.
//!
//! What draws at its own depth afterwards sees the media through the grid.
//! While a layer is there this pass writes the grid again with the layers in
//! it ([`media::GRID`]), and the layers in front of each pixel at the picture's
//! resolution ([`media::FRONT`]); otherwise it hands the soft media's grid on.
//!
//! A member only while the scene holds a medium the scene colour does not
//! already hold in full.

use helio_core::gpu_cache::GpuCache;
use helio_core::graph::ports::{Access, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::graph::SceneContent;
use helio_core::{DebugViewDescriptor, PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::media::{self, Media, MediaFront, MediaGrid, MediaLayer, MAX_LAYERS};
use helio_frame_api::{color, depth, FrameNode, Slot};
use std::sync::Arc;

const FRONT_LIGHT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const FRONT_REACH: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// Where the composite sits in the media slot: after everything that publishes a medium.
pub const MEDIA_COMPOSITE_ORDER: i32 = 100;

/// The grid's size where no soft medium sets it: a froxel per this many
/// pixels, and its slices.
const GRID_PIXELS: u32 = 12;
const GRID_SLICES: u32 = 64;

/// The first of the media debug views' modes.
pub const DEBUG_VIEW_FIRST: u32 = 430;

pub const DEBUG_VIEWS: [DebugViewDescriptor; 3] = [
    DebugViewDescriptor {
        name: "Media: Light",
        debug_mode: DEBUG_VIEW_FIRST,
        description: "The light fog, clouds and smoke add, on black",
    },
    DebugViewDescriptor {
        name: "Media: Transmittance",
        debug_mode: DEBUG_VIEW_FIRST + 1,
        description: "How much of the picture fog, clouds and smoke let through (white: all)",
    },
    DebugViewDescriptor {
        name: "Media: Layer Distances",
        debug_mode: DEBUG_VIEW_FIRST + 2,
        description: "How near each medium's picture stands (red the first, green the second, \
                      blue the third; brighter is nearer)",
    },
];

fn debug_view_of(mode: u32) -> u32 {
    match mode.checked_sub(DEBUG_VIEW_FIRST) {
        Some(n) if (n as usize) < DEBUG_VIEWS.len() => n + 1,
        _ => 0,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct LayerParams {
    metres: f32,
    in_scene_colour: u32,
    present: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    layers: [LayerParams; MAX_LAYERS],
    debug_view: u32,
    _pad: [u32; 3],
}

/// The grid's parameter block (`MediumParameters`), in bytes.
const PARAMETERS_BYTES: u64 = 64;

struct Grid {
    size: [u32; 3],
    view: wgpu::TextureView,
}

/// The textures of [`MediaFront`], 20 bytes a pixel.
struct Front {
    size: [u32; 2],
    light: wgpu::TextureView,
    /// The slices of `light`: up to the first layer, and up to the last.
    slices: [wgpu::TextureView; 2],
    reach: wgpu::TextureView,
}

/// The composite's pins.
#[derive(Clone, Copy)]
pub struct CompositePorts {
    color: Port<Texture>,
    depth: Port<Texture>,
    /// The soft media's grid, without the layers.
    medium: Port<Value<MediaGrid>>,
    /// The grid with the layers in it, or `medium`'s own.
    grid: Port<Value<MediaGrid>>,
    front: Port<Value<MediaFront>>,
    layers: Port<Value<MediaLayer>>,
    surface: Opt<Texture>,
    opening: Opt<Texture>,
}

impl Ports for CompositePorts {
    fn declare(io: &mut Io) -> Self {
        let color = io.modify("color", color::SCENE_COLOR, Access::ColorAttachment);
        let depth = io.read("depth", depth::DEPTH);
        let medium = io.optional("medium", media::GRID);
        let grid = io.forward("medium_out", media::GRID, medium, Access::Cpu);
        Self {
            color,
            depth,
            medium,
            grid,
            front: io.publish("front", media::FRONT),
            layers: io.list("layers", media::LAYER),
            surface: io.maybe("surface", media::SURFACE),
            opening: io.maybe("opening", media::OPENING),
        }
    }
}

pub struct MediaCompositePass {
    decls: Vec<PortDecl>,
    io: CompositePorts,
    /// The media the graph was built with: what keeps the pass a member.
    media: Media,

    composite: wgpu::RenderPipeline,
    /// The same, writing [`Front`] beside it.
    composite_front: wgpu::RenderPipeline,
    layered: wgpu::ComputePipeline,
    inputs: wgpu::BindGroupLayout,
    outputs: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    params: wgpu::Buffer,
    /// Stand-ins for what a frame does not publish.
    no_depth: wgpu::TextureView,
    no_opening: wgpu::TextureView,
    no_medium: wgpu::TextureView,
    no_layer: wgpu::TextureView,
    no_parameters: wgpu::Buffer,

    grid: Option<Grid>,
    grid_parameters: wgpu::Buffer,
    front: Option<Front>,
    debug_mode: u32,
    cache: GpuCache,
}

impl MediaCompositePass {
    /// Composites the media into the scene colour (of `format`).
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, media: Media) -> Self {
        assert!(media.layers.len() <= MAX_LAYERS);
        let both = wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let texture = |sample_type, view_dimension| wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        };
        let buffer_ty = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let d2 = wgpu::TextureViewDimension::D2;
        let d3 = wgpu::TextureViewDimension::D3;
        let depth = wgpu::TextureSampleType::Depth;
        let unfiltered = wgpu::TextureSampleType::Float { filterable: false };
        let mut entries = vec![
            entry(
                0,
                both,
                buffer_ty(wgpu::BufferBindingType::Storage { read_only: true }),
            ),
            entry(1, both, buffer_ty(wgpu::BufferBindingType::Uniform)),
            entry(2, both, texture(depth, d2)),
            entry(3, both, texture(depth, d2)),
            entry(4, both, texture(wgpu::TextureSampleType::Uint, d2)),
            entry(
                5,
                both,
                texture(wgpu::TextureSampleType::Float { filterable: true }, d3),
            ),
            entry(
                6,
                both,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
            entry(7, both, buffer_ty(wgpu::BufferBindingType::Uniform)),
        ];
        entries.extend(
            (8..8 + 2 * MAX_LAYERS as u32).map(|b| entry(b, both, texture(unfiltered, d2))),
        );
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let inputs = layout("Media Composite Inputs", &entries);
        let compute = wgpu::ShaderStages::COMPUTE;
        let outputs = layout(
            "Media Grid Outputs",
            &[
                entry(
                    0,
                    compute,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: d3,
                    },
                ),
                entry(
                    1,
                    compute,
                    buffer_ty(wgpu::BufferBindingType::Storage { read_only: false }),
                ),
            ],
        );
        let pipeline_layout = |groups: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Media Composite"),
                bind_group_layouts: groups,
                immediate_size: 0,
            })
        };
        let shader = helio_core::shader::module_with(
            device,
            "Media Composite",
            helio_core::include_wgsl!("../shaders/media_composite.wgsl"),
            &[media::SNIPPET],
        );
        let blend = |src_factor, dst_factor| wgpu::BlendComponent {
            src_factor,
            dst_factor,
            operation: wgpu::BlendOperation::Add,
        };
        let colour = wgpu::ColorTargetState {
            format,
            blend: Some(wgpu::BlendState {
                color: blend(wgpu::BlendFactor::One, wgpu::BlendFactor::SrcAlpha),
                alpha: blend(wgpu::BlendFactor::Zero, wgpu::BlendFactor::One),
            }),
            // The colour chain's alpha is the scene's coverage.
            write_mask: wgpu::ColorWrites::COLOR,
        };
        let composite = |entry_point, targets: &[Option<wgpu::ColorTargetState>]| {
            helio_core::shader::create_render_pipeline(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some("Media Composite"),
                    layout: Some(&pipeline_layout(&[Some(&inputs)])),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_fullscreen"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(entry_point),
                        compilation_options: Default::default(),
                        targets,
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let [light, reach] = [FRONT_LIGHT, FRONT_REACH].map(|format| Some(format.into()));
        let composite_front = composite(
            "fs_media_front",
            &[Some(colour.clone()), light.clone(), light, reach],
        );
        let composite = composite("fs_media", &[Some(colour)]);
        let layered = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Media Grid"),
                layout: Some(&pipeline_layout(&[Some(&inputs), Some(&outputs)])),
                module: &shader,
                entry_point: Some("cs_grid"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let empty = |label, dimension, format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        let flat = wgpu::TextureDimension::D2;
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let uniform = wgpu::BufferUsages::UNIFORM;
        let (decls, io) = CompositePorts::declared(Vec::new());
        Self {
            decls,
            io,
            media,
            composite,
            composite_front,
            layered,
            inputs,
            outputs,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Media Composite"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            params: buffer(
                "Media Composite Params",
                std::mem::size_of::<Params>() as u64,
                uniform | wgpu::BufferUsages::COPY_DST,
            ),
            // Zeroed: nothing is as far as the cleared depth, no pixel is in
            // an opening, and the grid reaches nowhere.
            no_depth: empty("Media No Surface", flat, wgpu::TextureFormat::Depth32Float),
            no_opening: empty("Media No Opening", flat, wgpu::TextureFormat::Rg32Uint),
            no_medium: empty(
                "Media No Medium",
                wgpu::TextureDimension::D3,
                wgpu::TextureFormat::Rgba16Float,
            ),
            no_layer: empty("Media No Layer", flat, wgpu::TextureFormat::Rgba16Float),
            no_parameters: buffer("Media No Parameters", PARAMETERS_BYTES, uniform),
            grid: None,
            grid_parameters: buffer(
                "Media Grid Parameters",
                PARAMETERS_BYTES,
                uniform | wgpu::BufferUsages::STORAGE,
            ),
            front: None,
            debug_mode: 0,
            cache: GpuCache::new(),
        }
    }

    fn ensure_grid(&mut self, device: &wgpu::Device, size: [u32; 3]) {
        if self.grid.as_ref().is_some_and(|grid| grid.size == size) {
            return;
        }
        let view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Media Grid"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: size[2],
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        self.grid = Some(Grid { size, view });
    }

    fn ensure_front(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        if self.front.as_ref().is_some_and(|front| front.size == size) {
            return;
        }
        let texture = |format, slices| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Media Front"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: slices,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let light = texture(FRONT_LIGHT, 2);
        self.front = Some(Front {
            size,
            light: light.create_view(&Default::default()),
            slices: [0, 1].map(|slice| {
                light.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: slice,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            }),
            reach: texture(FRONT_REACH, 1).create_view(&Default::default()),
        });
    }
}

impl RenderPass for MediaCompositePass {
    fn name(&self) -> &'static str {
        "MediaComposite"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn debug_views(&self) -> &'static [DebugViewDescriptor] {
        &DEBUG_VIEWS
    }

    fn debug_view_category(&self, _debug_mode: u32) -> &'static str {
        "Media"
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.debug_mode = mode;
    }

    fn is_member(&mut self, scene: &mut SceneContent<'_>) -> bool {
        let mut any = |rows: media::Rows| {
            // Every buffer is asked: a reader answers only while it is asked.
            rows.iter()
                .fold(false, |live, key| scene.holds_rows(key) | live)
        };
        let soft = self.media.soft.iter().fold(false, |live, &r| any(r) | live);
        let surface = self.media.surface.is_some_and(&mut any);
        // A layer the scene colour holds is only missing over a surface drawn
        // on top of it.
        let outside = self.media.layers.iter().fold(false, |outside, layer| {
            any(layer.rows) && (surface || !layer.in_scene_colour) || outside
        });
        soft || outside || debug_view_of(self.debug_mode) != 0
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.grid = None;
        self.front = None;
        self.cache = GpuCache::new();
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let target = ctx.view(self.io.color);
        let medium = ctx
            .written(self.io.medium)
            .then(|| ctx.value(self.io.medium));
        let mut layers: [Option<Arc<MediaLayer>>; MAX_LAYERS] = Default::default();
        for (slot, layer) in layers
            .iter_mut()
            .zip(ctx.ports.read().values(self.io.layers))
        {
            *slot = Some(layer);
        }

        let mut params = Params {
            debug_view: debug_view_of(self.debug_mode),
            ..Default::default()
        };
        for (k, layer) in layers.iter().enumerate() {
            let Some(layer) = layer else {
                continue;
            };
            params.layers[k] = LayerParams {
                metres: layer.metres,
                in_scene_colour: layer.in_scene_colour.into(),
                present: 1,
                _pad: 0,
            };
        }
        // The grid with the layers in it serves what is drawn later; layers
        // the scene colour holds alone are left to it.
        let layered = params
            .layers
            .iter()
            .any(|layer| layer.present != 0 && layer.in_scene_colour == 0);
        if !layered && medium.is_some() {
            ctx.forward(self.io.grid, self.io.medium);
        }
        if medium.is_none() && layers.iter().all(Option::is_none) && params.debug_view == 0 {
            return Ok(());
        }
        let surface = ctx.try_view(self.io.surface);
        let opening = ctx.try_view(self.io.opening);
        let depth = ctx.view(self.io.depth);
        ctx.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&params));

        if layered {
            let size = match &medium {
                Some(medium) => {
                    let size = medium.grid.texture().size();
                    [size.width, size.height, size.depth_or_array_layers]
                }
                None => [
                    ctx.width.div_ceil(GRID_PIXELS).max(1),
                    ctx.height.div_ceil(GRID_PIXELS).max(1),
                    GRID_SLICES,
                ],
            };
            self.ensure_grid(ctx.device, size);
            let size = target.texture().size();
            self.ensure_front(ctx.device, [size.width, size.height]);
        }

        let (grid_view, parameters) = medium
            .as_deref()
            .map_or((&self.no_medium, &self.no_parameters), |m| {
                (&m.grid, &m.parameters)
            });
        self.cache.end_frame();
        let bind = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let texture = |view| wgpu::BindingResource::TextureView(view);
        let mut entries = vec![
            bind(0, ctx.camera.as_entire_binding()),
            bind(1, self.params.as_entire_binding()),
            bind(2, texture(&depth)),
            bind(3, texture(surface.as_ref().unwrap_or(&self.no_depth))),
            bind(4, texture(opening.as_ref().unwrap_or(&self.no_opening))),
            bind(5, texture(grid_view)),
            bind(6, wgpu::BindingResource::Sampler(&self.sampler)),
            bind(7, parameters.as_entire_binding()),
        ];
        for (k, layer) in (0..).zip(&layers) {
            let (colour, info) = layer
                .as_deref()
                .map_or((&self.no_layer, &self.no_layer), |l| (&l.colour, &l.info));
            entries.push(bind(8 + 2 * k, texture(colour)));
            entries.push(bind(9 + 2 * k, texture(info)));
        }
        let group =
            |label, layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry<'_>]| {
                self.cache.bind_group(
                    ctx.device,
                    &wgpu::BindGroupDescriptor {
                        label: Some(label),
                        layout,
                        entries,
                    },
                )
            };
        let inputs = group("Media Composite", &self.inputs, &entries);
        let grid = self.grid.as_ref().filter(|_| layered);
        let outputs = grid.map(|grid| {
            let entries = [
                bind(0, texture(&grid.view)),
                bind(1, self.grid_parameters.as_entire_binding()),
            ];
            (grid.size, group("Media Grid", &self.outputs, &entries))
        });

        let mut cmds = ctx.graphics_cmds();
        if let Some((size, outputs)) = &outputs {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Media Grid"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.layered);
            pass.set_bind_group(0, &inputs, &[]);
            pass.set_bind_group(1, outputs, &[]);
            pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
        {
            let attachment = |view, load| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load,
                        store: wgpu::StoreOp::Store,
                    },
                })
            };
            let mut attachments = vec![attachment(&target, wgpu::LoadOp::Load)];
            let front = self.front.as_ref().filter(|_| layered);
            if let Some(front) = front {
                let every_pixel = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
                let [first, last] = &front.slices;
                for view in [first, last, &front.reach] {
                    attachments.push(attachment(view, every_pixel));
                }
            }
            let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Media Composite"),
                color_attachments: &attachments,
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(match front {
                Some(_) => &self.composite_front,
                None => &self.composite,
            });
            pass.set_bind_group(0, &inputs, &[]);
            pass.draw(0..3, 0..1);
        }
        drop(cmds);
        if let (true, Some(grid), Some(front)) = (layered, &self.grid, &self.front) {
            let value = MediaGrid {
                grid: grid.view.clone(),
                parameters: self.grid_parameters.clone(),
            };
            let value_front = MediaFront {
                light: front.light.clone(),
                reach: front.reach.clone(),
                soft: medium.as_deref().map(|m| m.grid.clone()),
            };
            ctx.publish_value(self.io.grid, value);
            ctx.publish_value(self.io.front, value_front);
        }
        Ok(())
    }
}

/// The media composite as a feature: one node, last in the frame's media slot.
pub struct MediaCompositeFeature;

impl Feature for MediaCompositeFeature {
    fn id(&self) -> &'static str {
        "helio.media_composite"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<MediaCompositePass>();
        registrar.node(
            pass_node(
                "media_composite",
                "Media: Composite",
                "Passes: Post",
                "Puts the frame's fog, clouds, smoke and light shafts over the scene colour in \
                 depth order. Place it after every node that makes one of them. Builds nothing \
                 when none does.",
                |build| {
                    let media = media::composite(build.env);
                    if media.is_empty() {
                        return Ok(());
                    }
                    let pass =
                        MediaCompositePass::new(build.env.device, build.env.scene_format(), media);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<CompositePorts>()
            .in_slot(Slot::Media, MEDIA_COMPOSITE_ORDER),
        );
    }
}
