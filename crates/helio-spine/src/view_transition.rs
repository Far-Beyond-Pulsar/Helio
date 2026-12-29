//! The frame's view transition (`helio_frame_api::view::ViewTransition`): a
//! dissolve from a held image and a fade to a colour, over the finished world
//! image and under what is drawn on the screen (`Slot::Display`, order 14:
//! after world widgets, before screen widgets). It draws into the frame's
//! target on its own, so it works in a graph without a tone map.
//!
//! A dissolve here is "frozen": one image of the outgoing view is held and
//! mixed into the live incoming one, for one full-screen texture of memory
//! while it lasts.

use helio_core::graph::host;
use helio_core::graph::ports::{Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    CommandRecorder, PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_feature_api::{pass_node, FeatureRegistrar};
use helio_frame_api::view::{ViewTransition, VIEW_TRANSITION};
use helio_frame_api::{FrameNode, Slot};

pub(crate) fn register(registrar: &mut FeatureRegistrar<'_>) {
    registrar.node(
        pass_node(
            "view_transition",
            "Output: View Fade and Dissolve",
            "Passes: Output",
            "Fades the finished world image to a colour and dissolves from a held one, under the screen widgets.",
            |build| {
                let pass = ViewTransitionPass::new(build.env.device, build.env.frame.surface_format);
                build.graph.add_pass(Box::new(pass));
                Ok(())
            },
        )
        .with_ports::<ViewTransitionPorts>()
        .in_slot(Slot::Display, 14)
        .main_only(),
    );
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    color: [f32; 4],
    weights: [f32; 4],
}

/// The GPU side of the transition: what [`ViewTransitionPass`] records.
pub struct ViewTransitionBlend {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniforms: wgpu::Buffer,
    /// The target stores linear values as given (not an sRGB view).
    encode: bool,
    /// Bound while nothing is held.
    empty: wgpu::TextureView,
    held: Option<wgpu::Texture>,
    /// The `hold` [`Self::held`] was taken for.
    held_for: Option<u64>,
    transition: ViewTransition,
    uploaded: Option<Uniforms>,
    bind_group: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

fn srgb_encode(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

impl ViewTransitionBlend {
    /// `format` is the frame's target.
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = helio_core::shader::module(
            device,
            "View Transition",
            helio_core::include_wgsl!("../shaders/view_transition.wgsl"),
        );
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("View Transition"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("View Transition"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("View Transition"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("View Transition"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let empty = device
            .create_texture(&held_descriptor(1, 1, wgpu::TextureFormat::Rgba8Unorm))
            .create_view(&Default::default());
        Self {
            pipeline,
            layout,
            uniforms,
            encode: !format.has_srgb_suffix()
                && !matches!(
                    format,
                    wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rg11b10Ufloat
                ),
            empty,
            held: None,
            held_for: None,
            transition: ViewTransition::default(),
            uploaded: None,
            bind_group: None,
        }
    }

    /// This frame's transition.
    pub fn set(&mut self, transition: ViewTransition) {
        self.transition = transition;
        if transition.dissolve <= 0.0 {
            self.release();
        }
    }

    /// Drop the held image.
    pub fn release(&mut self) {
        if self.held.take().is_some() {
            self.bind_group = None;
        }
        self.held_for = None;
    }

    /// Record the transition over `target`, the frame's finished world image.
    /// `write` uploads the uniforms ahead of the recorded commands.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut CommandRecorder<'_>,
        target: &wgpu::TextureView,
        write: impl FnOnce(&wgpu::Buffer, &[u8]),
    ) {
        let t = self.transition;
        let fade = t.fade.clamp(0.0, 1.0);
        let mut dissolve = 0.0;
        if t.dissolve > 0.0 {
            let texture = target.texture();
            let size = texture.size();
            // A resized target makes the held image meaningless.
            if self
                .held
                .as_ref()
                .is_some_and(|held| held.size() != size || held.format() != texture.format())
            {
                self.held = None;
                self.bind_group = None;
            }
            if self.held_for != Some(t.hold) {
                self.held_for = Some(t.hold);
                // A target that cannot be copied has no dissolve.
                if texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
                    let held = self.held.get_or_insert_with(|| {
                        self.bind_group = None;
                        device.create_texture(&held_descriptor(
                            size.width,
                            size.height,
                            texture.format(),
                        ))
                    });
                    encoder.copy_texture_to_texture(
                        texture.as_image_copy(),
                        held.as_image_copy(),
                        size,
                    );
                }
                // The frame held is the outgoing image itself.
            } else if self.held.is_some() {
                dissolve = t.dissolve.min(1.0);
            }
        }
        if fade <= 0.0 && dissolve <= 0.0 {
            return;
        }
        let rgb = t
            .fade_color
            .map(|v| if self.encode { srgb_encode(v) } else { v });
        let uniforms = Uniforms {
            color: [rgb[0], rgb[1], rgb[2], fade],
            weights: [0.0, dissolve, 0.0, 0.0],
        };
        if self.uploaded != Some(uniforms) {
            write(&self.uniforms, bytemuck::bytes_of(&uniforms));
            self.uploaded = Some(uniforms);
        }
        let view = match &self.held {
            Some(held) if dissolve > 0.0 => held.create_view(&Default::default()),
            _ => self.empty.clone(),
        };
        if self.bind_group.as_ref().map(|(key, _)| key) != Some(&view) {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("View Transition"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniforms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                ],
            });
            self.bind_group = Some((view, group));
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("View Transition"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some((_, group)) = &self.bind_group {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

fn held_descriptor(
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: Some("View Transition Held"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Default::default(),
    }
}

/// What [`ViewTransitionPass`] reads and draws over.
#[derive(Clone, Copy)]
pub struct ViewTransitionPorts {
    transition: Opt<Value<ViewTransition>>,
    target: Port<Texture>,
}

impl Ports for ViewTransitionPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            transition: io.payload(VIEW_TRANSITION),
            target: io.host_target("target", host::TARGET),
        }
    }
}

/// Draws the frame's published [`ViewTransition`] over the target.
pub struct ViewTransitionPass {
    decls: Vec<PortDecl>,
    io: ViewTransitionPorts,
    blend: ViewTransitionBlend,
}

impl ViewTransitionPass {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let (decls, io) = ViewTransitionPorts::declared(Vec::new());
        Self {
            decls,
            io,
            blend: ViewTransitionBlend::new(device, format),
        }
    }
}

impl RenderPass for ViewTransitionPass {
    fn name(&self) -> &'static str {
        "ViewTransition"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let published = ctx.ports.try_value(self.io.transition);
        self.blend
            .set(published.as_deref().copied().unwrap_or_default());
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let t = self.blend.transition;
        if t.fade <= 0.0 && t.dissolve <= 0.0 {
            return Ok(());
        }
        let target = ctx.view(self.io.target);
        let device = ctx.device;
        let mut cmds = ctx.graphics_cmds();
        self.blend
            .encode(device, &mut cmds, &target, |buffer, bytes| {
                ctx.write_buffer(buffer, 0, bytes);
            });
        Ok(())
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.blend.release();
    }
}
