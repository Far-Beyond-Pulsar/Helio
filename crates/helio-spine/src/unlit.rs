//! The lighting model's stand-in: the G-buffer drawn unlit (albedo plus
//! emission) into the scene colour, when no lighting model is installed.
//!
//! The lighting model is a plugin's: the lights register deferred lighting and
//! light-field shading (`helio_frame_api::lighting::LightingModel`). A preset
//! whose chosen model is not registered gets the spine's `unlit` model, which
//! draws this pass, so an
//! engine without the lights still shows its surfaces: the right failure,
//! as Bevy's `StandardMaterial::unlit` and another engine's unlit view mode show
//! surfaces without any light. Covered pixels only; the background stays.

use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Texture};
use helio_core::graph::DescriptorContext;
use helio_core::{PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::{color, gbuffer};

/// What the unlit stand-in reads and draws over.
pub struct UnlitPorts {
    albedo: Port<Texture>,
    emissive: Port<Texture>,
    depth: Port<Texture>,
    color: Port<Texture>,
}

impl Ports for UnlitPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            albedo: io.read(gbuffer::ALBEDO.name, gbuffer::ALBEDO),
            emissive: io.read(gbuffer::EMISSIVE.name, gbuffer::EMISSIVE),
            depth: io.read("depth", gbuffer::DEPTH),
            color: io.draw("pre_aa", color::SCENE_COLOR),
        }
    }
}

/// Writes `albedo + emissive` of every covered G-buffer pixel over `pre_aa`.
pub struct UnlitPass {
    decls: Vec<PortDecl>,
    io: UnlitPorts,
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    bind_group: Option<(Vec<wgpu::TextureView>, wgpu::Buffer, wgpu::BindGroup)>,
}

impl UnlitPass {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = helio_core::shader::module(
            device,
            "Unlit",
            helio_core::include_wgsl!("../shaders/unlit.wgsl"),
        );
        let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let colour = wgpu::TextureSampleType::Float { filterable: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Unlit"),
            entries: &[
                texture(0, colour),
                texture(1, wgpu::TextureSampleType::Uint),
                texture(2, wgpu::TextureSampleType::Depth),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Unlit"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Unlit"),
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
                        blend: None,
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
        let (decls, io) = UnlitPorts::declared(Vec::new());
        Self {
            decls,
            io,
            pipeline,
            layout,
            bind_group: None,
        }
    }
}

impl RenderPass for UnlitPass {
    fn name(&self) -> &'static str {
        "Unlit"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: ctx.ports.view(self.io.color),
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    // Over the background the graph cleared it to.
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Unlit"),
            color_attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let views = vec![
            ctx.view(self.io.albedo),
            ctx.view(self.io.emissive),
            ctx.view(self.io.depth),
        ];
        if self
            .bind_group
            .as_ref()
            .is_none_or(|(keys, camera, _)| *keys != views || camera != ctx.camera)
        {
            let mut entries: Vec<_> = views
                .iter()
                .zip(0..)
                .map(|(view, binding)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(view),
                })
                .collect();
            entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: ctx.camera.as_entire_binding(),
            });
            let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Unlit"),
                layout: &self.layout,
                entries: &entries,
            });
            self.bind_group = Some((views, ctx.camera.clone(), bind_group));
        }
        let Some((_, _, bind_group)) = &self.bind_group else {
            return Ok(());
        };
        let mut pass = ctx.render_cmds().unwrap();
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.bind_group = None;
    }
}
