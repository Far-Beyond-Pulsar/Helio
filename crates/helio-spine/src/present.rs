//! Presents a graph nothing else draws: the scene colour chain's last image,
//! into the target. The registry's presenter, not a node: a graph that ends on
//! the chain (anti-aliasing, say) with no tone map after it still shows a
//! frame, and a graph with a pass that draws the target never has this one.

use helio_core::graph::host;
use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Texture};
use helio_core::{DescriptorContext, PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::color;

#[derive(Clone, Copy)]
pub struct PresentPorts {
    color: Port<Texture>,
    /// Declared so the graph knows this pass writes the target; drawn
    /// through [`DescriptorContext::target`].
    #[allow(dead_code)]
    target: Port<Texture>,
}

impl Ports for PresentPorts {
    fn declare(io: &mut Io) -> Self {
        let color = io.read("color", color::SCENE_COLOR);
        io.any_extent();
        let target = io.host_write("target", host::TARGET);
        Self { color, target }
    }
}

pub struct PresentPass {
    decls: Vec<PortDecl>,
    io: PresentPorts,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: Option<wgpu::BindGroup>,
    bind_group_key: Option<wgpu::TextureView>,
    sampler: wgpu::Sampler,
}

impl PresentPass {
    /// `format` is the presented target's.
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let (decls, io) = PresentPorts::declared(Vec::new());
        let shader = helio_core::shader::module(
            device,
            "Present Shader",
            helio_core::include_wgsl!("../shaders/present.wgsl"),
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Present Sampler"),
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Present BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Present PL"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Present Pipeline"),
                layout: Some(&layout),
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
        Self {
            decls,
            io,
            pipeline,
            bind_group_layout,
            bind_group: None,
            bind_group_key: None,
            sampler,
        }
    }
}

impl RenderPass for PresentPass {
    fn name(&self) -> &'static str {
        "Present"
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
                // The presented surface itself: at lock, before a frame, the
                // target's port has no texture to name.
                view: ctx.target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Present"),
            color_attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let input = ctx.view(self.io.color);
        if self.bind_group_key.as_ref() != Some(&input) {
            self.bind_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Present BG"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&input),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            }));
            self.bind_group_key = Some(input);
        }
        let mut pass = ctx.render_cmds().unwrap();
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.bind_group = None;
        self.bind_group_key = None;
    }
}
