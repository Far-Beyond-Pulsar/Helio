//! Fast Approximate Anti-Aliasing (FXAA) pass.
//!
//! A single fullscreen post-process pass that detects and smooths edges based
//! on luma contrast.  Reads the scene colour and writes its next link.
//!
//! ## O(1) guarantee
//! `execute()` records exactly one `draw(0..3, 0..1)`.

pub mod feature;
pub use feature::FxaaFeature;

use helio_core::graph::ports::{Access, Io, Port, PortDecl, Ports, Texture};
use helio_core::{DescriptorContext, PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::color;

/// The image FXAA reads and the one it writes: the next link of the scene
/// colour chain, at the output resolution. A disabled node leaves the chain
/// as it was.
#[derive(Clone, Copy)]
pub struct FxaaPorts {
    color: Port<Texture>,
    out: Port<Texture>,
}

impl Ports for FxaaPorts {
    fn declare(io: &mut Io) -> Self {
        let color = io.read("pre_aa", color::SCENE_COLOR);
        io.any_extent();
        // At the input's resolution: the upscale is the tone map's.
        let out = io.write("fxaa_color", color::SCENE_COLOR, Access::ColorAttachment);
        io.bypass(color, out);
        Self { color, out }
    }
}

pub struct FxaaPass {
    decls: Vec<PortDecl>,
    io: FxaaPorts,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: Option<wgpu::BindGroup>,
    bind_group_key: Option<(wgpu::TextureView, wgpu::Buffer)>,
    #[allow(dead_code)]
    sampler: wgpu::Sampler,
}

impl FxaaPass {
    /// Create the FXAA pass.
    ///
    /// `format` — the scene colour format of the image written.
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let (decls, io) = FxaaPorts::declared(Vec::new());
        let shader = helio_core::shader::module(
            device,
            "FXAA Shader",
            helio_core::include_wgsl!("../shaders/fxaa.wgsl"),
        );

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("FXAA Sampler"),
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("FXAA BGL"),
            entries: &[
                // 0: input_tex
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
                // 1: input_sampler
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // 2: cameras
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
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
            label: Some("FXAA PL"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = helio_core::shader::create_render_pipeline(
            &device,
            wgpu::RenderPipelineDescriptor {
                label: Some("FXAA Pipeline"),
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
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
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

impl RenderPass for FxaaPass {
    fn name(&self) -> &'static str {
        "FXAA"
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
                view: ctx.ports.view(self.io.out),
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("FXAA"),
            color_attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let key = (ctx.view(self.io.color), ctx.camera.clone());
        if self.bind_group_key.as_ref() != Some(&key) {
            self.bind_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("FXAA BG"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&key.0),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: key.1.as_entire_binding(),
                    },
                ],
            }));
            self.bind_group_key = Some(key);
        }

        let mut rp = ctx.render_cmds().unwrap();
        rp.set_pipeline(&self.pipeline);
        rp.set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
        rp.draw(0..3, 0..1);
        Ok(())
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        // The graph may replace the input's texture in the same pool slot, so
        // the TextureView wrapper address is not a reliable resize generation.
        self.bind_group = None;
        self.bind_group_key = None;
    }
}
