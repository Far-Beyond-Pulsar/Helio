//! The status screen: what a renderer draws when it has no pipeline, or its
//! pipeline is invalid.
//!
//! One fullscreen pass over the output frame. A fragment shader draws a
//! neutral field and one card from a rounded-rectangle signed
//! distance field in physical pixels (resolution and DPI independent,
//! anti-aliased analytically), then the text, from a distance field of the
//! editor's UI font ([`font`]), and grain. There is no glow, no bloom
//! and no image.
//!
//! The text is laid out on the CPU once per frame size ([`layout::compute`])
//! and uploaded as a handful of runs and rectangles; a frame costs one draw.
//! While a pipeline builds, the layout is made again when the build's counts
//! change ([`StatusScreenPass::with_progress`]).

pub mod abi;
pub mod content;
pub mod font;
mod font_data;
pub mod layout;
pub mod theme;

pub use content::{Detail, Severity, StatusContent, Tone};
pub use layout::Layout;

use helio_core::graph::host;
use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Texture};
use helio_core::shader::{BuildMonitor, BuildPresentation};
use helio_core::{
    PassContext, PortReads, PrepareContext, RenderPass, RenderSize, Result as HelioResult,
};

/// What the pass writes: the whole frame target, so the host need not clear
/// it first.
#[derive(Clone, Copy)]
pub struct StatusScreenPorts {
    target: Port<Texture>,
}

impl Ports for StatusScreenPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            target: io.host_write("target", host::TARGET),
        }
    }
}

/// The pass: draws the status screen over the whole output.
pub struct StatusScreenPass {
    decls: Vec<PortDecl>,
    io: StatusScreenPorts,
    content: StatusContent,
    /// Where the build this screen reports is published.
    monitor: Option<BuildMonitor>,
    /// How the build is shown.
    presentation: BuildPresentation,
    size: [u32; 2],
    srgb_target: bool,
    layout: Option<Layout>,
    /// The layout is not on the GPU yet (first frame, or the size changed).
    dirty: bool,
    pipeline: wgpu::RenderPipeline,
    params: wgpu::Buffer,
    lines: wgpu::Buffer,
    rects: wgpu::Buffer,
    quads: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    _atlas: wgpu::Texture,
}

impl StatusScreenPass {
    /// A pass for `content` on an output of `size` pixels in `target_format`.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        size: [u32; 2],
        content: StatusContent,
    ) -> Self {
        let shader = helio_core::shader::module(
            device,
            "StatusScreen Shader",
            helio_core::include_wgsl!("../shaders/status_screen.wgsl"),
        );
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("StatusScreen BGL"),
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
                storage(1),
                storage(2),
                storage(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("StatusScreen PL"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("StatusScreen Pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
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

        let buffer = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let params = buffer(
            "StatusScreen Params",
            std::mem::size_of::<abi::Params>(),
            wgpu::BufferUsages::UNIFORM,
        );
        let lines = buffer(
            "StatusScreen Lines",
            abi::MAX_LINES * std::mem::size_of::<abi::Line>(),
            wgpu::BufferUsages::STORAGE,
        );
        let rects = buffer(
            "StatusScreen Rects",
            abi::MAX_RECTS * std::mem::size_of::<abi::Rect>(),
            wgpu::BufferUsages::STORAGE,
        );
        let quads = buffer(
            "StatusScreen Glyphs",
            abi::MAX_QUADS * std::mem::size_of::<abi::Quad>(),
            wgpu::BufferUsages::STORAGE,
        );
        let atlas = font::create_texture(device, queue);
        let atlas_view = atlas.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("StatusScreen Font Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("StatusScreen BG"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lines.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: rects.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: quads.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let (decls, io) = StatusScreenPorts::declared(Vec::new());
        Self {
            decls,
            io,
            content,
            monitor: None,
            presentation: BuildPresentation::default(),
            size: [size[0].max(1), size[1].max(1)],
            srgb_target: helio_core::output::takes_linear(target_format),
            layout: None,
            dirty: true,
            pipeline,
            params,
            lines,
            rects,
            quads,
            bind_group,
            _atlas: atlas,
        }
    }

    /// Shows the build `monitor` publishes, the way it says
    /// ([`BuildPresentation`]).
    pub fn with_progress(mut self, monitor: BuildMonitor) -> Self {
        self.monitor = Some(monitor);
        self
    }

    /// The layout the pass drew last (`None` before its first frame).
    pub fn layout(&self) -> Option<&Layout> {
        self.layout.as_ref()
    }

    /// The text the pass shows.
    pub fn content(&self) -> &StatusContent {
        &self.content
    }
}

impl RenderPass for StatusScreenPass {
    fn name(&self) -> &'static str {
        "StatusScreen"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        if let Some(monitor) = &self.monitor {
            let presentation = monitor.presentation();
            // Between a build ending and its graph being installed the monitor
            // is empty: the last counts stay up.
            let progress = monitor.snapshot().or_else(|| self.content.progress.clone());
            if presentation != self.presentation || progress != self.content.progress {
                self.presentation = presentation;
                self.content.progress = progress;
                self.dirty = true;
            }
        }
        if !self.dirty {
            return Ok(());
        }
        let [width, height] = self.size;
        let layout = match self.presentation {
            BuildPresentation::Details => layout::compute(&self.content, width, height),
            BuildPresentation::Bar => layout::bar(self.content.progress.as_ref(), width, height),
            BuildPresentation::Host => layout::background(width, height),
        };
        ctx.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&layout.params(self.srgb_target)),
        );
        ctx.write_buffer(&self.lines, 0, bytemuck::cast_slice(&layout.lines));
        ctx.write_buffer(&self.rects, 0, bytemuck::cast_slice(&layout.rects));
        ctx.write_buffer(&self.quads, 0, bytemuck::cast_slice(&layout.quads));
        self.layout = Some(layout);
        self.dirty = false;
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let target = ctx.view(self.io.target);
        let attachments = [Some(wgpu::RenderPassColorAttachment {
            view: &target,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                // Every pixel is written: the previous frame is not read.
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })];
        let desc = wgpu::RenderPassDescriptor {
            label: Some("StatusScreen"),
            color_attachments: &attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        };
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_render_pass(&desc);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }

    fn on_resize(&mut self, _device: &wgpu::Device, size: RenderSize) {
        let size = size.output;
        if size != self.size {
            self.size = size;
            self.dirty = true;
        }
    }
}
