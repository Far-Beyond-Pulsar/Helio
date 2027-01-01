//! The lit colour a view keeps from frame to frame
//! (`helio_frame_api::history::PREVIOUS_LIT`): [`HistoryKeepLitPass`] writes
//! it right after the lighting, [`HistoryLitPass`] publishes the last frame's
//! to what reads it before. One texture a view: it is read before this
//! frame's lighting and overwritten after it.
//!
//! **Cost.** One dispatch over the internal pixels (a load and a write each),
//! 8 bytes a pixel a view; only in a graph with a reader.

use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Ports, Texture};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::color;
use helio_frame_api::history::{PREVIOUS_LIT, PREVIOUS_LIT_FORMAT, REPROJECTION};

use super::Shared;

/// A view's kept lit colour at one size.
pub(crate) struct Lit {
    size: [u32; 2],
    view: wgpu::TextureView,
    pub(crate) texture: wgpu::Texture,
    /// The view's `frames` when it was last written.
    written_at: Option<u32>,
}

impl Lit {
    fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("History lit colour"),
            size: wgpu::Extent3d {
                width: size[0].max(1),
                height: size[1].max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PREVIOUS_LIT_FORMAT,
            // Copies: tests read it back.
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Self {
            size,
            view: texture.create_view(&Default::default()),
            texture,
            written_at: None,
        }
    }
}

/// Publishes the lit colour the active view kept the frame before.
pub struct HistoryLitPass {
    views: Shared,
    decls: Vec<PortDecl>,
    io: LitPorts,
    /// This frame has one to publish.
    valid: bool,
}

#[derive(Clone, Copy)]
struct LitPorts {
    /// Ordered after the reprojection, which counts the view's frame.
    _reprojection: Port<Buffer>,
    lit: Port<Texture>,
}

impl Ports for LitPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            _reprojection: io.read(REPROJECTION.name, REPROJECTION),
            lit: io.publish(PREVIOUS_LIT.name, PREVIOUS_LIT),
        }
    }
}

impl HistoryLitPass {
    pub(crate) fn new(views: Shared) -> Self {
        let (decls, io) = LitPorts::declared(Vec::new());
        Self {
            decls,
            io,
            views,
            valid: false,
        }
    }
}

impl RenderPass for HistoryLitPass {
    fn name(&self) -> &'static str {
        "HistoryLit"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let mut views = self.views.lock().unwrap();
        let Some(view) = views.active() else {
            self.valid = false;
            return Ok(());
        };
        let size = [ctx.width, ctx.height];
        if view.lit.as_ref().is_none_or(|l| l.size != size) {
            view.lit = Some(Lit::new(ctx.device, size));
        }
        // The reprojection counted this frame already: the frame before
        // wrote it when it recorded two frames back from the count.
        let frames = view.frames;
        self.valid = frames >= 2
            && view
                .lit
                .as_ref()
                .is_some_and(|l| l.written_at == Some(frames - 2));
        Ok(())
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        if !self.valid {
            return;
        }
        let mut views = self.views.lock().unwrap();
        if let Some(lit) = views.active().and_then(|v| v.lit.as_ref()) {
            ports.publish_view(self.io.lit, &lit.view);
        }
    }
}

/// Keeps the scene colour as the lighting left it for the active view's next
/// frame.
pub struct HistoryKeepLitPass {
    views: Shared,
    decls: Vec<PortDecl>,
    io: KeepPorts,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    cache: helio_core::gpu_cache::GpuCache,
}

#[derive(Clone, Copy)]
struct KeepPorts {
    /// The lit scene colour where this pass runs.
    color: Port<Texture>,
}

impl Ports for KeepPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            color: io.read(color::SCENE_COLOR.name, color::SCENE_COLOR),
        }
    }
}

impl HistoryKeepLitPass {
    pub(crate) fn new(device: &wgpu::Device, views: Shared) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("History keep lit"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: PREVIOUS_LIT_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let module = helio_core::shader::module_with(
            device,
            "History keep lit",
            helio_core::include_wgsl!("../shaders/history_lit.wgsl"),
            &[],
        );
        let pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("History keep lit"),
                layout: Some(
                    &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("History keep lit"),
                        bind_group_layouts: &[Some(&layout)],
                        immediate_size: 0,
                    }),
                ),
                module: &module,
                entry_point: Some("history_keep_lit"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let (decls, io) = KeepPorts::declared(Vec::new());
        Self {
            views,
            decls,
            io,
            pipeline,
            layout,
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }
}

impl RenderPass for HistoryKeepLitPass {
    fn name(&self) -> &'static str {
        "HistoryKeepLit"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let mut views = self.views.lock().unwrap();
        let Some(view) = views.active() else {
            return Ok(());
        };
        let frames = view.frames;
        let color = ctx.view(self.io.color);
        let Some(lit) = view.lit.as_mut() else {
            return Ok(());
        };
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("History keep lit"),
                layout: &self.layout,
                entries: &[
                    super::texture_entry(0, &color),
                    super::texture_entry(1, &lit.view),
                    super::buffer_entry(2, ctx.camera),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        const SCOPE: &str = "History: keep lit";
        ctx.begin_gpu_scope(&mut cmds, SCOPE);
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(SCOPE),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, Some(&group), &[]);
            pass.dispatch_workgroups(lit.size[0].div_ceil(8), lit.size[1].div_ceil(8), 1);
        }
        ctx.end_gpu_scope(&mut cmds, SCOPE);
        lit.written_at = Some(frames.wrapping_sub(1));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_shader_validates() {
        let text = helio_core::shader::resolve(include_str!("../shaders/history_lit.wgsl"));
        let module = wgpu::naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
    }
}
