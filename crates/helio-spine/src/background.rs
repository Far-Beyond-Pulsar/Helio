//! The scene's background: `pre_aa` cleared to the configured colour before anything draws
//! into it.
//!
//! A sky (an engine's atmosphere feature, compositing at `Slot::Lighting`)
//! draws over this background where no geometry is. Without one the
//! background stays this colour. This pass took over the clear the retired
//! procedural `SkyPass` did (Pulsar-Native #1057), so every graph's lighting
//! and geometry passes load a defined `pre_aa`: forward lighting draws over
//! it, a light-field model reads it at uncovered pixels, and SSR and planar reflections
//! sample it before deferred lighting.

use helio_core::graph::ports::{Access, Io, Port, PortDecl, Ports, Texture};
use helio_core::graph::DescriptorContext;
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::color;

/// The lit scene colour's first link.
pub struct BackgroundPorts {
    color: Port<Texture>,
}

impl Ports for BackgroundPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            color: io.write("pre_aa", color::SCENE_COLOR, Access::ColorAttachment),
        }
    }
}

/// Clears `pre_aa` to the caller's colour; records no draws.
pub struct BackgroundPass {
    decls: Vec<PortDecl>,
    io: BackgroundPorts,
    color: [f32; 4],
    /// `color` as this frame's scene colour holds it.
    clear: wgpu::Color,
}

impl BackgroundPass {
    pub fn new(color: [f32; 4]) -> Self {
        let (decls, io) = BackgroundPorts::declared(Vec::new());
        Self {
            decls,
            io,
            color,
            clear: wgpu::Color::BLACK,
        }
    }
}

impl RenderPass for BackgroundPass {
    fn name(&self) -> &'static str {
        "Background"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let pre_exposure = ctx.camera_data.pre_exposure();
        let [r, g, b] = [0, 1, 2].map(|i| f64::from(self.color[i] * pre_exposure));
        self.clear = wgpu::Color {
            r,
            g,
            b,
            a: f64::from(self.color[3]),
        };
        Ok(())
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
                    load: wgpu::LoadOp::Clear(self.clear),
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Background"),
            color_attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }
}
