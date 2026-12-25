//! The G-buffer phase's opener of last resort: clears the frame's G-buffer
//! (`helio_frame_api::gbuffer`) and depth when no kind installed opens the
//! phase.
//!
//! The attachments are the frame's, not a kind's: whatever reads the
//! G-buffer (the lighting, reflections, a kind's drawers that load it) must
//! find it written every frame, whether an object kind that clears it while
//! it draws (the meshes plugin's G-buffer pass) is installed or not. Bevy's
//! opaque pass node does the same: it begins its render pass (and so clears)
//! with no phase items queued. A preset places this pass only when the
//! G-buffer phase has no opener, so with one installed nothing changes.

use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Texture};
use helio_core::graph::DescriptorContext;
use helio_core::{PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::gbuffer;

/// The G-buffer and the depth, each drawn over.
pub struct GBufferClearPorts {
    targets: gbuffer::GBufferTargets,
    depth: Port<Texture>,
}

impl Ports for GBufferClearPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            targets: gbuffer::GBufferTargets::declare(io),
            depth: io.draw("depth", gbuffer::DEPTH),
        }
    }
}

/// Clears every G-buffer attachment and depth; records no draws.
pub struct GBufferClearPass {
    decls: Vec<PortDecl>,
    io: GBufferClearPorts,
}

impl Default for GBufferClearPass {
    fn default() -> Self {
        let (decls, io) = GBufferClearPorts::declared(Vec::new());
        Self { decls, io }
    }
}

impl RenderPass for GBufferClearPass {
    fn name(&self) -> &'static str {
        "GBufferClear"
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
            .retain_boxed_slice(
                self.io
                    .targets
                    .ports()
                    .into_iter()
                    .zip(gbuffer::TARGET_CLEARS)
                    .map(|(port, clear)| {
                        Some(wgpu::RenderPassColorAttachment {
                            view: ctx.ports.view(port),
                            resolve_target: None,
                            depth_slice: None,
                            ops: wgpu::Operations {
                                load: ctx.load_op(port, clear),
                                store: wgpu::StoreOp::Store,
                            },
                        })
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
        Some(wgpu::RenderPassDescriptor {
            label: Some("GBufferClear"),
            color_attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: ctx.ports.view(self.io.depth),
                depth_ops: Some(wgpu::Operations {
                    load: ctx.load_op(self.io.depth, helio_core::depth::CLEAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }
}
