//! Symbolic attachment declarations, resolved against the executor's own
//! resource registry (the graph texture pool, plus this frame's swapchain
//! target/depth) instead of each pass wiring up `wgpu::TextureView`s itself.
//!
//! A pass that only needs "the depth buffer, loaded and stored" or "the
//! named transient `pre_aa`, cleared to black" can describe that intention
//! with an [`AttachmentSlot`] and a [`ColorAttachmentIntent`] /
//! [`DepthAttachmentIntent`], and let [`resolve_attachment_view`] look up
//! the physical view at `render_pass_descriptor()` time — the executor
//! still owns `begin_render_pass`/`end_render_pass` exactly as it does
//! today. Passes that need full control keep building
//! `wgpu::RenderPassColorAttachment` by hand as before; this is an additive
//! convenience layered on [`RenderPass::render_pass_descriptor`], not a
//! replacement for it.
//!
//! [`RenderPass::render_pass_descriptor`]: crate::RenderPass::render_pass_descriptor

use super::ports::{Port, Texture};
use super::DescriptorContext;

/// A symbolic reference to a render-pass attachment, resolved to the view
/// backing it this frame.
#[derive(Debug, Clone, Copy)]
pub enum AttachmentSlot {
    /// The frame's color target (the `target` passed to
    /// `RenderGraph::execute`).
    Target,
    /// The column bound to one of the pass's ports.
    Port(Port<Texture>),
}

/// The view backing `slot` this frame.
pub fn resolve_attachment_view<'a>(
    slot: AttachmentSlot,
    ctx: &DescriptorContext<'a>,
) -> &'a wgpu::TextureView {
    match slot {
        AttachmentSlot::Target => ctx.target,
        AttachmentSlot::Port(port) => ctx.ports.view(port),
    }
}

/// The format of the column backing `slot`, used to build the
/// [`PipelineFormatKey`](super::PipelineFormatKey) a pass looks its pipeline
/// up with. `None` for the target, whose format the renderer's surface has.
pub fn attachment_format(
    slot: AttachmentSlot,
    ctx: &DescriptorContext<'_>,
) -> Option<wgpu::TextureFormat> {
    match slot {
        AttachmentSlot::Target => None,
        AttachmentSlot::Port(port) => ctx.ports.texture(port).map(|t| t.format()),
    }
}

/// Describes one color attachment's resolution and load/store intent,
/// keyed by symbolic [`AttachmentSlot`] rather than a raw view.
#[derive(Debug, Clone, Copy)]
pub struct ColorAttachmentIntent {
    pub slot: AttachmentSlot,
    pub load: wgpu::LoadOp<wgpu::Color>,
    pub store: wgpu::StoreOp,
}

impl ColorAttachmentIntent {
    pub fn new(
        slot: AttachmentSlot,
        load: wgpu::LoadOp<wgpu::Color>,
        store: wgpu::StoreOp,
    ) -> Self {
        Self { slot, load, store }
    }

    /// Resolves this intent to a `wgpu::RenderPassColorAttachment`, or
    /// `None` if the slot's backing view isn't available this frame.
    pub fn resolve<'a>(
        &self,
        ctx: &DescriptorContext<'a>,
    ) -> Option<wgpu::RenderPassColorAttachment<'a>> {
        let view = resolve_attachment_view(self.slot, ctx);
        Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: self.load,
                store: self.store,
            },
        })
    }
}

/// Describes the depth/stencil attachment's resolution and load/store
/// intent, keyed by symbolic [`AttachmentSlot`] rather than a raw view.
#[derive(Debug, Clone, Copy)]
pub struct DepthAttachmentIntent {
    pub slot: AttachmentSlot,
    pub depth_load: wgpu::LoadOp<f32>,
    pub depth_store: wgpu::StoreOp,
}

impl DepthAttachmentIntent {
    pub fn new(
        slot: AttachmentSlot,
        depth_load: wgpu::LoadOp<f32>,
        depth_store: wgpu::StoreOp,
    ) -> Self {
        Self {
            slot,
            depth_load,
            depth_store,
        }
    }

    pub fn resolve<'a>(
        &self,
        ctx: &DescriptorContext<'a>,
    ) -> Option<wgpu::RenderPassDepthStencilAttachment<'a>> {
        let view = resolve_attachment_view(self.slot, ctx);
        Some(wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load: self.depth_load,
                store: self.depth_store,
            }),
            stencil_ops: None,
        })
    }
}
