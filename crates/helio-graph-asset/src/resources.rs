//! Passes that exist only to own a resource: graph-declared textures, and
//! persistent textures and buffers that live across frames and rebuilds.
//!
//! The resource nodes of a graph asset compile to these. Each has one output
//! port, named by the node's `name` parameter, that any port of the same name
//! and type can be wired to.

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

use helio_core::graph::ports::{
    Access, Buffer, Contract, Extent, Io, Layout, Port, PortDecl, Tag, Texture, TextureType,
};
use helio_core::{PassContext, PassIo, RenderPass, Result};

/// A `'static` copy of `name`. Port names are `&'static str` throughout Helio;
/// a name authored in a graph is leaked once per distinct value.
pub fn intern(name: &str) -> &'static str {
    static NAMES: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let mut names = NAMES.get_or_init(Default::default).lock().unwrap();
    if let Some(existing) = names.get(name) {
        return existing;
    }
    let leaked: &'static str = Box::leak(name.to_string().into_boxed_str());
    names.insert(leaked);
    leaked
}

/// What a persistent buffer holds: bytes, for whoever reads it to interpret.
pub const BYTES: Layout = Layout {
    id: "bytes",
    stride: 4,
};

/// The port of a texture the graph allocates and recycles.
pub(crate) fn transient_port(
    io: &mut Io,
    name: &str,
    format: wgpu::TextureFormat,
    extent: Extent,
    depth: bool,
) -> Port<Texture> {
    let name = intern(name);
    let mut ty = TextureType::internal(format).extent(extent);
    if depth {
        ty = ty.tag(Tag::Depth);
    }
    let access = if depth {
        Access::DepthAttachment
    } else {
        Access::ColorAttachment
    };
    io.write(name, Contract::texture(name, ty), access)
}

/// The port of a texture its pass keeps.
pub(crate) fn persistent_texture_port(
    io: &mut Io,
    name: &str,
    format: wgpu::TextureFormat,
    extent: Extent,
) -> Port<Texture> {
    let name = intern(name);
    let contract = Contract::texture(name, TextureType::internal(format).extent(extent));
    io.publish(name, contract)
}

/// The port of a buffer its pass keeps.
pub(crate) fn persistent_buffer_port(io: &mut Io, name: &str) -> Port<Buffer> {
    let name = intern(name);
    io.publish(name, Contract::buffer(name, BYTES))
}

/// A colour or depth texture the graph allocates and recycles.
pub struct TransientTexturePass {
    decls: Vec<PortDecl>,
}

impl TransientTexturePass {
    pub fn new(name: &str, format: wgpu::TextureFormat, extent: Extent, depth: bool) -> Self {
        let mut io = Io::default();
        transient_port(&mut io, name, format, extent, depth);
        Self {
            decls: io.into_ports(),
        }
    }
}

impl RenderPass for TransientTexturePass {
    fn name(&self) -> &'static str {
        "GraphTexture"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> Result<()> {
        Ok(())
    }
}

/// Texture shape of a [`PersistentTexturePass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PersistentTextureDesc {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    /// The size class the port declares.
    pub extent: Extent,
}

/// A texture allocated once and kept: history, accumulation, feedback. A graph
/// rebuilt at the same size (shader reload, a changed setting) hands it on
/// untouched; at a new size it starts empty.
pub struct PersistentTexturePass {
    decls: Vec<PortDecl>,
    port: Port<Texture>,
    desc: PersistentTextureDesc,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl PersistentTexturePass {
    pub fn new(device: &wgpu::Device, name: &str, desc: PersistentTextureDesc) -> Self {
        let mut io = Io::default();
        let port = persistent_texture_port(&mut io, name, desc.format, desc.extent);
        let mut usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        let allowed = desc
            .format
            .guaranteed_format_features(device.features())
            .allowed_usages;
        if allowed.contains(wgpu::TextureUsages::STORAGE_BINDING) {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(intern(name)),
            size: wgpu::Extent3d {
                width: desc.width.max(1),
                height: desc.height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: desc.format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            decls: io.into_ports(),
            port,
            desc,
            texture,
            view,
        }
    }

    pub fn desc(&self) -> PersistentTextureDesc {
        self.desc
    }
}

impl RenderPass for PersistentTexturePass {
    fn name(&self) -> &'static str {
        "GraphPersistentTexture"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        if previous.decls != self.decls || previous.desc != self.desc {
            return false;
        }
        std::mem::swap(&mut self.texture, &mut previous.texture);
        std::mem::swap(&mut self.view, &mut previous.view);
        true
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> Result<()> {
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_texture(self.port, &self.texture, &self.view);
    }
}

/// A buffer allocated once and kept: counters, particle state, accumulators.
/// Handed on across rebuilds when its size is unchanged.
pub struct PersistentBufferPass {
    decls: Vec<PortDecl>,
    port: Port<Buffer>,
    size: u64,
    buffer: wgpu::Buffer,
}

impl PersistentBufferPass {
    pub fn new(device: &wgpu::Device, name: &str, size: u64) -> Self {
        let mut io = Io::default();
        let port = persistent_buffer_port(&mut io, name);
        let size = size.max(4).next_multiple_of(4);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(intern(name)),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            decls: io.into_ports(),
            port,
            size,
            buffer,
        }
    }
}

impl RenderPass for PersistentBufferPass {
    fn name(&self) -> &'static str {
        "GraphPersistentBuffer"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        if previous.decls != self.decls || previous.size != self.size {
            return false;
        }
        std::mem::swap(&mut self.buffer, &mut previous.buffer);
        true
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> Result<()> {
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_buffer(self.port, &self.buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interning_returns_one_allocation_per_name() {
        let a = intern("history_color");
        let b = intern(&String::from("history_color"));
        assert!(std::ptr::eq(a, b));
        assert_ne!(intern("other"), a);
    }
}
