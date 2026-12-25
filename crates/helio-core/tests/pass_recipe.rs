//! The shape of a pass with typed ports, as the conversion recipe
//! (`docs/architecture/typed-bindings.md`) gives it, run once.

mod support;

use helio_core::graph::ports::{
    Contract, Io, Opt, Port, PortDecl, Ports, Texture, TextureType, Value,
};
use helio_core::{
    BufferContract, DescriptorContext, PassContext, PassIo, PortReads, PrepareContext,
    RenderFrameStorage, RenderGraph, RenderPass, Result,
};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

// ── contracts (an api crate) ────────────────────────────────────────────

#[repr(C)]
struct DecalRow([f32; 28]);
const DECALS: BufferContract<DecalRow> = BufferContract::new("decals");
const ALBEDO: Contract<Texture> = Contract::texture(
    "gbuffer_albedo",
    TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
);
/// A table the pass can do without: `default()` stands in.
const REMAPS: Contract<Value<Vec<u32>>> =
    Contract::<Value<Vec<u32>>>::value("view_remaps", "helio.view_remaps").with_blank();
/// What a host or a test holds to watch and control the pass.
#[derive(Default)]
struct DecalStats {
    frames: AtomicU32,
}
const STATS: Contract<Value<DecalStats>> =
    Contract::<Value<DecalStats>>::value("decal_stats", "helio.decal_stats");

// ── the pass ────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
struct DecalPorts {
    albedo: Port<Texture>,
    decals: Port<helio_core::graph::ports::Buffer>,
    remaps: Opt<Value<Vec<u32>>>,
    stats: Port<Value<DecalStats>>,
}

impl Ports for DecalPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            albedo: io.draw("albedo", ALBEDO),
            decals: io.scene(DECALS),
            remaps: io.maybe("remaps", REMAPS),
            stats: io.offer("stats", STATS),
        }
    }
}

struct DecalPass {
    decls: Vec<PortDecl>,
    io: DecalPorts,
    stats: Arc<DecalStats>,
    rows: u32,
    attachments: [Option<wgpu::TextureView>; 1],
}

impl DecalPass {
    fn new() -> Self {
        let (decls, io) = DecalPorts::declared(Vec::new());
        Self {
            decls,
            io,
            stats: Arc::default(),
            rows: 0,
            attachments: [None],
        }
    }
}

impl RenderPass for DecalPass {
    fn name(&self) -> &'static str {
        "Decals"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    /// Once per built graph.
    fn offer(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.io.stats, DecalStats::default());
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<()> {
        // Handles resolve; nothing is looked up.
        self.rows = ctx.rows(self.io.decals).map_or(0, |rows| {
            (rows.buffer.size() / rows.row_bytes.max(1)) as u32
        });
        self.attachments = [Some(ctx.view(self.io.albedo))];
        Ok(())
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _ctx: &DescriptorContext<'a>,
        _storage: &'a mut RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let _decals: wgpu::Buffer = ctx.buffer(self.io.decals);
        let _remaps: Option<Arc<Vec<u32>>> = ctx.try_value(self.io.remaps);
        let _load = ctx.load_op(self.io.albedo, wgpu::Color::BLACK);
        let _view = ctx.view(self.io.albedo);
        self.stats
            .frames
            .fetch_add(self.rows + 1, Ordering::Relaxed);
        Ok(())
    }
}

#[test]
fn the_recipe_pass_runs_with_blanks() {
    let (device, queue) = wgpu::Device::noop(&Default::default());
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let target = device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    let mut graph = RenderGraph::new(&device, &queue);
    graph.add_pass(Box::new(DecalPass::new()));
    graph.lock(4, 4);
    graph.validate_dependencies().expect("wired");
    let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());
    graph.execute(&scene, &target, &target).unwrap();
    // No scene rows and no remaps: the pass still ran.
    assert!(graph.stand_ins().is_empty(), "{:?}", graph.stand_ins());
    assert!(graph.offered(STATS).is_some());
}
