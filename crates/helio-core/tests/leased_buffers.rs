//! A buffer a pass leases for a graph resource
//! (`PassContext::lease_buffer`) is its readers' until the last pass that
//! declares the name, then the next stage's, and nobody's once its passes have
//! left the frame. Its textures, and those a pass frees as it leaves, go too.

use helio_core::graph::ports::{
    Buffer, Contract, Layout, Opt, Port, PortDecl, Texture, TextureType,
};
use helio_core::graph::{TransientTexture, TransientTextureDesc};
use helio_core::{PassContext, PortReads, RenderGraph, RenderPass, Result, SceneContent};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
mod support;

/// What each pass saw, in order.
type Seen = Arc<Mutex<Vec<(&'static str, Option<wgpu::Buffer>)>>>;

const fn rows(name: &'static str) -> Contract<Buffer> {
    Contract::buffer(
        name,
        Layout {
            id: "test.rows",
            stride: 16,
        },
    )
}

/// Leases its column's buffer and publishes it.
struct Writes {
    pass: &'static str,
    ports: Vec<PortDecl>,
    out: Port<Buffer>,
    seen: Seen,
    /// Whether the scene has what it writes rows for.
    wanted: Arc<AtomicBool>,
}

impl RenderPass for Writes {
    fn name(&self) -> &'static str {
        self.pass
    }
    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }
    fn is_member(&mut self, _scene: &mut SceneContent<'_>) -> bool {
        self.wanted.load(Ordering::Relaxed)
    }
    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let buffer = ctx.lease_buffer(self.out, self.pass, 4 << 20);
        ctx.publish_buffer(self.out, &buffer);
        self.seen.lock().unwrap().push((self.pass, Some(buffer)));
        Ok(())
    }
}

struct Reads {
    pass: &'static str,
    ports: Vec<PortDecl>,
    input: Opt<Buffer>,
    seen: Seen,
}

impl RenderPass for Reads {
    fn name(&self) -> &'static str {
        self.pass
    }
    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }
    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let buffer = ctx.try_buffer(self.input);
        self.seen.lock().unwrap().push((self.pass, buffer));
        Ok(())
    }
}

fn target(device: &wgpu::Device) -> wgpu::TextureView {
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    target.create_view(&Default::default())
}

#[test]
fn a_leased_buffer_is_its_readers_then_the_next_stage_s() {
    let (device, queue) = wgpu::Device::noop(&Default::default());
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let view = target(&device);
    let seen = Seen::default();
    let writes = |pass, name| {
        let (ports, out) = support::declared(|io| io.publish("rows", rows(name)));
        Writes {
            pass,
            ports,
            out,
            seen: seen.clone(),
            wanted: Arc::new(AtomicBool::new(true)),
        }
    };
    let reads = |pass, name| {
        let (ports, input) = support::declared(|io| io.maybe("rows", rows(name)));
        Reads {
            pass,
            ports,
            input,
            seen: seen.clone(),
        }
    };
    let mut graph = RenderGraph::new(&device, &queue);
    graph.add_pass(Box::new(writes("first rays", "first")));
    graph.add_pass(Box::new(writes("beside", "beside")));
    graph.add_pass(Box::new(reads("first's reader", "first")));
    graph.add_pass(Box::new(writes("second rays", "second")));
    graph.add_pass(Box::new(reads("beside's reader", "beside")));
    graph.add_pass(Box::new(reads("second's reader", "second")));
    graph.lock(1, 1);
    let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());

    let mut frames = Vec::new();
    for _ in 0..3 {
        graph.execute(&scene, &view, &view).unwrap();
        let saw = std::mem::take(&mut *seen.lock().unwrap());
        let of = |pass| {
            let (_, buffer) = saw.iter().find(|(name, _)| *name == pass).unwrap();
            buffer.clone()
        };
        let first = of("first rays");
        let beside = of("beside");
        assert_ne!(first, beside, "both are read later");
        assert_eq!(of("first's reader"), first);
        assert_eq!(of("second rays"), first, "taken over");
        assert_eq!(of("beside's reader"), beside);
        assert_eq!(of("second's reader"), first);
        frames.push([first, beside]);
    }
    // The same two buffers every frame, whichever stage has which.
    for frame in &frames[1..] {
        assert!(frame.iter().all(|buffer| frames[0].contains(buffer)));
    }
}

/// A column keeps what it was last given, but not past the pool's own keeping:
/// the memory of a lease goes though no pass writes or binds the column again.
#[test]
fn a_leased_buffer_goes_once_its_passes_have_left() {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let held = || {
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let report = device.generate_allocator_report()?;
        let names = report.allocations.iter().map(|a| &a.name);
        Some(names.filter(|name| name.contains("left behind")).count())
    };
    if held().is_none() {
        return; // This backend reports no allocations.
    }
    let wanted = Arc::new(AtomicBool::new(true));
    let seen = Seen::default();
    let (ports, out) = support::declared(|io| io.publish("rows", rows("left behind")));
    let mut graph = RenderGraph::new(&device, &queue);
    graph.add_pass(Box::new(Writes {
        pass: "left behind",
        ports,
        out,
        seen: seen.clone(),
        wanted: wanted.clone(),
    }));
    let (ports, input) = support::declared(|io| io.maybe("rows", rows("left behind")));
    graph.add_pass(Box::new(Reads {
        pass: "stays",
        ports,
        input,
        seen: seen.clone(),
    }));
    graph.lock(1, 1);
    let view = target(&device);
    let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());
    graph.execute(&scene, &view, &view).unwrap();
    assert_eq!(held(), Some(1));
    wanted.store(false, Ordering::Relaxed);
    for _ in 0..=helio_core::graph::IDLE_FRAMES + 1 {
        graph.execute(&scene, &view, &view).unwrap();
    }
    let last = seen.lock().unwrap().drain(..).last();
    assert_eq!(last, Some(("stays", None)), "nothing was written");
    assert_eq!(held(), Some(0));
}

const fn image(name: &'static str) -> Contract<Texture> {
    Contract::texture(name, TextureType::internal(wgpu::TextureFormat::Rgba8Unorm))
}

fn image_desc(label: &'static str) -> TransientTextureDesc {
    TransientTextureDesc {
        label,
        size: [64, 64],
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
    }
}

/// Publishes a texture: the pool's lease, or one of its own that it frees as
/// it leaves.
struct Draws {
    ports: Vec<PortDecl>,
    out: Port<Texture>,
    leases: bool,
    own: Option<TransientTexture>,
    wanted: Arc<AtomicBool>,
}

impl RenderPass for Draws {
    fn name(&self) -> &'static str {
        "Draws"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }
    fn is_member(&mut self, _scene: &mut SceneContent<'_>) -> bool {
        self.wanted.load(Ordering::Relaxed)
    }
    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.own = None;
    }
    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let texture = if self.leases {
            ctx.lease_texture(self.out, image_desc("left behind"))
        } else {
            let device = ctx.device;
            self.own
                .get_or_insert_with(|| image_desc("left behind").create(device))
                .clone()
        };
        ctx.publish_view(self.out, &texture.view);
        Ok(())
    }
}

/// Stays when the drawer leaves, so the column stays bound.
struct Shows {
    ports: Vec<PortDecl>,
    input: Opt<Texture>,
    saw: Arc<AtomicBool>,
}

impl RenderPass for Shows {
    fn name(&self) -> &'static str {
        "Shows"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }
    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        self.saw
            .store(ctx.try_view(self.input).is_some(), Ordering::Relaxed);
        Ok(())
    }
}

/// Runs a drawer until it leaves and `frames` more: its texture's memory goes.
fn a_texture_goes_after(leases: bool, frames: u64) {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let held = || {
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let report = device.generate_allocator_report()?;
        let names = report.allocations.iter().map(|a| &a.name);
        Some(names.filter(|name| name.contains("left behind")).count())
    };
    if held().is_none() {
        return; // This backend reports no allocations.
    }
    let wanted = Arc::new(AtomicBool::new(true));
    let saw = Arc::new(AtomicBool::new(false));
    let (ports, out) = support::declared(|io| io.publish("image", image("image")));
    let mut graph = RenderGraph::new(&device, &queue);
    graph.add_pass(Box::new(Draws {
        ports,
        out,
        leases,
        own: None,
        wanted: wanted.clone(),
    }));
    let (ports, input) = support::declared(|io| io.maybe("image", image("image")));
    graph.add_pass(Box::new(Shows {
        ports,
        input,
        saw: saw.clone(),
    }));
    graph.lock(1, 1);
    let view = target(&device);
    let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());
    graph.execute(&scene, &view, &view).unwrap();
    assert!(saw.load(Ordering::Relaxed));
    assert_eq!(held(), Some(1));
    wanted.store(false, Ordering::Relaxed);
    for _ in 0..frames {
        graph.execute(&scene, &view, &view).unwrap();
    }
    assert!(!saw.load(Ordering::Relaxed), "nothing was written");
    assert_eq!(held(), Some(0));
}

#[test]
fn a_leased_texture_goes_once_its_passes_have_left() {
    a_texture_goes_after(true, helio_core::graph::TEXTURE_IDLE_FRAMES + 2);
}

#[test]
fn a_texture_a_pass_frees_as_it_leaves_is_kept_by_no_column() {
    a_texture_goes_after(false, 2);
}
