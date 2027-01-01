//! A column read before it is written holds last frame's value. What that
//! value is after the graph's size changed or the graph was built again: the
//! blank of the new texture, never the old picture. Skipped without a GPU.

mod support;

use helio_core::graph::ports::{Access, Contract, Port, PortDecl, Texture, TextureType};
use helio_core::{PassContext, PortReads, RenderGraph, RenderPass, Result};
use std::sync::{Arc, Mutex};

const KEPT: Contract<Texture> = Contract::texture(
    "kept",
    TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
);

/// Copies the corner texel of last frame's `kept` out, and notes its size.
struct Reader {
    ports: Vec<PortDecl>,
    last: Port<Texture>,
    texel: wgpu::Buffer,
    size: Arc<Mutex<[u32; 2]>>,
}

impl RenderPass for Reader {
    fn name(&self) -> &'static str {
        "reader of the last frame"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }
    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let last = ctx.texture(self.last).expect("the graph's own texture");
        *self.size.lock().expect("no test thread panicked") = [last.width(), last.height()];
        ctx.graphics_cmds().copy_texture_to_buffer(
            last.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.texel,
                layout: wgpu::TexelCopyBufferLayout::default(),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }
}

/// Makes all of `kept` red.
struct Writer {
    ports: Vec<PortDecl>,
    out: Port<Texture>,
}

impl RenderPass for Writer {
    fn name(&self) -> &'static str {
        "writer of this frame"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }
    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let view = ctx.view(self.out);
        let attachments = [Some(wgpu::RenderPassColorAttachment {
            view: &view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::RED),
                store: wgpu::StoreOp::Store,
            },
        })];
        drop(ctx.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &attachments,
            ..Default::default()
        }));
        Ok(())
    }
}

struct Stage {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    scene: support::SceneInputAdapter,
    texel: wgpu::Buffer,
    size: Arc<Mutex<[u32; 2]>>,
}

impl Stage {
    fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).ok()?;
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let texel = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("the texel read"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Some(Self {
            scene: support::SceneInputAdapter::new(device.clone(), queue.clone()),
            device,
            queue,
            texel,
            size: Arc::default(),
        })
    }

    fn graph(&self, size: [u32; 2]) -> RenderGraph {
        let mut graph = RenderGraph::new(&self.device, &self.queue);
        let (ports, last) = support::declared(|io| io.read_as("last", KEPT, Access::CopySrc));
        graph.add_pass(Box::new(Reader {
            ports,
            last,
            texel: self.texel.clone(),
            size: Arc::clone(&self.size),
        }));
        let (ports, out) = support::declared(|io| io.write("out", KEPT, Access::ColorAttachment));
        graph.add_pass(Box::new(Writer { ports, out }));
        graph.lock(size[0], size[1]);
        graph
            .validate_dependencies()
            .expect("the read is of last frame");
        graph
    }

    /// Runs a frame; the size of last frame's column and its corner texel.
    fn frame(&self, graph: &mut RenderGraph) -> ([u32; 2], [u8; 4]) {
        let [width, height] = graph.render_size().output;
        let target = self
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("the frame's target"),
                size: wgpu::Extent3d {
                    width,
                    height,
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
        graph
            .execute(&self.scene, &target, &target)
            .expect("the frame renders");
        self.texel
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("the texel maps"));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the GPU finishes");
        let texel = {
            let mapped = self
                .texel
                .slice(..)
                .get_mapped_range()
                .expect("it is mapped");
            [mapped[0], mapped[1], mapped[2], mapped[3]]
        };
        self.texel.unmap();
        let size = *self.size.lock().expect("no test thread panicked");
        (size, texel)
    }
}

const BLANK: [u8; 4] = [0; 4];
const RED: [u8; 4] = [255, 0, 0, 255];

#[test]
fn a_resized_graph_keeps_no_picture_of_the_old_size() {
    let Some(stage) = Stage::new() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: retained columns after a resize");
        return;
    };
    let mut graph = stage.graph([32, 24]);
    assert_eq!(stage.frame(&mut graph), ([32, 24], BLANK), "a first frame");
    assert_eq!(stage.frame(&mut graph), ([32, 24], RED), "the frame before");

    for size in [[64, 48], [16, 12]] {
        graph.set_render_size(size[0], size[1]);
        assert_eq!(stage.frame(&mut graph), (size, BLANK), "after the resize");
        assert_eq!(stage.frame(&mut graph), (size, RED), "its own history");
    }

    graph.set_render_size(16, 12);
    assert_eq!(
        stage.frame(&mut graph),
        ([16, 12], RED),
        "a resize to the same size keeps what is still good"
    );
}

#[test]
fn a_rebuilt_graph_starts_its_own_history() {
    let Some(stage) = Stage::new() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: retained columns after a rebuild");
        return;
    };
    let mut old = stage.graph([32, 24]);
    stage.frame(&mut old);
    assert_eq!(stage.frame(&mut old), ([32, 24], RED));

    let mut rebuilt = stage.graph([32, 24]);
    rebuilt.inherit_persistent_state(&mut old);
    assert_eq!(stage.frame(&mut rebuilt), ([32, 24], BLANK));
    assert_eq!(stage.frame(&mut rebuilt), ([32, 24], RED));
}

/// The capture says what the schedule does: a read of last frame waits for no
/// pass, a read of this frame waits for its writer, and the texture lives from
/// its writer to its last reader.
#[test]
fn a_capture_lists_passes_dependencies_and_lifetimes() {
    let Some(stage) = Stage::new() else { return };
    let mut graph = RenderGraph::new(&stage.device, &stage.queue);
    let reader = |graph: &mut RenderGraph, label| {
        let (ports, last) = support::declared(|io| io.read_as(label, KEPT, Access::CopySrc));
        graph.add_pass(Box::new(Reader {
            ports,
            last,
            texel: stage.texel.clone(),
            size: Arc::clone(&stage.size),
        }));
    };
    reader(&mut graph, "last");
    let (ports, out) = support::declared(|io| io.write("out", KEPT, Access::ColorAttachment));
    graph.set_origin(Some("the writer's node"));
    graph.add_pass(Box::new(Writer { ports, out }));
    graph.set_origin(None);
    reader(&mut graph, "now");
    graph.lock(64, 32);

    let capture = graph.capture();
    let [before, writer, after] = &capture.passes[..] else {
        panic!("three passes: {capture}");
    };
    assert!(before.after.is_empty(), "{capture}");
    assert_eq!(writer.writes, ["kept"]);
    assert_eq!(writer.node.as_deref(), Some("the writer's node"));
    assert_eq!(after.reads, ["kept"]);
    assert_eq!(after.after, [1]);
    let [kept] = &capture.resources[..] else {
        panic!("one texture: {capture}");
    };
    assert_eq!((kept.first_pass, kept.last_pass), (1, 2), "{capture}");
    assert_eq!((kept.width, kept.height), (64, 32));
    println!("{capture}");
}
