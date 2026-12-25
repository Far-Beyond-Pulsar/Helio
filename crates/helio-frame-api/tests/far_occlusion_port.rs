//! The far indirect occlusion texture (`indirect_occlusion::FAR`) exists only
//! when a pass writes it (Helio#424): a reader alone gets no view (it binds its
//! own 1x1 stand-in) and the graph allocates nothing. Runs on wgpu's no-op device.

#[path = "../../helio-core/tests/support.rs"]
mod support;

use std::sync::{Arc, Mutex};

use helio_core::graph::ports::{Access, PortDecl};
use helio_core::{PassContext, RenderGraph, RenderPass, Result};
use helio_frame_api::lighting::indirect_occlusion::FAR;

type Run = Box<dyn FnMut(&mut PassContext) + Send + Sync>;

/// A pass made of a closure.
struct Probe {
    name: &'static str,
    ports: Vec<PortDecl>,
    run: Run,
}

impl RenderPass for Probe {
    fn name(&self) -> &'static str {
        self.name
    }
    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }
    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        (self.run)(ctx);
        Ok(())
    }
}

/// The width of the texture a reader of `FAR` is handed (none: `None`), and the
/// bytes of the textures the graph allocated, in an 8x8 frame.
fn read_far(with_writer: bool) -> (Option<u32>, u64) {
    let (device, queue) = wgpu::Device::noop(&Default::default());
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let target = device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 8,
                height: 8,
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
    if with_writer {
        let (ports, _) = support::declared(|io| {
            io.write("indirect_occlusion_far", FAR, Access::ColorAttachment)
        });
        graph.add_pass(Box::new(Probe {
            name: "far writer",
            ports,
            run: Box::new(|_| {}),
        }));
    }
    let (ports, far) = support::declared(|io| io.maybe("indirect_occlusion_far", FAR));
    let width = Arc::new(Mutex::new(None));
    let seen = width.clone();
    graph.add_pass(Box::new(Probe {
        name: "far reader",
        ports,
        run: Box::new(move |ctx| {
            *seen.lock().unwrap() = ctx
                .ports
                .read()
                .try_view(far)
                .map(|view| view.texture().width());
        }),
    }));
    graph.lock(8, 8);
    graph.validate_dependencies().expect("wired");
    let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());
    graph.execute(&scene, &target, &target).unwrap();
    let width = *width.lock().unwrap();
    (width, graph.texture_bytes())
}

#[test]
fn the_texture_exists_only_when_a_pass_writes_it() {
    assert_eq!(
        read_far(false),
        (None, 0),
        "a reader alone allocates nothing"
    );
    let (width, bytes) = read_far(true);
    assert_eq!(width, Some(8), "the writer's texture, at the frame's size");
    assert!(bytes > 0, "the graph holds it");
}
