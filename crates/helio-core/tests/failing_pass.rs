//! A pass that fails frame after frame is left out, so that the picture goes
//! on; one the others need goes on failing the frame.

mod support;

use helio_core::graph::ports::{Access, Contract, PortDecl, Texture, TextureType};
use helio_core::graph::RunState;
use helio_core::{PassContext, PrepareContext, RenderGraph, RenderPass, Result};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

const COLOR: Contract<Texture> = Contract::texture(
    "color",
    TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
);
const EXTRA: Contract<Texture> = Contract::texture(
    "extra",
    TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
);

/// Counts its frames, and fails them while `fails` is set.
struct Pass {
    name: &'static str,
    ports: Vec<PortDecl>,
    fails: Arc<AtomicBool>,
    fails_in_prepare: bool,
    ran: Arc<AtomicUsize>,
}

impl Pass {
    fn answer(&self, here: bool) -> Result<()> {
        if here && self.fails.load(Ordering::Relaxed) {
            return Err(helio_core::Error::InvalidPassConfig("a broken file".into()));
        }
        Ok(())
    }
}

impl RenderPass for Pass {
    fn name(&self) -> &'static str {
        self.name
    }
    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }
    fn prepare(&mut self, _: &PrepareContext) -> Result<()> {
        self.answer(self.fails_in_prepare)
    }
    fn execute(&mut self, _: &mut PassContext) -> Result<()> {
        self.answer(!self.fails_in_prepare)?;
        self.ran.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

struct Rig {
    graph: RenderGraph,
    scene: support::SceneInputAdapter,
    target: wgpu::TextureView,
    /// Of the maker, the extra pass and the reader.
    fails: [Arc<AtomicBool>; 3],
    ran: [Arc<AtomicUsize>; 3],
}

impl Rig {
    /// "maker" writes the colour that "reader" reads; nobody needs "extra".
    fn new(fails_in_prepare: bool) -> Self {
        let (device, queue) = wgpu::Device::noop(&Default::default());
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let mut graph = RenderGraph::new(&device, &queue);
        let fails: [Arc<AtomicBool>; 3] = Default::default();
        let ran: [Arc<AtomicUsize>; 3] = Default::default();
        let (maker, _) = support::declared(|io| io.write("color", COLOR, Access::ColorAttachment));
        let (extra, _) = support::declared(|io| io.write("extra", EXTRA, Access::ColorAttachment));
        let (reader, _) = support::declared(|io| io.read("color", COLOR));
        let passes = [("maker", maker), ("extra", extra), ("reader", reader)];
        for (i, (name, ports)) in passes.into_iter().enumerate() {
            graph.add_pass(Box::new(Pass {
                name,
                ports,
                fails: fails[i].clone(),
                fails_in_prepare,
                ran: ran[i].clone(),
            }));
        }
        graph.lock(4, 4);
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
        Self {
            graph,
            scene: support::SceneInputAdapter::new(device, queue),
            target,
            fails,
            ran,
        }
    }

    /// How many of `frames` frames were drawn.
    fn drawn(&mut self, frames: usize) -> usize {
        (0..frames)
            .filter(|_| {
                self.graph
                    .execute(&self.scene, &self.target, &self.target)
                    .is_ok()
            })
            .count()
    }

    fn fail(&self, pass: usize, fails: bool) {
        self.fails[pass].store(fails, Ordering::Relaxed);
    }

    fn ran(&self, pass: usize) -> usize {
        self.ran[pass].load(Ordering::Relaxed)
    }

    fn failed(&self) -> Vec<&'static str> {
        let states = self.graph.pass_states().into_iter();
        states
            .filter(|state| matches!(&state.state, RunState::Failed(why) if why.contains("broken")))
            .map(|state| state.pass)
            .collect()
    }
}

#[test]
fn the_picture_goes_on_without_a_pass_that_keeps_failing() {
    for in_prepare in [false, true] {
        let mut rig = Rig::new(in_prepare);
        assert_eq!(rig.drawn(2), 2);
        rig.fail(1, true);
        assert_eq!(rig.drawn(10), 7, "three frames failed");
        assert_eq!(rig.failed(), ["extra"]);
        assert_eq!((rig.ran(1), rig.ran(2)), (2, 9));

        // It may try again at another size.
        rig.fail(1, false);
        rig.graph.set_render_size(8, 8);
        assert_eq!(rig.drawn(2), 2);
        assert!(rig.failed().is_empty());
        assert_eq!(rig.ran(1), 4);
    }
}

#[test]
fn failures_with_a_good_frame_between_them_leave_nothing_out() {
    let mut rig = Rig::new(false);
    for _ in 0..4 {
        rig.fail(1, true);
        assert_eq!(rig.drawn(2), 0);
        rig.fail(1, false);
        assert_eq!(rig.drawn(1), 1);
    }
    assert!(rig.failed().is_empty());
}

#[test]
fn a_pass_the_others_need_goes_on_failing_and_comes_back_by_itself() {
    let mut rig = Rig::new(false);
    rig.fail(0, true);
    assert_eq!(rig.drawn(6), 0);
    assert!(rig.failed().is_empty());
    rig.fail(0, false);
    assert_eq!(rig.drawn(1), 1);
    assert_eq!(rig.ran(2), 1);
}
