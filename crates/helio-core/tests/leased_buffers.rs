//! A buffer a pass leases for a graph resource
//! (`PassContext::lease_buffer`) is its readers' until the last pass that
//! declares the name, then the next stage's.

use helio_core::{PassContext, RenderGraph, RenderPass, ResourceRegistry, Result};
use std::sync::{Arc, Mutex};
mod support;

/// What each pass saw, in order.
type Seen = Arc<Mutex<Vec<(&'static str, Option<wgpu::Buffer>)>>>;

/// Leases `name` and publishes it.
struct Writes {
    pass: &'static str,
    name: &'static [&'static str],
    held: Option<wgpu::Buffer>,
    seen: Seen,
}

impl RenderPass for Writes {
    fn name(&self) -> &'static str {
        self.pass
    }
    fn writes(&self) -> &'static [&'static str] {
        self.name
    }
    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let buffer = ctx.lease_buffer(self.name[0], "rows", 4 << 20);
        self.seen
            .lock()
            .unwrap()
            .push((self.pass, Some(buffer.clone())));
        self.held = Some(buffer);
        Ok(())
    }
    fn publish<'a>(&self, frame: &mut ResourceRegistry<'a>) {
        if let Some(buffer) = &self.held {
            frame.write_buffer_binding(self.name[0], buffer, self.pass);
        }
    }
}

/// Looks `name` up, having declared `reads`.
struct Reads {
    pass: &'static str,
    name: &'static str,
    reads: &'static [&'static str],
    seen: Seen,
}

impl RenderPass for Reads {
    fn name(&self) -> &'static str {
        self.pass
    }
    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }
    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let buffer = ctx.registry.buffer_binding(self.name).cloned();
        self.seen.lock().unwrap().push((self.pass, buffer));
        Ok(())
    }
}

#[test]
fn a_leased_buffer_is_its_readers_then_the_next_stage_s() {
    let (device, queue) = wgpu::Device::noop(&Default::default());
    let (device, queue) = (Arc::new(device), Arc::new(queue));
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
    let view = target.create_view(&Default::default());
    let seen = Seen::default();
    let writes = |pass, name| Writes {
        pass,
        name,
        held: None,
        seen: seen.clone(),
    };
    let reads = |pass, name, reads| Reads {
        pass,
        name,
        reads,
        seen: seen.clone(),
    };
    let mut graph = RenderGraph::new(&device, &queue);
    graph.add_pass(Box::new(writes("first rays", &["first"])));
    graph.add_pass(Box::new(writes("beside", &["beside"])));
    graph.add_pass(Box::new(reads("first's reader", "first", &["first"])));
    graph.add_pass(Box::new(reads("undeclared reader", "first", &[])));
    graph.add_pass(Box::new(writes("second rays", &["second"])));
    graph.add_pass(Box::new(reads("beside's reader", "beside", &["beside"])));
    graph.add_pass(Box::new(reads("second's reader", "second", &["second"])));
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
        assert_eq!(of("undeclared reader"), None, "nothing, not another's rows");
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
