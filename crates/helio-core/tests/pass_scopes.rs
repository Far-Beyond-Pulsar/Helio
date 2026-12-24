//! A frame profile names each pass's work, including the `publish` and the
//! reflected bind groups that sit outside its execute scope, and records
//! nothing while the profiler is off.

use helio_core::{PassContext, RenderGraph, RenderPass, ResourceRegistry, Result};
use std::sync::Arc;
mod support;

struct Probe;
impl RenderPass for Probe {
    fn name(&self) -> &'static str {
        "scope probe"
    }
    fn execute(&mut self, _ctx: &mut PassContext) -> Result<()> {
        Ok(())
    }
    fn publish<'a>(&self, _frame: &mut ResourceRegistry<'a>) {}
}

/// Every name the graph gives the probe's work.
const NAMES: [&str; 4] = [
    "scope probe",
    "scope probe::prepare",
    "scope probe::publish",
    "RenderGraph: apply reflected bind groups",
];

#[test]
fn a_frame_profile_names_a_passes_work_only_while_recording() {
    let (device, queue) = wgpu::Device::noop(&Default::default());
    let device = Arc::new(device);
    let queue = Arc::new(queue);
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
    let mut graph = RenderGraph::new(&device, &queue);
    graph.add_pass(Box::new(Probe));
    graph.lock(1, 1);
    let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());

    profiling::disable_profiling();
    profiling::clear_events();
    graph.execute(&scene, &view, &view).unwrap();
    let idle = profiling::collect_events();
    assert!(
        idle.iter().all(|e| !NAMES.contains(&e.name.as_str())),
        "recorded while off"
    );

    profiling::enable_profiling();
    graph.execute(&scene, &view, &view).unwrap();
    profiling::disable_profiling();
    let recorded = profiling::collect_events();
    for name in NAMES {
        assert!(
            recorded.iter().any(|e| e.name == name),
            "no `{name}` scope in {:?}",
            recorded.iter().map(|e| e.name.as_str()).collect::<Vec<_>>()
        );
    }
}
