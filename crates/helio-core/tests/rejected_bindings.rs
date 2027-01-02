//! A binding that wgpu rejects in a frame names the node it came from: the
//! thread's owner ([`helio_core::vram::current`]) when the device's error
//! handler runs, which a host logs. A bind group wgpu refuses is reported
//! where the pass makes it; a wrong or missing one at a dispatch is reported
//! only when the encoder is finished, outside the pass.

mod support;

use helio_core::{PassContext, RenderGraph, RenderPass, Result};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, PartialEq)]
enum Fault {
    /// A bind group whose buffer lacks the usage its layout asks for.
    Group,
    /// A dispatch with no bind group set.
    Missing,
}

struct Faulty {
    fault: Fault,
    pipeline: wgpu::ComputePipeline,
    wrong: wgpu::Buffer,
}

impl RenderPass for Faulty {
    fn name(&self) -> &'static str {
        "faulty"
    }

    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let layout = self.pipeline.get_bind_group_layout(0);
        let group = (self.fault == Fault::Group).then(|| {
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("faulty group"),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.wrong.as_entire_binding(),
                }],
            })
        });
        let descriptor = wgpu::ComputePassDescriptor::default();
        let mut pass = ctx.begin_compute_pass(&descriptor);
        pass.set_pipeline(&self.pipeline);
        if let Some(group) = &group {
            pass.set_bind_group(0, group, &[]);
        }
        pass.dispatch_workgroups(1, 1, 1);
        Ok(())
    }
}

const SHADER: &str = "
@group(0) @binding(0) var<storage, read_write> rows: array<u32>;
@compute @workgroup_size(1) fn main() { rows[0] = 1u; }";

/// Each error of one frame with the owner its handler saw, or `None` with no
/// adapter.
fn errors(fault: Fault, breakdown: bool) -> Option<Vec<(Option<String>, String)>> {
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("skipping: no GPU adapter available");
        return None;
    };
    let (device, queue) =
        pollster::block_on(adapter.request_device(&Default::default())).expect("a device");
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = seen.clone();
    device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
        let owner = helio_core::vram::current();
        sink.lock().unwrap().push((owner, error.to_string()));
    }));
    let module = helio_core::shader::module(&device, "faulty", SHADER);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: None,
        compilation_options: Default::default(),
        cache: None,
    });
    let wrong = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    let mut graph = RenderGraph::new(&device, &queue);
    graph.set_finish_breakdown(breakdown);
    {
        let _node = helio_core::vram::node("test.faulty");
        graph.add_pass(Box::new(Faulty {
            fault,
            pipeline,
            wrong,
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
    let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());
    graph.execute(&scene, &target, &target).expect("a frame");
    let seen = seen.lock().unwrap().clone();
    Some(seen)
}

/// The owner of the first error whose message holds `text`.
fn owner_of<'a>(errors: &'a [(Option<String>, String)], text: &str) -> &'a str {
    let (owner, _) = errors
        .iter()
        .find(|(_, message)| message.contains(text))
        .unwrap_or_else(|| panic!("no `{text}` error in {errors:?}"));
    owner
        .as_deref()
        .unwrap_or_else(|| panic!("no owner: {errors:?}"))
}

#[test]
fn a_rejected_bind_group_names_its_node() {
    let Some(errors) = errors(Fault::Group, false) else {
        return;
    };
    assert_eq!(owner_of(&errors, "create_bind_group"), "Helio/test.faulty");
}

#[test]
fn a_rejected_dispatch_names_the_stream_and_how_to_name_the_node() {
    let Some(errors) = errors(Fault::Missing, false) else {
        return;
    };
    let owner = owner_of(&errors, "CommandEncoder::finish");
    assert!(owner.starts_with("Helio/frame compute"), "{owner}");
    assert!(owner.contains("HELIO_FINISH_BREAKDOWN"), "{owner}");
}

#[test]
fn a_rejected_dispatch_names_its_node_with_the_finish_breakdown() {
    let Some(errors) = errors(Fault::Missing, true) else {
        return;
    };
    assert_eq!(
        owner_of(&errors, "CommandEncoder::finish"),
        "Helio/test.faulty"
    );
}
