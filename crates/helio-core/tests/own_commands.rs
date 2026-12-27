//! A pass's own command buffer runs at the pass's place in the graph.

use helio_core::{PassContext, RenderGraph, RenderPass, Result};
use std::sync::Arc;
mod support;

/// Writes one of `values` into `cell`, and with `kept` copies the cell there
/// in a command buffer of its own.
struct Write {
    values: wgpu::Buffer,
    index: u64,
    cell: wgpu::Buffer,
    kept: Option<wgpu::Buffer>,
}

impl RenderPass for Write {
    fn name(&self) -> &'static str {
        "write"
    }

    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let from = self.index * 4;
        ctx.graphics_cmds()
            .copy_buffer_to_buffer(&self.values, from, &self.cell, 0, 4);
        if let Some(kept) = &self.kept {
            let mut own = ctx.device.create_command_encoder(&Default::default());
            own.copy_buffer_to_buffer(&self.cell, 0, kept, 0, 4);
            ctx.submit_after(own.finish());
        }
        Ok(())
    }
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> u32 {
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, 4);
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = readback.slice(..).get_mapped_range().unwrap();
    u32::from_le_bytes(bytes[..4].try_into().unwrap())
}

#[test]
fn a_passs_own_commands_run_between_it_and_the_next() {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let (device, queue) =
        pollster::block_on(adapter.request_device(&Default::default())).expect("a device");
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let buffer = |size| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let values = buffer(16);
    queue.write_buffer(&values, 0, bytemuck::cast_slice(&[1u32, 2, 3, 4]));
    let view = device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d::default(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    // Stepped, every pass is a submission of its own.
    for stepped in [false, true] {
        let cell = buffer(4);
        let kept = [buffer(4), buffer(4)];
        let mut graph = RenderGraph::new(&device, &queue);
        for (index, keeps) in [None, Some(&kept[0]), None, Some(&kept[1])]
            .into_iter()
            .enumerate()
        {
            graph.add_pass(Box::new(Write {
                values: values.clone(),
                index: index as u64,
                cell: cell.clone(),
                kept: keeps.cloned(),
            }));
        }
        graph.lock(1, 1);
        graph.set_pass_stepping(stepped);
        let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());
        for _ in 0..2 {
            graph.execute(&scene, &view, &view).unwrap();
        }
        let found = kept.each_ref().map(|kept| read(&device, &queue, kept));
        assert_eq!(found, [2, 4], "stepped={stepped}");
    }
}
