//! A pass looks a scene buffer up, another thread grows its pool, and the pass
//! binds what it looked up after the notice has gone out. The graph's frame end
//! lets the group go, so a pass that then goes idle keeps no old buffer.

use helio_core::gpu_cache::{release_replaced_buffer, GpuCache};
use helio_core::{PassContext, RenderGraph, RenderPass, Result};
use std::sync::Arc;
mod support;

struct BindsLate {
    cache: Arc<GpuCache>,
    old: wgpu::Buffer,
}

impl RenderPass for BindsLate {
    fn name(&self) -> &'static str {
        "binds after the growth"
    }
    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        release_replaced_buffer(&self.old);
        let layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.old.as_entire_binding(),
                }],
            },
        );
        assert_eq!(self.cache.len(), 1, "the notice went out before this bind");
        Ok(())
    }
}

#[test]
fn a_bind_made_after_the_notice_goes_when_the_frame_ends() {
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
    let cache = Arc::new(GpuCache::new());
    let mut graph = RenderGraph::new_with_external_device(&device, &queue);
    graph.add_pass(Box::new(BindsLate {
        cache: cache.clone(),
        old: device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        }),
    }));
    graph.lock(1, 1);
    let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());

    graph.execute(&scene, &view, &view).unwrap();
    assert!(cache.is_empty(), "the frame end let the late group go");
}
