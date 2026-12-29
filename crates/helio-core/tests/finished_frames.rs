//! On a device the host shares, a finish thread frees the frames the GPU is
//! done with while the next one records, so the render thread's submit has
//! none left to free.

use helio_core::{PassContext, RenderGraph, RenderPass, Result};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
mod support;

/// Waits, while it records, for the last frame's work to be freed.
struct Waits {
    freed: Arc<Mutex<mpsc::Receiver<String>>>,
    seen: mpsc::Sender<String>,
    frame: u32,
}

impl RenderPass for Waits {
    fn name(&self) -> &'static str {
        "waits for the last frame"
    }
    fn execute(&mut self, _ctx: &mut PassContext) -> Result<()> {
        self.frame += 1;
        if self.frame > 1 {
            let freed = self.freed.lock().unwrap();
            if let Ok(thread) = freed.recv_timeout(Duration::from_secs(20)) {
                self.seen.send(thread).unwrap();
            }
        }
        Ok(())
    }
}

#[test]
fn a_finished_frame_is_freed_while_the_next_records() {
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
    let (free, freed) = mpsc::channel();
    let (seen, by) = mpsc::channel();
    let mut graph = RenderGraph::new_with_external_device(&device, &queue);
    graph.add_pass(Box::new(Waits {
        freed: Arc::new(Mutex::new(freed)),
        seen,
        frame: 0,
    }));
    graph.lock(1, 1);
    let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());

    graph.execute(&scene, &view, &view).unwrap();
    queue.on_submitted_work_done(move || {
        let thread = std::thread::current();
        let _ = free.send(thread.name().unwrap_or_default().to_owned());
    });
    graph.execute(&scene, &view, &view).unwrap();
    let thread = by
        .try_recv()
        .expect("the last frame's work freed while the next recorded");
    assert!(
        thread.starts_with("helio-encoder-finish"),
        "freed on `{thread}`"
    );
}
