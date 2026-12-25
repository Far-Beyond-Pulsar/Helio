use helio_core::{PassContext, RenderGraph, RenderPass, Result};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

struct Original;
impl RenderPass for Original {
    fn name(&self) -> &'static str {
        "original"
    }
    fn execute(&mut self, _: &mut PassContext) -> Result<()> {
        Ok(())
    }
}

struct BundleObserver {
    builds: Arc<AtomicUsize>,
    expect_resize: bool,
    size: Arc<Mutex<Option<[u32; 2]>>>,
}

impl RenderPass for BundleObserver {
    fn name(&self) -> &'static str {
        "bundle observer"
    }
    fn execute(&mut self, _: &mut PassContext) -> Result<()> {
        Ok(())
    }
    fn on_resize(&mut self, _: &wgpu::Device, size: helio_core::RenderSize) {
        let [width, height] = size.internal;
        *self.size.lock().unwrap() = Some([width, height]);
    }
    fn build_gpu_render_bundle(
        &mut self,
        _: &wgpu::Device,
        _: helio_core::PassRead<'_>,
    ) -> Option<wgpu::RenderBundle> {
        if self.expect_resize {
            assert_eq!(
                *self.size.lock().unwrap(),
                Some([8, 16]),
                "replacement must receive its size before bundles are built"
            );
        }
        self.builds.fetch_add(1, Ordering::SeqCst);
        None
    }
}

#[test]
fn replacement_rebuilds_dependent_bundles_even_when_chains_do_not_change() {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: render graph replacement");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let device = Arc::new(device);
    for locked in [false, true] {
        let mut graph = RenderGraph::new(&device, &queue);
        graph.add_pass(Box::new(Original));
        let dependent_builds = Arc::new(AtomicUsize::new(0));
        graph.add_pass(Box::new(BundleObserver {
            builds: dependent_builds.clone(),
            expect_resize: false,
            size: Arc::default(),
        }));
        if locked {
            graph.lock(8, 16);
        } else {
            graph.init_transients(8, 16);
        }
        let prior_builds = dependent_builds.load(Ordering::SeqCst);
        assert!(prior_builds > 0);
        let replacement_builds = Arc::new(AtomicUsize::new(0));
        let size = Arc::new(Mutex::new(None));
        graph.replace_pass_at(
            0,
            Box::new(BundleObserver {
                builds: replacement_builds.clone(),
                expect_resize: true,
                size: size.clone(),
            }),
        );
        assert!(replacement_builds.load(Ordering::SeqCst) > 0);
        assert!(
            dependent_builds.load(Ordering::SeqCst) > prior_builds,
            "a later bundle must be rebuilt when an earlier resource publisher changes"
        );
        assert_eq!(*size.lock().unwrap(), Some([8, 16]));
    }
}
