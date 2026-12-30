use std::sync::Arc;

use helio_pass_hiz::HiZBuildPass;

async fn compile_on_available_backends() -> usize {
    // Every backend, GL included, on purpose: this is the only device-creating
    // test in its binary, so no device creation races its GL threads' exit
    // (see `helio_core::wgpu_instance_descriptor`).
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;

    for adapter in &adapters {
        let info = adapter.get_info();
        let backend = format!("{:?}", info.backend);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("HiZ Portability Test Device"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .unwrap_or_else(|error| panic!("{backend} adapter must create a device: {error}"));
        device.on_uncaptured_error(Arc::new(move |error| {
            panic!("HiZ {backend} validation error: {error:?}");
        }));

        let _pass = HiZBuildPass::new(&device, &queue, 1280, 720);
    }

    adapters.len()
}

#[test]
fn pipelines_compile_on_every_available_backend() {
    if pollster::block_on(compile_on_available_backends()) == 0 {
        eprintln!("skipping HiZ portability test: no GPU adapter available");
    }
}
