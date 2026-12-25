//! Lets the tests that need a GPU skip on a machine without one.

/// Whether there is no graphics adapter at all, saying so for `test`.
pub(crate) fn no_adapter(test: &str) -> bool {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let missing =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .is_err();
    if missing {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: {test}");
    }
    missing
}
