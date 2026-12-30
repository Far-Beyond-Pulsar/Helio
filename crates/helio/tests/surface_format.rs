//! The output's format changes while the renderer runs, as it does when a
//! window goes from an SDR display to an HDR one: the graph of the old format
//! draws on until the new one is built, and the switch is made where the host
//! asks for its next target.
//!
//! Needs a GPU device; without one the tests skip.

#[macro_use]
mod common;

use std::sync::{Arc, Mutex};

use common::{gpu_serial, Gpu, FORMAT};
use helio::{
    GraphRebuilder, NamedPipeline, PassBuildContext, PipelineStatus, Renderer, HDR_TARGET,
};
use helio_core::RenderGraph;

/// The formats the graphs were built for.
type Built = Arc<Mutex<Vec<wgpu::TextureFormat>>>;

fn graph(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    config: &helio::RendererConfig,
    built: &Built,
) -> RenderGraph {
    built.lock().unwrap().push(config.surface_format);
    let mut empty = RenderGraph::new_with_external_device(device, queue);
    empty.lock_sized(config.render_size());
    let built = built.clone();
    let rebuilder: GraphRebuilder = Arc::new(move |device, queue, config, _, _, _, _| {
        Ok(graph(device, queue, &config, &built))
    });
    empty.set_graph_data(rebuilder);
    empty
}

fn pipeline(built: &Built) -> NamedPipeline {
    let built = built.clone();
    NamedPipeline::new("formats", move |ctx: PassBuildContext<'_>| {
        graph(ctx.device, ctx.queue, &ctx.config, &built)
    })
}

/// One frame as a host draws it, into the format the renderer asks for.
fn frame(gpu: &Gpu, renderer: &mut Renderer) -> wgpu::TextureFormat {
    let format = renderer.target_format();
    gpu.draw(renderer, format);
    format
}

#[test]
fn a_running_renderer_goes_to_another_format_and_back() {
    let _serial = gpu_serial();
    let gpu = gpu_or_skip!("surface format");
    let built = Built::default();
    let mut renderer = gpu.renderer([64, 64], Some(pipeline(&built)));
    assert_eq!(frame(&gpu, &mut renderer), FORMAT);

    // Built beside the frames: they go on in the old format until it is there.
    renderer.set_blocking_builds(false);
    for (from, to) in [(FORMAT, HDR_TARGET), (HDR_TARGET, FORMAT)] {
        renderer.set_surface_format(to);
        assert_eq!(frame(&gpu, &mut renderer), from, "nothing is built yet");
        let mut format = from;
        for _ in 0..500 {
            format = frame(&gpu, &mut renderer);
            if format == to {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(format, to);
        assert_eq!(renderer.pipeline_status(), &PipelineStatus::Ready);
        assert!(!renderer.pipeline_change_pending());
    }
    assert_eq!(*built.lock().unwrap(), [FORMAT, HDR_TARGET, FORMAT]);

    // A host that waits for its builds has it at once.
    renderer.set_blocking_builds(true);
    renderer.set_surface_format(HDR_TARGET);
    assert_eq!(frame(&gpu, &mut renderer), HDR_TARGET);
}

#[test]
fn the_status_screen_and_a_pipeline_after_it_follow_the_format() {
    let _serial = gpu_serial();
    let gpu = gpu_or_skip!("surface format of the status screen");
    let mut renderer = gpu.renderer([64, 64], None);
    renderer.set_blocking_builds(false);
    renderer.set_surface_format(HDR_TARGET);
    assert_eq!(frame(&gpu, &mut renderer), HDR_TARGET);

    // A pipeline asked for in one format, which changes while it builds.
    let built = Built::default();
    renderer.set_pipeline(Some(pipeline(&built)));
    frame(&gpu, &mut renderer);
    renderer.set_surface_format(FORMAT);
    let mut format = HDR_TARGET;
    for _ in 0..500 {
        format = frame(&gpu, &mut renderer);
        if renderer.pipeline_status().is_ready() && !renderer.pipeline_change_pending() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(renderer.pipeline_status().is_ready());
    assert!(!renderer.pipeline_change_pending());
    assert_eq!(format, FORMAT);
    assert_eq!(built.lock().unwrap().last(), Some(&FORMAT));
}
