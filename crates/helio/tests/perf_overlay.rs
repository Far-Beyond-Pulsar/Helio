//! A frame is drawn with the performance overlay on: its pass must not wait on itself.
//!
//! Needs a GPU device; without one the test skips.

#[macro_use]
mod common;

use common::{gpu_serial, Gpu, FORMAT};
use helio::{NamedPipeline, PassBuildContext, PipelineStatus};
use helio_core::RenderGraph;
use helio_pass_perf_overlay::{PerfOverlayMode, PerfOverlayPass, PerfOverlayShared};

fn overlay(mode: PerfOverlayMode) -> NamedPipeline {
    NamedPipeline::new("overlay", move |ctx: PassBuildContext<'_>| {
        let mut graph = RenderGraph::new_with_external_device(ctx.device, ctx.queue);
        let shared = PerfOverlayShared::new(ctx.device, 64, 64, None);
        let mut pass = PerfOverlayPass::new(ctx.device, shared, FORMAT);
        pass.set_mode(mode);
        graph.add_pass(Box::new(pass));
        graph.lock_sized(ctx.config.render_size());
        graph
    })
}

#[test]
fn a_frame_with_an_overlay_on_is_drawn() {
    let _serial = gpu_serial();
    let gpu = gpu_or_skip!("performance overlay");
    for mode in [
        PerfOverlayMode::PassOverdraw,
        PerfOverlayMode::TileLightCount,
        PerfOverlayMode::PassOutput,
    ] {
        let mut renderer = gpu.renderer([64, 64], Some(overlay(mode)));
        gpu.frame(&mut renderer);
        assert_eq!(renderer.pipeline_status(), &PipelineStatus::Ready);
    }
}
