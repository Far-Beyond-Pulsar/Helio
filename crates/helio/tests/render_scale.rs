//! The render scale has one owner, the renderer: the host's scale applies
//! while temporal super resolution is off, the preset's while it is on, and a
//! host that sets both every frame rebuilds nothing.
//!
//! Needs a GPU device; without one the tests skip.

#[macro_use]
mod common;

use std::sync::Arc;

use common::{gpu_serial, Gpu};
use helio::{
    GraphRebuilder, NamedPipeline, PassBuildContext, Renderer, RendererConfig, TsrQuality,
};
use helio_core::RenderGraph;

/// A graph with no passes, which a rebuild makes again: only the rebuilds
/// matter here.
fn empty_graph(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    config: &RendererConfig,
) -> RenderGraph {
    let mut graph = RenderGraph::new_with_external_device(device, queue);
    graph.lock_sized(config.render_size());
    let rebuilder: GraphRebuilder =
        Arc::new(|device, queue, config, _, _, _, _| Ok(empty_graph(device, queue, &config)));
    graph.set_graph_data(rebuilder);
    graph
}

fn empty_pipeline() -> NamedPipeline {
    NamedPipeline::new("empty", |ctx: PassBuildContext<'_>| {
        empty_graph(ctx.device, ctx.queue, &ctx.config)
    })
}

/// What a host does every frame with its two settings.
fn frame(gpu: &Gpu, renderer: &mut Renderer, tsr: Option<TsrQuality>, scale: f32) {
    renderer.set_tsr_quality(tsr);
    renderer.set_render_scale(scale);
    gpu.frame(renderer);
}

#[test]
fn a_host_setting_both_every_frame_rebuilds_only_on_a_change() {
    let _serial = gpu_serial();
    let Some(gpu) = common::gpu() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut renderer = gpu.renderer([64, 64], Some(empty_pipeline()));
    for scale in [1.0, 0.5] {
        for _ in 0..2 {
            frame(&gpu, &mut renderer, None, scale);
        }
        let revision = renderer.graph_revision();
        for _ in 0..5 {
            frame(&gpu, &mut renderer, None, scale);
            assert_eq!(renderer.render_scale(), scale);
        }
        assert_eq!(
            renderer.graph_revision(),
            revision,
            "TSR off at scale {scale} rebuilt the graph every frame"
        );
    }

    // On: the preset's scale, whatever the host's. One rebuild.
    let revision = renderer.graph_revision();
    for _ in 0..5 {
        frame(&gpu, &mut renderer, Some(TsrQuality::Performance), 1.0);
        assert_eq!(
            renderer.render_scale(),
            TsrQuality::Performance.render_scale()
        );
    }
    assert_eq!(renderer.graph_revision(), revision + 1);

    // Off again: back to the host's, set while TSR was on.
    for _ in 0..5 {
        frame(&gpu, &mut renderer, None, 1.0);
        assert_eq!(renderer.render_scale(), 1.0);
    }
    assert_eq!(renderer.graph_revision(), revision + 2);
}
