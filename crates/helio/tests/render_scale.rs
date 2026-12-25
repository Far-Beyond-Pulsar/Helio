//! The render scale has one owner, the renderer: the host's scale applies
//! while temporal super resolution is off, the preset's while it is on, and a
//! host that sets both every frame rebuilds nothing.
//!
//! Needs a GPU device; without one the tests skip.

#[macro_use]
mod common;

use std::sync::{Arc, Mutex};

use common::{gpu_serial, Gpu};
use helio::{
    GraphRebuilder, NamedPipeline, PassBuildContext, Renderer, RendererConfig, TsrQuality,
};
use helio_core::{PassContext, PrepareContext, RenderGraph, RenderPass};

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

/// A pass that asks for a jittered camera or not, and keeps the jitter the
/// frame it draws in was given.
struct JitterProbe {
    asks: bool,
    given: Arc<Mutex<[f32; 2]>>,
}

impl RenderPass for JitterProbe {
    fn name(&self) -> &'static str {
        "JitterProbe"
    }

    fn requires_camera_jitter(&self) -> bool {
        self.asks
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> helio_core::Result<()> {
        let jitter = ctx.camera_data.jitter_frame;
        *self.given.lock().unwrap() = [jitter[0], jitter[1]];
        Ok(())
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

/// A graph whose one pass wants the camera jittered while TSR is on.
fn probe_graph(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    config: &RendererConfig,
    given: &Arc<Mutex<[f32; 2]>>,
) -> RenderGraph {
    let mut graph = RenderGraph::new_with_external_device(device, queue);
    graph.add_pass(Box::new(JitterProbe {
        asks: config.tsr_quality.is_some(),
        given: given.clone(),
    }));
    graph.lock_sized(config.render_size());
    let given = given.clone();
    let rebuilder: GraphRebuilder = Arc::new(move |device, queue, config, _, _, _, _| {
        Ok(probe_graph(device, queue, &config, &given))
    });
    graph.set_graph_data(rebuilder);
    graph
}

/// TSR turned on or off after the pipeline was built, by a settings menu or by
/// a setting that arrives late: without the jitter it only repeats the same
/// samples (no anti-aliasing at all), and a graph without it shakes with it.
#[test]
fn the_camera_jitters_exactly_while_tsr_is_on() {
    let _serial = gpu_serial();
    let Some(gpu) = common::gpu() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let given = Arc::new(Mutex::new([0.0; 2]));
    let probe = given.clone();
    let pipeline = NamedPipeline::new("probe", move |ctx: PassBuildContext<'_>| {
        probe_graph(ctx.device, ctx.queue, &ctx.config, &probe)
    });
    let mut renderer = gpu.renderer([64, 64], Some(pipeline));
    for (step, tsr) in [None, Some(TsrQuality::Native), None]
        .into_iter()
        .enumerate()
    {
        for _ in 0..5 {
            frame(&gpu, &mut renderer, tsr, 1.0);
        }
        let jitter = *given.lock().unwrap();
        assert_eq!(
            jitter != [0.0; 2],
            tsr.is_some(),
            "step {step}, TSR {tsr:?}: the camera's jitter is {jitter:?}"
        );
    }
}


/// A build off the frame thread takes frames: until its graph draws, the old
/// one does at its own scale.
#[test]
fn a_new_scale_shows_with_the_graph_built_for_it() {
    let _serial = gpu_serial();
    let Some(gpu) = common::gpu() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut renderer = gpu.renderer([64, 64], Some(empty_pipeline()));
    frame(&gpu, &mut renderer, None, 1.0);
    renderer.set_blocking_builds(false);
    let revision = renderer.graph_revision();
    for _ in 0..1000 {
        frame(&gpu, &mut renderer, Some(TsrQuality::Performance), 1.0);
        let swapped = renderer.graph_revision() != revision;
        assert_eq!(renderer.render_scale(), if swapped { 0.5 } else { 1.0 });
        if swapped {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    panic!("the graph for the new scale never drew");
}

/// `TsrQuality::Dynamic` ends at its lowest scale under a budget nothing
/// fits, and stays where it is without one.
#[test]
fn the_dynamic_scale_follows_the_frame_budget() {
    let _serial = gpu_serial();
    let Some(gpu) = common::gpu() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut renderer = gpu.renderer([64, 64], Some(empty_pipeline()));
    let dynamic = Some(TsrQuality::Dynamic);
    for _ in 0..100 {
        frame(&gpu, &mut renderer, dynamic, 1.0);
    }
    assert_eq!(renderer.render_scale(), TsrQuality::Dynamic.render_scale());
    if renderer.gpu_frame_ms().is_none_or(|ms| ms <= 0.0) {
        eprintln!("skipping: no GPU frame time");
        return;
    }
    renderer.set_frame_budget(Some(std::time::Duration::from_nanos(1)));
    for _ in 0..200 {
        frame(&gpu, &mut renderer, dynamic, 1.0);
    }
    assert_eq!(renderer.render_scale(), 0.5);
}
