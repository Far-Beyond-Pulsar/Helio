//! The render scale has one owner, the renderer: the host's scale applies
//! while temporal super resolution is off, the preset's while it is on, and a
//! host that sets both every frame rebuilds nothing. Another scale resizes the
//! graph that draws; only turning the upscaler on or off builds another.
//!
//! Needs a GPU device; without one the tests skip.

#[macro_use]
mod common;

use std::sync::{Arc, Mutex};

use common::{gpu_serial, Gpu};
use helio::{
    GraphRebuilder, NamedPipeline, PassBuildContext, Renderer, RendererConfig, TsrQuality,
};
use helio_core::graph::ports::{Io, Port, PortDecl, Value};
use helio_core::{PassContext, PassIo, PrepareContext, RenderGraph, RenderPass};
use helio_frame_api::upscale::{self, CameraSampling, UpscaleControl};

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
fn a_host_setting_both_every_frame_rebuilds_only_for_the_upscaler() {
    let _serial = gpu_serial();
    let Some(gpu) = common::gpu() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut renderer = gpu.renderer([64, 64], Some(empty_pipeline()));
    frame(&gpu, &mut renderer, None, 1.0);
    let revision = renderer.graph_revision();
    for scale in [1.0, 0.5] {
        for _ in 0..5 {
            frame(&gpu, &mut renderer, None, scale);
            assert_eq!(renderer.render_scale(), scale);
        }
        assert_eq!(
            renderer.graph_revision(),
            revision,
            "TSR off at scale {scale} rebuilt the graph"
        );
    }

    // On: the preset's scale, whatever the host's. One rebuild for them all.
    for preset in [TsrQuality::Performance, TsrQuality::Native] {
        for _ in 0..5 {
            frame(&gpu, &mut renderer, Some(preset), 1.0);
            assert_eq!(renderer.render_scale(), preset.render_scale());
        }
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
/// frame it draws in was given. With a control it is an upscaler's.
struct JitterProbe {
    asks: bool,
    control: Option<UpscaleControl>,
    ports: Vec<PortDecl>,
    io: Option<Port<Value<UpscaleControl>>>,
    given: Arc<Mutex<[f32; 2]>>,
}

impl RenderPass for JitterProbe {
    fn name(&self) -> &'static str {
        "JitterProbe"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }

    fn offer(&self, ports: &mut PassIo<'_>) {
        if let (Some(io), Some(control)) = (self.io, &self.control) {
            ports.publish(io, control.clone());
        }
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
    control: Option<UpscaleControl>,
) -> RenderGraph {
    let mut graph = RenderGraph::new_with_external_device(device, queue);
    let mut declared = Io::default();
    let io = control
        .is_some()
        .then(|| declared.offer("control", upscale::CONTROL));
    graph.add_pass(Box::new(JitterProbe {
        asks: config.tsr_quality.is_some(),
        control: control.clone(),
        ports: declared.into_ports(),
        io,
        given: given.clone(),
    }));
    graph.lock_sized(config.render_size());
    let given = given.clone();
    let rebuilder: GraphRebuilder = Arc::new(move |device, queue, config, _, _, _, _| {
        Ok(probe_graph(device, queue, &config, &given, control.clone()))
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
        probe_graph(ctx.device, ctx.queue, &ctx.config, &probe, None)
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

/// The projection's jitter is the running upscaler's, at the scale it runs at.
#[test]
fn the_camera_follows_the_upscaler_that_runs() {
    let _serial = gpu_serial();
    let Some(gpu) = common::gpu() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let given = Arc::new(Mutex::new([0.0; 2]));
    let probe = given.clone();
    let control = UpscaleControl::new(CameraSampling {
        jitter: |_, scale| [scale * 0.5, -0.25],
        texture_bias: -1.0,
    });
    let offered = control.clone();
    let pipeline = NamedPipeline::new("probe", move |ctx: PassBuildContext<'_>| {
        probe_graph(
            ctx.device,
            ctx.queue,
            &ctx.config,
            &probe,
            Some(offered.clone()),
        )
    });
    let mut renderer = gpu.renderer([64, 64], Some(pipeline));
    for _ in 0..5 {
        frame(&gpu, &mut renderer, Some(TsrQuality::Performance), 1.0);
    }
    // 0.25 and -0.25 of a pixel of 32, as the projection's offset.
    assert_eq!(*given.lock().unwrap(), [0.5 / 32.0, -0.5 / 32.0]);
    // The upscaler is told whether the scale is the user's.
    assert!(!control.follows_budget());
    frame(&gpu, &mut renderer, Some(TsrQuality::Dynamic), 1.0);
    assert!(control.follows_budget());
    frame(&gpu, &mut renderer, Some(TsrQuality::Performance), 1.0);
    assert!(!control.follows_budget());
}

/// An upscaler's jitter counts every frame. A count that starts again breaks
/// its sequence off in the middle (one of 18 phases after 200 frames, say),
/// and the samples it accumulates are no longer spread evenly.
#[test]
fn the_jitters_frame_never_starts_again() {
    let _serial = gpu_serial();
    let Some(gpu) = common::gpu() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let given = Arc::new(Mutex::new([0.0; 2]));
    let probe = given.clone();
    let control = UpscaleControl::new(CameraSampling {
        jitter: |frame, _| [frame as f32, 0.0],
        texture_bias: 0.0,
    });
    let pipeline = NamedPipeline::new("probe", move |ctx: PassBuildContext<'_>| {
        let control = Some(control.clone());
        probe_graph(ctx.device, ctx.queue, &ctx.config, &probe, control)
    });
    let mut renderer = gpu.renderer([64, 64], Some(pipeline));
    // The first frames build the graph and the upscaler's control.
    let mut drawn = || {
        frame(&gpu, &mut renderer, Some(TsrQuality::Native), 1.0);
        given.lock().unwrap()[0] * 32.0
    };
    for _ in 0..5 {
        drawn();
    }
    let first = drawn();
    for i in 1..450 {
        assert_eq!(drawn(), first + i as f32, "frame {i}");
    }
}

/// The size and the render scale a frame was given.
type FrameScale = ([u32; 2], f32);

/// Keeps what each frame it draws in was given.
struct ScaleProbe(Arc<Mutex<Vec<FrameScale>>>);

impl RenderPass for ScaleProbe {
    fn name(&self) -> &'static str {
        "ScaleProbe"
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> helio_core::Result<()> {
        let given = ([ctx.width, ctx.height], ctx.render_scale());
        self.0.lock().unwrap().push(given);
        Ok(())
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

/// A pass converts its sizes on screen with the scale of the frame it draws,
/// so another preset or host scale shows in the next one, in the same graph.
#[test]
fn a_new_scale_is_the_next_frames_in_the_same_graph() {
    let _serial = gpu_serial();
    let Some(gpu) = common::gpu() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let given = Arc::new(Mutex::new(Vec::new()));
    let probe = given.clone();
    let pipeline = NamedPipeline::new("probe", move |ctx: PassBuildContext<'_>| {
        let mut graph = RenderGraph::new_with_external_device(ctx.device, ctx.queue);
        graph.add_pass(Box::new(ScaleProbe(probe.clone())));
        graph.lock_sized(ctx.config.render_size());
        graph
    });
    let mut renderer = gpu.renderer([64, 64], Some(pipeline));
    renderer.set_blocking_builds(false);
    frame(&gpu, &mut renderer, None, 1.0);
    let revision = renderer.graph_revision();
    given.lock().unwrap().clear();
    let scales = [0.5, 0.75, 1.0, 0.25];
    for scale in scales {
        frame(&gpu, &mut renderer, None, scale);
    }
    let expected = scales.map(|scale| ([(64.0 * scale) as u32; 2], scale));
    assert_eq!(*given.lock().unwrap(), expected);
    assert_eq!(renderer.graph_revision(), revision);
}

/// Turning the upscaler on builds another graph, which takes frames off the
/// frame thread: until it draws, the old one does at its own scale.
#[test]
fn the_upscalers_scale_shows_with_the_graph_built_for_it() {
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
    panic!("the graph with the upscaler never drew");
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
    // Automatic goes down for 60 frames a second, not for this budget. The
    // quickest software device draws an empty frame in time.
    let automatic = Some(TsrQuality::Automatic);
    for _ in 0..200 {
        frame(&gpu, &mut renderer, automatic, 1.0);
    }
    assert_eq!(renderer.render_scale(), TsrQuality::Balanced.render_scale());
}
