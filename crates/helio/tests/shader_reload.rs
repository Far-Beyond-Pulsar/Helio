//! An edited shader reaches the output without holding a frame: the graph with
//! it is built off the frame thread while the old one draws, and an edit the
//! GPU refuses leaves the old one drawing.
//!
//! Needs a GPU device; without one the tests skip.

#[macro_use]
mod common;

use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use common::{gpu_serial, near, Gpu, PIPELINE_CLEAR};
use glam::Vec3;
use helio::{Camera, GraphRebuilder, NamedPipeline, PassBuildContext, ReloadMode, Renderer};
use helio_core::shader::hot;
use helio_core::{RenderGraph, SwapPolicy};
use helio_pass_debug_overlay::{DebugOverlayPass, DebugOverlayState};

const SIZE: [u32; 2] = [64, 64];
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

/// Held for writing, it keeps every rebuild from finishing.
type Gate = Arc<RwLock<()>>;

fn overlay_graph(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    format: wgpu::TextureFormat,
    size: [u32; 2],
    gate: Gate,
) -> RenderGraph {
    let mut graph = RenderGraph::new_with_external_device(device, queue);
    let state = DebugOverlayState::new();
    state.lock().unwrap().enabled = true;
    graph.add_pass(Box::new(DebugOverlayPass::new(
        device, queue, state, format, size[0], size[1],
    )));
    graph.set_swap_policy(SwapPolicy::new().independent::<DebugOverlayPass>());
    let rebuilder: GraphRebuilder = Arc::new(move |device, queue, config, _, _, _, _| {
        let _open = gate.read().unwrap_or_else(|e| e.into_inner());
        Ok(overlay_graph(
            device,
            queue,
            config.surface_format,
            [config.width, config.height],
            Arc::clone(&gate),
        ))
    });
    graph.set_graph_data(rebuilder);
    graph.lock(size[0], size[1]);
    graph
}

/// A renderer that draws the overlay, and the gate of its rebuilds.
fn renderer(gpu: &Gpu, blocking: bool) -> (Renderer, Gate) {
    let gate = Gate::default();
    let held = Arc::clone(&gate);
    let pipeline = NamedPipeline::new("overlay", move |ctx: PassBuildContext<'_>| {
        overlay_graph(
            ctx.device,
            ctx.queue,
            ctx.config.surface_format,
            [ctx.config.width, ctx.config.height],
            held,
        )
    });
    let mut renderer = gpu.renderer(SIZE, Some(pipeline));
    renderer.set_blocking_builds(blocking);
    (renderer, gate)
}

/// The overlay's shader file, and its text with an empty pixel drawn as `fill`.
/// Puts the text back when dropped, for the next test.
struct Overlay {
    path: PathBuf,
    text: String,
}

impl Overlay {
    fn open() -> Self {
        // From whichever package runs this file (Pulsar-Native's `helio_tests`).
        let bases: Vec<PathBuf> = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .map(Path::to_path_buf)
            .collect();
        let shader = "../../passes/3d/helio-pass-debug-overlay/shaders/debug_overlay.wgsl";
        let path = hot::resolve_in(&bases, file!(), shader).expect("the overlay's shader");
        // Allowed: the shader in this checkout, on the disk of whoever runs the test.
        #[allow(clippy::disallowed_methods)]
        let text = std::fs::read_to_string(&path).expect("the overlay's shader");
        Self { path, text }
    }

    fn fill(&self, fill: &str) {
        let empty = "discard;\n    return vec4f(0.0);";
        let text = self.text.replace("\r\n", "\n");
        assert!(text.contains(empty), "the overlay's last lines changed");
        hot::set_override(&self.path, text.replace(empty, &format!("return {fill};")));
    }
}

impl Drop for Overlay {
    fn drop(&mut self) {
        hot::set_override(&self.path, self.text.clone());
    }
}

/// One frame, as a host draws it: it waits for no build.
fn draw(gpu: &Gpu, renderer: &mut Renderer) {
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shader reload target"),
        size: wgpu::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: common::FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let camera = Camera::perspective_look_at(Vec3::Z, Vec3::ZERO, Vec3::Y, 1.0, 1.0, 0.1, 10.0);
    renderer
        .render(&camera, &target.create_view(&Default::default()))
        .expect("the frame renders");
}

/// Waits for the build in flight and draws with it.
fn settled(gpu: &Gpu, renderer: &mut Renderer) -> [u8; 4] {
    gpu.frame(renderer).corner()
}

#[test]
fn frames_go_on_while_an_edited_shader_builds() {
    let _serial = gpu_serial();
    let gpu = gpu_or_skip!("reload off the frame");
    let overlay = Overlay::open();
    let (mut renderer, gate) = renderer(&gpu, false);
    assert!(near(settled(&gpu, &mut renderer), PIPELINE_CLEAR));
    let revision = renderer.graph_revision();

    let closed = gate.write().unwrap();
    overlay.fill("vec4f(1.0, 0.0, 0.0, 1.0)");
    // These would never return if a frame waited for the build.
    for _ in 0..3 {
        draw(&gpu, &mut renderer);
    }
    assert!(renderer.needs_frame(), "a build in flight asks for frames");
    assert_eq!(renderer.graph_revision(), revision);
    assert_eq!(renderer.shader_reload_status().last_mode, None);

    drop(closed);
    let corner = settled(&gpu, &mut renderer);
    assert!(near(corner, RED), "{corner:?}");
    assert!(matches!(
        renderer.shader_reload_status().last_mode,
        Some(ReloadMode::Selective { .. })
    ));
}

#[test]
fn an_edit_during_a_build_starts_it_again_with_both() {
    let _serial = gpu_serial();
    let gpu = gpu_or_skip!("edit during a reload");
    let overlay = Overlay::open();
    let (mut renderer, gate) = renderer(&gpu, false);
    settled(&gpu, &mut renderer);

    let closed = gate.write().unwrap();
    overlay.fill("vec4f(1.0, 0.0, 0.0, 1.0)");
    draw(&gpu, &mut renderer);
    overlay.fill("vec4f(0.0, 0.0, 1.0, 1.0)");
    draw(&gpu, &mut renderer);
    drop(closed);
    let corner = settled(&gpu, &mut renderer);
    assert!(near(corner, BLUE), "{corner:?}");
}

#[test]
fn a_shader_the_gpu_refuses_leaves_the_old_one_drawing() {
    let _serial = gpu_serial();
    let gpu = gpu_or_skip!("refused reload");
    let overlay = Overlay::open();
    let (mut renderer, gate) = renderer(&gpu, false);
    settled(&gpu, &mut renderer);
    overlay.fill("vec4f(1.0, 0.0, 0.0, 1.0)");
    draw(&gpu, &mut renderer);
    settled(&gpu, &mut renderer);

    // Two edits, the build of the first replaced by the second, which fails:
    // both are taken back.
    let closed = gate.write().unwrap();
    overlay.fill("vec4f(0.0, 0.0, 1.0, 1.0)");
    draw(&gpu, &mut renderer);
    overlay.fill("a_name_nobody_declared");
    draw(&gpu, &mut renderer);
    drop(closed);
    let corner = settled(&gpu, &mut renderer);
    assert!(near(corner, RED), "{corner:?}");
    assert!(renderer.pipeline_status().is_ready());
    assert!(renderer.shader_reload_status().last_error.is_some());

    // The refused text is gone: another change builds.
    renderer.request_graph_rebuild();
    draw(&gpu, &mut renderer);
    let corner = settled(&gpu, &mut renderer);
    assert!(near(corner, RED), "{corner:?}");
}

#[test]
fn a_host_whose_builds_block_draws_the_edit_in_the_same_frame() {
    let _serial = gpu_serial();
    let gpu = gpu_or_skip!("blocking reload");
    let overlay = Overlay::open();
    let (mut renderer, _gate) = renderer(&gpu, true);
    settled(&gpu, &mut renderer);
    overlay.fill("vec4f(1.0, 0.0, 0.0, 1.0)");
    draw(&gpu, &mut renderer);
    assert!(!renderer.pipeline_change_pending());
    let corner = settled(&gpu, &mut renderer);
    assert!(near(corner, RED), "{corner:?}");
}

#[test]
fn every_renderer_of_the_process_draws_the_edit() {
    let _serial = gpu_serial();
    let gpu = gpu_or_skip!("reload in two renderers");
    let overlay = Overlay::open();
    let (mut first, _gate) = renderer(&gpu, false);
    let (mut second, _gate) = renderer(&gpu, false);
    settled(&gpu, &mut first);
    settled(&gpu, &mut second);
    overlay.fill("vec4f(1.0, 0.0, 0.0, 1.0)");
    draw(&gpu, &mut first);
    let corner = settled(&gpu, &mut first);
    assert!(near(corner, RED), "{corner:?}");
    assert!(
        second.needs_frame(),
        "one that draws on demand is told there is something to draw"
    );
    draw(&gpu, &mut second);
    let corner = settled(&gpu, &mut second);
    assert!(near(corner, RED), "{corner:?}");
}
