//! The graph follows the scene: a pass whose content is SceneDB rows joins
//! the schedule when a row is live and leaves when none is, keeping every
//! other graph texture as it was; a resize keeps every pass and gives each
//! both resolutions; passes added under a member gate are scheduled only
//! while it is open; and each member learns what the ones before it write.

use bytemuck::Zeroable;
use helio_core::graph::ports::{Access, Contract, Extent, Port, PortDecl, Texture, TextureType};
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, PassContext, PortReads, PrepareContext,
    RenderGraph, RenderPass, RenderSize, Result as HelioResult, SceneBufferProjection,
    SceneContent, SceneInput,
};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

mod support;

const ROWS: &str = "test_rows";

const fn color(name: &'static str) -> Contract<Texture> {
    Contract::texture(name, TextureType::internal(wgpu::TextureFormat::Rgba8Unorm))
}

const PRESENTED: Contract<Texture> = Contract::texture(
    "presented",
    TextureType::internal(wgpu::TextureFormat::Rgba8Unorm).extent(Extent::Output(1)),
);

/// A scene whose `test_rows` buffer the test writes.
struct RowScene {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    frame: u64,
    camera: wgpu::Buffer,
    camera_data: GpuCameraUniforms,
    rows: wgpu::Buffer,
    generation: u64,
    buffers: SceneBufferProjection,
}

impl RowScene {
    fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let camera = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Membership Camera"),
            size: std::mem::size_of::<GpuCameraUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rows = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Membership Rows"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut scene = Self {
            device,
            queue,
            frame: 0,
            camera,
            camera_data: GpuCameraUniforms::zeroed(),
            rows,
            generation: 0,
            buffers: SceneBufferProjection::empty(),
        };
        scene.write_rows(0);
        scene
    }

    /// Fills the four 16-byte rows with `value` (0 = no live row), as a
    /// SceneDB flush would, and reports new contents.
    fn write_rows(&mut self, value: u32) {
        self.queue
            .write_buffer(&self.rows, 0, bytemuck::cast_slice(&[value; 16]));
        self.generation += 1;
        self.buffers = SceneBufferProjection::from_handles([(
            BufferKey::of(ROWS),
            BufferHandle {
                buffer: self.rows.clone(),
                epoch: 0,
                row_bytes: 16,
                content_generation: self.generation,
            },
        )]);
    }
}

impl SceneInput for RowScene {
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
    fn frame_count(&self) -> u64 {
        self.frame
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.camera_data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
}

#[derive(Default)]
struct Counters {
    prepared: AtomicU32,
    left: AtomicU32,
    resized: Mutex<Vec<RenderSize>>,
    /// The output-sized texture `MainPass` wrote, each frame.
    presented: Mutex<Vec<wgpu::TextureView>>,
}

/// Always a member: writes `main` (internal size) and `presented` (output
/// size), and records the views it is given.
struct MainPass {
    counters: Arc<Counters>,
    views: Arc<Mutex<Vec<wgpu::TextureView>>>,
    sizes: Arc<Mutex<Vec<(wgpu::Extent3d, wgpu::Extent3d)>>>,
    ports: Vec<PortDecl>,
    outputs: [Port<Texture>; 2],
}

impl MainPass {
    fn new(
        counters: Arc<Counters>,
        views: Arc<Mutex<Vec<wgpu::TextureView>>>,
        sizes: Arc<Mutex<Vec<(wgpu::Extent3d, wgpu::Extent3d)>>>,
    ) -> Self {
        let (ports, outputs) = support::declared(|io| {
            [
                io.write("main", color("main"), Access::ColorAttachment),
                io.write("presented", PRESENTED, Access::ColorAttachment),
            ]
        });
        Self {
            counters,
            views,
            sizes,
            ports,
            outputs,
        }
    }
}

impl RenderPass for MainPass {
    fn name(&self) -> &'static str {
        "Main"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }
    fn on_resize(&mut self, _device: &wgpu::Device, size: RenderSize) {
        self.counters.resized.lock().unwrap().push(size);
    }
    fn prepare(&mut self, _ctx: &PrepareContext) -> HelioResult<()> {
        self.counters.prepared.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let [main, presented] = self.outputs;
        self.views.lock().unwrap().push(ctx.view(main));
        self.counters
            .presented
            .lock()
            .unwrap()
            .push(ctx.view(presented));
        let main = ctx.texture(main).expect("main").size();
        let presented = ctx.texture(presented).expect("presented").size();
        self.sizes.lock().unwrap().push((main, presented));
        Ok(())
    }
}

/// A member while `test_rows` holds a live row; writes its own texture.
struct ContentPass {
    counters: Arc<Counters>,
    ports: Vec<PortDecl>,
    out: Port<Texture>,
}

impl ContentPass {
    fn new(counters: Arc<Counters>) -> Self {
        let (ports, out) =
            support::declared(|io| io.write("content", color("content"), Access::ColorAttachment));
        Self {
            counters,
            ports,
            out,
        }
    }
}

impl RenderPass for ContentPass {
    fn name(&self) -> &'static str {
        "Content"
    }
    fn is_member(&mut self, scene: &mut SceneContent<'_>) -> bool {
        scene.holds_rows(ROWS)
    }
    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.counters.left.fetch_add(1, Ordering::Relaxed);
    }
    fn on_resize(&mut self, _device: &wgpu::Device, size: RenderSize) {
        self.counters.resized.lock().unwrap().push(size);
    }
    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }
    fn prepare(&mut self, _ctx: &PrepareContext) -> HelioResult<()> {
        self.counters.prepared.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        assert!(
            ctx.texture(self.out).is_some(),
            "a member's graph texture exists"
        );
        Ok(())
    }
}

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
}

fn gpu() -> Option<Gpu> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let mut adapter = None;
        for force_fallback_adapter in [false, true] {
            if let Ok(found) = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter,
                    apply_limit_buckets: false,
                })
                .await
            {
                adapter = Some(found);
                break;
            }
        }
        let adapter = adapter?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Scene Membership Device"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .ok()?;
        device.on_uncaptured_error(Arc::new(|error| {
            panic!("scene membership validation error: {error:?}");
        }));
        Some(Gpu {
            device: Arc::new(device),
            queue: Arc::new(queue),
        })
    })
}

fn frame_views(device: &wgpu::Device, size: [u32; 2]) -> (wgpu::TextureView, wgpu::TextureView) {
    let texture = |label, format| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&wgpu::TextureViewDescriptor::default())
    };
    (
        texture("Membership Target", wgpu::TextureFormat::Rgba8Unorm),
        texture("Membership Depth", wgpu::TextureFormat::Depth32Float),
    )
}

/// Executes `frames` frames, waiting for the GPU after each so row readbacks
/// complete between them.
fn run(graph: &mut RenderGraph, scene: &mut RowScene, size: [u32; 2], frames: u32) {
    let (target, depth) = frame_views(&scene.device, size);
    for _ in 0..frames {
        graph.execute(&*scene, &target, &depth).expect("frame");
        scene
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("frame completes");
        scene.frame += 1;
    }
}

#[test]
fn a_pass_joins_while_its_rows_are_live_and_other_textures_stay() {
    let Some(gpu) = gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: scene membership");
        return;
    };
    let mut scene = RowScene::new(Arc::clone(&gpu.device), Arc::clone(&gpu.queue));
    let main = Arc::new(Counters::default());
    let content = Arc::new(Counters::default());
    let views = Arc::new(Mutex::new(Vec::new()));
    let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
    graph.add_pass(Box::new(MainPass::new(
        Arc::clone(&main),
        Arc::clone(&views),
        Default::default(),
    )));
    graph.add_pass(Box::new(ContentPass::new(Arc::clone(&content))));
    graph.lock(32, 24);

    // No scene yet at lock: the content pass starts dormant, and empty rows
    // keep it there.
    assert_eq!(graph.member_names(), ["Main"]);
    assert_eq!(graph.dormant_count(), 1);
    run(&mut graph, &mut scene, [32, 24], 4);
    assert_eq!(content.prepared.load(Ordering::Relaxed), 0);
    assert_eq!(graph.member_names(), ["Main"]);

    // A live row: the pass joins within a frame or two of its readback, and
    // the always-member's texture is the same one (bind groups over it stay
    // valid; no resize pulse).
    scene.write_rows(7);
    run(&mut graph, &mut scene, [32, 24], 4);
    assert_eq!(graph.member_names(), ["Main", "Content"]);
    assert!(content.prepared.load(Ordering::Relaxed) >= 2);
    assert!(
        main.resized.lock().unwrap().is_empty(),
        "joining is not a resize"
    );
    {
        let views = views.lock().unwrap();
        assert!(
            views.windows(2).all(|pair| pair[0] == pair[1]),
            "`main` kept its texture across the reschedule"
        );
    }

    // Every row cleared: it leaves, once.
    scene.write_rows(0);
    run(&mut graph, &mut scene, [32, 24], 4);
    assert_eq!(graph.member_names(), ["Main"]);
    assert_eq!(content.left.load(Ordering::Relaxed), 1);
    let prepared = content.prepared.load(Ordering::Relaxed);
    run(&mut graph, &mut scene, [32, 24], 2);
    assert_eq!(
        content.prepared.load(Ordering::Relaxed),
        prepared,
        "dormant: not prepared"
    );
    let views = views.lock().unwrap();
    assert!(views.windows(2).all(|pair| pair[0] == pair[1]));
}

#[test]
fn resize_keeps_passes_and_gives_both_resolutions() {
    let Some(gpu) = gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: scene membership resize");
        return;
    };
    let mut scene = RowScene::new(Arc::clone(&gpu.device), Arc::clone(&gpu.queue));
    let main = Arc::new(Counters::default());
    let content = Arc::new(Counters::default());
    let sizes = Arc::new(Mutex::new(Vec::new()));
    let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
    graph.add_pass(Box::new(MainPass::new(
        Arc::clone(&main),
        Default::default(),
        Arc::clone(&sizes),
    )));
    graph.add_pass(Box::new(ContentPass::new(Arc::clone(&content))));
    graph.lock_sized(RenderSize::new([24, 16], [48, 32]));
    run(&mut graph, &mut scene, [48, 32], 1);

    let resized = RenderSize::new([30, 20], [60, 40]);
    graph.resize(resized);
    run(&mut graph, &mut scene, [60, 40], 1);

    // The same pass objects: prepare counted on across the resize.
    assert_eq!(main.prepared.load(Ordering::Relaxed), 2);
    // Scheduled and dormant passes both hear of it.
    assert_eq!(main.resized.lock().unwrap().as_slice(), &[resized]);
    assert_eq!(content.resized.lock().unwrap().as_slice(), &[resized]);
    let extent = |[width, height]: [u32; 2]| wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    assert_eq!(
        sizes.lock().unwrap().as_slice(),
        &[
            (extent([24, 16]), extent([48, 32])),
            (extent([30, 20]), extent([60, 40]))
        ],
        "internal textures follow the internal size, output ones the output"
    );
    assert_eq!(graph.render_size(), resized);

    // A step of the render scale: the output-sized texture is the same one.
    graph.resize(RenderSize::new([45, 30], [60, 40]));
    run(&mut graph, &mut scene, [60, 40], 1);
    let presented = main.presented.lock().unwrap();
    assert!(presented[0] != presented[1], "another output size");
    assert!(presented[1] == presented[2], "the same output size");
    assert_eq!(sizes.lock().unwrap()[2].0, extent([45, 30]));
}

/// A pass that is always a member by itself, named for the test.
struct Named(&'static str, Arc<Counters>);

impl RenderPass for Named {
    fn name(&self) -> &'static str {
        self.0
    }
    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.1.left.fetch_add(1, Ordering::Relaxed);
    }
    fn prepare(&mut self, _ctx: &PrepareContext) -> HelioResult<()> {
        self.1.prepared.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }
}

#[test]
fn passes_under_a_gate_run_only_while_it_is_open() {
    let Some(gpu) = gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: member gates");
        return;
    };
    let mut scene = RowScene::new(Arc::clone(&gpu.device), Arc::clone(&gpu.queue));
    let open = Arc::new(AtomicBool::new(false));
    let gated = Arc::new(Counters::default());
    let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
    graph.add_pass(Box::new(Named("Before", Arc::default())));
    let gate: helio_core::MemberGate = {
        let open = Arc::clone(&open);
        Arc::new(move || open.load(Ordering::Relaxed))
    };
    assert!(graph.set_member_gate(Some(gate)).is_none());
    graph.add_pass(Box::new(Named("Gated A", Arc::clone(&gated))));
    graph.add_pass(Box::new(Named("Gated B", Arc::clone(&gated))));
    assert!(graph.set_member_gate(None).is_some());
    graph.add_pass(Box::new(Named("After", Arc::default())));
    graph.lock(16, 16);

    // Closed at lock and while it stays closed: neither gated pass is
    // scheduled or prepared, and the others keep their order.
    assert_eq!(graph.member_names(), ["Before", "After"]);
    run(&mut graph, &mut scene, [16, 16], 2);
    assert_eq!(gated.prepared.load(Ordering::Relaxed), 0);

    // Open: both join, in build order.
    open.store(true, Ordering::Relaxed);
    run(&mut graph, &mut scene, [16, 16], 2);
    assert_eq!(
        graph.member_names(),
        ["Before", "Gated A", "Gated B", "After"]
    );
    assert!(gated.prepared.load(Ordering::Relaxed) >= 2);

    // Closed again: both leave (told once each) and are not prepared.
    open.store(false, Ordering::Relaxed);
    run(&mut graph, &mut scene, [16, 16], 1);
    assert_eq!(graph.member_names(), ["Before", "After"]);
    assert_eq!(gated.left.load(Ordering::Relaxed), 2);
    let prepared = gated.prepared.load(Ordering::Relaxed);
    run(&mut graph, &mut scene, [16, 16], 2);
    assert_eq!(gated.prepared.load(Ordering::Relaxed), prepared);
}

/// A clear before some drawers and a resolve after them, which matter only
/// where a drawer draws, and a pass that stands in for them where none does.
#[test]
fn passes_follow_whether_a_group_has_a_member_this_frame() {
    let Some(gpu) = gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: member groups");
        return;
    };
    let mut scene = RowScene::new(Arc::clone(&gpu.device), Arc::clone(&gpu.queue));
    let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
    let drawers = graph.member_group();
    let follows = |drawn: bool| -> Option<helio_core::MemberGate> {
        let drawers = drawers.clone();
        Some(Arc::new(move || drawers.is_active() == drawn))
    };
    let named = |name| Box::new(Named(name, Arc::default()));
    let open = [false, false].map(|open| Arc::new(AtomicBool::new(open)));

    graph.set_follower_gate(follows(true));
    graph.add_pass(named("Clear"));
    graph.set_follower_gate(None);
    for (name, open) in ["Drawer A", "Drawer B"].into_iter().zip(&open) {
        let open = Arc::clone(open);
        graph.set_member_gate(Some(Arc::new(move || open.load(Ordering::Relaxed))));
        drawers.count(graph.pass_count());
        graph.add_pass(named(name));
    }
    graph.set_member_gate(None);
    graph.set_follower_gate(follows(true));
    graph.add_pass(named("Resolve"));
    graph.set_follower_gate(follows(false));
    graph.add_pass(named("Instead"));
    graph.set_follower_gate(None);
    graph.lock(16, 16);
    assert_eq!(graph.member_names(), ["Instead"]);

    // In the very frame a drawer joins, though the clear comes before it.
    open[1].store(true, Ordering::Relaxed);
    run(&mut graph, &mut scene, [16, 16], 1);
    assert_eq!(graph.member_names(), ["Clear", "Drawer B", "Resolve"]);
    open[0].store(true, Ordering::Relaxed);
    open[1].store(false, Ordering::Relaxed);
    run(&mut graph, &mut scene, [16, 16], 1);
    assert_eq!(graph.member_names(), ["Clear", "Drawer A", "Resolve"]);
    assert_eq!(drawers.names(), ["Drawer A"]);
    open[0].store(false, Ordering::Relaxed);
    run(&mut graph, &mut scene, [16, 16], 1);
    assert_eq!(graph.member_names(), ["Instead"]);
}

/// A pass that is always a member, and may have nothing to draw.
struct MayDraw(Arc<AtomicBool>);

impl RenderPass for MayDraw {
    fn name(&self) -> &'static str {
        "May Draw"
    }
    fn draws_nothing(&mut self, _scene: &mut SceneContent<'_>) -> bool {
        !self.0.load(Ordering::Relaxed)
    }
    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }
}

/// Only in a group does a pass with nothing to draw leave the frame, and there
/// it brings nothing in.
#[test]
fn a_pass_with_nothing_to_draw_leaves_only_a_group() {
    let Some(gpu) = gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: nothing to draw");
        return;
    };
    let mut scene = RowScene::new(Arc::clone(&gpu.device), Arc::clone(&gpu.queue));
    let draws = Arc::new(AtomicBool::new(false));
    for grouped in [false, true] {
        draws.store(false, Ordering::Relaxed);
        let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
        let drawers = graph.member_group();
        if grouped {
            drawers.count(graph.pass_count());
        }
        graph.add_pass(Box::new(MayDraw(Arc::clone(&draws))));
        graph.set_follower_gate(Some(Arc::new(move || drawers.is_active())));
        graph.add_pass(Box::new(Named("Resolve", Arc::default())));
        graph.set_follower_gate(None);
        graph.lock(16, 16);
        run(&mut graph, &mut scene, [16, 16], 1);
        let alone: &[&str] = if grouped { &[] } else { &["May Draw"] };
        assert_eq!(graph.member_names(), alone);

        draws.store(true, Ordering::Relaxed);
        run(&mut graph, &mut scene, [16, 16], 1);
        let drawn: &[&str] = if grouped {
            &["May Draw", "Resolve"]
        } else {
            &["May Draw"]
        };
        assert_eq!(graph.member_names(), drawn);
    }
}

/// One of the writers of `shared` (as the reactive mask's writers are).
struct SharedWriter {
    rows: Option<&'static str>,
    told: Arc<Mutex<Vec<bool>>>,
    ports: Vec<PortDecl>,
    shared: Port<Texture>,
}

impl RenderPass for SharedWriter {
    fn name(&self) -> &'static str {
        "Shared Writer"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }
    fn is_member(&mut self, scene: &mut SceneContent<'_>) -> bool {
        self.rows.is_none_or(|rows| scene.holds_rows(rows))
    }
    fn on_schedule(&mut self, written_before: &dyn Fn(usize) -> bool) {
        let first = !written_before(self.shared.index());
        self.told.lock().unwrap().push(first);
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        assert!(ctx.texture(self.shared).is_some());
        Ok(())
    }
}

/// The first writer of a shared resource changes with the members: each
/// schedule tells every member whether one before it writes it.
#[test]
fn each_schedule_tells_a_member_what_is_written_before_it() {
    let Some(gpu) = gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: scene membership");
        return;
    };
    let mut scene = RowScene::new(Arc::clone(&gpu.device), Arc::clone(&gpu.queue));
    let told = [Arc::default(), Arc::default()];
    let last = |of: &Arc<Mutex<Vec<bool>>>| *of.lock().unwrap().last().expect("told");
    let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
    for (rows, told) in [Some(ROWS), None].into_iter().zip(&told) {
        let (ports, shared) = support::declared(|io| {
            io.contribute("shared", color("shared"), Access::ColorAttachment)
        });
        graph.add_pass(Box::new(SharedWriter {
            rows,
            told: Arc::clone(told),
            ports,
            shared,
        }));
    }
    graph.lock(32, 24);
    assert!(last(&told[1]), "the only member is the first writer");

    scene.write_rows(7);
    run(&mut graph, &mut scene, [32, 24], 4);
    assert_eq!(graph.member_names().len(), 2);
    assert!(last(&told[0]) && !last(&told[1]), "one joined before it");

    scene.write_rows(0);
    run(&mut graph, &mut scene, [32, 24], 4);
    assert_eq!(graph.member_names().len(), 1);
    assert!(last(&told[1]), "the first again once it left");
}

#[test]
fn a_pass_is_swapped_wherever_the_scene_has_put_it() {
    let Some(gpu) = gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: swapping dormant passes");
        return;
    };
    let mut scene = RowScene::new(Arc::clone(&gpu.device), Arc::clone(&gpu.queue));
    let build = |content: &Arc<Counters>| {
        let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
        graph.add_pass(Box::new(ContentPass::new(Arc::clone(content))));
        graph.add_pass(Box::new(Named("After", Arc::default())));
        graph.lock(16, 16);
        graph
    };
    let [first, second, third] = [0; 3].map(|_| Arc::new(Counters::default()));
    let prepared = |counters: &Counters| counters.prepared.load(Ordering::Relaxed);

    // The scene has the content; the graph just built has not seen it. They
    // are the same passes, and the new one draws from the next frame on.
    let mut graph = build(&first);
    scene.write_rows(7);
    run(&mut graph, &mut scene, [16, 16], 4);
    assert_eq!(graph.member_names(), ["Content", "After"]);
    let mut rebuilt = build(&second);
    assert_eq!(rebuilt.member_names(), ["After"]);
    assert_eq!(graph.pass_identities(), rebuilt.pass_identities());
    graph.swap_passes_from(&mut rebuilt, &[(0, 0)]).unwrap();
    assert_eq!(graph.member_names(), ["Content", "After"]);
    let before = prepared(&first);
    run(&mut graph, &mut scene, [16, 16], 1);
    assert_eq!((prepared(&first), prepared(&second)), (before, 1));

    // Dormant ones are swapped where they are, and join as they would have.
    scene.write_rows(0);
    run(&mut graph, &mut scene, [16, 16], 4);
    assert_eq!(graph.member_names(), ["After"]);
    graph
        .swap_passes_from(&mut build(&third), &[(0, 0)])
        .unwrap();
    assert_eq!(graph.member_names(), ["After"]);
    scene.write_rows(7);
    let before = prepared(&second);
    run(&mut graph, &mut scene, [16, 16], 4);
    assert_eq!(graph.member_names(), ["Content", "After"]);
    assert_eq!(prepared(&second), before);
    assert!(prepared(&third) >= 2);
}
