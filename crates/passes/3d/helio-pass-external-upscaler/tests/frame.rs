//! What the library is handed, and what becomes of what it writes, through a real
//! render graph with a stand-in for it that keeps the motion it was given
//! and fills the output with a colour of its own.

use std::sync::{Arc, Mutex};

use glam::{Mat4, Vec3, Vec4};
use helio_core::graph::ports::{Io, Port, PortDecl, Texture};
use helio_core::{PassContext, PassIo, PortReads, RenderGraph, RenderPass, SceneBufferProjection};
use helio_frame_api::{color, gbuffer, upscale};
use helio_pass_external_upscaler::{
    jitter_phases, Evaluator, ExternalUpscalerPass, Frame, SAMPLING,
};

const RENDER: [u32; 2] = [32, 16];
const OUTPUT: [u32; 2] = [64, 32];
/// The scene's colour and the stand-in's.
const SCENE: [f64; 4] = [0.25, 0.5, 2.0, 1.0];
const RESOLVED: [f64; 4] = [4.0, 0.0, 1.0, 1.0];
/// Metres from the camera to the wall that fills the view.
const WALL: f32 = 5.0;
const NEAR: f32 = 0.1;
const FOV_Y: f32 = 1.0;

type View = wgpu::TextureView;

fn target(
    device: &wgpu::Device,
    size: [u32; 2],
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, View) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&Default::default());
    (texture, view)
}

/// Fills targets, with a depth for `depth`.
fn fill(
    encoder: &mut wgpu::CommandEncoder,
    colors: &[(&View, [f64; 4])],
    depth: Option<(&View, f32)>,
) {
    let ops = |[r, g, b, a]: [f64; 4]| wgpu::Operations {
        load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
        store: wgpu::StoreOp::Store,
    };
    let attachments: Vec<_> = colors
        .iter()
        .map(|(view, color)| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: ops(*color),
            })
        })
        .collect();
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &attachments,
        depth_stencil_attachment: depth.map(|(view, value)| {
            wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(value),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }
        }),
        ..Default::default()
    });
}

/// Texels of a texture of `N` half floats each.
fn read<const N: usize>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
) -> Vec<[f32; N]> {
    let size = texture.size();
    let stride = (size.width * 2 * N as u32).next_multiple_of(256);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride * size.height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = buffer.slice(..).get_mapped_range().unwrap();
    bytes
        .chunks(stride as usize)
        .flat_map(|row| row[..(size.width as usize) * 2 * N].chunks(2 * N))
        .map(|texel| {
            std::array::from_fn(|i| {
                half::f16::from_le_bytes([texel[2 * i], texel[2 * i + 1]]).to_f32()
            })
        })
        .collect()
}

/// What the stand-in was asked.
#[derive(Clone, Debug)]
struct Asked {
    jitter: [f32; 2],
    reset: bool,
    reactive: bool,
    sizes: [[u32; 2]; 2],
    follows_budget: bool,
    pre_exposure: f32,
    seconds: f32,
    near: f32,
    fov_y: f32,
}

#[derive(Default)]
struct Shared {
    asked: Vec<Asked>,
    motion: Option<wgpu::Texture>,
    fails: bool,
}

struct StandIn(Arc<Mutex<Shared>>);

impl Evaluator for StandIn {
    fn evaluate(&mut self, frame: &Frame<'_>) -> Result<Vec<wgpu::CommandBuffer>, String> {
        let mut shared = self.0.lock().unwrap();
        shared.asked.push(Asked {
            jitter: frame.jitter,
            reset: frame.reset,
            reactive: frame.reactive.is_some(),
            sizes: [frame.render_size, frame.output_size],
            follows_budget: frame.follows_budget,
            pre_exposure: frame.pre_exposure,
            seconds: frame.seconds,
            near: frame.near,
            fov_y: frame.fov_y,
        });
        for input in [frame.color, frame.depth, frame.motion] {
            let texture = input.texture();
            assert_eq!([texture.width(), texture.height()], frame.render_size);
        }
        assert!(frame
            .output
            .texture()
            .usage()
            .contains(wgpu::TextureUsages::STORAGE_BINDING));
        if shared.fails {
            return Err("the stand-in was told to".into());
        }
        let kept = frame.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: frame.motion.texture().size(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: frame.motion.texture().format(),
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let mut own = frame.device.create_command_encoder(&Default::default());
        own.copy_texture_to_texture(
            frame.motion.texture().as_image_copy(),
            kept.as_image_copy(),
            kept.size(),
        );
        fill(&mut own, &[(frame.output, RESOLVED)], None);
        shared.motion = Some(kept);
        Ok(vec![own.finish()])
    }
}

/// Publishes the frame's colour and, when it has them, motion and coverage.
struct Producer {
    decls: Vec<PortDecl>,
    ports: [Port<Texture>; 3],
    views: Arc<Mutex<[Option<View>; 3]>>,
}

impl RenderPass for Producer {
    fn name(&self) -> &'static str {
        "Producer"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        for (port, view) in self.ports.iter().zip(&*self.views.lock().unwrap()) {
            if let Some(view) = view {
                ports.publish_view(*port, view);
            }
        }
    }
    fn execute(&mut self, _: &mut PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

/// Keeps the chain's last link as the pass after the upscaler sees it.
struct Sink {
    decls: Vec<PortDecl>,
    color: Port<Texture>,
    kept: wgpu::Texture,
}

impl RenderPass for Sink {
    fn name(&self) -> &'static str {
        "Sink"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let color = ctx.texture(self.color).expect("the resolve's output");
        ctx.graphics_cmds().copy_texture_to_texture(
            color.as_image_copy(),
            self.kept.as_image_copy(),
            self.kept.size(),
        );
        Ok(())
    }
}

struct Input {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    data: helio_core::GpuCameraUniforms,
    frame: u64,
    buffers: SceneBufferProjection,
}

impl helio_core::SceneInput for Input {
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
    fn camera_data(&self) -> &helio_core::GpuCameraUniforms {
        &self.data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
}

fn projection() -> Mat4 {
    helio_core::depth::perspective(FOV_Y, RENDER[0] as f32 / RENDER[1] as f32, NEAR)
}

/// What fills the view.
#[derive(Clone, Copy, PartialEq)]
enum Scene {
    Wall,
    Sky,
    /// The wall, moving over the raster by this many pixels a frame (the
    /// jitter's step comes on top).
    MovingWall([f32; 2]),
}

struct Fixture {
    input: Input,
    graph: RenderGraph,
    shared: Arc<Mutex<Shared>>,
    published: Arc<Mutex<[Option<View>; 3]>>,
    views: [View; 4],
    kept: wgpu::Texture,
    target: View,
    previous: Option<(Mat4, [f32; 2])>,
    pre_exposure_ev: i32,
}

impl Fixture {
    fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("skipping: no GPU adapter");
            return None;
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let hdr = wgpu::TextureFormat::Rgba16Float;
        let views = [
            target(&device, RENDER, hdr).1,
            target(&device, RENDER, hdr).1,
            target(&device, RENDER, wgpu::TextureFormat::R8Unorm).1,
            target(&device, RENDER, wgpu::TextureFormat::Depth32Float).1,
        ];
        let kept = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: OUTPUT[0],
                height: OUTPUT[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: hdr,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let shared = Arc::new(Mutex::new(Shared::default()));
        let published = Arc::new(Mutex::new([None, None, None]));
        let mut io = Io::default();
        let ports = [
            io.publish("color", color::SCENE_COLOR),
            io.publish("velocity", gbuffer::VELOCITY),
            io.publish("reactive", color::REACTIVE_MASK),
        ];
        let mut graph = RenderGraph::new(&device, &queue);
        graph.add_pass(Box::new(Producer {
            decls: io.into_ports(),
            ports,
            views: published.clone(),
        }));
        graph.add_pass(Box::new(
            helio_pass_history::HistoryReprojectionPass::standalone(),
        ));
        graph.add_pass(Box::new(ExternalUpscalerPass::new(
            &device,
            "Stand-in",
            OUTPUT,
            Box::new(StandIn(shared.clone())),
        )));
        let mut io = Io::default();
        let color = io.read("color", color::SCENE_COLOR_OUTPUT);
        io.any_extent();
        graph.add_pass(Box::new(Sink {
            decls: io.into_ports(),
            color,
            kept: kept.clone(),
        }));
        graph.lock(RENDER[0], RENDER[1]);
        graph.set_delta_time(1.0 / 60.0);
        Some(Self {
            input: Input {
                camera: device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: 2 * std::mem::size_of::<helio_core::GpuCameraUniforms>() as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                data: bytemuck::Zeroable::zeroed(),
                frame: 0,
                buffers: SceneBufferProjection::empty(),
                device: device.clone(),
                queue: queue.clone(),
            },
            graph,
            shared,
            published,
            views,
            kept,
            target: target(&device, OUTPUT, hdr).1,
            previous: None,
            pre_exposure_ev: 0,
        })
    }

    /// Draws a frame from `x` metres along the wall; returns the picture's
    /// shift by the jitter, in pixels.
    fn frame(&mut self, x: f32, scene: Scene, covered: bool) -> [f32; 2] {
        let jitter = (SAMPLING.jitter)(self.input.frame, 0.5);
        let ndc: [f32; 2] = std::array::from_fn(|i| jitter[i] * 2.0 / RENDER[i] as f32);
        let eye = Vec3::new(x, 0.0, WALL);
        let view = Mat4::from_translation(-eye);
        let proj = Mat4::from_translation(Vec3::new(ndc[0], ndc[1], 0.0)) * projection();
        let view_proj = proj * view;
        let pixel = |view_proj: Mat4| {
            let clip = view_proj * Vec4::new(0.3, -0.2, 0.0, 1.0);
            [
                (clip.x / clip.w * 0.5 + 0.5) * RENDER[0] as f32,
                (0.5 - clip.y / clip.w * 0.5) * RENDER[1] as f32,
            ]
        };
        let (jittered, plain) = (pixel(view_proj), pixel(projection() * view));
        let shift = std::array::from_fn(|i| jittered[i] - plain[i]);
        let (previous, previous_shift) = self.previous.unwrap_or((view_proj, shift));
        self.previous = Some((view_proj, shift));

        self.input.data = helio_core::GpuCameraUniforms::new(
            view,
            proj,
            eye,
            NEAR,
            100.0,
            self.input.frame as u32,
            ndc,
            previous,
        )
        .with_pre_exposure_ev(self.pre_exposure_ev);
        self.input.queue.write_buffer(
            &self.input.camera,
            0,
            bytemuck::cast_slice(&[self.input.data; 2]),
        );
        let wall = view_proj * Vec4::new(0.0, 0.0, 0.0, 1.0);
        let depth = if scene == Scene::Sky {
            0.0
        } else {
            wall.z / wall.w
        };
        // The G-buffer's vectors are between rasters, each with its jitter.
        let velocity = match scene {
            Scene::MovingWall(by) => [
                f64::from(by[0] + shift[0] - previous_shift[0]),
                f64::from(by[1] + shift[1] - previous_shift[1]),
                0.0,
                1.0,
            ],
            _ => [0.0; 4],
        };
        let [color, motion, coverage, depth_view] = &self.views;
        let mut encoder = self
            .input
            .device
            .create_command_encoder(&Default::default());
        fill(
            &mut encoder,
            &[(color, SCENE), (motion, velocity), (coverage, [1.0; 4])],
            Some((depth_view, depth)),
        );
        self.input.queue.submit([encoder.finish()]);
        *self.published.lock().unwrap() = [
            Some(color.clone()),
            Some(motion.clone()),
            covered.then(|| coverage.clone()),
        ];
        self.graph
            .execute(&self.input, &self.target, depth_view)
            .unwrap();
        self.input.frame += 1;
        shift
    }

    fn asked(&self) -> Asked {
        self.shared.lock().unwrap().asked.last().unwrap().clone()
    }

    fn motion(&self) -> Vec<[f32; 2]> {
        let motion = self.shared.lock().unwrap().motion.clone().unwrap();
        read(&self.input.device, &self.input.queue, &motion)
    }

    fn picture(&self) -> Vec<[f32; 4]> {
        read(&self.input.device, &self.input.queue, &self.kept)
    }
}

/// The largest distance of any texel's motion from `expected`, in pixels.
fn off_by(motion: &[[f32; 2]], expected: [f32; 2]) -> f32 {
    assert_eq!(motion.len(), (RENDER[0] * RENDER[1]) as usize);
    motion
        .iter()
        .flat_map(|m| [(m[0] - expected[0]).abs(), (m[1] - expected[1]).abs()])
        .fold(0.0, f32::max)
}

#[test]
fn motion_is_where_a_surface_was_without_the_jitter() {
    let Some(mut fixture) = Fixture::new() else {
        return;
    };
    fixture.frame(0.0, Scene::Wall, false);
    let pixels_per_metre = projection().x_axis.x / WALL * 0.5 * RENDER[0] as f32;

    // A still camera moves nothing, whatever its jitter does.
    for scene in [Scene::Wall, Scene::Sky, Scene::Wall] {
        fixture.frame(0.0, scene, false);
        let off = off_by(&fixture.motion(), [0.0; 2]);
        assert!(off < 1e-3, "a still view moved by {off} pixels");
    }
    // The camera goes right: the wall was further right last frame, and the
    // sky stays.
    fixture.frame(0.25, Scene::Wall, false);
    let off = off_by(&fixture.motion(), [0.25 * pixels_per_metre, 0.0]);
    assert!(off < 2e-3, "a passing wall is off by {off} pixels");
    fixture.frame(0.5, Scene::Sky, false);
    let off = off_by(&fixture.motion(), [0.0; 2]);
    assert!(off < 1e-3, "the sky moved by {off} pixels");
    // What moves by itself says so, and came from where it says.
    fixture.frame(0.5, Scene::MovingWall([3.0, -1.5]), false);
    let off = off_by(&fixture.motion(), [-3.0, 1.5]);
    assert!(off < 2e-3, "a moving wall is off by {off} pixels");
}

#[test]
fn the_library_is_told_the_jitter_the_sizes_the_coverage_and_when_to_start_again() {
    let Some(mut fixture) = Fixture::new() else {
        return;
    };
    let control = fixture.graph.offered(upscale::CONTROL).unwrap();
    for (frame, (covered, reset_first)) in [
        (false, false),
        (true, false),
        (false, false),
        (false, true),
        (false, false),
    ]
    .into_iter()
    .enumerate()
    {
        if reset_first {
            control.reset_history();
        }
        control.set_follows_budget(covered);
        let shift = fixture.frame(0.0, Scene::Wall, covered);
        let asked = fixture.asked();
        for axis in 0..2 {
            let off = (asked.jitter[axis] - shift[axis]).abs();
            assert!(
                off < 1e-4,
                "frame {frame}: {:?} for {shift:?}",
                asked.jitter
            );
        }
        assert_eq!(asked.reset, frame == 0 || reset_first, "frame {frame}");
        assert_eq!(asked.reactive, covered, "frame {frame}");
        assert_eq!(asked.sizes, [RENDER, OUTPUT]);
        assert_eq!(asked.follows_budget, covered, "frame {frame}");
        assert_eq!((asked.seconds, asked.near), (1.0 / 60.0, NEAR));
        assert!((asked.fov_y - FOV_Y).abs() < 1e-5, "{}", asked.fov_y);
    }
}

#[test]
fn the_next_pass_reads_what_the_library_wrote_or_the_stretched_frame() {
    let Some(mut fixture) = Fixture::new() else {
        return;
    };
    let all = |picture: Vec<[f32; 4]>, color: [f64; 4]| {
        picture
            .iter()
            .all(|p| (0..3).all(|i| (f64::from(p[i]) - color[i]).abs() < 1e-3))
    };
    fixture.frame(0.0, Scene::Wall, false);
    assert!(all(fixture.picture(), RESOLVED));
    fixture.shared.lock().unwrap().fails = true;
    for _ in 0..2 {
        fixture.frame(0.0, Scene::Wall, false);
        assert!(all(fixture.picture(), SCENE));
    }
    // It failed once and is not asked again.
    assert_eq!(fixture.shared.lock().unwrap().asked.len(), 2);
}

#[test]
fn the_library_is_told_each_frames_pre_exposure() {
    let Some(mut fixture) = Fixture::new() else {
        return;
    };
    for (ev, told) in [(0, 1.0), (-7, 1.0 / 128.0), (3, 8.0)] {
        fixture.pre_exposure_ev = ev;
        fixture.frame(0.0, Scene::Wall, false);
        assert_eq!(fixture.asked().pre_exposure, told);
    }
}

#[test]
fn the_jitter_covers_the_pixel_and_repeats_after_its_phases() {
    for scale in [1.0, 0.75, 0.5, 0.33] {
        let phases = u64::from(jitter_phases(scale));
        assert!(phases as f32 >= 8.0 / (scale * scale) && phases >= 32);
        let samples: Vec<_> = (0..phases).map(|f| (SAMPLING.jitter)(f, scale)).collect();
        assert!(samples.iter().flatten().all(|v| (-0.5..0.5).contains(v)));
        for axis in 0..2 {
            let mean = samples.iter().map(|s| s[axis]).sum::<f32>() / phases as f32;
            assert!(mean.abs() < 0.03, "{scale}: axis {axis} leans by {mean}");
        }
        assert_eq!(samples[3], (SAMPLING.jitter)(phases + 3, scale));
    }
}
