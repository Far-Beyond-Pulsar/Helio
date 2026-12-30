//! The composite on a real device, in a render graph: media at known
//! distances over a known scene, against the sum along the ray computed here.
//! Skips without a GPU adapter.

use std::sync::Arc;

use glam::{Mat4, Vec3};
use helio_core::graph::ports::{Access, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, PassContext, PortReads, RenderPass,
    SceneBufferProjection, SceneInput,
};
use helio_frame_api::color::SCENE_COLOR;
use helio_frame_api::media::{self, LayerRows, Media, MediaFront, MediaGrid, MediaLayer};
use helio_pass_media_composite::MediaCompositePass;

const SIDE: u32 = 8;
const PIXEL: u32 = 4;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const NEAR: f32 = 0.1;
/// The soft medium's grid: its reach and slices, and how much it holds.
const FAR: f32 = 100.0;
const SLICES: u32 = 64;
const EXTINCTION: f32 = 0.05;
const FOG_LIGHT: [f32; 3] = [0.3, 0.2, 0.1];
/// Stands for any medium's or surface's rows.
const ROWS: &[&str] = &["media_composite_test_rows"];
const SCENE: [f32; 3] = [0.5, 0.25, 1.0];
const SKY: f32 = f32::INFINITY;

/// A layer that is the same everywhere, or everywhere right of an edge.
#[derive(Clone, Copy)]
struct Layer {
    /// Light and opacity.
    colour: [f32; 4],
    /// Metres along the ray.
    distance: f32,
    in_scene_colour: bool,
    metres: f32,
    /// Nothing left of the test pixel.
    edge: bool,
    /// At half the picture's resolution, each texel this far before the surface where
    /// its own ray meets it; its colour fades to the right.
    before_surface: Option<f32>,
}

impl Layer {
    fn new(colour: [f32; 4], distance: f32) -> Self {
        Self {
            colour,
            distance,
            in_scene_colour: false,
            metres: 1.0,
            edge: false,
            before_surface: None,
        }
    }
    /// The scene colour holds it, with its distances in kilometres.
    fn held(mut self) -> Self {
        self.in_scene_colour = true;
        self.metres = 1000.0;
        self
    }
}

#[derive(Clone)]
struct Setup {
    /// The scene's light, whatever it holds.
    colour: [f32; 3],
    /// The stops the scene colour holds it with.
    pre_exposure_ev: i32,
    /// Distances along the ray through [`PIXEL`]; the sky at [`SKY`].
    scene: f32,
    surface: Option<f32>,
    /// How much nearer the surface comes with each pixel to the right, as a share.
    slope: f32,
    /// And by `bend` times the pixels to the right squared.
    bend: f32,
    opening: Option<f32>,
    fog: bool,
    layers: Vec<Layer>,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            colour: SCENE,
            pre_exposure_ev: 0,
            scene: SKY,
            surface: None,
            slope: 0.0,
            bend: 0.0,
            opening: None,
            fog: false,
            layers: Vec::new(),
        }
    }
}

/// How far along the test pixel's ray a metre of view depth is.
fn stretch() -> f32 {
    stretch_at([PIXEL as f32 + 0.5; 2])
}

/// The same along the ray through `at`, in pixels.
fn stretch_at(at: [f32; 2]) -> f32 {
    let half = (0.75_f32 / 2.0).tan();
    let [x, y] = at.map(|p| (p / SIDE as f32 * 2.0 - 1.0) * half);
    (1.0 + x * x + y * y).sqrt()
}

/// What a texel of a layer that fades to the right keeps of its colour.
fn fades(column: u32) -> f32 {
    [1.0, 1.0, 0.05, 0.0][column as usize]
}

/// The distance along that ray of the grid's `slice`'s far face, where the
/// grid holds an exact value.
fn face(slice: u32) -> f32 {
    0.5 * (FAR / 0.5).powf((slice + 1) as f32 / SLICES as f32) * stretch()
}

/// The fog's light and transmittance up to a distance.
fn fog(distance: f32) -> ([f32; 3], f32) {
    let t = (-EXTINCTION * (distance / stretch()).min(FAR)).exp();
    (FOG_LIGHT.map(|l| l * (1.0 - t)), t)
}

/// The sum along the ray up to `end`, over `behind`.
fn along(setup: &Setup, end: f32, behind: [f32; 3]) -> [f32; 3] {
    let at = |d: f32| if setup.fog { fog(d) } else { ([0.0; 3], 1.0) };
    let mut layers = setup.layers.clone();
    layers.retain(|l| l.distance < end);
    layers.sort_by(|a, b| a.distance.total_cmp(&b.distance));
    let (mut light, mut through, mut last) = ([0.0; 3], 1.0, [0.0; 3]);
    for layer in layers {
        let (s, t) = at(layer.distance);
        for c in 0..3 {
            light[c] += through * (s[c] - last[c] + t * layer.colour[c]);
        }
        last = s;
        through *= 1.0 - layer.colour[3];
    }
    let (s, t) = at(end);
    std::array::from_fn(|c| light[c] + through * (s[c] - last[c] + t * behind[c]))
}

fn half(value: f32) -> u16 {
    // Exact for what the tests store: no denormal, NaN or overflow handling
    // beyond the two that are asked for.
    if value.is_nan() {
        return 0x7e00;
    }
    let bits = value.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let exponent = ((bits >> 23) & 0xff) as i32 - 112;
    match exponent {
        e if e <= 0 => sign,
        e if e >= 31 => sign | 0x7c00,
        e => sign | ((((e as u32) << 23 | (bits & 0x7f_ffff)) + 0x1000) >> 13) as u16,
    }
}

fn from_half(h: u16) -> f32 {
    let (e, m) = (i32::from(h >> 10 & 31), f32::from(h & 1023));
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if h & 0x8000 != 0 {
        -v
    } else {
        v
    }
}

type Gpu = (Arc<wgpu::Device>, Arc<wgpu::Queue>);

fn gpu() -> Option<Gpu> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .ok()?;
        Some((Arc::new(device), Arc::new(queue)))
    })
}

fn texture(
    device: &wgpu::Device,
    size: [u32; 3],
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    let volume = size[2] > 1;
    device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: size[2],
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: if volume {
            wgpu::TextureDimension::D3
        } else {
            wgpu::TextureDimension::D2
        },
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// A sampled texture of `texels` (`bytes` each, x fastest).
fn filled<T: bytemuck::Pod>(
    (device, queue): &Gpu,
    size: [u32; 3],
    format: wgpu::TextureFormat,
    texels: &[T],
) -> wgpu::TextureView {
    let texture = texture(
        device,
        size,
        format,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size[0] * std::mem::size_of::<T>() as u32),
            rows_per_image: Some(size[1]),
        },
        texture.size(),
    );
    texture.create_view(&Default::default())
}

/// A depth image of a plane at `distance` along the test pixel's ray, nearer by
/// `slope` of that with each pixel to the right, and by `bend` with their square.
fn depth_view(
    (device, queue): &Gpu,
    distance: Option<f32>,
    [slope, bend]: [f32; 2],
) -> wgpu::TextureView {
    let view = texture(
        device,
        [SIDE, SIDE, 1],
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    )
    .create_view(&Default::default());
    let raw = distance.map_or(0.0, |d| NEAR / (d / stretch()));
    // A plane's depth is linear over the screen.
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "@vertex fn plane(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
                    let x = f32((i << 1u) & 2u);
                    return vec4<f32>(2.0 * x - 1.0, 1.0 - 2.0 * f32(i & 2u), 0.0, 1.0);
                }}
                @fragment fn depth(@builtin(position) at: vec4<f32>) -> @builtin(frag_depth) f32 {{
                    let right = at.x - {:?};
                    return {raw:?} * (1.0 + right * ({slope:?} + right * {bend:?}));
                }}",
                PIXEL as f32 + 0.5,
            )
            .into(),
        ),
    });
    let plane = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("plane"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("depth"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        multiview_mask: None,
        cache: None,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(&plane);
    pass.draw(0..3, 0..1);
    drop(pass);
    queue.submit([encoder.finish()]);
    view
}

struct Scene {
    gpu: Gpu,
    camera: wgpu::Buffer,
    data: GpuCameraUniforms,
    projection: SceneBufferProjection,
    frame: u64,
}

impl SceneInput for Scene {
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.gpu.0
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.gpu.1
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn frame_count(&self) -> u64 {
        self.frame
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.projection
    }
}

#[derive(Clone, Copy)]
struct SourcePorts {
    color: Port<Texture>,
    medium: Port<Value<MediaGrid>>,
    surface: Port<Texture>,
    opening: Port<Texture>,
}

impl Ports for SourcePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            color: io.write("color", SCENE_COLOR, Access::ColorAttachment),
            medium: io.publish("medium", media::GRID),
            surface: io.publish("surface", media::SURFACE),
            opening: io.publish("opening", media::OPENING),
        }
    }
}

/// Stands for every pass before the composite: the scene colour, the soft
/// medium, the surface and the opening.
struct Sources {
    decls: Vec<PortDecl>,
    io: SourcePorts,
    colour: [f32; 3],
    medium: Option<MediaGrid>,
    surface: Option<wgpu::TextureView>,
    opening: Option<wgpu::TextureView>,
}

impl RenderPass for Sources {
    fn name(&self) -> &'static str {
        "Sources"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        if let Some(medium) = &self.medium {
            ctx.publish_value(self.io.medium, medium.clone());
        }
        if let Some(view) = &self.surface {
            ctx.publish_view(self.io.surface, view);
        }
        if let Some(view) = &self.opening {
            ctx.publish_view(self.io.opening, view);
        }
        let view = ctx.view(self.io.color);
        let [r, g, b] = self.colour.map(f64::from);
        ctx.graphics_cmds()
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Test Scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 0.75 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct LayerPorts {
    layer: Port<Value<MediaLayer>>,
}

impl Ports for LayerPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            layer: io.entry("layer", media::LAYER),
        }
    }
}

/// One medium's layer.
struct LayerSource {
    decls: Vec<PortDecl>,
    io: LayerPorts,
    layer: MediaLayer,
}

impl RenderPass for LayerSource {
    fn name(&self) -> &'static str {
        "LayerSource"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        ctx.publish_value(self.io.layer, self.layer.clone());
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ReadPorts {
    image: Port<Texture>,
    medium: Opt<Value<MediaGrid>>,
    front: Opt<Value<MediaFront>>,
}

impl Ports for ReadPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            image: io.read("image", SCENE_COLOR),
            medium: io.maybe("medium", media::GRID),
            front: io.maybe("front", media::FRONT),
        }
    }
}

/// Copies the picture, the grid's column at the test pixel, and the medium in
/// front of every slice there and at the pixel up and left of it, into a buffer.
struct Read {
    decls: Vec<PortDecl>,
    io: ReadPorts,
    picture: wgpu::ComputePipeline,
    column: wgpu::ComputePipeline,
    before: wgpu::ComputePipeline,
    /// What a frame without the soft medium, or without layers, binds.
    no_soft: wgpu::TextureView,
    no_front: wgpu::TextureView,
    no_reach: wgpu::TextureView,
    sampler: wgpu::Sampler,
    out: wgpu::Buffer,
}

const READ: &str = r#"
//!use frame_media
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(2) var grid: texture_3d<f32>;
@group(0) @binding(3) var<uniform> parameters: array<vec4<f32>, 4>;
@compute @workgroup_size(1)
fn picture() { out[0] = textureLoad(image, vec2<i32>(4), 0); }
@compute @workgroup_size(64)
fn column(@builtin(local_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(grid);
    out[1] = vec4<f32>(parameters[1].y, vec3<f32>(size));
    out[2u + id.x] = textureLoad(grid, vec3<u32>(size.xy / 2u, id.x), 0);
}
@group(0) @binding(4) var soft: texture_3d<f32>;
@group(0) @binding(5) var front: texture_2d_array<f32>;
@group(0) @binding(6) var reach: texture_2d<f32>;
@group(0) @binding(7) var linear: sampler;
@compute @workgroup_size(64, 2)
fn before(@builtin(local_invocation_id) id: vec3<u32>) {
    let far = parameters[1].y;
    let pixel = vec2<i32>(4 - i32(id.y));
    let depth = media_view_depth_from_slice(f32(id.x + 1u) / 64.0, far);
    // The two pixels lie as far from the middle.
    let ndc = 0.125 * tan(0.375);
    let distance = depth * length(vec3<f32>(ndc, ndc, 1.0));
    out[66u + 64u * id.y + id.x] = media_before(
        grid, soft, linear, far, front, reach,
        pixel, (vec2<f32>(pixel) + 0.5) / 8.0, depth, distance,
    );
}
"#;

impl RenderPass for Read {
    fn name(&self) -> &'static str {
        "Read"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let picture = ctx.view(self.io.image);
        let medium = ctx.try_value(self.io.medium);
        let front = ctx.try_value(self.io.front);
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let out = entry(1, self.out.as_entire_binding());
        let group = |pipeline: &wgpu::ComputePipeline, entries: &[wgpu::BindGroupEntry<'_>]| {
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries,
            })
        };
        let image = wgpu::BindingResource::TextureView(&picture);
        let mut groups = vec![(
            &self.picture,
            group(&self.picture, &[entry(0, image), out.clone()]),
        )];
        if let Some(medium) = &medium {
            let grid = entry(2, wgpu::BindingResource::TextureView(&medium.grid));
            let parameters = entry(3, medium.parameters.as_entire_binding());
            let soft = match &front {
                Some(front) => front.soft.as_ref(),
                // With no layer the grid handed on is the soft medium's.
                None => Some(&medium.grid),
            };
            let views = [
                (4, soft.unwrap_or(&self.no_soft)),
                (5, front.as_ref().map_or(&self.no_front, |f| &f.light)),
                (6, front.as_ref().map_or(&self.no_reach, |f| &f.reach)),
            ];
            let mut entries = vec![out.clone(), grid.clone(), parameters.clone()];
            entries.extend(views.map(|(b, v)| entry(b, wgpu::BindingResource::TextureView(v))));
            entries.push(entry(7, wgpu::BindingResource::Sampler(&self.sampler)));
            groups.push((&self.column, group(&self.column, &[out, grid, parameters])));
            groups.push((&self.before, group(&self.before, &entries)));
        }
        let mut cmds = ctx.graphics_cmds();
        cmds.clear_buffer(&self.out, 0, None);
        for (pipeline, group) in &groups {
            let mut pass = cmds.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        Ok(())
    }
}

struct Answer {
    /// The picture at the test pixel.
    pixel: [f32; 4],
    /// The published grid: how far it reaches and its size.
    grid: [f32; 4],
    /// Its values at that pixel, nearest slice first.
    column: Vec<[f32; 4]>,
    /// `media_before` at each slice's face, and the same at the pixel up and
    /// left of it.
    before: [Vec<[f32; 4]>; 2],
}

fn run(gpu: &Gpu, setup: &Setup) -> Answer {
    let layer_texels = |layer: &Layer| {
        let surface = if setup.scene == SKY {
            1e6
        } else {
            setup.scene / layer.metres
        };
        if let (Some(before), Some(end)) = (layer.before_surface, setup.surface) {
            let side = SIDE / 2;
            let texels = 0..side * side;
            let info = texels.clone().map(|i| {
                let at = [i % side, i / side].map(|t| 2.0 * t as f32 + 1.0);
                let right = at[0] - PIXEL as f32 - 0.5;
                let nearer = 1.0 + right * (setup.slope + right * setup.bend);
                let met = end / stretch() / nearer * stretch_at(at);
                [(met - before) / layer.metres, surface, 0.0, 0.0]
            });
            let colour = texels.map(|i| layer.colour.map(|c| half(c * fades(i % side))));
            return ([side, side, 1], colour.collect(), info.collect());
        }
        let side = if layer.edge { SIDE } else { 1 };
        let there = |i: u32| !layer.edge || i % SIDE >= PIXEL;
        let colour = |i| if there(i) { layer.colour } else { [0.0; 4] }.map(half);
        let info = [layer.distance / layer.metres, surface, 0.0, 0.0];
        let count = side * side;
        (
            [side, side, 1],
            (0..count).map(colour).collect::<Vec<_>>(),
            vec![info; count as usize],
        )
    };
    let layers: Vec<MediaLayer> = setup
        .layers
        .iter()
        .map(|layer| {
            let (size, texels, distances) = layer_texels(layer);
            MediaLayer {
                colour: filled(gpu, size, FORMAT, &texels),
                info: filled(gpu, size, wgpu::TextureFormat::Rgba32Float, &distances),
                metres: layer.metres,
                in_scene_colour: layer.in_scene_colour,
            }
        })
        .collect();
    let soft = setup.fog.then(|| {
        let texels: Vec<[u16; 4]> = (0..SLICES)
            .flat_map(|z| {
                let (s, t) = fog(face(z));
                [[s[0], s[1], s[2], t].map(half); (SIDE * SIDE) as usize]
            })
            .collect();
        filled(gpu, [SIDE, SIDE, SLICES], FORMAT, &texels)
    });
    let surface = setup
        .surface
        .map(|d| depth_view(gpu, Some(d), [setup.slope, setup.bend]));
    let opening = setup.opening.map(|opening| {
        let raw = (NEAR / (opening / stretch())).to_bits();
        let texels = vec![[1, raw]; (SIDE * SIDE) as usize];
        filled(gpu, [SIDE, SIDE, 1], wgpu::TextureFormat::Rg32Uint, &texels)
    });
    let media = Media {
        soft: setup.fog.then_some(ROWS).into_iter().collect(),
        layers: setup
            .layers
            .iter()
            .map(|layer| LayerRows {
                rows: ROWS,
                in_scene_colour: layer.in_scene_colour,
            })
            .collect(),
        surface: setup.surface.map(|_| ROWS),
    };

    let (device, queue) = gpu;
    let buffer = |bytes: &[u8], usage| {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.len() as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytes);
        buffer
    };
    let mut parameters = [0.0_f32; 16];
    parameters[5] = FAR;
    let proj = helio_core::depth::perspective(0.75, 1.0, NEAR);
    let data = GpuCameraUniforms::new(
        Mat4::IDENTITY,
        proj,
        Vec3::ZERO,
        NEAR,
        1000.0,
        0,
        [0.0; 2],
        proj,
    )
    .with_pre_exposure_ev(setup.pre_exposure_ev);
    let rows = buffer(&[1; 64], wgpu::BufferUsages::STORAGE);
    let handle = BufferHandle {
        buffer: rows,
        epoch: 1,
        row_bytes: 64,
        content_generation: 1,
    };
    let mut scene = Scene {
        gpu: gpu.clone(),
        camera: buffer(
            bytemuck::cast_slice(&[data; 2]),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM,
        ),
        data,
        projection: SceneBufferProjection::from_handles([(BufferKey::of(ROWS[0]), handle)]),
        frame: 0,
    };
    let read = helio_core::shader::module_with(device, "read", READ, &[media::SNIPPET]);
    let pipeline = |entry| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &read,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let out = buffer(&vec![0; 16 * (66 + 128)], wgpu::BufferUsages::STORAGE);
    let mut graph = helio_core::RenderGraph::new_with_external_device(device, queue);
    let parameters = buffer(bytemuck::bytes_of(&parameters), wgpu::BufferUsages::UNIFORM);
    let (decls, io) = SourcePorts::declared(Vec::new());
    graph.add_pass(Box::new(Sources {
        decls,
        io,
        colour: setup.colour.map(|c| c * data.pre_exposure()),
        medium: soft.map(|grid| MediaGrid { grid, parameters }),
        surface,
        opening,
    }));
    for layer in layers {
        let (decls, io) = LayerPorts::declared(Vec::new());
        graph.add_pass(Box::new(LayerSource { decls, io, layer }));
    }
    graph.add_pass(Box::new(MediaCompositePass::new(device, FORMAT, media)));
    let (decls, io) = ReadPorts::declared(Vec::new());
    graph.add_pass(Box::new(Read {
        decls,
        io,
        picture: pipeline("picture"),
        column: pipeline("column"),
        before: pipeline("before"),
        no_soft: device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d::default(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default()),
        no_front: texture(device, [1; 3], FORMAT, wgpu::TextureUsages::TEXTURE_BINDING)
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            }),
        no_reach: filled(gpu, [1; 3], FORMAT, &[[0_u16; 4]]),
        sampler: device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        }),
        out: out.clone(),
    }));
    graph.lock(SIDE, SIDE);
    graph.validate_dependencies().expect("wired");
    let depth = depth_view(gpu, (setup.scene != SKY).then_some(setup.scene), [0.0; 2]);
    let target = texture(
        device,
        [SIDE, SIDE, 1],
        FORMAT,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    )
    .create_view(&Default::default());
    // The rows are read back before the pass joins.
    for _ in 0..4 {
        scene.frame += 1;
        graph.execute(&scene, &target, &depth).expect("a frame");
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the device");
    }

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&out, 0, &staging, 0, out.size());
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the device");
    let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
    let values: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&bytes);
    Answer {
        pixel: values[0],
        grid: values[1],
        column: values[2..66].to_vec(),
        before: [66, 130].map(|first| values[first..first + 64].to_vec()),
    }
}

/// Half floats, and a grid of them: half a hundredth.
fn close(got: &[f32], expected: &[f32], what: &str) {
    assert!(
        got.iter()
            .zip(expected)
            .all(|(g, e)| (g - e).abs() <= 0.005 * e.abs().max(0.05)),
        "{what}: {got:?}, not {expected:?}"
    );
}

const SMOKE: [f32; 4] = [0.2, 0.2, 0.2, 0.6];
const SHAFT: [f32; 4] = [0.4, 0.3, 0.1, 0.0];
const CLOUD: [f32; 4] = [0.8, 0.9, 1.0, 0.7];

macro_rules! gpu_or_skip {
    () => {
        match gpu() {
            Some(gpu) => gpu,
            None => {
                eprintln!("skipping: no GPU adapter available");
                return;
            }
        }
    };
}

/// Crossing media composite by distance, whichever was published first, with
/// the soft medium in front of, between and behind them.
#[test]
fn media_composite_in_depth_order() {
    let gpu = gpu_or_skip!();
    let layers = [
        Layer::new(SMOKE, face(40)),
        Layer::new(SHAFT, face(20)),
        Layer::new([0.05, 0.4, 0.1, 0.3], face(50)),
    ];
    for fog in [false, true] {
        for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
            for scene in [SKY, face(60), face(45), face(30)] {
                let setup = Setup {
                    fog,
                    scene,
                    layers: order.map(|k| layers[k]).to_vec(),
                    ..Default::default()
                };
                let what = format!("fog {fog}, order {order:?}, scene at {scene}");
                let answer = run(&gpu, &setup);
                close(&answer.pixel[..3], &along(&setup, scene, SCENE), &what);
                assert_eq!(answer.pixel[3], 0.75, "{what}: the coverage stays");
            }
        }
    }
}

/// The layers' light is added as the scene colour holds light.
#[test]
fn the_pre_exposure_leaves_the_light_as_it_is() {
    let gpu = gpu_or_skip!();
    for pre_exposure_ev in [-9, 6] {
        let setup = Setup {
            pre_exposure_ev,
            fog: true,
            scene: face(45),
            layers: vec![Layer::new(SMOKE, face(40)), Layer::new(SHAFT, face(20))],
            ..Default::default()
        };
        let scale = (pre_exposure_ev as f32).exp2();
        let light: Vec<_> = run(&gpu, &setup).pixel[..3]
            .iter()
            .map(|c| c / scale)
            .collect();
        let what = format!("{pre_exposure_ev} stops");
        close(&light, &along(&setup, setup.scene, SCENE), &what);
    }
}

/// The scene colour already holds the clouds: with nothing else the picture
/// stays, and with fog the clouds are dimmed by the fog in front of them only.
#[test]
fn clouds_in_the_scene_colour_take_the_fog_in_front_of_them() {
    let gpu = gpu_or_skip!();
    let sky = [0.1, 0.2, 0.4];
    let cloud = Layer::new(CLOUD, face(35)).held();
    let holding: [f32; 3] = std::array::from_fn(|c| CLOUD[c] + (1.0 - CLOUD[3]) * sky[c]);
    let mut setup = Setup {
        colour: holding,
        layers: vec![cloud],
        ..Default::default()
    };
    close(&run(&gpu, &setup).pixel[..3], &holding, "clouds alone");
    setup.fog = true;
    let expected = along(&setup, SKY, sky);
    close(&run(&gpu, &setup).pixel[..3], &expected, "in fog");
    // And with smoke behind them, and in front.
    for distance in [face(20), face(50)] {
        setup.layers = vec![cloud, Layer::new(SMOKE, distance)];
        let expected = along(&setup, SKY, sky);
        let what = format!("with smoke at {distance}");
        close(&run(&gpu, &setup).pixel[..3], &expected, &what);
    }
}

/// Water is drawn over the lit scene, clouds included: the media end at it, and
/// the clouds in front of it (seen from above them) go back over it.
#[test]
fn media_end_at_a_surface_drawn_over_the_scene() {
    let gpu = gpu_or_skip!();
    for fog in [false, true] {
        let setup = Setup {
            fog,
            scene: face(60),
            surface: Some(face(45)),
            layers: vec![
                Layer::new(CLOUD, face(35)).held(),
                Layer::new(SMOKE, face(50)),
                Layer::new(SHAFT, face(20)),
            ],
            ..Default::default()
        };
        let expected = along(&setup, face(45), SCENE);
        let what = format!("water, fog {fog}");
        close(&run(&gpu, &setup).pixel[..3], &expected, &what);
    }
}

/// Clouds over a sea seen from space: a texel is wider than they are high, and
/// the sea sinks away under it by more than that.
#[test]
fn a_layer_over_a_slope_is_not_behind_it() {
    let gpu = gpu_or_skip!();
    let mut cloud = Layer::new(CLOUD, 0.0).held();
    cloud.before_surface = Some(0.02);
    // The test pixel is a quarter from the texel's middle, on both axes.
    let share = 0.25 * fades(1) + 0.75 * fades(2);
    let cover = CLOUD.map(|c| c * share);
    let over: [f32; 3] = std::array::from_fn(|c| cover[c] + SCENE[c] * (1.0 - cover[3]));
    // The planet's edge bends away as well.
    for (slope, bend) in [
        (-0.1, 0.0),
        (0.0, 0.0),
        (0.1, 0.0),
        (0.1, -4e-4),
        (-0.1, -4e-4),
    ] {
        let mut setup = Setup {
            scene: 30.0,
            surface: Some(20.0),
            slope,
            bend,
            layers: vec![cloud],
            ..Default::default()
        };
        let seen = run(&gpu, &setup).pixel;
        close(
            &seen[..3],
            &over,
            &format!("over a slope of {slope}, {bend}"),
        );
        // As far under it, it is hidden.
        setup.layers[0].before_surface = Some(-0.02);
        let seen = run(&gpu, &setup).pixel;
        close(
            &seen[..3],
            &SCENE,
            &format!("under a slope of {slope}, {bend}"),
        );
    }
}

/// Through an opening the picture is another space's: this space's media end
/// at the opening.
#[test]
fn media_end_at_an_opening() {
    let gpu = gpu_or_skip!();
    let setup = Setup {
        fog: true,
        opening: Some(face(30)),
        layers: vec![Layer::new(SMOKE, face(40)), Layer::new(SHAFT, face(20))],
        ..Default::default()
    };
    let expected = along(&setup, face(30), SCENE);
    close(&run(&gpu, &setup).pixel[..3], &expected, "the opening");
}

/// A medium that computed a value that is no number leaves the picture as it
/// was.
#[test]
fn a_broken_layer_keeps_the_scene() {
    let gpu = gpu_or_skip!();
    for bad in [f32::NAN, f32::INFINITY] {
        for colour in [[bad; 4], [bad, 0.1, 0.1, 0.5], [0.1, 0.1, 0.1, bad]] {
            let setup = Setup {
                scene: face(50),
                layers: vec![Layer::new(colour, face(20))],
                ..Default::default()
            };
            assert_eq!(run(&gpu, &setup).pixel[..3], SCENE, "{colour:?}");
        }
    }
}

/// What draws at its own depth later sees the soft medium and the layers in
/// front of it, each once.
#[test]
fn the_published_grid_holds_the_layers() {
    let gpu = gpu_or_skip!();
    let mut setup = Setup {
        fog: true,
        layers: vec![Layer::new(SMOKE, face(40)), Layer::new(SHAFT, face(20))],
        ..Default::default()
    };
    let slices = [5, 18, 22, 38, 42, 63];
    let answer = run(&gpu, &setup);
    assert_eq!(answer.grid, [FAR, SIDE as f32, SIDE as f32, SLICES as f32]);
    for z in slices {
        let expected = along(&setup, face(z), [0.0; 3]);
        close(
            &answer.column[z as usize][..3],
            &expected,
            &format!("light at {z}"),
        );
        let through = along(&setup, face(z), [1.0; 3])[0] - expected[0];
        close(
            &answer.column[z as usize][3..],
            &[through],
            &format!("through at {z}"),
        );
    }

    // With no layer the soft medium's own grid is handed on.
    setup.layers.clear();
    let answer = run(&gpu, &setup);
    for z in slices {
        let (s, t) = fog(face(z));
        close(
            &answer.column[z as usize],
            &[s[0], s[1], s[2], t],
            "the fog's",
        );
    }

    // With no soft medium the layers make a grid of their own, farther.
    setup.fog = false;
    setup.layers = vec![Layer::new(SMOKE, 300.0)];
    let answer = run(&gpu, &setup);
    assert_eq!(answer.grid[0], 4096.0);
    close(
        &answer.column[0],
        &[0.0, 0.0, 0.0, 1.0],
        "in front of the smoke",
    );
    let behind = [SMOKE[0], SMOKE[1], SMOKE[2], 1.0 - SMOKE[3]];
    close(&answer.column[63], &behind, "behind the smoke");
}

/// The test's own half floats.
#[test]
fn halves_round_trip() {
    for v in [0.0, 1.0, 0.1, 60_000.0, 0.75] {
        assert!((from_half(half(v)) - v).abs() <= v * 0.0005);
    }
}

/// A surface drawn after the composite sees the sum along the ray up to
/// itself, wherever it stands among the layers.
#[test]
fn what_is_drawn_later_sees_the_media_in_front_of_it() {
    let gpu = gpu_or_skip!();
    // Off the slices' faces, where the surfaces stand.
    let layers = [
        Layer::new(SMOKE, 1.03 * face(40)),
        Layer::new([0.05, 0.4, 0.1, 0.3], 1.03 * face(25)),
        Layer::new([0.2, 0.1, 0.1, 0.4], 1.03 * face(33)),
    ];
    for fog in [false, true] {
        for count in 0..=layers.len() {
            let setup = Setup {
                fog,
                layers: layers[..count].to_vec(),
                ..Default::default()
            };
            if !fog && count == 0 {
                continue;
            }
            let answer = run(&gpu, &setup);
            let reach = answer.grid[0] / FAR;
            for (z, seen) in (0..).zip(&answer.before[0]).step_by(3) {
                // Without fog the composite sets how far the grid reaches.
                let end = 0.5 * (reach * FAR / 0.5).powf((z + 1) as f32 / 64.0) * stretch();
                let what = format!("fog {fog}, {count} layers, slice {z}");
                close(&seen[..3], &along(&setup, end, [0.0; 3]), &what);
                let through = along(&setup, end, [1.0; 3])[0] - seen[0];
                close(&seen[3..], &[through], &what);
            }
        }
    }
}

/// It sees a layer's own edge, which falls within one froxel of the grid: also
/// with another medium behind it (a pane between smoke and the clouds).
#[test]
fn a_layer_in_front_keeps_its_edge() {
    let gpu = gpu_or_skip!();
    let smoke = Layer {
        edge: true,
        ..Layer::new(SMOKE, face(20))
    };
    let behind = Layer::new([0.05, 0.4, 0.1, 0.3], face(50));
    // Slices of a grid that reaches 4096 m: behind both, and between the two.
    for (layers, slice) in [(vec![smoke], 63), (vec![behind, smoke], 20)] {
        let what = format!("{} layers", layers.len());
        let setup = Setup {
            layers,
            ..Default::default()
        };
        let answer = run(&gpu, &setup);
        assert_eq!(answer.grid[1..3], [1.0; 2], "one froxel across the picture");
        let [smoky, clear] = answer.before.map(|column| column[slice]);
        close(
            &smoky,
            &[SMOKE[0], SMOKE[1], SMOKE[2], 1.0 - SMOKE[3]],
            &format!("{what}, right"),
        );
        close(&clear, &[0.0, 0.0, 0.0, 1.0], &format!("{what}, left"));
    }
}
