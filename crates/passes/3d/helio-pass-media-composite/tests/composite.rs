//! The composite on a real device, in a render graph: media at known
//! distances over a known scene, against the sum along the ray computed here.
//! Skips without a GPU adapter.

use std::sync::Arc;

use glam::{Mat4, Vec3};
use helio_core::graph::{ResourceBuilder, ResourceSize};
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, PassContext, RenderPass, ResourceKey,
    ResourceRegistry, SceneBufferProjection, SceneInput,
};
use helio_frame_api::color::SCENE_COLOR;
use helio_frame_api::media::{
    self, FrameMedia, MediaLayer, MediaResources, MediaSurface, MAX_LAYERS,
};
use helio_pass_media_composite::{
    MediaCompositePass, MEDIA_FRONT, MEDIA_FRONT_REACH, MEDIA_GRID, MEDIA_GRID_PARAMETERS,
};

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

const LAYERS: [(&str, &str); MAX_LAYERS] = [
    ("test_layer_0", "test_info_0"),
    ("test_layer_1", "test_info_1"),
    ("test_layer_2", "test_info_2"),
    ("test_layer_3", "test_info_3"),
];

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
}

impl Layer {
    fn new(colour: [f32; 4], distance: f32) -> Self {
        Self {
            colour,
            distance,
            in_scene_colour: false,
            metres: 1.0,
            edge: false,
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
    /// The scene colour, whatever it holds.
    colour: [f32; 3],
    /// Distances along the ray through [`PIXEL`]; the sky at [`SKY`].
    scene: f32,
    surface: Option<f32>,
    opening: Option<f32>,
    fog: bool,
    layers: Vec<Layer>,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            colour: SCENE,
            scene: SKY,
            surface: None,
            opening: None,
            fog: false,
            layers: Vec::new(),
        }
    }
}

/// How far along the test pixel's ray a metre of view depth is.
fn stretch() -> f32 {
    let ndc = (PIXEL as f32 + 0.5) / SIDE as f32 * 2.0 - 1.0;
    let half = (0.75_f32 / 2.0).tan();
    (1.0 + 2.0 * (ndc * half).powi(2)).sqrt()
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

/// A depth image whose every pixel is at `distance` along the test pixel's
/// ray.
fn depth_view((device, queue): &Gpu, distance: Option<f32>) -> wgpu::TextureView {
    let view = texture(
        device,
        [SIDE, SIDE, 1],
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    )
    .create_view(&Default::default());
    let raw = distance.map_or(0.0, |d| NEAR / (d / stretch()));
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(raw),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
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

/// Stands for every pass before the composite: the scene colour, and each
/// medium's resources.
struct Sources {
    colour: [f32; 3],
    views: Vec<(&'static str, wgpu::TextureView)>,
    /// The layers' images.
    layers: Vec<(&'static str, wgpu::TextureView)>,
    parameters: wgpu::Buffer,
    fog: bool,
}

impl RenderPass for Sources {
    fn name(&self) -> &'static str {
        "Sources"
    }
    fn writes(&self) -> &'static [&'static str] {
        let mut names = vec![SCENE_COLOR, "test_parameters"];
        names.extend(self.views.iter().chain(&self.layers).map(|(name, _)| *name));
        helio_frame_api::static_names(&names)
    }
    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.write_color_raw(SCENE_COLOR, FORMAT, ResourceSize::MatchSurface);
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let view: &wgpu::TextureView = ctx
            .registry
            .get(ResourceKey::new(SCENE_COLOR))
            .expect("the scene colour");
        let [r, g, b] = self.colour.map(f64::from);
        ctx.graphics_cmds()
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Test Scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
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
    fn publish<'a>(&self, frame: &mut ResourceRegistry<'a>) {
        // SAFETY: the pass owns them and outlives the frame's registry.
        for (i, (name, view)) in self.views.iter().enumerate() {
            let view =
                unsafe { std::mem::transmute::<&wgpu::TextureView, &'a wgpu::TextureView>(view) };
            // A pass may publish a picture as a value or as a graph binding
            // (clouds are one): either is found.
            if i % 2 == 0 {
                frame.write_texture_view(ResourceKey::new(name), view, "Sources");
            } else {
                frame.write_texture_binding(*name, view, "Sources");
            }
        }
        // As the sky publishes its clouds: bindings, not typed views.
        for (name, view) in &self.layers {
            frame.write_texture_binding(*name, view, "Sources");
        }
        if self.fog {
            let parameters =
                unsafe { std::mem::transmute::<&wgpu::Buffer, &'a wgpu::Buffer>(&self.parameters) };
            frame.write_buffer(ResourceKey::new("test_parameters"), parameters, "Sources");
        }
    }
}

/// Copies the picture, the grid's column at the test pixel, and the medium in
/// front of every slice there and at the pixel up and left of it, into a buffer.
struct Read {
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
    fn reads(&self) -> &'static [&'static str] {
        &[SCENE_COLOR]
    }
    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read(SCENE_COLOR);
        builder.read_optional(MEDIA_GRID);
        builder.read_optional(MEDIA_GRID_PARAMETERS);
        builder.read_optional(MEDIA_FRONT);
        builder.read_optional(MEDIA_FRONT_REACH);
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let view = |name| {
            ctx.registry
                .get::<&wgpu::TextureView>(ResourceKey::new(name))
        };
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let out = entry(1, self.out.as_entire_binding());
        let group = |pipeline: &wgpu::ComputePipeline, entries: &[wgpu::BindGroupEntry<'_>]| {
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries,
            })
        };
        let image = wgpu::BindingResource::TextureView(view(SCENE_COLOR).expect("the picture"));
        let mut groups = vec![(
            &self.picture,
            group(&self.picture, &[entry(0, image), out.clone()]),
        )];
        let parameters = ctx
            .registry
            .get::<&wgpu::Buffer>(ResourceKey::new(MEDIA_GRID_PARAMETERS));
        if let (Some(grid), Some(parameters)) = (view(MEDIA_GRID), parameters) {
            let grid = entry(2, wgpu::BindingResource::TextureView(grid));
            let parameters = entry(3, parameters.as_entire_binding());
            let views = [
                (4, view("test_grid").unwrap_or(&self.no_soft)),
                (5, view(MEDIA_FRONT).unwrap_or(&self.no_front)),
                (6, view(MEDIA_FRONT_REACH).unwrap_or(&self.no_reach)),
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
    let mut layers = Vec::new();
    for ((colour, info), layer) in LAYERS.iter().zip(&setup.layers) {
        let (size, texels, distances) = layer_texels(layer);
        layers.push((*colour, filled(gpu, size, FORMAT, &texels)));
        let format = wgpu::TextureFormat::Rgba32Float;
        layers.push((*info, filled(gpu, size, format, &distances)));
    }
    let mut views = Vec::new();
    if setup.fog {
        let texels: Vec<[u16; 4]> = (0..SLICES)
            .flat_map(|z| {
                let (s, t) = fog(face(z));
                [[s[0], s[1], s[2], t].map(half); (SIDE * SIDE) as usize]
            })
            .collect();
        views.push((
            "test_grid",
            filled(gpu, [SIDE, SIDE, SLICES], FORMAT, &texels),
        ));
    }
    if let Some(surface) = setup.surface {
        views.push(("test_surface", depth_view(gpu, Some(surface))));
    }
    if let Some(opening) = setup.opening {
        let raw = (NEAR / (opening / stretch())).to_bits();
        let texels = vec![[1, raw]; (SIDE * SIDE) as usize];
        let format = wgpu::TextureFormat::Rg32Uint;
        views.push((
            "test_opening",
            filled(gpu, [SIDE, SIDE, 1], format, &texels),
        ));
    }
    let media = FrameMedia {
        medium: setup.fog.then_some(MediaResources {
            grid: "test_grid",
            parameters: "test_parameters",
            rows: ROWS,
        }),
        layers: LAYERS
            .iter()
            .zip(&setup.layers)
            .map(|((colour, info), layer)| MediaLayer {
                colour,
                info,
                metres: layer.metres,
                in_scene_colour: layer.in_scene_colour,
                rows: ROWS,
            })
            .collect(),
        surface: setup.surface.map(|_| MediaSurface {
            depth: "test_surface",
            rows: ROWS,
        }),
        opening: setup.opening.map(|_| "test_opening"),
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
    );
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
    graph.add_pass(Box::new(Sources {
        colour: setup.colour,
        views,
        layers,
        parameters: buffer(bytemuck::bytes_of(&parameters), wgpu::BufferUsages::UNIFORM),
        fog: setup.fog,
    }));
    graph.add_pass(Box::new(MediaCompositePass::new(
        device,
        FORMAT,
        SCENE_COLOR,
        None,
        media,
    )));
    graph.add_pass(Box::new(Read {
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
    let depth = depth_view(gpu, (setup.scene != SKY).then_some(setup.scene));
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
