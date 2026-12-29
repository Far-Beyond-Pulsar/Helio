//! A march that climbs the pyramid finds what one over the pixels alone finds,
//! on screens whose size is odd at some level too.

use wgpu::util::DeviceExt;

const SHADER: &str = "
//!use helio_prelude
//!use helio_hiz
@group(0) @binding(0) var hiz: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> rays: array<array<vec4<f32>, 2>>;
@group(0) @binding(2) var<storage, read_write> found: array<vec4<f32>>;
@compute @workgroup_size(64)
fn march(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&rays) { return; }
    let ray = rays[id.x];
    let pixels = helio_hiz_march(hiz, ray[0].xyz, ray[1].xyz, 0, 0, 4096u);
    let climbing = helio_hiz_march(hiz, ray[0].xyz, ray[1].xyz, 0, 16, 4096u);
    let size = vec2<f32>(textureDimensions(hiz, 0));
    found[id.x] = vec4<f32>(
        select(-1.0, floor(pixels.pos.x * size.x), pixels.hit),
        select(-1.0, floor(pixels.pos.y * size.y), pixels.hit),
        select(-1.0, floor(climbing.pos.x * size.x), climbing.hit),
        select(-1.0, floor(climbing.pos.y * size.y), climbing.hit));
}
";

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    pollster::block_on(adapter.request_device(&Default::default())).ok()
}

/// The nearest pyramid of `pixels` as `hiz_build.wgsl` fills it (`reduction.rs`).
fn pyramid(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    w: u32,
    h: u32,
    pixels: &[f32],
) -> wgpu::TextureView {
    let levels = w.max(h).ilog2() + 1;
    let texels: Vec<f32> = (0..levels)
        .flat_map(|level| {
            let (lw, lh) = ((w >> level).max(1), (h >> level).max(1));
            let mut nearest = vec![0.0f32; (lw * lh) as usize];
            for y in 0..h {
                for x in 0..w {
                    let t = (y >> level).min(lh - 1) * lw + (x >> level).min(lw - 1);
                    let d = pixels[(y * w + x) as usize];
                    nearest[t as usize] = nearest[t as usize].max(d);
                }
            }
            nearest
        })
        .collect();
    device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("march pyramid"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&texels),
        )
        .create_view(&Default::default())
}

#[test]
fn climbing_the_pyramid_passes_no_surface() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no adapter");
        return;
    };
    let source = helio_core::shader::resolve_with(SHADER, &[helio_pass_hiz::HIZ_SNIPPET]);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("march"),
        source: wgpu::ShaderSource::Wgsl(source),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("march"),
        layout: None,
        module: &module,
        entry_point: Some("march"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut seed = 0x9e37_79b9u32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    for (w, h) in [(64, 32), (45, 31), (119, 67), (90, 45), (33, 95)] {
        // Posts a pixel wide before a far wall: a cell read off its place lets a
        // ray past one.
        let pixels: Vec<f32> = (0..w * h)
            .map(|_| if random() < 0.03 { 0.6 } else { 0.1 })
            .collect();
        let hiz = pyramid(&device, &queue, w, h, &pixels);
        let rays: Vec<[[f32; 4]; 2]> = (0..4096)
            .map(|_| {
                [
                    [random(), random(), 0.7, 0.0],
                    [random() * 3.0 - 1.0, random() * 3.0 - 1.0, 0.2, 0.0],
                ]
            })
            .collect();
        let rays = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("march rays"),
            contents: bytemuck::cast_slice(&rays),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("march found"),
                size: 4096 * 16,
                usage,
                mapped_at_creation: false,
            })
        };
        let found = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let back = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("march"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hiz),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: rays.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: found.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(64, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&found, 0, &back, 0, 4096 * 16);
        queue.submit([encoder.finish()]);
        back.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let bytes = back.slice(..).get_mapped_range().expect("mapped");
        let found: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
        let hits = found.iter().filter(|f| f[0] >= 0.0).count();
        let apart = found.iter().filter(|f| f[..2] != f[2..]).count();
        println!("{w}x{h}: {hits} of 4096 rays hit, {apart} find something else climbing");
        assert!(hits > 1000, "{w}x{h}: only {hits} rays hit");
        // A ray through a corner of four pixels may round to either side of it.
        assert!(
            apart <= 8,
            "{w}x{h}: {apart} rays find something else climbing"
        );
    }
}
