//! The far indirect occlusion (`indirect_occlusion::FAR`) as a reader loads
//! it: a written texel comes back, and where no pass wrote the texture (the
//! graph's 1x1 blank) or the pixel is outside it, nothing is occluded and
//! nothing returned (Helio#424). That the graph makes no texture when nobody
//! writes it is `far_occlusion_port.rs`. Runs on a real device; skipped without
//! one.

use helio_frame_api::lighting::indirect_occlusion::SNIPPET;

const KERNEL: &str = r#"//!use frame_indirect_occlusion
@group(0) @binding(0) var blank: texture_2d<f32>;
@group(0) @binding(1) var written: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;

fn put(at: u32, tex: texture_2d<f32>, pix: vec2<i32>) {
    let far = indirect_occlusion_far_load(tex, pix);
    out[at] = vec4<f32>(far.returned, far.visibility);
}

@compute @workgroup_size(1)
fn main() {
    put(0u, blank, vec2<i32>(0, 0));
    put(1u, written, vec2<i32>(2, 1));
    put(2u, written, vec2<i32>(4, 0));
    put(3u, written, vec2<i32>(-1, 0));
}
"#;

/// `(2.0, 1.0, 0.5, 0.25)` as `Rgba16Float`: rgb returned, a visibility.
const TEXEL: [u16; 4] = [0x4000, 0x3C00, 0x3800, 0x3400];
const NONE: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })
}

/// A `side` by `side` texture, every texel [`TEXEL`].
fn texture(device: &wgpu::Device, queue: &wgpu::Queue, side: u32) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width: side,
        height: side,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let texels = vec![TEXEL; (side * side) as usize];
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(side * 8),
            rows_per_image: Some(side),
        },
        size,
    );
    texture.create_view(&Default::default())
}

#[test]
fn the_far_occlusion_reads_as_nothing_where_no_pass_wrote_it() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(helio_core::shader::resolve_with(KERNEL, &[SNIPPET])),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = 4 * 16;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let blank = texture(&device, &queue, 1);
    let written = texture(&device, &queue, 4);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&blank),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&written),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().expect("mapped");
    let values: &[[f32; 4]] = bytemuck::cast_slice(&mapped);

    assert_eq!(values[0], NONE, "the 1x1 blank's texel is not read");
    assert_eq!(values[1], [2.0, 1.0, 0.5, 0.25], "a written texel");
    assert_eq!(values[2], NONE, "past the texture");
    assert_eq!(values[3], NONE, "before the texture");
}
