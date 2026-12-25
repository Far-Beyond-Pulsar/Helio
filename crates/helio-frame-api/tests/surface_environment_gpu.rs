//! The light a specular lobe finds where nothing traced it
//! (`surface_sky_share`): under a sky that is the same all around, exactly
//! what the bounced light says arrives, for every width of lobe and whether
//! it is less than the open sky gives (a roof) or more (lamps). Runs on a
//! real device; skipped without one.

use helio_frame_api::lighting::sky::{
    SKY_RADIANCE_SNIPPET, SKY_SNIPPET, SKY_TABLE_SNIPPET, SURFACE_AMBIENT_SNIPPET,
    SURFACE_ENVIRONMENT_SNIPPET,
};

/// Without an atmosphere (`sky_frame` zero) the sky is `surface_ambient`'s
/// hemisphere, one radiance along the normal the lobe is about here.
const KERNEL: &str = r#"//!use frame_sky
//!use sky_table
//!use sky_radiance
//!use surface_ambient
//!use surface_environment
@group(0) @binding(0) var<storage, read> sky_frame: SkyFrame;
@group(0) @binding(1) var<storage, read> sky_table: array<vec4<f32>>;
@group(0) @binding(2) var sky_radiance: texture_3d<f32>;
@group(0) @binding(3) var sky_radiance_sampler: sampler;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;

const AMBIENT: vec3<f32> = vec3<f32>(2.0);

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let roughness = f32(id.x % 8u) / 7.0;
    // From a 64th of the open sky's light to twice it.
    let arrives = AMBIENT.x * exp2(f32(id.x / 8u) - 6.0);
    let n = vec3<f32>(0.0, 1.0, 0.0);
    let bands = specular_lobe_bands(roughness);
    let reached = surface_sky_share(vec3<f32>(0.0), n, bands, AMBIENT, true, vec4<f32>(vec3<f32>(arrives), 1.0));
    let sky = surface_sky(vec3<f32>(0.0), n, bands, AMBIENT, true);
    out[id.x] = vec4<f32>(arrives * reached.around + sky.x * reached.share, arrives, reached.share, roughness);
}
"#;

#[test]
fn a_lobe_finds_as_much_light_as_arrives() {
    let made = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter.request_device(&Default::default()).await.ok()
    });
    let Some((device, queue)) = made else {
        eprintln!("no GPU: skipped");
        return;
    };
    #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(helio_core::shader::resolve_with(
            KERNEL,
            &[
                SKY_SNIPPET,
                SKY_TABLE_SNIPPET,
                SKY_RADIANCE_SNIPPET,
                SURFACE_AMBIENT_SNIPPET,
                SURFACE_ENVIRONMENT_SNIPPET,
            ],
        )),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |size, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let size = 64 * 16;
    let zeros = buffer(4096, wgpu::BufferUsages::STORAGE);
    let out = buffer(
        size,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let read = buffer(
        size,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let sky = device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let resources = [
        zeros.as_entire_binding(),
        zeros.as_entire_binding(),
        wgpu::BindingResource::TextureView(&sky),
        wgpu::BindingResource::Sampler(&sampler),
        out.as_entire_binding(),
    ];
    let entries: Vec<_> = (0..)
        .zip(resources)
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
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

    for [light, arrives, share, roughness] in values {
        assert!(
            (light / arrives - 1.0).abs() < 1e-4,
            "a lobe of roughness {roughness:.2} finds {light} where {arrives} arrives"
        );
        assert!((0.0..=1.0).contains(share), "a share of the sky: {share}");
    }
    let mirror_in_the_open = values[6 * 8][2];
    assert!(
        (mirror_in_the_open - 1.0).abs() < 1e-4,
        "a mirror under the open sky shows the sky alone: {mirror_in_the_open}"
    );
}
