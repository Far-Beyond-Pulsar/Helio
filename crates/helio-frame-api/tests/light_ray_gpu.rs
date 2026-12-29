//! The occlusion ray toward a light sample (`light_occlusion_ray`): it leaves
//! its surface and ends just in front of the light's own surface, however
//! slanted that surface is seen, so an emitting mesh does not shadow itself.
//! Runs on a real device; skipped without one.

use helio_frame_api::rays::light_samples::SNIPPET as SAMPLES;
use helio_frame_api::rays::stream::SNIPPET as STREAM;
use helio_frame_api::sampling::HASH_SNIPPET;

const PAIRS: u32 = 16384;
/// What the kernel writes of a pair: the cosine at the light, how far the
/// ray's end is in front of the light's surface, how far from its point, the
/// ray's height over its own surface at the start and at the end, the offset
/// it leaves by, the offset of a ray without width at the light.
const FIELDS: usize = 7;

const KERNEL: &str = r#"//!use frame_hash
//!use frame_ray_stream
//!use frame_light_samples
@group(0) @binding(0) var<storage, read_write> out: array<f32>;

fn h(x: u32) -> f32 {
    return frame_unit(frame_hash(x));
}

fn unit(r: u32) -> vec3<f32> {
    let z = h(r) * 2.0 - 1.0;
    let phi = h(r + 1u) * 6.2831853;
    return vec3<f32>(sqrt(1.0 - z * z) * vec2<f32>(cos(phi), sin(phi)), z);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let r = i * 16u;
    // A surface point within 20 m of the frame's origin, a light 0.3 to 30 m
    // away, their surfaces facing each other at any slant.
    let x = unit(r) * 20.0 * h(r + 2u);
    let dir = unit(r + 3u);
    let distance = 0.3 * pow(100.0, h(r + 5u));
    var side = unit(r + 6u);
    if dot(side, dir) < 0.0 { side = -side; }
    var light = unit(r + 8u);
    if dot(light, dir) > 0.0 { light = -light; }
    // From a pixel's width to a bounced ray's.
    let width = 0.001 * pow(5000.0, h(r + 10u));
    // As a sample's row holds the direction.
    let ray = light_occlusion_ray(x, side, width, scene_unpack_unit(scene_pack_unit(dir)), distance, 1e6, 0u);
    // From the surface point: what is left of f32 at 20 m is not the question.
    let start = ray.origin - x;
    let end = start + ray.dir * ray.t_max;
    let short_of = end - dir * distance;
    let at = i * 7u;
    out[at] = -dot(light, dir);
    out[at + 1u] = dot(short_of, light);
    out[at + 2u] = length(short_of);
    out[at + 3u] = dot(start, side);
    out[at + 4u] = dot(end, side) - min(dot(dir * distance, side), 0.0);
    out[at + 5u] = scene_surface_offset(x, width);
    out[at + 6u] = scene_surface_offset(x + dir * distance, 0.0);
}
"#;

fn run() -> Option<Vec<f32>> {
    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })?;
    let source = helio_core::shader::resolve_with(KERNEL, &[HASH_SNIPPET, STREAM, SAMPLES]);
    #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = u64::from(PAIRS) * FIELDS as u64 * 4;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(PAIRS / 64, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().expect("mapped");
    Some(bytemuck::cast_slice::<u8, f32>(&mapped).to_vec())
}

#[test]
fn a_ray_toward_a_light_ends_in_front_of_the_light_s_surface() {
    let Some(values) = run() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let mut slanted = 0;
    for (i, v) in values.as_chunks::<FIELDS>().0.iter().enumerate() {
        let [cos_l, in_front, left, start, end, off, exact] = *v;
        // Flatter than this the rounded direction can still end behind it.
        if cos_l > 0.07 {
            assert!(in_front > 0.0, "pair {i}: {in_front} m, cosine {cos_l}");
            slanted += u32::from(cos_l < 0.5);
        }
        // Nothing farther than this from the light's point is passed unseen,
        // however wide the ray: `LIGHT_RAY_SHORT` and the rounding, at 30 m.
        assert!(left < 2.0 * exact + 0.016, "pair {i}: {left} m short");
        // It never goes back through the surface it leaves.
        assert!((start - off).abs() < 1e-5, "pair {i}: starts at {start}");
        assert!(end > -1.1e-3, "pair {i}: ends at {end}");
    }
    assert!(slanted > 1000, "{slanted} lights at a slant");
}
