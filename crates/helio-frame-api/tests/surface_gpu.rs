//! The surface at a lit point goes through both of its encodings and back, a
//! ray stream's `SceneSurface` row and the G-buffer's texels, within each
//! field's precision. Runs on a real device; skipped without one.

use helio_frame_api::gbuffer::SURFACE_SNIPPET;
use helio_frame_api::rays::stream::{SNIPPET as STREAM, SURFACE_SNIPPET as ROWS};
use helio_frame_api::sampling::HASH_SNIPPET;

const SURFACES: u32 = 4096;
/// `SurfaceData` as floats: albedo 4, normal 3, ao, roughness, metallic,
/// F0 3, emissive 3, alpha, flags, subsurface 3, radius, aniso x, y,
/// rotation.
const FIELDS: usize = 25;

const KERNEL: &str = r#"//!use frame_hash
//!use frame_ray_stream
//!use frame_ray_surface
//!use frame_surface
@group(0) @binding(0) var<storage, read_write> out: array<f32>;

fn h(x: u32) -> f32 {
    return frame_unit(frame_hash(x));
}

fn write(at: u32, s: SurfaceData) {
    let f = array<f32, 25>(s.albedo.r, s.albedo.g, s.albedo.b, s.albedo.a,
        s.normal.x, s.normal.y, s.normal.z, s.ao, s.roughness, s.metallic,
        s.specular_f0.r, s.specular_f0.g, s.specular_f0.b,
        s.emissive.r, s.emissive.g, s.emissive.b, s.alpha, f32(s.flags),
        s.subsurface_color.r, s.subsurface_color.g, s.subsurface_color.b,
        s.subsurface_radius, s.roughness_aniso_x, s.roughness_aniso_y, s.aniso_rotation);
    for (var k = 0u; k < 25u; k++) { out[at + k] = f[k]; }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let r = i * 32u;
    let z = h(r) * 2.0 - 1.0;
    let phi = h(r + 1u) * 6.2831853;
    let n = vec3<f32>(sqrt(1.0 - z * z) * cos(phi), sqrt(1.0 - z * z) * sin(phi), z);
    var s = surface_data(vec3<f32>(h(r + 2u), h(r + 3u), h(r + 4u)), n, h(r + 5u), h(r + 6u),
        vec3<f32>(h(r + 7u), h(r + 8u), h(r + 9u)) * 100.0);
    s.ao = h(r + 10u);
    s.specular_f0 = vec3<f32>(h(r + 11u), h(r + 12u), h(r + 13u));
    s.flags = u32(h(r + 14u) * 16.0) & 15u;
    s.subsurface_color = vec3<f32>(h(r + 15u), h(r + 16u), h(r + 17u)) * 2.0;
    s.subsurface_radius = h(r + 18u) * 10.0;
    s.roughness_aniso_x = h(r + 19u);
    s.roughness_aniso_y = h(r + 20u);
    s.aniso_rotation = h(r + 21u) * 20.0 - 10.0;
    let base = i * 3u * 25u;
    write(base, s);
    let packed = scene_surface_pack(s, n);
    // Every second row said to have a filtered normal: read back as said, and
    // nothing else of the surface moves.
    var row = packed;
    if (i & 1u) == 1u { row = scene_surface_filtered(packed); }
    write(base + 25u, scene_surface_unpack(row));
    if scene_surface_is_filtered(packed) || scene_surface_is_filtered(row) != ((i & 1u) == 1u) { out[base + 25u + 17u] = -1.0; }
    write(base + 50u, gbuffer_surface_at(gbuffer_surface_texels(s)));
}
"#;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })
}

fn run(device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<f32> {
    let source =
        helio_core::shader::resolve_with(KERNEL, &[HASH_SNIPPET, STREAM, ROWS, SURFACE_SNIPPET]);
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
    let size = u64::from(SURFACES) * 3 * FIELDS as u64 * 4;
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
        pass.dispatch_workgroups(SURFACES / 64, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().expect("mapped");
    bytemuck::cast_slice::<u8, f32>(&mapped).to_vec()
}

#[test]
fn a_surface_survives_both_encodings() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let values = run(&device, &queue);
    let mut worst_normal = 0.0f64;
    let unorm8 = 0.5 / 255.0 + 1e-6;
    let near = |what: &str, a: f32, b: f32, within: f32| {
        assert!((a - b).abs() <= within, "{what}: {a} -> {b}");
    };
    for i in 0..SURFACES as usize {
        let at = i * 3 * FIELDS;
        let s = &values[at..at + FIELDS];
        let row = &values[at + FIELDS..at + 2 * FIELDS];
        let texels = &values[at + 2 * FIELDS..at + 3 * FIELDS];
        // The row keeps albedo, occlusion, roughness and metalness in 8 bits;
        // the G-buffer's colour targets round them after the encoding.
        for k in [0, 1, 2, 7, 8, 9] {
            near("a unorm of the row", s[k], row[k], unorm8);
            near("a unorm of the texels", s[k], texels[k], 0.0);
        }
        assert_eq!(row[3], 1.0, "a hit is covered");
        assert_eq!(row[16], 1.0, "a hit is covered");
        for back in [row, texels] {
            assert_eq!(s[17], back[17], "flags are exact");
            for k in 10..13 {
                near("F0", s[k], back[k], 0.5 / 1023.0 + 1e-6);
            }
            // The lobes' fields, which nothing reads without a flag.
            let lobes = s[17] != 0.0;
            for range in [13..16, 18..21] {
                if range.start == 18 && !lobes {
                    continue;
                }
                let most = s[range.clone()].iter().copied().fold(0.0, f32::max);
                for k in range {
                    near("radiance", s[k], back[k], most / 256.0 + 1e-6);
                }
            }
            if lobes {
                // The radius as r / (1 + r), the anisotropic roughnesses as
                // square roots: within half a step of those.
                let share = |r: f32| r / (1.0 + r);
                near("radius", share(s[21]), share(back[21]), unorm8);
                for k in [22, 23] {
                    near("anisotropy", s[k].sqrt(), back[k].sqrt(), unorm8);
                }
                // The rotation: the same axis (a half turn is none), within half
                // a step of a half turn in 256.
                let (a, b) = (s[24], back[24]);
                let off = (a - b).rem_euclid(std::f32::consts::PI);
                let off = off.min(std::f32::consts::PI - off);
                near("rotation", off, 0.0, std::f32::consts::PI / 512.0 + 1e-4);
            }
            let n = [s[4], s[5], s[6]].map(f64::from);
            let m = [back[4], back[5], back[6]].map(f64::from);
            let cross = [
                n[1] * m[2] - n[2] * m[1],
                n[2] * m[0] - n[0] * m[2],
                n[0] * m[1] - n[1] * m[0],
            ];
            worst_normal = worst_normal.max(cross.iter().map(|v| v * v).sum::<f64>().sqrt().asin());
        }
    }
    assert!(worst_normal < 1e-4, "{worst_normal} rad");
}
