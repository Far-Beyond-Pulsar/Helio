//! Film grain on a GPU: the production `apply_grain` over a flat mid-grey
//! image, read back per pixel (an adapter is required; the tests fail rather
//! than skip).

use super::*;
use wgpu::util::DeviceExt;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 880;
const GREY: f32 = 0.18;
const INTENSITY: f32 = 0.15;

fn probe_source() -> String {
    format!(
        "{}
@group(0) @binding(30) var<storage, read_write> probe_out: array<f32>;
@group(0) @binding(31) var<uniform> probe_frame: u32;
@compute @workgroup_size(8, 8)
fn probe_grain(@builtin(global_invocation_id) id: vec3<u32>) {{
    let size = vec2<u32>({WIDTH}u, {HEIGHT}u);
    if any(id.xy >= size) {{ return; }}
    let position = vec2<f32>(id.xy) + 0.5;
    let grey = vec3<f32>({GREY});
    probe_out[id.y * size.x + id.x] = PROBE_CALL.r;
}}
",
        PostProcessPass::build_shader_source(&[])
    )
}

/// The grain added to each pixel of frame `frame` at `grain_size`.
fn grain(grain_size: f32, frame: u32) -> Vec<f32> {
    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&Default::default())
            .await
            .expect("GPU adapter required for film grain tests");
        adapter.request_device(&Default::default()).await.unwrap()
    });
    let uniform = |contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: wgpu::BufferUsages::UNIFORM,
        })
    };
    let settings = PostProcessSettings {
        grain_enabled: true,
        grain_intensity: INTENSITY,
        grain_size,
        grain_response: 1.0,
        ..Default::default()
    }
    .to_gpu();
    let settings = uniform(bytemuck::bytes_of(&settings));
    let frame = uniform(bytemuck::bytes_of(&frame));
    let bytes = u64::from(WIDTH * HEIGHT) * 4;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let readback = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let source = probe_source().replace(
        "PROBE_CALL",
        "apply_grain(grey, position, f32(size.y), probe_frame)",
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Film grain probe"),
        source: wgpu::ShaderSource::Wgsl(helio_core::shader::resolve(&source).into_owned().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("probe_grain"),
        compilation_options: Default::default(),
        cache: None,
    });
    let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            entry(0, settings.as_entire_binding()),
            entry(30, out.as_entire_binding()),
            entry(31, frame.as_entire_binding()),
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, bytes);
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the device finishes");
    let data = readback.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice::<u8, f32>(&data)
        .iter()
        .map(|v| v - GREY)
        .collect()
}

fn std_dev(field: &[f32]) -> f64 {
    (field
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / field.len() as f64)
        .sqrt()
}

/// Correlation of `a` with `b` moved by (`dx`, `dy`).
fn correlation(a: &[f32], b: &[f32], dx: i32, dy: i32) -> f64 {
    let (mut sum, mut n) = (0.0, 0u32);
    for y in 0..HEIGHT as i32 - dy {
        for x in (-dx).max(0)..WIDTH as i32 - dx.max(0) {
            let at = |x: i32, y: i32| (y * WIDTH as i32 + x) as usize;
            sum += f64::from(a[at(x, y)]) * f64::from(b[at(x + dx, y + dy)]);
            n += 1;
        }
    }
    sum / f64::from(n) / (std_dev(a) * std_dev(b))
}

/// The strongest correlation of the field with itself, over offsets from
/// `near` to `far` pixels in every direction.
fn worst_correlation(field: &[f32], near: i32, far: i32) -> f64 {
    let mut worst = 0.0f64;
    for dy in 0..=far {
        for dx in -far..=far {
            if (dy == 0 && dx <= 0) || dx.abs().max(dy) < near {
                continue;
            }
            worst = worst.max(correlation(field, field, dx, dy).abs());
        }
    }
    worst
}

/// A uniform value in [-1, 1] at the settings' strength on mid-grey.
fn expected_std_dev() -> f64 {
    f64::from(INTENSITY * (1.0 - GREY)) / 3.0f64.sqrt()
}

/// Grain has no structure: no pixel says anything about another, in any
/// direction (diagonal lines show as a correlation near 0.5).
#[test]
fn grain_has_no_pattern() {
    if crate::test_gpu::no_adapter("grain_has_no_pattern") {
        return;
    }
    let field = grain(1.0, 7);
    assert!((std_dev(&field) - expected_std_dev()).abs() < 1e-3);
    let worst = worst_correlation(&field, 1, 8);
    assert!(worst < 0.01, "{worst}");
}

/// Each frame draws its own field, also late in a long session.
#[test]
fn grain_changes_every_frame() {
    if crate::test_gpu::no_adapter("grain_changes_every_frame") {
        return;
    }
    for frame in [0, 1, 1_000_000] {
        let c = correlation(&grain(1.0, frame), &grain(1.0, frame + 1), 0, 0);
        assert!(c.abs() < 0.01, "frame {frame}: {c}");
    }
}

/// A larger, fractional size makes grains that span pixels, of about the same
/// strength, with nothing repeating beyond them.
#[test]
fn grain_size_widens_the_grains() {
    if crate::test_gpu::no_adapter("grain_size_widens_the_grains") {
        return;
    }
    let field = grain(2.5, 3);
    let relative = std_dev(&field) / expected_std_dev();
    assert!((0.9..1.1).contains(&relative), "{relative}");
    let neighbour = correlation(&field, &field, 1, 0);
    assert!(neighbour > 0.4, "{neighbour}");
    let worst = worst_correlation(&field, 6, 12);
    assert!(worst < 0.01, "{worst}");
}
