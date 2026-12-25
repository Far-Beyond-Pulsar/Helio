//! The grading wheels without a LUT: the production `apply_wheel_grade` on a
//! software adapter, against the CPU form of the grade the LUT bakes
//! (`lut_build.wgsl`). Identity wheels leave colour untouched; set wheels act.

use super::*;
use wgpu::util::DeviceExt;

const INPUTS: [[f32; 3]; 6] = [
    [0.0, 0.0, 0.0],
    [0.18, 0.18, 0.18],
    [1.0, 1.0, 1.0],
    [0.8, 0.2, 0.1],
    [0.1, 0.5, 0.2],
    [0.3, 0.4, 0.9],
];

/// `apply_wheel_grade` of every input under `settings`.
fn graded(settings: &PostProcessSettings) -> Vec<[f32; 3]> {
    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                force_fallback_adapter: true,
                ..Default::default()
            })
            .await
            .expect("a software adapter is required for the grading wheel tests");
        adapter.request_device(&Default::default()).await.unwrap()
    });
    let source = format!(
        "{}
@group(0) @binding(30) var<storage, read_write> probe: array<vec4<f32>>;
@compute @workgroup_size(1)
fn probe_wheels(@builtin(global_invocation_id) id: vec3<u32>) {{
    probe[id.x] = vec4<f32>(apply_wheel_grade(probe[id.x].rgb), 1.0);
}}
",
        PostProcessPass::build_shader_source(&[])
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Grading wheels probe"),
        source: wgpu::ShaderSource::Wgsl(helio_core::shader::resolve(&source).into_owned().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("probe_wheels"),
        compilation_options: Default::default(),
        cache: None,
    });
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&settings.to_gpu()),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let words: Vec<[f32; 4]> = INPUTS.iter().map(|c| [c[0], c[1], c[2], 0.0]).collect();
    let data = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&words),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let size = (words.len() * 16) as u64;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 30,
                resource: data.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(words.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&data, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the device finishes");
    let out: Vec<[f32; 4]> =
        bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec();
    out.iter().map(|v| [v[0], v[1], v[2]]).collect()
}

/// The CPU form of `lut_build.wgsl`'s grade: hue rotation, then
/// lift/gamma/gain, mixed by `lut_intensity`.
fn expected(s: &PostProcessSettings, c: [f32; 3]) -> [f32; 3] {
    let a = s.hue_shift.to_radians();
    let (cos_a, sin_a) = (a.cos(), a.sin());
    // Columns of the shader's mat3x3 (column-major).
    let m = [
        [0.213, 0.213 - 0.213 * cos_a + 0.144 * sin_a, 0.213 - 0.213 * cos_a - 0.756 * sin_a],
        [0.715, 0.715 - 0.715 * cos_a - 0.283 * sin_a, 0.715 - 0.715 * cos_a + 0.416 * sin_a],
        [0.072, 0.072 - 0.072 * cos_a + 0.860 * sin_a, 0.072 - 0.072 * cos_a - 0.461 * sin_a],
    ];
    let h = if s.hue_shift.abs() < 0.001 {
        c
    } else {
        std::array::from_fn(|row| (0..3).map(|col| m[col][row] * c[col]).sum())
    };
    std::array::from_fn(|i| {
        let lifted = h[i] * (1.0 - s.lift_color[i]) + s.lift_color[i];
        let g = lifted.max(0.0).powf(s.gamma_color[i] + 1.0) * s.gain_color[i];
        c[i] + (g - c[i]) * s.lut_intensity
    })
}

#[test]
fn identity_wheels_leave_colour_untouched() {
    if crate::test_gpu::no_adapter("identity_wheels_leave_colour_untouched") {
        return;
    }
    let out = graded(&PostProcessSettings::default());
    for (input, output) in INPUTS.iter().zip(&out) {
        assert_eq!(input, output, "identity wheels changed {input:?}");
    }
}

#[test]
fn set_wheels_grade_as_the_lut_bakes() {
    if crate::test_gpu::no_adapter("set_wheels_grade_as_the_lut_bakes") {
        return;
    }
    let settings = PostProcessSettings {
        lift_color: [0.02, 0.01, 0.0],
        gamma_color: [0.0, -0.05, 0.1],
        gain_color: [1.05, 1.0, 0.92],
        hue_shift: 12.0,
        lut_intensity: 0.8,
        ..Default::default()
    };
    let out = graded(&settings);
    for (input, output) in INPUTS.iter().zip(&out) {
        let want = expected(&settings, *input);
        for i in 0..3 {
            assert!(
                (output[i] - want[i]).abs() < 1e-4,
                "{input:?}: got {output:?}, want {want:?}"
            );
        }
    }
    // The wheels act: black is lifted, white takes the gain.
    assert!(out[0][0] > 0.01 && out[0][2] < 1e-6, "{:?}", out[0]);
    assert!(out[2][2] < out[2][0], "{:?}", out[2]);
}
