//! The grade of display-referred colour (`grade_display`), from the wheels and
//! through a LUT, on a software adapter. Identity wheels leave colour untouched,
//! lift/gamma/gain follow their formula, a hue shift is a rotation around grey,
//! the LUT holds the same grade, and a LUT asked for but not loaded changes
//! nothing.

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

/// Where the grade of a test comes from.
#[derive(Clone, Copy)]
enum Grade {
    Wheels,
    /// The settings ask for a LUT and none is loaded.
    NoLut,
    /// [`LutBuilder`]'s, of this many texels a side.
    Built(u32),
}

/// Every one of `inputs` graded under `settings`.
fn graded(settings: &PostProcessSettings, grade: Grade, inputs: &[[f32; 3]]) -> Vec<[f32; 3]> {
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
    let settings = PostProcessSettings {
        lut_platform: u32::from(!matches!(grade, Grade::Wheels)),
        ..settings.clone()
    };
    let source = format!(
        "{}
@group(0) @binding(30) var<storage, read_write> probe: array<vec4<f32>>;
@compute @workgroup_size(1)
fn probe_wheels(@builtin(global_invocation_id) id: vec3<u32>) {{
    probe[id.x] = vec4<f32>(grade_display(probe[id.x].rgb), 1.0);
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
    let words: Vec<[f32; 4]> = inputs.iter().map(|c| [c[0], c[1], c[2], 0.0]).collect();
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
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let lut = match grade {
        Grade::Wheels | Grade::NoLut => lut_builder::no_lut(&device),
        Grade::Built(size) => {
            let mut builder = LutBuilder::new(&device, size);
            assert!(builder.build_if_needed(&device, &queue, &uniform, 0));
            builder.lut_view().clone()
        }
    };
    let entries = [
        wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 30,
            resource: data.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 19,
            resource: wgpu::BindingResource::TextureView(&lut),
        },
        wgpu::BindGroupEntry {
            binding: 4,
            resource: wgpu::BindingResource::Sampler(&sampler),
        },
    ];
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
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

/// Lift/gamma/gain as documented, mixed by `lut_intensity`.
fn lift_gamma_gain(s: &PostProcessSettings, c: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| {
        let lifted = c[i] * (1.0 - s.lift_color[i]) + s.lift_color[i];
        let g = lifted.max(0.0).powf(s.gamma_color[i] + 1.0) * s.gain_color[i];
        c[i] + (g - c[i]) * s.lut_intensity
    })
}

fn assert_near(got: &[[f32; 3]], want: &[[f32; 3]], tolerance: f32, what: &str) {
    assert_eq!(got.len(), want.len());
    for (got, want) in got.iter().zip(want) {
        assert!(
            (0..3).all(|i| (got[i] - want[i]).abs() < tolerance),
            "{what}: got {got:?}, want {want:?}"
        );
    }
}

#[test]
fn identity_wheels_leave_colour_untouched() {
    if crate::test_gpu::no_adapter("identity_wheels_leave_colour_untouched") {
        return;
    }
    let out = graded(&PostProcessSettings::default(), Grade::Wheels, &INPUTS);
    for (input, output) in INPUTS.iter().zip(&out) {
        assert_eq!(input, output, "identity wheels changed {input:?}");
    }
}

/// A camera that asks for a LUT and has none loaded: the picture is the one of
/// a camera that asks for none, to the bit. Sampling a coarse identity LUT is
/// not (a sampler's 8-bit weights show in dark tones).
#[test]
fn a_lut_asked_for_and_not_loaded_changes_nothing() {
    if crate::test_gpu::no_adapter("a_lut_asked_for_and_not_loaded_changes_nothing") {
        return;
    }
    let wheels = PostProcessSettings {
        hue_shift: 12.0,
        gain_color: [1.05, 1.0, 0.92],
        ..Default::default()
    };
    let dark = [[0.004, 0.0037, 0.0041], [0.02, 0.018, 0.021]];
    let colours = [&INPUTS[..], &dark].concat();
    for settings in [PostProcessSettings::default(), wheels] {
        let with = graded(&settings, Grade::NoLut, &colours);
        let without = graded(&settings, Grade::Wheels, &colours);
        assert_eq!(with, without);
    }
}

#[test]
fn set_wheels_follow_their_formula() {
    if crate::test_gpu::no_adapter("set_wheels_follow_their_formula") {
        return;
    }
    let settings = PostProcessSettings {
        lift_color: [0.02, 0.01, 0.0],
        gamma_color: [0.0, -0.05, 0.1],
        gain_color: [1.05, 1.0, 0.92],
        lut_intensity: 0.8,
        ..Default::default()
    };
    let out = graded(&settings, Grade::Wheels, &INPUTS);
    let want = INPUTS.map(|c| lift_gamma_gain(&settings, c));
    assert_near(&out, &want, 1e-4, "wheels");
    // The wheels act: black is lifted, white takes the gain.
    assert!(out[0][0] > 0.01 && out[0][2] < 1e-6, "{:?}", out[0]);
    assert!(out[2][2] < out[2][0], "{:?}", out[2]);
}

/// What a hue shift is, said without its matrix: greys and luminance stay, a
/// turn and its opposite cancel, three thirds are a whole turn, and a third
/// takes red towards green.
#[test]
fn a_hue_shift_turns_colour_around_grey() {
    if crate::test_gpu::no_adapter("a_hue_shift_turns_colour_around_grey") {
        return;
    }
    // Muted, so no channel of a turned colour is below 0 (where the wheels
    // that follow cut it off).
    let colours = [
        [0.0, 0.0, 0.0],
        [0.18, 0.18, 0.18],
        [1.0, 1.0, 1.0],
        [0.6, 0.45, 0.4],
        [0.35, 0.5, 0.4],
        [0.4, 0.45, 0.65],
    ];
    let turned = |degrees: f32, from: &[[f32; 3]]| {
        let settings = PostProcessSettings {
            hue_shift: degrees,
            ..Default::default()
        };
        graded(&settings, Grade::Wheels, from)
    };
    let luminance = |c: &[f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    for degrees in [12.0, 90.0, -150.0] {
        let there = turned(degrees, &colours);
        assert_near(&there[..3], &colours[..3], 1e-3, "greys");
        for (from, to) in colours.iter().zip(&there) {
            assert!(
                (luminance(from) - luminance(to)).abs() < 2e-3,
                "{degrees} degrees: {from:?} became {to:?}"
            );
        }
        for (from, to) in colours[3..].iter().zip(&there[3..]) {
            let moved: f32 = (0..3).map(|i| (from[i] - to[i]).abs()).sum();
            assert!(moved > 0.01, "{degrees} degrees left {from:?} at {to:?}");
        }
        assert_near(&turned(-degrees, &there), &colours, 3e-3, "there and back");
    }
    let third = turned(120.0, &colours);
    let whole = turned(120.0, &turned(120.0, &third));
    assert_near(&whole, &colours, 3e-3, "a whole turn");
    let red = third[3];
    assert!(red[1] > red[0] && red[1] > red[2], "red became {red:?}");
}

/// The LUT's texels are the graded colours from 0 to 1, whatever its size.
#[test]
fn a_built_lut_holds_the_wheels_grade() {
    if crate::test_gpu::no_adapter("a_built_lut_holds_the_wheels_grade") {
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
    for size in [16, 32] {
        let at = |i: u32| i as f32 / (size - 1) as f32;
        let texels = [
            [0, 0, 0],
            [size - 1, size - 1, size - 1],
            [size - 1, 0, 0],
            [3, 9, size - 2],
        ]
        .map(|texel| texel.map(at));
        let direct = graded(&settings, Grade::Wheels, &texels);
        let through = graded(&settings, Grade::Built(size), &texels);
        assert_near(&through, &direct, 2e-3, "LUT texels");
    }
}
