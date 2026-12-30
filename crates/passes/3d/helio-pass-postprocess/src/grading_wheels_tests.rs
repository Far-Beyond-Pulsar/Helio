//! The grade of display-referred colour (`grade_display`), from the wheels and
//! the grading tables, on a software adapter. Identity wheels leave colour
//! untouched, lift/gamma/gain follow their formula, a hue shift is a rotation
//! around grey, a table is read by its number, faded between two and mixed by
//! the strength, and a table asked for but not published changes nothing.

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

/// Which tables a test binds.
#[derive(Clone, Copy)]
enum Tables {
    Unpublished,
    /// Two of this many texels a side: table 1 is the negative, table 2 puts
    /// red, green and blue one channel on.
    Two(u32),
}

fn negative(c: [f32; 3]) -> [f32; 3] {
    c.map(|v| 1.0 - v)
}

fn rotated(c: [f32; 3]) -> [f32; 3] {
    [c[2], c[0], c[1]]
}

fn encode(v: f32) -> f32 {
    match v <= 0.003_130_8 {
        true => 12.92 * v,
        false => 1.055 * v.powf(1.0 / 2.4) - 0.055,
    }
}

fn decode(v: f32) -> f32 {
    match v <= 0.040_45 {
        true => v / 12.92,
        false => ((v + 0.055) / 1.055).powf(2.4),
    }
}

/// What a table makes of linear colour: it is looked up with the encoded one.
fn through(table: fn([f32; 3]) -> [f32; 3], c: [f32; 3]) -> [f32; 3] {
    table(c.map(encode)).map(decode)
}

/// The two tables of [`Tables::Two`] as one texture.
fn two_tables(device: &wgpu::Device, queue: &wgpu::Queue, size: u32) -> wgpu::TextureView {
    let extent = wgpu::Extent3d {
        width: size,
        height: size,
        depth_or_array_layers: size * 2,
    };
    let mut texels: Vec<f32> = Vec::new();
    let at = |i: u32| i as f32 / (size - 1) as f32;
    for table in [negative, rotated] {
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    let [x, y, z] = table([at(r), at(g), at(b)]);
                    texels.extend([x, y, z, 1.0]);
                }
            }
        }
    }
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: None,
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&texels),
    );
    texture.create_view(&Default::default())
}

/// Every one of `inputs` graded under `settings`.
fn graded(settings: &PostProcessSettings, tables: Tables, inputs: &[[f32; 3]]) -> Vec<[f32; 3]> {
    graded_gpu(settings.to_gpu(), tables, inputs)
}

/// [`graded`] for uniforms as the volume blend leaves them.
fn graded_gpu(
    uniforms: GpuPostProcessUniforms,
    tables: Tables,
    inputs: &[[f32; 3]],
) -> Vec<[f32; 3]> {
    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                force_fallback_adapter: true,
                ..Default::default()
            })
            .await
            .expect("a software adapter is required for the grading wheel tests");
        // The test's tables are 32-bit floats, sampled with filtering.
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: adapter.features() & wgpu::Features::FLOAT32_FILTERABLE,
                ..Default::default()
            })
            .await
            .unwrap()
    });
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
        contents: bytemuck::bytes_of(&uniforms),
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
    let lut = match tables {
        Tables::Unpublished => grading_tables::no_grading_tables(&device),
        Tables::Two(size) => two_tables(&device, &queue, size),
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
    let out = graded(
        &PostProcessSettings::default(),
        Tables::Unpublished,
        &INPUTS,
    );
    for (input, output) in INPUTS.iter().zip(&out) {
        assert_eq!(input, output, "identity wheels changed {input:?}");
    }
}

/// Settings that name a table while none is published: the picture is the one
/// of settings that name none, to the bit. Sampling a coarse identity table is
/// not (a sampler's 8-bit weights show in dark tones).
#[test]
fn a_table_asked_for_and_not_published_changes_nothing() {
    if crate::test_gpu::no_adapter("a_table_asked_for_and_not_published_changes_nothing") {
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
        let named = PostProcessSettings {
            lut_table: 1,
            ..settings.clone()
        };
        let with = graded(&named, Tables::Unpublished, &colours);
        let without = graded(&settings, Tables::Unpublished, &colours);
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
    let out = graded(&settings, Tables::Unpublished, &INPUTS);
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
        graded(&settings, Tables::Unpublished, from)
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

/// A table is found by its number, its corners are exact, and the strength
/// mixes it with the colour it was given.
#[test]
fn a_table_is_read_by_its_number_and_mixed_by_the_strength() {
    if crate::test_gpu::no_adapter("a_table_is_read_by_its_number_and_mixed_by_the_strength") {
        return;
    }
    for (number, table) in [(1, negative as fn([f32; 3]) -> [f32; 3]), (2, rotated)] {
        for strength in [1.0, 0.25] {
            let settings = PostProcessSettings {
                lut_table: number,
                lut_intensity: strength,
                ..Default::default()
            };
            let out = graded(&settings, Tables::Two(16), &INPUTS);
            let want = INPUTS.map(|c| {
                let t = through(table, c);
                std::array::from_fn(|i| c[i] + (t[i] - c[i]) * strength)
            });
            assert_near(&out, &want, 4e-3, "table");
        }
    }
    let past = PostProcessSettings {
        lut_table: 3,
        ..Default::default()
    };
    let out = graded(&past, Tables::Two(16), &INPUTS);
    assert_near(&out, &INPUTS, 1e-6, "a table the texture does not hold");
}

/// Between two volumes the picture fades from one table to the other, and
/// between a table and none from the table to the colour itself.
#[test]
fn the_blend_fades_between_tables() {
    if crate::test_gpu::no_adapter("the_blend_fades_between_tables") {
        return;
    }
    for (from, to) in [(1, 2), (0, 1), (2, 0)] {
        let shown = |number: u32, c: [f32; 3]| match number {
            1 => through(negative, c),
            2 => through(rotated, c),
            _ => c,
        };
        let mut uniforms = PostProcessSettings::default().to_gpu();
        (uniforms.lut_from, uniforms.lut_to, uniforms.lut_mix) = (from, to, 0.25);
        let out = graded_gpu(uniforms, Tables::Two(16), &INPUTS);
        let want = INPUTS.map(|c| {
            let (a, b) = (shown(from, c), shown(to, c));
            // The two looks are mixed encoded, an even fade to the eye.
            std::array::from_fn(|i| decode(encode(a[i]) + (encode(b[i]) - encode(a[i])) * 0.25))
        });
        assert_near(&out, &want, 4e-3, "fade");
    }
}

/// The wheels grade first; the table is read with what they made.
#[test]
fn the_table_reads_the_wheels_grade() {
    if crate::test_gpu::no_adapter("the_table_reads_the_wheels_grade") {
        return;
    }
    let wheels = PostProcessSettings {
        gain_color: [0.5, 1.0, 0.8],
        ..Default::default()
    };
    let with_table = PostProcessSettings {
        lut_table: 1,
        ..wheels.clone()
    };
    let graded_by_wheels = graded(&wheels, Tables::Unpublished, &INPUTS);
    let out = graded(&with_table, Tables::Two(16), &INPUTS);
    let want: Vec<_> = graded_by_wheels
        .into_iter()
        .map(|c| through(negative, c))
        .collect();
    assert_near(&out, &want, 4e-3, "wheels, then table");
}
