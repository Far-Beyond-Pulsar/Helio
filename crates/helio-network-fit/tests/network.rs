//! A fitted network learns what it is shown, says how well it does on what it
//! was not, and is the same network in the file it ships as.

use helio_network_fit::{fit, Examples, Fit, Network, Output, Schedule};

/// A smooth function of three inputs, on `cases` cases of `rows` rows, its first output about
/// `size`.
fn examples(cases: u32, rows: u32, size: f32) -> Examples {
    let mut examples = Examples::default();
    for case in 0..cases {
        for row in 0..rows {
            let at = |salt: u32| {
                let mixed = (case * rows + row)
                    .wrapping_mul(0x9E37_79B9)
                    .rotate_left(salt * 7 + 3);
                (mixed.wrapping_mul(0x85EB_CA6B) >> 8) as f32 / (1u32 << 24) as f32
            };
            let x = [at(0), 100.0 + 40.0 * at(1), at(2) * 0.05];
            let y = (-3.0 * x[0]).exp() * (0.2 + (x[1] - 100.0) / 40.0) + 10.0 * x[2];
            examples.push(case, &x, &[size * y, 0.5 * x[0] + 0.1], 1.0);
        }
    }
    examples
}

fn quick(output: Output) -> Fit {
    // Light is a small number; what goes through a softplus is about 1.
    let size = if output == Output::Softplus {
        1.0
    } else {
        0.01
    };
    let schedule = Schedule {
        epochs: 240,
        batch: 64,
        starts: 2,
        ..Default::default()
    };
    fit(&examples(8, 400, size), &[8, 8], output, schedule, |case| {
        case >= 6
    })
}

#[test]
fn a_network_learns_what_it_is_shown_and_does_as_well_on_what_it_is_not() {
    for output in [Output::Linear, Output::Square, Output::Softplus] {
        let fit = quick(output);
        println!(
            "{output:?}: {:?} trained, {:?} held out",
            fit.trained, fit.held_out
        );
        assert!(
            fit.held_out.iter().all(|error| *error < 0.05),
            "{output:?}: {:?}",
            fit.held_out
        );
        assert_eq!(fit.network.numbers(), 3 * 8 + 8 + 8 * 8 + 8 + 8 * 2 + 2);
    }
}

/// Examples of a path traced truth are right only on average: some see no light
/// at all, others four times too much.
#[test]
fn noise_in_the_examples_averages_out() {
    let clean = examples(8, 1600, 0.01);
    let mut noisy = clean.clone();
    for (row, outputs) in noisy.outputs.chunks_mut(2).enumerate() {
        let lucky = (row as u32).wrapping_mul(0x9E37_79B9) >> 30 == 0;
        outputs[0] *= if lucky { 4.0 } else { 0.0 };
    }
    let schedule = Schedule {
        epochs: 60,
        batch: 256,
        starts: 2,
        ..Default::default()
    };
    let fit = fit(&noisy, &[8, 8], Output::Square, schedule, |case| case >= 6);
    let error = clean.error(&fit.network);
    println!("{error:?} of the light without the noise");
    assert!(error[0] < 0.1, "{error:?}");
}

#[test]
fn training_twice_gives_the_same_network() {
    assert_eq!(quick(Output::Square).network, quick(Output::Square).network);
}

#[test]
fn the_file_holds_the_network_and_is_a_valid_function() {
    for output in [Output::Linear, Output::Square, Output::Softplus] {
        let network = quick(output).network;
        let wgsl = network.wgsl(
            "fitted",
            "What it stands for,\nin two lines.",
            "Run it again.",
        );
        assert_eq!(Network::read(&wgsl).unwrap(), network);
        let module = naga::front::wgsl::parse_str(&wgsl)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&wgsl)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }
}

#[test]
fn a_file_cut_short_or_changed_is_refused() {
    let wgsl = quick(Output::Linear)
        .network
        .wgsl("fitted", "It.", "Again.");
    let shape = "// network: 3-8-8-2 linear";
    assert!(wgsl.contains(shape));
    for bad in [
        wgsl.replace(shape, "// network: 3-8-2 linear"),
        wgsl.replace(shape, "// network: 3-8-8-8-2 linear"),
        wgsl.replace(shape, "// network: 3-8-8-2 round"),
        wgsl.replace(shape, ""),
    ] {
        assert!(Network::read(&bad).is_err());
    }
}

/// A GPU gives what [`Network::evaluate`] gives. Skipped without one.
// A test's own shader, never reloaded; this crate does not depend on the core.
#[allow(clippy::disallowed_methods)]
#[test]
fn a_gpu_gives_what_the_cpu_gives() {
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    for output in [Output::Linear, Output::Square, Output::Softplus] {
        let network = quick(output).network;
        let rows: Vec<[f32; 4]> = (0..64)
            .map(|i| {
                let at = |k: u32| ((i * 7 + k * 13) % 29) as f32 / 29.0;
                [at(0), 100.0 + 40.0 * at(1), 0.05 * at(2), 0.0]
            })
            .collect();
        let wgsl = network.wgsl("fitted", "It.", "Again.")
            + "@group(0) @binding(0) var<storage, read_write> rows: array<vec4<f32>, 64>;
               @compute @workgroup_size(64)
               fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                   rows[id.x] = fitted(array<vec4<f32>, 1>(rows[id.x]));
               }";
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 64 * 16,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as U;
        let on_gpu = buffer(U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let read = buffer(U::MAP_READ | U::COPY_DST);
        queue.write_buffer(&on_gpu, 0, bytemuck::cast_slice(&rows));
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: on_gpu.as_entire_binding(),
            }],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&on_gpu, 0, &read, 0, 64 * 16);
        queue.submit([encoder.finish()]);
        read.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = read.slice(..).get_mapped_range().unwrap();
        let given: &[[f32; 4]] = bytemuck::cast_slice(&data);
        for (row, given) in rows.iter().zip(given) {
            let want = network.evaluate(&row[..3]);
            for (given, want) in given.iter().zip(&want) {
                assert!(
                    (given - want).abs() <= 1e-5 + 1e-3 * want.abs(),
                    "{output:?} of {row:?}: {given}, not {want}"
                );
            }
        }
    }
}
