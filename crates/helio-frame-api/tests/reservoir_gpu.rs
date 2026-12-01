//! The frame's combine (`frame_reservoir`) on a real device (skipped without
//! one), against what its design derives:
//!
//! - **Pairwise MIS weights partition unity**
//!   (`pairwise_weights_sum_to_one`): with a canonical domain and 0 to 4
//!   others of any worth, at any sample the receiver's target does not give
//!   0, the canonical's and the others' weights sum to 1 (f32 rounding),
//!   wherever some other domain's target there is 0; one other domain is the
//!   two-domain balance heuristic.
//! - **The combine is unbiased** (`a_combine_s_expectation_is_the_integral`):
//!   domains each drawing one sample of [0, 1] by a density of their own
//!   (their targets in the weights), combined at a receiver whose target is
//!   the integrand: the mean of `f(y) W` is the integrand's integral within
//!   five standard errors, for 1 to 5 domains of unequal worth.

use helio_frame_api::rays::stream::SNIPPET as STREAM;
use helio_frame_api::reservoir::SNIPPET;
use helio_frame_api::sampling::HASH_SNIPPET;

const THREADS: u32 = 64 * 256;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })
}

/// Runs `kernel` (with the frame's hash, stream and reservoir snippets) on
/// `THREADS` invocations and reads back its `floats` outputs.
fn dispatch(device: &wgpu::Device, queue: &wgpu::Queue, kernel: &str, floats: u64) -> Vec<f32> {
    let source = helio_core::shader::resolve_with(kernel, &[HASH_SNIPPET, STREAM, SNIPPET]);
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
    let size = floats * 4;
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
        pass.dispatch_workgroups(THREADS / 64, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().expect("mapped");
    bytemuck::cast_slice::<u8, f32>(&mapped).to_vec()
}

const WEIGHTS_KERNEL: &str = r#"//!use frame_hash
//!use frame_ray_stream
//!use frame_reservoir
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

fn h(x: u32) -> f32 {
    return frame_unit(frame_hash(x));
}

// x: the weights' sum less 1 (most off), y: the one-other case's weight less
// the balance heuristic's, z: cases with a zero target among the others.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let seed = id.x * 977u;
    let others = id.x % 5u;
    let k = f32(others);
    var m: array<f32, 5>;
    var p: array<f32, 5>;
    var total = 0.0;
    var zeros = 0.0;
    for (var j = 0u; j <= others; j++) {
        m[j] = 0.25 + 8.0 * h(seed + 2u * j);
        // Targets over five decades; an other's 0 one time in four.
        p[j] = pow(10.0, 5.0 * h(seed + 2u * j + 1u) - 2.5);
        if j > 0u && h(seed + 31u * j + 7u) < 0.25 { p[j] = 0.0; zeros += 1.0; }
        total += m[j];
    }
    var sum = select(0.0, 1.0, others == 0u);
    for (var i = 1u; i <= others; i++) {
        let share = reservoir_pair_share(m[0], m[i], k, total);
        sum += reservoir_pairwise(m[0] / k, p[0], m[i], p[i], share);
        sum += reservoir_pairwise(m[i], p[i], m[0] / k, p[0], share);
    }
    var balance = 0.0;
    if others == 1u {
        let share = reservoir_pair_share(m[0], m[1], 1.0, total);
        balance = reservoir_pairwise(m[1], p[1], m[0], p[0], share) - m[1] * p[1] / (m[1] * p[1] + m[0] * p[0]);
    }
    out[id.x] = vec4<f32>(sum - 1.0, balance, zeros, 0.0);
}
"#;

#[test]
fn pairwise_weights_sum_to_one() {
    let Some((device, queue)) = device() else {
        eprintln!("no adapter: skipped");
        return;
    };
    let v = dispatch(&device, &queue, WEIGHTS_KERNEL, u64::from(THREADS) * 4);
    let mut zero_cases = 0;
    for t in 0..THREADS as usize {
        let [off, balance, zeros, _] = [v[4 * t], v[4 * t + 1], v[4 * t + 2], v[4 * t + 3]];
        assert!(off.abs() < 4e-6, "thread {t}: the weights sum to 1 + {off}");
        assert!(
            balance.abs() < 1e-6,
            "thread {t}: one other is the balance heuristic ({balance})"
        );
        if zeros > 0.0 {
            zero_cases += 1;
        }
    }
    assert!(zero_cases > 1000, "{zero_cases}");
}

const EXPECTATION_KERNEL: &str = r#"//!use frame_hash
//!use frame_ray_stream
//!use frame_reservoir
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

fn h(x: u32) -> f32 {
    return frame_unit(frame_hash(x));
}

// Domain j's density on [0, 1]: (1 + a x) / (1 + a / 2).
fn slope(j: u32) -> f32 {
    var slopes = array<f32, 5>(0.5, 4.0, -0.8, 2.0, 9.0);
    return slopes[j];
}

fn density(j: u32, x: f32) -> f32 {
    let a = slope(j);
    return (1.0 + a * x) / (1.0 + 0.5 * a);
}

fn draw(j: u32, u: f32) -> f32 {
    let a = slope(j);
    return (-1.0 + sqrt(1.0 + 2.0 * a * u * (1.0 + 0.5 * a))) / a;
}

// The receiver's target and integrand: its integral over [0, 1] is 1 + 3/3.
fn integrand(x: f32) -> f32 {
    return 1.0 + 3.0 * x * x;
}

// Per thread, for 1 to 5 domains (z of the output's vec4 index): the sum and
// the sum of squares of the combined estimate over TRIALS.
const TRIALS: u32 = 64u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    for (var count = 1u; count <= 5u; count++) {
        var s = 0.0;
        var s2 = 0.0;
        for (var t = 0u; t < TRIALS; t++) {
            let seed = frame_hash(id.x * 7919u + t * 104729u + count * 1299709u);
            var x: array<f32, 5>;
            var m: array<f32, 5>;
            var total = 0.0;
            for (var j = 0u; j < count; j++) {
                x[j] = draw(j, h(seed + j));
                // Unequal worth: confidence weights need not be the samples.
                m[j] = 1.0 + f32(j) * 1.5;
                total += m[j];
            }
            let others = f32(count - 1u);
            var c = reservoir_combine();
            for (var j = 0u; j < count; j++) {
                // Domain j's MIS weight at its own sample, its targets the
                // densities (domain 0's the receiver's own).
                let pc = integrand(x[j]);
                var mis = select(0.0, 1.0, count == 1u);
                for (var i = 1u; i < count; i++) {
                    let share = reservoir_pair_share(m[0], m[i], others, total);
                    if j == 0u {
                        mis += reservoir_pairwise(m[0] / others, pc, m[i], density(i, x[j]), share);
                    } else if i == j {
                        mis = reservoir_pairwise(m[j], density(j, x[j]), m[0] / others, pc, share);
                    }
                }
                // W of a single sample: one over its density.
                c = reservoir_add(c, j, mis * pc / density(j, x[j]), pc, m[j], h(seed + 17u + j));
            }
            let e = integrand(x[c.chosen]) * reservoir_weight(c);
            s += e;
            s2 += e * e;
        }
        out[id.x * 5u + count - 1u] = vec4<f32>(s, s2, 0.0, 0.0);
    }
}
"#;

#[test]
fn a_combine_s_expectation_is_the_integral() {
    let Some((device, queue)) = device() else {
        eprintln!("no adapter: skipped");
        return;
    };
    let v = dispatch(
        &device,
        &queue,
        EXPECTATION_KERNEL,
        u64::from(THREADS) * 5 * 4,
    );
    let n = f64::from(THREADS) * 64.0;
    for count in 0..5usize {
        let (mut s, mut s2) = (0.0f64, 0.0f64);
        for t in 0..THREADS as usize {
            let i = 4 * (t * 5 + count);
            s += f64::from(v[i]);
            s2 += f64::from(v[i + 1]);
        }
        let mean = s / n;
        let se = ((s2 / n - mean * mean).max(0.0) / n).sqrt();
        assert!(
            (mean - 2.0).abs() <= 5.0 * se,
            "{} domains: mean {mean} (se {se}) against 2",
            count + 1
        );
    }
}
