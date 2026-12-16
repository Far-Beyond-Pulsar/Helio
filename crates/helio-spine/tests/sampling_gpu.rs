//! The frame's sampling masks as a reader sees them: the committed masks are
//! blue noise in space and time and are what the generator makes, and
//! `frame_sample1`/`frame_sample2` read them where the contract says (each
//! dimension at its toroidal offset) with values in (0, 1), the hash's GPU
//! functions equal to their CPU mirrors. The GPU tests run on a real device
//! and are skipped without one.

use helio_frame_api::sampling::{
    hash, hash2, hash3, hash4, texel, value, FRAMES, HASH_SNIPPET, SIZE, SNIPPET,
};
use helio_sampling_gen::{channel, spatial_low_band, temporal_low_band, Dims, SEED, VEC2_PASSES};
use helio_spine::sampling::{Masks, SCALAR_MASK, VECTOR_MASK};

/// The masks' low-band power against white noise's (1), at most: the
/// committed masks measure 0.0013 / 0.039 (scalar, space / time) and 0.044 /
/// 0.216 (vec2, each channel; `helio-sampling-gen` prints them), so these
/// bounds fail a mask that lost its structure, not one regenerated with
/// other settings of the same method.
const SCALAR_SPACE: f64 = 0.01;
const SCALAR_TIME: f64 = 0.1;
const VECTOR_SPACE: f64 = 0.1;
const VECTOR_TIME: f64 = 0.3;

fn bands(mask: &[u8], channels: usize) -> Vec<(f64, f64)> {
    (0..channels)
        .map(|c| {
            let values = channel(mask, channels, c);
            (
                spatial_low_band(&values, Dims::FRAME),
                temporal_low_band(&values, Dims::FRAME),
            )
        })
        .collect()
}

#[test]
fn the_committed_masks_are_blue_in_space_and_time() {
    let p = (SIZE * SIZE) as usize;
    for frame in SCALAR_MASK.chunks(p) {
        let mut counts = [0usize; 256];
        frame.iter().for_each(|&b| counts[usize::from(b)] += 1);
        assert!(
            counts.iter().all(|&c| c == p / 256),
            "a frame's levels are uniform"
        );
    }
    for frame in VECTOR_MASK.chunks(2 * p) {
        let mut cells = vec![false; p];
        for v in frame.chunks(2) {
            let cell = usize::from(v[1] / 2) * SIZE as usize + usize::from(v[0] / 2);
            assert!(!cells[cell], "a frame holds one point of each cell");
            cells[cell] = true;
        }
    }
    let (s, t) = bands(SCALAR_MASK, 1)[0];
    eprintln!("scalar: space {s:.4}, time {t:.4}");
    assert!(s <= SCALAR_SPACE && t <= SCALAR_TIME, "scalar {s} {t}");
    for (c, (s, t)) in bands(VECTOR_MASK, 2).into_iter().enumerate() {
        eprintln!("vec2 channel {c}: space {s:.4}, time {t:.4}");
        assert!(s <= VECTOR_SPACE && t <= VECTOR_TIME, "vec2 {c}: {s} {t}");
    }
}

/// The committed bytes are the generator's (minutes in a release build:
/// run by name, `--ignored`, after changing either).
#[test]
#[ignore = "regenerates both masks: minutes"]
fn the_committed_masks_are_the_generators() {
    assert!(helio_sampling_gen::scalar(Dims::FRAME, SEED) == SCALAR_MASK);
    assert!(helio_sampling_gen::vec2(Dims::FRAME, SEED, VEC2_PASSES) == VECTOR_MASK);
}

const KERNEL: &str = r#"//!use frame_hash
//!use frame_sampling
@group(0) @binding(0) var frame_sampling_scalar: texture_2d_array<u32>;
@group(0) @binding(1) var frame_sampling_vec2: texture_2d_array<u32>;
@group(0) @binding(2) var<storage, read_write> samples: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> hashes: array<vec4<u32>>;
@group(0) @binding(4) var<uniform> dimension: vec4<u32>;

// One invocation a pixel and frame: x, y over the masks' size, z the frame.
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = (id.z * 128u + id.y) * 128u + id.x;
    let d = dimension.x;
    samples[at] = vec4<f32>(frame_sample1(id.xy, id.z + dimension.y, d), frame_sample2(id.xy, id.z + dimension.y, d), 0.0);
    let x = at * 2654435761u + d;
    let h2 = frame_hash2(vec2<u32>(x, x ^ 0x9e3779b9u));
    let h3 = frame_hash3(vec3<u32>(x, x + 1u, x + 2u));
    let h4 = frame_hash4(vec4<u32>(x, x + 1u, x + 2u, x + 3u));
    hashes[at] = vec4<u32>(frame_hash(x), h2.x ^ h2.y, h3.x ^ h3.y ^ h3.z, h4.x ^ h4.y ^ h4.z ^ h4.w);
}
"#;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })
}

/// Every pixel of the masks over `FRAMES` frames from `first_frame`, at
/// `dimension`: the samples (scalar, vec2) and the hashes.
fn read(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    masks: &Masks,
    dimension: u32,
    first_frame: u32,
) -> (Vec<[f32; 4]>, Vec<[u32; 4]>) {
    let source = helio_core::shader::resolve_with(KERNEL, &[HASH_SNIPPET, SNIPPET]);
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
    let count = u64::from(SIZE * SIZE * FRAMES);
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: count * 16,
            usage,
            mapped_at_creation: false,
        })
    };
    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let readback = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
    let (samples, hashes) = (buffer(storage), buffer(storage));
    let (samples_read, hashes_read) = (buffer(readback), buffer(readback));
    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &uniform,
        0,
        bytemuck::cast_slice(&[dimension, first_frame, 0, 0]),
    );
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&masks.scalar),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&masks.vector),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: samples.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: hashes.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: uniform.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(SIZE / 8, SIZE / 8, FRAMES);
    }
    encoder.copy_buffer_to_buffer(&samples, 0, &samples_read, 0, count * 16);
    encoder.copy_buffer_to_buffer(&hashes, 0, &hashes_read, 0, count * 16);
    queue.submit([encoder.finish()]);
    samples_read
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    hashes_read
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let s = samples_read.slice(..).get_mapped_range().expect("mapped");
    let h = hashes_read.slice(..).get_mapped_range().expect("mapped");
    (
        bytemuck::cast_slice::<u8, [f32; 4]>(&s).to_vec(),
        bytemuck::cast_slice::<u8, [u32; 4]>(&h).to_vec(),
    )
}

#[test]
fn frame_samples_read_the_masks_at_each_dimensions_offset() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let masks = Masks::new(&device, &queue);
    let n = (SIZE * SIZE) as usize;
    // Dimensions 0 and 5 in the masks' first cycle of frames, dimension 3
    // in a later one (frames 640..703, the eleventh: other offsets).
    for (dimension, first_frame) in [(0u32, 0u32), (5, 0), (3, 640)] {
        let (samples, hashes) = read(&device, &queue, &masks, dimension, first_frame);
        let mut volume = [
            Vec::with_capacity(samples.len()),
            Vec::with_capacity(samples.len()),
            Vec::with_capacity(samples.len()),
        ];
        for (at, (s, h)) in samples.iter().zip(&hashes).enumerate() {
            let pixel = [
                (at % SIZE as usize) as u32,
                ((at / SIZE as usize) % SIZE as usize) as u32,
            ];
            let frame = first_frame + (at / n) as u32;
            let [x, y, z] = texel(pixel, frame, dimension);
            let t = ((z * SIZE + y) * SIZE + x) as usize;
            let expected = [
                value(SCALAR_MASK[t]),
                value(VECTOR_MASK[2 * t]),
                value(VECTOR_MASK[2 * t + 1]),
            ];
            assert_eq!(
                [s[0], s[1], s[2]],
                expected,
                "pixel {pixel:?} frame {frame} dimension {dimension}"
            );
            assert!(s[..3].iter().all(|v| *v > 0.0 && *v < 1.0));
            for (k, v) in volume.iter_mut().enumerate() {
                v.push(f64::from(s[k]));
            }
            let x = (at as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(dimension);
            let h2 = hash2([x, x ^ 0x9e37_79b9]);
            let h3 = hash3([x, x + 1, x + 2]);
            let h4 = hash4([x, x + 1, x + 2, x + 3]);
            assert_eq!(
                *h,
                [
                    hash(x),
                    h2[0] ^ h2[1],
                    h3[0] ^ h3[1] ^ h3[2],
                    h4[0] ^ h4[1] ^ h4[2] ^ h4[3]
                ],
                "the hash at {x}"
            );
        }
        // Read through its offsets, a dimension is still blue noise across
        // the screen and over a cycle's frames.
        if first_frame == 0 {
            let bounds = [
                (SCALAR_SPACE, SCALAR_TIME),
                (VECTOR_SPACE, VECTOR_TIME),
                (VECTOR_SPACE, VECTOR_TIME),
            ];
            for (values, (space, time)) in volume.iter().zip(bounds) {
                let (s, t) = (
                    spatial_low_band(values, Dims::FRAME),
                    temporal_low_band(values, Dims::FRAME),
                );
                assert!(s <= space && t <= time, "dimension {dimension}: {s} {t}");
            }
        }
    }
    // Two dimensions at one pixel and frame read apart.
    assert_ne!(texel([0, 0], 0, 0), texel([0, 0], 0, 5));
    assert_ne!(texel([0, 0], 0, 3), texel([0, 0], 640, 3));
}
