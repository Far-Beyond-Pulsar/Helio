//! A G-buffer drawer's motion (`gbuffer_motion`) against the projection worked
//! out here, for points last frame's camera saw, saw off its target, and did
//! not see because they were beside or behind it. Runs on a real device;
//! skipped without one.

use helio_frame_api::gbuffer::MOTION_SNIPPET;
use wgpu::util::DeviceExt;

const SCREEN: [f32; 2] = [1920.0, 1080.0];
/// Where this frame draws every point.
const PIXEL: [f32; 2] = [100.5, 700.5];

/// The depth this frame draws every point at.
const DEPTH: f32 = 0.01;
/// The depth terms of a perspective with its near plane at 0.1 m: `DEPTH` is
/// 10 m away.
const PERSPECTIVE: &str = "mat4x4<f32>(vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, -1.0), vec4<f32>(0.0, 0.0, 0.1, 0.0))";
/// Those of an orthographic view from 1 m (depth 1) to 101 m (depth 0):
/// `DEPTH` is 100 m away.
const ORTHOGRAPHIC: &str = "mat4x4<f32>(vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0), vec4<f32>(0.0, 0.0, 0.01, 0.0), vec4<f32>(0.0, 0.0, 1.01, 1.0))";

const KERNEL: &str = r#"//!use helio_prelude
//!use frame_motion
@group(0) @binding(0) var<storage, read_write> points: array<vec4<f32>>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    points[id.x] = gbuffer_motion(PROJ, vec2<f32>(100.5, 700.5), DEPTH, points[id.x], vec2<f32>(1920.0, 1080.0), 1u);
}
"#;

/// The motion written of a point that moves by itself, for each previous clip
/// position by `proj`.
fn motions(proj: &str, clips: &[[f32; 4]]) -> Option<Vec<[f32; 4]>> {
    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })?;
    let source = KERNEL
        .replace("PROJ", proj)
        .replace("DEPTH", &DEPTH.to_string());
    let source = helio_core::shader::resolve_with(&source, &[MOTION_SNIPPET]);
    #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into_owned().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = std::mem::size_of_val(clips) as u64;
    let points = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(clips),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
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
            resource: points.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(clips.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&points, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().expect("mapped");
    let motion: Vec<[f32; 4]> = bytemuck::cast_slice(&mapped).to_vec();
    // Written, and moving by itself.
    assert!(motion.iter().all(|m| m[3] == 3.0), "{motion:?}");
    Some(motion)
}

/// Last frame's pixel of each previous clip position, from the motion written.
fn previous_pixels(clips: &[[f32; 4]]) -> Option<Vec<[f32; 2]>> {
    let motion = motions(PERSPECTIVE, clips)?;
    Some(
        motion
            .iter()
            .map(|m| [PIXEL[0] - m[0], PIXEL[1] - m[1]])
            .collect(),
    )
}

/// What the view depth grew by, less this frame's, is last frame's, whichever
/// way the camera projects and on either side of it.
#[test]
fn a_point_s_previous_view_depth_is_in_its_motion() {
    // (projection, this frame's view depth, (previous clip, its view depth))
    let cases = [
        (
            PERSPECTIVE,
            10.0,
            vec![
                ([0.0, 0.0, 0.1, 10.0], 10.0),
                ([1.5, -0.6, 0.1, 2.0], 2.0),
                ([0.0, 0.0, 0.1, 5000.0], 5000.0),
                ([0.5, 0.25, 0.1, -1.0], -1.0),
            ],
        ),
        (
            ORTHOGRAPHIC,
            100.0,
            vec![
                ([0.0, 0.0, 0.01, 1.0], 100.0),
                ([0.3, 0.2, 0.5, 1.0], 51.0),
                ([0.3, 0.2, 1.0, 1.0], 1.0),
            ],
        ),
    ];
    for (proj, now, points) in cases {
        let clips: Vec<_> = points.iter().map(|p| p.0).collect();
        let Some(motion) = motions(proj, &clips) else {
            eprintln!("no GPU: skipped");
            return;
        };
        for ((clip, before), m) in points.iter().zip(&motion) {
            assert!(
                (now - m[2] - before).abs() <= 1e-3 * (1.0 + before.abs()),
                "{clip:?}: {} m, not {before}",
                now - m[2]
            );
        }
    }
}

#[test]
fn a_point_behind_the_previous_camera_comes_from_off_the_target() {
    // In front, on the target.
    let seen = [
        [0.0, 0.0, 0.5, 1.0],
        [1.5, -0.6, 0.1, 2.0],
        [-9.0, 9.0, 0.1, 10.0],
        // Off the target, by less than the reach.
        [3.0, 0.5, 0.1, 1.0],
    ];
    // (clip, the side it left by: the sign of its pixel from the middle)
    let unseen = [
        // Mirrored, these four would land on the target.
        ([0.5, 0.25, 0.1, -1.0], [1.0, -1.0]),
        ([-0.5, 0.25, 0.1, -1.0], [-1.0, -1.0]),
        ([0.5, -0.25, 0.1, -2.0], [1.0, 1.0]),
        ([1e-6, 0.0, 0.1, -5.0], [1.0, 0.0]),
        // On the camera's plane.
        ([0.5, 0.25, 0.1, 0.0], [1.0, -1.0]),
        // At the camera itself.
        ([0.0, 0.0, 0.0, 0.0], [1.0, -1.0]),
        ([0.0, 0.0, 0.0, -1.0], [1.0, -1.0]),
        // Barely in front.
        ([-3.0, 1.0, 0.1, 1e-20], [-1.0, -1.0]),
    ];
    let clips: Vec<_> = seen.into_iter().chain(unseen.map(|u| u.0)).collect();
    let Some(pixels) = previous_pixels(&clips) else {
        eprintln!("no GPU: skipped");
        return;
    };
    for (clip, pixel) in seen.iter().zip(&pixels) {
        let want = [
            (clip[0] / clip[3] * 0.5 + 0.5) * SCREEN[0],
            (0.5 - clip[1] / clip[3] * 0.5) * SCREEN[1],
        ];
        for k in 0..2 {
            assert!(
                (pixel[k] - want[k]).abs() < 0.01,
                "{clip:?}: {pixel:?}, not {want:?}"
            );
        }
    }
    for ((clip, side), pixel) in unseen.iter().zip(&pixels[seen.len()..]) {
        let from_middle = [
            pixel[0] / SCREEN[0] * 2.0 - 1.0,
            pixel[1] / SCREEN[1] * 2.0 - 1.0,
        ];
        assert!(
            from_middle.iter().any(|v| v.abs() > 1.5) && from_middle.iter().all(|v| v.abs() < 5.0),
            "{clip:?} came from {pixel:?}"
        );
        for k in 0..2 {
            assert!(
                side[k] == 0.0 || from_middle[k] * side[k] > 0.0,
                "{clip:?} left by the other side: {pixel:?}"
            );
        }
    }
}
