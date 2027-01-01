use super::*;
use helio_frame_api::color::PreExposure;
use wgpu::util::DeviceExt;

#[test]
fn resolve_rejects_wrong_surface_and_writes_current_linear_depth() {
    run_depth_history_fixture(false);
}

#[test]
fn translated_origin_prepare_preserves_history_and_rejects_invalid_views() {
    run_depth_history_fixture(true);
}

/// `shown`, 1 for white, as the scene colour holds it.
fn scene_color(shown: f32) -> u16 {
    half::f16::from_f32(shown * (-PreExposure::HEADROOM_EV as f32).exp2()).to_bits()
}

fn run_depth_history_fixture(translated_origin: bool) {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let Ok(adapter) = instance.request_adapter(&Default::default()).await else {
            eprintln!("SKIP: no GPU adapter for TSR depth-history fixture");
            return;
        };
        let (device, queue) = adapter.request_device(&Default::default()).await.unwrap();
        let mut pass = TsrPass::new(&device, 64, 8);
        let extent = wgpu::Extent3d {
            width: 64,
            height: 8,
            depth_or_array_layers: 1,
        };
        let current = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let coverage_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test transparency coverage"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let coverage_view = coverage_texture.create_view(&Default::default());
        // Zero: no texel has a motion vector (w = 0).
        let motion_fallback_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("test no motion vectors"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let current_view = current.create_view(&Default::default());
        let depth_view = depth.create_view(&Default::default());
        let mut pixels = Vec::new();
        for _y in 0..8 {
            for x in 0..64 {
                let v = scene_color((60 + x * 2) as f32 / 255.0);
                pixels.extend_from_slice(&[v, v, v, 0x3c00]);
            }
        }
        queue.write_texture(
            current.as_image_copy(),
            bytemuck::cast_slice(&pixels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(512),
                rows_per_image: Some(8),
            },
            extent,
        );
        // 0.5 in history, while the current image is a gray ramp.
        // Neighborhood clamping still leaves an observable accepted history term.
        let history: Vec<u16> = (0..512)
            .flat_map(|_| [scene_color(0.5), scene_color(0.5), scene_color(0.5), SEEDED_WEIGHT])
            .collect();
        queue.write_texture(
            pass.histories[1].color.as_image_copy(),
            bytemuck::cast_slice(&history),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(512),
                rows_per_image: Some(8),
            },
            extent,
        );
        let mut camera = helio_core::GpuCameraUniforms::zeroed();
        let mut identity = [0.0; 16];
        for i in [0, 5, 10, 15] {
            identity[i] = 1.0;
        }
        camera.view = identity;
        camera.view_proj = identity;
        camera.view_proj[14] = 10.5;
        camera.inv_view_proj = identity;
        camera.inv_view_proj[14] = -10.5;
        camera.prev_view_proj = identity;
        camera.prev_view_proj[14] = 10.5;
        // The projection's z and w rows give view depth: 10.5 - raw depth,
        // as the inverse above and the identity view do.
        camera.proj = identity;
        camera.proj[14] = 10.5;
        let cameras = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[camera, camera]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        // The fixture never executes, so the resolve always writes
        // histories[0] and reads histories[1].
        let create_bind = |pass: &TsrPass, reprojection: &wgpu::Buffer| {
            make_resolve_bg(
                &device,
                &pass.bgl,
                &pass.histories[1],
                &pass.histories[0],
                &current_view,
                &depth_view,
                &coverage_view,
                &motion_fallback_view,
                &pass.nearest,
                &pass.linear_sampler,
                &cameras,
                &pass.uniform_buf,
                reprojection,
            )
        };
        // The frame's reprojection: fixed in the plain fixture; published by
        // the spine's history pass, prepared with TSR, in the translated one.
        let fixed = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(
                &helio_frame_api::history::HistoryReprojection::new(
                    camera.view_proj,
                    [0.0; 3],
                    camera.prev_view_proj,
                    identity,
                )
                .with_previous(true, 1),
            ),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mut reprojection_pass = helio_pass_history::HistoryReprojectionPass::standalone();
        let mut bind = create_bind(&pass, &fixed);
        let probe = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                r#"
            @group(0) @binding(0) var color: texture_2d<f32>;
            @group(0) @binding(1) var depth: texture_2d<f32>;
            @group(0) @binding(3) var state: texture_2d<f32>;
            @group(0) @binding(2) var<storage,read_write> result: array<vec4<f32>,2>;
            @compute @workgroup_size(1) fn read_pixel() {
                let coverage=textureLoad(state,vec2<i32>(32,4),0).z;
                result[0]=vec4<f32>(textureLoad(color,vec2<i32>(32,4),0).rgb,coverage);
                result[1]=vec4<f32>(textureLoad(depth,vec2<i32>(32,4),0).r);
            }
        "#
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &probe,
            entry_point: Some("read_pixel"),
            compilation_options: Default::default(),
            cache: None,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let create_probe_bind = |pass: &TsrPass| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&pass.histories[0].color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            &pass.histories[0].depth_coarse_view,
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: output.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&pass.histories[0].noise_view),
                    },
                ],
            })
        };
        let mut probe_bind = create_probe_bind(&pass);
        let mut results = Vec::new();
        let cases = if translated_origin {
            vec![
                (10.0f32, 0u32, 0.0, 1.0 / 60.0, 0u8, 0u16), // valid translated history
                (2.0, 0, 0.0, 1.0 / 60.0, 0, 0),             // wrong surface
                (10.0, 1, 0.0, 1.0 / 60.0, 0, 0),            // explicit camera cut
                (10.0, 0, 1.0, 1.0 / 60.0, 0, 0),            // full reactivity
                (10.0, 2, 0.0, 1.0 / 60.0, 255, 0),          // arriving glass
                (10.0, 2, 0.0, 1.0 / 60.0, 0, 0x3c00),       // departing glass
                (10.0, 0, 0.0, 1.0 / 60.0, 0, 0),            // reverse origin translation
                (2.0, 0, 0.0, 1.0 / 60.0, 0, 0),
                (10.0, 1, 0.0, 1.0 / 60.0, 0, 0),
                // Changed active views must reset even with matching geometry.
                (10.0, 0, 0.0, 1.0 / 60.0, 0, 0), // changed active view ID
                (10.0, 0, 0.0, 1.0 / 60.0, 0, 0), // rotated positive-pole origin, nonzero local eye
                (2.0, 0, 0.0, 1.0 / 60.0, 0, 0),
                (10.0, 1, 0.0, 1.0 / 60.0, 0, 0),
                (12.5, 0, 0.0, 1.0 / 60.0, 0, 0), // third upload after two successive shifts
                (2.0, 0, 0.0, 1.0 / 60.0, 0, 0),
                (12.5, 1, 0.0, 1.0 / 60.0, 0, 0),
                (10.0, 0, 0.0, 1.0 / 60.0, 0, 0), // rotated negative-pole origin
                (2.0, 0, 0.0, 1.0 / 60.0, 0, 0),
                (10.0, 1, 0.0, 1.0 / 60.0, 0, 0),
                (12.5, 0, 0.0, 1.0 / 60.0, 0, 0), // resize invalidates matched history
            ]
        } else {
            vec![
                (10.0f32, 0u32, 0.0, 1.0 / 60.0, 0u8, 0u16),
                (2.0, 0, 0.0, 1.0 / 60.0, 0, 0),
                (10.0, 1, 0.0, 1.0 / 60.0, 0, 0),
                (10.0, 0, 1.0, 1.0 / 120.0, 0, 0),
                (10.0, 0, 1.0, 1.0 / 60.0, 0, 0),
                (10.0, 0, 1.0, 1.0 / 15.0, 0, 0),
                (10.0, 0, 1.0, 0.5, 0, 0),
                (10.0, 2, 0.0, 1.0 / 60.0, 0, 0), // opaque pixels unchanged
                (10.0, 2, 0.0, 1.0 / 60.0, 255, 0), // arriving glass
                (10.0, 2, 0.0, 1.0 / 60.0, 0, 0x3c00), // departing glass
                (10.0, 2, 0.0, 1.0 / 60.0, 128, 0), // partial coverage
                (10.0, 3, 0.0, 1.0 / 60.0, 128, 0), // reset still stores coverage
                (10.0, 0, 0.0, 1.0 / 60.0, 255, 0x3c00), // disabled ignores coverage
                (10.0, 2, 0.0, 1.0 / 60.0, 0, 0), // history that is too bright
                (10.0, 2, 0.0, 1.0 / 60.0, 128, 0), // the same under partial coverage
            ]
        };
        let too_bright = 13..;
        for (case, (stored_depth, flags, reactivity, time_delta, coverage, previous_coverage)) in
            cases.into_iter().enumerate()
        {
            queue.write_texture(
                coverage_texture.as_image_copy(),
                &vec![coverage; 512],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(64),
                    rows_per_image: Some(8),
                },
                extent,
            );
            let history: Vec<u16> = (0..512)
                .flat_map(|_| {
                    let shown = if too_bright.contains(&case) {
                        scene_color(2.0)
                    } else {
                        scene_color(0.5)
                    };
                    [shown, shown, shown, SEEDED_WEIGHT]
                })
                .collect();
            queue.write_texture(
                pass.histories[1].color.as_image_copy(),
                bytemuck::cast_slice(&history),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(512),
                    rows_per_image: Some(8),
                },
                extent,
            );
            seed_history(&queue, &pass, stored_depth, previous_coverage);
            let uniform = TsrUniform {
                jitter_offset: [0.0; 2],
                reactivity,
                flags,
                previous_jitter_uv: [0.0; 2],
                history_frames: 64.0,
                moving_history_frames: 2.0,
                filter_sigma: 0.4,
                sharpening: 1.0,
                frame: 0,
                history_scale: 1.0,
                input_size: [64, 8],
                previous_input_size: [64, 8],
            };
            queue.write_buffer(&pass.uniform_buf, 0, bytemuck::bytes_of(&uniform));
            let mut raster_depth = 0.5;
            if translated_origin {
                // Physical orthographic scene: camera starts at world origin,
                // looking down -Z at a plane 10m away. The next camera follows
                // an origin shift by 2.5m along Z, so CURRENT depth is12.5m,
                // while the same surface's PREVIOUS depth remains10m.
                // XY translation produces2 display pixels of real reprojection
                // (UV.03125, above the large-motion threshold) without changing
                // the uniform history colour used to observe acceptance.
                let reverse = (6..=8).contains(&case);
                let delta: [f64; 3] = if reverse {
                    [-0.0625, 0.0, -2.5]
                } else {
                    [0.0625, 0.0, 2.5]
                };
                let sign = if (16..=18).contains(&case) { -1.0 } else { 1.0 };
                let origin: [f64; 3] = [0.25, sign * 6_371_000.125, 0.375];
                let world_delta = if case >= 10 {
                    [delta[0], sign * delta[2], -sign * delta[1]]
                } else {
                    delta
                };
                let current_origin: [f64; 3] =
                    std::array::from_fn(|axis| origin[axis] + world_delta[axis]);
                let mut previous = camera;
                previous.view = identity;
                previous.proj = identity;
                previous.proj[10] = -0.01;
                previous.view_proj = previous.proj;
                previous.inv_view_proj = identity;
                previous.inv_view_proj[10] = -100.0;
                previous.prev_view_proj = previous.proj;
                if case >= 10 {
                    // Looking towards the centre from either pole: worldY
                    // maps to signed viewZ. A nonzero local eye tests translation
                    // in addition to the orientation of the origin correction.
                    let q = sign as f32;
                    let eye = [0.375, -0.5, 0.625];
                    previous.view = [
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        q,
                        0.0,
                        0.0,
                        -q,
                        0.0,
                        0.0,
                        -eye[0],
                        q * eye[2],
                        -q * eye[1],
                        1.0,
                    ];
                    previous.view_proj = [
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        -0.01 * q,
                        0.0,
                        0.0,
                        -q,
                        0.0,
                        0.0,
                        -eye[0],
                        q * eye[2],
                        0.01 * q * eye[1],
                        1.0,
                    ];
                    previous.inv_view_proj = [
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        -q,
                        0.0,
                        0.0,
                        -100.0 * q,
                        0.0,
                        0.0,
                        eye[0],
                        eye[1],
                        eye[2],
                        1.0,
                    ];
                    previous.prev_view_proj = previous.view_proj;
                    previous.position_near[..3].copy_from_slice(&eye);
                }
                previous.jitter_frame = [0.0; 4];
                pass.control().set_reactivity(reactivity);
                // A frame whose transparency wrote the reactive mask.
                let mut ports = helio_core::StandalonePorts::new(pass.ports());
                if flags & 2 != 0 {
                    ports = ports.with_view("transparency_reactivity", &coverage_view);
                }
                let history_ports = helio_core::StandalonePorts::new(reprojection_pass.ports());
                ({
                    let prepare = PrepareContext {
                        device: &device,
                        queue: &queue,
                        camera: &cameras,
                        camera_data: &previous,
                        camera_generation: 0,
                        scene_signature: 0,
                        ports: history_ports.read(),
                        resize: false,
                        width: 64,
                        height: 8,
                        display: [8, 8],
                        frame_num: 0,
                        delta_time: time_delta,
                        time: 0.0,
                        time_delta: 0.0,
                        world_origin: origin.into(),
                        owns_device: true,
                        uploads: None,
                    };
                    reprojection_pass.prepare(&prepare).unwrap();
                    pass.prepare(&PrepareContext {
                        ports: ports.read(),
                        ..prepare
                    })
                })
                .unwrap();
                let mut current = previous;
                current.prev_view_proj[12] += delta[0] as f32;
                current.prev_view_proj[13] += delta[1] as f32;
                current.prev_view_proj[14] += -0.01 * delta[2] as f32;
                if case == 9 {
                    current.jitter_frame[3] = f32::from_bits(1);
                }
                // A cut reaches the pass as the host's reset or as the
                // camera's cut count.
                if flags & 1 != 0 {
                    if translated_origin {
                        current = current.with_cut_count(1);
                    } else {
                        pass.control().reset_history();
                    }
                }
                let next_origin: glam::DVec3 = current_origin.into();
                ({
                    let prepare = PrepareContext {
                        device: &device,
                        queue: &queue,
                        camera: &cameras,
                        camera_data: &current,
                        camera_generation: 1,
                        scene_signature: 0,
                        ports: history_ports.read(),
                        resize: false,
                        width: 64,
                        height: 8,
                        display: [8, 8],
                        frame_num: 1,
                        delta_time: time_delta,
                        time: 0.0,
                        time_delta: 0.0,
                        world_origin: next_origin,
                        owns_device: true,
                        uploads: None,
                    };
                    reprojection_pass.prepare(&prepare).unwrap();
                    pass.prepare(&PrepareContext {
                        ports: ports.read(),
                        ..prepare
                    })
                })
                .unwrap();
                let successive = (13..=15).contains(&case);
                if successive {
                    // History now belongs to the middle camera, independently
                    // supplied at12.5m. Reapplying both earlier origin shifts
                    // would incorrectly expect10m and reject this third frame.
                    let final_origin: [f64; 3] =
                        std::array::from_fn(|axis| origin[axis] + 2.0 * world_delta[axis]);
                    if flags & 1 != 0 {
                        current = current.with_cut_count(2);
                    }
                    ({
                        let prepare = PrepareContext {
                            device: &device,
                            queue: &queue,
                            camera: &cameras,
                            camera_data: &current,
                            camera_generation: 2,
                            scene_signature: 0,
                            ports: history_ports.read(),
                            resize: false,
                            width: 64,
                            height: 8,
                            display: [8, 8],
                            frame_num: 2,
                            delta_time: time_delta,
                            time: 0.0,
                            time_delta: 0.0,
                            world_origin: final_origin.into(),
                            owns_device: true,
                            uploads: None,
                        };
                        reprojection_pass.prepare(&prepare).unwrap();
                        pass.prepare(&PrepareContext {
                            ports: ports.read(),
                            ..prepare
                        })
                    })
                    .unwrap();
                }
                if case == 19 {
                    // Away and back: another output size starts a new history.
                    pass.on_resize(&device, helio_core::RenderSize::uniform(64, 16));
                    pass.on_resize(&device, helio_core::RenderSize::uniform(64, 8));
                    probe_bind = create_probe_bind(&pass);
                    // Seed the replacement texture with otherwise valid history.
                    // This distinguishes reset from incidental cleared-depth rejection.
                    queue.write_texture(
                        pass.histories[1].color.as_image_copy(),
                        bytemuck::cast_slice(&history),
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(512),
                            rows_per_image: Some(8),
                        },
                        extent,
                    );
                    seed_history(&queue, &pass, stored_depth, previous_coverage);
                    ({
                        let prepare = PrepareContext {
                            device: &device,
                            queue: &queue,
                            camera: &cameras,
                            camera_data: &current,
                            camera_generation: 2,
                            scene_signature: 0,
                            ports: history_ports.read(),
                            resize: true,
                            width: 64,
                            height: 8,
                            display: [8, 8],
                            frame_num: 2,
                            delta_time: time_delta,
                            time: 0.0,
                            time_delta: 0.0,
                            world_origin: next_origin,
                            owns_device: true,
                            uploads: None,
                        };
                        reprojection_pass.prepare(&prepare).unwrap();
                        pass.prepare(&PrepareContext {
                            ports: ports.read(),
                            ..prepare
                        })
                    })
                    .unwrap();
                    // The stored colour is rounded by a draw from the frame
                    // number. Draw as the reset it is compared with (frame 1)
                    // did, or the two differ by that rounding alone.
                    queue.write_buffer(
                        &pass.uniform_buf,
                        std::mem::offset_of!(TsrUniform, frame) as u64,
                        bytemuck::bytes_of(&1u32),
                    );
                }
                queue.write_buffer(&cameras, 0, bytemuck::cast_slice(&[current, current]));
                bind = create_bind(&pass, &reprojection_pass.buffer().unwrap());
                raster_depth =
                    (10.0 + delta[2] as f32 * if successive { 2.0 } else { 1.0 }) / 100.0;
            }
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(raster_depth),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            }
            dispatch_resolve(
                &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
                &pass.pipeline,
                &bind,
                64,
                8,
            );
            {
                let mut compute = encoder.begin_compute_pass(&Default::default());
                compute.set_pipeline(&pipeline);
                compute.set_bind_group(0, &probe_bind, &[]);
                compute.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &read, 0, 32);
            queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..)
                .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            rx.recv().unwrap().unwrap();
            let data = read.slice(..).get_mapped_range().unwrap();
            let mut result = bytemuck::cast_slice::<u8, f32>(&data).to_vec();
            for shown in &mut result[..3] {
                *shown *= (PreExposure::HEADROOM_EV as f32).exp2();
            }
            results.push(result);
            drop(data);
            read.unmap();
        }
        if translated_origin {
            for index in [1, 3, 4, 5, 9, 11, 12, 17, 18, 19] {
                assert_eq!(
                    &results[index][..3],
                    &results[2][..3],
                    "wrong depth/cut/coverage/view-mode change must reject history: case{index}"
                );
            }
            assert_eq!(
                &results[7][..3],
                &results[8][..3],
                "reverse-motion wrong depth must reject history"
            );
            for (accepted, reset) in [(0, 2), (6, 8), (10, 12), (13, 15), (16, 18)] {
                assert!((results[accepted][0]-results[reset][0]).abs()>0.0001,
                    "actual prepare discarded a correct translated-origin history sample: case{accepted}, {results:?}");
            }
            assert_eq!(
                &results[14][..3],
                &results[15][..3],
                "successive-shift wrong history depth must reject"
            );
            for (index, result) in results.iter().enumerate() {
                let current_depth = if (6..=8).contains(&index) {
                    7.5
                } else if (13..=15).contains(&index) {
                    15.0
                } else {
                    12.5
                };
                assert!((result[4]-current_depth).abs()<0.00001,
                    "origin translation changed actual current view depth at case{index}:{result:?}");
            }
            eprintln!("TSR translated-origin actual prepare: both motion directions and rotated pole origins retain correct10m history; successive shifts retain12.5m history; wrong depth, cuts, coverage, view switches and resize reject");
        } else {
            assert_eq!(
                results[1], results[2],
                "wrong-surface history must match a reset"
            );
            assert!(
                (results[0][0] - results[2][0]).abs() > 0.0001,
                "matching history must accumulate: {results:?}"
            );
            for result in &results[3..7] {
                assert_eq!(
                    result, &results[2],
                    "full reactivity must discard history at every frame rate"
                );
            }
            assert_eq!(
                &results[7][..3],
                &results[0][..3],
                "opaque RGB must be unchanged"
            );
            assert_eq!(results[12], results[0], "disabled coverage must be ignored");
            for i in [8, 9, 11] {
                assert_eq!(
                    &results[i][..3],
                    &results[2][..3],
                    "local full reactivity/reset must discard history"
                );
            }
            assert_eq!(results[8][3], 1.0);
            assert_eq!(results[9][3], 0.0, "departed coverage must not persist");
            assert_eq!(results[7][3], 0.0);
            for i in [10, 11] {
                assert!((results[i][3] - 128.0 / 255.0).abs() < 0.001);
            }
            assert!(
                (results[10][0] - results[7][0]).abs() < 0.0001,
                "partial coverage must keep history that agrees with the input"
            );
            let left = |i: usize| (results[i][0] - results[2][0]) / (2.0 - results[2][0]);
            assert!(
                left(14) < 0.9 * left(13),
                "partial coverage must reduce history that doesn't: {} of {}",
                left(14),
                left(13)
            );
            for result in results {
                assert!(
                    (result[4] - 10.0).abs() < 0.00001,
                    "stored depth: {result:?}"
                );
            }
        }
    });
}

/// The weight (8, as a half float) of the seeded history's colour.
const SEEDED_WEIGHT: u16 = 0x4800;

/// History of a settled pixel at `depth` (both view depths), as resolves of
/// the fixture's gray ramp (luma (60 + 2x) / 255) over a 0.5 history would
/// have left it: weight 8, no lock, change detectors at rest on this input.
/// With no weight history would contribute nothing whatever its depth; with
/// unsettled detectors any pixel would read as changed.
fn seed_history(queue: &wgpu::Queue, pass: &TsrPass, depth: f32, coverage: u16) {
    let half = |v: f32| half::f16::from_f32(v).to_bits();
    let tonemapped = |l: f32| l / (1.0 + l);
    let (mut state, mut noise, mut depth_coarse) = (Vec::new(), Vec::new(), Vec::new());
    for _y in 0..8 {
        for x in 0..64 {
            let luma = (60 + 2 * x) as f32 / 255.0;
            let residual = tonemapped(luma) - tonemapped(0.5);
            state.extend([half(8.0), 0, half(residual), half(0.02)]);
            noise.extend([half(0.05), half(0.1), coverage, half(luma.ln())]);
            depth_coarse.extend([half(depth), half(depth), half(luma.ln()), half(luma.ln())]);
        }
    }
    let extent = wgpu::Extent3d {
        width: 64,
        height: 8,
        depth_or_array_layers: 1,
    };
    let layout = wgpu::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(64 * 8),
        rows_per_image: Some(8),
    };
    let history = &pass.histories[1];
    queue.write_texture(
        history.state.as_image_copy(),
        bytemuck::cast_slice(&state),
        layout,
        extent,
    );
    queue.write_texture(
        history.noise.as_image_copy(),
        bytemuck::cast_slice(&noise),
        layout,
        extent,
    );
    queue.write_texture(
        history.depth_coarse.as_image_copy(),
        bytemuck::cast_slice(&depth_coarse),
        layout,
        extent,
    );
}
