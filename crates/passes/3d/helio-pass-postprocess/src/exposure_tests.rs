use bytemuck::Zeroable;

use super::{exposure_groups, GpuPostProcessUniforms, PostProcessPass};

#[test]
#[ignore = "requires a GPU"]
fn exposure_reduction_matches_cpu_for_multiple_groups_and_partial_edges() {
    // `cs_exposure`'s bins: half an EV each from -16, 64 of them; the mean
    // log2 of the samples between the 10th and 90th percentiles.
    fn windowed_mean(logs: &[(f64, f64)]) -> f32 {
        let mut bins = [0.0f64; 64];
        for (l, weight) in logs {
            bins[(((l + 16.0) / 0.5).clamp(0.0, 63.0)) as usize] += weight;
        }
        let total: f64 = bins.iter().sum();
        let (low, high) = (total * 0.1, total * 0.9);
        let (mut below, mut weight, mut sum) = (0.0, 0.0, 0.0);
        for (b, n) in bins.iter().enumerate() {
            let inside = ((below + n).min(high) - below.max(low)).max(0.0);
            sum += inside * (-16.0 + (b as f64 + 0.5) * 0.5);
            weight += inside;
            below += n;
        }
        (sum / weight) as f32
    }
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .unwrap();
        let shader_source = PostProcessPass::build_shader_source(&[]);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Exposure reduction test shader"),
            source: wgpu::ShaderSource::Wgsl(
                helio_core::shader::resolve(&shader_source)
                    .into_owned()
                    .into(),
            ),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Exposure reduction test layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 15,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Exposure reduction test pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let sample = pipeline("cs_exposure");
        // Draws the ground: depth 0.5 inside the pass's scissor.
        let ground_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Exposure reduction test ground"),
            source: wgpu::ShaderSource::Wgsl(
                "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                    return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.5, 1.0);
                }"
                .into(),
            ),
        });
        let ground = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Exposure reduction test ground"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &ground_shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: None,
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let reduce = pipeline("cs_exposure_reduce");

        // The same picture metered as light, and as a scene colour that holds
        // an eighth, or four times, of the light.
        // All drawn, then the upper half sky that counts in part, in full and
        // not at all: brighter than the ground, black space in its left third.
        for (width, height, sky_weight, pre_exposure_ev) in [
            (1u32, 1u32, None, 0),
            (137, 83, None, 0),
            (384, 140, None, 0),
            (384, 140, None, -3),
            (384, 140, None, 2),
            (384, 140, Some(0.0f32), 0),
            (384, 140, Some(0.5), 0),
            (384, 140, Some(0.5), -3),
            (384, 140, Some(1.0), 0),
        ] {
            let camera =
                helio_core::GpuCameraUniforms::zeroed().with_pre_exposure_ev(pre_exposure_ev);
            let cameras = wgpu::util::DeviceExt::create_buffer_init(
                &device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("Exposure reduction test cameras"),
                    contents: bytemuck::cast_slice(&[camera; 2]),
                    usage: wgpu::BufferUsages::STORAGE,
                },
            );
            let horizon = if sky_weight.is_some() { height / 2 } else { 0 };
            let space = move |x: u32, y: u32| y < horizon && x < width / 3;
            let pixels: Vec<u8> = (0..height)
                .flat_map(|y| {
                    (0..width).flat_map(move |x| {
                        if space(x, y) {
                            return [0, 0, 0, 255];
                        }
                        if y < horizon {
                            return [250, 250, 250, 255];
                        }
                        [
                            ((x * 13 + y * 5) % 250 + 1) as u8,
                            ((x * 7 + y * 17) % 250 + 1) as u8,
                            ((x * 19 + y * 11) % 250 + 1) as u8,
                            255,
                        ]
                    })
                })
                .collect();
            let expected = {
                let mut logs = Vec::new();
                for y in (0..height).step_by(4) {
                    for x in (0..width).step_by(4) {
                        let i = ((y * width + x) * 4) as usize;
                        let rgb = [pixels[i] as f64, pixels[i + 1] as f64, pixels[i + 2] as f64];
                        let luminance =
                            (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255.0;
                        let weight = match sky_weight {
                            Some(_) if space(x, y) => 0.0,
                            Some(weight) if y < horizon => f64::from(weight),
                            _ => 1.0,
                        };
                        let light = luminance / f64::from(camera.pre_exposure());
                        logs.push((light.max(0.00001).log2(), weight));
                    }
                }
                windowed_mean(&logs)
            };
            // Geometry under the horizon (reversed Z: sky is depth 0).
            let depth = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Exposure reduction test depth"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let depth_view = depth.create_view(&Default::default());
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Exposure reduction test input"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            queue.write_texture(
                texture.as_image_copy(),
                &pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                texture.size(),
            );
            let (gx, gy) = exposure_groups(width, height);
            let partials = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Exposure reduction test partials"),
                size: u64::from(gx) * u64::from(gy) * 64 * 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let output = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Exposure reduction test output"),
                size: 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Exposure reduction test readback"),
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let settings = GpuPostProcessUniforms {
                exposure_sky_weight: sky_weight.unwrap_or(0.0),
                ..Default::default()
            };
            let uniforms = wgpu::util::DeviceExt::create_buffer_init(
                &device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("Exposure reduction test settings"),
                    contents: bytemuck::bytes_of(&settings),
                    usage: wgpu::BufferUsages::UNIFORM,
                },
            );
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Exposure reduction test bindings"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cameras.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            &texture.create_view(&Default::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: output.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: partials.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut drawn = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            drawn.set_pipeline(&ground);
            drawn.set_scissor_rect(0, horizon, width, height - horizon);
            drawn.draw(0..3, 0..1);
            drop(drawn);
            for (pipeline, x, y) in [(&sample, gx, gy), (&reduce, 1, 1)] {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(x, y, 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 4);
            queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            rx.recv().unwrap().unwrap();
            let bytes = readback.slice(..).get_mapped_range().unwrap();
            let actual = f32::from_le_bytes(bytes[..4].try_into().unwrap());
            assert!(
                (actual - expected).abs() < 0.0005,
                "{width}x{height}, sky {sky_weight:?}: {actual} vs {expected}"
            );
            drop(bytes);
            readback.unmap();
        }
    });
}

/// `cs_exposure_adapt` over a ramp of metered values, a frame at a time: the
/// adapted value follows `measured + (start - measured) * exp(-t / tau)`, with
/// the speed up or down, whatever the frame rate.
#[test]
fn eye_adaptation_follows_a_luminance_ramp_over_time() {
    if crate::test_gpu::no_adapter("eye adaptation") {
        return;
    }
    const UP: f32 = 0.5;
    const DOWN: f32 = 1.0;
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .unwrap();
        let source = PostProcessPass::build_shader_source(&[]);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Eye adaptation test shader"),
            source: wgpu::ShaderSource::Wgsl(
                helio_core::shader::resolve(&source).into_owned().into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_exposure_adapt"),
            layout: None,
            module: &shader,
            entry_point: Some("cs_exposure_adapt"),
            compilation_options: Default::default(),
            cache: None,
        });
        let settings = GpuPostProcessUniforms {
            exposure_speed_up: UP,
            exposure_speed_down: DOWN,
            ..Default::default()
        };
        let uniforms = wgpu::util::DeviceExt::create_buffer_init(
            &device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("Eye adaptation test settings"),
                contents: bytemuck::bytes_of(&settings),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );
        // [0] metered, [1] adapted, [2] frame seconds, [3] history is valid.
        let state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Eye adaptation test state"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Eye adaptation test readback"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Eye adaptation test bindings"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: state.as_entire_binding(),
                },
            ],
        });
        // One frame: what the CPU writes, then the pass. Returns the adapted value.
        let frame = |measured: f32, dt: f32, valid: bool| -> f32 {
            let valid = if valid { 1.0f32 } else { 0.0 };
            queue.write_buffer(&state, 0, bytemuck::bytes_of(&measured));
            queue.write_buffer(&state, 8, bytemuck::cast_slice(&[dt, valid]));
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bindings, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&state, 0, &readback, 0, 16);
            queue.submit([encoder.finish()]);
            readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let adapted =
                bytemuck::pod_read_unaligned(&readback.slice(..).get_mapped_range().unwrap()[4..8]);
            readback.unmap();
            adapted
        };
        let near = |got: f32, want: f32, what: &str| {
            assert!((got - want).abs() < 1e-3, "{what}: {got}, not {want}");
        };

        for fps in [30u32, 120] {
            let dt = 1.0 / fps as f32;
            // No history yet: the first frame takes the meter as it is.
            near(frame(-2.0, dt, false), -2.0, "first frame");
            // A jump to bright, then a second of it.
            for n in 1..=fps {
                let t = n as f32 * dt;
                near(
                    frame(4.0, dt, true),
                    4.0 - 6.0 * (-t / UP).exp(),
                    &format!("brightening at {fps} fps, {t} s"),
                );
            }
            // Back to dark from wherever it got to, which is slower.
            let start = 4.0 - 6.0 * (-1.0 / UP).exp();
            for n in 1..=fps {
                let t = n as f32 * dt;
                near(
                    frame(-4.0, dt, true),
                    -4.0 + (start + 4.0) * (-t / DOWN).exp(),
                    &format!("darkening at {fps} fps, {t} s"),
                );
            }
        }

        // A ramp that brightens steadily is followed from behind, by about its
        // rate times the speed once settled.
        let dt = 1.0 / 60.0;
        frame(-6.0, dt, false);
        let mut before = -6.0;
        let mut lag = 0.0;
        for n in 1..=300 {
            let measured = -6.0 + 2.0 * n as f32 * dt;
            let adapted = frame(measured, dt, true);
            assert!(adapted >= before, "frame {n}: {adapted} after {before}");
            assert!(
                adapted <= measured,
                "frame {n}: {adapted} ahead of {measured}"
            );
            before = adapted;
            lag = measured - adapted;
        }
        assert!((lag - 2.0 * UP).abs() < 0.05, "lag on the ramp: {lag}");

        // A long stall counts as one second.
        frame(0.0, dt, false);
        near(
            frame(3.0, 5.0, true),
            3.0 - 3.0 * (-1.0 / UP).exp(),
            "after a stall",
        );
        // History that is not a number starts over.
        queue.write_buffer(&state, 4, bytemuck::bytes_of(&f32::NAN));
        near(frame(1.5, dt, true), 1.5, "after a broken history");
    });
}
