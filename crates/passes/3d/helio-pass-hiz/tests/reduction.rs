//! The pyramid's reduction on a GPU, against the definition: at every level,
//! texel `t` is the farthest (nearest) depth of all the pixels `p` with
//! `min(p >> level, size - 1) == t`, at odd sizes too.

use wgpu::util::DeviceExt;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    pollster::block_on(adapter.request_device(&Default::default())).ok()
}

fn texture(device: &wgpu::Device, w: u32, h: u32, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("reduction level"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, t: &wgpu::Texture) -> Vec<f32> {
    let (w, h) = (t.width(), t.height());
    let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("reduction readback"),
        size: u64::from(row * h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        t.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        t.size(),
    );
    queue.submit([encoder.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let bytes = buffer.slice(..).get_mapped_range().expect("mapped");
    (0..h)
        .flat_map(|y| {
            bytemuck::cast_slice::<u8, f32>(&bytes[(y * row) as usize..][..(w * 4) as usize])
                .to_vec()
        })
        .collect()
}

#[test]
fn every_pixel_is_under_a_texel_of_every_level() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no adapter");
        return;
    };
    let module = helio_core::shader::module(&device, "reduction", helio_pass_hiz::HIZ_REDUCE);
    let mut seed = 0x9e37_79b9u32;
    for (w, h) in [
        (16, 8),
        (13, 7),
        (1, 9),
        (27, 1),
        (45, 31),
        (1919 / 16, 1079 / 16),
        (3, 3),
    ] {
        let pixels: Vec<f32> = (0..w * h)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed >> 8) as f32 / (1u32 << 24) as f32
            })
            .collect();
        for (entry, pick) in [
            ("main_farthest", f32::min as fn(f32, f32) -> f32),
            ("main_nearest", f32::max),
        ] {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            let usage = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST;
            let mut source = texture(&device, w, h, usage);
            queue.write_texture(
                source.as_image_copy(),
                bytemuck::cast_slice(&pixels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: None,
                },
                source.size(),
            );
            let mut level = 0;
            while source.width() > 1 || source.height() > 1 {
                level += 1;
                let (dw, dh) = ((w >> level).max(1), (h >> level).max(1));
                let target = texture(&device, dw, dh, usage);
                let sizes = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("reduction sizes"),
                    contents: bytemuck::cast_slice(&[source.width(), source.height(), dw, dh]),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("reduction"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: sizes.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                &source.create_view(&Default::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(
                                &target.create_view(&Default::default()),
                            ),
                        },
                    ],
                });
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(dw.div_ceil(8), dh.div_ceil(8), 1);
                }
                queue.submit([encoder.finish()]);
                let mut want = vec![f32::NAN; (dw * dh) as usize];
                for y in 0..h {
                    for x in 0..w {
                        let t = ((y >> level).min(dh - 1) * dw + (x >> level).min(dw - 1)) as usize;
                        let d = pixels[(y * w + x) as usize];
                        want[t] = if want[t].is_nan() {
                            d
                        } else {
                            pick(want[t], d)
                        };
                    }
                }
                assert_eq!(
                    read(&device, &queue, &target),
                    want,
                    "{entry} {w}x{h} level {level}"
                );
                source = target;
            }
        }
    }
}

/// Level 0 is the depth texture bit for bit, whatever the backend makes of a depth bound as a
/// texture of floats.
#[test]
fn level_0_is_the_depth() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no adapter");
        return;
    };
    let (w, h) = (45, 31);
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = depth.create_view(&Default::default());
    // Another depth at every pixel, each a multiple of 2^-11.
    let draw = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("depth"),
        source: wgpu::ShaderSource::Wgsl(
            "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
            }
            @fragment fn fs(@builtin(position) at: vec4<f32>) -> @builtin(frag_depth) f32 {
                return f32(u32(at.y) * 45u + u32(at.x)) / 2048.0;
            }"
            .into(),
        ),
    });
    let draw = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("depth"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &draw,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth.format(),
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &draw,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        multiview_mask: None,
        cache: None,
    });
    let seed = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("main_depth"),
        layout: None,
        module: &helio_core::shader::module(&device, "reduction", helio_pass_hiz::HIZ_REDUCE),
        entry_point: Some("main_depth"),
        compilation_options: Default::default(),
        cache: None,
    });
    let level = texture(
        &device,
        w,
        h,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
    );
    let sizes = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("reduction sizes"),
        contents: bytemuck::cast_slice(&[w, h, w, h]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("reduction"),
        layout: &seed.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: sizes.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(
                    &level.create_view(&Default::default()),
                ),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("depth"),
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&draw);
        pass.draw(0..3, 0..1);
    }
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&seed);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }
    queue.submit([encoder.finish()]);
    let want: Vec<f32> = (0..w * h).map(|i| i as f32 / 2048.0).collect();
    assert_eq!(read(&device, &queue, &level), want);
}
