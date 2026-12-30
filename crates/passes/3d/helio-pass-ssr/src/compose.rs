//! Add current-frame SSR to an existing linear HDR lighting target.
use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Texture};
use helio_core::{gpu_cache::GpuCache, PassContext, PortReads, RenderPass, Result};
use helio_frame_api::{color, gbuffer, lighting};

/// What composition reads, the indirect-specular layers it adds and the lit
/// colour it adds them to.
#[derive(Clone, Copy)]
pub struct SsrCompositePorts {
    normal: Port<Texture>,
    orm: Port<Texture>,
    specular: Port<Texture>,
    depth: Port<Texture>,
    layers: Port<Texture>,
    color: Port<Texture>,
}

impl Ports for SsrCompositePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            normal: io.read("gbuffer_normal", gbuffer::NORMAL),
            orm: io.read("gbuffer_orm", gbuffer::ORM),
            specular: io.read("gbuffer_specular", gbuffer::SPECULAR),
            depth: io.read("depth", gbuffer::DEPTH),
            layers: io.list("specular_layers", lighting::INDIRECT_SPECULAR_LAYERS),
            color: io.draw("lit", color::SCENE_COLOR),
        }
    }
}

pub struct SsrCompositePass {
    decls: Vec<PortDecl>,
    io: SsrCompositePorts,
    pipeline: wgpu::RenderPipeline,
    camera: wgpu::BindGroup,
    layout: wgpu::BindGroupLayout,
    groups: GpuCache,
}
impl SsrCompositePass {
    /// Adds the frame's indirect-specular layers (as a trace writes them) to
    /// the lit colour.
    pub fn new(device: &wgpu::Device, camera: &wgpu::Buffer, format: wgpu::TextureFormat) -> Self {
        let (decls, io) = SsrCompositePorts::declared(Vec::new());
        let mut camera_entry = super::buffer_uniform_entry(0);
        camera_entry.visibility = wgpu::ShaderStages::FRAGMENT;
        let camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SSR composition camera"),
            entries: &[camera_entry],
        });
        let camera = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SSR composition camera"),
            layout: &camera_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            }],
        });
        let entries: Vec<_> = (0..5)
            .map(|i| {
                let mut entry = match i {
                    0 | 2 => super::texture_uint_entry(i),
                    3 => super::texture_depth_entry(i),
                    _ => super::texture_unfiltered_entry(i),
                };
                entry.visibility = wgpu::ShaderStages::FRAGMENT;
                entry
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SSR composition textures"),
            entries: &entries,
        });
        let shader = helio_core::shader::module_with(
            device,
            "SSR composition",
            helio_core::include_wgsl!("../shaders/ssr_compose.wgsl"),
            &[
                helio_frame_api::lighting::INDIRECT_SPECULAR_SNIPPET,
                gbuffer::SURFACE_SNIPPET,
            ],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("SSR composition"),
            bind_group_layouts: &[Some(&camera_layout), Some(&layout)],
            immediate_size: 0,
        });
        let additive = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = helio_core::shader::create_render_pipeline(
            &device,
            wgpu::RenderPipelineDescriptor {
                label: Some("SSR additive composition"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState {
                            color: additive,
                            alpha: additive,
                        }),
                        write_mask: wgpu::ColorWrites::COLOR,
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        Self {
            decls,
            io,
            pipeline,
            camera,
            layout,
            groups: GpuCache::new(),
        }
    }
}
impl RenderPass for SsrCompositePass {
    fn name(&self) -> &'static str {
        "SsrCompositePass"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let layers: Vec<wgpu::TextureView> =
            ctx.ports.read().views(self.io.layers).cloned().collect();
        if layers.is_empty() {
            return Ok(());
        }
        let normal = ctx.view(self.io.normal);
        let orm = ctx.view(self.io.orm);
        let specular = ctx.view(self.io.specular);
        let depth = ctx.view(self.io.depth);
        let output = ctx.view(self.io.color);
        self.groups.end_frame();
        let groups: Vec<_> = layers
            .iter()
            .map(|layer| {
                let entries: Vec<_> = [&normal, &orm, &specular, &depth, layer]
                    .iter()
                    .enumerate()
                    .map(|(i, v)| super::texture_view_entry(i as u32, v))
                    .collect();
                self.groups.bind_group(
                    ctx.device,
                    &wgpu::BindGroupDescriptor {
                        label: Some("SSR composition inputs"),
                        layout: &self.layout,
                        entries: &entries,
                    },
                )
            })
            .collect();
        // The traced image is separate from this load/add attachment: no sampled
        // feedback loop with the current lighting target.
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("SSR additive composition"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &output,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.camera, &[]);
        for group in &groups {
            pass.set_bind_group(1, group, &[]);
            pass.draw(0..3, 0..1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;
    use wgpu::util::DeviceExt;

    #[test]
    #[ignore = "requires a GPU"]
    fn additive_composition_respects_fresnel_confidence_ao_and_background() {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
            let adapter = instance.request_adapter(&Default::default()).await.unwrap();
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    required_limits: adapter.limits(),
                    ..Default::default()
                })
                .await
                .unwrap();
            let mut camera = helio_core::GpuCameraUniforms::zeroed();
            camera.inv_view_proj = [
                1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
            ];
            camera.position_near = [0., 0., 3., 0.1];
            let camera = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&[camera, camera]),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let pass = SsrCompositePass::new(&device, &camera, wgpu::TextureFormat::Rgba8Unorm);
            let size = wgpu::Extent3d {
                width: 3,
                height: 1,
                depth_or_array_layers: 1,
            };
            let texture = |format, usage| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            };
            let upload = |data: &[[f32; 4]; 3]| {
                let t = texture(
                    wgpu::TextureFormat::Rgba32Float,
                    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                );
                queue.write_texture(
                    t.as_image_copy(),
                    bytemuck::cast_slice(data),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(48),
                        rows_per_image: Some(1),
                    },
                    size,
                );
                t.create_view(&Default::default())
            };
            let words = |word: u32| {
                let t = texture(
                    wgpu::TextureFormat::R32Uint,
                    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                );
                queue.write_texture(
                    t.as_image_copy(),
                    bytemuck::cast_slice(&[word; 3]),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(12),
                        rows_per_image: Some(1),
                    },
                    size,
                );
                t.create_view(&Default::default())
            };
            let normal = words(helio_frame_api::rays::stream::pack_unit([0., 0., 1.]));
            let orm = upload(&[[0.8, 1., 0., 0.], [0.8, 1., 0., 0.], [0., 1., 0., 0.]]);
            // F0 (0.5, 0.25, 0.125) in 10 bits a channel.
            let specular = words(512 | (256 << 10) | (128 << 20));
            let reflected = upload(&[[2., 4., 8., 0.5], [2., 4., 8., 0.], [2., 4., 8., 1.]]);
            let depth = texture(
                wgpu::TextureFormat::Depth32Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            )
            .create_view(&Default::default());
            let views = [&normal, &orm, &specular, &depth, &reflected];
            let entries: Vec<_> = views
                .iter()
                .enumerate()
                .map(|(i, v)| crate::texture_view_entry(i as u32, v))
                .collect();
            let inputs = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pass.layout,
                entries: &entries,
            });
            let output = texture(
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            );
            let output_view = output.create_view(&Default::default());
            for background in [false, true] {
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let _depth = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &depth,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(if background {
                                    helio_core::depth::CLEAR
                                } else {
                                    0.5
                                }),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                }
                {
                    let mut draw = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &output_view,
                            resolve_target: None,
                            depth_slice: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.1,
                                    g: 0.2,
                                    b: 0.3,
                                    a: 1.,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    draw.set_pipeline(&pass.pipeline);
                    draw.set_bind_group(0, &pass.camera, &[]);
                    draw.set_bind_group(1, &inputs, &[]);
                    draw.draw(0..3, 0..1);
                }
                let readback = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: 256,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                encoder.copy_texture_to_buffer(
                    output.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &readback,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(256),
                            rows_per_image: Some(1),
                        },
                    },
                    size,
                );
                queue.submit([encoder.finish()]);
                let (tx, rx) = std::sync::mpsc::channel();
                readback
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                rx.recv().unwrap().unwrap();
                let data = readback.slice(..).get_mapped_range().unwrap();
                for pixel in 0..3 {
                    let expected = if pixel == 0 && !background {
                        [0.5, 0.6, 0.7]
                    } else {
                        [0.1, 0.2, 0.3]
                    };
                    for channel in 0..3 {
                        assert!(
                            (data[pixel * 4 + channel] as f32 / 255. - expected[channel]).abs()
                                < 0.01,
                            "pixel {pixel} channel {channel} background {background}"
                        );
                    }
                    assert_eq!(
                        data[pixel * 4 + 3],
                        255,
                        "composition must preserve destination alpha"
                    );
                }
            }
        });
    }
}
