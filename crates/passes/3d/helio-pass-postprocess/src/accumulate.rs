//! Sub-sample accumulation in linear HDR, before the tone map: what an
//! offline render uses for motion blur and anti-aliasing.
//!
//! A host that draws one picture from several moments (or jitters) publishes
//! [`Accumulation`] under [`ACCUMULATION`] with the sample's index, from 0.
//! The node keeps the running mean in 32-bit float and puts it back into the
//! scene colour, so the tone map (and its exposure) sees the mean, and the
//! last sample's output is the finished picture. The mean is offered under
//! [`ACCUMULATED`] for a host that writes it out as it is (scene-linear,
//! before exposure, tone map and grade).
//!
//! Averaging after the tone map would be wrong: a bright pixel that crosses a
//! dark one for part of the exposure has to add its energy, not its clipped
//! display value.
//!
//! Drawing a sample again (the same index) replaces it. Samples come in
//! order. Without a payload the node records and allocates nothing.

use std::sync::{Arc, Mutex};

use helio_core::graph::ports::{Access, Contract, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    PassContext, PassIo, PayloadContract, PortReads, PrepareContext, RenderPass,
    Result as HelioResult,
};
use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{color, FrameNode, Slot};

/// One sample of a picture being accumulated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Accumulation {
    /// The sample's number, from 0, which starts a new mean.
    pub index: u32,
}

/// Published by a host for each sample it draws.
pub const ACCUMULATION: PayloadContract<Accumulation> = PayloadContract::new("accumulation");

/// The mean as the last sample left it.
#[derive(Clone, Default)]
pub struct AccumulatedImage(Arc<Mutex<Option<wgpu::Texture>>>);

impl AccumulatedImage {
    /// The `Rgba32Float` texture (`COPY_SRC`) with the mean of the samples so
    /// far; `None` while nothing accumulates.
    pub fn texture(&self) -> Option<wgpu::Texture> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// The handle a host reads the mean through (`Renderer::offered`).
pub const ACCUMULATED: Contract<Value<AccumulatedImage>> =
    Contract::value("accumulated_image", "helio.post.accumulated");

#[derive(Clone, Copy)]
pub struct AccumulatePorts {
    color: Port<Texture>,
    request: Opt<Value<Accumulation>>,
    image: Port<Value<AccumulatedImage>>,
}

impl Ports for AccumulatePorts {
    fn declare(io: &mut Io) -> Self {
        let color = io.modify("pre_aa", color::SCENE_COLOR, Access::ColorAttachment);
        io.any_extent();
        Self {
            color,
            request: io.payload(ACCUMULATION),
            image: io.offer("accumulated", ACCUMULATED),
        }
    }
}

/// The two means (one read, one written) and what binds them.
struct Means {
    size: (u32, u32),
    textures: [wgpu::Texture; 2],
    views: [wgpu::TextureView; 2],
    /// For the scene colour view they were made with: a bind group per
    /// written mean, and one to copy each back.
    bound: Option<(
        wgpu::TextureView,
        [wgpu::BindGroup; 2],
        [wgpu::BindGroup; 2],
    )>,
}

pub struct AccumulatePass {
    decls: Vec<PortDecl>,
    io: AccumulatePorts,
    compute: wgpu::ComputePipeline,
    compute_layout: wgpu::BindGroupLayout,
    write_back: wgpu::RenderPipeline,
    write_back_layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    image: AccumulatedImage,
    means: Option<Means>,
    /// The sample of the frame being drawn.
    sample: Option<u32>,
}

fn params_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

impl AccumulatePass {
    /// `format`: the scene colour's.
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let (decls, io) = AccumulatePorts::declared(Vec::new());
        let shader = helio_core::shader::module(
            device,
            "Accumulate Shader",
            helio_core::include_wgsl!("../shaders/accumulate.wgsl"),
        );
        let compute_stage = wgpu::ShaderStages::COMPUTE;
        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Accumulate BGL"),
            entries: &[
                texture_entry(0, compute_stage),
                texture_entry(1, compute_stage),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: compute_stage,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                params_entry(3, compute_stage),
            ],
        });
        let write_back_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Accumulate Write Back BGL"),
            entries: &[
                texture_entry(0, wgpu::ShaderStages::FRAGMENT),
                params_entry(1, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Accumulate PL"),
                bind_group_layouts: &[Some(&compute_layout)],
                immediate_size: 0,
            });
        let compute = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Accumulate"),
                layout: Some(&compute_pipeline_layout),
                module: &shader,
                entry_point: Some("cs_accumulate"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let write_back_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Accumulate Write Back PL"),
                // Group 0 is the compute step's.
                bind_group_layouts: &[None, Some(&write_back_layout)],
                immediate_size: 0,
            });
        let write_back = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Accumulate Write Back"),
                layout: Some(&write_back_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_write_back"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Accumulate Params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            decls,
            io,
            compute,
            compute_layout,
            write_back,
            write_back_layout,
            params,
            image: AccumulatedImage::default(),
            means: None,
            sample: None,
        }
    }

    fn means(device: &wgpu::Device, size: (u32, u32)) -> Means {
        let textures = [0, 1].map(|_| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Accumulated mean"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        });
        let views = [0, 1].map(|i| textures[i].create_view(&Default::default()));
        Means {
            size,
            textures,
            views,
            bound: None,
        }
    }
}

impl RenderPass for AccumulatePass {
    fn name(&self) -> &'static str {
        "Accumulate"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn offer(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.io.image, self.image.clone());
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.sample = ctx
            .ports
            .try_value(self.io.request)
            .map(|request| request.index);
        if let Some(index) = self.sample {
            let weight = 1.0 / (index as f32 + 1.0);
            ctx.write_buffer(
                &self.params,
                0,
                bytemuck::cast_slice(&[weight.to_bits(), ctx.camera_data.view_info[2], 0, 0]),
            );
        } else if self.means.take().is_some() {
            *self.image.0.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(index) = self.sample else {
            return Ok(());
        };
        let color = ctx.view(self.io.color);
        let size = (color.texture().width(), color.texture().height());
        if self.means.as_ref().map(|means| means.size) != Some(size) {
            self.means = Some(Self::means(ctx.device, size));
        }
        let Some(means) = &mut self.means else {
            return Ok(());
        };
        if means.bound.as_ref().map(|(view, ..)| view) != Some(&color) {
            let compute = [0, 1].map(|written| {
                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Accumulate BG"),
                    layout: &self.compute_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&color),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&means.views[1 - written]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&means.views[written]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.params.as_entire_binding(),
                        },
                    ],
                })
            });
            let write_back = [0, 1].map(|written| {
                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Accumulate Write Back BG"),
                    layout: &self.write_back_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&means.views[written]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.params.as_entire_binding(),
                        },
                    ],
                })
            });
            means.bound = Some((color.clone(), compute, write_back));
        }
        let Some((_, compute, write_back)) = &means.bound else {
            return Ok(());
        };
        // Sample `n` reads the mean of the `n` before it from one texture and
        // writes the other, so a sample drawn again (a frame that had to
        // wait for content) replaces itself instead of counting twice.
        let written = (index % 2) as usize;
        *self.image.0.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(means.textures[written].clone());
        // The scene colour is recorded on the graphics encoder.
        let mut cmds = ctx.graphics_cmds();
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Accumulate"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.compute);
            pass.set_bind_group(0, &compute[written], &[]);
            pass.dispatch_workgroups(size.0.div_ceil(8), size.1.div_ceil(8), 1);
        }
        let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Accumulate Write Back"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color,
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
        pass.set_pipeline(&self.write_back);
        pass.set_bind_group(1, &write_back[written], &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.means = None;
    }
}

/// Accumulation as a feature: its node, before the tone map.
pub struct AccumulateFeature;

impl Feature for AccumulateFeature {
    fn id(&self) -> &'static str {
        "helio.accumulate"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.node(
            pass_node(
                "accumulate",
                "Sub-sample Accumulation",
                "Passes: Post",
                "The running mean of the samples an offline render draws of one picture, in \
                 linear HDR before the tone map. Records nothing otherwise.",
                |build| {
                    let pass = AccumulatePass::new(build.env.device, build.env.scene_format());
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<AccumulatePorts>()
            // Over the finished scene colour: after anti-aliasing, the
            // reference's image and the camera's lens.
            .in_slot(Slot::Resolved, 1000)
            .main_only(),
        );
    }
}
