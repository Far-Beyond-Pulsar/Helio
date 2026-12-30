pub mod feature;
pub use feature::{PlanarReflectionFeature, PlanarReflectionSettings};

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Texture};
use helio_core::{PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::{color, gbuffer, lighting};

/// What the trace reads of the frame, and the indirect-specular layer it adds
/// to the frame's list.
#[derive(Clone, Copy)]
pub struct PlanarReflectionPorts {
    normal: Port<Texture>,
    depth: Port<Texture>,
    color: Port<Texture>,
    layer: Port<Texture>,
}

impl Ports for PlanarReflectionPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            normal: io.read("gbuffer_normal", gbuffer::NORMAL),
            depth: io.read("depth", gbuffer::DEPTH),
            color: io.read("pre_aa", color::SCENE_COLOR),
            layer: io.entry("indirect_specular", lighting::INDIRECT_SPECULAR_LAYERS),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PlanarGlobals {
    plane_pos: [f32; 4],
    plane_normal: [f32; 4],
    half_extents: [f32; 4],
    cos_angle_threshold: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

pub struct PlanarReflectionPass {
    decls: Vec<PortDecl>,
    io: PlanarReflectionPorts,
    pipeline: wgpu::ComputePipeline,
    bgl_1: wgpu::BindGroupLayout,
    bg_0: wgpu::BindGroup,
    bg_1: Option<wgpu::BindGroup>,
    bg_1_key: Option<[wgpu::TextureView; 4]>,
    linear_sampler: wgpu::Sampler,
    globals_buf: wgpu::Buffer,
    /// The layer the trace writes, and its size (the internal resolution).
    target: Option<([u32; 2], wgpu::TextureView)>,
}

impl PlanarReflectionPass {
    pub fn new(
        device: &wgpu::Device,
        camera_buf: &wgpu::Buffer,
        _surface_format: wgpu::TextureFormat,
    ) -> Self {
        let (decls, io) = PlanarReflectionPorts::declared(Vec::new());
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Planar Linear Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let shader = helio_core::shader::module(
            device,
            "Planar Trace Shader",
            helio_core::include_wgsl!("../shaders/planar_trace.wgsl"),
        );

        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Planar Globals"),
            size: std::mem::size_of::<PlanarGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl_0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Planar BGL0"),
            entries: &[buffer_camera_entry(0), buffer_uniform_entry(1)],
        });

        let bgl_1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Planar BGL1"),
            entries: &[
                texture_entry(0, wgpu::TextureSampleType::Uint),
                texture_depth_entry(1),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: true }),
                sampler_entry(3),
                storage_entry(4),
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Planar PL"),
            bind_group_layouts: &[Some(&bgl_0), Some(&bgl_1)],
            immediate_size: 0,
        });

        let pipeline = helio_core::shader::create_compute_pipeline(
            &device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Planar Trace Pipeline"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );

        let bg_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Planar BG0"),
            layout: &bgl_0,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: globals_buf.as_entire_binding(),
                },
            ],
        });

        Self {
            decls,
            io,
            pipeline,
            bgl_1,
            bg_0,
            bg_1: None,
            bg_1_key: None,
            linear_sampler,
            globals_buf,
            target: None,
        }
    }
}

impl RenderPass for PlanarReflectionPass {
    fn name(&self) -> &'static str {
        "PlanarReflection"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.target = None;
        self.bg_1 = None;
        self.bg_1_key = None;
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        // Default: the XZ plane at the world's origin, 50-unit half-extents,
        // normal tolerance cos(15 deg). In the frame's space, like the G-buffer
        // positions it is tested against.
        let plane = (-ctx.world_origin).as_vec3();
        let globals = PlanarGlobals {
            plane_pos: [plane.x, plane.y, plane.z, 0.0],
            plane_normal: [0.0, 1.0, 0.0, 0.0],
            half_extents: [50.0, 50.0, 1.0, 0.0],
            cos_angle_threshold: 0.9659, // cos(15 deg)
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        ctx.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));

        let size = [ctx.width.max(1), ctx.height.max(1)];
        if self.target.as_ref().is_none_or(|(s, _)| *s != size) {
            let view = ctx
                .device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("Planar layer"),
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default());
            self.target = Some((size, view));
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some((size, planar_tex)) = self.target.clone() else {
            return Ok(());
        };
        let normal_view = ctx.view(self.io.normal);
        let depth_view = ctx.view(self.io.depth);
        let pre_aa_view = ctx.view(self.io.color);
        ctx.publish_view(self.io.layer, &planar_tex);

        let key = [
            normal_view.clone(),
            depth_view.clone(),
            pre_aa_view.clone(),
            planar_tex.clone(),
        ];

        if self.bg_1_key.as_ref() != Some(&key) {
            self.bg_1 = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Planar BG1"),
                layout: &self.bgl_1,
                entries: &[
                    texture_view_entry(0, &normal_view),
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&depth_view),
                    },
                    texture_view_entry(2, &pre_aa_view),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&planar_tex),
                    },
                ],
            }));
            self.bg_1_key = Some(key);
        }

        let mut cmds = ctx.compute_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Planar Reflection Trace"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bg_0, &[]);
        pass.set_bind_group(1, self.bg_1.as_ref().unwrap(), &[]);
        pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);

        Ok(())
    }
}

fn buffer_camera_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn buffer_uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn texture_depth_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn texture_view_entry<'a>(binding: u32, view: &'a wgpu::TextureView) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}
