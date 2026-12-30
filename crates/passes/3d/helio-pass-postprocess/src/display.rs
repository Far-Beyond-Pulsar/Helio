//! The finished picture as the display is sent it.
//!
//! A frame's target holds display-linear light where 1 is the white of the user
//! interface, on every display: the widgets, overlays and transitions drawn after
//! the tone map blend in that light and know nothing of the display. On an HDR
//! display the target is a float one ([`HDR_TARGET`]) and highlights go on above
//! 1, up to `PostProcessSettings::display_headroom`. [`DisplayEncoder`] is the
//! host's last step: it turns that picture into the surface's values.
//!
//! An SDR picture whose target has the surface's format is that already, and a
//! host copies it.

use crate::output_steps;

/// The format of a frame's target for an HDR display.
pub const HDR_TARGET: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The brightness of scRGB's 1, in cd/m².
pub const SCRGB_WHITE_NITS: f32 = 80.0;

/// What the surface's values mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayEncoding {
    /// sRGB, in a surface format with or without the curve built in.
    Sdr,
    /// Linear light that goes on above 1 (scRGB; Apple's extended range).
    ExtendedLinear,
    /// BT.2020 primaries and the ST 2084 curve (HDR10).
    Pq,
}

/// The display a picture is encoded for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisplayOutput {
    pub encoding: DisplayEncoding,
    /// What the picture's 1, the white of the user interface, is: cd/m² for
    /// [`DisplayEncoding::Pq`], the surface's value for
    /// [`DisplayEncoding::ExtendedLinear`]. SDR takes no notice of it.
    pub white: f32,
    /// How far above white the display goes. SDR takes no notice of it.
    pub headroom: f32,
}

impl DisplayOutput {
    pub const SDR: Self = Self {
        encoding: DisplayEncoding::Sdr,
        white: 1.0,
        headroom: 1.0,
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    white: f32,
    headroom: f32,
    steps: f32,
    encoding: u32,
}

impl Uniforms {
    fn new(output: DisplayOutput, format: wgpu::TextureFormat) -> Self {
        // As `display_encode.wgsl` numbers them.
        let encoding = match output.encoding {
            DisplayEncoding::ExtendedLinear => 0,
            DisplayEncoding::Sdr if format.has_srgb_suffix() => 1,
            DisplayEncoding::Sdr => 2,
            DisplayEncoding::Pq => 3,
        };
        let output = match output.encoding {
            DisplayEncoding::Sdr => DisplayOutput::SDR,
            _ => output,
        };
        Self {
            white: output.white,
            headroom: output.headroom.max(1.0),
            steps: output_steps(format) as f32,
            encoding,
        }
    }
}

/// The encoder's shader as compiled.
pub(crate) fn source() -> String {
    format!(
        "{}\n{}",
        include_str!("../shaders/display_encode.wgsl"),
        include_str!("../shaders/display.wgsl")
    )
}

/// Draws a picture into a surface of one format.
pub struct DisplayEncoder {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniforms: wgpu::Buffer,
    format: wgpu::TextureFormat,
    written: Option<Uniforms>,
    bound: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

impl DisplayEncoder {
    /// `format` is the surface's.
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = helio_core::shader::module(device, "Display Encode", &source());
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Display Encode"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Display Encode"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Display Encode"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_display"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_display"),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        Self {
            pipeline,
            layout,
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Display Encode"),
                size: std::mem::size_of::<Uniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            format,
            written: None,
            bound: None,
        }
    }

    /// The surface format this encoder draws into.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Record `picture`, a frame's finished target (it needs
    /// `TEXTURE_BINDING`), into `surface`, pixel for pixel.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        picture: &wgpu::TextureView,
        surface: &wgpu::TextureView,
        output: DisplayOutput,
    ) {
        let uniforms = Uniforms::new(output, self.format);
        if self.written != Some(uniforms) {
            queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
            self.written = Some(uniforms);
        }
        if self.bound.as_ref().is_none_or(|(view, _)| view != picture) {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Display Encode"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniforms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(picture),
                    },
                ],
            });
            self.bound = Some((picture.clone(), group));
        }
        let Some((_, group)) = &self.bound else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Display Encode"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: surface,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
}
