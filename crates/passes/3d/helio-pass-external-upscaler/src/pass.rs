use helio_core::graph::ports::{PortDecl, Ports};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::upscale::{UpscaleControl, UpscalePorts};

use crate::{jitter_phases, Evaluator, Frame, SAMPLING};

const MOTION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// The chain's next link, scene-linear.
const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// A texture at a size, made again at another.
struct Target {
    label: &'static str,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl Target {
    fn new(
        device: &wgpu::Device,
        label: &'static str,
        size: [u32; 2],
        format: wgpu::TextureFormat,
        written: wgpu::TextureUsages,
    ) -> Self {
        let usage = written
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size[0].max(1),
                height: size[1].max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        Self {
            label,
            format,
            usage,
            texture,
            view,
        }
    }

    fn size(&self) -> [u32; 2] {
        [self.texture.width(), self.texture.height()]
    }

    /// Whether it had to be made again.
    fn resize(&mut self, device: &wgpu::Device, size: [u32; 2]) -> bool {
        if self.size() == size.map(|v| v.max(1)) {
            return false;
        }
        *self = Self::new(device, self.label, size, self.format, self.usage);
        true
    }
}

/// What the motion's bind group was made for.
type MotionKey = (wgpu::TextureView, wgpu::TextureView, wgpu::Buffer);

/// The frame's upscaling resolve by a library (crate docs).
pub struct ExternalUpscalerPass {
    name: &'static str,
    decls: Vec<PortDecl>,
    io: UpscalePorts,
    control: UpscaleControl,
    /// [`UpscaleControl::resets`] as last seen.
    seen_resets: u32,
    evaluator: Box<dyn Evaluator>,
    /// The evaluator returned an error: frames are stretched.
    failed: bool,
    motion_layout: wgpu::BindGroupLayout,
    /// By whether the frame has motion vectors.
    motion_pipelines: [wgpu::RenderPipeline; 2],
    motion_bind_group: Option<(MotionKey, wgpu::BindGroup)>,
    motion: Target,
    stretch_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    output: Target,
    render_scale: f32,
    /// This frame's, for `execute`.
    jitter: [f32; 2],
    reset: bool,
    seconds: f32,
    near: f32,
    fov_y: f32,
    pre_exposure: f32,
    /// The view the history is of, once there is one.
    /// The view and camera cut the evaluator's history was written for.
    history_key: Option<(u32, u32)>,
}

impl ExternalUpscalerPass {
    /// `output` is the display's size; the render size is the graph's, frame
    /// by frame.
    pub fn new(
        device: &wgpu::Device,
        name: &'static str,
        output: [u32; 2],
        evaluator: Box<dyn Evaluator>,
    ) -> Self {
        let shader = helio_core::shader::module_with(
            device,
            "External Upscaler",
            helio_core::include_wgsl!("../shaders/external_upscaler.wgsl"),
            &[helio_frame_api::history::SNIPPET],
        );
        let motion_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Upscaler Motion"),
            entries: &[
                texture_entry(0, wgpu::TextureSampleType::Depth),
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        // The two pipelines read different bindings, so what each would
        // derive differs.
        let motion_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Upscaler Motion"),
                bind_group_layouts: &[Some(&motion_layout)],
                immediate_size: 0,
            });
        let pipeline = |label, entry, layout, format, constants: &[(&str, f64)]| {
            helio_core::shader::create_render_pipeline(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout,
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("fullscreen"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants,
                            ..Default::default()
                        },
                        targets: &[Some(wgpu::ColorTargetState::from(format))],
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let (decls, io) = UpscalePorts::declared(Vec::new());
        let control = UpscaleControl::new(SAMPLING);
        Self {
            name,
            decls,
            io,
            seen_resets: control.resets(),
            control,
            evaluator,
            failed: false,
            motion_pipelines: [0.0, 1.0].map(|velocity| {
                pipeline(
                    "Upscaler Motion",
                    "motion",
                    Some(&motion_pipeline_layout),
                    MOTION_FORMAT,
                    &[("HAS_VELOCITY", velocity)],
                )
            }),
            motion_layout,
            motion_bind_group: None,
            motion: Target::new(
                device,
                "Upscaler Motion",
                [1, 1],
                MOTION_FORMAT,
                wgpu::TextureUsages::empty(),
            ),
            stretch_pipeline: pipeline("Upscaler Stretch", "stretch", None, OUTPUT_FORMAT, &[]),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Upscaler Stretch"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            output: Target::new(
                device,
                "Upscaler Output",
                output,
                OUTPUT_FORMAT,
                wgpu::TextureUsages::STORAGE_BINDING,
            ),
            render_scale: 1.0,
            jitter: [0.0; 2],
            reset: true,
            seconds: 0.0,
            near: 0.0,
            fov_y: 0.0,
            pre_exposure: 1.0,
            history_key: None,
        }
    }

    fn draw_motion(
        &mut self,
        ctx: &PassContext<'_>,
        cmds: &mut helio_core::CommandRecorder<'_>,
        depth: &wgpu::TextureView,
    ) {
        let has_velocity = ctx.written(self.io.velocity);
        let pipeline = &self.motion_pipelines[usize::from(has_velocity)];
        let key = (
            depth.clone(),
            ctx.view(self.io.velocity),
            ctx.buffer(self.io.reprojection),
        );
        if self.motion_bind_group.as_ref().map(|(made, _)| made) != Some(&key) {
            let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Upscaler Motion"),
                layout: &self.motion_layout,
                entries: &[
                    entry(0, wgpu::BindingResource::TextureView(&key.0)),
                    entry(1, wgpu::BindingResource::TextureView(&key.1)),
                    entry(2, key.2.as_entire_binding()),
                ],
            });
            self.motion_bind_group = Some((key, group));
        }
        let group = &self.motion_bind_group.as_ref().expect("made above").1;
        draw(cmds, "Upscaler Motion", &self.motion.view, pipeline, group);
    }

    fn stretch(&self, ctx: &PassContext<'_>, color: &wgpu::TextureView) {
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Upscaler Stretch"),
            layout: &self.stretch_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(color),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        draw(
            &mut cmds,
            "Upscaler Stretch",
            &self.output.view,
            &self.stretch_pipeline,
            &group,
        );
    }
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn draw(
    cmds: &mut helio_core::CommandRecorder<'_>,
    label: &'static str,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    group: &wgpu::BindGroup,
) {
    let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
}

impl RenderPass for ExternalUpscalerPass {
    fn name(&self) -> &'static str {
        self.name
    }

    /// A still view has converged once every sample of the jitter is in, and
    /// the last of them has been weighed against the rest.
    fn settling_frames(&self) -> u32 {
        2 * jitter_phases(self.render_scale)
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn offer(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.io.control, self.control.clone());
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_texture(self.io.out, &self.output.texture, &self.output.view);
    }

    fn requires_camera_jitter(&self) -> bool {
        true
    }

    /// The history is the evaluator's, so a rebuilt graph goes on with it.
    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        if previous.failed || self.output.size() != previous.output.size() {
            return false;
        }
        std::mem::swap(&mut self.evaluator, &mut previous.evaluator);
        std::mem::swap(&mut self.output, &mut previous.output);
        self.reset = previous.reset;
        self.history_key = previous.history_key;
        true
    }

    fn on_resize(&mut self, device: &wgpu::Device, size: helio_core::RenderSize) {
        self.reset |= self.output.resize(device, size.output);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        // The projection's translation (y up) in render pixels (y down).
        let [x, y, ..] = ctx.camera_data.jitter_frame;
        self.jitter = [x * ctx.width as f32 * 0.5, -y * ctx.height as f32 * 0.5];
        self.seconds = ctx.delta_time;
        self.near = ctx.camera_data.position_near[3];
        self.fov_y = 2.0 * ctx.camera_data.proj[5].recip().atan();
        self.pre_exposure = ctx.camera_data.pre_exposure();
        self.render_scale = ctx.render_scale();
        let key = ctx.camera_data.history_key();
        let resets = self.control.resets();
        self.reset |= self.history_key != Some(key) || self.seen_resets != resets;
        self.history_key = Some(key);
        self.seen_resets = resets;
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let color = ctx.view(self.io.color);
        if !self.failed {
            let depth = ctx.view(self.io.depth);
            let render_size = [ctx.width, ctx.height];
            self.motion.resize(ctx.device, render_size);
            let mut cmds = ctx.graphics_cmds();
            ctx.begin_gpu_scope(&mut cmds, "Upscaler: motion");
            self.draw_motion(ctx, &mut cmds, &depth);
            ctx.end_gpu_scope(&mut cmds, "Upscaler: motion");
            drop(cmds);

            // Blank in frames whose writers had no content.
            let reactive = ctx
                .written(self.io.reactive)
                .then(|| ctx.view(self.io.reactive));
            let evaluated = self.evaluator.evaluate(&Frame {
                device: ctx.device,
                queue: ctx.queue,
                color: &color,
                pre_exposure: self.pre_exposure,
                depth: &depth,
                motion: &self.motion.view,
                reactive: reactive.as_ref(),
                output: &self.output.view,
                render_size,
                output_size: self.output.size(),
                follows_budget: self.control.follows_budget(),
                jitter: self.jitter,
                reset: self.reset,
                seconds: self.seconds,
                near: self.near,
                fov_y: self.fov_y,
            });
            match evaluated {
                Ok(commands) => {
                    for commands in commands {
                        ctx.submit_after(commands);
                    }
                    self.reset = false;
                    return Ok(());
                }
                Err(error) => {
                    log::error!(
                        "{} stopped, frames are stretched from now on: {error}",
                        self.name
                    );
                    self.failed = true;
                }
            }
        }
        self.stretch(ctx, &color);
        Ok(())
    }
}
