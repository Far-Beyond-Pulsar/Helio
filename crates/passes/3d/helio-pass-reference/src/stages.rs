//! The reference's stages after the camera rays: a depth's three steps, the
//! accumulation and the display (crate docs).

use std::sync::Arc;

use helio_core::graph::ports::{
    Access, Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Texture, Value,
};
use helio_core::{PassContext, PassIo, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::color::SCENE_COLOR;

use crate::{entry, Buffers, Shared, SkyPorts, IMAGE, PATHS, REFERENCE_DIFFUSE_VIEW, SNAPSHOT};

fn read(io: &mut Io, c: Contract<Buffer>) {
    io.read(c.name, c);
}

fn change(io: &mut Io, c: Contract<Buffer>) {
    io.modify(c.name, c, Access::StorageReadWrite);
}

/// What a stage does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The density and sampler-radiance questions about the stage's hits.
    Ask,
    /// Emission or the sky, a light query a hit, the next ray.
    Shade,
    /// The light samples' contributions and their shadow rays.
    Shadow,
    /// What the shadow rays let through.
    Resolve,
}

/// One step of one depth.
pub struct ReferenceStage {
    shared: Arc<Shared>,
    depth: u32,
    step: Step,
    /// `ReferenceShade d<depth>` and so on: a timing a stage.
    name: &'static str,
    /// What the step reads and writes, ordering it between the tracers' and
    /// samplers' passes; it binds [`Shared`]'s own buffers.
    decls: Vec<PortDecl>,
    sky: SkyPorts,
}

impl ReferenceStage {
    pub(crate) fn new(shared: Arc<Shared>, depth: u32, step: Step) -> Self {
        let s = &shared.streams;
        let d = depth as usize;
        let mut declare = Io::default();
        let io = &mut declare;
        change(io, PATHS);
        let near = &s.nearest[d];
        let streams_read = |io: &mut Io| {
            read(io, near.header_contract());
            read(io, near.rays_contract());
            read(io, near.hits_contract());
        };
        match step {
            Step::Ask => {
                streams_read(io);
                let pdf = &s.pdfs[d];
                change(io, pdf.header_contract());
                change(io, pdf.queries_contract());
                change(io, pdf.densities_contract());
                change(io, pdf.radiances_contract());
            }
            Step::Shade => {
                streams_read(io);
                if let Some(surfaces) = near.surfaces_contract() {
                    read(io, surfaces);
                }
                read(io, s.pdfs[d].densities_contract());
                read(io, s.pdfs[d].radiances_contract());
                let batch = &s.batches[d];
                change(io, batch.header_contract());
                change(io, batch.queries_contract());
                change(io, batch.samples_contract());
                if let Some(next) = s.nearest.get(d + 1) {
                    change(io, next.header_contract());
                    change(io, next.rays_contract());
                    change(io, next.hits_contract());
                    if let Some(origins) = next.origins_contract() {
                        change(io, origins);
                    }
                }
            }
            Step::Shadow => {
                read(io, s.batches[d].header_contract());
                read(io, s.batches[d].samples_contract());
                change(io, s.shadows[d].header_contract());
                change(io, s.shadows[d].rays_contract());
                change(io, s.shadows[d].hits_contract());
            }
            Step::Resolve => {
                read(io, s.shadows[d].header_contract());
                read(io, s.shadows[d].hits_contract());
            }
        }
        let sky = SkyPorts::declare(io);
        let step_name = match step {
            Step::Ask => "ReferenceAsk",
            Step::Shade => "ReferenceShade",
            Step::Shadow => "ReferenceShadow",
            Step::Resolve => "ReferenceResolve",
        };
        Self {
            name: helio_frame_api::static_name(&format!("{step_name} d{depth}")),
            decls: declare.into_ports(),
            sky,
            shared,
            depth,
            step,
        }
    }
}

impl RenderPass for ReferenceStage {
    fn name(&self) -> &'static str {
        self.name
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let shared = &self.shared;
        let state = shared.state.lock().unwrap();
        let (Some(b), true) = (state.buffers.as_ref(), state.paths > 0) else {
            return Ok(());
        };
        let k = &shared.kernels;
        let sky = shared.sky(ctx, self.sky);
        let group = shared.group(ctx.device, b, self.depth, &sky);
        let cur = (self.depth % 2) as usize;
        let mut cmds = ctx.graphics_cmds();
        match self.step {
            Step::Ask => b.pdfs.clear(&mut cmds),
            Step::Shade => {
                cmds.clear_buffer(&b.rays[1 - cur].header, 0, None);
                cmds.clear_buffer(&b.lights.header, 0, None);
            }
            Step::Shadow => cmds.clear_buffer(&b.shadows.header, 0, None),
            Step::Resolve => {}
        }
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(self.name()),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        let (kernel, header) = match self.step {
            Step::Ask => (&k.ask, None),
            Step::Shade => (&k.shade, Some(&k.shade_headers)),
            Step::Shadow => (&k.shadow, Some(&k.shadow_header)),
            Step::Resolve => (&k.resolve, None),
        };
        // Over the frame's paths, each step's rows (at most one a path)
        // returning past their count: the counts are atomics the same
        // dispatch writes, which an indirect dispatch could not read
        // (a buffer bound for writing is not an indirect argument in the
        // same dispatch).
        pass.set_pipeline(kernel);
        let [x, y, z] = helio_frame_api::rays::stream::groups(state.paths);
        pass.dispatch_workgroups(x, y, z);
        drop(pass);
        // The counts' dispatches in a pass of their own: they read what
        // every workgroup of the step counted.
        if let Some(header) = header {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Reference headers"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, Some(&group), &[]);
            pass.set_pipeline(header);
            pass.dispatch_workgroups(1, 1, 1);
        }
        Ok(())
    }
}

/// The frame's paths into the image's sums.
pub struct ReferenceAccumulate {
    decls: Vec<PortDecl>,
    image: Port<Buffer>,
    sky: SkyPorts,
    shared: Arc<Shared>,
}

impl ReferenceAccumulate {
    pub(crate) fn new(shared: Arc<Shared>) -> Self {
        let mut io = Io::default();
        read(&mut io, PATHS);
        let image = io.publish("reference_image", IMAGE);
        let sky = SkyPorts::declare(&mut io);
        Self {
            decls: io.into_ports(),
            image,
            sky,
            shared,
        }
    }
}

impl RenderPass for ReferenceAccumulate {
    fn name(&self) -> &'static str {
        "ReferenceAccumulate"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let shared = &self.shared;
        let mut state = shared.state.lock().unwrap();
        let (Some(b), true) = (state.buffers.clone(), state.paths > 0) else {
            return Ok(());
        };
        // A frame a tracer answered short of (geometry it could not trace
        // yet) would sum misses where that geometry is: not summed, and the
        // window stays for the next frame to trace again.
        if !shared.answers.iter().all(|a| a.complete()) {
            log::debug!("reference: a frame answered short is not summed");
            return Ok(());
        }
        let pixels = b.size[0] * b.size[1];
        state.cursor = (state.cursor + state.paths) % pixels;
        state.summed += u64::from(state.paths);
        let sky = shared.sky(ctx, self.sky);
        let group = shared.group(ctx.device, &b, 0, &sky);
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Reference accumulate"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&shared.kernels.accumulate);
        let [x, y, z] = helio_frame_api::rays::stream::groups(state.paths);
        pass.dispatch_workgroups(x, y, z);
        drop(pass);
        ctx.publish_buffer(self.image, &b.image);
        Ok(())
    }
}

/// The reference's image as a host reads it ([`ReferenceHandle::image`]):
/// its size, each pixel's sum of paths (rgb) and their count (a), its
/// indirect diffuse's; and, once asked for, the real-time scene colour at
/// the same pixels ([`ReferenceHandle::request_snapshot`]). Buffers of
/// `vec4<f32>` a pixel, row-major, `COPY_SRC`.
pub struct ReferenceImage {
    pub size: [u32; 2],
    /// Frames since the sum restarted.
    pub frames: u32,
    /// Paths in the sum: the pixels take them in turn, so each has
    /// `paths / pixels` of them at least.
    pub paths: u64,
    pub image: wgpu::Buffer,
    /// Of a host's starts, the count leaves out the paths that began inside
    /// something solid.
    pub diffuse: wgpu::Buffer,
    /// The scene colour, once a snapshot was taken.
    pub snapshot: Option<wgpu::Buffer>,
}

/// The real-time scene colour at the image's pixels, copied on a frame a host
/// asked for it ([`ReferenceHandle::request_snapshot`]): as it was lit,
/// before the overlays, transparency and anti-aliasing.
pub(crate) struct ReferenceSnapshot {
    decls: Vec<PortDecl>,
    color: Opt<Texture>,
    snapshot: Port<Buffer>,
    shared: Arc<Shared>,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    view: wgpu::Buffer,
}

fn buffer_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn display_module(device: &wgpu::Device) -> wgpu::ShaderModule {
    helio_core::shader::module(
        device,
        "Reference display",
        helio_core::include_wgsl!("../shaders/reference_display.wgsl"),
    )
}

/// The `DisplayView` uniform both passes write for themselves: they see scene
/// colours of different sizes.
fn display_view(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Reference display view"),
        size: 32,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl ReferenceSnapshot {
    pub(crate) fn new(device: &wgpu::Device, shared: Arc<Shared>) -> Self {
        let mut io = Io::default();
        io.optional("reference_image", IMAGE);
        let color = io.maybe("pre_aa", SCENE_COLOR);
        let snapshot = io.publish("reference_snapshot", SNAPSHOT);
        let compute = wgpu::ShaderStages::COMPUTE;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Reference snapshot"),
            entries: &[
                buffer_entry(2, compute, wgpu::BufferBindingType::Uniform),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: compute,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                buffer_entry(
                    4,
                    compute,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Reference snapshot"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Reference snapshot"),
                layout: Some(&pipeline_layout),
                module: &display_module(device),
                entry_point: Some("reference_snapshot"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        Self {
            decls: io.into_ports(),
            color,
            snapshot,
            shared,
            layout,
            pipeline,
            view: display_view(device),
        }
    }
}

impl RenderPass for ReferenceSnapshot {
    fn name(&self) -> &'static str {
        "ReferenceSnapshot"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let mut state = self.shared.state.lock().unwrap();
        let Some(b) = state.buffers.clone().filter(|_| state.paths > 0) else {
            return Ok(());
        };
        let Some(color) = ctx.try_view(self.color) else {
            return Ok(());
        };
        if !std::mem::take(&mut state.snapshot_requested) {
            return Ok(());
        }
        state.snapshot_taken = true;
        drop(state);
        write_view(ctx.queue, &self.view, &b, &color, 0);
        let group = self.shared.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Reference snapshot"),
                layout: &self.layout,
                entries: &[
                    entry(2, &self.view),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&color),
                    },
                    entry(4, &b.snapshot),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Reference snapshot"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipeline);
        pass.dispatch_workgroups((b.size[0] * b.size[1]).div_ceil(64), 1, 1);
        drop(pass);
        ctx.publish_buffer(self.snapshot, &b.snapshot);
        Ok(())
    }
}

/// `DisplayView` for `color`, whose own size it takes (the scene colour is
/// at the output's resolution once an upscaler ran).
fn write_view(
    queue: &wgpu::Queue,
    view: &wgpu::Buffer,
    b: &Buffers,
    color: &wgpu::TextureView,
    mode: u32,
) {
    let size = color.texture().size();
    let data = [b.size[0], b.size[1], size.width, size.height, mode, 0, 0, 0];
    helio_core::upload::write_buffer(queue, view, 0, bytemuck::cast_slice(&data));
}

/// The mean over the resolved scene colour where one of the views is shown,
/// and a host's handle on the image.
///
/// After anti-aliasing, not before: the image is already the mean of paths
/// jittered over each pixel, and both anti-aliasing filters take its speckles
/// for aliasing or flicker and remove part of their light (the converged
/// cathedral lost 2 to 7% of its indirect light to FXAA).
pub struct ReferenceDisplay {
    decls: Vec<PortDecl>,
    io: DisplayPorts,
    shared: Arc<Shared>,
    layout: wgpu::BindGroupLayout,
    /// The pipeline for the scene colour's format, made the first time a view
    /// is shown (an upscaler's output has its own format).
    pipeline: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    view: wgpu::Buffer,
}

/// What the display reads and draws over.
#[derive(Clone, Copy)]
pub struct DisplayPorts {
    color: Port<Texture>,
    handle: Port<Value<ReferenceHandle>>,
}

impl Ports for DisplayPorts {
    fn declare(io: &mut Io) -> Self {
        io.optional("reference_image", IMAGE);
        io.optional("reference_snapshot", SNAPSHOT);
        // The colour chain's latest link, at whatever size it is by then.
        let color = io.draw("pre_aa", SCENE_COLOR);
        io.any_extent();
        Self {
            color,
            handle: io.offer("reference", REFERENCE_HANDLE),
        }
    }
}

/// A host's handle on the built reference
/// (`graph.offered(REFERENCE_HANDLE)`).
#[derive(Clone)]
pub struct ReferenceHandle(Arc<Shared>);

/// The handle the reference's display offers.
pub const REFERENCE_HANDLE: Contract<Value<ReferenceHandle>> =
    Contract::<Value<ReferenceHandle>>::value("reference_handle", "helio.reference.handle");

impl ReferenceDisplay {
    pub(crate) fn new(device: &wgpu::Device, shared: Arc<Shared>) -> Self {
        let (decls, io) = DisplayPorts::declared(Vec::new());
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Reference display"),
            entries: &[
                buffer_entry(0, fragment, read),
                buffer_entry(1, fragment, read),
                buffer_entry(2, fragment, wgpu::BufferBindingType::Uniform),
            ],
        });
        Self {
            decls,
            io,
            shared,
            layout,
            pipeline: None,
            view: display_view(device),
        }
    }

    fn pipeline(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let module = display_module(device);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Reference display"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Reference display"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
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
        )
    }
}

impl ReferenceHandle {
    /// The reference's image while one of its views is shown (none
    /// otherwise), for a host or test that reads it back.
    pub fn image(&self) -> Option<ReferenceImage> {
        let state = self.0.state.lock().unwrap();
        state.buffers.as_ref().map(|b| ReferenceImage {
            size: b.size,
            frames: state.frames,
            paths: state.summed,
            image: b.image.clone(),
            diffuse: b.diffuse.clone(),
            snapshot: state.snapshot_taken.then(|| b.snapshot.clone()),
        })
    }

    /// Asks for the real-time scene colour at the image's pixels on the next
    /// frame, as it was lit
    /// ([`ReferenceImage::snapshot`]).
    pub fn request_snapshot(&self) {
        let mut state = self.0.state.lock().unwrap();
        state.snapshot_requested = true;
        state.snapshot_taken = false;
    }

    /// Whether the reference traces and sums while none of its views is
    /// shown: a host measuring the real-time image (any debug view of it,
    /// [`Self::request_snapshot`]) against the reference. Its passes are
    /// members while it does.
    pub fn keep_tracing(&self, measuring: bool) {
        self.0.state.lock().unwrap().measuring = measuring;
    }

    /// Traces paths from `starts` each frame from the next on, into a new sum
    /// ([`Self::image`]: a pixel a start, `size[0]` of them), or stops
    /// (`None`). For a reference built with
    /// [`ReferenceSettings::starts`](crate::ReferenceSettings::starts); false
    /// on any other, which does nothing.
    pub fn trace_starts(&self, starts: Option<crate::PathStarts>) -> bool {
        if !self.0.settings.starts {
            return false;
        }
        let mut state = self.0.state.lock().unwrap();
        state.starts = starts.filter(|starts| !starts.rows.is_empty());
        state.given += 1;
        state.summed = 0;
        true
    }
}

impl ReferenceImage {
    /// Writes the sums and the snapshot to `<prefix>_reference.f32`,
    /// `<prefix>_diffuse.f32` and `<prefix>_realtime.f32` (when taken): each
    /// `width`, `height` (u32 little-endian) then RGBA f32 a pixel (a sum and
    /// its count of paths; the snapshot's colour), what
    /// `scripts/r2/reference_compare.py` reads. Waits for the GPU: a host's
    /// measurement, not a frame's work. Returns the files written.
    // A measurement's dump on this machine (std-fs-allowed.txt).
    #[allow(clippy::disallowed_methods)]
    pub fn write(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        prefix: &str,
    ) -> std::io::Result<Vec<String>> {
        let mut buffers = vec![("reference", &self.image), ("diffuse", &self.diffuse)];
        buffers.extend(self.snapshot.as_ref().map(|s| ("realtime", s)));
        let mut written = Vec::new();
        for (name, buffer) in buffers {
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Reference dump"),
                size: buffer.size(),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
            queue.submit([encoder.finish()]);
            staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, |r| r.expect("reference dump maps"));
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(std::io::Error::other)?;
            let pixels = (self.size[0] * self.size[1]) as usize * 16;
            let mut bytes = Vec::with_capacity(8 + pixels);
            bytes.extend_from_slice(&self.size[0].to_le_bytes());
            bytes.extend_from_slice(&self.size[1].to_le_bytes());
            bytes.extend_from_slice(
                &staging.slice(..).get_mapped_range().expect("mapped")[..pixels],
            );
            let path = format!("{prefix}_{name}.f32");
            std::fs::write(&path, bytes)?;
            written.push(path);
        }
        Ok(written)
    }
}

impl RenderPass for ReferenceDisplay {
    fn name(&self) -> &'static str {
        "ReferenceDisplay"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn offer(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.io.handle, ReferenceHandle(self.shared.clone()));
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let state = self.shared.state.lock().unwrap();
        // Measured, not shown: the scene colour stays the real-time image.
        let Some(b) = state
            .buffers
            .clone()
            .filter(|_| state.paths > 0 && state.shown())
        else {
            return Ok(());
        };
        let mode = u32::from(state.mode == REFERENCE_DIFFUSE_VIEW);
        drop(state);
        let color = ctx.view(self.io.color);
        write_view(ctx.queue, &self.view, &b, &color, mode);
        let format = color.texture().format();
        if self
            .pipeline
            .as_ref()
            .is_none_or(|(made, _)| *made != format)
        {
            self.pipeline = Some((format, Self::pipeline(ctx.device, &self.layout, format)));
        }
        let pipeline = &self.pipeline.as_ref().expect("made above").1;
        let group = self.shared.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Reference display"),
                layout: &self.layout,
                entries: &[
                    entry(0, &b.image),
                    entry(1, &b.diffuse),
                    entry(2, &self.view),
                ],
            },
        );
        let attachments = [Some(wgpu::RenderPassColorAttachment {
            view: &color,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })];
        let descriptor = wgpu::RenderPassDescriptor {
            label: Some("Reference display"),
            color_attachments: &attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        };
        let mut pass = ctx.begin_render_pass(&descriptor);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }
}
