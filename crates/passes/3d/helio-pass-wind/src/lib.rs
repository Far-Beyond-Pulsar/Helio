//! The frame's wind (`helio_frame_api::wind`): one dispatch a frame that says
//! where the gusts are, from what the owner of the level's wind last said of
//! them and the time since.
//!
//! The first reader's request adds it to the graph; it runs only while the
//! level has a wind. Without one its readers read zeros: still air.

use helio_core::gpu_cache::GpuCache;
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl};
use helio_core::graph::SceneContent;
use helio_core::{PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_feature_api::{Feature, FeatureRegistrar};
use helio_frame_api::wind::{self, RegisterWind, WindFrame, WindRow};

/// Writes [`wind::FRAME`].
pub struct WindPass {
    decls: Vec<PortDecl>,
    level: Port<Buffer>,
    out: Port<Buffer>,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    frame: wgpu::Buffer,
    wind: wgpu::Buffer,
    heard: wgpu::Buffer,
    cache: GpuCache,
}

impl WindPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let mut io = Io::default();
        let level = io.scene(wind::LEVEL);
        let out = io.publish(wind::FRAME.name, wind::FRAME);
        let entry = |binding, ty, bytes| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(bytes),
            },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let entries = [
            entry(0, storage(true), size_of::<WindRow>() as u64),
            entry(
                1,
                wgpu::BufferBindingType::Uniform,
                size_of::<WindFrame>() as u64,
            ),
            entry(2, storage(false), wind::FRAME_BYTES),
            entry(3, storage(false), HEARD_BYTES),
        ];
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Wind"),
            entries: &entries,
        });
        let shader = helio_core::shader::module_with(
            device,
            "Wind",
            helio_core::include_wgsl!("../shaders/wind.wgsl"),
            &[wind::SNIPPET, wind::RESOLVE_SNIPPET],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Wind"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Wind"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("cs_wind"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            decls: io.into_ports(),
            level,
            out,
            layout,
            pipeline,
            frame: buffer(
                "Wind Frame",
                size_of::<WindFrame>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            wind: buffer(
                "Frame Wind",
                wind::FRAME_BYTES,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_SRC,
            ),
            heard: buffer("Wind Heard", HEARD_BYTES, wgpu::BufferUsages::STORAGE),
            cache: GpuCache::new(),
        }
    }
}

/// Bytes of the shader's `Heard`.
const HEARD_BYTES: u64 = 8;

impl RenderPass for WindPass {
    fn name(&self) -> &'static str {
        "Wind"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, scene: &mut SceneContent<'_>) -> bool {
        scene.holds_rows(wind::LEVEL.name())
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.cache = GpuCache::new();
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let frame = WindFrame::new(ctx.world_origin, ctx.time, ctx.time_delta);
        helio_core::upload::write_buffer(ctx.queue, &self.frame, 0, bytemuck::bytes_of(&frame));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(level) = ctx.rows(self.level) else {
            return Ok(());
        };
        let level = level.buffer.clone();
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Wind"),
                layout: &self.layout,
                entries: &[
                    bound(0, &level),
                    bound(1, &self.frame),
                    bound(2, &self.wind),
                    bound(3, &self.heard),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Wind"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipeline);
        pass.dispatch_workgroups(1, 1, 1);
        drop(pass);
        ctx.publish_buffer(self.out, &self.wind);
        Ok(())
    }
}

fn bound(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// The frame's wind as a feature: who writes it, where a reader asks.
pub struct WindFeature;

impl Feature for WindFeature {
    fn id(&self) -> &'static str {
        "helio.wind"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<WindPass>();
        registrar.wind(std::sync::Arc::new(|build| {
            let pass = WindPass::new(build.env.device);
            build.graph.add_pass(Box::new(pass));
            Ok(())
        }));
    }
}
