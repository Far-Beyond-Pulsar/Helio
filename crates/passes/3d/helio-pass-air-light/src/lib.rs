//! The light that reaches the air from all sides
//! (`helio_frame_api::air_light`): one compute pass over the view's coarse
//! volume, from the frame's sky (or its ambient light without one), mixed
//! towards what a source knows of the scene around each cell.
//!
//! A medium's request adds it to the graph, before the medium; it runs only
//! in the frames one of the media that asked is there. What is lit by it
//! (fog, smoke) and what feeds it (the sky, a source) are frame contracts.

use helio_core::gpu_cache::GpuCache;
use helio_core::graph::ports::{Buffer, Contract, Io, Port, PortDecl, Texture, Value};
use helio_core::graph::SceneContent;
use helio_core::render_environment::{RenderEnvironment, ENVIRONMENT};
use helio_core::{PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_feature_api::{Feature, FeatureRegistrar};
use helio_frame_api::air_light::{self, Readers, RegisterAirLight, SIZE, VOLUME};
use helio_frame_api::lighting::sky;
use helio_frame_api::media;

/// The source port of a graph with no source: nothing writes its column, so
/// the pass reads a blank that answers for nothing.
const NO_SOURCE: Contract<Texture> = {
    let mut contract = VOLUME;
    contract.name = "air_light_source";
    contract
};

#[derive(Clone, Copy)]
struct AirLightPorts {
    environment: Port<Value<RenderEnvironment>>,
    sky_frame: Port<Buffer>,
    sky_table: Port<Buffer>,
    source: Port<Texture>,
    volume: Port<Texture>,
}

impl AirLightPorts {
    /// The ports of a pass mixed towards `source`: chosen when the graph
    /// builds (this pass is added by a medium's request, not from the graph
    /// file).
    fn declare(io: &mut Io, source: Contract<Texture>) -> Self {
        Self {
            environment: io.host("render_environment", ENVIRONMENT),
            sky_frame: io.optional("sky_frame", sky::SKY_FRAME),
            sky_table: io.optional("sky_table", sky::SKY_TABLE),
            source: io.optional("air_light_source", source),
            volume: io.publish("air_light", VOLUME),
        }
    }
}

/// Fills [`VOLUME`].
pub struct AirLightPass {
    decls: Vec<PortDecl>,
    io: AirLightPorts,
    readers: Readers,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    /// The ambient light without a sky (`Environment`), and the values last
    /// written.
    environment: wgpu::Buffer,
    written: Option<[f32; 4]>,
    volume: Option<wgpu::TextureView>,
    cache: GpuCache,
}

impl AirLightPass {
    /// The pass for `readers`, mixed towards the volume `source` if any.
    pub fn new(device: &wgpu::Device, readers: Readers, source: Option<Contract<Texture>>) -> Self {
        let mut declare = Io::default();
        let io = AirLightPorts::declare(&mut declare, source.unwrap_or(NO_SOURCE));
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let buffer_type = |ty, bytes| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: std::num::NonZeroU64::new(bytes),
        };
        let uniform = wgpu::BufferBindingType::Uniform;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Air Light"),
            entries: &[
                entry(
                    0,
                    buffer_type(wgpu::BufferBindingType::Storage { read_only: true }, 0),
                ),
                entry(1, buffer_type(uniform, 16)),
                entry(2, buffer_type(uniform, sky::SKY_FRAME_BYTES)),
                entry(3, buffer_type(uniform, sky::SKY_TABLE_BYTES)),
                entry(
                    4,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                ),
                entry(
                    5,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: air_light::FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                ),
            ],
        });
        let shader = helio_core::shader::module_with(
            device,
            "Air Light",
            helio_core::include_wgsl!("../shaders/air_light.wgsl"),
            &[
                media::SNIPPET,
                air_light::SNIPPET,
                sky::SKY_SNIPPET,
                sky::SKY_TABLE_SNIPPET,
                sky::SURFACE_AMBIENT_SNIPPET,
            ],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Air Light"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Air Light"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("cs_air_light"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let environment = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Air Light Environment"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            decls: declare.into_ports(),
            io,
            readers,
            layout,
            pipeline,
            environment,
            written: None,
            volume: None,
            cache: GpuCache::new(),
        }
    }
}

impl RenderPass for AirLightPass {
    fn name(&self) -> &'static str {
        "AirLight"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, scene: &mut SceneContent<'_>) -> bool {
        self.readers.live(scene)
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.volume = None;
        self.cache = GpuCache::new();
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let environment = ctx.value(self.io.environment);
        let [r, g, b] = environment
            .ambient_color
            .map(|c| c * environment.ambient_intensity);
        let ambient = [r, g, b, 0.0];
        if self.written != Some(ambient) {
            helio_core::upload::write_buffer(
                ctx.queue,
                &self.environment,
                0,
                bytemuck::cast_slice(&ambient),
            );
            self.written = Some(ambient);
        }
        let sky_frame = ctx.buffer(self.io.sky_frame);
        let sky_table = ctx.buffer(self.io.sky_table);
        let source = ctx.view(self.io.source);
        let volume = self
            .volume
            .get_or_insert_with(|| air_light::volume(ctx.device, "Air Light"))
            .clone();
        self.cache.end_frame();
        let bound = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Air Light"),
                layout: &self.layout,
                entries: &[
                    bound(0, ctx.camera.as_entire_binding()),
                    bound(1, self.environment.as_entire_binding()),
                    bound(2, sky_frame.as_entire_binding()),
                    bound(3, sky_table.as_entire_binding()),
                    bound(4, wgpu::BindingResource::TextureView(&source)),
                    bound(5, wgpu::BindingResource::TextureView(&volume)),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Air Light"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipeline);
        pass.dispatch_workgroups(
            SIZE[0].div_ceil(4),
            SIZE[1].div_ceil(4),
            SIZE[2].div_ceil(4),
        );
        drop(pass);
        ctx.publish_view(self.io.volume, &volume);
        Ok(())
    }
}

/// The air's light as a feature: who fills the volume, where a medium asks.
pub struct AirLightFeature;

impl Feature for AirLightFeature {
    fn id(&self) -> &'static str {
        "helio.air_light"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<AirLightPass>();
        registrar.air_light(std::sync::Arc::new(|build, readers, source| {
            let pass = AirLightPass::new(build.env.device, readers.clone(), source);
            build.graph.add_pass(Box::new(pass));
            Ok(())
        }));
    }
}
