//! Hi-Z (Hierarchical Z) pyramid builder.
//!
//! Built on the GPU each frame, O(1) CPU. Every frame, a
//! still camera's too: what reaches depth changes with neither the camera nor
//! the scene (a mesh's detail arrives, a plant sways), and a pyramid kept from
//! before that hides what is there now, or misses what hides.
//!
//! Level 0 is the frame's depth, read in the compute shader as any texture is.
//! Not copied: a copy of a depth texture costs some cards many times the
//! whole pyramid (0.5 ms of a 2560x1440 frame on an RTX 4090 under Vulkan).
//! Each further level stores the farthest depth in its 2x2
//! footprint — "conservative Hi-Z" — the last texel of an odd-sized level
//! also that of the row or column left over, so every pixel is under a
//! texel at every level. Under the engine's reversed depth
//! (`helio_core::depth`) farthest is the *smallest* value; the shader
//! names its reductions by meaning, not by min/max.
//!
//! The finished pyramid is consumed NEXT FRAME by a kind's occlusion culling
//! (the meshes plugin's, in `Slot::Visibility`; temporal approach: frame N-1
//! depth tests visibility of frame N geometry).
//!
//! The pyramids are graph columns the pass declares as ports
//! ([`HiZPorts`]); it builds mip views and bind groups from them.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Access, Contract, Io, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::{depth, gbuffer};

/// Marker opting a shader into [`HIZ`]. Must appear in the source.
pub const HIZ_MARKER: &str = "//!use helio_hiz";

/// Hi-Z screen-space ray marching, shared by SSR and water — as a
/// `helio-core` shader snippet (see `helio_core::shader::ShaderSnippet`).
///
/// Separate from `helio_core::shader::PRELUDE` because it is only wanted by
/// the passes that march the pyramid, and prepending it everywhere would
/// push every other shader's diagnostics further out of alignment for
/// nothing.
pub const HIZ: &str = include_str!("../shaders/hiz_trace.wgsl");

/// [`helio_core::shader::ShaderSnippet`] for [`HIZ`]. Passed explicitly to
/// `helio_core::shader::resolve_with`/`module_with` by any shader opting in
/// via [`HIZ_MARKER`] — `helio-core` itself never names this snippet.
pub const HIZ_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(HIZ_MARKER, "../shaders/hiz_trace.wgsl");

/// The reduction of one pyramid level into the next (`main_farthest`, `main_nearest`), for a pass
/// that builds a pyramid of a depth of its own at its own point of the frame. Group 0: 0 the
/// uniform `{src_size, dst_size}` (`vec2<u32>` each), 1 the source level, 2 the destination.
/// `main_depth` seeds the first level from a depth texture of its size.
/// Needs the prelude it opts into (`helio_core::shader::module`).
pub const HIZ_REDUCE: &str = include_str!("../shaders/hiz_build.wgsl");

const WORKGROUP_SIZE: u32 = 8;
const MAX_MIP_LEVELS: u32 = 12;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HiZUniforms {
    src_size: [u32; 2],
    dst_size: [u32; 2],
}

/// The frame's pyramids: what the pipeline's Hi-Z node wires.
#[derive(Clone, Copy)]
pub struct HiZPorts {
    depth: Port<Texture>,
    farthest: Port<Texture>,
    /// Absent for a mid-frame pyramid, with the sampler.
    nearest: Option<Port<Texture>>,
    sampler: Option<Port<Value<wgpu::Sampler>>>,
}

fn pyramid_ports(io: &mut Io, farthest: Contract<Texture>, label: &'static str) -> HiZPorts {
    HiZPorts {
        depth: io.read("depth", gbuffer::DEPTH),
        farthest: io.write(label, farthest, Access::StorageReadWrite),
        nearest: None,
        sampler: None,
    }
}

impl Ports for HiZPorts {
    fn declare(io: &mut Io) -> Self {
        let mut ports = pyramid_ports(io, depth::HIZ, "hiz");
        ports.nearest = Some(io.write("hiz_nearest", depth::HIZ_NEAREST, Access::StorageReadWrite));
        ports.sampler = Some(io.publish("hiz_sampler", depth::HIZ_SAMPLER));
        ports
    }
}

/// The levels of one pyramid, each a dispatch: its group reads the level before it, the first
/// the frame's depth.
struct Pyramid {
    texture: wgpu::Texture,
    levels: Vec<wgpu::BindGroup>,
}

pub struct HiZBuildPass {
    decls: Vec<PortDecl>,
    io: HiZPorts,
    name: &'static str,

    layout: wgpu::BindGroupLayout,
    /// Level 0, of either pyramid: nearest and farthest of one texel are the same.
    seed: wgpu::ComputePipeline,
    farthest: wgpu::ComputePipeline,
    nearest: wgpu::ComputePipeline,

    /// Per level the sizes the shader reads, and its workgroups. Both pyramids are of one size.
    sizes: Vec<(wgpu::Buffer, (u32, u32))>,
    /// The depth the pyramids are bound to, and they: the farthest, then the nearest where the
    /// node has one.
    built: Option<(wgpu::Texture, Vec<Pyramid>)>,

    /// Always owned by this pass.
    pub hiz_sampler: Arc<wgpu::Sampler>,
    width: u32,
    height: u32,
}

impl HiZBuildPass {
    /// A farthest-depth pyramid of the frame's depth AS IT STANDS where the node is placed (a kind that
    /// tests what it draws next against what was drawn so far), written to the column of `output` by a
    /// pass called `name`. Built every frame; no nearest pyramid, no sampler.
    pub fn mid_frame(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        name: &'static str,
        output: Contract<Texture>,
    ) -> Self {
        let mut declare = Io::default();
        let io = pyramid_ports(&mut declare, output, output.name);
        Self {
            io,
            decls: declare.into_ports(),
            name,
            ..Self::new(device, queue, width, height)
        }
    }

    /// Declares the ports of [`Self::mid_frame`] into `output`, for the node that adds the pass
    /// beside others of its own.
    pub fn declare_mid_frame(io: &mut Io, output: Contract<Texture>) {
        pyramid_ports(io, output, output.name);
    }

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) -> Self {
        let hiz_sampler = Arc::new(device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("HiZ Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        }));

        let module = helio_core::shader::module(
            device,
            "HiZ Build Shader",
            helio_core::include_wgsl!("../shaders/hiz_build.wgsl"),
        );

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HiZ Level BGL"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("HiZ Level PL"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |label, entry_point| {
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };

        let (decls, io) = HiZPorts::declared(Vec::new());
        Self {
            decls,
            io,
            name: "HiZBuild",
            seed: pipeline("HiZ Depth Pipeline", "main_depth"),
            farthest: pipeline("HiZ Farthest Pipeline", "main_farthest"),
            nearest: pipeline("HiZ Nearest Pipeline", "main_nearest"),
            layout,
            sizes: level_sizes(device, queue, width, height),
            built: None,
            hiz_sampler,
            width,
            height,
        }
    }

    /// One pyramid's groups over `texture`, from the frame's depth.
    fn pyramid(
        &self,
        device: &wgpu::Device,
        depth: &wgpu::Texture,
        texture: wgpu::Texture,
    ) -> Pyramid {
        // XR promotes graph textures to two-layer arrays for multiview attachments. The pyramid is a
        // 2D compute one, so the left eye's layer is bound as a 2D view.
        let level_of = |texture: &wgpu::Texture, level| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("HiZ Level"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: level,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        let mut source = level_of(depth, 0);
        let levels = (0..)
            .zip(&self.sizes)
            .map(|(level, (sizes, _))| {
                let target = level_of(&texture, level);
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("HiZ Level BG"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: sizes.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&source),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&target),
                        },
                    ],
                });
                source = target;
                group
            })
            .collect();
        Pyramid { texture, levels }
    }
}

fn mip_levels(w: u32, h: u32) -> u32 {
    let max_dim = w.max(h);
    (u32::BITS - max_dim.leading_zeros()).max(1)
}

/// Per level of a `width`x`height` pyramid, the uniform of its source's size and its own, and its
/// workgroups. Level 0's source is the depth, of its own size.
fn level_sizes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
) -> Vec<(wgpu::Buffer, (u32, u32))> {
    let size_of = |level: u32| [(width >> level).max(1), (height >> level).max(1)];
    (0..mip_levels(width, height).min(MAX_MIP_LEVELS))
        .map(|level| {
            let dst_size = size_of(level);
            let sizes = HiZUniforms {
                src_size: size_of(level.saturating_sub(1)),
                dst_size,
            };
            // `create_buffer_init` uses mappedAtCreation on WebGPU. Dawn can
            // reject that synchronous mapping under browser resource pressure,
            // so initialize through the queue instead.
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("HiZ Level Sizes"),
                size: std::mem::size_of::<HiZUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buffer, 0, bytemuck::bytes_of(&sizes));
            let [w, h] = dst_size.map(|n| n.div_ceil(WORKGROUP_SIZE));
            (buffer, (w, h))
        })
        .collect()
}

impl RenderPass for HiZBuildPass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        if ctx.resize && (self.width != ctx.width || self.height != ctx.height) {
            self.width = ctx.width.max(1);
            self.height = ctx.height.max(1);
            self.sizes = level_sizes(ctx.device, ctx.queue, self.width, self.height);
            self.built = None;
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let depth = ctx
            .texture(self.io.depth)
            .expect("the frame's depth has a texture");
        let pyramids = [Some(self.io.farthest), self.io.nearest];
        let texture = |port| ctx.texture(port).expect("the graph allocates the pyramid");
        let current = self.built.as_ref().is_some_and(|(from, built)| {
            *from == depth
                && (built.iter().zip(pyramids.into_iter().flatten()))
                    .all(|(pyramid, port)| pyramid.texture == texture(port))
        });
        if !current {
            let built = (pyramids.into_iter().flatten())
                .map(|port| self.pyramid(ctx.device, &depth, texture(port)))
                .collect();
            self.built = Some((depth, built));
        }
        // The nearest pyramid is optional: only SSR and WaterSim's reflections
        // read it, and they declare that before the frame executes.
        let wanted = 1 + usize::from(self.io.nearest.is_some_and(|port| ctx.demanded(port)));
        let (_, pyramids) = self.built.as_ref().expect("built above");
        let reductions = [&self.farthest, &self.nearest];

        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("HiZ Levels"),
            timestamp_writes: None,
        });
        // Level by level: the two pyramids' dispatches of one level wait for the same ones.
        for (level, &(_, (w, h))) in self.sizes.iter().enumerate() {
            for (pyramid, reduction) in pyramids.iter().zip(reductions).take(wanted) {
                pass.set_pipeline(if level == 0 { &self.seed } else { reduction });
                pass.set_bind_group(0, &pyramid.levels[level], &[]);
                pass.dispatch_workgroups(w, h, 1);
            }
        }
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        if let Some(sampler) = self.io.sampler {
            ports.publish(sampler, (*self.hiz_sampler).clone());
        }
    }
}
