//! The nodes every graph has: where a frame starts and ends, and the resource
//! nodes (transient and persistent textures, persistent buffers).

use helio_core::graph::ports::{Extent, Io};
use wgpu::TextureFormat;

use crate::resources::{
    persistent_buffer_port, persistent_texture_port, transient_port, PersistentBufferPass,
    PersistentTextureDesc, PersistentTexturePass, TransientTexturePass,
};
use helio_feature_api::{NodeBuild, NodeDescriptor, NodeRegistry};

pub const ON_FRAME_START: &str = "core.on_frame_start";
pub const OUTPUT: &str = "core.output";
pub const TEXTURE: &str = "core.texture";
pub const DEPTH: &str = "core.depth";
pub const PERSISTENT_TEXTURE: &str = "core.persistent_texture";
pub const PERSISTENT_BUFFER: &str = "core.persistent_buffer";

const FORMATS: &[TextureFormat] = &[
    TextureFormat::Rgba16Float,
    TextureFormat::Rgba8Unorm,
    TextureFormat::Rgba8UnormSrgb,
    TextureFormat::Rg16Float,
    TextureFormat::R16Float,
    TextureFormat::R32Float,
    TextureFormat::R32Uint,
    TextureFormat::R8Unorm,
];
const FORMAT_NAMES: &[&str] = &[
    "rgba16float",
    "rgba8unorm",
    "rgba8unorm_srgb",
    "rg16float",
    "r16float",
    "r32float",
    "r32uint",
    "r8unorm",
];
const SIZES: &[&str] = &["internal", "half", "quarter", "output"];
const EXTENTS: &[Extent] = &[
    Extent::Internal(1),
    Extent::Internal(2),
    Extent::Internal(4),
    Extent::Output(1),
];

/// What a resource node's parameters say.
struct Params {
    name: String,
    format: TextureFormat,
    extent: Extent,
}

fn name_param(io: &mut Io, default: &'static str) -> String {
    io.text("name", "Name", default)
}

fn extent_param(io: &mut Io) -> Extent {
    EXTENTS[io.choice("size", "Size", SIZES, 0)]
}

fn format_param(io: &mut Io) -> TextureFormat {
    FORMATS[io.choice("format", "Format", FORMAT_NAMES, 0)]
}

fn declare_texture(io: &mut Io) -> Params {
    let name = name_param(io, "my_texture");
    let params = Params {
        format: format_param(io),
        extent: extent_param(io),
        name,
    };
    if !params.name.trim().is_empty() {
        transient_port(io, &params.name, params.format, params.extent, false);
    }
    params
}

fn declare_depth(io: &mut Io) -> Params {
    let name = name_param(io, "my_depth");
    let params = Params {
        format: TextureFormat::Depth32Float,
        extent: extent_param(io),
        name,
    };
    if !params.name.trim().is_empty() {
        transient_port(io, &params.name, params.format, params.extent, true);
    }
    params
}

fn declare_persistent_texture(io: &mut Io) -> Params {
    let name = name_param(io, "history_color");
    let params = Params {
        format: format_param(io),
        extent: extent_param(io),
        name,
    };
    if !params.name.trim().is_empty() {
        persistent_texture_port(io, &params.name, params.format, params.extent);
    }
    params
}

fn declare_persistent_buffer(io: &mut Io) -> (String, i64) {
    let name = name_param(io, "my_buffer");
    let size = io.int("size_bytes", "Size (bytes)", (4, 1 << 30), 65536);
    if !name.trim().is_empty() {
        persistent_buffer_port(io, &name);
    }
    (name, size)
}

/// Runs a node's declaration against its parameters, for its build.
fn read<T>(build: &NodeBuild<'_, '_>, declare: impl Fn(&mut Io) -> T) -> T {
    let mut io = Io::with_params(helio_feature_api::param_values(build.params));
    declare(&mut io)
}

fn named(name: &str) -> Result<(), String> {
    if name.trim().is_empty() {
        return Err("a resource needs a name".into());
    }
    Ok(())
}

pub fn register(registry: &mut NodeRegistry) {
    registry.register(NodeDescriptor::new(
        ON_FRAME_START,
        "On Frame Start",
        "Graph",
        "Where a frame begins. Every pass that executes is chained from here, in the order the flow wires give.",
        |_| Ok(()),
    ));

    registry.register(NodeDescriptor::new(
        OUTPUT,
        "Output",
        "Graph",
        "The end of the frame: the last pass in the chain flows into it.",
        |_| Ok(()),
    ));

    registry.register(
        NodeDescriptor::new(
            TEXTURE,
            "Texture",
            "Resources",
            "A colour texture the graph allocates and recycles between passes.",
            |build| {
                let params = read(build, declare_texture);
                named(&params.name)?;
                build.graph.add_pass(Box::new(TransientTexturePass::new(
                    &params.name,
                    params.format,
                    params.extent,
                    false,
                )));
                Ok(())
            },
        )
        .with_declare(|io| {
            declare_texture(io);
        }),
    );

    registry.register(
        NodeDescriptor::new(
            DEPTH,
            "Depth Texture",
            "Resources",
            "A depth texture the graph allocates and recycles between passes.",
            |build| {
                let params = read(build, declare_depth);
                named(&params.name)?;
                build.graph.add_pass(Box::new(TransientTexturePass::new(
                    &params.name,
                    params.format,
                    params.extent,
                    true,
                )));
                Ok(())
            },
        )
        .with_declare(|io| {
            declare_depth(io);
        }),
    );

    registry.register(
        NodeDescriptor::new(
            PERSISTENT_TEXTURE,
            "Persistent Texture",
            "Resources",
            "A texture kept across frames (history, accumulation, feedback). Survives graph rebuilds at the same size.",
            |build| {
                let params = read(build, declare_persistent_texture);
                named(&params.name)?;
                let (iw, ih) = build.env.internal_size();
                let (width, height) = match params.extent {
                    Extent::Internal(d) => (iw / d, ih / d),
                    _ => (build.env.frame.width, build.env.frame.height),
                };
                let desc = PersistentTextureDesc {
                    width: width.max(1),
                    height: height.max(1),
                    format: params.format,
                    extent: params.extent,
                };
                build.graph.add_pass(Box::new(PersistentTexturePass::new(
                    build.env.device,
                    &params.name,
                    desc,
                )));
                Ok(())
            },
        )
        .with_declare(|io| {
            declare_persistent_texture(io);
        }),
    );

    registry.register(
        NodeDescriptor::new(
            PERSISTENT_BUFFER,
            "Persistent Buffer",
            "Resources",
            "A GPU buffer kept across frames (counters, particle state, accumulators). Survives graph rebuilds at the same size.",
            |build| {
                let (name, size) = read(build, declare_persistent_buffer);
                named(&name)?;
                let size = u64::try_from(size).map_err(|_| "buffer size must not be negative")?;
                build.graph.add_pass(Box::new(PersistentBufferPass::new(
                    build.env.device,
                    &name,
                    size,
                )));
                Ok(())
            },
        )
        .with_declare(|io| {
            declare_persistent_buffer(io);
        }),
    );
}
