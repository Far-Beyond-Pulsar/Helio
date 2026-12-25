//! Column types (what a buffer of the frame is) and port types (what a pass
//! needs from one). Ids are strings and sizes, never `TypeId`, so the model is
//! the same across plugins built as separate libraries.

use std::fmt;

/// The pixel format of a texture column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Exact(wgpu::TextureFormat),
    /// The scene colour format the renderer setting chooses.
    SceneColor,
    /// The format of the frame's target.
    Target,
}

/// The size of a texture column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extent {
    /// The internal resolution divided by `.0` (1 is the full one).
    Internal(u32),
    /// The output resolution divided by `.0`.
    Output(u32),
    Absolute(u32, u32),
    /// Sized by its producer (a shadow atlas); the id names who decides.
    Owned(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layers {
    Fixed(u32),
    /// A count a renderer setting holds, so changing it keeps identity.
    Setting(&'static str),
}

/// Meanings a size and format do not tell apart, where reading the wrong
/// source decodes wrongly. A port and a column match only with equal tags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tag {
    Depth,
    Velocity,
    SurfaceId,
    History,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureType {
    pub format: Format,
    pub dim: wgpu::TextureViewDimension,
    pub layers: Layers,
    pub extent: Extent,
    pub samples: u32,
    /// Mip levels, capped at the full chain of the size the graph allocates
    /// ([`Self::FULL_MIPS`]).
    pub mips: u32,
    pub tag: Option<Tag>,
}

impl TextureType {
    pub const FULL_MIPS: u32 = u32::MAX;

    /// A one-layer 2D texture at the internal resolution.
    pub const fn internal(format: wgpu::TextureFormat) -> Self {
        Self {
            format: Format::Exact(format),
            dim: wgpu::TextureViewDimension::D2,
            layers: Layers::Fixed(1),
            extent: Extent::Internal(1),
            samples: 1,
            mips: 1,
            tag: None,
        }
    }

    pub const fn extent(mut self, extent: Extent) -> Self {
        self.extent = extent;
        self
    }

    pub const fn tag(mut self, tag: Tag) -> Self {
        self.tag = Some(tag);
        self
    }
}

/// A nominal row layout, declared by the contract's api crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub id: &'static str,
    pub stride: u64,
}

/// What a column holds. Together with the name, its identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnType {
    Texture(TextureType),
    Buffer(Layout),
    /// A Rust value handed between passes (a bindings table, a TLAS).
    Value {
        id: &'static str,
        size: usize,
        align: usize,
    },
}

/// The signature written into graph files and shown to the user.
impl fmt::Display for ColumnType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Texture(t) => {
                f.write_str("tex<")?;
                match t.format {
                    Format::Exact(format) => write!(f, "{format:?}")?,
                    Format::SceneColor => f.write_str("scene_color")?,
                    Format::Target => f.write_str("target")?,
                }
                match t.extent {
                    Extent::Internal(1) => f.write_str(", internal")?,
                    Extent::Internal(n) => write!(f, ", internal/{n}")?,
                    Extent::Output(1) => f.write_str(", output")?,
                    Extent::Output(n) => write!(f, ", output/{n}")?,
                    Extent::Absolute(w, h) => write!(f, ", {w}x{h}")?,
                    Extent::Owned(id) => write!(f, ", {id}")?,
                }
                if t.dim != wgpu::TextureViewDimension::D2 {
                    write!(f, ", {:?}", t.dim)?;
                }
                match t.layers {
                    Layers::Fixed(1) => {}
                    Layers::Fixed(n) => write!(f, ", layers={n}")?,
                    Layers::Setting(id) => write!(f, ", layers={id}")?,
                }
                if t.samples != 1 {
                    write!(f, ", samples={}", t.samples)?;
                }
                if t.mips == TextureType::FULL_MIPS {
                    f.write_str(", mips=full")?;
                } else if t.mips != 1 {
                    write!(f, ", mips={}", t.mips)?;
                }
                if let Some(tag) = t.tag {
                    write!(f, ", {tag:?}")?;
                }
                f.write_str(">")
            }
            Self::Buffer(layout) => write!(f, "buf<{}:{}>", layout.id, layout.stride),
            Self::Value { id, size, .. } => write!(f, "value<{id}:{size}>"),
        }
    }
}

/// How a pass uses what is bound to a port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Sampled,
    StorageRead,
    StorageWrite,
    StorageReadWrite,
    ColorAttachment,
    DepthAttachment,
    Uniform,
    CopySrc,
    CopyDst,
    /// Read or written by the CPU side of the pass only (values).
    Cpu,
}

impl Access {
    pub fn writes(self) -> bool {
        matches!(
            self,
            Self::StorageWrite
                | Self::StorageReadWrite
                | Self::ColorAttachment
                | Self::DepthAttachment
                | Self::CopyDst
        )
    }

    pub fn is_attachment(self) -> bool {
        matches!(self, Self::ColorAttachment | Self::DepthAttachment)
    }
}

/// What a port accepts. A column satisfies it or the binding is refused.
///
/// A port states the column type it was written against; the rule between the
/// two is [`Self::accepts`]: sampled reads take any format of the same sample
/// class (what a bind group layout checks), everything that goes into a
/// pipeline (storage, attachments) takes the exact format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortType {
    pub ty: ColumnType,
    pub access: Access,
    /// The port reads by UV, so any size will do. Off for `textureLoad` at
    /// screen pixels.
    pub any_extent: bool,
}

impl PortType {
    pub fn accepts(&self, column: &ColumnType) -> Result<(), Mismatch> {
        match (&self.ty, column) {
            (ColumnType::Texture(want), ColumnType::Texture(have)) => {
                let format_ok = want.format == have.format
                    || (self.access == Access::Sampled
                        && sample_class(want.format) == sample_class(have.format));
                if !format_ok {
                    Err(Mismatch::Format)
                } else if want.dim != have.dim || want.samples != have.samples {
                    Err(Mismatch::Shape)
                } else if want.layers != have.layers {
                    Err(Mismatch::Layers)
                } else if !self.any_extent && want.extent != have.extent {
                    Err(Mismatch::Extent)
                } else if want.tag != have.tag {
                    Err(Mismatch::Tag)
                } else {
                    // Mips are allocation detail a view can narrow.
                    Ok(())
                }
            }
            (ColumnType::Buffer(want), ColumnType::Buffer(have)) if want == have => Ok(()),
            (ColumnType::Value { .. }, ColumnType::Value { .. }) if self.ty == *column => Ok(()),
            _ => Err(Mismatch::Kind),
        }
    }
}

/// The class a sampled binding of `format` has. `SceneColor` is always a
/// filterable float.
fn sample_class(format: Format) -> wgpu::TextureSampleType {
    match format {
        Format::SceneColor | Format::Target => wgpu::TextureSampleType::Float { filterable: true },
        Format::Exact(format) => format
            .sample_type(None, None)
            .unwrap_or(wgpu::TextureSampleType::Depth),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mismatch {
    Kind,
    Format,
    Shape,
    Layers,
    Extent,
    Tag,
}
