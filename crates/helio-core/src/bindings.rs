//! The `wgpu::BindGroupLayoutEntry` shapes passes share. A pass names the
//! binding, the stages that see it and what differs; everything else is the
//! common case (one 2D, single-sampled resource, no array).

use std::num::NonZeroU64;

/// Any binding of `ty`, not an array.
pub const fn entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

/// A buffer of `ty`. `min_size` is the least bytes a bound range must hold,
/// 0 to leave it to the draw-time check.
pub const fn buffer(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
    has_dynamic_offset: bool,
    min_size: u64,
) -> wgpu::BindGroupLayoutEntry {
    entry(
        binding,
        visibility,
        wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size: NonZeroU64::new(min_size),
        },
    )
}

/// A storage buffer.
pub const fn storage(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    let ty = wgpu::BufferBindingType::Storage { read_only };
    buffer(binding, visibility, ty, false, 0)
}

/// A uniform buffer.
pub const fn uniform(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    buffer(
        binding,
        visibility,
        wgpu::BufferBindingType::Uniform,
        false,
        0,
    )
}

/// A sampled 2D texture.
pub const fn texture(
    binding: u32,
    visibility: wgpu::ShaderStages,
    sample_type: wgpu::TextureSampleType,
) -> wgpu::BindGroupLayoutEntry {
    entry(
        binding,
        visibility,
        wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
    )
}

/// A 2D storage texture the shader only writes.
pub const fn storage_texture(
    binding: u32,
    visibility: wgpu::ShaderStages,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    entry(
        binding,
        visibility,
        wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
    )
}

/// A sampler.
pub const fn sampler(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::SamplerBindingType,
) -> wgpu::BindGroupLayoutEntry {
    entry(binding, visibility, wgpu::BindingType::Sampler(ty))
}

#[cfg(test)]
mod tests {
    use super::*;

    const STAGES: wgpu::ShaderStages = wgpu::ShaderStages::COMPUTE;

    /// The entry a pass would write out by hand: each helper must be exactly it.
    fn written(ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: STAGES,
            ty,
            count: None,
        }
    }

    fn written_buffer(
        ty: wgpu::BufferBindingType,
        has_dynamic_offset: bool,
        min_binding_size: Option<wgpu::BufferSize>,
    ) -> wgpu::BindGroupLayoutEntry {
        written(wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size,
        })
    }

    #[test]
    fn buffers() {
        let uniform_ty = wgpu::BufferBindingType::Uniform;
        assert_eq!(uniform(3, STAGES), written_buffer(uniform_ty, false, None));
        for read_only in [false, true] {
            assert_eq!(
                storage(3, STAGES, read_only),
                written_buffer(wgpu::BufferBindingType::Storage { read_only }, false, None)
            );
        }
        assert_eq!(
            buffer(3, STAGES, uniform_ty, true, 16),
            written_buffer(uniform_ty, true, wgpu::BufferSize::new(16))
        );
    }

    #[test]
    fn textures_and_samplers() {
        let sample_type = wgpu::TextureSampleType::Uint;
        assert_eq!(
            texture(3, STAGES, sample_type),
            written(wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            })
        );
        let format = wgpu::TextureFormat::Rgba16Float;
        assert_eq!(
            storage_texture(3, STAGES, format),
            written(wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format,
                view_dimension: wgpu::TextureViewDimension::D2,
            })
        );
        let filtering = wgpu::SamplerBindingType::Filtering;
        assert_eq!(
            sampler(3, STAGES, filtering),
            written(wgpu::BindingType::Sampler(filtering))
        );
    }
}
