//! The colour-grading tables the post settings name (`lut_table`).

/// The frame's colour-grading tables, published by whoever loads them
/// ([`GRADING_TABLES`]): one `Rgba16Float` 3D texture, `N` texels wide and high
/// and `N * K` deep, table `k` (counted from 1) in the `k`-th block of depth.
/// A table maps encoded (sRGB) display colour in `[0, 1]` to the same, its
/// first and last texels holding what 0 and 1 become; red runs along x, green
/// along y, blue along z (the order of a `.cube` file's rows).
#[derive(Clone, Debug)]
pub struct GradingTables(pub wgpu::TextureView);

/// The payload the tone map reads the tables from. Without it every table is
/// none.
pub const GRADING_TABLES: helio_core::PayloadContract<GradingTables> =
    helio_core::PayloadContract::new("grading_tables");

/// What the tone map binds while no tables are published: a single texel, which
/// the shader takes for none.
pub(crate) fn no_grading_tables(device: &wgpu::Device) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("PostProcess No Grading Tables"),
        size: wgpu::Extent3d::default(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    texture.create_view(&Default::default())
}
