//! The sun's transmittance through the scene's media at any point: what the
//! clouds above the scene and the smoke in it take from the sun, for whatever
//! the sun lights (a surface, a ray's hit, a froxel of fog, another medium).
//! Surfaces read the per-pixel [`super::SUN_VISIBILITY`], which its publisher
//! folds this into.
//!
//! One texture ([`FORMAT`]) of world-space maps along the sun round the
//! camera, and one frame of their axes (`SunTransmittanceFrame`,
//! [`FRAME_BYTES`]), so a reader binds two things however many media there
//! are. Two parts, each a near and a far cascade side by side:
//!
//! - **High**: the medium above everything (clouds), out to the horizon,
//!   [`HIGH_SIDE`] texels a cascade. It has one writer, which stores whole
//!   texels and the part's axes.
//! - **Low**: the media in the scene (smoke), [`LOW_HALF_METRES`] round the
//!   camera, [`LOW_SIDE`] texels a cascade. It is *drawn*, by any number of
//!   casters: a texel is where the media begin and end along the light and
//!   their whole optical depth, blended by the largest and by the sum
//!   ([`LOW_BLEND`]), so casters come in any order and none knows another.
//!   Whoever owns the suns places its axes and clears it, before the casters.
//!
//! Who takes part:
//!
//! - A caster says so before the graph is built ([`casts`], naming the scene
//!   buffers it lives in): without one the texture has no low part, and in
//!   the frames none of those buffers has a row the part is off.
//! - A writer (the clouds, the low part's owner, a caster) asks for the
//!   [`Maps`] when its node builds ([`request`]).
//! - A reader asks [`current`] when it builds, declares the read and binds
//!   them, or [`stand_in`] when nobody writes: fully lit.

use helio_core::shader::ShaderSnippet;
use helio_feature_api::BuildEnv;

/// Graph keys of the maps (a texture view) and of their frame (a buffer,
/// usable as a uniform and as storage).
pub const MAP: &str = "sun_transmittance_map";
pub const FRAME: &str = "sun_transmittance_frame";

/// The keys a reader declares and binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SunTransmittance {
    pub map: &'static str,
    pub frame: &'static str,
}

pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Bytes of one part's axes (`SunMaps`).
pub const MAPS_BYTES: u64 = 80;
/// Bytes of `SunTransmittanceFrame`: the high part's axes, the low's, and the
/// sphere that holds the high part's media.
pub const FRAME_BYTES: u64 = 2 * MAPS_BYTES + 16;

/// A cascade's side in texels, high and low.
pub const HIGH_SIDE: u32 = 256;
pub const LOW_SIDE: u32 = 512;
/// Half the extents of the low part's near and far cascade, metres.
pub const LOW_HALF_METRES: [f32; 2] = [32.0, 256.0];

/// Marker opting a shader into [`SNIPPET`].
pub const MARKER: &str = "//!use sun_transmittance";
/// `SunTransmittanceFrame`, `sun_transmittance_at` and
/// `sun_transmittance_towards`, for a shader binding `sun_transmittance_map`
/// and `sun_transmittance_frame`.
pub const SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(MARKER, "../shaders/sun_transmittance.wgsl");

/// Marker opting a writer into [`WRITER_SNIPPET`] (with [`MARKER`]).
pub const WRITER_MARKER: &str = "//!use sun_transmittance_writer";
/// For the maps' writers: `sun_maps_placed` (a part's axes round an eye) and,
/// for the low part's casters, `sun_low_position`, `sun_low_point` and
/// `sun_low_texel`.
pub const WRITER_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(WRITER_MARKER, "../shaders/sun_transmittance_writer.wgsl");

/// Where the low part is placed and emptied in [`crate::Slot::Prepare`]:
/// after the sky, whose sun it is, and before every caster.
pub const LOW_MEDIA_ORDER: i32 = 50;

/// How a caster's `sun_low_texel` joins what is drawn: where the media begin
/// and end by the largest, their optical depth by the sum.
pub const LOW_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Max,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};
/// The graph's maps, shared by their writers.
#[derive(Clone, Debug)]
pub struct Maps {
    pub map: wgpu::TextureView,
    pub frame: wgpu::Buffer,
    /// The scene buffers the low part's casters live in; none, no low part.
    pub casters: Vec<&'static str>,
}

impl Maps {
    /// The maps of a graph whose low part's casters live in `casters`.
    pub fn new(device: &wgpu::Device, casters: Vec<&'static str>) -> Self {
        let [width, height] = if casters.is_empty() {
            [2 * HIGH_SIDE, HIGH_SIDE]
        } else {
            [2 * LOW_SIDE, HIGH_SIDE + LOW_SIDE]
        };
        let map = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Sun Transmittance"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        let frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sun Transmittance Frame"),
            size: FRAME_BYTES,
            usage: wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            map,
            frame,
            casters,
        }
    }

    /// Begins a pass drawing into the low part, over what is there: its owner
    /// draws `sun_low_nothing()` first, unblended (an attachment's clear would
    /// take the high part with it).
    pub fn draw_low<'e>(
        &self,
        cmds: &'e mut helio_core::CommandRecorder<'_>,
        label: &str,
    ) -> helio_core::RenderCmds<'e> {
        cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.map,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    /// Limits `pass` to a cascade of the low part (0 the near one).
    pub fn low_viewport(pass: &mut helio_core::RenderCmds<'_>, cascade: u32) {
        let (x, y) = (cascade * LOW_SIDE, HIGH_SIDE);
        let side = LOW_SIDE as f32;
        pass.set_viewport(x as f32, y as f32, side, side, 0.0, 1.0);
        pass.set_scissor_rect(x, y, LOW_SIDE, LOW_SIDE);
    }
}

struct Shared {
    maps: Option<Maps>,
    casters: Vec<&'static str>,
}

fn shared<'e>(env: &'e mut BuildEnv<'_>) -> &'e mut Shared {
    env.shared(|| Shared {
        maps: None,
        casters: Vec::new(),
    })
}

/// Says the graph has a caster in the low part, living in the scene buffers
/// `rows`. Before any node builds (`FeatureRegistrar::prepare`): the maps are
/// made by the first that asks for them.
pub fn casts(env: &mut BuildEnv<'_>, rows: &[&'static str]) {
    let shared = shared(env);
    assert!(
        shared.maps.is_none(),
        "a caster says so before the maps are made"
    );
    for row in rows {
        if !shared.casters.contains(row) {
            shared.casters.push(row);
        }
    }
}

/// Whether any caster is in the graph being built.
pub fn has_casters(env: &mut BuildEnv<'_>) -> bool {
    !shared(env).casters.is_empty()
}

/// The graph's maps, for a writer, and whether this is the first to ask: who
/// is publishes them under [`MAP`] and [`FRAME`] every frame ([`publish`]).
pub fn request(env: &mut BuildEnv<'_>) -> (Maps, bool) {
    let device = env.device;
    let shared = shared(env);
    if let Some(maps) = &shared.maps {
        return (maps.clone(), false);
    }
    let maps = Maps::new(device, shared.casters.clone());
    shared.maps = Some(maps.clone());
    (maps, true)
}

/// Publishes the maps for the frame, as `writer`.
pub fn publish(maps: &Maps, frame: &mut helio_core::ResourceRegistry<'_>, writer: &'static str) {
    frame.write_texture_binding(MAP, &maps.map, writer);
    frame.write_buffer_binding(FRAME, &maps.frame, writer);
}

/// The sun transmittance the nodes built so far write, if any.
pub fn current(env: &mut BuildEnv<'_>) -> Option<SunTransmittance> {
    shared(env).maps.is_some().then_some(SunTransmittance {
        map: MAP,
        frame: FRAME,
    })
}

/// What a reader binds while nobody writes: a 1x1 map and a zeroed frame (no
/// medium: the sun reaches everywhere).
pub fn stand_in(device: &wgpu::Device) -> (wgpu::TextureView, wgpu::Buffer) {
    let map = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("No sun transmittance"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    let frame = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("No sun transmittance frame"),
        size: FRAME_BYTES,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    (map, frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_and_the_contract_agree_on_the_layout() {
        let source = include_str!("../shaders/sun_transmittance_writer.wgsl");
        for (name, value) in [
            ("SUN_HIGH_SIDE", HIGH_SIDE),
            ("SUN_LOW_SIDE", LOW_SIDE),
            ("SUN_LOW_ROW", HIGH_SIDE),
        ] {
            let line = format!("const {name}: f32 = {value}.0;");
            assert!(source.contains(&line), "{line}");
        }
    }
}
