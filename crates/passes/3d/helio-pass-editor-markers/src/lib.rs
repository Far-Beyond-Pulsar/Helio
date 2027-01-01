//! The editor's markers: a presence avatar for each marker the host published
//! ([`helio_frame_api::editor_markers`]), drawn inside the scene over the final
//! image. In a shared editing session the markers are the other participants'
//! viewport cameras.
//!
//! One pass, [`EditorMarkersPass`], in the Display slot (editor only). Each marker
//! is four parts, in the participant's colour:
//!
//! - **The head** is a translucent hologram head (skull, jaw, nose, eye sockets,
//!   ears, neck) as a signed distance field sphere-traced inside its bounding
//!   quad: an exact silhouette at any size, a true depth per pixel, four taps
//!   and a soft fringe for anti-aliasing (the final image has none after it).
//!   Frost white drawn toward the colour, rim-lit by a fresnel term, with a wire
//!   grid (rings and meridians) computed from the object-space position.
//! - **The view plane** is the participant's viewport: a 16:9 rectangle 1.2 m in
//!   front of the head, about 1 m wide, a translucent fill with a faint grid and
//!   scanlines and a two pixel border. It is intersected analytically per pixel
//!   (its footprint sets the edge's anti-aliasing), so its edge is exact.
//! - **The laser** runs from the plane's centre along the look direction, about
//!   7 m, fading out, a thin core with a soft glow. The vertex stage marches it
//!   against the scene's depth (24 samples and a 5 step bisection) and ends it,
//!   with a dot, where the scene stops it.
//! - **The tag** is a billboard of constant pixel size above the head: the name
//!   as glowing text in the colour with a soft dark halo, no pill, in the engine's
//!   one on-screen font (the debug overlay's atlas, one font texel to two pixels).
//!
//! The scene's depth dims what it hides ([`shaders/editor_markers.wgsl`]), as the
//! selection outline does: occluded parts and tags stay readable.
//!
//! How others do it: another engine's editor draws other users' viewports as
//! proxy actors (a mesh, a screen quad and a billboard text component) in its
//! overlay layer, and Unity's scene view draws camera gizmos and handle labels
//! the same way. Triangle proxies need an anti-aliasing resolve of their own after
//! the temporal one; these parts are analytic (a field, a plane, a segment, a
//! font), so they need none, and a marker costs four quads rather than meshes.
//!
//! What it costs: at most [`helio_frame_api::editor_markers::MAX_MARKERS`]
//! markers, four instanced quads each. The head's trace runs only on pixels
//! inside its bounding quad (about 4 taps of up to 56 field evaluations); the plane
//! and the laser are a few arithmetic operations per pixel of their own quads; the tag a
//! few texture loads. The parts of a marker draw far to near of the eye, then the
//! next marker. All stop outside the editor (`RenderPass::set_editor_mode`) and
//! while the host publishes no markers. The pass writes nothing to disk and uploads
//! only what changed.

pub mod feature;
pub use feature::EditorMarkersFeature;

use helio_core::graph::host;
use helio_core::graph::ports::{Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    DescriptorContext, PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::editor_markers::{label_glyphs, EditorMarkers, EDITOR_MARKERS, MAX_MARKERS};

/// One marker as the shader reads it (`Marker` in `editor_markers.wgsl`),
/// 96 bytes: position and label length, the camera's axes (its right, up and
/// back) and tint, then the label four characters a word.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMarker {
    pub position: [f32; 3],
    pub label_len: u32,
    pub right: [f32; 3],
    pub color: u32,
    pub up: [f32; 3],
    pub pad0: u32,
    pub back: [f32; 3],
    pub pad1: u32,
    pub label: [u32; 8],
}

/// The shader's `Params`: the output size, whether the shader encodes sRGB
/// itself, the marker count.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuParams {
    viewport: [f32; 2],
    encode: u32,
    count: u32,
}

impl GpuMarker {
    /// The row for a marker at `frame_position` (frame space), looking along
    /// `yaw` and `pitch` as the editor's viewport camera turns (yaw about +Y,
    /// 0 down -Z; pitch up from the horizon).
    pub fn new(frame_position: [f32; 3], yaw: f32, pitch: f32, color: u32, label: &str) -> Self {
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let forward = [sy * cp, sp, -cy * cp];
        let right = [cy, 0.0, sy];
        // up = right x forward
        let up = [
            right[1] * forward[2] - right[2] * forward[1],
            right[2] * forward[0] - right[0] * forward[2],
            right[0] * forward[1] - right[1] * forward[0],
        ];
        let glyphs = label_glyphs(label);
        let mut words = [0u32; 8];
        for (i, glyph) in glyphs.iter().enumerate() {
            words[i / 4] |= u32::from(*glyph) << ((i % 4) * 8);
        }
        Self {
            position: frame_position,
            label_len: glyphs.len() as u32,
            right,
            color: color & 0x00FF_FFFF,
            up,
            pad0: 0,
            back: [-forward[0], -forward[1], -forward[2]],
            pad1: 0,
            label: words,
        }
    }
}

/// The rows to draw for `markers` seen from `eye` (frame space) with the
/// frame's `origin` (world): the nearest [`MAX_MARKERS`], far to near, so the
/// nearer one draws over the farther.
pub fn marker_rows(markers: &EditorMarkers, origin: [f64; 3], eye: [f32; 3]) -> Vec<GpuMarker> {
    let mut rows: Vec<(f32, GpuMarker)> = markers
        .0
        .iter()
        .map(|marker| {
            let position = [
                (marker.position[0] - origin[0]) as f32,
                (marker.position[1] - origin[1]) as f32,
                (marker.position[2] - origin[2]) as f32,
            ];
            let d = [
                position[0] - eye[0],
                position[1] - eye[1],
                position[2] - eye[2],
            ];
            (
                d[0] * d[0] + d[1] * d[1] + d[2] * d[2],
                GpuMarker::new(
                    position,
                    marker.yaw,
                    marker.pitch,
                    marker.color,
                    &marker.label,
                ),
            )
        })
        .collect();
    // Nearest first, to keep the nearest when there are too many ...
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    rows.truncate(MAX_MARKERS);
    // ... then far to near, the order they blend in.
    rows.reverse();
    rows.into_iter().map(|(_, row)| row).collect()
}

/// What [`EditorMarkersPass`] reads and draws over.
#[derive(Clone, Copy)]
pub struct EditorMarkersPorts {
    markers: Opt<Value<EditorMarkers>>,
    depth: Port<Texture>,
    target: Port<Texture>,
}

impl Ports for EditorMarkersPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            markers: io.payload(EDITOR_MARKERS),
            depth: io.host("depth", host::DEPTH),
            target: io.host_target("target", host::TARGET),
        }
    }
}

/// Draws the editor's markers over the final image.
pub struct EditorMarkersPass {
    decls: Vec<PortDecl>,
    io: EditorMarkersPorts,
    editor: bool,
    head_pipeline: wgpu::RenderPipeline,
    plane_pipeline: wgpu::RenderPipeline,
    laser_pipeline: wgpu::RenderPipeline,
    tag_pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: Option<wgpu::BindGroup>,
    bind_group_key: Option<(wgpu::Buffer, wgpu::TextureView)>,
    markers: wgpu::Buffer,
    params: wgpu::Buffer,
    font: wgpu::TextureView,
    /// What the buffers hold, to upload only a change.
    rows: Vec<GpuMarker>,
    /// The eye (frame space) the rows were ordered for: the parts of a marker
    /// draw far to near of it.
    eye: [f32; 3],
    uploaded_params: GpuParams,
    /// Whether the shader encodes sRGB (the target stores colour as is).
    encode: bool,
    /// The size of the final image the markers draw into.
    output: [u32; 2],
}

impl EditorMarkersPass {
    /// `target_format` and `output`: the format and size of `ctx.target`, the
    /// final image.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        output: [u32; 2],
    ) -> Self {
        let shader = helio_core::shader::module(
            device,
            "Editor Markers Shader",
            helio_core::include_wgsl!("../shaders/editor_markers.wgsl"),
        );
        let both = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: both,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: both,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Editor Markers BGL"),
            // 0: the camera, 1: the markers, 2: the font, 3: the scene's depth, 4: the params.
            entries: &[
                storage(0),
                storage(1),
                texture(2),
                texture(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: both,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Editor Markers PL"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = |label, vs, fs| {
            helio_core::shader::create_render_pipeline(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vs),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fs),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_format,
                            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let head_pipeline = pipeline("Editor Markers Head", "vs_head", "fs_head");
        let plane_pipeline = pipeline("Editor Markers View Plane", "vs_plane", "fs_plane");
        let laser_pipeline = pipeline("Editor Markers Laser", "vs_laser", "fs_laser");
        let tag_pipeline = pipeline("Editor Markers Tag", "vs_tag", "fs_tag");
        let font = helio_pass_debug_overlay::create_font_texture(device, queue)
            .create_view(&wgpu::TextureViewDescriptor::default());
        let markers = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Editor Markers"),
            size: (MAX_MARKERS * std::mem::size_of::<GpuMarker>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Editor Markers Params"),
            size: std::mem::size_of::<GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (decls, io) = EditorMarkersPorts::declared(Vec::new());
        Self {
            decls,
            io,
            editor: false,
            head_pipeline,
            plane_pipeline,
            laser_pipeline,
            tag_pipeline,
            bind_group_layout,
            bind_group: None,
            bind_group_key: None,
            markers,
            params,
            font,
            rows: Vec::new(),
            eye: [0.0; 3],
            uploaded_params: GpuParams::default(),
            encode: !helio_core::output::takes_linear(target_format),
            output,
        }
    }

    /// Whether `eye` is on the side of the head the camera looks toward.
    fn eye_in_front(row: &GpuMarker, eye: [f32; 3]) -> bool {
        let d = [
            eye[0] - row.position[0],
            eye[1] - row.position[1],
            eye[2] - row.position[2],
        ];
        d[0] * row.back[0] + d[1] * row.back[1] + d[2] * row.back[2] < 0.0
    }

    fn idle(&self) -> bool {
        !self.editor || self.rows.is_empty()
    }
}

impl RenderPass for EditorMarkersPass {
    fn name(&self) -> &'static str {
        "EditorMarkers"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn set_editor_mode(&mut self, enabled: bool) {
        self.editor = enabled;
    }

    /// A member while the editor publishes at least one marker: the same
    /// payload `prepare` reads, so the pass joins on the frame the first
    /// marker is published. It writes no graph resource; it only draws over
    /// the final image.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.editor
            && scene
                .scene_buffers()
                .and_then(|buffers| buffers.payload(&EDITOR_MARKERS))
                .is_some_and(|markers| !markers.0.is_empty())
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let published = if self.editor {
            ctx.ports.try_value(self.io.markers)
        } else {
            None
        };
        let eye = ctx.camera_data.position_near;
        let rows = published.as_deref().map_or_else(Vec::new, |markers| {
            marker_rows(
                markers,
                ctx.world_origin.to_array(),
                [eye[0], eye[1], eye[2]],
            )
        });
        self.eye = [eye[0], eye[1], eye[2]];
        let params = GpuParams {
            // The target's size: `ctx.width` is the render resolution, smaller
            // than the final image when it is upscaled.
            viewport: [self.output[0] as f32, self.output[1] as f32],
            encode: u32::from(self.encode),
            count: rows.len() as u32,
        };
        if rows != self.rows {
            if !rows.is_empty() {
                ctx.write_buffer(&self.markers, 0, bytemuck::cast_slice(&rows));
            }
            self.rows = rows;
        }
        if params != self.uploaded_params {
            ctx.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
            self.uploaded_params = params;
        }
        Ok(())
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        if self.idle() {
            return None;
        }
        let target = ctx.ports.view(self.io.target);
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Editor Markers"),
            color_attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if self.idle() {
            return Ok(());
        }
        let key = (ctx.camera.clone(), ctx.view(self.io.depth));
        if self.bind_group_key.as_ref() != Some(&key) {
            self.bind_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Editor Markers BG"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: key.0.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.markers.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.font),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&key.1),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.params.as_entire_binding(),
                    },
                ],
            }));
            self.bind_group_key = Some(key);
        }
        let Some(mut rp) = ctx.render_cmds() else {
            return Ok(());
        };
        rp.set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
        for (i, row) in self.rows.iter().enumerate() {
            let i = i as u32;
            // The view plane and the laser lie in front of the head: seen from
            // the front they are nearer than it, from behind they are farther.
            let from_front = Self::eye_in_front(row, self.eye);
            let order = if from_front {
                [
                    &self.head_pipeline,
                    &self.plane_pipeline,
                    &self.laser_pipeline,
                ]
            } else {
                [
                    &self.laser_pipeline,
                    &self.plane_pipeline,
                    &self.head_pipeline,
                ]
            };
            for pipeline in order {
                rp.set_pipeline(pipeline);
                // The head is a 20 x 14 sphere of triangles (1680 vertices);
                // the plane and the laser are one quad each.
                let verts = if std::ptr::eq(pipeline, &self.head_pipeline) {
                    1680
                } else {
                    6
                };
                rp.draw(0..verts, i..i + 1);
            }
            rp.set_pipeline(&self.tag_pipeline);
            rp.draw(0..6, i..i + 1);
        }
        Ok(())
    }

    fn on_resize(&mut self, _device: &wgpu::Device, size: helio_core::RenderSize) {
        self.output = size.output;
        self.bind_group = None;
        self.bind_group_key = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_frame_api::editor_markers::EditorMarker;

    /// The editor markers' program is valid WGSL once the prelude is resolved
    /// (validated without a device).
    #[test]
    fn the_markers_shader_validates() {
        let resolved = helio_core::shader::resolve(include_str!("../shaders/editor_markers.wgsl"));
        let module = naga::front::wgsl::parse_str(&resolved)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&resolved)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }

    /// The row is what the shader's `Marker` is (96 bytes: three vec3 + u32
    /// pairs and eight label words), and the params one vec4.
    #[test]
    fn the_rows_match_the_shader() {
        assert_eq!(std::mem::size_of::<GpuMarker>(), 96);
        assert_eq!(std::mem::size_of::<GpuParams>(), 16);
    }

    #[test]
    fn a_camera_looks_down_minus_z_at_yaw_zero_and_its_axes_are_orthonormal() {
        let row = GpuMarker::new([0.0; 3], 0.0, 0.0, 0xFF3E63DD, "Ada");
        assert!(
            (row.back[2] - 1.0).abs() < 1e-6,
            "back is +Z for a camera looking down -Z"
        );
        assert!((row.right[0] - 1.0).abs() < 1e-6);
        assert!((row.up[1] - 1.0).abs() < 1e-6);
        assert_eq!(row.color, 0x3E63DD);
        assert_eq!(row.label_len, 3);
        assert_eq!(row.label[0] & 0xFF, u32::from(b'A'));
        let turned = GpuMarker::new([0.0; 3], 0.7, 0.4, 0, "");
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        assert!(dot(turned.right, turned.up).abs() < 1e-5);
        assert!(dot(turned.right, turned.back).abs() < 1e-5);
        assert!(dot(turned.up, turned.back).abs() < 1e-5);
        assert!((dot(turned.up, turned.up) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn the_nearest_markers_are_kept_and_drawn_far_to_near() {
        let markers = EditorMarkers(
            (0..40)
                .map(|i| EditorMarker {
                    id: i,
                    position: [i as f64, 0.0, 0.0],
                    yaw: 0.0,
                    pitch: 0.0,
                    color: 0,
                    label: String::new(),
                })
                .collect(),
        );
        let rows = marker_rows(&markers, [0.0; 3], [0.0; 3]);
        assert_eq!(rows.len(), MAX_MARKERS);
        assert_eq!(rows.first().unwrap().position[0], 31.0);
        assert_eq!(rows.last().unwrap().position[0], 0.0);
    }
}
