//! GPU camera uniform types.
//!
//! Generic: every pass in the graph shares exactly one camera per frame, so
//! this is a first-class `helio-core` shape (like `PassContext::camera`),
//! not a pass-owned resource.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

/// The bits of `view_info.y` below the cut count.
const CUT_SHIFT: u32 = 16;
const VIEW_FLAGS_MASK: u32 = (1 << CUT_SHIFT) - 1;
/// The bits of `view_info.z` below the pre-exposure.
const PRE_EXPOSURE_SHIFT: u32 = 16;
const VIEW_DEPTH_MASK: u32 = (1 << PRE_EXPOSURE_SHIFT) - 1;

/// The most a scene colour is scaled by, in stops either way.
pub const MAX_PRE_EXPOSURE_EV: i32 = 24;

/// Per-frame camera uniforms uploaded to GPU every frame: one per view the
/// frame renders (the host's camera, its XR eyes, and the secondary views of
/// [`crate::view`]).
///
/// Layout matches the prelude's WGSL `Camera` struct (400 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuCameraUniforms {
    /// View matrix (world → view space)
    pub view: [f32; 16],
    /// Projection matrix (view → clip space)
    pub proj: [f32; 16],
    /// Combined view-projection matrix
    pub view_proj: [f32; 16],
    /// Inverse view-projection (clip → world space, for reconstruction)
    pub inv_view_proj: [f32; 16],
    /// Camera world position (xyz) + near plane (w)
    pub position_near: [f32; 4],
    /// Camera forward direction (xyz) + effect range (w). The projection has
    /// no far plane (see [`crate::depth`]); `w` only bounds distance-limited
    /// effects such as froxel fog.
    pub forward_far: [f32; 4],
    /// Projection translation in NDC (xy), frame index (z), view identity (w,
    /// stored as u32 bits rather than numerically converted to float).
    /// Ray tracers convert xy with `temporal::ray_jitter_from_ndc`.
    pub jitter_frame: [f32; 4],
    /// Previous frame view-projection (for TAA motion vectors)
    pub prev_view_proj: [f32; 16],
    /// The view's clip plane in frame space (`xyz` normal, `w` offset):
    /// what lies on its negative side is not drawn (a planar reflection's
    /// water plane). `0` for none; drawers test it
    /// with the prelude's `helio_view_clipped` in pipelines built for a
    /// clipped view ([`crate::view::ViewDescription::clipped`]).
    pub clip_plane: [f32; 4],
    /// What view this is: `x` the texture level bias of an upscaled view (an `f32`'s bits; 0 none), `y` flags
    /// ([`crate::view::VIEW_MIRRORED`], [`crate::view::VIEW_CLIPPED`]) with the
    /// cut count ([`Self::cut_count`]) in its upper 16 bits, `z`
    /// the view's depth in views (0 for the frame's own) with the pre-exposure
    /// ([`Self::pre_exposure`]) in its upper 16 bits, `w` is the authored
    /// coordinate-space slot plus one (zero makes the view unrestricted).
    pub view_info: [u32; 4],
}

impl GpuCameraUniforms {
    pub fn with_coordinate_space(mut self, space: Option<u32>) -> Self {
        self.view_info[3] = space.map_or(0, |slot| slot.saturating_add(1));
        self
    }

    pub fn coordinate_space(&self) -> Option<u32> {
        self.view_info[3].checked_sub(1)
    }

    /// Attach a generic view identity without changing the shared camera ABI.
    pub fn with_view_id(mut self, view_id: u32) -> Self {
        self.jitter_frame[3] = f32::from_bits(view_id);
        self
    }

    /// How many camera cuts the renderer had seen when it drew this view, in
    /// the bits of `view_info.y` above the view flags.
    pub fn with_cut_count(mut self, cuts: u32) -> Self {
        self.view_info[1] = (self.view_info[1] & VIEW_FLAGS_MASK) | (cuts << CUT_SHIFT);
        self
    }

    /// The frame's one camera-cut signal. Whatever keeps history from frame
    /// to frame (a temporal filter, eye adaptation, autofocus) remembers the
    /// count it wrote with and starts again when this one differs: the view
    /// looks through another camera, or the host cut. It says nothing about
    /// the camera moving. It wraps: compare for difference only.
    pub fn cut_count(&self) -> u32 {
        self.view_info[1] >> CUT_SHIFT
    }

    /// The view's scene colour holds light times two to the power of `ev`, in
    /// the bits of `view_info.z` above the view's depth. A camera that says
    /// nothing (a capture's) has 0: its scene colour is the light itself.
    pub fn with_pre_exposure_ev(mut self, ev: i32) -> Self {
        let ev = ev.clamp(-MAX_PRE_EXPOSURE_EV, MAX_PRE_EXPOSURE_EV);
        self.view_info[2] =
            (self.view_info[2] & VIEW_DEPTH_MASK) | ((ev as u32) << PRE_EXPOSURE_SHIFT);
        self
    }

    /// The value of [`Self::with_pre_exposure_ev`].
    pub fn pre_exposure_ev(&self) -> i32 {
        self.view_info[2] as i32 >> PRE_EXPOSURE_SHIFT
    }

    /// What this view's scene colour holds light times
    /// (`helio_frame_api::color`): the prelude's `helio_pre_exposure`.
    pub fn pre_exposure(&self) -> f32 {
        (self.pre_exposure_ev() as f32).exp2()
    }

    /// The view's depth in views (0 for the frame's own).
    pub fn view_depth(&self) -> u32 {
        self.view_info[2] & VIEW_DEPTH_MASK
    }

    /// Which view's history this is, and of which shot: what a filter that
    /// keeps one history (not one per view) compares.
    pub fn history_key(&self) -> (u32, u32) {
        (self.jitter_frame[3].to_bits(), self.cut_count())
    }

    /// Creates a new camera uniform from decomposed matrices.
    pub fn new(
        view: Mat4,
        proj: Mat4,
        position: Vec3,
        near: f32,
        far: f32,
        frame: u32,
        jitter: [f32; 2],
        prev_view_proj: Mat4,
    ) -> Self {
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();
        // Transform camera-local forward back to world space. A column of the
        // world-to-view matrix is not a world-space camera axis after rotation.
        let forward = view.inverse().transform_vector3(Vec3::NEG_Z).normalize();
        Self {
            view: view.to_cols_array(),
            proj: proj.to_cols_array(),
            view_proj: view_proj.to_cols_array(),
            inv_view_proj: inv_view_proj.to_cols_array(),
            position_near: [position.x, position.y, position.z, near],
            forward_far: [forward.x, forward.y, forward.z, far],
            jitter_frame: [jitter[0], jitter[1], frame as f32, 0.0],
            prev_view_proj: prev_view_proj.to_cols_array(),
            clip_plane: [0.0; 4],
            view_info: [0; 4],
        }
    }

    /// The rectangle of the world's XY plane an orthographic camera looking
    /// along -Z shows, as its centre and half extent in frame space (X right,
    /// Y up). Unprojects the corners of the clip volume, so it holds for any
    /// zoom and aspect, and needs no knowledge of how the host set the camera
    /// up. For a perspective camera the result is only the rectangle at the
    /// unprojected depth: callers use it for 2D views.
    pub fn orthographic_xy_rect(&self) -> ([f32; 2], [f32; 2]) {
        let inverse = Mat4::from_cols_array(&self.inv_view_proj);
        let corner = |x: f32, y: f32| {
            let world = inverse * glam::Vec4::new(x, y, 0.5, 1.0);
            glam::Vec2::new(world.x, world.y) / world.w
        };
        let (low, high) = (corner(-1.0, -1.0), corner(1.0, 1.0));
        let centre = (low + high) * 0.5;
        let half = (high - low).abs() * 0.5;
        ([centre.x, centre.y], [half.x, half.y])
    }

    /// This camera with clip plane `plane` (frame space; see
    /// [`Self::clip_plane`]).
    pub fn with_clip_plane(mut self, plane: glam::Vec4) -> Self {
        self.clip_plane = plane.to_array();
        self
    }

    /// Upload left and right eye camera data into a storage buffer.
    ///
    /// The buffer must be sized for at least two `GpuCameraUniforms` elements.
    pub fn upload_stereo(queue: &wgpu::Queue, buffer: &wgpu::Buffer, left: &Self, right: &Self) {
        let data = [*left, *right];
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(&data));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pre_exposure_shares_its_word_with_the_views_depth() {
        let mut camera = GpuCameraUniforms::zeroed();
        assert_eq!((camera.pre_exposure_ev(), camera.pre_exposure()), (0, 1.0));
        camera.view_info[2] = 3;
        for ev in [-MAX_PRE_EXPOSURE_EV, -7, -1, 0, 1, 12, MAX_PRE_EXPOSURE_EV] {
            camera = camera.with_pre_exposure_ev(ev);
            assert_eq!((camera.pre_exposure_ev(), camera.view_depth()), (ev, 3));
            assert_eq!(camera.pre_exposure(), 2f32.powi(ev));
        }
        assert_eq!(
            camera.with_pre_exposure_ev(1000).pre_exposure_ev(),
            MAX_PRE_EXPOSURE_EV
        );
    }

    #[test]
    fn forward_matches_look_direction_under_yaw_pitch_and_translation() {
        let eye = Vec3::new(43.0, 11.0, 78.0);
        for target in [Vec3::new(0.0, 24.0, 0.0), Vec3::new(90.0, -8.0, 110.0)] {
            let view = glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y);
            let proj = crate::depth::perspective(0.85, 16.0 / 9.0, 0.1);
            let camera =
                GpuCameraUniforms::new(view, proj, eye, 0.1, 350.0, 0, [0.0; 2], proj * view);
            let forward = Vec3::from_slice(&camera.forward_far);
            assert!(forward.distance((target - eye).normalize()) < 1e-5);
            // A centre-ray view depth must also equal its world-space distance.
            let centre = eye + forward * 50.0;
            assert!((-view.transform_point3(centre).z - 50.0).abs() < 1e-4);
        }
    }
}
