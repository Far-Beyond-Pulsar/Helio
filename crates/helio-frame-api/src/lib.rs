//! The frame: where every kind of object meets, without the frame knowing
//! any kind (docs/architecture/plugin-migration.md §2).
//!
//! - [`Slot`]s and draw [`Phase`]s are the frame's extension points. A
//!   feature places its nodes at a slot, or registers **drawers** into a phase
//!   (and compute that must run before it); a preset lists slots and phases,
//!   never a feature's nodes.
//! - [`gbuffer`]: the G-buffer layout every GBuffer drawer writes, its
//!   surface tags, and the surface at a lit point (`SurfaceData`) that a
//!   texel and a ray's hit both encode.
//! - [`forward`]: what a drawer that lights its own surfaces writes, in a
//!   pipeline without a G-buffer: the scene colour and its motion.
//! - [`surface_route`]: how that pipeline still draws the kinds that only know
//!   the G-buffer, and [`surface_change`]: how a kind that changes what others
//!   drew (a decal) does so inside their shaders there.
//! - [`depth`]: the frame's depth resources (full-resolution depth, Hi-Z).
//! - [`color`]: the scene colour chain post features read and write the next
//!   link of.
//! - [`history`]: a pixel's history (the reprojection, where a pixel was,
//!   the previous guides), published by the spine for a view's readers.
//! - [`denoise`]: the denoiser contract every noisy signal is filtered
//!   through, whichever denoiser the frame has.
//! - [`upscale`]: the upscaler contract, from the render resolution to the
//!   output's, whichever upscaler the frame has.
//! - [`media`]: the participating medium integrated along view rays, for
//!   what composites at its own depth.
//! - [`collision`]: the scene's colliders as every effect reads them: one
//!   producer's source rows, placed by each consumer's table for its effect.
//! - [`lighting`]: the inputs a lighting model reads, as generic contracts
//!   with stand-ins: indirect diffuse and specular, the sun's visibility and
//!   transmittance, transmission, the sky, the light list, view remaps.
//! - [`editor_markers`]: what an editor shows in the scene that is not scene
//!   content (another participant's camera and its name tag), published by the
//!   host as one view payload.
//! - [`selection`]: the editor's selection rows and the mask the selected
//!   geometry is drawn into, for the selection outline.
//! - [`canvas`]: the canvas lit mask and light layers: what draws on a 2D
//!   canvas tells its lighting what is unlit and on which layer.
//! - [`view`]: the views a frame renders (its camera and the captures
//!   features ask for) as a drawer sees them when it builds.
//! - [`rays`]: the frame's TLAS and the buffers that follow it, published by
//!   whatever builds it; [`rays::stream`], the ray streams every kind's
//!   tracer answers, so a consumer traces the whole scene knowing no kind;
//!   [`rays::light_samples`], the direct light at a batch of points: every
//!   kind of light publishes records, the frame's light tree chooses one a
//!   point and the kind evaluates it; and [`rays::radiance_cache`], the
//!   irradiance arriving at surface cells, read by every ray that needs a lit
//!   hit.
//! - [`reservoir`]: how reservoirs of samples are combined across frames
//!   and neighbours (pairwise MIS, M and its cap, the receiver kept at the
//!   frame's precision), for every resampling consumer.
//! - [`sampling`]: how a pass draws random numbers: the one hash
//!   (`frame_hash`) and the spatiotemporal blue-noise masks the spine
//!   publishes for every view (`frame_sample1`, `frame_sample2`).
//! - [`air_light`]: the light that reaches the air from all sides, for media.
//! - [`shelter`]: what lies open to the sky round the eye, for all that comes
//!   from above (rain, snow, their haze), asked of the scene's own rays.
//! - [`wind`]: the wind near the ground with its travelling gusts, for all that
//!   is blown.
//!
//! What a host supplies every frame is a port (`Io::host`) of the pass that
//! reads it.
//!
//! Depends on `helio-core`, `helio-feature-api` and the scene join's
//! building blocks (`helio-scene-join`, for [`collision`]'s placement).

pub mod air_light;
pub mod canvas;
pub mod collision;
pub mod color;
pub mod denoise;
pub mod depth;
pub mod diagnostics;
pub mod editor_markers;
pub mod forward;
pub mod gbuffer;
pub mod history;
pub mod lighting;
pub mod media;
mod phase;
pub mod rays;
pub mod reservoir;
pub mod sampling;
pub mod selection;
pub mod shelter;
pub mod surface_change;
pub mod surface_route;
pub mod upscale;
pub mod view;
pub mod wind;

/// The scene buffers the frame defines, by key: any feature may read them,
/// whoever produces them (the renderer's entity generations and camera, a
/// lighting input's probe rows, the host's selection rows). A host's catalog
/// links a feature's read of one of these to the frame rather than to a
/// kind's contract.
pub const FRAME_BUFFERS: &[&str] = &[
    helio_core::ENTITY_GENERATIONS_KEY.as_str(),
    helio_core::CAMERA_BUFFER_KEY.as_str(),
    lighting::ENVIRONMENT_PROBES.name,
    selection::OBJECT_SELECTED.name(),
    selection::OBJECT_REMOTE_SELECTED.name(),
    canvas::MASK_USERS.name(),
    canvas::LAYER_USERS[0].name(),
    canvas::LAYER_USERS[1].name(),
    wind::LEVEL.name(),
];
pub use phase::{phase_settings, Attachment, FrameNode, Phase, PhaseList, PhaseViews, Slot};

/// `name` as a `'static` string, one per distinct name: a resource a node
/// names when it is built (a ray stream's buffers) is a `'static` name in
/// its passes' read and write lists.
pub fn static_name(name: &str) -> &'static str {
    static NAMES: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<&'static str>>> =
        std::sync::OnceLock::new();
    let mut names = NAMES.get_or_init(Default::default).lock().unwrap();
    if let Some(known) = names.get(name) {
        return known;
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    names.insert(leaked);
    leaked
}

/// What the contracts' build-time tests run in.
#[cfg(test)]
pub(crate) mod test_env {
    use std::sync::Arc;

    use helio_feature_api::{BuildEnv, FrameDesc};

    /// Runs `test` with a build environment over wgpu's no-op device (the
    /// contracts tested build nothing on the GPU).
    pub fn with_env(test: impl FnOnce(&mut BuildEnv<'_>)) {
        let (device, queue) = wgpu::Device::noop(&Default::default());
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let stats = helio_core::FrameStats::new(&device);
        let frame = FrameDesc {
            width: 64,
            height: 64,
            internal_width: 64,
            internal_height: 64,
            surface_format: wgpu::TextureFormat::Rgba8Unorm,
            xr: false,
        };
        let mut env = BuildEnv::new(&device, &queue, frame, &buffer, &buffer, &stats, true);
        test(&mut env);
    }
}
