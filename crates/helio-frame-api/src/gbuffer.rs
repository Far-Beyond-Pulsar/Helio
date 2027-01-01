//! The G-buffer layout: what every drawer of [`crate::Phase::GBuffer`] writes
//! and the lighting model reads.
//!
//! Eight columns. A drawer draws into all of them ([`GBufferTargets`]); a
//! drawer that has nothing for a target still binds it, so drawers fuse. A
//! reader of the surface declares [`GBufferReads`], and
//! the others one by one.

use helio_core::graph::ports::{Contract, Io, Port, Tag, Texture, TextureType};
use helio_feature_api::BuildEnv;

const fn target(name: &'static str, format: wgpu::TextureFormat) -> Contract<Texture> {
    Contract::texture(name, TextureType::internal(format))
}

pub const ALBEDO: Contract<Texture> = target("gbuffer_albedo", ALBEDO_FORMAT);
pub const NORMAL: Contract<Texture> = target("gbuffer_normal", NORMAL_FORMAT);
pub const ORM: Contract<Texture> = target("gbuffer_orm", ORM_FORMAT);
pub const EMISSIVE: Contract<Texture> = target("gbuffer_emissive", EMISSIVE_FORMAT);
/// The surface channel (`Rg16Float`): `x < 0` holds the frame's surface tags
/// (the prelude's `GBUFFER_TAG_*` kinds, plain, own occlusion or traced, in
/// `y`, and the view that drew the surface in `x`, see `gbuffer_view_tag`
/// and [`crate::lighting::VIEW_REMAPS`]); `x >= 0` holds the payload one feature
/// requested for the graph ([`request_payload`]), which the drawers that carry
/// it write. Phase openers clear it to the plain tag ([`SURFACE_CLEAR`]).
///
/// The G-buffer is at WebGPU's limit of eight colour targets, so a feature's
/// per-pixel extension shares this channel under a declared owner rather
/// than adding a target (Another engine packs its shading models' data into shared
/// custom-data channels the same way).
pub const SURFACE: Contract<Texture> = Contract::texture(
    "gbuffer_surface",
    TextureType::internal(SURFACE_FORMAT).tag(Tag::SurfaceId),
);

/// What a surface's flags give it past its base (subsurface, sheen, clear
/// coat, anisotropy): zero, and worth no read, where the ORM's flags are zero
/// (`gbuffer_has_lobes`).
pub const LOBES: Contract<Texture> = target("gbuffer_lobes", LOBES_FORMAT);
/// The reflectance at normal incidence, and the flag that keeps decals off.
pub const SPECULAR: Contract<Texture> = target("gbuffer_specular", SPECULAR_FORMAT);
/// Per-texel motion vectors, written by every G-buffer drawer.
///
/// `xy` is the texel's motion since last frame in pixels: its raster position
/// this frame minus the same surface point's last frame, both with that
/// frame's camera jitter (fragment position minus the point projected by the
/// previous, jittered view-projection and its previous transform or
/// animation; a point behind the previous camera moved from off the target).
/// `z` is how much its view depth grew over the same time, in metres: with the
/// world's origin and the previous transform taken as `xy` takes them, so the
/// pair is the point's whole motion, and this frame's less it is where the
/// point was. `w` holds flags as an integer: bit 1 where a drawer wrote the
/// texel, bit 0 for geometry that moves by itself: a moving or skinned instance, animated foliage. Elsewhere
/// (static geometry, drawers that write none, the cleared target) a reader
/// (TSR) derives the camera's motion from depth, which is exact where a
/// writer's camera-relative matrices round.
pub const VELOCITY: Contract<Texture> = Contract::texture(
    "gbuffer_velocity",
    TextureType::internal(VELOCITY_FORMAT).tag(Tag::Velocity),
);
/// The scene depth (see [`crate::depth`] for the rest of the frame's depth
/// resources).
pub const DEPTH: Contract<Texture> = helio_core::host::DEPTH;

pub const ALBEDO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
pub const ORM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const EMISSIVE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
pub const SURFACE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
pub const LOBES_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
pub const SPECULAR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
pub const VELOCITY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Every target a drawer of [`crate::Phase::GBuffer`] binds, in fragment
/// location order (`@location(0)` to `@location(7)`). A drawer builds its
/// pipeline's colour targets from [`TARGET_FORMATS`], never from its own list.
pub const TARGETS: [Contract<Texture>; 8] = [
    ALBEDO, NORMAL, ORM, EMISSIVE, SURFACE, LOBES, SPECULAR, VELOCITY,
];

/// A drawer's ports: every target, drawn over (the first drawer of a frame
/// clears it, [`TARGET_CLEARS`]).
#[derive(Clone, Copy, Debug)]
pub struct GBufferTargets {
    pub albedo: Port<Texture>,
    pub normal: Port<Texture>,
    pub orm: Port<Texture>,
    pub emissive: Port<Texture>,
    pub surface: Port<Texture>,
    pub lobes: Port<Texture>,
    pub specular: Port<Texture>,
    pub velocity: Port<Texture>,
}

impl GBufferTargets {
    pub fn declare(io: &mut Io) -> Self {
        let [albedo, normal, orm, emissive, surface, lobes, specular, velocity] =
            TARGETS.map(|c| io.draw(c.name, c));
        Self {
            albedo,
            normal,
            orm,
            emissive,
            surface,
            lobes,
            specular,
            velocity,
        }
    }

    /// In [`TARGETS`]' order.
    pub fn ports(&self) -> [Port<Texture>; 8] {
        [
            self.albedo,
            self.normal,
            self.orm,
            self.emissive,
            self.surface,
            self.lobes,
            self.specular,
            self.velocity,
        ]
    }
}

/// What a light reads of a surface: every surface target but its emission
/// ([`EMISSIVE`], which only what shows the surface reads).
#[derive(Clone, Copy, Debug)]
pub struct GBufferReads {
    pub albedo: Port<Texture>,
    pub normal: Port<Texture>,
    pub orm: Port<Texture>,
    pub lobes: Port<Texture>,
    pub specular: Port<Texture>,
}

impl GBufferReads {
    pub fn declare(io: &mut Io) -> Self {
        Self {
            albedo: io.read(ALBEDO.name, ALBEDO),
            normal: io.read(NORMAL.name, NORMAL),
            orm: io.read(ORM.name, ORM),
            lobes: io.read(LOBES.name, LOBES),
            specular: io.read(SPECULAR.name, SPECULAR),
        }
    }
}

/// Marker opting a shader into [`OUTPUT_SNIPPET`].
pub const OUTPUT_MARKER: &str = "//!use gbuffer_output";
/// `GBufferOutput` (the fragment outputs for [`TARGETS`], in location order)
/// and `GBufferDepthOutput` (the same with `frag_depth`): every G-buffer
/// drawer's fragment returns one, so the layout has one owner. With
/// [`SURFACE_SNIPPET`], `gbuffer_output(surface, tag, motion)` and
/// `gbuffer_depth_output` fill them from a `SurfaceData`.
pub const OUTPUT_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(OUTPUT_MARKER, "shaders/gbuffer_output.wgsl");

/// Marker opting a shader into [`MOTION_SNIPPET`].
pub const MOTION_MARKER: &str = "//!use frame_motion";
/// `gbuffer_motion` (`shaders/gbuffer_motion.wgsl`, with the prelude): the
/// [`VELOCITY`] encoding of a rasterised or marched surface point, so every
/// drawer of the target encodes it alike.
pub const MOTION_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(MOTION_MARKER, "shaders/gbuffer_motion.wgsl");

/// Marker opting a shader into [`SURFACE_SNIPPET`].
pub const SURFACE_MARKER: &str = "//!use frame_surface";
/// The surface at a lit point (`shaders/gbuffer_surface.wgsl`): `SurfaceData`
/// and its `SURFACE_FLAG_*`, what a material makes of a point, a G-buffer
/// texel holds, a ray stream's hit holds ([`crate::rays::stream::SceneSurface`])
/// and a lighting model lights. One struct, two encodings, one encode and one
/// decode each: `gbuffer_surface_texels` / `gbuffer_surface_at` for the
/// G-buffer's targets (table in the file), `scene_surface_pack` /
/// `scene_surface_unpack` for a stream's rows
/// ([`crate::rays::stream::SURFACE_SNIPPET`]). `surface_data(albedo, normal,
/// roughness, metallic, emissive)` is a plain surface for a kind without a
/// material table; `surface_with_transmission` makes it a thin two-sided one.
///
/// The frame owns it, not the materials plugin that fills it: the G-buffer
/// is the frame's, the lighting models and the ray streams' consumers read
/// it without any material, and a kind with no material (a plain-coloured
/// voxel) writes one too.
pub const SURFACE_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(SURFACE_MARKER, "shaders/gbuffer_surface.wgsl");

/// Marker opting a shader into [`BSDF_SNIPPET`].
pub const BSDF_MARKER: &str = "//!use frame_bsdf";
/// How a surface reflects light (`shaders/surface_bsdf.wgsl`, with
/// [`SURFACE_SNIPPET`]): `bsdf_eval(s, wo, wi)` (the BSDF times the cosine:
/// GGX with Smith's height-correlated masking, its multiple scattering
/// compensated, over a Lambert lobe coupled reciprocally to what it leaves),
/// `bsdf_pdf` and `bsdf_sample` (GGX's visible normals, cosine diffuse, the
/// light a thin two-sided surface lets through; weights `eval / pdf`, so
/// unbiased for that model), `bsdf_prepare` / `bsdf_eval_prepared` (the frame
/// and the view's albedo made once for many lights), `bsdf_facing` (a
/// two-sided surface turned toward the side a hit sees), the lobes'
/// reflectances of light from every direction (`bsdf_diffuse_reflectance`,
/// `bsdf_specular_reflectance`: the split sum an environment's radiance is
/// weighted by), the specular lobe's albedo they come from
/// (`bsdf_albedo_fit`, generated by `helio-bsdf-fit`), and the layers over it
/// all (`bsdf_layers`: a sheen, a clear coat).
///
/// It belongs with [`SURFACE_SNIPPET`]: a `SurfaceData`'s fields (roughness,
/// reflectance, anisotropy, subsurface, the share let through) mean
/// something only under one reflectance model, and every reader of the
/// surface (the lighting models over the G-buffer, the ray streams' hit
/// consumers, the reference path tracer, a shading-cost probe) lights it
/// with that model. A lighting model owns how light arrives (its lights,
/// shadows and indirect inputs), not how the surface returns it, so two
/// lighting models over one G-buffer cannot disagree about a surface, and
/// the reference judges the real-time image with the same reflectance.
pub const BSDF_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(BSDF_MARKER, "shaders/surface_bsdf.wgsl");

/// [`TARGETS`]' formats, in location order.
pub const TARGET_FORMATS: [wgpu::TextureFormat; 8] = [
    ALBEDO_FORMAT,
    NORMAL_FORMAT,
    ORM_FORMAT,
    EMISSIVE_FORMAT,
    SURFACE_FORMAT,
    LOBES_FORMAT,
    SPECULAR_FORMAT,
    VELOCITY_FORMAT,
];

/// A drawer's pipeline colour targets for [`TARGETS`]: every target, no
/// blending, all channels written. (A drawer that leaves targets unwritten
/// masks them from this list.)
pub fn color_targets() -> [Option<wgpu::ColorTargetState>; 8] {
    TARGET_FORMATS.map(|format| {
        Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })
    })
}

/// The value a G-buffer phase opener clears [`SURFACE`] to: the plain tag
/// (`GBUFFER_TAG_PLAIN` in the prelude), so a pixel nothing drew carries no
/// payload. Every other target clears to zero.
pub const SURFACE_CLEAR: wgpu::Color = wgpu::Color {
    r: -1.0,
    g: -1.0,
    b: 0.0,
    a: 0.0,
};

/// What each of [`TARGETS`] is cleared to, in order.
pub const TARGET_CLEARS: [wgpu::Color; 8] = [
    wgpu::Color::TRANSPARENT,
    wgpu::Color::TRANSPARENT,
    wgpu::Color::TRANSPARENT,
    wgpu::Color::TRANSPARENT,
    SURFACE_CLEAR,
    wgpu::Color::TRANSPARENT,
    wgpu::Color::TRANSPARENT,
    wgpu::Color::TRANSPARENT,
];

/// What a graph's drawers write into [`SURFACE`]'s payload (`x >= 0`): an id
/// the requesting feature's api crate declares (baked lighting's lightmap
/// UV). One per graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SurfacePayload(pub &'static str);

/// Requests [`SURFACE`]'s payload for the graph being built: the drawers that
/// carry `payload` write it (they ask [`payload`] when they build), every
/// other surface keeps its tag. Call from a feature's prepare hook, before
/// the drawers build. Two features asking for different payloads is a build
/// error: the channel has one owner.
///
/// # Panics
///
/// When another payload was requested for this graph.
pub fn request_payload(env: &mut BuildEnv<'_>, payload: SurfacePayload) {
    match env.setting::<SurfacePayload>() {
        Some(existing) if *existing != payload => panic!(
            "the G-buffer surface payload is `{}`; `{}` cannot share it",
            existing.0, payload.0
        ),
        Some(_) => {}
        None => env.insert_setting(payload),
    }
}

/// The surface payload requested for the graph being built, if any.
pub fn payload(env: &BuildEnv<'_>) -> Option<SurfacePayload> {
    env.setting::<SurfacePayload>().copied()
}
