//! Ray streams: how anything in the frame traces rays against every kind of
//! geometry, without knowing a kind.
//!
//! A **consumer** (GI's probes, reflections, a radiance cache's update, a
//! reference path tracer, a lighting model's shadow rays) declares a
//! [`Stream`]: a batch of rays it writes each frame ([`SceneRay`] rows and a
//! [`StreamHeader`]) and what it wants back ([`RayClass`]). A **tracer** is a
//! kind's answer: the meshes trace the frame's TLAS, a voxel terrain walks
//! its chunks, and each writes the hits of its own geometry into the
//! stream's [`SceneHit`] rows, keeping the nearer. For a nearest-hit stream
//! the tracer that owns a hit then writes its [`SceneSurface`]: what the
//! consumer lights. A nearest-hit ray passes thin sheets that let light
//! through (glass); once every hit is known, each tracer says what its own
//! sheets before it let through ([`Tracer::way`]), and the consumer tints
//! what the ray found by it ([`way_through`]).
//!
//! A kind registers its tracer once ([`RegisterRayTracer::ray_tracer`]). A
//! consumer's node builds its generator pass, then calls [`trace`], which
//! adds every tracer's passes for that stream right there in the graph: the
//! consumer names no kind, a kind names no consumer, and an absent kind is a
//! tracer that is not there. [`traced`] says whether anything would answer,
//! for a consumer that builds nothing otherwise, and a stream's [`Answers`]
//! whether every tracer answered in full this frame (none was still
//! compiling or loading what it traces).
//!
//! Why batches instead of one `trace()` function spliced into every
//! consumer's shader:
//!
//! - **Kinds are plugins and not all triangles.** An inline megakernel needs
//!   every kind's intersection code, material code and bindings in every
//!   consumer's shader (a voxel walk binds its own chunk trees and pages).
//!   DXR and Vulkan solve that with ray-tracing pipelines and shader tables;
//!   wgpu has ray queries only. A stream is the shader table as data: the
//!   tracer id in a hit is the hit group.
//! - **Coherence.** Path tracers on ray-tracing pipelines need shader
//!   execution reordering to get material coherence back (NVIDIA's
//!   path-tracing guidance, RTXPT). A stream's hits are already rows a pass
//!   can bin by tracer and material, as the wavefront path tracers do (Laine
//!   et al., "Megakernels Considered Harmful", HPG 2013; Cycles and the
//!   production GPU renderers since).
//! - **Budgets.** Rays per signal are explicit rows with a count, so a
//!   consumer can hold a ray budget per frame (Call of Duty's variable-rate
//!   ray tracing) and the frame can report rays per signal.
//!
//! What it costs: a ray is 32 bytes, a hit 16, a surface 36, written and
//! read once each, and a stream's hit arrives in the same frame only after
//! the tracers' passes ran. A consumer that needs one visibility test per
//! pixel against triangles alone can still query the TLAS inline
//! ([`super::SCENE_RAYS`]); it then sees no other kind.
//!
//! Cost scales with the rays a consumer asks for, never with the scene's
//! size: a tracer's pass is one indirect dispatch over the stream's count.
//! A consumer whose rays leave one origin in runs says so
//! ([`Stream::with_run`]), and a tracer pays its per-origin work once a run.

use helio_core::graph::ports::{Access, Buffer, Contract, Io, Layout, Port};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::shader::ShaderSnippet;
use helio_feature_api::{BuildEnv, FeatureRegistrar, NodeBuild};

/// Marker opting a shader into [`SNIPPET`].
pub const MARKER: &str = "//!use frame_ray_stream";
/// The rows' WGSL (`shaders/ray_stream.wgsl`): `RayStreamHeader`,
/// `SceneRay` (and its coordinate space), `SceneHit`, and the functions that
/// pack and read them (unit vectors, radiance).
pub const SNIPPET: ShaderSnippet = helio_core::wgsl_snippet!(MARKER, "../shaders/ray_stream.wgsl");

/// Marker opting a shader into [`SURFACE_SNIPPET`].
pub const SURFACE_MARKER: &str = "//!use frame_ray_surface";
/// A nearest-hit stream's surface rows (`shaders/ray_surface.wgsl`, with
/// [`SNIPPET`] and the frame's `frame_surface`,
/// [`crate::gbuffer::SURFACE_SNIPPET`]): `SceneSurface`,
/// `scene_surface_pack(surface, face)`, `scene_surface_unpack(row)` and
/// `scene_surface_face(row)`, the ray side's encode and decode of the
/// frame's `SurfaceData`, and `scene_surface_filtered(row)`, what a tracer
/// says of a normal that stands for geometry finer than its face. Apart from
/// [`SNIPPET`] so a shader reading rays or the packings alone needs no
/// `SurfaceData`.
pub const SURFACE_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(SURFACE_MARKER, "../shaders/ray_surface.wgsl");

/// Marker opting a shader into [`MEDIUM_SNIPPET`].
pub const MEDIUM_MARKER: &str = "//!use frame_ray_medium";
/// A medium on a stream (`shaders/ray_medium.wgsl`, with [`SNIPPET`],
/// [`SURFACE_SNIPPET`] and [`crate::sampling::HASH_SNIPPET`]): `SceneMedium`,
/// what a medium's tracer ([`RegisterRayTracer::medium_tracer`]) writes in
/// the surface row where a ray meets its medium, `scene_medium_pack` and
/// `scene_medium_unpack`, the phase function (`medium_phase`,
/// `medium_scatter`) and a tracer's random numbers (`medium_seed`,
/// `medium_unit`).
pub const MEDIUM_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(MEDIUM_MARKER, "../shaders/ray_medium.wgsl");

/// Marker opting a shader into [`MEDIUM_TRACK_SNIPPET`].
pub const MEDIUM_TRACK_MARKER: &str = "//!use frame_ray_medium_track";
/// The walk of a medium's tracer (`shaders/ray_medium_track.wgsl`, with
/// [`MEDIUM_SNIPPET`]): `medium_track` over the shader's own
/// `medium_extinction(p)`.
pub const MEDIUM_TRACK_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(MEDIUM_TRACK_MARKER, "../shaders/ray_medium_track.wgsl");

/// Invocations of a tracer's workgroup: [`StreamHeader::groups`] is the
/// dispatch for workgroups this size (`RAY_STREAM_GROUP` in WGSL).
pub const GROUP: u32 = 64;

/// Workgroups a dispatch over rows lays along x before it wraps into y
/// (`RAY_STREAM_ROW_GROUPS` in WGSL): a dispatch's x is at most 65,535
/// groups, so a stream or a light batch of more than 4,194,240 rows needs a
/// second dimension. Every kernel over a stream's or a batch's rows reads its
/// row through `ray_stream_row(global_invocation_id)`.
pub const ROW_GROUPS: u32 = 32768;

/// The dispatch over `count` rows of [`GROUP`]-wide workgroups whose kernel
/// reads its row by `ray_stream_row` (`ray_stream_groups` in WGSL): what a
/// [`StreamHeader`] holds, and what a pass dispatching directly over rows
/// passes.
pub fn groups(count: u32) -> [u32; 3] {
    let groups = count.div_ceil(GROUP);
    [
        groups.min(ROW_GROUPS),
        groups.div_ceil(ROW_GROUPS).max(1),
        1,
    ]
}

/// TLAS instance and ray mask bit: casters that never move.
pub const MASK_STATIC: u8 = 1;
/// TLAS instance and ray mask bit: casters that may move.
pub const MASK_MOVABLE: u8 = 2;
/// Ray mask bit: casters whose triangles are mostly air
/// ([`INSTANCE_PARTIAL`], `RAY_MASK_PARTIAL`).
pub const MASK_PARTIAL: u8 = 4;
/// Ray mask bit: the lights' own shapes and a sun's disc, on a stream that
/// meets lights ([`Stream::meeting_lights`], `RAY_MASK_LIGHTS`): a ray
/// without it passes them, whatever the stream's others do.
pub const MASK_LIGHTS: u8 = 8;
/// TLAS instance mask bit of what [`MASK_PARTIAL`] asks for: a far plant's
/// picture on a card. Such a caster stops a ray only where the test of the
/// tracer that placed it says so, so a pass that takes a TLAS hit as it is
/// leaves the bit out of its cull mask.
pub const INSTANCE_PARTIAL: u8 = 0x40;
/// A ray that sees every surface and no partial caster (`RAY_MASK_SURFACES`):
/// what a shadow ray asks for.
pub const MASK_SURFACES: u8 = MASK_STATIC | MASK_MOVABLE;
/// A ray that sees every caster (a ray's mask holds four bits).
pub const MASK_ALL: u8 = 0x0f;

/// Tracers a frame can hold: a hit names its tracer in four bits, 0 being
/// none.
pub const MAX_TRACERS: usize = 15;

/// `RayStreamHeader`: the indirect dispatch over a stream's rays, then
/// their count.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct StreamHeader {
    /// [`groups`]`(count)`.
    pub groups: [u32; 3],
    pub count: u32,
}

impl StreamHeader {
    pub const BYTES: u64 = std::mem::size_of::<Self>() as u64;

    pub fn of(count: u32) -> Self {
        Self {
            groups: groups(count),
            count,
        }
    }
}

/// `SceneRay` (frame space; see the WGSL), 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SceneRay {
    pub origin: [f32; 3],
    /// The most distance the ray travels; 0 or less: no ray in this row.
    pub t_max: f32,
    pub dir: [f32; 3],
    /// The ray's cone ([`Self::cone`]), caster mask and coordinate space
    /// ([`Self::in_space`]).
    pub cone: u32,
}

/// A ray's coordinate space ([`SceneRay::space`]) when it sees every space
/// (as an unrestricted camera, `view_info.w` 0, does).
pub const SPACE_ANY: u32 = 0;

/// A ray's coordinate space ([`SceneRay::space`]) in authored space slot
/// `slot` (0: the world): `slot + 1`, a camera's `view_info.w`
/// (`helio_core::GpuCameraUniforms::with_coordinate_space`).
pub const fn space_of_slot(slot: u32) -> u32 {
    slot + 1
}

/// Where a ray's cone holds its space (9 bits: up to slot 255 plus one).
const SPACE_SHIFT: u32 = 15;
const SPACE_BITS: u32 = 0x1ff;

impl SceneRay {
    pub const BYTES: u64 = std::mem::size_of::<Self>() as u64;

    /// A ray from `origin` along unit `dir`, at most `t_max` long, with
    /// cone `cone` ([`Self::cone`]).
    pub fn new(origin: [f32; 3], t_max: f32, dir: [f32; 3], cone: u32) -> Self {
        Self {
            origin,
            t_max,
            dir,
            cone,
        }
    }

    /// `scene_cone_in_space`: the ray in coordinate space `space` (its
    /// encoding, [`SPACE_ANY`] or [`space_of_slot`]).
    pub fn in_space(mut self, space: u32) -> Self {
        self.cone =
            (self.cone & !(SPACE_BITS << SPACE_SHIFT)) | ((space & SPACE_BITS) << SPACE_SHIFT);
        self
    }

    /// `scene_ray_space`: the coordinate space it travels in.
    pub fn space(&self) -> u32 {
        (self.cone >> SPACE_SHIFT) & SPACE_BITS
    }

    /// `scene_ray_sees_space`: whether the ray sees geometry authored in
    /// space slot `slot`.
    pub fn sees_space(&self, slot: u32) -> bool {
        let space = self.space();
        space == SPACE_ANY || space == slot + 1
    }

    /// `scene_ray_cone`: a footprint `width` across at the origin that grows
    /// by `spread` a metre, seeing the casters of `mask` (`RAY_MASK_*`), in
    /// every coordinate space.
    pub fn cone(width: f32, spread: f32, mask: u8) -> u32 {
        let w = if width > 0.0 {
            (width.log2() * 8.0 + 160.0).round().clamp(1.0, 255.0) as u32
        } else {
            0
        };
        let s = ((u32::from(half_bits(spread)) + 8) >> 4).min(0x7bf);
        s | ((u32::from(mask) & 0xf) << 11) | (w << 24)
    }

    /// `scene_ray_spread`.
    pub fn spread(&self) -> f32 {
        half_value(((self.cone & 0x7ff) << 4) as u16)
    }

    /// `scene_ray_width`.
    pub fn width(&self) -> f32 {
        match self.cone >> 24 {
            0 => 0.0,
            w => ((w as f32 - 160.0) / 8.0).exp2(),
        }
    }

    /// `scene_ray_mask`.
    pub fn mask(&self) -> u8 {
        ((self.cone >> 11) & 0xf) as u8
    }
}

/// The half float nearest `value` (finite, zero or more; past the largest
/// half: the largest).
fn half_bits(value: f32) -> u16 {
    if value.is_nan() || value <= 0.0 {
        return 0;
    }
    let bits = value.to_bits();
    let exponent = (bits >> 23) as i32 - 127;
    let mantissa = bits & 0x007f_ffff;
    if exponent > 15 {
        return 0x7bff;
    }
    if exponent >= -14 {
        // Normal: 10 bits of mantissa, rounded to nearest (a carry runs
        // into the exponent, which is the next half).
        let half = (((exponent + 15) as u32) << 10) | (mantissa >> 13);
        let round = (mantissa >> 12) & 1;
        return (half + round).min(0x7bff) as u16;
    }
    if exponent >= -25 {
        // Subnormal: the implicit one shifted down.
        let shift = (-14 - exponent) as u32;
        let full = (mantissa | 0x0080_0000) >> (13 + shift);
        let round = ((mantissa | 0x0080_0000) >> (12 + shift)) & 1;
        return (full + round) as u16;
    }
    0
}

/// The value of half float `bits` (finite ones).
fn half_value(bits: u16) -> f32 {
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    let value = if exponent == 0 {
        mantissa * (-24.0f32).exp2()
    } else {
        (1.0 + mantissa / 1024.0) * ((exponent - 15) as f32).exp2()
    };
    if bits & 0x8000 != 0 {
        -value
    } else {
        value
    }
}

/// `SceneHit` (see the WGSL). Of an occlusion stream, `t` and `b` are the
/// tracers' answer and `a` and `c` the consumer's question, which every
/// tracer keeps ([`Self::ask`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SceneHit {
    pub t: f32,
    pub a: u32,
    pub b: u32,
    pub c: u32,
}

impl SceneHit {
    pub const BYTES: u64 = std::mem::size_of::<Self>() as u64;
    /// [`Self::a`]: the ray met the surface from its inside.
    pub const INSIDE: u32 = 0x0800_0000;
    /// [`Self::a`]: the tracer's own bits.
    pub const PAYLOAD: u32 = 0x07ff_ffff;

    /// The tracer that found the hit (0: no hit).
    pub fn tracer(&self) -> TracerId {
        TracerId(self.a >> 28)
    }

    pub fn inside(&self) -> bool {
        self.a & Self::INSIDE != 0
    }

    pub fn payload(&self) -> u32 {
        self.a & Self::PAYLOAD
    }

    /// What an occlusion stream's row lets through, per channel.
    pub fn through(&self) -> [f32; 3] {
        stopped_through(self.b)
    }

    /// `scene_occlusion_distance`: nearest positive blocker distance on an
    /// occlusion row (0 when unoccluded or no positive distance was recorded),
    /// for both fully blocked (`t > 0`) and partially occluded (`t < 0`) rows.
    pub fn occlusion_distance(&self) -> f32 {
        self.t.abs()
    }

    /// `scene_hit_origin`: the origin word naming the surface at this
    /// nearest hit (its tracer and payload, without [`Self::INSIDE`]), what
    /// an occlusion ray leaving that surface carries ([`Self::ask`]).
    pub fn origin(&self) -> u32 {
        self.a & !Self::INSIDE
    }

    /// `scene_occlusion_ask`: an occlusion row before the tracers run,
    /// nothing stopped yet, asking about light `light`
    /// (`LightSample::light`, 0: none) for a ray leaving surface `origin`
    /// ([`Self::origin`] of the hit it leaves, 0: none). The tracers keep
    /// both words: the row's [`Self::light`], and its [`Self::tracer`] and
    /// [`Self::payload`] naming the origin.
    pub fn ask(light: u32, origin: u32) -> Self {
        Self {
            t: 0.0,
            a: origin & !Self::INSIDE,
            b: 0,
            c: light,
        }
    }

    /// `scene_occlusion_light`: the light an occlusion row asks about (0:
    /// none said).
    pub fn light(&self) -> u32 {
        self.c
    }

    /// `SCENE_ORIGIN_SURFACE`: the origin word of a ray leaving a surface its
    /// consumer cannot name by a tracer (a G-buffer pixel's). Tracer 0 with
    /// payload 1: no tracer's. A ray that names its surface (this word or a
    /// hit's [`Self::origin`]) is started [`surface_offset`]`(p, 0.0)` off it
    /// along the surface's normal, however wide it is, and a tracer takes an
    /// origin within twice [`surface_offset`]`(p, w)` of its own surface as
    /// on it, `w` the ray's width; a surface the tracer lights by a filtered normal (a slope
    /// standing for steps) has that geometry's self-shadowing in its normal,
    /// so the tracer answers the ray for everything but that geometry,
    /// judged at the footprint the ray carries (the one the surface was
    /// shaded at). A tracer that traces a simplified copy of what is drawn
    /// passes the copy of the drawn surface this word's ray leaves, as far as
    /// the copy may be off. A ray naming no surface is answered against
    /// everything.
    pub const ORIGIN_SURFACE: u32 = 1;

    /// `SCENE_OCCLUSION_FAR` ([`Self::b`]'s bit 30 of an occlusion row): a
    /// far field has answered the ray, so a tracer whose far part is one
    /// shared answer for all its geometry multiplies it in once a ray.
    pub const FAR: u32 = 0x4000_0000;

    /// `scene_occlusion_far_answered`.
    pub fn far_answered(&self) -> bool {
        self.b & Self::FAR != 0
    }
}

/// `scene_surface_offset`: how far off its surface, at frame point `p`, a
/// ray's origin is: where a ray starts with `width` 0 (2 mm and f32's ulps at
/// the point), and how far off a tracer looks for it with the ray's width (a
/// hundredth of the footprint more).
pub fn surface_offset(p: [f32; 3], width: f32) -> f32 {
    0.002 + 4e-6 * p[0].abs().max(p[1].abs()).max(p[2].abs()) + 0.01 * width
}

/// `SceneSurface` (see the WGSL): a `SurfaceData` (the frame's surface at a
/// lit point, `crate::gbuffer::SURFACE_SNIPPET`) and the face's normal, in
/// 32 bytes, and what the way to it stopped ([`way_through`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SceneSurface {
    pub normal: u32,
    pub face: u32,
    pub base_color: u32,
    pub params: u32,
    pub emissive: u32,
    pub specular: u32,
    pub subsurface: u32,
    pub anisotropy: u32,
    pub way: u32,
}

/// `SurfaceData::flags` (`SURFACE_FLAG_*` in WGSL).
pub mod surface_flags {
    pub const SUBSURFACE: u32 = 1;
    pub const ANISOTROPIC: u32 = 2;
    pub const LOW_SPECULAR: u32 = 4;
    /// A thin two-sided surface: `subsurface` is the share of the light
    /// behind it that passes through, by colour.
    pub const TWO_SIDED: u32 = 8;
    /// With [`TWO_SIDED`]: a crown of leaves (an impostor texel), whose
    /// light through it is a broad lobe of the sun's angle, not one leaf's cosine.
    pub const BROAD_TRANSMISSION: u32 = 64;
    pub const CROWN_SHEEN: u32 = 128;
}

impl SceneSurface {
    pub const BYTES: u64 = std::mem::size_of::<Self>() as u64;

    /// Base colour (linear RGB) and metalness.
    pub fn base_color(&self) -> [f32; 4] {
        self.base_color
            .to_le_bytes()
            .map(|byte| f32::from(byte) / 255.0)
    }

    pub fn roughness(&self) -> f32 {
        (self.params & 0xff) as f32 / 255.0
    }

    /// The material's own occlusion.
    pub fn ao(&self) -> f32 {
        ((self.params >> 8) & 0xff) as f32 / 255.0
    }

    /// `SurfaceData::flags` ([`surface_flags`]).
    pub fn flags(&self) -> u32 {
        self.params >> 24
    }

    /// Whether the normal is a filtered one, the slope its face stands for
    /// among finer geometry (`scene_surface_is_filtered`).
    pub fn filtered(&self) -> bool {
        self.params & 0x1_0000 != 0
    }

    /// Reflectance at normal incidence.
    pub fn specular_f0(&self) -> [f32; 3] {
        [0, 10, 20].map(|shift| ((self.specular >> shift) & 1023) as f32 / 1023.0)
    }

    /// The share of the light behind the surface that passes through, by
    /// colour ([`surface_flags::TWO_SIDED`]; none: zero).
    pub fn transmission(&self) -> [f32; 3] {
        if self.flags() & surface_flags::TWO_SIDED != 0 {
            unpack_radiance(self.subsurface)
        } else {
            [0.0; 3]
        }
    }
}

/// `scene_stopped_through`: what gets past what `word` says is stopped, 10
/// bits a channel.
fn stopped_through(word: u32) -> [f32; 3] {
    [0, 10, 20].map(|shift| 1.0 - ((word >> shift) & 1023) as f32 / 1023.0)
}

/// `scene_way_through`: what the way along a nearest-hit ray lets through, per
/// channel, of the light that comes back along it (`surface`: the ray's row,
/// read only at a hit).
pub fn way_through(hit: &SceneHit, surface: &SceneSurface) -> [f32; 3] {
    stopped_through(if hit.t > 0.0 { surface.way } else { hit.b })
}

/// `scene_pack_unit`: a unit vector in 32 bits.
pub fn pack_unit(n: [f32; 3]) -> u32 {
    let sum = (n[0].abs() + n[1].abs() + n[2].abs()).max(1e-20);
    let mut p = [n[0] / sum, n[1] / sum];
    if n[2] < 0.0 {
        let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
        p = [
            (1.0 - p[1].abs()) * sign(p[0]),
            (1.0 - p[0].abs()) * sign(p[1]),
        ];
    }
    let q = p.map(|v| ((v.clamp(-1.0, 1.0) * 32767.0 + 0.5).floor() + 32768.0) as u32);
    q[0] | (q[1] << 16)
}

/// `scene_unpack_unit`.
pub fn unpack_unit(p: u32) -> [f32; 3] {
    let e = [p & 0xffff, p >> 16].map(|v| ((v as f32 - 32768.0) / 32767.0).max(-1.0));
    let mut n = [e[0], e[1], 1.0 - e[0].abs() - e[1].abs()];
    let fold = (-n[2]).max(0.0);
    n[0] += if n[0] >= 0.0 { -fold } else { fold };
    n[1] += if n[1] >= 0.0 { -fold } else { fold };
    let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    n.map(|v| v / length)
}

/// `scene_pack_radiance`: linear radiance in 32 bits (RGB9E5).
pub fn pack_radiance(c: [f32; 3]) -> u32 {
    let v = c.map(|v| v.clamp(0.0, 65408.0));
    let most = v[0].max(v[1]).max(v[2]);
    let mut e = (most.max(1e-10).log2().floor() + 1.0).clamp(-15.0, 16.0);
    if (most * (9.0 - e).exp2() + 0.5).floor() >= 512.0 {
        e += 1.0;
    }
    let q = v.map(|v| (v * (9.0 - e).exp2() + 0.5).floor() as u32);
    q[0] | (q[1] << 9) | (q[2] << 18) | (((e + 15.0) as u32) << 27)
}

/// `scene_unpack_radiance`.
pub fn unpack_radiance(p: u32) -> [f32; 3] {
    let scale = ((p >> 27) as f32 - 24.0).exp2();
    [p & 511, (p >> 9) & 511, (p >> 18) & 511].map(|v| v as f32 * scale)
}

/// What a consumer wants of its rays.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RayClass {
    /// The nearest surface along each ray: a [`SceneHit`] and its
    /// [`SceneSurface`].
    Nearest,
    /// How much light gets from each ray's origin to its end
    /// ([`SceneHit::through`]): no surface is written, and a tracer may stop
    /// at the first thing that blocks it.
    Occlusion,
}

/// How much of the surface at a hit a nearest-hit stream needs
/// ([`Stream::detail`]). A tracer answers at least what a stream asks, and
/// may use a cheaper kernel for a lower level; every level writes a whole
/// [`SceneSurface`], a lower one leaving what it does not evaluate at
/// `surface_data`'s neutral values.
///
/// A property of the stream, not of each ray: a tracer picks its kernel per
/// stream when the graph is built (no per-ray branch over material code, no
/// bit in a full ray row), and a consumer with rays of several classes (a
/// path tracer's camera rays and its diffuse bounces) writes them into a
/// stream per class, which is how ray classes are budgeted anyway.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SurfaceDetail {
    /// What a diffuse consumer lights (probes, a radiance cache, diffuse
    /// bounces): base colour, roughness, metalness, emission, the shading
    /// normal and the share let through from behind, at the ray's footprint
    /// (`scene_ray_footprint`: textures at the mip the cone covers).
    Diffuse,
    /// The material in full, as the G-buffer's drawers evaluate it (its
    /// template or graph, normal maps, every `SurfaceData` field), at the
    /// ray's footprint: reflections, a specular consumer, the reference.
    #[default]
    Full,
}

/// A batch of rays a consumer writes each frame and the kinds' tracers
/// answer (module docs). Its buffers are graph resources under these names;
/// the consumer owns them ([`StreamBuffers`]).
const fn rows(name: &'static str, id: &'static str, stride: u64) -> Contract<Buffer> {
    Contract::buffer(name, Layout { id, stride })
}

/// A pass's ports of one [`Stream`].
#[derive(Clone, Copy, Debug)]
pub struct StreamPorts {
    pub header: Port<Buffer>,
    pub rays: Port<Buffer>,
    pub hits: Port<Buffer>,
    pub surfaces: Option<Port<Buffer>>,
    pub origins: Option<Port<Buffer>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Stream {
    pub name: &'static str,
    pub class: RayClass,
    /// The most rays it holds.
    pub capacity: u32,
    /// Rays come in runs of this many rows from one origin ([`Self::run`];
    /// 1: no runs).
    pub run: u32,
    /// What a nearest-hit stream needs of each hit's surface
    /// ([`Self::with_detail`]; [`SurfaceDetail::Full`] unless the
    /// consumer asks for less; occlusion streams write none).
    pub detail: SurfaceDetail,
    /// Whether its rays may meet lights' own surfaces ([`Self::meeting_lights`]):
    /// a tracer whose every surface is a sampled light (the lights' shapes
    /// and a sun's disc) answers only such streams.
    pub meets_lights: bool,
    /// Whether its rays meet the media they cross ([`Self::through_media`]).
    pub media: bool,
    /// Whether the kinds that draw shadow maps are answered from them
    /// ([`Self::from_shadow_maps`]).
    pub shadow_maps: bool,
    /// [`StreamHeader`], one.
    pub header: &'static str,
    /// [`SceneRay`] rows.
    pub rays: &'static str,
    /// [`SceneHit`] rows, one a ray.
    pub hits: &'static str,
    /// [`SceneSurface`] rows, one a ray ([`RayClass::Nearest`] only).
    pub surfaces: Option<&'static str>,
    /// Optional per-ray surface origin ids (`u32` rows, [`SceneHit::ORIGIN_SURFACE`]
    /// or `0`), enabled by [`Self::with_origins`] for [`RayClass::Nearest`].
    pub origins: Option<&'static str>,
}

impl Stream {
    /// The stream `name` (unique in a graph: its resources are
    /// `<name>_ray_header`, `<name>_rays`, `<name>_hits`, `<name>_surfaces`).
    pub fn new(name: &'static str, class: RayClass, capacity: u32) -> Self {
        let resource = |suffix: &str| crate::static_name(&format!("{name}_{suffix}"));
        Self {
            name,
            class,
            capacity,
            run: 1,
            detail: SurfaceDetail::Full,
            meets_lights: false,
            media: false,
            shadow_maps: false,
            header: resource("ray_header"),
            rays: resource("rays"),
            hits: resource("hits"),
            surfaces: (class == RayClass::Nearest).then(|| resource("surfaces")),
            origins: None,
        }
    }

    pub fn header_contract(&self) -> Contract<Buffer> {
        rows(self.header, "helio.ray_header", StreamHeader::BYTES)
    }

    pub fn rays_contract(&self) -> Contract<Buffer> {
        rows(self.rays, "helio.scene_ray", SceneRay::BYTES)
    }

    pub fn hits_contract(&self) -> Contract<Buffer> {
        rows(self.hits, "helio.scene_hit", SceneHit::BYTES)
    }

    pub fn surfaces_contract(&self) -> Option<Contract<Buffer>> {
        self.surfaces
            .map(|name| rows(name, "helio.scene_surface", SceneSurface::BYTES))
    }

    pub fn origins_contract(&self) -> Option<Contract<Buffer>> {
        self.origins
            .map(|name| rows(name, "helio.ray_origin", ORIGIN_BYTES))
    }

    /// The ports of the pass that makes and publishes the buffers ([`StreamBuffers`]).
    pub fn declare_owner(&self, io: &mut Io) -> StreamPorts {
        StreamPorts {
            header: {
                let c = self.header_contract();
                io.publish(c.name, c)
            },
            rays: {
                let c = self.rays_contract();
                io.publish(c.name, c)
            },
            hits: {
                let c = self.hits_contract();
                io.publish(c.name, c)
            },
            surfaces: self.surfaces_contract().map(|c| io.publish(c.name, c)),
            origins: self.origins_contract().map(|c| io.publish(c.name, c)),
        }
    }

    /// The ports of a pass that answers the rays: it reads them and writes the hits.
    pub fn declare_tracer(&self, io: &mut Io) -> StreamPorts {
        StreamPorts {
            header: {
                let c = self.header_contract();
                io.read(c.name, c)
            },
            rays: {
                let c = self.rays_contract();
                io.read(c.name, c)
            },
            hits: {
                let c = self.hits_contract();
                io.modify(c.name, c, Access::StorageReadWrite)
            },
            surfaces: self
                .surfaces_contract()
                .map(|c| io.modify(c.name, c, Access::StorageReadWrite)),
            origins: self
                .origins_contract()
                .map(|c| io.modify(c.name, c, Access::StorageReadWrite)),
        }
    }

    /// The ports of a pass that reads the answers.
    pub fn declare_reader(&self, io: &mut Io) -> StreamPorts {
        StreamPorts {
            header: {
                let c = self.header_contract();
                io.read(c.name, c)
            },
            rays: {
                let c = self.rays_contract();
                io.read(c.name, c)
            },
            hits: {
                let c = self.hits_contract();
                io.read(c.name, c)
            },
            surfaces: self.surfaces_contract().map(|c| io.read(c.name, c)),
            origins: self.origins_contract().map(|c| io.read(c.name, c)),
        }
    }

    /// Enables a per-ray surface-origin buffer (`<name>_origins`, 4 B/row) for
    /// a [`RayClass::Nearest`] stream so tracers recognize rays leaving a
    /// surface they cannot name ([`SceneHit::ORIGIN_SURFACE`]).
    pub fn with_origins(mut self) -> Self {
        if self.class == RayClass::Nearest {
            self.origins = Some(crate::static_name(&format!("{}_origins", self.name)));
        }
        self
    }

    /// A stream whose rays come in runs of `run` consecutive rows, from row
    /// 0 (the last run may be short), the rays of a run sharing their origin,
    /// caster mask and coordinate space: a probe's rays, a hit's shadow rays toward several
    /// lights, a pixel's primary and its samples. A tracer whose cost has a
    /// part that depends on the origin alone (placing it in the kind's own
    /// structure: a voxel terrain's chunk trees) may pay it once a run; one
    /// with none (a TLAS query) ignores it. This is the origin coherence a
    /// wavefront tracer recovers by sorting rays, stated by the consumer
    /// that made the rays that way.
    pub fn with_run(mut self, run: u32) -> Self {
        self.run = run.max(1);
        self
    }

    /// A stream whose hits need only `detail` of their surface
    /// ([`SurfaceDetail`]).
    pub fn with_detail(mut self, detail: SurfaceDetail) -> Self {
        self.detail = detail;
        self
    }

    /// An occlusion stream answered from the frame's shadow maps for the kinds
    /// that draw into them: such a kind's own tracer leaves the stream alone
    /// (it may cost nothing: no pass), and the shadow maps' tracer
    /// ([`RegisterRayTracer::occlusion_tracer`]) stands for it. A kind that
    /// draws no shadow map still traces it. What a device without ray queries
    /// gets, chosen for one stream.
    pub fn from_shadow_maps(mut self, shadow_maps: bool) -> Self {
        self.shadow_maps = shadow_maps && self.class == RayClass::Occlusion;
        self
    }

    /// A nearest-hit stream whose rays meet the lights' own surfaces too (a
    /// rect light's face, a sun's disc), for a consumer that counts what
    /// they emit once: by multiple importance sampling against its light
    /// samples at the point each ray left (`light_samples::pdf`), or where it
    /// takes no light sample whose technique covers those lights. A consumer
    /// whose receiver takes those lights as direct light by other means (a
    /// pixel's lighting model) leaves them out, so they are not counted
    /// twice.
    pub fn meeting_lights(mut self) -> Self {
        self.meets_lights = true;
        self
    }

    /// A stream whose rays meet the media they cross (fog, smoke, clouds) as
    /// they meet surfaces: at a distance drawn by the medium's density, one
    /// draw a ray, so what a consumer learns is right in the mean of many
    /// rays. A nearest hit whose tracer is one of [`media`]'s is a point in a
    /// medium, its row a `SceneMedium` ([`MEDIUM_SNIPPET`]); an occlusion
    /// ray is stopped there. For a consumer that takes means and can wait for
    /// them (the reference); the frame's own passes read the media's
    /// published pictures instead.
    pub fn through_media(mut self) -> Self {
        self.media = true;
        self
    }

    /// The frame statistic counting this stream's rays (`rays.<name>`): the
    /// consumer adds its count each frame, so a host reads rays per signal.
    pub fn stat(&self, stats: &helio_core::FrameStats) -> helio_core::StatSlot {
        stats.slot(&format!("rays.{}", self.name))
    }
}

/// Bytes of a row of a stream's origins (a `u32`).
const ORIGIN_BYTES: u64 = 4;

/// The buffer of a stream's or a batch's [`StreamHeader`], held across frames.
pub fn header_buffer(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: StreamHeader::BYTES,
        usage: wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Writes the header of a frame holding `count` rays, for a consumer that
/// knows its count on the CPU (one that compacts on the GPU writes the header
/// there).
pub fn set_count(queue: &wgpu::Queue, header: &wgpu::Buffer, count: u32) {
    helio_core::upload::write_buffer(
        queue,
        header,
        0,
        bytemuck::bytes_of(&StreamHeader::of(count)),
    );
}

/// A stream's buffers, made by its consumer's generator pass, which writes the
/// header and the rays, clears the hits each frame ([`Self::clear`]) and
/// publishes them ([`Self::publish`]). The rows are the frame's
/// ([`Self::of_frame`]): shared with the frame's other stages, since no
/// stream's rows outlive it. A consumer outside a graph, or one shown rarely
/// enough to drop them whole, holds its own ([`Self::new`]).
pub struct StreamBuffers {
    /// The rays the rows are for: the buffers may be larger.
    rows: u64,
    pub header: wgpu::Buffer,
    pub rays: wgpu::Buffer,
    pub hits: wgpu::Buffer,
    pub surfaces: Option<wgpu::Buffer>,
    pub origins: Option<wgpu::Buffer>,
}

impl StreamBuffers {
    /// Row buffers for this frame, up to `stream`'s capacity, under the
    /// columns of the calling pass's `ports`
    /// ([`helio_core::PassContext::lease_buffer`]); `header` is the
    /// consumer's own ([`header_buffer`]).
    pub fn of_frame(
        ctx: &helio_core::PassContext<'_>,
        stream: &Stream,
        ports: &StreamPorts,
        header: &wgpu::Buffer,
    ) -> Self {
        let rows = u64::from(stream.capacity.max(1));
        let lease = |port, label, bytes| ctx.lease_buffer(port, label, rows * bytes);
        Self {
            rows,
            header: header.clone(),
            rays: lease(ports.rays, "Ray stream rays", SceneRay::BYTES),
            hits: lease(ports.hits, "Ray stream hits", SceneHit::BYTES),
            surfaces: ports
                .surfaces
                .map(|port| lease(port, "Ray stream surfaces", SceneSurface::BYTES)),
            origins: ports
                .origins
                .map(|port| lease(port, "Ray stream origins", ORIGIN_BYTES)),
        }
    }

    pub fn new(device: &wgpu::Device, stream: &Stream) -> Self {
        let rows = u64::from(stream.capacity.max(1));
        let buffer = |what: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{} {what}", stream.name)),
                size,
                usage: usage | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            rows,
            header: header_buffer(device, &format!("{} ray header", stream.name)),
            rays: buffer("rays", rows * SceneRay::BYTES, wgpu::BufferUsages::empty()),
            hits: buffer("hits", rows * SceneHit::BYTES, wgpu::BufferUsages::COPY_SRC),
            surfaces: stream.surfaces.map(|_| {
                buffer(
                    "surfaces",
                    rows * SceneSurface::BYTES,
                    wgpu::BufferUsages::COPY_SRC,
                )
            }),
            origins: stream
                .origins
                .map(|_| buffer("origins", rows * ORIGIN_BYTES, wgpu::BufferUsages::empty())),
        }
    }

    /// Writes the header of a frame holding `count` rays, for a consumer
    /// that knows its count on the CPU (one that compacts on the GPU writes
    /// the header there).
    pub fn set_count(&self, queue: &wgpu::Queue, count: u32) {
        set_count(queue, &self.header, count);
    }

    /// Clears the hits: no ray has met anything, every occlusion ray gets
    /// through. The generator records it before the tracers run.
    pub fn clear(&self, cmds: &mut helio_core::CommandRecorder<'_>) {
        cmds.clear_buffer(&self.hits, 0, Some(self.rows * SceneHit::BYTES));
        if let Some(origins) = &self.origins {
            cmds.clear_buffer(origins, 0, Some(self.rows * ORIGIN_BYTES));
        }
    }

    /// Publishes the buffers on the ports that declared them.
    pub fn publish(&self, ports: &StreamPorts, io: &mut helio_core::PassIo<'_>) {
        io.publish_buffer(ports.header, &self.header);
        io.publish_buffer(ports.rays, &self.rays);
        io.publish_buffer(ports.hits, &self.hits);
        if let (Some(port), Some(surfaces)) = (ports.surfaces, &self.surfaces) {
            io.publish_buffer(port, surfaces);
        }
        if let (Some(port), Some(origins)) = (ports.origins, &self.origins) {
            io.publish_buffer(port, origins);
        }
    }
}

/// Whether a stream's rays were answered in full this frame: by every tracer,
/// for all the geometry it knows of. A tracer that knows geometry it could
/// not trace this frame (its kernels still compiling, what it walks not yet
/// drawn) says so ([`Self::short`]), and its rows then miss that geometry:
/// a consumer that keeps what its rays find over frames (a radiance cache, a
/// probe's history) holds instead of taking them ([`Self::complete`]), so a
/// tracer that is late is not taken for geometry that is not there. Geometry
/// that is not there (nothing of the kind in the scene, chunks or meshes
/// still streaming in, whose stand-ins a tracer does trace) is no shortfall.
///
/// One a stream a graph ([`answers`]), set on the CPU while the frame
/// records, in graph order: the consumer's generator pass starts the frame
/// ([`Self::begin`]) in its `execute`, before the tracers' passes; a
/// tracer's pass marks it in its `execute`; the consumer's pass that reads
/// the hits asks in its `execute`, after them.
#[derive(Debug, Default)]
pub struct Answers {
    short: AtomicBool,
}

impl Answers {
    /// A new frame's rays: none short yet (the consumer's generator).
    pub fn begin(&self) {
        self.short.store(false, Ordering::Relaxed);
    }

    /// A tracer could not trace geometry it knows of this frame.
    pub fn short(&self) {
        self.short.store(true, Ordering::Relaxed);
    }

    /// Whether every tracer answered in full since [`Self::begin`].
    pub fn complete(&self) -> bool {
        !self.short.load(Ordering::Relaxed)
    }
}

#[derive(Default)]
struct StreamAnswers(Vec<(&'static str, Arc<Answers>)>);

/// The [`Answers`] of `stream` in the graph being built: the same for its
/// consumer's passes and every tracer's.
pub fn answers(env: &mut BuildEnv<'_>, stream: &Stream) -> Arc<Answers> {
    let all = &mut env.shared(StreamAnswers::default).0;
    if let Some((_, answers)) = all.iter().find(|(name, _)| *name == stream.name) {
        return answers.clone();
    }
    let answers = Arc::new(Answers::default());
    all.push((stream.name, answers.clone()));
    answers
}

/// A tracer's number in the hits it writes (`scene_nearest`'s `tracer`): 1 and
/// up, in registration order; 0 is no hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TracerId(pub u32);

/// Adds a tracer's passes for one stream to the graph being built.
pub type TracerBuild =
    Arc<dyn Fn(&mut NodeBuild<'_, '_>, &Stream, TracerId) -> Result<(), String> + Send + Sync>;

/// A kind's answer to every ray stream (module docs).
#[derive(Clone)]
pub struct Tracer {
    /// The kind, for diagnostics (`meshes`, `voxel`).
    pub name: &'static str,
    /// Whether the tracer can run in this graph (hardware ray queries on the
    /// device, say). `false`: it adds no pass, and its geometry is not seen.
    pub supported: Arc<dyn Fn(&BuildEnv<'_>) -> bool + Send + Sync>,
    /// Adds the passes that trace `stream`: they read its header and rays
    /// and write, into each row of its hits, the nearer of what the row
    /// holds and this kind's hit (`scene_hit_reach`, `scene_nearest`), from
    /// the ray's origin itself (a consumer whose rays leave a surface starts
    /// them off it: a tracer adds no offset of its own); for
    /// [`RayClass::Occlusion`], what the row lets through times what this
    /// kind's geometry does (`scene_occlusion`), keeping the row's light and
    /// origin words as the consumer seeded them ([`SceneHit::ask`]: a tracer
    /// may read them, never writes them). One indirect dispatch over
    /// the header's groups ([`GROUP`] invocations each). On a frame where
    /// the kind has nothing to trace the pass does nothing; on one where it
    /// knows geometry it cannot trace yet, it marks the stream's
    /// [`Answers::short`] ([`answers`]).
    pub trace: TracerBuild,
    /// Adds the passes that write the [`SceneSurface`] of every hit whose
    /// tracer is this one, once every tracer has traced
    /// ([`RayClass::Nearest`] streams only). A tracer may instead write a
    /// hit's surface in its trace pass as it takes the hit (then it adds no
    /// surface pass): a tracer that takes the row later writes its own, so
    /// every row holds the surface of the tracer it names either way.
    pub surface: TracerBuild,
    /// Adds the passes that say what this kind's thin sheets let through of
    /// the light coming back along each nearest-hit ray, once every hit has
    /// its surface: the sheets nearer than the row's hit, whichever tracer
    /// found it, into its surface's `way`; along the whole ray where the row
    /// has none, into `SceneHit::b` (`scene_stopped`, which multiplies in
    /// what other kinds stopped). A kind whose geometry stops every ray it
    /// meets adds none ([`no_way`]).
    pub way: TracerBuild,
}

/// The [`Tracer::way`] of a kind without sheets.
pub fn no_way() -> TracerBuild {
    Arc::new(|_, _, _| Ok(()))
}

/// What kind of stream a registered tracer answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TracerKind {
    /// Full geometry tracer: answers both `Nearest` and `Occlusion` streams.
    Geometry,
    /// Light surfaces only: answers `Nearest` streams with `meets_lights`.
    Lights,
    /// A medium: answers the streams that cross media ([`Stream::media`]),
    /// both classes, after every other tracer.
    Medium,
    /// Occlusion-only tracer (e.g., shadow-atlas fallback on no-RQ hardware):
    /// answers `Occlusion` streams only, never `Nearest`.
    Occlusion,
}

/// The offered tracers in registration order, each tagged by [`TracerKind`].
#[derive(Default)]
struct Tracers(Vec<(Tracer, TracerKind)>);

/// What a feature registers its kind's tracer through.
pub trait RegisterRayTracer {
    /// Registers `tracer` for every graph built with this feature.
    fn ray_tracer(&mut self, tracer: Tracer);

    /// Registers `tracer`, whose every surface is a sampled light's (a rect
    /// light's face, a sun's disc), for every graph built with this
    /// feature: it answers only streams that meet lights
    /// ([`Stream::meeting_lights`]) and is no geometry: it casts no shadow
    /// and a consumer whose rays only it could answer builds nothing
    /// ([`traced`] does not count it).
    fn light_tracer(&mut self, tracer: Tracer);

    /// Registers a medium's tracer, for every graph built with this feature:
    /// it answers only streams that cross media ([`Stream::through_media`]).
    /// Its trace passes run after every surface's tracer, so a row holds how
    /// far the ray goes (`scene_hit_reach`). It draws where the ray meets its
    /// own medium before that (`medium_track`) and, if it does, takes the row
    /// (`scene_nearest`, and a `SceneMedium` in the surface row, written in
    /// the same pass), or stops the occlusion ray (`scene_occlusion_at`).
    ///
    /// Media need no order and do not know each other: the nearest of
    /// independent draws is a draw from the media together, where they
    /// overlap too.
    fn medium_tracer(&mut self, tracer: Tracer);

    /// Registers an occlusion-only tracer (for example, a shadow-atlas
    /// occlusion fallback, active when hardware ray queries are unavailable or
    /// a stream asks for the maps: [`Stream::from_shadow_maps`]).
    /// It answers [`RayClass::Occlusion`] streams only and does not count
    /// toward [`traced`] (which measures full nearest-hit geometry tracers);
    /// occlusion consumers check [`traced_occlusion`].
    fn occlusion_tracer(&mut self, tracer: Tracer);
}

impl RegisterRayTracer for FeatureRegistrar<'_> {
    fn ray_tracer(&mut self, tracer: Tracer) {
        self.prepare(Arc::new(move |env| offer(env, tracer.clone())));
    }

    fn light_tracer(&mut self, tracer: Tracer) {
        self.prepare(Arc::new(move |env| offer_light_tracer(env, tracer.clone())));
    }

    fn medium_tracer(&mut self, tracer: Tracer) {
        self.prepare(Arc::new(move |env| {
            offer_medium_tracer(env, tracer.clone())
        }));
    }

    fn occlusion_tracer(&mut self, tracer: Tracer) {
        self.prepare(Arc::new(move |env| {
            offer_occlusion_tracer(env, tracer.clone())
        }));
    }
}

/// Offers `tracer` to the graph being built ([`RegisterRayTracer`] does it
/// for a feature; a test or a host without features calls it directly).
///
/// # Panics
///
/// Past [`MAX_TRACERS`] tracers.
pub fn offer(env: &mut BuildEnv<'_>, tracer: Tracer) {
    push(env, tracer, TracerKind::Geometry);
}

/// Offers a tracer of lights' surfaces ([`RegisterRayTracer::light_tracer`]).
///
/// # Panics
///
/// Past [`MAX_TRACERS`] tracers.
pub fn offer_light_tracer(env: &mut BuildEnv<'_>, tracer: Tracer) {
    push(env, tracer, TracerKind::Lights);
}

/// Offers a medium's tracer ([`RegisterRayTracer::medium_tracer`]).
///
/// # Panics
///
/// Past [`MAX_TRACERS`] tracers.
pub fn offer_medium_tracer(env: &mut BuildEnv<'_>, tracer: Tracer) {
    push(env, tracer, TracerKind::Medium);
}

/// Offers an occlusion-only tracer ([`RegisterRayTracer::occlusion_tracer`]).
///
/// # Panics
///
/// Past [`MAX_TRACERS`] tracers.
pub fn offer_occlusion_tracer(env: &mut BuildEnv<'_>, tracer: Tracer) {
    push(env, tracer, TracerKind::Occlusion);
}

fn push(env: &mut BuildEnv<'_>, tracer: Tracer, kind: TracerKind) {
    let tracers = &mut env.shared(Tracers::default).0;
    assert!(
        tracers.len() < MAX_TRACERS,
        "a frame holds at most {MAX_TRACERS} ray tracers"
    );
    tracers.push((tracer, kind));
}

/// The tracers that can run in this graph, each with its id and kind.
fn supported_all(env: &mut BuildEnv<'_>) -> Vec<(TracerId, Tracer, TracerKind)> {
    let tracers = env.shared(Tracers::default).0.clone();
    tracers
        .into_iter()
        .enumerate()
        .filter(|(_, (tracer, _))| (tracer.supported)(env))
        .map(|(index, (tracer, kind))| (TracerId(index as u32 + 1), tracer, kind))
        .collect()
}

/// Whether a ray's miss in this graph may only be geometry it cannot see: the
/// device traces no hardware rays and a registered geometry tracer cannot run
/// without them. With hardware rays a tracer that stays out (the loose ground
/// in a capture) leaves out what its view does not hold.
pub fn geometry_unseen(env: &mut BuildEnv<'_>) -> bool {
    !helio_feature_api::ray_queries_supported(env)
        && env
            .shared(Tracers::default)
            .0
            .clone()
            .iter()
            .any(|(tracer, kind)| *kind == TracerKind::Geometry && !(tracer.supported)(env))
}

/// The geometry's tracers that can run in this graph, each with its id.
fn supported(env: &mut BuildEnv<'_>) -> Vec<(TracerId, Tracer)> {
    supported_all(env)
        .into_iter()
        .filter(|(_, _, kind)| *kind == TracerKind::Geometry)
        .map(|(id, tracer, _)| (id, tracer))
        .collect()
}

/// How many tracers of geometry would answer a [`RayClass::Nearest`] stream
/// in this graph: a consumer whose nearest-hit rays nothing can trace builds
/// nothing.
pub fn traced(env: &mut BuildEnv<'_>) -> usize {
    supported(env).len()
}

/// How many tracers would answer a [`RayClass::Occlusion`] stream in this
/// graph (full geometry tracers plus occlusion-only tracers such as a shadow
/// atlas fallback).
pub fn traced_occlusion(env: &mut BuildEnv<'_>) -> usize {
    supported_all(env)
        .into_iter()
        .filter(|(_, _, kind)| matches!(kind, TracerKind::Geometry | TracerKind::Occlusion))
        .count()
}

/// The media's tracers in this graph, bit `n` for tracer `n`: how a consumer
/// of a stream that crosses media tells a point in one from a surface
/// (`scene_hit_tracer`).
pub fn media(env: &mut BuildEnv<'_>) -> u32 {
    supported_all(env)
        .iter()
        .filter(|(_, _, kind)| *kind == TracerKind::Medium)
        .fold(0, |bits, (id, _, _)| bits | 1 << id.0)
}

/// The id the tracer registered as `name` writes into its hits in this
/// graph (`None`: not registered, or unsupported here): how a kind's light
/// sampler knows its own tracer's hits.
pub fn id_of(env: &mut BuildEnv<'_>, name: &str) -> Option<TracerId> {
    supported_all(env)
        .into_iter()
        .find(|(_, tracer, _)| tracer.name == name)
        .map(|(id, _, _)| id)
}

/// The names of the geometry's tracers that would answer a stream in this
/// graph.
pub fn tracer_names(env: &mut BuildEnv<'_>) -> Vec<&'static str> {
    supported(env)
        .into_iter()
        .map(|(_, tracer)| tracer.name)
        .collect()
}

/// Adds every tracer's passes for `stream`, after the consumer's generator
/// pass and before whatever reads the hits: each tracer's trace passes in
/// registration order (the lights' surfaces' only for a stream that meets
/// lights; occlusion-only tracers only for [`RayClass::Occlusion`]; the
/// media's last, only for a stream that crosses them), then
/// (for [`RayClass::Nearest`]) each one's surface passes,
/// then each one's way passes.
/// Returns how many tracers answered (`Geometry` for `Nearest`,
/// `Geometry | Occlusion` for `Occlusion`).
pub fn trace(build: &mut NodeBuild<'_, '_>, stream: &Stream) -> Result<usize, String> {
    build.hidden(|build| add_trace(build, stream))
}

/// [`trace`]'s passes: the requesting node's pins are not theirs.
fn add_trace(build: &mut NodeBuild<'_, '_>, stream: &Stream) -> Result<usize, String> {
    let mut tracers: Vec<(TracerId, Tracer, TracerKind)> = supported_all(build.env)
        .into_iter()
        .filter(|(_, _, kind)| match kind {
            TracerKind::Geometry => true,
            TracerKind::Lights => stream.meets_lights && stream.class == RayClass::Nearest,
            TracerKind::Occlusion => stream.class == RayClass::Occlusion,
            TracerKind::Medium => stream.media,
        })
        .collect();
    // A medium's draw ends at the nearest surface.
    tracers.sort_by_key(|(_, _, kind)| *kind == TracerKind::Medium);
    for (id, tracer, _) in &tracers {
        (tracer.trace)(build, stream, *id)
            .map_err(|error| format!("{}'s tracer of `{}`: {error}", tracer.name, stream.name))?;
    }
    if stream.class == RayClass::Nearest {
        for (id, tracer, _) in &tracers {
            (tracer.surface)(build, stream, *id).map_err(|error| {
                format!("{}'s surfaces of `{}`: {error}", tracer.name, stream.name)
            })?;
        }
        for (id, tracer, _) in &tracers {
            (tracer.way)(build, stream, *id)
                .map_err(|error| format!("{}'s way of `{}`: {error}", tracer.name, stream.name))?;
        }
    }
    Ok(tracers
        .iter()
        .filter(|(_, _, kind)| !matches!(kind, TracerKind::Lights | TracerKind::Medium))
        .count())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_have_their_contract_sizes() {
        assert_eq!(StreamHeader::BYTES, 16);
        assert_eq!(SceneRay::BYTES, 32);
        assert_eq!(SceneHit::BYTES, 16);
        assert_eq!(SceneSurface::BYTES, 36);
    }

    #[test]
    fn a_cone_keeps_its_spread_mask_and_width() {
        let ray = SceneRay::new(
            [0.0; 3],
            1.0,
            [0.0, 1.0, 0.0],
            SceneRay::cone(0.0, 0.443, MASK_ALL),
        );
        // The spread within its 6 mantissa bits (0.8%).
        assert!(
            (ray.spread() / 0.443 - 1.0).abs() < 0.008,
            "{}",
            ray.spread()
        );
        assert_eq!(ray.mask(), MASK_ALL);
        assert_eq!(ray.width(), 0.0);
        // Widths keep within their step (2^(1/16) either way), from a
        // micrometre to kilometres; the other fields are untouched.
        for width in [1e-6f32, 0.002, 0.1, 1.0, 37.5, 3000.0] {
            let ray = SceneRay::new(
                [0.0; 3],
                1.0,
                [0.0, 1.0, 0.0],
                SceneRay::cone(width, 0.01, MASK_STATIC),
            );
            let ratio = ray.width() / width;
            assert!(
                (0.957..1.045).contains(&ratio),
                "{width} -> {}",
                ray.width()
            );
            assert!((ray.spread() / 0.01 - 1.0).abs() < 0.008);
            assert_eq!(ray.mask(), MASK_STATIC);
            assert_eq!(ray.space(), SPACE_ANY);
        }
        // Halves round to nearest and survive their range's ends.
        assert_eq!(half_value(half_bits(1.0)), 1.0);
        assert_eq!(half_value(half_bits(0.5)), 0.5);
        assert_eq!(half_value(half_bits(65504.0)), 65504.0);
        assert_eq!(half_value(half_bits(1e9)), 65504.0);
        assert_eq!(half_bits(0.0), 0);
        let tiny = half_value(half_bits(1e-6));
        assert!((tiny - 1e-6).abs() < 6e-8, "{tiny}");
        // A spread past the largest the cone holds: the largest.
        let wide = SceneRay::new([0.0; 3], 1.0, [0.0, 1.0, 0.0], SceneRay::cone(0.0, 1e9, 0));
        assert_eq!(wide.spread(), 65024.0);
        // A space takes its bits and leaves the cone's.
        let placed = wide.in_space(space_of_slot(255));
        assert_eq!(placed.space(), 256);
        assert_eq!(placed.spread(), wide.spread());
        assert_eq!(placed.width(), wide.width());
        assert_eq!(placed.mask(), 0);
        assert_eq!(placed.in_space(SPACE_ANY), wide);
    }

    #[test]
    fn a_header_covers_its_rays() {
        assert_eq!(StreamHeader::of(0).groups, [0, 1, 1]);
        assert_eq!(StreamHeader::of(1).groups, [1, 1, 1]);
        assert_eq!(StreamHeader::of(64).groups, [1, 1, 1]);
        assert_eq!(StreamHeader::of(65).groups, [2, 1, 1]);
    }

    #[test]
    fn unit_vectors_survive_packing() {
        // The angle between the two, by their cross product in f64 (an f32
        // dot product cannot tell angles this small from none).
        let mut worst = 0.0f64;
        for i in 0..2000 {
            // A spherical Fibonacci set: every octant, both hemispheres.
            let z = 1.0 - 2.0 * (i as f32 + 0.5) / 2000.0;
            let r = (1.0 - z * z).sqrt();
            let phi = i as f32 * 2.399_963_1;
            let n = [r * phi.cos(), r * phi.sin(), z];
            let [a, b, c] = n.map(f64::from);
            let [x, y, z] = unpack_unit(pack_unit(n)).map(f64::from);
            let cross = [b * z - c * y, c * x - a * z, a * y - b * x];
            let sine = cross.iter().map(|v| v * v).sum::<f64>().sqrt();
            worst = worst.max(sine.asin());
        }
        // Under a hundredth of a degree (16 bits an axis).
        assert!(worst < 1e-4, "{worst} rad");
        // An axis exactly: a wall's normal stays square to its floor's. Zero is
        // what a target nothing drew holds.
        for axis in 0..3 {
            for sign in [1.0, -1.0] {
                let mut n = [0.0; 3];
                n[axis] = sign;
                assert_eq!(unpack_unit(pack_unit(n)), n);
                assert_ne!(pack_unit(n), 0);
            }
        }
    }

    #[test]
    fn radiance_survives_packing_within_its_precision() {
        for c in [
            [0.0, 0.0, 0.0],
            [1.0, 0.5, 0.25],
            [0.001, 0.002, 0.003],
            [1000.0, 10.0, 0.0],
            [60000.0, 60000.0, 60000.0],
            // The largest channel rounds up to the next exponent.
            [0.999_9, 0.5, 0.1],
        ] {
            let back = unpack_radiance(pack_radiance(c));
            let most = c[0].max(c[1]).max(c[2]);
            for (a, b) in c.iter().zip(back) {
                // Half a step of the shared exponent's 9 bits.
                assert!((a - b).abs() <= most / 256.0 + 1e-6, "{c:?} -> {back:?}");
            }
        }
        // Past the range: clamped, not wrapped.
        let back = unpack_radiance(pack_radiance([1e9, 0.0, 0.0]));
        assert_eq!(back, [65408.0, 0.0, 0.0]);
    }

    #[test]
    fn a_cleared_occlusion_row_lets_everything_through() {
        assert_eq!(SceneHit::default().through(), [1.0; 3]);
        let blocked = SceneHit {
            t: 1.0,
            a: 0,
            b: 1023 | (1023 << 10) | (1023 << 20),
            c: 0,
        };
        assert_eq!(blocked.through(), [0.0; 3]);
    }

    /// The way's answer is the surface's where the ray hit something and the
    /// hit row's where it did not (a surface row is stale there).
    #[test]
    fn the_way_is_read_where_its_ray_ended() {
        let surface = SceneSurface {
            way: 1023,
            ..Default::default()
        };
        let hit = SceneHit {
            t: 2.0,
            b: 1023 << 10,
            ..Default::default()
        };
        assert_eq!(way_through(&hit, &surface), [0.0, 1.0, 1.0]);
        assert_eq!(
            way_through(&SceneHit { t: 0.0, ..hit }, &surface),
            [1.0, 0.0, 1.0]
        );
        let clear = SceneSurface::default();
        assert_eq!(way_through(&hit, &clear), [1.0; 3]);
        assert_eq!(way_through(&SceneHit::default(), &surface), [1.0; 3]);
    }

    #[test]
    fn occlusion_distance_preserves_distance_for_full_and_partial_hits() {
        let none = SceneHit::default();
        assert_eq!(none.occlusion_distance(), 0.0);

        let full = SceneHit {
            t: 14.5,
            a: 0,
            b: 1023 | (1023 << 10) | (1023 << 20),
            c: 0,
        };
        assert_eq!(full.occlusion_distance(), 14.5);

        let partial = SceneHit {
            t: -7.25,
            a: 0,
            b: 512 | (512 << 10) | (512 << 20) | SceneHit::FAR,
            c: 0,
        };
        assert_eq!(partial.occlusion_distance(), 7.25);
        assert!(partial.t < 0.0);
        assert!(partial.far_answered());
    }

    /// An occlusion row's question: the light in `c`, the surface it leaves
    /// in `a` as a nearest hit names it (tracer and payload, never the
    /// inside bit), and nothing stopped.
    #[test]
    fn an_occlusion_row_names_its_light_and_origin() {
        let leaving = SceneHit {
            t: 2.5,
            a: (5 << 28) | SceneHit::INSIDE | 0x0123_4567,
            b: 7,
            c: 9,
        };
        let row = SceneHit::ask(0x3000_0042, leaving.origin());
        assert_eq!(row.light(), 0x3000_0042);
        assert_eq!(row.tracer(), TracerId(5));
        assert_eq!(row.payload(), 0x0123_4567);
        assert!(!row.inside());
        assert_eq!(row.through(), [1.0; 3]);
        assert_eq!(row.t, 0.0);
        // A cleared row says neither.
        assert_eq!(SceneHit::ask(0, 0), SceneHit::default());
        assert_eq!(SceneHit::default().tracer(), TracerId(0));
        // A surface its consumer cannot name: no tracer's, and kept.
        let pixel = SceneHit::ask(7, SceneHit::ORIGIN_SURFACE);
        assert_eq!(pixel.tracer(), TracerId(0));
        assert_eq!(pixel.origin(), SceneHit::ORIGIN_SURFACE);
        assert_eq!(surface_offset([0.0; 3], 0.0), 0.002);
        assert_eq!(surface_offset([-1e3, 2.0, 0.0], 1.0), 0.002 + 4e-3 + 0.01);
    }

    #[test]
    fn a_stream_has_one_answers_a_graph_and_a_short_tracer_marks_it() {
        crate::test_env::with_env(|env| {
            let probes = Stream::new("test_probe", RayClass::Nearest, 128);
            let shadows = Stream::new("test_shadow", RayClass::Occlusion, 128);
            let consumer = answers(env, &probes);
            let tracer = answers(env, &probes);
            assert!(Arc::ptr_eq(&consumer, &tracer));
            assert!(!Arc::ptr_eq(&consumer, &answers(env, &shadows)));
            consumer.begin();
            assert!(consumer.complete());
            tracer.short();
            assert!(!consumer.complete());
            assert!(answers(env, &shadows).complete());
            // The next frame starts complete.
            consumer.begin();
            assert!(consumer.complete());
        });
    }

    #[test]
    fn a_stream_names_its_resources() {
        let nearest = Stream::new("test_probe", RayClass::Nearest, 128);
        assert_eq!(nearest.rays, "test_probe_rays");
        assert_eq!(nearest.hits, "test_probe_hits");
        assert_eq!(nearest.header, "test_probe_ray_header");
        assert_eq!(nearest.surfaces, Some("test_probe_surfaces"));
        assert_eq!(nearest.origins, None);
        let with_origins = nearest.with_origins();
        assert_eq!(with_origins.origins, Some("test_probe_origins"));
        let occlusion = Stream::new("test_shadow", RayClass::Occlusion, 128);
        assert_eq!(occlusion.surfaces, None);
        assert_eq!(occlusion.with_origins().origins, None);
        // The same stream declared twice names the same resources.
        assert_eq!(Stream::new("test_probe", RayClass::Nearest, 128), nearest);
        // No runs unless the consumer says so; a run is at least one ray.
        assert_eq!(nearest.run, 1);
        assert_eq!(nearest.with_run(64).run, 64);
        assert_eq!(nearest.with_run(0).run, 1);
    }

    /// A stream asks for the material in full unless its consumer asks for
    /// less.
    #[test]
    fn a_stream_asks_for_its_surface_detail() {
        let nearest = Stream::new("test_probe", RayClass::Nearest, 128);
        assert_eq!(nearest.detail, SurfaceDetail::Full);
        let diffuse = nearest.with_detail(SurfaceDetail::Diffuse);
        assert_eq!(diffuse.detail, SurfaceDetail::Diffuse);
        assert!(SurfaceDetail::Diffuse < SurfaceDetail::Full);
        // Another detail is another stream's permutation, same resources.
        assert_ne!(diffuse, nearest);
        assert_eq!(diffuse.rays, nearest.rays);
    }

    /// A ray's space is a camera's encoding: any space, or a slot plus one;
    /// overlapping places in two spaces are told apart by it alone.
    #[test]
    fn a_ray_sees_the_spaces_a_camera_would() {
        let ray = SceneRay::new(
            [1.0, 2.0, 3.0],
            10.0,
            [0.0, 1.0, 0.0],
            SceneRay::cone(0.5, 0.25, MASK_ALL),
        );
        assert_eq!(ray.space(), SPACE_ANY);
        assert!(ray.sees_space(0) && ray.sees_space(7));
        let world = ray.in_space(space_of_slot(0));
        assert!(world.sees_space(0) && !world.sees_space(7));
        let pocket = ray.in_space(space_of_slot(7));
        assert!(pocket.sees_space(7) && !pocket.sees_space(0));
        assert_eq!(pocket.origin, world.origin);
        // The highest slot (255) still encodes.
        assert!(ray.in_space(space_of_slot(255)).sees_space(255));
    }

    #[test]
    fn occlusion_only_tracer_answers_occlusion_without_counting_as_geometry() {
        crate::test_env::with_env(|env| {
            let noop: TracerBuild = Arc::new(|_, _, _| Ok(()));
            offer_occlusion_tracer(
                env,
                Tracer {
                    name: "atlas_occlusion",
                    supported: Arc::new(|_| true),
                    trace: noop.clone(),
                    surface: noop,
                    way: no_way(),
                },
            );
            assert_eq!(traced(env), 0);
            assert_eq!(traced_occlusion(env), 1);
            assert!(tracer_names(env).is_empty());
            assert!(id_of(env, "atlas_occlusion").is_some());
        });
    }

    /// Only occlusion can be answered from shadow maps: a nearest-hit stream
    /// that asks for them stays traced.
    #[test]
    fn only_an_occlusion_stream_is_answered_from_shadow_maps() {
        let ask = |class| Stream::new("s", class, 1).from_shadow_maps(true);
        assert!(ask(RayClass::Occlusion).shadow_maps);
        assert!(!ask(RayClass::Nearest).shadow_maps);
        assert!(!Stream::new("s", RayClass::Occlusion, 1).shadow_maps);
    }
}
