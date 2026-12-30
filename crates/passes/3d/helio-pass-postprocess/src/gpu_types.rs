use bytemuck::{Pod, Zeroable};

// ── Tonemap operators ──────────────────────────────────────────────────────────

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TonemapOperator {
    None = 5, // skip tonemapping entirely (clips highlights)
    Aces = 0,
    Filmic = 1,
    Reinhard = 2,
    Uncharted2 = 3,
    Lottes = 4,
    /// AgX (Sobotka): a log encoding in a slightly desaturated working space
    /// and a sigmoid. Bright saturated colours roll toward white instead of
    /// skewing in hue (sunlit grass stays green, not lime).
    Agx = 6,
    /// AgX with its punchy look (Blender's): contrast and saturation in its
    /// display encoding, before it leaves its working space; a deep sky and
    /// rich foliage without AgX's base wash. Colours darker than one EV under
    /// middle grey keep the hue and saturation they have there (darker, not
    /// purer), so shade does not clip to a pure primary.
    AgxPunchy = 7,
    /// A film curve per channel whose slope, toe, shoulder and white clip are
    /// settings (`film_*`). Middle grey stays middle grey.
    FilmAdjustable = 8,
    /// `FilmAdjustable`'s curve in a wide gamut (ACEScg) after white balance and
    /// grading (saturation, contrast, gamma, gain, offset, in that space), with
    /// the ACES glow, red and blue light corrections: shade keeps its hue.
    FilmWideGamut = 9,
}

/// The adjustable film curve's defaults.
pub const FILM_SLOPE: f32 = 0.88;
pub const FILM_TOE: f32 = 0.55;
pub const FILM_SHOULDER: f32 = 0.26;
pub const FILM_WHITE_CLIP: f32 = 0.04;

// ── Exposure mode ──────────────────────────────────────────────────────────────

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExposureMode {
    Manual = 0,
    Auto = 1,
}

// ── HDR output mode ────────────────────────────────────────────────────────────

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdrOutputMode {
    /// Tonemap → sRGB (current behaviour)
    Ldr = 0,
    /// Tonemap → PQ ST 2084 → BT.2020 → 10-bit
    Hdr10 = 1,
    /// Linear float output (scRGB, Windows HDR)
    ScRgb = 2,
    /// Raw HDR float, no tonemap (for external grading or recording)
    Passthrough = 3,
}

/// How bloom puts its light into the picture.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BloomMode {
    /// Light above the threshold is blurred and added on top.
    Add = 0,
    /// All light takes part and `bloom_intensity` is the share that is moved
    /// into the blur: light is scattered, none is added.
    Scatter = 1,
}

/// The vignette's shape.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VignetteModel {
    /// A ramp from the middle of the finished picture.
    Radial = 0,
    /// The cosine-fourth falloff of the lens angle, on scene light.
    Natural = 1,
}

/// The brightness local exposure measures regions against.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalExposurePivot {
    /// What the frame's whole exposure brings to middle grey.
    Exposure = 0,
    /// Auto exposure's metered average, held within its limits, without
    /// compensation.
    MeteredAverage = 1,
}

// ── GpuPostProcessUniforms ─────────────────────────────────────────────────────
//
// The post-settings contract (`POST_SETTINGS`): the flat uniform struct the tone
// map reads each frame, resolved by whoever publishes it (the post plugin blends
// its volumes over the host's baseline) or the host's baseline itself.

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuPostProcessUniforms {
    // ── Exposure (16 bytes) ──
    pub exposure_mode: u32,         // 0 = Manual, 1 = Auto (histogram-based)
    pub exposure_compensation: f32, // EV offset applied after metering
    pub exposure_min: f32,          // min EV for auto exposure
    pub exposure_max: f32,          // max EV for auto exposure

    // ── Bloom (8 x 4 = 32 bytes) ──
    pub bloom_intensity: f32,
    pub bloom_threshold: f32,
    pub bloom_knee: f32,   // soft knee around threshold
    pub bloom_radius: f32, // scatter size (1.0 = default)
    pub bloom_tint: [f32; 3],
    pub bloom_enabled: u32,

    // ── Color Grading (12 x 4 = 48 bytes) ──
    pub color_saturation: [f32; 3],
    pub exposure_speed_up: f32,
    pub color_contrast: [f32; 3],
    pub exposure_speed_down: f32,
    pub color_gamma: [f32; 3],
    pub exposure_sky_weight: f32,
    pub color_gain: [f32; 3],
    pub film_toe: f32, // the film curve's parts sit in the words beside the tone map's
    pub color_offset: [f32; 3],
    pub film_shoulder: f32,

    // ── White balance (16 bytes) ──
    pub white_temp: f32, // correlated colour temperature (K)
    pub white_tint: f32, // green/magenta offset
    pub white_balance_enabled: u32,
    pub film_slope: f32,

    // ── Tonemap (16 bytes) ──
    pub tonemap_operator: u32, // TonemapOperator discriminant
    pub tonemap_exposure: f32, // scene-linear exposure multiplier
    pub tonemap_white_point: f32,
    pub film_white_clip: f32,

    // ── Vignette (32 bytes) ──
    // _pad_vignette aligns vignette_color to a 16-byte boundary, matching
    // WGSL's vec3<f32> alignment requirement (vec3 align = 16).
    pub vignette_intensity: f32,
    pub vignette_smoothness: f32,
    pub vignette_roundness: f32,
    pub _pad_vignette: f32,
    pub vignette_color: [f32; 3],
    pub vignette_enabled: u32,

    // ── Local exposure (16 bytes, offset 192) ──
    // Edge-aware local tone mapping (`postprocess.wgsl`, `cs_local_exposure_*`):
    // the mean EV of each pixel's neighbourhood of similar brightness, from a
    // bilateral grid, is moved toward middle grey by these contrast scales.
    // 1 leaves that side unchanged (all three at 1 turn the effect off).
    // These bytes held the removed post-process chromatic aberration, so
    // every later offset, the SceneDB row split and the flare binding stay.
    pub local_exposure_highlight_contrast: f32, // 192 — regions above middle grey, 0..1
    pub local_exposure_shadow_contrast: f32,    // 196 — regions below middle grey, 0..1
    pub local_exposure_detail_strength: f32,    // 200 — contrast within a region, 1 = kept
    pub local_exposure_pivot: u32,              // 204 — `LocalExposurePivot`

    // ── Film Grain (16 bytes) ──
    pub grain_intensity: f32,
    pub grain_response: f32, // curve exponent
    pub grain_size: f32,
    pub grain_enabled: u32,

    // ── Motion Blur (16 bytes) ──
    pub motion_blur_amount: f32,
    pub motion_blur_max: f32,
    pub motion_blur_enabled: u32,
    pub grain_scales_with_height: u32,

    // ── Per-effect blend weights (8 x 4 = 32 bytes) ──
    pub blend_weight_bloom: f32,
    pub blend_weight_motion_blur: f32,
    pub blend_weight_vignette: f32,
    pub pad_bw_ca: f32,
    pub blend_weight_grain: f32,
    pub blend_weight_exposure: f32,
    pub pad_bw0: f32,
    pub pad_bw1: f32,

    // ── HDR Output (16 bytes) ──
    pub hdr_output_mode: u32,   // 272
    pub hdr_max_nits: f32,      // 276
    pub hdr_ui_brightness: f32, // 280
    pub pad_hdr_end: f32,       // 284

    // ── Advanced Color Grading (48 bytes) ──
    pub lift_color: [f32; 3],          // 288 — shadow tint
    pub pad_lift: f32,                 // 300
    pub gamma_color: [f32; 3],         // 304 — midtone tint
    pub pad_gamma: f32,                // 316
    pub gain_color: [f32; 3],          // 320 — highlight tint
    pub pad_gain: f32,                 // 332
    pub shadows_max: f32,              // 336 — luminance threshold for shadow region
    pub highlights_min: f32,           // 340 — luminance threshold for highlight region
    pub shadow_highlight_balance: f32, // 344 — 0-1 blend between shadow and highlight
    pub hue_shift: f32,                // 348 — global hue rotation (degrees)
    pub lut_from: u32,                 // 352 — grading table faded from (`GradingTables`), 0 none
    pub lut_intensity: f32,            // 356 — blend 0-1 between graded and ungraded
    pub lut_to: u32,                   // 360 — grading table faded to, 0 none
    pub lut_mix: f32,                  // 364 — 0 all `lut_from`, 1 all `lut_to`

    // ── Film settings (48 bytes) ──
    pub shadows_gain: [f32; 3],         // 368
    pub vignette_model: u32,            // 380 — `VignetteModel`
    pub midtones_gain: [f32; 3],        // 384
    pub vignette_natural_strength: f32, // 396
    pub highlights_gain: [f32; 3],      // 400
    pub bloom_mode: u32,                // 412 — `BloomMode`
}

// Total: 416 bytes (26 uniform slots). (The fog block that sat at 272 and the
// lens block that followed the grading words left: fog is the fog plugin's
// media, the lens's settings are the lens plugin's, a post-process volume
// reaches them through the lens's overrides contract.)
//
// This struct is mirrored by hand in shaders/post_settings.wgsl (the snippet every
// reader includes, a post plugin's volume rows embed it). A field added here without
// updating that mirror misreads the buffer silently.
const _: () = assert!(std::mem::size_of::<GpuPostProcessUniforms>() == 416);
const _: () = assert!(std::mem::size_of::<GpuPostProcessUniforms>() % 16 == 0);

// ── Defaults ───────────────────────────────────────────────────────────────────
/// Default local exposure: bright regions keep all of their contrast, shade
/// is lifted toward middle grey (a region 4 EV under it by 1.2 EV), and
/// texture within a region keeps its contrast. Measured on Sponza and the
/// forest (night realism experiments): no GPU cost.
pub const LOCAL_EXPOSURE_HIGHLIGHT_CONTRAST: f32 = 1.0;
pub const LOCAL_EXPOSURE_SHADOW_CONTRAST: f32 = 0.7;
pub const LOCAL_EXPOSURE_DETAIL_STRENGTH: f32 = 1.0;

/// How much auto exposure counts the sky by default (0..1, 1 as much as any
/// other pixel). 0: a planet before black space, and a room with a bright
/// window, are exposed for themselves.
pub const EXPOSURE_SKY_WEIGHT: f32 = 0.0;

impl Default for GpuPostProcessUniforms {
    fn default() -> Self {
        Self {
            exposure_mode: ExposureMode::Manual as u32,
            exposure_compensation: 0.0,
            exposure_min: -4.0,
            exposure_max: 4.0,

            bloom_intensity: 0.3,
            bloom_threshold: 1.0,
            bloom_knee: 0.1,
            bloom_radius: 1.0,
            bloom_tint: [1.0, 1.0, 1.0],
            bloom_enabled: 0,

            color_saturation: [1.0, 1.0, 1.0],
            exposure_speed_up: 0.5,
            color_contrast: [1.0, 1.0, 1.0],
            exposure_speed_down: 1.0,
            color_gamma: [1.0, 1.0, 1.0],
            exposure_sky_weight: EXPOSURE_SKY_WEIGHT,
            color_gain: [1.0, 1.0, 1.0],
            film_toe: FILM_TOE,
            color_offset: [0.0, 0.0, 0.0],
            film_shoulder: FILM_SHOULDER,

            white_temp: 6500.0,
            white_tint: 0.0,
            white_balance_enabled: 0,
            film_slope: FILM_SLOPE,

            tonemap_operator: TonemapOperator::AgxPunchy as u32,
            tonemap_exposure: 1.0,
            tonemap_white_point: 1.0,
            film_white_clip: FILM_WHITE_CLIP,

            vignette_intensity: 0.0,
            vignette_smoothness: 0.5,
            vignette_roundness: 0.5,
            _pad_vignette: 0.0,
            vignette_color: [0.0, 0.0, 0.0],
            vignette_enabled: 0,

            local_exposure_highlight_contrast: LOCAL_EXPOSURE_HIGHLIGHT_CONTRAST,
            local_exposure_shadow_contrast: LOCAL_EXPOSURE_SHADOW_CONTRAST,
            local_exposure_detail_strength: LOCAL_EXPOSURE_DETAIL_STRENGTH,
            local_exposure_pivot: LocalExposurePivot::Exposure as u32,

            grain_intensity: 0.0,
            grain_response: 1.0,
            grain_size: 1.0,
            grain_enabled: 0,

            motion_blur_amount: 0.0,
            motion_blur_max: 64.0,
            motion_blur_enabled: 0,
            grain_scales_with_height: 0,

            blend_weight_bloom: 1.0,
            blend_weight_motion_blur: 1.0,
            blend_weight_vignette: 1.0,
            pad_bw_ca: 0.0,
            blend_weight_grain: 1.0,
            blend_weight_exposure: 1.0,
            pad_bw0: 0.0,
            pad_bw1: 0.0,

            hdr_output_mode: HdrOutputMode::Ldr as u32,
            hdr_max_nits: 1000.0,
            hdr_ui_brightness: 200.0,
            pad_hdr_end: 0.0,

            lift_color: [0.0; 3],
            pad_lift: 0.0,
            gamma_color: [0.0; 3],
            pad_gamma: 0.0,
            gain_color: [1.0; 3],
            pad_gain: 0.0,
            shadows_max: 0.3,
            highlights_min: 0.7,
            shadow_highlight_balance: 0.5,
            hue_shift: 0.0,
            lut_from: 0,
            lut_intensity: 1.0,
            lut_to: 0,
            lut_mix: 1.0,

            shadows_gain: [1.0; 3],
            vignette_model: VignetteModel::Radial as u32,
            midtones_gain: [1.0; 3],
            vignette_natural_strength: 1.0,
            highlights_gain: [1.0; 3],
            bloom_mode: BloomMode::Add as u32,
        }
    }
}

// ── PostProcessSettings (CPU-side, full parameter set) ─────────────────────────
//
// Intended for use in Camera defaults, PostProcessVolume descriptors,
// and as the blending unit for the CPU blender.

#[derive(Clone, Debug)]
pub struct PostProcessSettings {
    // Exposure
    pub exposure_mode: ExposureMode,
    pub exposure_compensation: f32,
    pub exposure_min: f32,
    pub exposure_max: f32,
    pub exposure_speed_up: f32,   // seconds to bright-adapt
    pub exposure_speed_down: f32, // seconds to dark-adapt
    /// How much auto exposure counts a pixel of sky, 0..1 (1: as any other).
    /// Empty space (no light at all) never counts.
    pub exposure_sky_weight: f32,

    // Bloom
    pub bloom_intensity: f32,
    pub bloom_threshold: f32,
    pub bloom_knee: f32,
    pub bloom_radius: f32,
    pub bloom_tint: [f32; 3],
    pub bloom_enabled: bool,
    pub bloom_mode: BloomMode,

    // Color Grading
    pub color_saturation: [f32; 3],
    pub color_contrast: [f32; 3],
    pub color_gamma: [f32; 3],
    pub color_gain: [f32; 3],
    pub color_offset: [f32; 3],
    /// Gains on scene light by tonal range, on top of `color_gain`. The ranges
    /// are split by `shadows_max` and `highlights_min`, in exposed light.
    pub shadows_gain: [f32; 3],
    pub midtones_gain: [f32; 3],
    pub highlights_gain: [f32; 3],

    // White Balance
    pub white_temp: f32,
    pub white_tint: f32,
    pub white_balance_enabled: bool,

    // Tonemap
    pub tonemap_operator: TonemapOperator,
    pub tonemap_exposure: f32,
    pub tonemap_white_point: f32,
    /// The parts of `TonemapOperator::FilmAdjustable`: the steepness of its
    /// straight part (0.4..1.5), the shares of the display's range its toe
    /// (0..0.8) and shoulder (0..0.9) take, and how far above white the
    /// shoulder aims (0..0.2).
    pub film_slope: f32,
    pub film_toe: f32,
    pub film_shoulder: f32,
    pub film_white_clip: f32,

    // Vignette
    pub vignette_intensity: f32,
    pub vignette_smoothness: f32,
    pub vignette_roundness: f32,
    pub vignette_color: [f32; 3],
    pub vignette_enabled: bool,
    pub vignette_model: VignetteModel,
    /// `VignetteModel::Natural` only: 1 is the cosine-fourth law, 0 none; it
    /// multiplies the squared tangent of the lens angle.
    pub vignette_natural_strength: f32,

    // Local exposure: shade and bright regions moved toward middle grey,
    // each by its own contrast scale (1 = unchanged, 0 = flattened to grey),
    // with edges kept (no halos at silhouettes). Detail strength scales the
    // contrast within a region (1 = kept, above 1 sharpened).
    pub local_exposure_highlight_contrast: f32,
    pub local_exposure_shadow_contrast: f32,
    pub local_exposure_detail_strength: f32,
    pub local_exposure_pivot: LocalExposurePivot,

    // Film Grain
    pub grain_intensity: f32,
    pub grain_response: f32,
    pub grain_size: f32,
    pub grain_enabled: bool,
    /// `grain_size` counts pixels of a picture 1080 high and grows with the
    /// output height; off, it counts output pixels.
    pub grain_scales_with_height: bool,

    // Motion Blur
    pub motion_blur_amount: f32,
    pub motion_blur_max: f32,
    pub motion_blur_enabled: bool,

    // Per-effect blend weights (for transitions)
    pub blend_weight_bloom: f32,
    pub blend_weight_motion_blur: f32,
    pub blend_weight_vignette: f32,
    pub blend_weight_grain: f32,
    pub blend_weight_exposure: f32,

    // HDR Output
    pub hdr_output_mode: HdrOutputMode,
    pub hdr_max_nits: f32,
    pub hdr_ui_brightness: f32,

    // Advanced Color Grading
    pub lift_color: [f32; 3],
    pub gamma_color: [f32; 3],
    pub gain_color: [f32; 3],
    pub shadows_max: f32,
    pub highlights_min: f32,
    pub shadow_highlight_balance: f32,
    pub hue_shift: f32,
    /// The colour-grading table ([`crate::GradingTables`]) the picture is
    /// looked up in, counted from 1; 0 for none.
    pub lut_table: u32,
    /// How much of the grade (the wheels and the table) shows: 0 none, 1 all.
    pub lut_intensity: f32,
}

impl PostProcessSettings {
    /// Pack CPU settings into GPU uniform struct.
    pub fn to_gpu(&self) -> GpuPostProcessUniforms {
        GpuPostProcessUniforms {
            exposure_mode: self.exposure_mode as u32,
            exposure_compensation: self.exposure_compensation,
            exposure_min: self.exposure_min,
            exposure_max: self.exposure_max,

            bloom_intensity: self.bloom_intensity,
            bloom_threshold: self.bloom_threshold,
            bloom_knee: self.bloom_knee,
            bloom_radius: self.bloom_radius,
            bloom_tint: self.bloom_tint,
            bloom_enabled: self.bloom_enabled as u32,

            color_saturation: self.color_saturation,
            exposure_speed_up: self.exposure_speed_up,
            color_contrast: self.color_contrast,
            exposure_speed_down: self.exposure_speed_down,
            color_gamma: self.color_gamma,
            exposure_sky_weight: self.exposure_sky_weight,
            color_gain: self.color_gain,
            film_toe: self.film_toe,
            color_offset: self.color_offset,
            film_shoulder: self.film_shoulder,

            white_temp: self.white_temp,
            white_tint: self.white_tint,
            white_balance_enabled: self.white_balance_enabled as u32,
            film_slope: self.film_slope,

            tonemap_operator: self.tonemap_operator as u32,
            tonemap_exposure: self.tonemap_exposure,
            tonemap_white_point: self.tonemap_white_point,
            film_white_clip: self.film_white_clip,

            vignette_intensity: self.vignette_intensity,
            vignette_smoothness: self.vignette_smoothness,
            vignette_roundness: self.vignette_roundness,
            _pad_vignette: 0.0,
            vignette_color: self.vignette_color,
            vignette_enabled: self.vignette_enabled as u32,

            local_exposure_highlight_contrast: self.local_exposure_highlight_contrast,
            local_exposure_shadow_contrast: self.local_exposure_shadow_contrast,
            local_exposure_detail_strength: self.local_exposure_detail_strength,
            local_exposure_pivot: self.local_exposure_pivot as u32,

            grain_intensity: self.grain_intensity,
            grain_response: self.grain_response,
            grain_size: self.grain_size,
            grain_enabled: self.grain_enabled as u32,

            motion_blur_amount: self.motion_blur_amount,
            motion_blur_max: self.motion_blur_max,
            motion_blur_enabled: self.motion_blur_enabled as u32,
            grain_scales_with_height: self.grain_scales_with_height as u32,

            blend_weight_bloom: self.blend_weight_bloom,
            blend_weight_motion_blur: self.blend_weight_motion_blur,
            blend_weight_vignette: self.blend_weight_vignette,
            pad_bw_ca: 0.0,
            blend_weight_grain: self.blend_weight_grain,
            blend_weight_exposure: self.blend_weight_exposure,
            pad_bw0: 0.0,
            pad_bw1: 0.0,

            hdr_output_mode: self.hdr_output_mode as u32,
            hdr_max_nits: self.hdr_max_nits,
            hdr_ui_brightness: self.hdr_ui_brightness,
            pad_hdr_end: 0.0,

            lift_color: self.lift_color,
            pad_lift: 0.0,
            gamma_color: self.gamma_color,
            pad_gamma: 0.0,
            gain_color: self.gain_color,
            pad_gain: 0.0,
            shadows_max: self.shadows_max,
            highlights_min: self.highlights_min,
            shadow_highlight_balance: self.shadow_highlight_balance,
            hue_shift: self.hue_shift,
            lut_from: self.lut_table,
            lut_intensity: self.lut_intensity,
            lut_to: self.lut_table,
            lut_mix: 1.0,

            shadows_gain: self.shadows_gain,
            vignette_model: self.vignette_model as u32,
            midtones_gain: self.midtones_gain,
            vignette_natural_strength: self.vignette_natural_strength,
            highlights_gain: self.highlights_gain,
            bloom_mode: self.bloom_mode as u32,
        }
    }
}

impl Default for PostProcessSettings {
    fn default() -> Self {
        Self {
            exposure_mode: ExposureMode::Manual,
            exposure_compensation: 0.0,
            exposure_min: -4.0,
            exposure_max: 4.0,
            exposure_speed_up: 0.5,
            exposure_speed_down: 1.0,
            exposure_sky_weight: EXPOSURE_SKY_WEIGHT,

            bloom_intensity: 0.3,
            bloom_threshold: 1.0,
            bloom_knee: 0.1,
            bloom_radius: 1.0,
            bloom_tint: [1.0, 1.0, 1.0],
            bloom_enabled: false,
            bloom_mode: BloomMode::Add,

            color_saturation: [1.0, 1.0, 1.0],
            color_contrast: [1.0, 1.0, 1.0],
            color_gamma: [1.0, 1.0, 1.0],
            color_gain: [1.0, 1.0, 1.0],
            color_offset: [0.0, 0.0, 0.0],
            shadows_gain: [1.0; 3],
            midtones_gain: [1.0; 3],
            highlights_gain: [1.0; 3],

            white_temp: 6500.0,
            white_tint: 0.0,
            white_balance_enabled: false,

            // AgX punchy: every host and scene without a look of its own
            // renders the engine's calibrated one, never clipped HDR.
            tonemap_operator: TonemapOperator::AgxPunchy,
            tonemap_exposure: 1.0,
            tonemap_white_point: 1.0,
            film_slope: FILM_SLOPE,
            film_toe: FILM_TOE,
            film_shoulder: FILM_SHOULDER,
            film_white_clip: FILM_WHITE_CLIP,

            vignette_intensity: 0.0,
            vignette_smoothness: 0.5,
            vignette_roundness: 0.5,
            vignette_color: [0.0, 0.0, 0.0],
            vignette_enabled: false,
            vignette_model: VignetteModel::Radial,
            vignette_natural_strength: 1.0,

            local_exposure_highlight_contrast: LOCAL_EXPOSURE_HIGHLIGHT_CONTRAST,
            local_exposure_shadow_contrast: LOCAL_EXPOSURE_SHADOW_CONTRAST,
            local_exposure_detail_strength: LOCAL_EXPOSURE_DETAIL_STRENGTH,
            local_exposure_pivot: LocalExposurePivot::Exposure,

            grain_intensity: 0.0,
            grain_response: 1.0,
            grain_size: 1.0,
            grain_enabled: false,
            grain_scales_with_height: false,

            motion_blur_amount: 0.0,
            motion_blur_max: 64.0,
            motion_blur_enabled: false,

            hdr_output_mode: HdrOutputMode::Ldr,
            hdr_max_nits: 1000.0,
            hdr_ui_brightness: 200.0,

            blend_weight_bloom: 1.0,
            blend_weight_motion_blur: 1.0,
            blend_weight_vignette: 1.0,
            blend_weight_grain: 1.0,
            blend_weight_exposure: 1.0,

            lift_color: [0.0; 3],
            gamma_color: [0.0; 3],
            gain_color: [1.0; 3],
            shadows_max: 0.3,
            highlights_min: 0.7,
            shadow_highlight_balance: 0.5,
            hue_shift: 0.0,
            lut_table: 0,
            lut_intensity: 1.0,
        }
    }
}

/// Override bit indices, in non-padding, non-reserved GPU declaration order, with later
/// additions appended (saved masks keep their meaning). Vector colors use one bit.
/// ALL is the default for authored volumes; a zero mask overrides nothing.
pub struct PostProcessProperty;
#[allow(non_upper_case_globals)]
impl PostProcessProperty {
    pub const ALL: [u32; 4] = [u32::MAX; 4];
    pub const NONE: [u32; 4] = [0; 4];
    pub const EXPOSURE_MODE: usize = 0;
    pub const EXPOSURE_COMPENSATION: usize = 1;
    pub const EXPOSURE_MIN: usize = 2;
    pub const EXPOSURE_MAX: usize = 3;
    pub const BLOOM_INTENSITY: usize = 4;
    pub const BLOOM_THRESHOLD: usize = 5;
    pub const BLOOM_KNEE: usize = 6;
    pub const BLOOM_RADIUS: usize = 7;
    pub const BLOOM_TINT: usize = 8;
    pub const BLOOM_ENABLED: usize = 9;
    pub const COLOR_SATURATION: usize = 10;
    pub const EXPOSURE_SPEED_UP: usize = 11;
    pub const COLOR_CONTRAST: usize = 12;
    pub const EXPOSURE_SPEED_DOWN: usize = 13;
    pub const COLOR_GAMMA: usize = 14;
    pub const COLOR_GAIN: usize = 15;
    pub const COLOR_OFFSET: usize = 16;
    pub const WHITE_TEMP: usize = 17;
    pub const WHITE_TINT: usize = 18;
    pub const WHITE_BALANCE_ENABLED: usize = 19;
    pub const TONEMAP_OPERATOR: usize = 20;
    pub const TONEMAP_EXPOSURE: usize = 21;
    pub const TONEMAP_WHITE_POINT: usize = 22;
    pub const VIGNETTE_INTENSITY: usize = 23;
    pub const VIGNETTE_SMOOTHNESS: usize = 24;
    pub const VIGNETTE_ROUNDNESS: usize = 25;
    pub const VIGNETTE_COLOR: usize = 26;
    pub const VIGNETTE_ENABLED: usize = 27;
    pub const GRAIN_INTENSITY: usize = 28;
    pub const GRAIN_RESPONSE: usize = 29;
    pub const GRAIN_SIZE: usize = 30;
    pub const GRAIN_ENABLED: usize = 31;
    pub const MOTION_BLUR_AMOUNT: usize = 32;
    pub const MOTION_BLUR_MAX: usize = 33;
    pub const MOTION_BLUR_ENABLED: usize = 34;
    pub const BLEND_WEIGHT_BLOOM: usize = 35;
    pub const BLEND_WEIGHT_MOTION_BLUR: usize = 36;
    pub const BLEND_WEIGHT_VIGNETTE: usize = 37;
    pub const BLEND_WEIGHT_GRAIN: usize = 38;
    pub const BLEND_WEIGHT_EXPOSURE: usize = 39;
    // 40..=49 were the fog block's (retired: fog is the fog plugin's media);
    // the numbers are not reused, so saved masks keep their meaning.
    pub const RETIRED: [std::ops::RangeInclusive<usize>; 2] = [40..=49, 62..=83];
    pub const HDR_OUTPUT_MODE: usize = 50;
    pub const HDR_MAX_NITS: usize = 51;
    pub const HDR_UI_BRIGHTNESS: usize = 52;
    pub const LIFT_COLOR: usize = 53;
    pub const GAMMA_COLOR: usize = 54;
    pub const GAIN_COLOR: usize = 55;
    pub const SHADOWS_MAX: usize = 56;
    pub const HIGHLIGHTS_MIN: usize = 57;
    pub const SHADOW_HIGHLIGHT_BALANCE: usize = 58;
    pub const HUE_SHIFT: usize = 59;
    pub const LUT_TABLE: usize = 60;
    pub const LUT_INTENSITY: usize = 61;
    // 63..=83 were the optics block's (retired with it: those settings are their
    // plugin's, and a volume reaches its blendable parameters through that
    // plugin's overrides contract); also in `RETIRED`.
    pub const LOCAL_EXPOSURE_HIGHLIGHT_CONTRAST: usize = 84;
    pub const LOCAL_EXPOSURE_SHADOW_CONTRAST: usize = 85;
    pub const LOCAL_EXPOSURE_DETAIL_STRENGTH: usize = 86;
    pub const EXPOSURE_SKY_WEIGHT: usize = 87;
    pub const FILM_SLOPE: usize = 88;
    pub const FILM_TOE: usize = 89;
    pub const FILM_SHOULDER: usize = 90;
    pub const FILM_WHITE_CLIP: usize = 91;
    pub const VIGNETTE_MODEL: usize = 92;
    pub const VIGNETTE_NATURAL_STRENGTH: usize = 93;
    pub const BLOOM_MODE: usize = 94;
    pub const SHADOWS_GAIN: usize = 95;
    pub const MIDTONES_GAIN: usize = 96;
    pub const HIGHLIGHTS_GAIN: usize = 97;
    pub const LOCAL_EXPOSURE_PIVOT: usize = 98;
    pub const GRAIN_SCALES_WITH_HEIGHT: usize = 99;
    /// One past the last property index.
    pub const COUNT: usize = 100;
    pub fn set(mask: &mut [u32; 4], property: usize, enabled: bool) {
        assert!(property < Self::COUNT);
        let bit = 1 << (property % 32);
        if enabled {
            mask[property / 32] |= bit;
        } else {
            mask[property / 32] &= !bit;
        }
    }
    pub fn contains(mask: &[u32; 4], property: usize) -> bool {
        property < Self::COUNT && mask[property / 32] & (1 << (property % 32)) != 0
    }
}
