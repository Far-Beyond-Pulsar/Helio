//!use helio_prelude
//!use frame_history
//!use frame_hash
//!use frame_half
// Temporal Super-Resolution: a reconstruction dispatch, one resolve dispatch
// and one sharpening draw.
//
// Reconstruct, per input texel that moves by itself (its motion vector):
// where it was last frame, its depth over the 2x2 texels there, the nearest
// kept (FSR 2 reconstructs and dilates depth the same way, for all texels;
// the camera's own parallax is step 3's). Where that is nearer than a
// pixel's own (dilated) depth, a moving object was in front of the pixel
// last frame and has left: history there shows it, at any depth.
//
// The resolve runs over 8x8 tiles of input texels, so its cost follows the
// input and not the output. A tile converts the texels it reads (perceptual
// colour, log luminance, view depth, and what history showed there, step 5)
// once into workgroup memory, then measures the box of step 6 and the
// thin-feature test of step 7 once per texel. Steps 2, 3, 5, 7 and 9 are judged
// once per input texel (`judge`), and the state they learn is kept at the
// input's resolution. Steps 1, 4, 6 and 8 run for each output pixel whose
// centre lies in the tile (`accumulate`), with the verdict of the texel under
// it, and of the nearest sample's where that one keeps less; step 1 takes the
// four samples nearest the pixel, and step 6 the box of the nearest one. Where
// the input is as large as the output, one thread does both for its texel
// (`cs_native`). "The pixel" of a judged step is that texel.
//
// Resolve:
//   1. Reconstruct this frame's colour from the jittered input samples around
//      it with a Gaussian of the output pixel, and keep the summed kernel
//      weight: how much this frame actually says about the pixel.
//   2. Dilate depth (nearest of the 3x3) and reproject with it, so an edge
//      moves with its foreground surface: by that texel's motion vector
//      where it moves by itself (moving objects, animated geometry), else
//      by the camera's motion, derived from depth.
//   3. Reject history on disocclusion: no stored depth in the 3x3 around the
//      reprojected pixel near the dilated depth or the pixel's own surface
//      (history stores both). The dilated depth keeps a still silhouette
//      matching whichever side the jitter puts the sample on; the pixel's own
//      keeps ground at a grazing angle matching while the jitter moves the
//      3x3 between rows. The tolerance follows the surface's slope measured
//      on the input's depth texels, one-sided so a silhouette is not slope.
//      An object that moves by itself leaves its history where the pixel
//      behind it reprojects to, often matched (in foliage the slope is
//      metres): the reconstruction above finds those from the object's
//      motion vectors. History there keeps no more than a rejection does
//      (step 6) and no thin-feature lock (step 7).
//      A motion vector says nothing of depth, so the depth expected of an
//      object that moves by itself is where the camera's motion alone puts
//      it. An object the camera follows (a chase camera's vehicle) is as far
//      away as last frame instead: its present depth is accepted too. A still
//      thing that stood at that very depth passes with it, so such a history
//      gets no thin-feature lock either.
//   4. Sample history with a cubic a little sharper than Catmull-Rom,
//      de-ringed to its own 2x2.
//   5. Detect what the per-pixel box cannot tell from noise, two ways, each
//      against the measured spread of what it tests:
//      - fine: how far history is from the input, the running mean of the
//        difference of their means over the same 3x3 samples, history's read
//        where each sample was last frame (Karis-style TSR compares low-passed
//        input and history). History holds the mean
//        of the input, so a mean difference beyond its noise is history
//        that is out of date, however long it has been so: light that
//        drifts leaves history a constant distance behind. Over the 3x3 a
//        wire or an edge weighs the same in both, whatever the jitter hit
//        and the kernel blurred;
//      - coarse: a fast running mean against a slow one of the mean log
//        luminance of the 4x4 input texels, FSR 2's
//        shading-change luma, which aliasing on wires and fine texture
//        barely moves, so a light switching there is still seen. A shading
//        change over FSR 2's 10 % (in luma^(1/6)) is decisive.
//      A change drops what the pixel learnt of its own variation. Where
//      history shows this surface alone, what the fine difference exceeds
//      its noise by is light: history is scaled by it, and loses weight as
//      it does outside the box (step 6, 1/k^2), so that neighbours on two
//      sides of the threshold end alike. Dropping the weight instead left
//      new light and old side by side, in patches, wherever light settled
//      over many frames. A decisive change there grows from nothing at its
//      threshold to a full restart, for the same reason. Elsewhere the
//      weight goes and the detectors restart from this frame.
//   6. Rectify: clip history toward the neighbourhood mean (YCoCg,
//      tonemapped), against a box that is the larger of:
//      - mean +/- one standard deviation of the 3x3 (Salvi's variance clip);
//      - twice the pixel's own measured temporal deviation: the
//        input's spread about history, learnt as a running variance. Jitter
//        aliasing on texel-sized detail and stochastic per-frame lighting
//        (rotating shadow and sky samples) make single frames disagree with
//        the converged value far beyond the frame's neighbourhood; history
//        may oscillate within what the pixel is known to do (Karis-style TSR's
//        flicker amplitude and FSR 2's luma instability serve the same end).
//        Real changes still reject: step 5 forgets the variance first.
//      How far outside history was scales its weight down (1/k^2), keeping
//      at least two samples' worth of the clipped value (Karis-style TSR).
//   7. Thin features (FSR 2 locks): a ridge seen in the input locks the
//      pixel for a short lifetime, during which the clip yields to history,
//      so a sub-pixel wire the jitter missed this frame is not clipped away.
//      A detected change releases it. The clip also yields where the input
//      agrees with history, at any speed: a frame below the output's
//      resolution takes one sample of several pixels, and the box around the
//      nine nearest often misses a joint between bricks which history has.
//      The pixel and all history blends must lie on one surface by the
//      stored depths (at an outline history holds both sides), and the means
//      over the same 3x3 (step 5) are weighed against how far they have been
//      seen to differ. Without it a wall lost half its contrast as soon as the
//      camera moved, at half resolution. It yields smoothly, by 1 / (1 + x^2):
//      what the clip takes of a difference then grows hardly faster than the
//      difference, so a soft spot of light stays soft. Given up between one
//      and two of those spreads, a spot showed as a patch with an edge, and
//      as thin rings where it faded.
//   The widening of step 6 and the locks are what a still view needs
//   (the jitter's misses, stochastic samples); they fade out over the first
//   pixel a frame of motion, as the history cap does (step 8): moving,
//   history holds a few frames anyway and the pixel's learnt variation says
//   nothing about the surface reprojected onto it. Flying past glowstone,
//   locks and widened boxes (up to 20 px a frame before) kept its light and
//   trunks in streaks behind them, on foliage whose depth step 3's slope
//   allowance matched.
//   8. Accumulate as a weighted running mean: history weight vs this frame's
//      kernel weight, capped at tsr.history_frames while still and toward
//      tsr.moving_history_frames at a pixel per frame of motion (Karis-style
//      TSR, FSR 2), or as far as it is read between texels: each such read
//      blurs, a slow pan's as much as a fast one's, and the reads of all the
//      frames held add up. Blending happens in a
//      reversible max-channel tonemap, so a single bright sample cannot
//      dominate (Karis). The colour is stored as a half float, rounded at
//      random (`frame_half4`): cards that truncate darkened a still view a
//      little every frame, the more the longer its history.
//   9. A pass that draws what the motion does not describe (the reactive mask:
//      water, transparent meshes) says how much of the history there is not to
//      be trusted: all of it (1), and this frame is shown alone, or a share,
//      which each whole sample on the pixel takes where history disagrees with
//      the input (as in step 7). Taken every frame, 0.8 of it left a still
//      view under water with hardly more than the frame's own jittered
//      samples, which shimmered, and at half resolution, where most frames
//      have no sample near the pixel, showed as dots. FSR 2's mask caps the
//      accumulation the same way every frame.
// Sharpen: RCAS on the accumulated history. History itself stays
// unsharpened (no feedback), and sharpening only the converged image cannot
// put the jitter back.
//
// References:
//   FSR 2 — https://github.com/GPUOpen-Effects/FidelityFX-FSR2 (MIT):
//     ffx_fsr2_accumulate.h, _upsample.h, _depth_clip.h,
//     _postprocess_lock_status.h — dilation, weight accumulation, box scale
//     on still pixels, luma instability, locks, shading change, RCAS
//   Karis, "High Quality Temporal Supersampling" (SIGGRAPH 2014, Advances in Real-Time Rendering) and the shipped TSR in large engines
//     (low-passed shading rejection, flicker detection, rejection keeping
//     two samples, sample count limited by velocity)
//   Salvi, "An Excursion in Temporal Supersampling" (GDC 2016): variance clipping
//   Karis, "High Quality Temporal Supersampling" (SIGGRAPH 2014): tonemapped blend
//   Pedersen, "Temporal Reprojection Anti-Aliasing in INSIDE" (GDC 2016),
//     https://github.com/playdeadgames/temporal (MIT): clip toward mean
//   Yang, Liu, Salvi, "A Survey of Temporal Antialiasing Techniques" (2020)
//   Finch, "Incremental calculation of weighted mean and variance" (2009)

// ── Constants ─────────────────────────────────────────────────────────────────

// The reconstruction kernel's sigma (`tsr.filter_sigma`) and the weighted
// running mean's caps (`tsr.history_frames`, toward
// `tsr.moving_history_frames` at a pixel per frame of motion) are settings.
// Converged, the image is the scene filtered by the kernel (weights are
// accumulated, not renormalized per frame); a cap is in units of a sample on
// the pixel centre, and change detection, not the cap, bounds stale history.
// What the box rejects keeps at least this much weight (of its clipped
// value): Karis-style TSR's total shading rejection keeps about two samples.
const REJECTED_HISTORY_WEIGHT: f32 = 2.0;
// Rectification box half-size in standard deviations of the neighbourhood...
const VARIANCE_CLIP_GAMMA: f32 = 1.0;
// ...and in the pixel's own temporal deviations.
const TEMPORAL_GAMMA: f32 = 2.0;
// Box floor in tonemapped YCoCg: below half-float noise of the input.
const MIN_BOX_EXTENT: f32 = 1.0 / 1024.0;
// Disocclusion: the stored depth may differ by this many texels of the
// surface's slope (the jitter moves the sample by up to one, the dilation by
// up to one more).
const DEPTH_SLOPE_TEXELS: f32 = 2.0;
// Disocclusion by reconstruction: last frame's nearest depth at the pixel was
// nearer than its own by this fraction. Dilation already covers the texels
// next to it, which the 2x2 scatter reaches.
const OCCLUDER_RELATIVE: f32 = 0.02;
// The detectors' running means: fast (about 4 frames) and slow (about 16),
// and the rate at which they learn their statistic's spread, from values
// limited to LEARN_SIGMAS deviations so a change acts before it can teach
// the detector that differences that large are noise.
const FAST_RATE: f32 = 0.25;
const SLOW_RATE: f32 = 0.0625;
const NOISE_RATE: f32 = 0.0625;
// The deviation of fast - slow over that of a sample from the fast mean before
// it, for samples that only vary: the difference has variance f / (2 - f) +
// s / (2 - s) - 2 f s / (f + s - f s) of the samples' and the distance
// 1 + f / (2 - f), a ratio of 0.247. A quarter more, as a deviation learnt at
// NOISE_RATE is itself off by an eighth (one deviation).
const COARSE_NOISE: f32 = 0.309;
const LEARN_SIGMAS: f32 = 2.0;
// The input's temporal variance learns from deviations within this many box
// sizes.
const LEARN_LIMIT: f32 = 3.0;
// The difference must exceed this many of its own deviations...
const CHANGE_SIGMAS: f32 = 3.0;
// ...and this fraction of the luma (tonemapped; absolute below the floor;
// for the coarse detector, of luminance: 0.05 in log).
const CHANGE_RELATIVE: f32 = 0.05;
const CHANGE_FLOOR: f32 = 1.0 / 64.0;
// FSR 2's decisive shading change, in luminance^(1/6) (a factor of 1.9),
// measured against a reference that follows slowly and restarts only when
// a change is acted on in full.
const SHADING_CHANGE: f32 = 0.1;
const REFERENCE_RATE: f32 = 0.03125;
// Where the clip takes half of what history differs by from the input, in
// spreads of that difference: two are what noise reaches one frame in twenty.
// Moving, history is also read between its texels, and each such read is off
// by about as much again.
const AGREES_SPREADS: f32 = 2.0;
const AGREES_SPREADS_MOVING: f32 = 4.0;
// Frames a thin-feature lock survives without seeing its ridge again: longer
// than the jitter takes to hit a sub-pixel feature again.
const LOCK_FRAMES: f32 = 8.0;
// Luminance ratio between neighbours treated as the same surface when
// looking for thin ridges (FSR 2's 1.05).
const RIDGE_SIMILARITY: f32 = 1.05;
// The least log luminance of a texel, ln 1e-4 of white: black has one too.
const LOG_LUMA_FLOOR: f32 = -9.2103404;
// RCAS strength in stops below its maximum (0 = strongest).
const SHARPEN_STOPS: f32 = 0.5;
// RCAS lobe limit, 0.25 - 1/16.
const RCAS_LIMIT: f32 = 0.1875;

// ── Bindings ──────────────────────────────────────────────────────────────────

@group(0) @binding(0) var current_frame:  texture_2d<f32>;  // pre-AA at internal res
@group(0) @binding(1) var history_frame:  texture_2d<f32>;  // accumulated linear HDR + coverage
@group(0) @binding(2) var depth_tex:      texture_depth_2d; // depth at internal res
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(5) var<storage, read> cameras: array<Camera, 2>;

struct TsrUniform {
    jitter_offset:  vec2<f32>, // this frame's jitter in input pixels
    reactivity:     f32,       // fraction of history a sample that disagrees drops
    flags:          u32,       // bit 0: reset, bit 1: transparency coverage, bit 2: motion vectors
    previous_jitter_uv: vec2<f32>,
    history_frames: f32,
    moving_history_frames: f32,
    filter_sigma: f32,
    // Share of the sharpening's strength applied: 1 all, 0 none.
    sharpening: f32,
    frame: u32,
    // This frame's pre-exposure over the one the history was written with.
    history_scale: f32,
    // The input's size, and last frame's: the part of the state textures the
    // resolve writes and reads.
    input_size: vec2<u32>,
    previous_input_size: vec2<u32>,
}
@group(0) @binding(6) var<uniform> tsr: TsrUniform;
// The frame's reprojection of this view (`helio_frame_api::history`).
@group(0) @binding(21) var<uniform> history: HistoryReprojection;
// xy: view depths, 0 = sky: x dilated, y the pixel's own surface's.
// zw: the coarse detector's slow and fast mean log luminance.
@group(0) @binding(7) var history_depth_coarse: texture_2d<f32>;
@group(0) @binding(8) var transparency_reactivity: texture_2d<f32>;
// x: accumulated weight, y: thin-feature lock lifetime (0..1), z: the fine
// detector's mean residual, w: that mean's deviation.
@group(0) @binding(9) var history_state: texture_2d<f32>;
// x: the input's temporal deviation about history, y: the deviation of the
// coarse detector's fast - slow, z: nothing, w: the shading-change reference
// (log luminance). Deviations are stored,
// not variances: half floats flush small variances to zero.
@group(0) @binding(11) var history_noise: texture_2d<f32>;
// Motion vectors (helio_frame_api::gbuffer::VELOCITY): xy each texel's motion since last
// frame in input pixels, from last frame's raster position to this one's
// (both jittered), for geometry that moves by itself (bit 0 of w); other
// texels move with the camera. Read when tsr.flags bit 2 is set.
@group(0) @binding(14) var motion_vectors: texture_2d<f32>;
// Last frame's nearest depth per input texel, reconstructed this frame
// (raw depth bits, 0 for none): read by the resolve, written by the
// reconstruction.
@group(0) @binding(15) var<storage, read> previous_nearest: array<u32>;
@group(0) @binding(20) var<storage, read_write> reconstructed_nearest: array<atomic<u32>>;

// The resolve's outputs: next frame's history_frame, history_depth_coarse,
// history_state and history_noise.
@group(0) @binding(16) var out_color: texture_storage_2d<rgba16float, write>;
@group(0) @binding(17) var out_depth_coarse: texture_storage_2d<rgba16float, write>;
@group(0) @binding(18) var out_state: texture_storage_2d<rgba16float, write>;
@group(0) @binding(19) var out_noise: texture_storage_2d<rgba16float, write>;

// Sharpening pass input: this frame's resolve.
@group(0) @binding(10) var resolved: texture_2d<f32>;

// ── Vertex passthrough ────────────────────────────────────────────────────────

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: VertexOutput;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

// ── Colour space ──────────────────────────────────────────────────────────────

fn rgb_to_ycocg(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(rgb, vec3<f32>( 0.25, 0.5,  0.25)),
        dot(rgb, vec3<f32>( 0.5,  0.0, -0.5 )),
        dot(rgb, vec3<f32>(-0.25, 0.5, -0.25)),
    );
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

fn max3(v: vec3<f32>) -> f32 { return max(v.r, max(v.g, v.b)); }

// A colour with its non-finite channels (NaN, infinity: all exponent bits
// set) as 0. A NaN that reached history would survive every blend after
// it, and one frame's would stay for good; tested on the bits, which no
// fast-math assumption folds away.
fn finite_rgb(c: vec3<f32>) -> vec3<f32> {
    let exponent = bitcast<vec3<u32>>(c) & vec3<u32>(0x7f800000u);
    return select(c, vec3<f32>(0.0), exponent == vec3<u32>(0x7f800000u));
}

// The same for the history's state taps (weights, detectors' means and
// learnt deviations, which can overflow half floats): a NaN there spread
// through the bilinear taps frame by frame, resetting what it reached, and
// a non-finite motion vector put one in every channel.
fn finite4(v: vec4<f32>) -> vec4<f32> {
    let exponent = bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u);
    return select(v, vec4<f32>(0.0), exponent == vec4<u32>(0x7f800000u));
}

// Reversible max-channel Reinhard: [0, inf) -> [0, 1), white halfway. Averaging
// here weights each colour by 1 / (white + max channel): by how bright it is
// shown, so what is bright leaves no longer trail in a night than at noon.
fn tonemap(c: vec3<f32>) -> vec3<f32> { return c / (max3(c) + HELIO_SCENE_COLOR_WHITE); }
fn reverse_tonemap(c: vec3<f32>) -> vec3<f32> {
    // Half-float history holds at most 65504; keep the inverse finite.
    let t = min(c, vec3<f32>(0.9999));
    return t * (HELIO_SCENE_COLOR_WHITE / (1.0 - max3(t)));
}

fn perceptual(rgb: vec3<f32>) -> vec3<f32> { return rgb_to_ycocg(tonemap(max(rgb, vec3<f32>(0.0)))); }
fn linear_rgb(ycocg: vec3<f32>) -> vec3<f32> {
    return reverse_tonemap(clamp(ycocg_to_rgb(ycocg), vec3<f32>(0.0), vec3<f32>(1.0)));
}

// ── Pre-exposure ──────────────────────────────────────────────────────────────

// The history and all it remembers are of the picture as last frame's
// pre-exposure scaled it (`helio_scene_color`). Where that changed they are
// taken to this frame's before anything compares them, so that no detector
// mistakes the step for a change of the scene.

// A stored mean of log luminances. One at the floor stays there, as what is
// black does at any scale.
fn rescaled_log(mean: f32) -> f32 {
    if mean <= LOG_LUMA_FLOOR + 1.0 / 64.0 { return mean; }
    return max(mean + log(tsr.history_scale), LOG_LUMA_FLOOR);
}

// What a small difference of tonemapped luma about `now` was a difference of
// before the step, inverted: by how much `x / (1 + x)` is steeper at the
// scaled luminance than it was at the stored one, the scale included.
fn rescaled_difference(now: f32) -> f32 {
    let s = tsr.history_scale;
    let t = clamp(now, 0.0, 1.0);
    let ratio = 1.0 - t + t / s;
    return s * ratio * ratio;
}

// ── History sampling ──────────────────────────────────────────────────────────

// Keys' cubic convolution at a = -3/4, whose second derivative is continuous
// a texel from the centre. Catmull-Rom (a = -1/2) keeps 0.88 of a four-texel
// wave read midway between texels, this 0.97: a loss taken again every frame
// the view moves.
fn cubic_weights(f: vec2<f32>) -> array<vec2<f32>, 4> {
    return array<vec2<f32>, 4>(
        f * (-0.75 + f * (1.5 - 0.75 * f)),
        1.0 + f * f * (-2.25 + 1.25 * f),
        f * (0.75 + f * (1.5 - 1.25 * f)),
        f * f * (-0.75 + 0.75 * f),
    );
}

// That cubic over the 4x4 texels around `uv` but its four corners (whose
// weights are 1 % at most), clamped to the range of the inner 2x2 so its
// negative lobes cannot ring (a bright texel next to a dark one would
// otherwise leave a dark halo that only rectification removes). Two texels
// beside the inner ones are one linear read: 8 reads for 12 texels. A still
// view reads texel centres, where the cubic is the texel. The weight (alpha)
// is read linearly.
fn sample_history(uv: vec2<f32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(history_frame));
    let p = uv * vec2<f32>(dims) - 0.5;
    let whole = round(p);
    if all(abs(p - whole) < vec2<f32>(1.0 / 256.0)) {
        return finite4(textureLoad(history_frame, clamp(vec2<i32>(whole), vec2<i32>(0), dims - 1), 0));
    }
    let base = floor(p);
    let f = p - base;
    let w = cubic_weights(f);
    let linear = array<vec2<f32>, 2>(1.0 - f, f);
    var frames = 0.0;
    var sum = vec3<f32>(0.0);
    var lo = vec3<f32>(3.0e38);
    var hi = vec3<f32>(0.0);
    for (var i = 0; i < 4; i++) {
        let o = vec2<i32>(i & 1, i >> 1);
        let texel = finite4(textureLoad(history_frame, clamp(vec2<i32>(base) + o, vec2<i32>(0), dims - 1), 0));
        let s = texel.rgb;
        frames += texel.a * linear[o.x].x * linear[o.y].y;
        sum += s * (w[1 + o.x].x * w[1 + o.y].y);
        lo = min(lo, s);
        hi = max(hi, s);
    }
    // The inner pair's weight, and where between the two one read gives it.
    let pair = w[1] + w[2];
    let between = base + w[2] / pair;
    let texel = 1.0 / vec2<f32>(dims);
    let sides = array<vec3<f32>, 4>(
        vec3<f32>(between.x, base.y - 1.0, pair.x * w[0].y),
        vec3<f32>(between.x, base.y + 2.0, pair.x * w[3].y),
        vec3<f32>(base.x - 1.0, between.y, w[0].x * pair.y),
        vec3<f32>(base.x + 2.0, between.y, w[3].x * pair.y),
    );
    var weight = pair.x * pair.y;
    for (var i = 0; i < 4; i++) {
        let side = sides[i];
        sum += side.z * finite_rgb(textureSampleLevel(history_frame, linear_sampler, (side.xy + 0.5) * texel, 0.0).rgb);
        weight += side.z;
    }
    return vec4<f32>(clamp(sum / weight, lo, hi), frames);
}

// ── Reprojection ──────────────────────────────────────────────────────────────

// Color and depth refer to the same jittered raster position. History is
// resolved into an unjittered display grid, so remove the prior projection's
// jitter after reprojection. z: positive where the point was in front of
// last frame's camera; w: its view depth then (0 for sky).
fn reproject_history(raster_uv: vec2<f32>, depth: f32) -> vec4<f32> {
    let r = history_reproject(history, raster_uv, depth);
    return vec4<f32>(r.xy - tsr.previous_jitter_uv, r.zw);
}

// The motion of input texel `texel` (xy) if it moves by itself (z 1), else
// zero (it moves with the camera).
fn motion_vector(texel: vec2<i32>) -> vec3<f32> {
    if (tsr.flags & 4u) == 0u {
        return vec3<f32>(0.0);
    }
    let m = textureLoad(motion_vectors, texel, 0);
    // A non-finite vector (a writer's division by a zero w) is none.
    let finite = all((bitcast<vec2<u32>>(m.xy) & vec2<u32>(0x7f800000u)) != vec2<u32>(0x7f800000u));
    return select(vec3<f32>(0.0), vec3<f32>(m.xy, 1.0), (u32(m.w) & 1u) != 0u && finite);
}

// `reproject_history` for the surface input texel `texel` shows, which may move
// by itself.
fn history_uv_of(raster_uv: vec2<f32>, depth: f32, texel: vec2<i32>) -> vec4<f32> {
    let camera = reproject_history(raster_uv, depth);
    let motion = motion_vector(texel);
    let own = raster_uv - (motion.xy / vec2<f32>(textureDimensions(current_frame)) + tsr.previous_jitter_uv);
    return select(camera, vec4<f32>(own, 1.0, camera.w), motion.z != 0.0);
}

fn history_depth_matches(expected: f32, stored: f32, tolerance: f32) -> bool {
    return expected > 0.0 && stored > 0.0 && abs(expected-stored) <= tolerance;
}

// Either of the two depths history stores: the dilated one, the pixel's own.
fn either_depth_matches(expected: f32, stored: vec2<f32>, tolerance: f32) -> bool {
    return history_depth_matches(expected, stored.x, tolerance)
        || history_depth_matches(expected, stored.y, tolerance);
}

// Positive view depth of a raw depth sample, 0 for sky (matching history):
// from the projection's z and w rows alone, the same at every raster
// position.
fn view_depth(depth: f32) -> f32 {
    return select(max(helio_view_depth(cameras[0].proj, depth), 0.0), 0.0, helio_is_sky(depth));
}

// ── Input tile ────────────────────────────────────────────────────────────────

// Input texels per tile and axis (lib.rs RESOLVE_TILE), and the texels
// around them that their pixels and detectors read.
const TILE: u32 = 8u;
const BORDER: i32 = 2;
const ROW: i32 = 12;
const FOOTPRINT_TEXELS: u32 = 144u;
// Per texel of the tile and its border: perceptual YCoCg and log luminance of
// the clamped texel; its raw depth and view depth.
var<workgroup> tile_colour: array<vec4<f32>, FOOTPRINT_TEXELS>;
var<workgroup> tile_depth: array<vec2<f32>, FOOTPRINT_TEXELS>;
// What history showed where that sample was last frame. Compared with the
// sample itself, or their means over the same texels, only what the scene did
// is left, plus zero-mean noise, not where this frame's jitter put the samples.
var<workgroup> tile_shown: array<vec3<f32>, FOOTPRINT_TEXELS>;
// Whether a thin feature crosses the texel (all but the outermost ring).
var<workgroup> tile_ridge: array<u32, FOOTPRINT_TEXELS>;
// The box of step 6: mean and deviation of the 3x3 samples around a texel.
struct Box {
    mean: vec3<f32>,
    deviation: vec3<f32>,
}
// That of each texel but the outermost (`cs_main` only).
var<workgroup> tile_box: array<Box, FOOTPRINT_TEXELS>;

// What the detectors make of a texel's history, for the pixels under it.
struct Verdict {
    motion: vec2<f32>,  // from a pixel's uv to its history's
    relit: f32,         // history is scaled by this at the texel's centre...
    relit_slope: vec2<f32>, // ...and by so much more a texel on
    kept: f32,          // share of history's weight that stays, 0 for none of it
    most: f32,          // and the most of it
    widened: f32,       // the box's least half-size: what the texel is known to vary by
    protection: f32,    // how far the clip yields to history
    forgets: f32,       // log2 of the share a whole sample leaves (step 9)
}
// Each texel's (`cs_main` only).
var<workgroup> tile_verdict: array<Verdict, 64>;

// The index in the tile arrays of a texel, from the tile's first one.
fn tile_index(local: vec2<i32>) -> i32 {
    return (local.y + BORDER) * ROW + local.x + BORDER;
}

// The scene point under this unjittered position of the picture lies at this
// raster position.
fn jittered(uv: vec2<f32>) -> vec2<f32> {
    return uv + tsr.jitter_offset * vec2<f32>(1.0, -1.0) / vec2<f32>(tsr.input_size);
}

// Converts the input texels of the tile at `origin`, all threads of the
// workgroup sharing the work.
fn load_tile(origin: vec2<i32>, thread: u32) {
    let dims = vec2<i32>(tsr.input_size);
    for (var i = i32(thread); i < i32(FOOTPRINT_TEXELS); i += 64) {
        let p = clamp(origin + vec2<i32>(i % ROW, i / ROW) - BORDER, vec2<i32>(0), dims - 1);
        let rgb = finite_rgb(textureLoad(current_frame, p, 0).rgb);
        let l = max(log(max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) / HELIO_SCENE_COLOR_WHITE, 1.0e-6)), LOG_LUMA_FLOOR);
        tile_colour[i] = vec4<f32>(perceptual(rgb), l);
        let d = textureLoad(depth_tex, p, 0);
        tile_depth[i] = vec2<f32>(d, view_depth(d));
        let before = history_uv_of((vec2<f32>(p) + 0.5) / vec2<f32>(dims), d, p).xy;
        tile_shown[i] = perceptual(finite_rgb(textureSampleLevel(history_frame, linear_sampler, before, 0.0).rgb) * tsr.history_scale);
    }
}

// Whether a thin feature crosses the texel at tile index `c`.
fn ridge_at(c: i32) -> u32 {
    let top = vec3<f32>(tile_colour[c - ROW - 1].x, tile_colour[c - ROW].x, tile_colour[c - ROW + 1].x);
    let middle = vec3<f32>(tile_colour[c - 1].x, tile_colour[c].x, tile_colour[c + 1].x);
    let bottom = vec3<f32>(tile_colour[c + ROW - 1].x, tile_colour[c + ROW].x, tile_colour[c + ROW + 1].x);
    return u32(thin_ridge(top, middle, bottom));
}

// The mean and deviation of the 3x3 samples around the texel at tile index `c`.
fn box_at(c: i32) -> Box {
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = tile_colour[c + y * ROW + x].xyz;
            m1 += q;
            m2 += q * q;
        }
    }
    let mean = m1 / 9.0;
    return Box(mean, sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0))));
}

// The tile's texels but its outermost ring, which have all their neighbours in
// the tile: SPAN per axis, shared by the threads of the workgroup.
const SPAN: i32 = ROW - 2;
fn inner_index(i: i32) -> i32 {
    return (1 + i / SPAN) * ROW + 1 + i % SPAN;
}

// FSR 2's thin-feature test on a 3x3 of luma, by rows: the centre is
// brighter or darker than every neighbour unlike it, and no 2x2 quad around
// the centre is all alike (the feature is under two texels thick).
fn thin_ridge(top: vec3<f32>, middle: vec3<f32>, bottom: vec3<f32>) -> bool {
    let c = middle.y;
    let st = max(top, vec3<f32>(c)) <= RIDGE_SIMILARITY * min(top, vec3<f32>(c));
    let sm = max(middle, vec3<f32>(c)) <= RIDGE_SIMILARITY * min(middle, vec3<f32>(c));
    let sb = max(bottom, vec3<f32>(c)) <= RIDGE_SIMILARITY * min(bottom, vec3<f32>(c));
    // The centre is similar to itself and takes no part in lo/hi.
    let lo = min(min(select(top, vec3<f32>(3.0e38), st), select(bottom, vec3<f32>(3.0e38), sb)),
        vec3<f32>(select(middle.x, 3.0e38, sm.x), 3.0e38, select(middle.z, 3.0e38, sm.z)));
    let hi = max(max(select(top, vec3<f32>(0.0), st), select(bottom, vec3<f32>(0.0), sb)),
        vec3<f32>(select(middle.x, 0.0, sm.x), 0.0, select(middle.z, 0.0, sm.z)));
    let low = min(lo.x, min(lo.y, lo.z));
    let high = max(hi.x, max(hi.y, hi.z));
    let quad = (st.x && st.y && sm.x) || (st.y && st.z && sm.z)
        || (sm.x && sb.x && sb.y) || (sm.z && sb.y && sb.z);
    return !quad && (c > high || c < low);
}

// FSR 2's shading change between two log luminances: 1 - min / max of
// luminance to the 1/6 power (0.1 is a factor of about 1.9).
fn shading_change(a: f32, b: f32) -> f32 {
    return 1.0 - exp(-abs(a - b) / 6.0);
}

// Clip `h` toward `mean` onto the box mean +/- extent; returns the clipped
// colour and how many box half-sizes outside it `h` was (<= 1 inside).
fn clip_toward_mean(h: vec3<f32>, mean: vec3<f32>, extent: vec3<f32>) -> vec4<f32> {
    let d = h - mean;
    let outside = max3(abs(d) / extent);
    return vec4<f32>(select(h, mean + d / outside, outside > 1.0), outside);
}

// ── Reconstruction ────────────────────────────────────────────────────────────

// Per input texel that moves by itself: its depth, at the 2x2 texels
// around where it was last frame. Raw depth is positive and nearer is
// larger (reversed Z), so the largest bits are the nearest depth. The buffer
// holds a word per input texel.
@compute @workgroup_size(8, 8)
fn cs_reconstruct(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = textureDimensions(depth_tex);
    if any(id.xy >= dims) {
        return;
    }
    let texel = vec2<i32>(id.xy);
    let motion = motion_vector(texel);
    if motion.z == 0.0 {
        return;
    }
    let depth = textureLoad(depth_tex, texel, 0);
    let base = vec2<i32>(floor(vec2<f32>(id.xy) - motion.xy));
    for (var i = 0; i < 4; i++) {
        let at = base + vec2<i32>(i & 1, i >> 1);
        if all(at >= vec2<i32>(0)) && all(at < vec2<i32>(dims)) {
            atomicMax(&reconstructed_nearest[u32(at.y) * dims.x + u32(at.x)], bitcast<u32>(depth));
        }
    }
}

// Whether something nearer than view depth `own` was at last frame's raster
// position `previous` (input pixels), by the reconstruction.
fn occluded_before(previous: vec2<f32>, own: f32) -> bool {
    let dims = vec2<i32>(textureDimensions(current_frame));
    let at = vec2<i32>(floor(previous));
    if any(at < vec2<i32>(0)) || any(at >= dims) {
        return false;
    }
    let nearest = previous_nearest[u32(at.y * dims.x + at.x)];
    if nearest == 0u {
        return false;
    }
    return view_depth(bitcast<f32>(nearest)) < own * (1.0 - OCCLUDER_RELATIVE);
}

// ── Resolve ───────────────────────────────────────────────────────────────────

// The first output pixel whose centre lies in input texel `texel` or after it,
// per axis, and the texel a pixel's centre lies in. Whole numbers, so that
// every pixel belongs to exactly one tile.
fn first_pixel(texel: vec2<u32>, pixels: vec2<u32>) -> vec2<u32> {
    return ((2u * pixels * texel + tsr.input_size - 1u) / tsr.input_size) / 2u;
}
fn texel_under(pixel: vec2<u32>, pixels: vec2<u32>) -> vec2<u32> {
    return (2u * pixel + 1u) * tsr.input_size / (2u * pixels);
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>,
           @builtin(local_invocation_index) thread: u32) {
    let origin = group.xy * TILE;
    load_tile(vec2<i32>(origin), thread);
    workgroupBarrier();
    for (var i = i32(thread); i < SPAN * SPAN; i += 64) {
        let c = inner_index(i);
        tile_ridge[c] = ridge_at(c);
        tile_box[c] = box_at(c);
    }
    workgroupBarrier();
    let texel = origin + local.xy;
    if all(texel < tsr.input_size) {
        tile_verdict[thread] = judge(texel, vec2<i32>(local.xy), tile_box[tile_index(vec2<i32>(local.xy))]);
    }
    workgroupBarrier();
    // The output pixels over the tile's texels, the threads sharing them.
    let pixels = textureDimensions(history_frame);
    let first = first_pixel(origin, pixels);
    let span = first_pixel(min(origin + TILE, tsr.input_size), pixels) - first;
    for (var i = thread; i < span.x * span.y; i += TILE * TILE) {
        let pixel = first + vec2<u32>(i % span.x, i / span.x);
        let under = texel_under(pixel, pixels) - origin;
        var verdict = tile_verdict[under.y * TILE + under.x];
        // The jitter can make another texel's sample the nearest, and that one
        // may have seen a change which the texel under the pixel did not: with
        // the latter's word alone, light stayed behind what moved. (A sample
        // in the next tile has no verdict here; its box still clips.)
        let nearest = nearest_sample(pixel, vec2<i32>(origin));
        let judged = clamp(nearest, vec2<i32>(0), vec2<i32>(i32(TILE) - 1));
        verdict.kept = min(verdict.kept, tile_verdict[judged.y * i32(TILE) + judged.x].kept);
        accumulate(pixel, verdict, tile_box[tile_index(nearest)], vec2<i32>(origin));
    }
}

// The same where the input is as large as the output. A pixel then lies over
// the texel of its own number, and the sample nearest it is that texel's (the
// jitter moves it by half a texel at most): the thread that judged the texel
// goes on to its pixel, and neither verdict nor box passes through workgroup
// memory or waits for the other threads.
@compute @workgroup_size(8, 8)
fn cs_native(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>,
             @builtin(local_invocation_index) thread: u32) {
    let origin = group.xy * TILE;
    load_tile(vec2<i32>(origin), thread);
    workgroupBarrier();
    for (var i = i32(thread); i < SPAN * SPAN; i += 64) {
        let c = inner_index(i);
        tile_ridge[c] = ridge_at(c);
    }
    workgroupBarrier();
    let texel = origin + local.xy;
    if all(texel < tsr.input_size) {
        let box = box_at(tile_index(vec2<i32>(local.xy)));
        accumulate(texel, judge(texel, vec2<i32>(local.xy), box), box, vec2<i32>(origin));
    }
}

// Where `uv` of last frame's picture is in its state textures, whose first
// `previous_input_size` texels it filled: read there, none of the four texels
// around it is past them.
fn state_uv(uv: vec2<f32>) -> vec2<f32> {
    let size = vec2<f32>(tsr.previous_input_size);
    return clamp(uv * size, vec2<f32>(0.5), size - 0.5 - 1.0 / 256.0) / vec2<f32>(textureDimensions(history_state));
}

// Steps 2, 3, 5 and 7 for one input texel, `local` in the tile: writes its
// state for the next frame, and returns what its pixels do with history. `box`
// is the texel's.
fn judge(texel: vec2<u32>, local: vec2<i32>, box: Box) -> Verdict {
    let in_dims = vec2<f32>(tsr.input_size);
    // The texel of the picture, without jitter; its sample is this frame's.
    let uv = (vec2<f32>(texel) + 0.5) / in_dims;
    let cur_uv = jittered(uv);
    let at = vec2<i32>(texel);
    let centre = tile_index(local);

    var coverage = 0.0;
    if (tsr.flags & 2u) != 0u {
        coverage = clamp(textureSampleLevel(transparency_reactivity, linear_sampler, cur_uv, 0.0).r, 0.0, 1.0);
    }

    // The 3x3 around the texel.
    let mean = box.mean;
    let spatial = box.deviation;
    var shown = vec3<f32>(0.0);
    // How the luma's distance from history changes a texel on.
    var residual_slope = vec2<f32>(0.0);
    var nearest_depth = 0.0;
    var nearest_offset = vec2<i32>(0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let i = centre + y * ROW + x;
            shown += tile_shown[i];
            residual_slope += (tile_colour[i].x - tile_shown[i].x) * vec2<f32>(f32(x), f32(y)) / 6.0;
            let nearer = helio_depth_nearest(nearest_depth, tile_depth[i].x);
            if nearer != nearest_depth {
                nearest_offset = vec2<i32>(x, y);
            }
            nearest_depth = nearer;
        }
    }
    shown /= 9.0;
    // The 4x4 around the picture's texel: the coarse luma, and whether a thin
    // feature crosses one of its inner four.
    let back = select(vec2<i32>(0), vec2<i32>(1), cur_uv < uv);
    let inner = centre - back.y * ROW - back.x;
    var log_sum = vec2<f32>(0.0);
    for (var y = -1; y <= 2; y++) {
        for (var x = -1; x <= 2; x++) {
            let l = tile_colour[inner + y * ROW + x].w;
            log_sum += vec2<f32>(l, l * l);
        }
    }
    let log_luma = log_sum.x / 16.0;
    let log_variance = max(log_sum.y / 16.0 - log_luma * log_luma, 0.0);
    let ridge = (tile_ridge[inner] | tile_ridge[inner + 1] | tile_ridge[inner + ROW] | tile_ridge[inner + ROW + 1]) != 0u;
    // View depth change across one texel of the texel's own surface: per axis
    // the smaller of the two one-sided differences, so a silhouette next to it
    // does not count as slope. Nor does sky (view depth 0).
    let own_depth = tile_depth[centre];
    let around = vec4<f32>(tile_depth[centre - 1].y, tile_depth[centre + 1].y,
        tile_depth[centre - ROW].y, tile_depth[centre + ROW].y);
    let steps = select(abs(around - own_depth.y), vec4<f32>(3.0e38), around == vec4<f32>(0.0));
    let slope = max(min(steps.x, steps.y), min(steps.z, steps.w));

    let current_depth = vec2<f32>(view_depth(nearest_depth), own_depth.y);
    var verdict: Verdict; // nothing kept
    // Until they have been measured, expect the input and the detectors to
    // vary as much as the neighbourhood does.
    var state = vec4<f32>(1.0, f32(ridge), 0.0, spatial.x * sqrt(FAST_RATE / (2.0 - FAST_RATE)));
    var noise = vec4<f32>(length(spatial), sqrt(log_variance * FAST_RATE / (2.0 - FAST_RATE)), coverage, log_luma);
    var coarse_means = vec2<f32>(log_luma);

    let nearest_texel = clamp(at + nearest_offset, vec2<i32>(0), vec2<i32>(tsr.input_size) - 1);
    let history = history_uv_of(cur_uv, nearest_depth, nearest_texel);
    let history_uv = history.xy;
    let expected_own = reproject_history(cur_uv, own_depth.x).w;
    let depth_tolerance = max(0.002, abs(expected_own) * 0.004) + DEPTH_SLOPE_TEXELS * slope;
    // Full reactivity promises current-frame-only output, as a reset does.
    var reactivity = max(tsr.reactivity, coverage);
    var valid = (tsr.flags & 1u) == 0u && reactivity < 1.0
        && history.z > 0.0 && all(history_uv >= vec2<f32>(0.0)) && all(history_uv <= vec2<f32>(1.0));
    let before = state_uv(history_uv);
    var matched = false;
    var followed = false;
    if valid {
        // Disocclusion (step 3). Any match decides, so the centre is tried
        // first and the search stops there; sky only counts when nothing
        // matched.
        let last = vec2<i32>(tsr.previous_input_size) - 1;
        let depth_texel = vec2<i32>(history_uv * vec2<f32>(tsr.previous_input_size));
        var sky_stored = false;
        // Matched as an object the camera follows, at its present depth.
        let moves = motion_vector(nearest_texel).z != 0.0;
        for (var i = 0; i < 9 && !matched; i++) {
            let offset = vec2<i32>((i + 1) % 3, (i / 3 + 1) % 3) - 1;
            let stored = textureLoad(history_depth_coarse, clamp(depth_texel + offset, vec2<i32>(0), last), 0).xy;
            matched = either_depth_matches(history.w, stored, depth_tolerance)
                || either_depth_matches(expected_own, stored, depth_tolerance);
            followed = followed || (moves && either_depth_matches(current_depth.x, stored, depth_tolerance));
            sky_stored = sky_stored || stored.x == 0.0;
        }
        matched = matched || (helio_is_sky(nearest_depth) && sky_stored);
        valid = matched || followed;
    }
    if valid {
        // Deviations and the mean residual are of tonemapped luma, the means
        // and the reference of log luminance.
        let rescaled = rescaled_difference(shown.x);
        let moments = finite4(textureSampleLevel(history_noise, linear_sampler, before, 0.0))
            * vec4<f32>(rescaled, 1.0, 1.0, 1.0);
        reactivity = max(reactivity, select(0.0, clamp(moments.z, 0.0, 1.0), (tsr.flags & 2u) != 0u));
        valid = reactivity < 1.0;
        if valid {
            let previous = finite4(textureSampleLevel(history_state, linear_sampler, before, 0.0))
                * vec4<f32>(1.0, 1.0, rescaled, rescaled);
            let stored_means = finite4(textureSampleLevel(history_depth_coarse, linear_sampler, before, 0.0)).zw;
            let means = vec2<f32>(rescaled_log(stored_means.x), rescaled_log(stored_means.y));
            // Inside one surface: the texel's own is the dilated one (whose
            // motion `history_uv` follows), and so is all that history blends
            // there.
            let own_before = textureGather(1, history_depth_coarse, linear_sampler, before);
            let inside = expected_own > 0.0 && all(own_before > vec4<f32>(0.0))
                && abs(expected_own - history.w) <= depth_tolerance
                && all(abs(own_before - expected_own) <= vec4<f32>(depth_tolerance));
            // Uncovered by a moving object (the reconstruction; only with
            // motion vectors): history shows the object. What the box keeps
            // of it (step 6) is what a rejection keeps, and no lock spares it
            // (step 7).
            let uncovered = (tsr.flags & 4u) != 0u && !helio_is_sky(nearest_depth)
                && occluded_before((history_uv + tsr.previous_jitter_uv) * in_dims, current_depth.x);

            // Fine detector (step 5): the mean residual against its own
            // deviation, learnt from how far each residual falls from the
            // mean before it. The residuals' variance V gives such a
            // difference 2 V / (2 - r) and a running mean of rate r
            // r V / (2 - r): r / 2 of it.
            let residual = mean.x - shown.x;
            let mean_residual = mix(previous.z, residual, FAST_RATE);
            let deviation = previous.w;
            let slack = CHANGE_RELATIVE * max(mean.x, CHANGE_FLOOR);
            let excess = max(abs(mean_residual) / (CHANGE_SIGMAS * deviation + FAST_RATE * slack), 1.0);
            let innovation = (residual - previous.z) * sqrt(0.5 * FAST_RATE);
            let learnt = clamp(innovation, -LEARN_SIGMAS * deviation - slack, LEARN_SIGMAS * deviation + slack);
            let learnt_deviation = sqrt(mix(deviation * deviation, learnt * learnt, NOISE_RATE));

            // Coarse change detector: the mean log luminance's fast mean
            // against its slow one, and FSR 2's decisive shading change
            // against the reference.
            let slow = means.x;
            let fast = mix(means.y, log_luma, FAST_RATE);
            let coarse_deviation = moments.y;
            let coarse_tolerance = CHANGE_SIGMAS * coarse_deviation + CHANGE_RELATIVE;
            let coarse_excess = max(abs(fast - slow) / coarse_tolerance, 1.0);
            let coarse_unchanged = saturate(2.0 - coarse_excess);
            let coarse_learnt = clamp((log_luma - means.y) * COARSE_NOISE,
                -LEARN_SIGMAS * coarse_deviation - CHANGE_RELATIVE, LEARN_SIGMAS * coarse_deviation + CHANGE_RELATIVE);
            let learnt_coarse_deviation = sqrt(mix(coarse_deviation * coarse_deviation,
                coarse_learnt * coarse_learnt, NOISE_RATE));
            let reference = rescaled_log(moments.w);
            let change = shading_change(reference, fast);
            // Within the coarse luma's own noise, even 10 % is not evidence.
            let decisive = min(change / SHADING_CHANGE, abs(fast - reference) / coarse_tolerance);
            // Where history shows this surface alone, what a change is worth
            // grows from nothing at its threshold to all of it half as much
            // past it, so that neighbours on two sides of the threshold end
            // alike.
            let same_surface = inside && !uncovered;
            let shading_changed = select(f32(decisive > 1.0), saturate(2.0 * (decisive - 1.0)), same_surface);
            let unchanged = min(saturate(2.0 - excess), coarse_unchanged) * (1.0 - shading_changed);

            // There history is relit: by what of the difference no noise
            // explains, and by all of it on a decisive change.
            let unexplained = mean_residual * (1.0 - 1.0 / excess);
            let relight = select(0.0, max(mix(unexplained, residual, shading_changed), -shown.x), same_surface);
            let relit = 1.0 + relight / max(shown.x, MIN_BOX_EXTENT);
            let difference = mean - shown * relit;

            // What a change drops restarts from this frame: weight, the
            // detectors' means (acted on, a change is not detected again) and
            // what the texel learnt of its own variation. The detectors'
            // learnt spreads stay: they describe the place. History that was
            // relit keeps its running mean difference, less what the
            // relighting took of it.
            let k = max(excess, coarse_excess);
            let kept = select(unchanged, (1.0 - shading_changed) / (k * k), same_surface);
            let new_mean_residual = select(mix(mean_residual, residual, 1.0 - unchanged),
                (mean_residual - unexplained) * (1.0 - shading_changed), same_surface);
            // The coarse means restart only for what the coarse detectors
            // acted on, so a partial drop by the fine one does not use up
            // their evidence.
            let restart = max(1.0 - coarse_unchanged, shading_changed);
            coarse_means = vec2<f32>(mix(mix(slow, log_luma, SLOW_RATE), log_luma, restart),
                mix(fast, log_luma, restart));
            let new_reference = select(mix(reference, log_luma, REFERENCE_RATE), log_luma, restart >= 1.0);
            let variance = moments.x * moments.x * unchanged;

            // What a still view's allowances keep: all at rest, none from a
            // pixel a frame of motion on.
            let motion = history_uv - uv;
            let still = 1.0 - saturate(length(motion * vec2<f32>(textureDimensions(history_frame))));

            // Thin-feature locks (step 7), released by a detected change or
            // an object uncovering the texel. Full protection for most of the
            // lifetime, fading over its last frames.
            let lock = select(max(previous.y - 1.0 / LOCK_FRAMES, 0.0), 1.0, ridge) * unchanged * f32(!uncovered);
            // History the input agrees with is kept at any speed, inside one
            // surface: half of it `AGREES_SPREADS` times as far from this
            // frame's samples as they have been falling from it (`deviation`
            // is the running mean's, sqrt(r / (2 - r)) of one frame's; all
            // channels, so that a change of hue counts). The change found
            // above is out of the difference already. What the clip then
            // takes of a difference d, d x^2 / (1 + x^2), rises at most 9/8
            // as fast as d: no edge comes from where the clip starts.
            let expected = deviation * sqrt((2.0 - FAST_RATE) / FAST_RATE) + slack;
            let apart = length(difference) / expected;
            let spreads = apart / mix(AGREES_SPREADS_MOVING, AGREES_SPREADS, still);
            let agrees = (1.0 - shading_changed) * f32(same_surface) / (1.0 + spreads * spreads);

            // The box's widening (step 6). A shading change short of decisive
            // weakens it, as it does FSR 2's lock protection.
            let widened = TEMPORAL_GAMMA * sqrt(variance) * still * select(1.0 - change, 0.0, change > SHADING_CHANGE);
            // The input's variance about history (Finch's incremental weighted
            // variance), from deviations limited to a few box sizes so that a
            // change the box rejects does not teach it. Learnt at rest only:
            // moving, the spread is the reprojection's.
            let extent = max(max(VARIANCE_CLIP_GAMMA * spatial, vec3<f32>(widened)), vec3<f32>(MIN_BOX_EXTENT));
            let spread = clamp(tile_colour[centre].xyz - tile_shown[centre] * relit,
                -LEARN_LIMIT * extent, LEARN_LIMIT * extent);
            let frames = min(previous.x * kept, tsr.history_frames) + 1.0;
            let learn = still / frames;

            // Reactivity (step 9): what this frame has seen of the pixel, as
            // far as history disagrees with it. The motion there isn't known,
            // so a moving view's wider allowance is not given.
            let disagrees = 1.0 - 1.0 / (1.0 + apart * apart / (AGREES_SPREADS * AGREES_SPREADS));
            verdict.motion = motion;
            verdict.relit = relit;
            verdict.relit_slope = residual_slope * f32(same_surface) * mix(1.0 - 1.0 / excess, 1.0, shading_changed)
                / max(shown.x, MIN_BOX_EXTENT);
            verdict.kept = kept;
            verdict.most = select(tsr.history_frames, REJECTED_HISTORY_WEIGHT, uncovered);
            verdict.widened = widened;
            // Matched by its present depth alone, history may show what the
            // object passes: no lock spares it (step 3).
            verdict.protection = max(select(0.0, saturate(lock * 4.0) * still, matched), agrees);
            verdict.forgets = disagrees * log2(1.0 - reactivity);
            state = vec4<f32>(frames, lock, new_mean_residual, learnt_deviation);
            noise = vec4<f32>(sqrt((1.0 - learn) * (variance + learn * dot(spread, spread))), learnt_coarse_deviation,
                coverage, new_reference);
        }
    }
    textureStore(out_depth_coarse, texel, vec4<f32>(current_depth, coarse_means));
    textureStore(out_state, texel, state);
    textureStore(out_noise, texel, noise);
    return verdict;
}

// Gaussian weights, per axis (the kernel is separable), of the two texels
// beside a pixel's centre, `f` where between theirs it is.
fn gaussian2(f: f32, to_output: f32) -> vec2<f32> {
    let d = vec2<f32>(f, 1.0 - f) * to_output;
    return exp(-0.5 * d * d / (tsr.filter_sigma * tsr.filter_sigma));
}

// The texel, from the tile's first one, whose sample is nearest an output pixel.
fn nearest_sample(pixel: vec2<u32>, origin: vec2<i32>) -> vec2<i32> {
    let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(textureDimensions(history_frame));
    let nearest = min(vec2<i32>(floor(jittered(uv) * vec2<f32>(tsr.input_size))), vec2<i32>(tsr.input_size) - 1);
    return clamp(nearest - origin, vec2<i32>(-1), vec2<i32>(i32(TILE)));
}

// Steps 1, 4, 6 and 8 for one output pixel, over a texel of the tile at
// `origin`: stores the accumulated colour and its weight. `box` is the nearest
// sample's.
fn accumulate(pixel: vec2<u32>, verdict: Verdict, box: Box, origin: vec2<i32>) {
    let pixels = textureDimensions(history_frame);
    let hash = frame_hash((pixel.y * pixels.x + pixel.x) ^ frame_hash(tsr.frame));
    textureStore(out_color, pixel, frame_half4(accumulated(pixel, verdict, box, origin), hash));
}

fn accumulated(pixel: vec2<u32>, verdict: Verdict, box: Box, origin: vec2<i32>) -> vec4<f32> {
    let out_dims = vec2<f32>(textureDimensions(history_frame));
    let uv = (vec2<f32>(pixel) + 0.5) / out_dims;
    // The four samples around the pixel: one further off weighs 4 % at most.
    let in_pos = jittered(uv) * vec2<f32>(tsr.input_size) - 0.5;
    let to_output = out_dims / vec2<f32>(tsr.input_size);
    let base = floor(in_pos);
    let kx = gaussian2(in_pos.x - base.x, to_output.x);
    let ky = gaussian2(in_pos.y - base.y, to_output.y);
    let first = tile_index(clamp(vec2<i32>(base) - origin, vec2<i32>(-BORDER), vec2<i32>(i32(TILE))));
    let weights = vec4<f32>(kx * ky.x, kx * ky.y);
    let weight = dot(weights, vec4<f32>(1.0));
    let colour = (tile_colour[first].xyz * weights.x + tile_colour[first + 1].xyz * weights.y
        + tile_colour[first + ROW].xyz * weights.z + tile_colour[first + ROW + 1].xyz * weights.w) / max(weight, 1.0e-6);
    let history_uv = uv + verdict.motion;
    if verdict.kept <= 0.0 || any(history_uv < vec2<f32>(0.0)) || any(history_uv > vec2<f32>(1.0)) {
        return vec4<f32>(linear_rgb(colour), weight);
    }

    // Rectification (step 6).
    let history = sample_history(history_uv);
    let off_centre = fract(uv * vec2<f32>(tsr.input_size)) - 0.5;
    let history_colour = perceptual(history.rgb * tsr.history_scale) * max(verdict.relit + dot(verdict.relit_slope, off_centre), 0.0);
    let kept_weight = min(history.a, verdict.most) * verdict.kept;
    let extent = max(max(VARIANCE_CLIP_GAMMA * box.deviation, vec3<f32>(verdict.widened)), vec3<f32>(MIN_BOX_EXTENT));
    let clip = clip_toward_mean(history_colour, box.mean, extent);
    // History outside the box by k box sizes keeps 1/k^2 of its weight: a
    // small excursion is sampling noise, a large one is a change. What is
    // left is clipped into the box, so a couple of samples of it may stay.
    var history_weight = kept_weight * mix(min(1.0, 1.0 / (clip.w * clip.w)), 1.0, verdict.protection);
    history_weight = max(history_weight, min(kept_weight, REJECTED_HISTORY_WEIGHT));
    history_weight *= exp2(verdict.forgets * min(weight, 1.0));
    // Accumulation (step 8).
    // `between`: how far between texels history was read, 1 midway (the
    // variance f (1 - f) of a linear read, over its largest).
    let f = fract(history_uv * out_dims - 0.5);
    let between = 4.0 * max(f.x * (1.0 - f.x), f.y * (1.0 - f.y));
    let velocity = length(verdict.motion * out_dims);
    history_weight = min(history_weight,
        mix(tsr.history_frames, tsr.moving_history_frames, saturate(max(velocity, between))));
    let rectified = mix(clip.xyz, history_colour, verdict.protection);
    let total = history_weight + weight;
    let blended = mix(rectified, colour, weight / max(total, 1.0e-6));
    return vec4<f32>(linear_rgb(blended), min(total, tsr.history_frames));
}

// ── Sharpening (RCAS) ─────────────────────────────────────────────────────────

// FidelityFX RCAS on the resolve, in the tonemapped domain it is defined
// for: the strongest negative lobe that keeps the 5-tap cross in range, so
// edges sharpen without ringing.
@fragment
fn fs_sharpen(in: VertexOutput) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(resolved));
    let p = vec2<i32>(in.position.xy);
    let centre = textureLoad(resolved, p, 0);
    let e = tonemap(centre.rgb);
    let b = tonemap(textureLoad(resolved, clamp(p + vec2<i32>(0, -1), vec2<i32>(0), dims - 1), 0).rgb);
    let d = tonemap(textureLoad(resolved, clamp(p + vec2<i32>(-1, 0), vec2<i32>(0), dims - 1), 0).rgb);
    let f = tonemap(textureLoad(resolved, clamp(p + vec2<i32>(1, 0), vec2<i32>(0), dims - 1), 0).rgb);
    let h = tonemap(textureLoad(resolved, clamp(p + vec2<i32>(0, 1), vec2<i32>(0), dims - 1), 0).rgb);
    let lo = min(min(b, d), min(f, h));
    let hi = max(max(b, d), max(f, h));
    let hit_min = lo / (4.0 * hi + 1.0e-6);
    let hit_max = (1.0 - hi) / (4.0 * lo - 4.0 - 1.0e-6);
    let lobe_rgb = max(-hit_min, hit_max);
    let lobe = max(-RCAS_LIMIT, min(max3(lobe_rgb), 0.0)) * exp2(-SHARPEN_STOPS) * tsr.sharpening;
    let sharpened = (lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0);
    // RCAS only keeps the result inside [0, 1], the display range; here 1 is
    // infinitely bright, so also keep it inside the cross's own range: no
    // overshoot can turn a bright edge into a firefly.
    let limited = clamp(sharpened, min(lo, e), max(hi, e));
    // Opaque. The resolve's alpha is TSR's own bookkeeping (transparency
    // coverage in the opt-in path, kept in history for the next frame), not
    // the frame's: passed on, an opaque scene came out all transparent, and a
    // UI that composites the frame by its alpha showed what was behind it.
    return vec4<f32>(reverse_tonemap(limited), 1.0);
}
