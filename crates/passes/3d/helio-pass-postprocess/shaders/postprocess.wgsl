//!use helio_prelude
// ── Helio Post-Processing Pipeline ─────────────────────────────────────────────
//
// Opts into the prelude for the frame's `Camera` and depth conventions.
//
// Bind groups:
//   @group(0) — main: uniforms, samplers, hdr/depth inputs, bloom sampled, avg_lum,
//               noise, custom params, volume data, blend output
//   @group(1) — bloom compute: per-dispatch src (sampled) + dst (storage write)
//   @group(2) — bloom upsample: mip i + coarser sum (sampled) + sum i (storage write)
//
// Entry points:
//   cs_exposure/reduce       — compute: sampled log-luminance reduction
//   cs_local_exposure_grid   — compute: bilateral grid of log luminance
//   cs_local_exposure_blur   — compute: blur the grid in position and luminance
//   cs_local_exposure_curve  — compute: a monotonic tone curve per grid cell
//   cs_bloom_down_extract    — compute: extract brights from HDR → bloom mip 0
//   cs_bloom_down            — compute: 2x downsample from bloom_src → bloom_dst
//   cs_bloom_upsample        — compute: progressive upsample-and-add, mip 3 → mip 0
//   vs_fullscreen            — vertex: fullscreen triangle
//   fs_uber                  — fragment: effects chain (see INJECTION_POINT markers)
//
// Effect order (uber pass):
//   0. Motion blur, of the scene-linear input
//   INJECTION_POINT_0  — user effects (pre-blend)
//   1. Exposure scale (global, then local)
//   2. Bloom composite
//   3. Color grading
//   4. White balance
//   5. Tonemapping
//   5b. The hue shift and lift/gamma/gain wheels, then the grading table
//   5c. Highlights above white, on an HDR display
//   INJECTION_POINT_1  — user effects (post-tonemap)
//   6. Vignette
//   7. Film grain
//   INJECTION_POINT_2  — user effects (post-grain)
//   INJECTION_POINT_3  — user effects (final)
//   8. Dither, to the steps of the output's format
//
// The picture is display-linear and 1 is the white of the user interface. On an
// HDR display highlights go on above it, up to `display_headroom` (5c); what the
// display is sent for a value is `display_encode.wgsl`'s.

// ── Constants ───────────────────────────────────────────────────────────────────

const PI: f32 = 3.14159265359;
const WG_BLOOM: u32 = 8u;
const WG_EXPOSURE_X: u32 = 16u;
const WG_EXPOSURE_Y: u32 = 16u;

// A renderer debug view is on: show the scene colour as the view wrote it
// (no exposure, bloom, grade or tone curve). Set per pipeline.
override DEBUG_VIEW: bool = false;

// The most taps motion blur takes per pixel (0: no motion blur). The host's
// quality setting, per pipeline (`MotionBlurQuality`).
override MOTION_BLUR_MAX_SAMPLES: i32 = 16;

// How many steps the output's format has from 0 to 1 (255 with 8 bits, 0 for a
// float one, which needs no dither), and whether it stores what is written
// through the sRGB curve. Set per pipeline (`output_steps`).
override OUTPUT_STEPS: f32 = 0.0;
override OUTPUT_IS_SRGB: bool = false;


// ── Group 0: main bindings ─────────────────────────────────────────────────────

@group(0) @binding(0)  var<uniform>            postprocess:  GpuPostProcessUniforms;
@group(0) @binding(1)  var<storage, read> cameras: array<Camera, 2>;
// The scene colour: light times the view's pre-exposure (`chain_light`).
@group(0) @binding(2)  var                     hdr_input:    texture_2d<f32>;
@group(0) @binding(3)  var                     depth_input:  texture_depth_2d;
@group(0) @binding(4)  var                     linear_samp:  sampler;
@group(0) @binding(5)  var                     point_samp:   sampler;
@group(0) @binding(6)  var                     bloom_0:      texture_2d<f32>;
@group(0) @binding(7)  var                     bloom_1:      texture_2d<f32>;
@group(0) @binding(8)  var                     bloom_2:      texture_2d<f32>;
@group(0) @binding(9)  var                     bloom_3:      texture_2d<f32>;
@group(0) @binding(10) var                     bloom_4:      texture_2d<f32>;
// Every mip, summed coarse to fine at mip-0 resolution (cs_bloom_upsample),
// so fs_uber upsamples one texture instead of five. bloom_0..bloom_4 stay
// bound for user effects. All hold light as hdr_input does (`chain_light`).
@group(0) @binding(21) var                     bloom_sum: texture_2d<f32>;
// [0] this frame's mean log2 luminance (cs_exposure_reduce)
// [1] adapted mean log2 luminance (cs_exposure_adapt; read by fs_uber)
// [2] frame delta seconds, [3] 1 when [1] holds valid history (CPU-written)
// [4] the exposure's log2, for the CPU (cs_pre_exposure)
@group(0) @binding(11) var<storage, read_write> avg_luminance: array<f32>;
@group(0) @binding(15) var<storage, read_write> exposure_partials: array<vec2<f32>>;
@group(0) @binding(12) var                     noise_tex:    texture_2d<f32>;
@group(0) @binding(13) var                     noise_samp:   sampler;
@group(0) @binding(14) var<storage, read>      pp_custom:    array<vec4<f32>>;
// The frame's glare (fs_uber only; `helio_frame_api::color::glare`): a
// scene-linear optical response, usually at reduced resolution from the same
// image, holding light as that does. Participating media are already composited into
// hdr_input. Bound to a 1x1 black fallback when nothing published glare.
@group(0) @binding(17) var                     glare_input:  texture_2d<f32>;
// Local exposure's bilateral grid: (sum of EV, weight) per screen cell and
// luminance bin as gathered (cs_local_exposure_grid) and blurred
// (cs_local_exposure_blur), then each cell's tone curve as a gain in EV per
// bin (cs_local_exposure_curve writes le_grid_out; fs_uber samples le_grid).
@group(0) @binding(23) var<storage, read_write> le_grid_raw: array<vec2<f32>>;
@group(0) @binding(26) var<storage, read_write> le_grid_blurred: array<vec2<f32>>;
@group(0) @binding(24) var                     le_grid_out:  texture_storage_3d<rgba16float, write>;
@group(0) @binding(25) var                     le_grid:      texture_3d<f32>;
@group(0) @binding(18) var                     velocity_tex: texture_2d<f32>;
@group(0) @binding(19) var                     lut_tex:      texture_3d<f32>;
// Baked AgX contrast curve LUT (1024x2 R16Float: row 0 base, row 1 punchy).
@group(0) @binding(27) var                     agx_lut_tex:  texture_2d<f32>;

// ── Group 1: per-dispatch bloom compute src/dst ────────────────────────────────

@group(1) @binding(0) var bloom_src: texture_2d<f32>;
@group(1) @binding(1) var bloom_dst: texture_storage_2d<rgba16float, write>;

// ── Group 2: bloom upsample (mip i + coarser sum → sum i) ──────────────────────

@group(2) @binding(0) var bloom_up_mip: texture_2d<f32>;
@group(2) @binding(1) var bloom_up_coarser: texture_2d<f32>;
@group(2) @binding(2) var bloom_up_dst: texture_storage_2d<rgba16float, write>;

// ── Fullscreen vertex ──────────────────────────────────────────────────────────

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0)       uv:  vec2<f32>,
}

fn fullscreen(vi: u32) -> VOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: VOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv  = vec2<f32>(x, y);
    return out;
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> VOut {
    return fullscreen(vi);
}

// ── Luminance ──────────────────────────────────────────────────────────────────

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// The light of a value that `hdr_input`, or what is made of it, holds.
fn chain_light(color: vec3<f32>) -> vec3<f32> {
    return helio_scene_light(color, cameras[0].view_info.z);
}

// ── cs_exposure: metering histograms, then one windowed mean ─────────────────
//
// Every 4th pixel's log2 luminance into a 64-bin histogram (half an EV a bin,
// -16 to +16) per workgroup. A pixel where nothing was drawn (`helio_is_sky`)
// counts as much as `exposure_sky_weight` says, and not at all where it is
// empty space without light: a planet on black is exposed for the planet. The
// reduction sums the histograms and averages the bins between the 10th and
// 90th percentiles, so a few specular glints or deep shadows do not swing
// the exposure (UE's histogram metering).

const EXPOSURE_BINS: u32 = 64u;
const EXPOSURE_LOG_MIN: f32 = -16.0;
const EXPOSURE_BIN_EV: f32 = 0.5;
const EXPOSURE_LOW: f32 = 0.1;
const EXPOSURE_HIGH: f32 = 0.9;
// What a drawn pixel adds to its bin; the sky adds its weight's share of it.
const EXPOSURE_COUNT: f32 = 16.0;
// Luminance under which a pixel of sky is empty space.
const EXPOSURE_EMPTY: f32 = 0.00001;

var<workgroup> wg_sum:   array<f32, 256>;
var<workgroup> wg_count: array<u32, 256>;
var<workgroup> wg_hist:  array<atomic<u32>, 64>;

fn exposure_bin(log_luminance: f32) -> u32 {
    return u32(clamp((log_luminance - EXPOSURE_LOG_MIN) / EXPOSURE_BIN_EV, 0.0, f32(EXPOSURE_BINS - 1u)));
}

@compute @workgroup_size(16, 16)
fn cs_exposure(@builtin(global_invocation_id) gid: vec3<u32>,
               @builtin(local_invocation_id) lid: vec3<u32>,
               @builtin(workgroup_id) group: vec3<u32>) {
    let dims = textureDimensions(hdr_input);
    let stride = 4u;
    let lidx = lid.y * 16u + lid.x;
    if lidx < EXPOSURE_BINS { atomicStore(&wg_hist[lidx], 0u); }
    workgroupBarrier();
    let pixel = gid.xy * stride;
    if all(pixel < dims) {
        let depth_dims = textureDimensions(depth_input);
        let at = min(pixel * depth_dims / dims, depth_dims - 1u);
        let light = luminance(chain_light(textureLoad(hdr_input, vec2<i32>(pixel), 0).rgb));
        var weight = 1.0;
        if helio_is_sky(textureLoad(depth_input, vec2<i32>(at), 0)) {
            weight = select(0.0, saturate(postprocess.exposure_sky_weight), light > EXPOSURE_EMPTY);
        }
        atomicAdd(&wg_hist[exposure_bin(log2(max(light, 0.00001)))], u32(round(EXPOSURE_COUNT * weight)));
    }
    workgroupBarrier();
    if lidx < EXPOSURE_BINS {
        let groups_x = (dims.x + stride * 16u - 1u) / (stride * 16u);
        let at = (group.y * groups_x + group.x) * (EXPOSURE_BINS / 2u) + lidx / 2u;
        exposure_partials[at][lidx & 1u] = f32(atomicLoad(&wg_hist[lidx]));
    }
}

@compute @workgroup_size(256)
fn cs_exposure_reduce(@builtin(local_invocation_index) lid: u32) {
    let dims = textureDimensions(hdr_input);
    let groups_x = (dims.x + 63u) / 64u;
    let groups_y = (dims.y + 63u) / 64u;
    let partial_count = groups_x * groups_y;
    // Bin `lid % 64` over a quarter of the workgroups' histograms.
    let bin = lid % EXPOSURE_BINS;
    var count = 0.0;
    for (var g = lid / EXPOSURE_BINS; g < partial_count; g += 4u) {
        count += exposure_partials[g * (EXPOSURE_BINS / 2u) + bin / 2u][bin & 1u];
    }
    wg_sum[lid] = count;
    workgroupBarrier();
    if lid < EXPOSURE_BINS {
        wg_sum[lid] = wg_sum[lid] + wg_sum[lid + 64u] + wg_sum[lid + 128u] + wg_sum[lid + 192u];
    }
    workgroupBarrier();
    if lid != 0u { return; }
    var total = 0.0;
    for (var b = 0u; b < EXPOSURE_BINS; b++) { total += wg_sum[b]; }
    // Nothing metered (sky that does not count): the exposure stays where it is.
    if total < 1.0 { return; }
    let low = total * EXPOSURE_LOW;
    let high = total * EXPOSURE_HIGH;
    var below = 0.0;
    var weight = 0.0;
    var sum_log = 0.0;
    for (var b = 0u; b < EXPOSURE_BINS; b++) {
        let n = wg_sum[b];
        // The part of this bin's samples inside [low, high].
        let inside = max(min(below + n, high) - max(below, low), 0.0);
        sum_log += inside * (EXPOSURE_LOG_MIN + (f32(b) + 0.5) * EXPOSURE_BIN_EV);
        weight += inside;
        below += n;
    }
    if weight > 0.0 { avg_luminance[0] = sum_log / weight; }
}

// ── cs_exposure_adapt: exponential eye adaptation in log2 luminance ──────────
//
// Frame-rate independent: the blend toward the metered value uses
// 1 - exp(-dt / tau), with tau = exposure_speed_up while the scene brightens
// and exposure_speed_down while it darkens. First valid frame snaps.

@compute @workgroup_size(1)
fn cs_exposure_adapt() {
    let measured = avg_luminance[0];
    if avg_luminance[3] < 0.5 || !(abs(avg_luminance[1]) < 64.0) {
        avg_luminance[1] = measured;
        return;
    }
    let current = avg_luminance[1];
    let tau = select(postprocess.exposure_speed_down, postprocess.exposure_speed_up, measured > current);
    let dt = clamp(avg_luminance[2], 0.0, 1.0);
    let t = select(1.0 - exp(-dt / tau), 1.0, !(tau > 1e-4));
    avg_luminance[1] = current + (measured - current) * t;
}

// Scene-linear exposure multiplier, shared by the image, bloom and glare so a
// single exposure is applied once. Auto mode targets middle grey (0.18) from
// the adapted log2 mean, limited to [exposure_min, exposure_max] EV.
fn exposure_scale() -> f32 {
    var ev = postprocess.exposure_compensation;
    if postprocess.exposure_mode == 1u {
        let auto_ev = clamp(log2(0.18) - avg_luminance[1],
            postprocess.exposure_min, postprocess.exposure_max);
        ev += auto_ev * clamp(postprocess.blend_weight_exposure, 0.0, 1.0);
    }
    return exp2(ev);
}

// ── cs_pre_exposure: the exposure for the CPU (src/exposure_readback.rs) ───────────
@compute @workgroup_size(1)
fn cs_pre_exposure() {
    avg_luminance[4] = log2(exposure_scale());
}

// ── Local exposure: an edge-aware local mean EV per pixel ─────────────────────
//
// A bilateral grid (Chen, Paris and Durand, "Real-time Edge-Aware Image
// Processing with the Bilateral Grid", 2007) over screen position and log2
// luminance. `cs_local_exposure_grid` gathers a 16x16 lattice of bilinear taps
// per screen cell into the cell's luminance bins (each tap split between its
// two nearest bins), and `cs_local_exposure_blur` blurs the grid in position
// and luminance: each bin holds the mean EV of the nearby pixels about as
// bright as it. Pixels across a strong edge (a canopy against the sky) sit in
// other bins, so neither side lifts or darkens the other: no halos.
//
// EVs are relative to the pivot, the scene luminance the frame's exposure
// brings to middle grey at the tone curve's input (with auto exposure, the
// adapted mean). Each bin's mean is scaled toward it by the shadow or
// highlight contrast, and the bin's difference from that mean by the detail
// strength: a tone curve per cell (`cs_local_exposure_curve`). Taken pixel by
// pixel, the mean jumps between regions across a penumbra (pixels a little
// darker than sunlight average with the shade), so a brighter pixel could
// come out darker: a dark rim along soft shadow edges. Each cell's curve is
// therefore made non-decreasing (with a minimum slope) by weighted isotonic
// regression: well-populated bins keep their values, the sparse bins between
// regions are pooled. fs_uber reads the curve at the pixel's position and
// luminance; interpolating non-decreasing curves keeps them non-decreasing.
// Nothing is carried between frames: a still image stays still.

const LE_BINS: u32 = 24u;
const LE_EV_MIN: f32 = -13.0; // bin 0's centre
const LE_EV_MAX: f32 = 10.0;  // the last bin's centre
const LE_EV_PER_BIN: f32 = 1.0;
const LE_TAPS: u32 = 16u;     // per axis, per screen cell
const LE_FIXED: f32 = 4096.0; // a tap's weight in the integer accumulators
// Below this blurred weight a bin has too few pixels to average, and its
// mean falls back toward its own EV.
const LE_MIN_WEIGHT: f32 = 0.02;
// The least slope of a cell's tone curve (output EV per input EV): penumbrae
// keep some contrast where regions are pooled.
const LE_MIN_SLOPE: f32 = 0.2;

var<workgroup> le_weight: array<atomic<u32>, 24>;
var<workgroup> le_sum: array<atomic<i32>, 24>;

fn local_exposure_active() -> bool {
    return postprocess.local_exposure_highlight_contrast != 1.0
        || postprocess.local_exposure_shadow_contrast != 1.0
        || postprocess.local_exposure_detail_strength != 1.0;
}

// log2 of the scene luminance the tone curve receives as middle grey.
fn local_exposure_pivot() -> f32 {
    var scale = exposure_scale();
    // The metered average exists only under automatic exposure. It is the one
    // the exposure holds: a scene brighter or darker than the limits allow is
    // exposed, and measured, at the limit.
    if postprocess.local_exposure_pivot == 1u && postprocess.exposure_mode == 1u {
        let grey = log2(0.18);
        return grey - clamp(grey - avg_luminance[1],
            postprocess.exposure_min, postprocess.exposure_max);
    }
    if postprocess.tonemap_operator != 5u {
        scale *= postprocess.tonemap_exposure / postprocess.tonemap_white_point;
    }
    return log2(0.18) - log2(max(scale, 1e-30));
}

// A colour's EV from the pivot, within the grid's range (black and NaN at
// its bottom).
fn local_exposure_ev(color: vec3<f32>, pivot: f32) -> f32 {
    let l = luminance(color);
    return clamp(log2(select(1e-30, l, l > 1e-30)) - pivot, LE_EV_MIN, LE_EV_MAX);
}

@compute @workgroup_size(16, 16)
fn cs_local_exposure_grid(@builtin(local_invocation_id) lid: vec3<u32>,
                          @builtin(local_invocation_index) lidx: u32,
                          @builtin(workgroup_id) cell: vec3<u32>,
                          @builtin(num_workgroups) grid: vec3<u32>) {
    if !local_exposure_active() { return; }
    if lidx < LE_BINS {
        atomicStore(&le_weight[lidx], 0u);
        atomicStore(&le_sum[lidx], 0);
    }
    workgroupBarrier();
    // A bilinear tap averages 2x2 pixels: at 1080p the lattice covers the cell.
    let uv = (vec2<f32>(cell.xy) + (vec2<f32>(lid.xy) + 0.5) / f32(LE_TAPS)) / vec2<f32>(grid.xy);
    let color = chain_light(textureSampleLevel(hdr_input, linear_samp, uv, 0.0).rgb);
    let ev = local_exposure_ev(color, local_exposure_pivot());
    let z = (ev - LE_EV_MIN) / LE_EV_PER_BIN;
    let low = min(u32(z), LE_BINS - 1u);
    let high = min(low + 1u, LE_BINS - 1u);
    let w_high = u32((z - f32(low)) * LE_FIXED + 0.5);
    let w_low = u32(LE_FIXED) - w_high;
    atomicAdd(&le_weight[low], w_low);
    atomicAdd(&le_sum[low], i32(round(ev * f32(w_low))));
    atomicAdd(&le_weight[high], w_high);
    atomicAdd(&le_sum[high], i32(round(ev * f32(w_high))));
    workgroupBarrier();
    if lidx < LE_BINS {
        // A cell's weights sum to 1.
        let norm = 1.0 / (LE_FIXED * f32(LE_TAPS * LE_TAPS));
        le_grid_raw[(cell.y * grid.x + cell.x) * LE_BINS + lidx] =
            vec2<f32>(f32(atomicLoad(&le_sum[lidx])), f32(atomicLoad(&le_weight[lidx]))) * norm;
    }
}

// Binomial weights: 1 4 6 4 1 across cells, 1 2 1 across bins. The range
// kernel (tap split, this blur, the trilinear read) spans about ±1 EV (sigma)
// and ends at ±3 EV, so regions further apart in brightness never mix.
fn le_binomial4(d: i32) -> f32 {
    return select(select(1.0, 4.0, abs(d) == 1), 6.0, d == 0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_local_exposure_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(le_grid_out);
    if any(gid >= dims) || !local_exposure_active() { return; }
    let at = vec3<i32>(gid);
    let size = vec3<i32>(dims);
    var sum = vec2<f32>(0.0);
    for (var dz = -1; dz <= 1; dz++) {
        let z = at.z + dz;
        if z < 0 || z >= size.z { continue; }
        let wz = f32(2 - abs(dz));
        for (var dy = -2; dy <= 2; dy++) {
            let y = at.y + dy;
            if y < 0 || y >= size.y { continue; }
            let wyz = wz * le_binomial4(dy);
            for (var dx = -2; dx <= 2; dx++) {
                let x = at.x + dx;
                if x < 0 || x >= size.x { continue; }
                sum += le_grid_raw[(u32(y) * dims.x + u32(x)) * LE_BINS + u32(z)] * (wyz * le_binomial4(dx));
            }
        }
    }
    // Over the full kernel's weight (16 x 16 x 4): cells off the screen add
    // nothing, and the curve divides the weight out.
    le_grid_blurred[(gid.y * dims.x + gid.x) * LE_BINS + gid.z] = sum / 1024.0;
}

@compute @workgroup_size(8, 8, 1)
fn cs_local_exposure_curve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(le_grid_out);
    if any(gid.xy >= dims.xy) || !local_exposure_active() { return; }
    let first = (gid.y * dims.x + gid.x) * LE_BINS;
    // Pool-adjacent-violators over (output - LE_MIN_SLOPE * input): blocks of
    // bins, each at the weighted mean of its bins, merged while they descend.
    var value: array<f32, 24>;
    var weight: array<f32, 24>;
    var count: array<u32, 24>;
    var blocks = 0u;
    for (var z = 0u; z < LE_BINS; z++) {
        let ev = LE_EV_MIN + f32(z) * LE_EV_PER_BIN;
        let bin = le_grid_blurred[first + z];
        let mean = mix(ev, bin.x / max(bin.y, 1e-6), saturate(bin.y / LE_MIN_WEIGHT));
        let contrast = select(postprocess.local_exposure_shadow_contrast,
            postprocess.local_exposure_highlight_contrast, mean > 0.0);
        let out = ev + mean * (contrast - 1.0) + (postprocess.local_exposure_detail_strength - 1.0) * (ev - mean);
        value[blocks] = out - LE_MIN_SLOPE * ev;
        weight[blocks] = bin.y + 1e-4;
        count[blocks] = 1u;
        blocks++;
        while blocks > 1u && value[blocks - 2u] > value[blocks - 1u] {
            let a = blocks - 2u;
            let b = blocks - 1u;
            let w = weight[a] + weight[b];
            value[a] = (value[a] * weight[a] + value[b] * weight[b]) / w;
            weight[a] = w;
            count[a] += count[b];
            blocks--;
        }
    }
    var z = 0u;
    for (var block = 0u; block < blocks; block++) {
        for (var k = 0u; k < count[block]; k++) {
            let ev = LE_EV_MIN + f32(z) * LE_EV_PER_BIN;
            // The gain in EV: the curve's output less its input.
            let gain = value[block] + (LE_MIN_SLOPE - 1.0) * ev;
            textureStore(le_grid_out, vec3<u32>(gid.xy, z), vec4<f32>(gain, 0.0, 0.0, 0.0));
            z++;
        }
    }
}

// Local exposure's multiplier for the light `color` at `uv`: its
// cell's tone curve, interpolated in position and luminance.
fn local_exposure_scale(color: vec3<f32>, uv: vec2<f32>) -> f32 {
    if !local_exposure_active() { return 1.0; }
    let ev = local_exposure_ev(color, local_exposure_pivot());
    let z = ((ev - LE_EV_MIN) / LE_EV_PER_BIN + 0.5) / f32(LE_BINS);
    return exp2(textureSampleLevel(le_grid, linear_samp, vec3<f32>(uv, z), 0.0).x);
}

// The share `fraction` of the light leaves the picture for its blur: between
// the two, so none is added.
fn bloom_scatter(image: vec3<f32>, blurred: vec3<f32>, fraction: f32) -> vec3<f32> {
    return mix(image, blurred, clamp(fraction, 0.0, 1.0));
}

// ── cs_bloom_down_extract: extract brights from HDR → mip 0 ───────────────────

@compute @workgroup_size(8, 8)
fn cs_bloom_down_extract(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(bloom_dst);
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    if ix >= i32(dst_dims.x) || iy >= i32(dst_dims.y) { return; }

    let hdr_dims = textureDimensions(hdr_input);
    let hw = i32(hdr_dims.x);
    let hh = i32(hdr_dims.y);

    var color = vec3<f32>(0.0);
    for (var dy = 0i; dy < 2; dy++) {
        for (var dx = 0i; dx < 2; dx++) {
            let sx = ix * 2 + dx;
            let sy = iy * 2 + dy;
            if sx < hw && sy < hh {
                // Reject invalid channels before the first spatial average.
                // One NaN/inf otherwise contaminates the entire bloom pyramid
                // footprint, covering valid sky, geometry and editor overlays
                // with a camera-dependent black rectangle at composition.
                let tap = textureLoad(hdr_input, vec2<i32>(sx, sy), 0).rgb;
                let invalid = (bitcast<vec3<u32>>(tap) & vec3<u32>(0x7f800000u)) == vec3<u32>(0x7f800000u);
                color += select(tap, vec3<f32>(0.0), invalid);
            }
        }
    }
    color *= 0.25;

    var brights = color;
    // Scatter mode keeps all the light in the pyramid; fs_uber takes its share.
    if postprocess.bloom_mode == 0u {
        let l = luminance(chain_light(color));
        let knee = postprocess.bloom_knee;
        let thresh = postprocess.bloom_threshold;
        var excess: f32;
        if l <= thresh - knee {
            excess = 0.0;
        } else if l >= thresh {
            excess = l - thresh;
        } else {
            let t = (l - (thresh - knee)) / knee;
            excess = t * t * knee * 0.25;
        }
        brights = color * (excess / max(l, 0.0001));
        brights *= postprocess.bloom_intensity * postprocess.blend_weight_bloom;
    }
    textureStore(bloom_dst, vec2<i32>(ix, iy), vec4<f32>(brights * postprocess.bloom_tint, 0.0));
}

// ── cs_bloom_down: 2x downsample bloom_src → bloom_dst ────────────────────────

@compute @workgroup_size(8, 8)
fn cs_bloom_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(bloom_dst);
    if any(gid.xy >= dst_dims) { return; }
    // 13-tap downsample (Jimenez, "Next Generation Post Processing in Call of
    // Duty", SIGGRAPH 2014): overlapping 4x4 box footprints weighted toward the
    // centre. A plain 2x2 box keeps the source texel grid, so very bright
    // sources bloom into visible squares at the coarse mips.
    let texel = 1.0 / vec2<f32>(textureDimensions(bloom_src));
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dst_dims);
    let a = textureSampleLevel(bloom_src, linear_samp, uv + texel * vec2(-2.0, -2.0), 0.0).rgb;
    let b = textureSampleLevel(bloom_src, linear_samp, uv + texel * vec2( 0.0, -2.0), 0.0).rgb;
    let c = textureSampleLevel(bloom_src, linear_samp, uv + texel * vec2( 2.0, -2.0), 0.0).rgb;
    let d = textureSampleLevel(bloom_src, linear_samp, uv + texel * vec2(-1.0, -1.0), 0.0).rgb;
    let e = textureSampleLevel(bloom_src, linear_samp, uv + texel * vec2( 1.0, -1.0), 0.0).rgb;
    let f = textureSampleLevel(bloom_src, linear_samp, uv + texel * vec2(-2.0,  0.0), 0.0).rgb;
    let g = textureSampleLevel(bloom_src, linear_samp, uv, 0.0).rgb;
    let h = textureSampleLevel(bloom_src, linear_samp, uv + texel * vec2( 2.0,  0.0), 0.0).rgb;
    let i = textureSampleLevel(bloom_src, linear_samp, uv + texel * vec2(-1.0,  1.0), 0.0).rgb;
    let j = textureSampleLevel(bloom_src, linear_samp, uv + texel * vec2( 1.0,  1.0), 0.0).rgb;
    let k = textureSampleLevel(bloom_src, linear_samp, uv + texel * vec2(-2.0,  2.0), 0.0).rgb;
    let l = textureSampleLevel(bloom_src, linear_samp, uv + texel * vec2( 0.0,  2.0), 0.0).rgb;
    let m = textureSampleLevel(bloom_src, linear_samp, uv + texel * vec2( 2.0,  2.0), 0.0).rgb;
    let color = g * 0.125 + (a + c + k + m) * 0.03125 + (b + f + h + l) * 0.0625 + (d + e + i + j) * 0.125;
    textureStore(bloom_dst, vec2<i32>(gid.xy), vec4<f32>(color, 0.0));
}

// ── cs_bloom_upsample: sum i = mip i + upsampled sum i+1 ──────────────────────
// Dispatched coarse to fine. Each coarser sum is reconstructed with the same
// cubic B-spline fs_uber uses, at this mip's texel centres, and this mip is
// added unfiltered; fs_uber then B-spline upsamples sum 0 once. Mips 0 and 1
// see exactly the filtering of sampling each mip at output resolution; mips
// 2-4 get one extra reconstruction step per level, a slight smoothing of glows
// that are already four or more mip-0 texels wide.
@compute @workgroup_size(8, 8, 1)
fn cs_bloom_upsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(bloom_up_dst);
    if gid.x >= dst_dims.x || gid.y >= dst_dims.y { return; }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dst_dims);
    let sum = textureLoad(bloom_up_mip, vec2<i32>(gid.xy), 0).rgb
            + sample_bspline(bloom_up_coarser, uv);
    textureStore(bloom_up_dst, vec2<i32>(gid.xy), vec4<f32>(sum, 0.0));
}

// ── Tonemapping operators ──────────────────────────────────────────────────────

fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

fn tonemap_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = vec3<f32>(0.15); let b = vec3<f32>(0.50);
    let c = vec3<f32>(0.10); let d = vec3<f32>(0.20);
    let e = vec3<f32>(0.02); let f = vec3<f32>(0.30);
    return saturate(((x * (a * x + c * b) + d * e)) / (x * (a * x + b) + d * f) - e / f);
}

fn tonemap_reinhard(x: vec3<f32>) -> vec3<f32> {
    return x / (1.0 + x);
}

fn uncharted2_curve(v: vec3<f32>) -> vec3<f32> {
    let A = 0.15; let B = 0.50; let C = 0.10; let D = 0.20;
    let E = 0.02; let F = 0.30;
    return ((v * (A * v + C * B) + D * E) / (v * (A * v + B) + D * F)) - E / F;
}

fn tonemap_uncharted2(x: vec3<f32>) -> vec3<f32> {
    let W = 11.2;
    let white_scale = 1.0 / uncharted2_curve(vec3<f32>(W));
    return saturate(uncharted2_curve(x) * white_scale);
}

// Lottes, "Advanced Techniques and Optimization of HDR Color Pipelines"
// (GDC 2016): x^a / (x^(a d) b + c), contrast `a` and shoulder `d`, with b and
// c solved so that middle grey lands on `mid_out` and `hdr_max` on 1.
fn tonemap_lottes(x: vec3<f32>) -> vec3<f32> {
    let a = 1.6; let d = 0.977;
    let hdr_max = 16.0;
    let mid_in = 0.18;
    let mid_out = 0.267;
    let max_a = pow(hdr_max, a); let max_ad = pow(hdr_max, a * d);
    let mid_a = pow(mid_in, a); let mid_ad = pow(mid_in, a * d);
    let scale = (max_ad - mid_ad) * mid_out;
    let b = (max_a * mid_out - mid_a) / scale;
    let c = (max_ad * mid_a - max_a * mid_ad * mid_out) / scale;
    let v = clamp(x, vec3<f32>(0.0), vec3<f32>(hdr_max));
    return saturate(pow(v, vec3<f32>(a)) / (pow(v, vec3<f32>(a * d)) * b + c));
}

// AgX: scene-linear Rec.709 into its inset working space, log2 encoded over
// [AGX_MIN_EV, AGX_MAX_EV], through the contrast curve (a table), back out and
// to display-linear (the curve's output is display encoded, gamma 2.2).
//
// The curve is a table, not a fitted polynomial: the common polynomial fit of
// AgX's contrast is about 18% brighter than the reference at middle grey
// (display-linear 0.215 against 0.181) and the punchy look is no plain power of
// it. The tables are the reference transform itself, sampled on a neutral ramp
// over the encoding's range (129 steps of the log encoding, display-linear
// raised to 1/2.2): the base view, and the base with its punchy look, which
// carries that look's contrast and saturation (per channel through the table,
// the hue and chroma then come from the inset/outset matrices alone; checked
// on colours against the reference to a few percent).
const AGX_MIN_EV: f32 = -12.47393;
const AGX_MAX_EV: f32 = 4.026069;
const AGX_LUT_WIDTH: f32 = 1024.0;

// The contrast curve at encoded position `t` (0 to 1), sampled from the baked
// 1024x2 R16Float LUT texture (row 0 base, row 1 punchy) with hardware linear
// filtering instead of dynamically indexing constant arrays.
fn agx_contrast(t: f32, punchy: bool) -> f32 {
    let u = (clamp(t, 0.0, 1.0) * (AGX_LUT_WIDTH - 1.0) + 0.5) / AGX_LUT_WIDTH;
    let v = select(0.25, 0.75, punchy);
    return textureSampleLevel(agx_lut_tex, linear_samp, vec2<f32>(u, v), 0.0).r;
}

fn agx_curve(x: vec3<f32>, punchy: bool) -> vec3<f32> {
    let inset = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let outset = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let encoded = clamp(log2(max(inset * x, vec3<f32>(1e-10))), vec3<f32>(AGX_MIN_EV), vec3<f32>(AGX_MAX_EV));
    let t = (encoded - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV);
    let v = vec3<f32>(agx_contrast(t.x, punchy), agx_contrast(t.y, punchy), agx_contrast(t.z, punchy));
    let display = outset * v;
    return pow(saturate(display), vec3<f32>(2.2));
}

// Scene luminance (at the curve's input) below which AgX punchy keeps a
// colour's hue and saturation: one EV under middle grey.
const AGX_PUNCHY_CHROMA_LUMINANCE: f32 = 0.09;

fn tonemap_agx(x: vec3<f32>, punchy: bool) -> vec3<f32> {
    let mapped = agx_curve(x, punchy);
    // AgX's toe separates a dark colour's channels more the darker it is,
    // and the punchy look (a power and a saturation boost per channel)
    // multiplies that: grass in shade lost its yellow to pure green, and
    // with it the variation between its tiles. Below the reference
    // luminance, punchy takes the hue and saturation the same colour has at
    // the reference, at its own luminance: a darker colour is darker, not
    // purer. A smooth maximum of the two luminances joins the two without a
    // kink; from four times the reference up nothing changes.
    let y = dot(x, vec3<f32>(0.2126, 0.7152, 0.0722));
    if !punchy || !(y > 1e-10) || y >= 4.0 * AGX_PUNCHY_CHROMA_LUMINANCE { return mapped; }
    let k = y / AGX_PUNCHY_CHROMA_LUMINANCE;
    let reference = agx_curve(x * (pow(1.0 + k * k * k * k, 0.25) / k), true);
    let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
    let reference_luma = dot(reference, luma);
    if !(reference_luma > 0.0) { return mapped; }
    return saturate(reference * (dot(mapped, luma) / reference_luma));
}

// The film curve per channel with adjustable parts, on the log10 of the light: a
// straight line of slope `slope`, a sigmoid toe under it and a sigmoid shoulder
// over it, joined smoothly. `toe` and `shoulder` are the shares of the display's
// range each takes, `white_clip` how far above white the shoulder aims (the
// larger, the sooner it reaches white). Middle grey stays at 0.18 while the toe
// reaches it. Kept rising over the ranges clamped to here.
fn tonemap_film(x: vec3<f32>, slope: f32, toe: f32, shoulder: f32, white_clip: f32) -> vec3<f32> {
    return saturate(film_curve(x, slope, toe, shoulder, white_clip));
}

// `tonemap_film` before its clamp to the display's range: up to 1 + white_clip.
fn film_curve(x: vec3<f32>, slope: f32, toe: f32, shoulder: f32, white_clip: f32) -> vec3<f32> {
    let grey = 0.18;
    let k = clamp(slope, 0.4, 1.5);
    let toe_height = 1.0 - clamp(toe, 0.0, 0.8);
    let white = 1.0 + clamp(white_clip, 0.0, 0.2);
    let shoulder_height = white - clamp(shoulder, 0.0, 0.9);
    let bend = grey / toe_height - 1.0;
    let log_grey = log2(grey) / log2(10.0);
    let toe_at = log_grey - 0.5 * log((1.0 + bend) / (1.0 - bend)) * toe_height / k;
    let line = toe_height / k - toe_at;
    let shoulder_at = (white - shoulder_height) / k - line;
    let v = log2(max(x, vec3<f32>(1e-10))) / log2(10.0);
    let straight = k * (v + line);
    let low = 2.0 * toe_height / (1.0 + exp(-2.0 * k / toe_height * (v - toe_at)));
    let high = white - 2.0 * shoulder_height / (1.0 + exp(2.0 * k / shoulder_height * (v - shoulder_at)));
    let toe_part = select(straight, low, v < vec3<f32>(toe_at));
    let shoulder_part = select(straight, high, v > vec3<f32>(shoulder_at));
    let span = shoulder_at - toe_at;
    var t = saturate((v - toe_at) / select(min(span, -1e-4), max(span, 1e-4), span >= 0.0));
    if span < 0.0 { t = 1.0 - t; }
    t = t * t * (3.0 - 2.0 * t);
    return mix(toe_part, shoulder_part, t);
}

// ── Wide-gamut film (tone map operator 9) ──────────────────────────────────────
// The film curve applied in ACEScg (AP1) primaries with the published ACES
// reference transform's glow and red adjustments and its blue light artifact
// correction, and graded in that space (`color_grade_wide`). A curve per
// Rec.709 channel makes a dark colour purer the darker it is: bluish shade turns
// bluer. Matrices: linear Rec.709 (D65) <-> AP1 (D60) by Bradford, AP1 <-> AP0.

const AP1_LUMA: vec3<f32> = vec3<f32>(0.2722287, 0.6740818, 0.0536895);

fn ap1_from_rec709(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(vec3<f32>(0.6131949, 0.3395153, 0.0473681), c),
        dot(vec3<f32>(0.0702050, 0.9163328, 0.0134492), c),
        dot(vec3<f32>(0.0206189, 0.1095672, 0.8696059), c));
}

fn rec709_from_ap1(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(vec3<f32>(1.7047800, -0.6216933, -0.0832457), c),
        dot(vec3<f32>(-0.1302596, 1.1408311, -0.0105485), c),
        dot(vec3<f32>(-0.0240091, -0.1289999, 1.1532490), c));
}

// The ACES glow (a lift of dark saturated colours) and red modifier, in AP0.
fn aces_sweeteners(ap1: vec3<f32>) -> vec3<f32> {
    var c = vec3<f32>(
        dot(vec3<f32>(0.6954522, 0.1406787, 0.1638691), ap1),
        dot(vec3<f32>(0.0447946, 0.8596711, 0.0955343), ap1),
        dot(vec3<f32>(-0.0055259, 0.0040252, 1.0015007), ap1));
    let high = max(c.r, max(c.g, c.b));
    let low = min(c.r, min(c.g, c.b));
    let saturation = (max(high, 1e-10) - max(low, 1e-10)) / max(high, 1e-2);
    let chroma = sqrt(max(c.b * (c.b - c.g) + c.g * (c.g - c.r) + c.r * (c.r - c.b), 0.0));
    let yc = (c.b + c.g + c.r + 1.75 * chroma) / 3.0;
    let s = (saturation - 0.4) / 0.2;
    let t = max(1.0 - abs(s / 2.0), 0.0);
    let gain = 0.05 * (1.0 + sign(s) * (1.0 - t * t)) / 2.0;
    let mid = 0.08;
    var glow = 0.0;
    if yc <= mid * 2.0 / 3.0 {
        glow = gain;
    } else if yc < mid * 2.0 {
        glow = gain * (mid / yc - 0.5);
    }
    c *= 1.0 + glow;
    var hue = 0.0;
    if !(c.r == c.g && c.g == c.b) {
        hue = atan2(sqrt(3.0) * (c.g - c.b), 2.0 * c.r - c.g - c.b) * (180.0 / 3.14159265);
    }
    // The hue is already within +-180 degrees of red.
    let near_red = smoothstep(0.0, 1.0, 1.0 - abs(2.0 * hue / 135.0));
    c.r += near_red * near_red * saturation * (0.03 - c.r) * (1.0 - 0.82);
    return max(vec3<f32>(
        dot(vec3<f32>(1.4514393, -0.2365107, -0.2149286), c),
        dot(vec3<f32>(-0.0765538, 1.1762297, -0.0996759), c),
        dot(vec3<f32>(0.0083161, -0.0060324, 0.9977163), c)), vec3<f32>(0.0));
}

// The curve's share of the blue correction (the source of the constant 0.6 is
// the engines this operator is meant to match: part of the correction, not all).
const BLUE_CORRECTION: f32 = 0.6;

fn tonemap_film_wide(x: vec3<f32>, slope: f32, toe: f32, shoulder: f32, white_clip: f32) -> vec3<f32> {
    var c = ap1_from_rec709(x);
    // Blue light artifact correction (the ACES look transform), undone after the
    // curve so that white stays white.
    let corrected = vec3<f32>(
        dot(vec3<f32>(0.9386394, 0.0, 0.0613606), c),
        dot(vec3<f32>(0.0, 0.8307941, 0.1692059), c),
        c.b);
    c = mix(c, corrected, BLUE_CORRECTION);
    var w = aces_sweeteners(c);
    w = mix(vec3<f32>(dot(w, AP1_LUMA)), w, 0.96);
    var t = film_curve(w, slope, toe, shoulder, white_clip);
    t = max(mix(vec3<f32>(dot(t, AP1_LUMA)), t, 0.93), vec3<f32>(0.0));
    let restored = vec3<f32>(
        dot(vec3<f32>(1.0653749, 0.0, -0.0653710), t),
        dot(vec3<f32>(0.0, 1.2036635, -0.2036677), t),
        t.b);
    t = mix(t, restored, BLUE_CORRECTION);
    return saturate(rec709_from_ap1(t));
}

// The wide-gamut operator's grade, in AP1 and in the order saturation, contrast
// (around 0.18), gamma, gain, offset.
fn color_grade_wide(color: vec3<f32>) -> vec3<f32> {
    var c = ap1_from_rec709(color);
    let luma = dot(c, AP1_LUMA);
    let range_gain = tonal_gain(luma, postprocess.shadows_gain, postprocess.midtones_gain,
        postprocess.highlights_gain, postprocess.shadows_max, postprocess.highlights_min);
    c = max(mix(vec3<f32>(luma), c, postprocess.color_saturation), vec3<f32>(0.0));
    c = 0.18 * pow(c / 0.18, postprocess.color_contrast);
    c = pow(c, postprocess.color_gamma);
    c = c * postprocess.color_gain * range_gain + postprocess.color_offset;
    return rec709_from_ap1(c);
}

fn apply_tonemap(color: vec3<f32>) -> vec3<f32> {
    let op = postprocess.tonemap_operator;
    if op == 5u { return color; } // None — skip
    var c = color * postprocess.tonemap_exposure;
    c = c / postprocess.tonemap_white_point;
    if op == 0u { return tonemap_aces(c); }
    if op == 1u { return tonemap_filmic(c); }
    if op == 2u { return tonemap_reinhard(c); }
    if op == 3u { return tonemap_uncharted2(c); }
    if op == 4u { return tonemap_lottes(c); }
    if op == 6u { return tonemap_agx(c, false); }
    if op == 7u { return tonemap_agx(c, true); }
    if op == 8u {
        return tonemap_film(c, postprocess.film_slope, postprocess.film_toe, postprocess.film_shoulder, postprocess.film_white_clip);
    }
    if op == 9u {
        return tonemap_film_wide(c, postprocess.film_slope, postprocess.film_toe, postprocess.film_shoulder, postprocess.film_white_clip);
    }
    return c; // fallback: pass through
}

// ── Highlights on an HDR display ───────────────────────────────────────────────
//
// Every operator above ends at 1, the white of an SDR display: its shoulder
// presses all that is brighter into the last bit under it. A display with
// headroom gets that light back. The operator's straight part, a line in log-log
// through middle grey with the slope the operator has there, is carried on past
// white, and what the shoulder took off it is added again, rolled off so that it
// ends at the display's peak. So
//   - with no headroom the picture is the SDR one, exactly;
//   - up to middle grey it is the SDR one on every display, and it leaves it
//     smoothly from there: a project is graded once;
//   - an operator keeps its colours, also how bright ones go to white: the gain
//     is one factor for the whole pixel.

const MIDDLE_GREY: f32 = 0.18;

// How far above white the display goes: 1 is an SDR display.
fn display_headroom() -> f32 {
    return max(postprocess.display_headroom, 1.0);
}

fn tonemapped_grey(x: f32) -> f32 {
    let shown = apply_tonemap(vec3<f32>(x));
    return max(shown.r, max(shown.g, shown.b));
}

// x: what the operator shows middle grey as. y: its slope there, log over log,
// taken half a stop wide.
fn grey_anchor() -> vec2<f32> {
    if display_headroom() <= 1.0 { return vec2<f32>(1.0); }
    let quarter_stop = exp2(0.25);
    let above = max(tonemapped_grey(MIDDLE_GREY * quarter_stop), 1e-6);
    let below = max(tonemapped_grey(MIDDLE_GREY / quarter_stop), 1e-6);
    return vec2<f32>(tonemapped_grey(MIDDLE_GREY), max(2.0 * log2(above / below), 0.0));
}

// What the tone mapped colour of the scene-linear `color` is multiplied by.
// `grey` is `grey_anchor()`.
fn highlight_gain(color: vec3<f32>, grey: vec2<f32>) -> f32 {
    let over = display_headroom() - 1.0;
    // Without an operator nothing was pressed together.
    if over <= 0.0 || postprocess.tonemap_operator == 5u { return 1.0; }
    let x = max(color.r, max(color.g, color.b));
    if x <= MIDDLE_GREY { return 1.0; }
    let shown = max(tonemapped_grey(x), 1e-6);
    let straight = grey.x * pow(x / MIDDLE_GREY, grey.y);
    let pressed = max(straight - shown, 0.0);
    return 1.0 + pressed * over / ((pressed + over) * shown);
}

// ── Color grading ──────────────────────────────────────────────────────────────

// The grading wheels (hue shift, then lift/gamma/gain) are off at their
// identity values: no hue shift, lift 0, gamma 0 (exponent 1), gain 1.
fn grading_wheels_active() -> bool {
    return abs(postprocess.hue_shift) >= 0.001
        || any(postprocess.lift_color != vec3<f32>(0.0))
        || any(postprocess.gamma_color != vec3<f32>(0.0))
        || any(postprocess.gain_color != vec3<f32>(1.0));
}

// Post volumes blend the wheels' fields on the GPU, so they are evaluated per
// pixel: a 3x3 multiply and a pow, only while a wheel is set.
fn apply_wheel_grade(color: vec3<f32>) -> vec3<f32> {
    if !grading_wheels_active() { return color; }
    let graded = grade_wheels(color);
    return mix(color, graded, postprocess.lut_intensity);
}

// ── Grading tables ─────────────────────────────────────────────────────────────
//
// `lut_tex` holds the frame's tables (`GradingTables`): N texels wide and high
// and N deep per table, table k in the k-th block of depth. Without any it is a
// single texel (`no_grading_tables`).

// The encoded `color` as table `table` shows it; unchanged for 0 and for a
// table the texture does not hold.
fn sample_table(table: u32, color: vec3<f32>) -> vec3<f32> {
    let dims = textureDimensions(lut_tex);
    if table == 0u || dims.x < 2u || table > dims.z / dims.x { return color; }
    let size = f32(dims.x);
    var uvw = grading_lut_uvw(color, size);
    // Between the first and last texel centre of the table's own block, so no
    // neighbour is filtered in.
    uvw.z = (f32(table - 1u) + uvw.z) * size / f32(dims.z);
    return textureSampleLevel(lut_tex, linear_samp, uvw, 0.0).rgb;
}

// The grading table on display-referred colour, after tone mapping:
// scene-linear HDR clamped into it would clip every highlight before the tone
// curve. A table is made on the encoded (sRGB) picture, as grading tools and
// `.cube` files have it, so the linear colour is encoded to look it up and what
// comes out is decoded. Where volumes fade from one table to another, both are
// read.
fn apply_table_grade(color: vec3<f32>) -> vec3<f32> {
    let dims = textureDimensions(lut_tex);
    if dims.x < 2u || (postprocess.lut_from == 0u && postprocess.lut_to == 0u) { return color; }
    let encoded = srgb_encode(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)));
    var looked_up = sample_table(postprocess.lut_to, encoded);
    if postprocess.lut_from != postprocess.lut_to {
        looked_up = mix(sample_table(postprocess.lut_from, encoded), looked_up, postprocess.lut_mix);
    }
    return mix(color, srgb_decode(looked_up), postprocess.lut_intensity);
}

// The grade of display-referred colour: the wheels, then the table.
fn grade_display(color: vec3<f32>) -> vec3<f32> {
    return apply_table_grade(apply_wheel_grade(color));
}

// The gain of light of luminance `l` from the gains of the three tonal ranges:
// shadows fade out from black to `shadows_max`, highlights fade in from
// `highlights_min` to 1, midtones take the rest.
fn tonal_gain(l: f32, shadows: vec3<f32>, midtones: vec3<f32>, highlights: vec3<f32>,
              shadows_max: f32, highlights_min: f32) -> vec3<f32> {
    let one = vec3<f32>(1.0);
    if all(shadows == one) && all(midtones == one) && all(highlights == one) { return one; }
    let ws = 1.0 - smoothstep(0.0, max(shadows_max, 1e-4), l);
    let wh = smoothstep(min(highlights_min, 0.999), 1.0, l);
    let wm = max(1.0 - ws - wh, 0.0);
    return (shadows * ws + midtones * wm + highlights * wh) / (ws + wm + wh);
}

// Scene-linear grading: gain, offset and gamma, contrast in
// log2 around middle grey (it keeps 0.18 and spreads stops), saturation
// around luminance (it keeps brightness).
fn color_grade(color: vec3<f32>) -> vec3<f32> {
    var c = color;
    let range_gain = tonal_gain(luminance(c), postprocess.shadows_gain, postprocess.midtones_gain,
        postprocess.highlights_gain, postprocess.shadows_max, postprocess.highlights_min);
    c = c * postprocess.color_gain * range_gain + postprocess.color_offset;
    c = pow(max(c, vec3<f32>(0.0)), postprocess.color_gamma);
    c = 0.18 * pow(c / 0.18, postprocess.color_contrast);
    c = mix(vec3<f32>(luminance(c)), c, postprocess.color_saturation);
    return max(c, vec3<f32>(0.0));
}

// ── White balance ──────────────────────────────────────────────────────────────

// Chromaticity of a blackbody of `t` kelvin (Kim et al. 2002, 1667 to
// 25000 K).
fn planckian_xy(t_in: f32) -> vec2<f32> {
    let t = clamp(t_in, 1667.0, 25000.0);
    let t2 = t * t;
    let t3 = t2 * t;
    var x: f32;
    if t <= 4000.0 {
        x = -0.2661239e9 / t3 - 0.2343589e6 / t2 + 0.8776956e3 / t + 0.179910;
    } else {
        x = -3.0258469e9 / t3 + 2.1070379e6 / t2 + 0.2226347e3 / t + 0.240390;
    }
    let x2 = x * x;
    let x3 = x2 * x;
    var y: f32;
    if t <= 2222.0 {
        y = -1.1063814 * x3 - 1.34811020 * x2 + 2.18555832 * x - 0.20219683;
    } else if t <= 4000.0 {
        y = -0.9549476 * x3 - 1.37418593 * x2 + 2.09137015 * x - 0.16748867;
    } else {
        y = 3.0817580 * x3 - 5.87338670 * x2 + 3.75112997 * x - 0.37001483;
    }
    return vec2<f32>(x, y);
}

// White balance: the light of `white_temp` K (tint along green-magenta)
// adapted to the 6500 K white by Bradford's transform, in linear Rec.709:
// a scene lit at 3200 K reads neutral at 3200; 6500 K changes nothing. The
// wide-gamut operator takes daylight (the CIE D series) from 4000 K up and
// adapts to D65, as the engines it matches define a white temperature.
fn white_balance(color: vec3<f32>) -> vec3<f32> {
    if postprocess.white_balance_enabled == 0u { return color; }
    // Rows of the matrices.
    let bradford = transpose(mat3x3<f32>(
        vec3<f32>(0.8951, 0.2664, -0.1614),
        vec3<f32>(-0.7502, 1.7135, 0.0367),
        vec3<f32>(0.0389, -0.0685, 1.0296)));
    let to_xyz = transpose(mat3x3<f32>(
        vec3<f32>(0.4124, 0.3576, 0.1805),
        vec3<f32>(0.2126, 0.7152, 0.0722),
        vec3<f32>(0.0193, 0.1192, 0.9505)));
    let bradford_inverse = transpose(mat3x3<f32>(
        vec3<f32>(0.9869929, -0.1470543, 0.1599627),
        vec3<f32>(0.4323053, 0.5183603, 0.0492912),
        vec3<f32>(-0.0085287, 0.0400428, 0.9684867)));
    let to_rgb = transpose(mat3x3<f32>(
        vec3<f32>(3.2406, -1.5372, -0.4986),
        vec3<f32>(-0.9689, 1.8758, 0.0415),
        vec3<f32>(0.0557, -0.2040, 1.0570)));
    var source = planckian_xy(postprocess.white_temp);
    var white = planckian_xy(6500.0);
    if postprocess.tonemap_operator == 9u {
        white = vec2<f32>(0.31270, 0.32900);
        let t = clamp(postprocess.white_temp, 1667.0, 25000.0);
        if t >= 4000.0 {
            var x = 0.244063 + 0.09911e3 / t + 2.9678e6 / (t * t) - 4.6070e9 / (t * t * t);
            if t > 7000.0 { x = 0.237040 + 0.24748e3 / t + 1.9018e6 / (t * t) - 2.0064e9 / (t * t * t); }
            source = vec2<f32>(x, -3.0 * x * x + 2.87 * x - 0.275);
        }
    }
    source += vec2<f32>(0.0, postprocess.white_tint * 0.02);
    let gain = (bradford * xy_to_xyz(white)) / (bradford * xy_to_xyz(source));
    return max(to_rgb * (bradford_inverse * (gain * (bradford * (to_xyz * color)))), vec3<f32>(0.0));
}

// XYZ (Y = 1) of chromaticity `xy`.
fn xy_to_xyz(xy: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(xy.x / xy.y, 1.0, (1.0 - xy.x - xy.y) / xy.y);
}

// ── Vignette ───────────────────────────────────────────────────────────────────

fn apply_vignette(color: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    if postprocess.vignette_enabled == 0u || postprocess.vignette_model != 0u { return color; }
    let center = uv - 0.5;
    let dist = length(center * vec2<f32>(1.0 / max(postprocess.vignette_roundness, 0.001), 1.0));
    let vignette = 1.0 - saturate(dist * postprocess.vignette_smoothness) * postprocess.vignette_intensity;
    return mix(postprocess.vignette_color, color, vignette);
}

// The share of light a lens passes at `uv`, by the cosine-fourth law of the
// angle between the pixel's ray and the lens axis, read off the projection.
// `strength` scales the squared tangent: 1 is the law, 0 nothing. A parallel
// projection has no lens angle.
fn vignette_natural(proj: mat4x4<f32>, uv: vec2<f32>, strength: f32) -> f32 {
    if abs(proj[2][3]) < 0.5 { return 1.0; }
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let tangent = (ndc + vec2<f32>(proj[2][0], proj[2][1])) / vec2<f32>(proj[0][0], proj[1][1]);
    let d = 1.0 + max(strength, 0.0) * dot(tangent, tangent);
    return 1.0 / (d * d);
}

// ── Film grain ─────────────────────────────────────────────────────────────────

// Uniform noise on an integer lattice of cells `grain_size` output pixels
// wide, a new field each frame. The cells are hashed as integers: a float hash
// of a screen position (`fract(sin(dot(p, k)))`) loses its low bits at pixel
// sized arguments and draws diagonal lines. Between cell centres the four
// nearest values are blended and divided by the weights' length, so the
// grain's strength is the same everywhere and a fractional size shows no
// beat; at size 1 each pixel is one cell.
fn grain_noise(position: vec2<f32>, size: f32, frame: u32) -> f32 {
    let p = position / size - 0.5;
    let base = floor(p);
    let f = p - base;
    let cell = bitcast<vec2<u32>>(vec2<i32>(base));
    let seed = helio_pcg(frame);
    let top = helio_pcg(cell.y + seed);
    let bottom = helio_pcg(cell.y + 1u + seed);
    let values = vec4<f32>(vec4<u32>(
        helio_pcg(cell.x + top),
        helio_pcg(cell.x + 1u + top),
        helio_pcg(cell.x + bottom),
        helio_pcg(cell.x + 1u + bottom),
    )) * (2.0 / 4294967295.0) - 1.0;
    let weights = vec4<f32>((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
    return dot(values, weights) / length(weights);
}

// The grain's width in output pixels for a picture `height` pixels high.
fn grain_pixels(size: f32, scales_with_height: bool, height: f32) -> f32 {
    let scaled = select(size, size * height / 1080.0, scales_with_height);
    return max(scaled, 0.01);
}

// `position` is the output pixel (`@builtin(position)`), `height` the output's
// height in pixels, `frame` the frame index.
fn apply_grain(color: vec3<f32>, position: vec2<f32>, height: f32, frame: u32) -> vec3<f32> {
    if postprocess.grain_enabled == 0u { return color; }
    let size = grain_pixels(postprocess.grain_size, postprocess.grain_scales_with_height != 0u, height);
    let grain = grain_noise(position, size, frame);
    // HDR output keeps values above 1, where `1 - l` is negative.
    let amount = postprocess.grain_intensity * pow(max(1.0 - luminance(color), 0.0), postprocess.grain_response);
    return color + grain * amount;
}

// ── Motion blur ────────────────────────────────────────────────────────────────

fn apply_motion_blur(color: vec3<f32>, uv: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    if MOTION_BLUR_MAX_SAMPLES <= 0 || postprocess.motion_blur_enabled == 0u { return color; }

    // Velocity is at the internal resolution, which the colour input may not
    // be (temporal upscaling), and in its own pixels. The amount is the share
    // of the frame the shutter is open: how much of the motion is smeared.
    let velocity_dims = vec2<f32>(textureDimensions(velocity_tex));
    let velocity = textureLoad(velocity_tex, vec2<i32>(uv * velocity_dims), 0).rg
        * (dims / velocity_dims)
        * clamp(postprocess.motion_blur_amount * postprocess.blend_weight_motion_blur, 0.0, 1.0);
    let vel_len = length(velocity);
    if vel_len < 0.5 { return color; }

    let clamped_vel = normalize(velocity) * min(vel_len, postprocess.motion_blur_max);
    let samples = min(i32(vel_len / 2.0 + 2.0), MOTION_BLUR_MAX_SAMPLES);
    let step = clamped_vel / f32(samples) / dims;

    var blurred = vec3<f32>(0.0);
    for (var i = 0; i < samples; i++) {
        let sample_uv = uv - step * f32(i);
        blurred += textureSampleLevel(hdr_input, linear_samp, sample_uv, 0.0).rgb;
    }
    return blurred / f32(samples);
}

// Cubic B-spline reconstruction of a reduced-resolution image in 4 bilinear
// taps (each tap resolves a 2x2 weighted footprint). Bilinear magnification
// of bloom mips and the quarter-res glare shows each source texel
// as a hard block around very bright sources; the B-spline is C2-smooth and
// radially near-isotropic, so glows stay round at any upscale factor.
fn sample_bspline(tex: texture_2d<f32>, uv: vec2<f32>) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(tex));
    let p = uv * size - 0.5;
    let base = floor(p);
    let f = p - base;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let s0 = w0 + w1;
    let s1 = w2 + w3;
    let t0 = (base - 1.0 + w1 / s0 + 0.5) / size;
    let t1 = (base + 1.0 + w3 / s1 + 0.5) / size;
    return textureSampleLevel(tex, linear_samp, vec2(t0.x, t0.y), 0.0).rgb * s0.x * s0.y
         + textureSampleLevel(tex, linear_samp, vec2(t1.x, t0.y), 0.0).rgb * s1.x * s0.y
         + textureSampleLevel(tex, linear_samp, vec2(t0.x, t1.y), 0.0).rgb * s0.x * s1.y
         + textureSampleLevel(tex, linear_samp, vec2(t1.x, t1.y), 0.0).rgb * s1.x * s1.y;
}

// ── Dither ────────────────────────────────────────────────────────────────────

// What `color` is moved by, in steps of the output, before the output rounds it:
// within half a step either way, evenly, so that pixels next to each other round
// up as often as the colour lies towards the next step. A slow gradient (a clear
// sky, fog, a dark wall) then has no bands and its mean is right. Black and white
// stay what they are. Any other step does as far as the card rounds in the middle
// between two steps: a tenth of its pixels may be one step off where it does not.
fn dither(color: vec3<f32>, position: vec2<f32>) -> vec3<f32> {
    if OUTPUT_STEPS <= 0.0 { return color; }
    let shown = clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
    if OUTPUT_IS_SRGB {
        let code = dithered(srgb_encode(shown), position, OUTPUT_STEPS);
        return srgb_decode(max(code, vec3<f32>(0.0)));
    }
    return dithered(shown, position, OUTPUT_STEPS);
}

// ── fs_uber ────────────────────────────────────────────────────────────────────

struct UberOut {
    @builtin(position) pos: vec4<f32>,
    @location(0)       uv:  vec2<f32>,
    // The tone curve at middle grey (`grey_anchor`).
    @location(1) @interpolate(flat, either) grey: vec2<f32>,
}

@vertex
fn vs_uber(@builtin(vertex_index) vi: u32) -> UberOut {
    let at = fullscreen(vi);
    return UberOut(at.pos, at.uv, grey_anchor());
}

@fragment
fn fs_uber(in: UberOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(hdr_input));
    let uv = in.uv;

    // hdr_input is scene-linear and already contains participating media:
    // the media composite applied transmittance and in-scattering at each
    // surface's depth before transparency and AA, so metering, bloom and glare
    // extraction below all see scattered light.
    let source = textureSampleLevel(hdr_input, linear_samp, uv, 0.0);
    if DEBUG_VIEW {
        return vec4<f32>(chain_light(source.rgb), source.a);
    }
    // 0. Motion blur gathers scene radiance, so everything after it (exposure,
    // grade, tone curve) applies to the blurred image.
    var color = chain_light(apply_motion_blur(source.rgb, uv, dims));

    //%P0

    // 1. Exposure — one scene-linear multiplier for image, bloom and glare;
    // the image also takes its local exposure.
    let exposure = exposure_scale();
    let local_gain = local_exposure_scale(color, uv);
    color *= exposure * local_gain;

    // 2. Bloom composite. Bloom was extracted from the same image, so it
    // takes the same exposure as the image it came from.
    if postprocess.bloom_enabled != 0u && postprocess.bloom_intensity > 0.0 {
        var bloom = vec3<f32>(0.0);
        bloom += chain_light(sample_bspline(bloom_sum, uv));
        // Mean over the chain: every mip carries the same extracted energy, so
        // bloom_intensity is the fraction of it scattered, not five times that.
        if postprocess.bloom_mode == 0u {
            color += bloom * (exposure / 5.0);
        } else {
            // The blurred light takes the pixel's own exposure, so a flat
            // picture comes out as it went in.
            color = bloom_scatter(color, bloom * (exposure * local_gain / 5.0),
                postprocess.bloom_intensity * postprocess.blend_weight_bloom);
        }
    }

    // 2b. Glare: optical light the frame's glare publisher scattered, in the
    // same scene-linear units, so it is exposed like the image and tone mapped
    // once with it. B-spline upsampled from reduced resolution so compact glare
    // around small sources stays round. Without a publisher the texture is the
    // 1x1 black stand-in and adds nothing.
    color += max(chain_light(sample_bspline(glare_input, uv)), vec3<f32>(0.0)) * exposure;

    // 2c. Natural vignette: the lens's falloff is scene light, so the tone
    // curve takes it with the rest.
    if postprocess.vignette_enabled != 0u && postprocess.vignette_model == 1u {
        color *= vignette_natural(cameras[0].proj, uv, postprocess.vignette_natural_strength);
    }

    // 3./4. Color grading and white balance. The wide-gamut operator balances
    // the light first and grades in its own space.
    if postprocess.tonemap_operator == 9u {
        color = color_grade_wide(white_balance(color));
    } else {
        color = white_balance(color_grade(color));
    }

    // 5. Tonemapping
    let highlight = highlight_gain(color, in.grey);
    color = apply_tonemap(color);

    // 5b. The wheels and the grading table, on display-referred colour.
    color = grade_display(color);

    // 5c. Highlights above white, for a display that shows them. After the
    // grade, whose LUT ends at white.
    if display_headroom() > 1.0 {
        color = min(color * highlight, vec3<f32>(display_headroom()));
    }

    //%P1

    // 6. Vignette
    color = apply_vignette(color, uv);

    // 7. Film grain
    color = apply_grain(color, in.pos.xy, in.pos.y / in.uv.y, u32(cameras[0].jitter_frame.z));

    //%P2

    //%P3

    // 8. Dither
    return vec4<f32>(dither(color, in.pos.xy), source.a);
}
