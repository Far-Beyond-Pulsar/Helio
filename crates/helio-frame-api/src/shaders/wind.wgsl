// The frame's wind, one for everything that is blown (helio_frame_api::wind).
//
// Gusts are a field that stands still in air that moves: a gust reaches one
// thing after another as it passes, the same one for all that stand in it.
// Its fronts are sharper than its backs, as fast air runs into the slower air
// before it, and they come in patches some four times as wide.
//
// No binding and no texture: a shader declares the frame's wind itself, where
// it has room for it (a uniform or a storage buffer).

/// The gusts of one width. A place `p` from the frame's origin is at
/// `cell + part + p / size` in them.
struct WindScale {
    cell: vec3<i32>,
    /// Metres between two gusts.
    size: f32,
    part: vec3<f32>,
    _pad0: f32,
    /// How far they went since the frame before, in sizes.
    moved: vec3<f32>,
    _pad1: f32,
}

struct FrameWind {
    /// The wind between the gusts, m/s.
    velocity: vec3<f32>,
    /// What the strongest gust adds, as a share of it.
    gusts: f32,
    /// The gusts, then their patches.
    scales: array<WindScale, 2>,
    /// How far the wind has taken the air, m: what drifts is so far on.
    blown: vec3<f32>,
    /// 1 where the level has a wind, however calm, and 0 where it has none.
    present: f32,
}

/// The wind at a place, now and in the frame before.
struct WindAir {
    velocity: vec3<f32>,
    /// How much of a gust there is, 0 to 1.
    gust: f32,
    velocity_before: vec3<f32>,
    gust_before: f32,
}

// Makes the noise's standard deviation 1.
const WIND_NOISE_SCALE: f32 = 268.0;
// How much sooner a gust comes than it goes.
const WIND_SHARPNESS: f32 = 0.125;
const WIND_FRONT_SHARE: f32 = 0.8;
const WIND_PATCH_SHARE: f32 = 0.6;
const WIND_GUST_FROM: f32 = -0.5;
const WIND_GUST_FULL: f32 = 2.2;
// How much of a gust goes round what it runs into.
const WIND_SIDEWAYS: f32 = 0.06;

fn wind_corner(cell: vec3<i32>, seed: u32) -> vec3<f32> {
    let c = bitcast<vec3<u32>>(cell);
    var h = (c.x * 73856093u) ^ (c.y * 19349663u) ^ (c.z * 83492791u) ^ seed;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return vec3<f32>(vec3<u32>(h, h >> 10u, h >> 20u) & vec3<u32>(1023u)) / 511.5 - 1.0;
}

/// Simplex noise at `cell + p`: how it rises (xyz, a size) and its value (w).
/// The whole cells are kept apart, so it is as fine far from the world's
/// origin as at it.
fn wind_noise(cell: vec3<i32>, p: vec3<f32>, seed: u32) -> vec4<f32> {
    let sum = cell.x + cell.y + cell.z;
    let thirds = sum / 3 - select(0, 1, sum % 3 < 0);
    let rest = f32(sum - 3 * thirds);
    let j = floor(p + (p.x + p.y + p.z + rest) / 3.0);
    let base = cell + thirds + vec3<i32>(j);
    let x0 = p - j + (rest + j.x + j.y + j.z) / 6.0;
    let g = step(x0.yzx, x0);
    let l = (1.0 - g).zxy;
    var corners = array<vec3<f32>, 4>(vec3<f32>(0.0), min(g, l), max(g, l), vec3<f32>(1.0));
    var out = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let d = x0 - corners[k] + f32(k) / 6.0;
        let t = max(0.5 - dot(d, d), 0.0);
        let rise = wind_corner(base + vec3<i32>(corners[k]), seed);
        let along = dot(rise, d);
        let t3 = t * t * t;
        out += vec4<f32>(rise * (t3 * t) - d * (8.0 * t3 * along), t3 * t * along);
    }
    return out * WIND_NOISE_SCALE;
}

fn wind_gust(front: f32, rises_downwind: f32, patchy: f32) -> f32 {
    let sharp = front - WIND_SHARPNESS * (front + 1.0) * rises_downwind;
    return smoothstep(WIND_GUST_FROM, WIND_GUST_FULL, WIND_FRONT_SHARE * sharp + WIND_PATCH_SHARE * patchy);
}

/// The wind at `place` (metres from the frame's origin). The frame before's is
/// what this gave for the place then: a thing that sways needs both, for its
/// motion vectors.
fn wind_air(wind: FrameWind, place: vec3<f32>) -> WindAir {
    let v = wind.velocity;
    let speed = length(v);
    if !(speed > 0.0) || !(wind.gusts > 0.0) || !(wind.scales[0].size > 0.0) {
        return WindAir(v, 0.0, v, 0.0);
    }
    let small = wind.scales[0];
    let large = wind.scales[1];
    let at = small.part + place / small.size;
    let n = wind_noise(small.cell, at, 1u);
    // The fronts are too sharp to be told from how they rise here; the patches
    // are not.
    let b = wind_noise(small.cell, at + small.moved, 1u);
    let m = wind_noise(large.cell, large.part + place / large.size, 2u);
    let ahead = v / speed;
    let rises = vec2<f32>(dot(n.xyz, ahead), dot(b.xyz, ahead));
    let gust = wind_gust(n.w, rises.x, m.w);
    let before = wind_gust(b.w, rises.y, m.w + dot(m.xyz, large.moved));
    let aside = WIND_SIDEWAYS * speed;
    return WindAir(
        v + (v + (n.xyz - ahead * rises.x) * aside) * (wind.gusts * gust), gust,
        v + (v + (b.xyz - ahead * rises.y) * aside) * (wind.gusts * before), before);
}

/// The wind at `place` (metres from the frame's origin), m/s.
fn wind_at(wind: FrameWind, place: vec3<f32>) -> vec3<f32> {
    return wind_air(wind, place).velocity;
}
