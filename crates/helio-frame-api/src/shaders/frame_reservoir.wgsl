// The frame's resampling (`helio_frame_api::reservoir`, `//!use
// frame_reservoir`, with `//!use frame_ray_stream`): what every consumer that
// keeps reservoirs of samples and reuses them across frames and neighbours
// (ReSTIR DI's lights at a pixel, ReSTIR GI's hits) does alike. A consumer
// owns what its sample is (a hit's point, a light's id and point) and its
// target function (what it evaluates a sample against at a receiver); the
// combine's arithmetic, its weights, the samples' worth and how a receiver
// is kept are here, once.
//
// **The combine** (generalised resampled importance sampling; Lin et al.,
// "Generalized Resampled Importance Sampling", SIGGRAPH 2022). Domains are
// the reservoirs a receiver combines: its own (the canonical one: this
// frame's sample, or its temporal reservoir in a spatial pass) and others
// (the previous frame's, neighbours'). Each domain's kept sample y_j enters
// with the resampling weight
//
//     w_j = m_j(y_j) * p_c(y_j) * W_j
//
// (`p_c` the receiver's target, `W_j` the domain's unbiased contribution
// weight, `m_j` its MIS weight), streamed into a `ReservoirCombine`
// (`reservoir_add`): one sample is chosen with probability w_j / sum, and its
// weight here is `W = sum / p_c(y)` (`reservoir_weight`). The MIS weights
// must sum to 1 over the domains at every sample the receiver's target does
// not give 0; then the estimate `f(y) W` is unbiased whatever proxy targets
// the domains were drawn with.
//
// **Pairwise MIS** (Bitterli's thesis, 2022; Wyman and Panteleev,
// "Rearchitecting Spatiotemporal Resampling for Production", HPG 2021), with
// the domains' samples' worth M as confidence weights: with the canonical
// domain c and k other domains i, the canonical's worth is split evenly over
// k pairs, pair i carries the share `(M_i + M_c / k) / N` of the total N =
// M_c + sum M_i (`reservoir_pair_share`), and within a pair the balance
// heuristic weighs the two by their worth:
//
//     m_i(y_i) = share_i * M_i p_i(y_i) / (M_i p_i(y_i) + M_c/k p_c(y_i))
//     m_c(y_c) = sum_i share_i * M_c/k p_c(y_c) / (M_c/k p_c(y_c) + M_i p_i(y_c))
//
// (`reservoir_pairwise`). Where p_c > 0 the weights sum to sum_i share_i = 1:
// unbiased with no visibility ray a neighbour, and 2k target evaluations
// where the generalised balance heuristic over all domains takes (k+1)^2. One
// other domain (k = 1: a temporal combine) is the two-domain balance
// heuristic exactly. With no other domain the canonical's weight is 1.
//
// **Targets are kept.** Each domain's target at its own sample (p_i(y_i)) is
// the one its W was taken against, kept in the reservoir, never evaluated
// again from the reservoir's packed points: at a grazing geometry the last
// bits of a point change a target by orders of magnitude, and a W read
// against another rounding than it was taken at carries that across frames
// (rendering.md section 5, "Bright discs in the editor").
//
// **The receiver at the frame's precision.** A reservoir keeps its receiver
// as the frame holds it, f32 from the eye (`reservoir_from_eye`), never as a
// direction and distance: a 16-bit direction is 3e-5 of the distance off,
// past a ray's start offset from some tens of metres, and the receiver's
// target is taken at its exact point. Its normal in 8:8
// (`reservoir_normal_word`, the low 16 bits of a word: the high 16 bits are
// the consumer's). On an origin move the consumer shifts the kept points by
// the eyes' difference.
//
// **M** in 16ths, 16 bits (`reservoir_m_bits`, `reservoir_m_of`; up to 4095:
// a cap is the consumer's setting). A combine's M is the domains' sum,
// capped (`reservoir_m`).
//
// **Boiling.** A kept sample far brighter than what its surface gets is a
// rare one whose weight reuse then hands on for M frames and to every
// neighbour: a speck, or once denoised a pale blotch, that lasts and moves.
// Its consumer sums the light its reservoirs bring over a workgroup of 8x8
// traced texels, limits one past `reservoir_boil_limit` where history takes
// it, and leaves it one sample's worth, so the next frames replace it (the
// boiling filter of RTXDI). Limiting it only where it is shown would leave
// the stored weight to come back each frame. Without reuse nothing boils.

// M's units: 16ths of a sample.
const RESERVOIR_M_UNITS: f32 = 16.0;

// `m` in RESERVOIR_M_UNITS, in a word's low 16 bits.
fn reservoir_m_bits(m: f32) -> u32 {
    return u32(clamp(round(m * RESERVOIR_M_UNITS), 0.0, 65535.0));
}

// The M a word's low 16 bits hold.
fn reservoir_m_of(bits: u32) -> f32 {
    return f32(bits & 0xffffu) / RESERVOIR_M_UNITS;
}

// Frame point `x` as a reservoir keeps it, from eye `eye`.
fn reservoir_from_eye(x: vec3<f32>, eye: vec3<f32>) -> vec3<f32> {
    return x - eye;
}

// A unit normal in 16 bits (8:8, a word's low half): the top 8 bits of each
// of `scene_pack_unit`'s axes, rounded.
fn reservoir_normal_word(n: vec3<f32>) -> u32 {
    let p = scene_pack_unit(n);
    let x = min(((p & 0xffffu) + 128u) >> 8u, 255u);
    let y = min(((p >> 16u) + 128u) >> 8u, 255u);
    return x | (y << 8u);
}

// The unit normal a word's low 16 bits hold (`reservoir_normal_word`).
fn reservoir_normal(word: u32) -> vec3<f32> {
    return scene_unpack_unit(((word & 0xffu) * 257u) | ((((word >> 8u) & 0xffu) * 257u) << 16u));
}

// A combine in progress: the resampling weights' sum, the chosen domain, the
// receiver's target at its sample, the domains' worth.
struct ReservoirCombine {
    sum: f32,
    chosen: u32,
    target_here: f32,
    m: f32,
}

// A combine of no domain yet: domain 0 chosen, of no weight.
fn reservoir_combine() -> ReservoirCombine {
    return ReservoirCombine(0.0, 0u, 0.0, 0.0);
}

// `c` with domain `index` streamed in: its resampling weight `w` (its MIS
// weight, the receiver's target `target_here` at its sample and its W), its
// worth `m`; chosen with probability w / sum by `u` in [0, 1).
fn reservoir_add(c: ReservoirCombine, index: u32, w: f32, target_here: f32, m: f32, u: f32) -> ReservoirCombine {
    var r = c;
    r.sum += w;
    r.m += m;
    if u * r.sum < w {
        r.chosen = index;
        r.target_here = target_here;
    }
    return r;
}

// The chosen sample's unbiased contribution weight at the receiver: the sum
// over its target there (0 where it has none).
fn reservoir_weight(c: ReservoirCombine) -> f32 {
    return select(0.0, c.sum / c.target_here, c.target_here > 0.0);
}

// The combine's worth, at most `cap`.
fn reservoir_m(c: ReservoirCombine, cap: f32) -> f32 {
    return min(c.m, cap);
}

// Pair i's share of the weights: the canonical's worth `m_c` split over `k`
// other domains, `m_i` the other's, `total` every domain's worth.
fn reservoir_pair_share(m_c: f32, m_i: f32, k: f32, total: f32) -> f32 {
    return select(0.0, (m_i + m_c / k) / total, total > 0.0 && k > 0.0);
}

// The balance heuristic of a pair at one sample, times the pair's `share`:
// the weight of the side worth `m_self` whose target there is `p_self`,
// against the side worth `m_other` with `p_other` (for the canonical side,
// its worth over k).
fn reservoir_pairwise(m_self: f32, p_self: f32, m_other: f32, p_other: f32, share: f32) -> f32 {
    let mine = m_self * p_self;
    let denominator = mine + m_other * p_other;
    return select(0.0, share * mine / denominator, denominator > 0.0);
}

// How many times its group's mean one reservoir may bring, and the lit texels
// that make a group's mean one to go by.
const RESERVOIR_BOIL_RATIO: f32 = 20.0;
const RESERVOIR_BOIL_LIT: f32 = 8.0;

// The most light a reservoir may bring in a group whose `lit` lit texels
// bring `sum` together: no limit where they are too few to tell.
fn reservoir_boil_limit(sum: f32, lit: f32) -> f32 {
    return select(1e30, RESERVOIR_BOIL_RATIO * sum / max(lit, 1.0), lit >= RESERVOIR_BOIL_LIT);
}
