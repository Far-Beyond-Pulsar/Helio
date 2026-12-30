// Direct light at a point (`helio_frame_api::rays::light_samples`,
// `//!use frame_light_samples`, with `//!use frame_ray_stream` for its
// packings and `//!use frame_hash` for its choices): a consumer writes a
// batch of points (`LightQuery`), the frame's light tree chooses one light
// record a point over every kind's lights with a probability it can state
// (`//!use frame_light_tree`), and the kind that published the record
// evaluates it (`LightSample`: a point on the light, its radiance over the
// whole choice's probability). The consumer turns a sample into an
// occlusion ray toward the light and weights it by its own BSDF.
//
// The estimate of the direct light a point gets from every light:
//   bsdf(wo, light_sample_dir(s)) * cos(n, dir) * light_sample_radiance(s) * visibility
// where visibility is what its occlusion ray toward the light lets through
// (`light_sample_distance(s)` long). For multiple importance sampling
// against the consumer's own BSDF sample, `light_sample_pdf(s)` is the
// solid-angle density of the direction (the tree's choice included); 0 marks
// a delta light (a point, a spot, a directional light without a disc), which
// a BSDF sample cannot hit: the light sample's weight is then 1.
//
// A sample names its point on the light in the light's own coordinates
// (`point`, the sampler's encoding: the same whatever receiver asks, and it
// follows the light as it moves). A consumer that keeps a sample (a
// reservoir) asks for that point again at another receiver with an "at"
// query (`light_query_at`): no choice is drawn; the sampler that owns the
// light evaluates it at the point and answers in the light's own measure
// (`LightSample`, below).

// A point asking for direct light, in the frame's space. `width`: the
// footprint the point stands for (`scene_ray_footprint` of the ray that
// found it), the size of light a sampler may resolve it at. `normal`: the
// side it is lit from (`scene_pack_unit`; the tree gives no light wholly
// behind it unless the query is `LIGHT_QUERY_ANY_SIDE`: a point in a medium,
// a thin two-sided leaf). `random`: two uniform numbers for where on a light
// (16 bits each, low first); `pick`: a uniform number for the choices among
// lights (`light_query_uniform`). `space`: bits 0..16 the coordinate space
// the point is in (`SceneRay::space`'s encoding: only lights that space sees
// are chosen, `light_query_space`), bits 16..24 what is known of the light
// that arrives there (`light_query_known`), bit 31 `LIGHT_QUERY_ANY_SIDE`, bit 30
// `LIGHT_QUERY_AT`: an "at" query, whose `pick` is the light id asked about
// and `random` its point (`light_query_at`), bit 27 `LIGHT_QUERY_BOUNCED`. 32 bytes.
struct LightQuery {
    position: vec3<f32>,
    width: f32,
    normal: u32,
    random: u32,
    pick: u32,
    space: u32,
}

// `LightQuery::space` bit: the point is lit from every side.
const LIGHT_QUERY_ANY_SIDE: u32 = 0x80000000u;
// `LightQuery::space` bit: an "at" query (`light_query_at`).
const LIGHT_QUERY_AT: u32 = 0x40000000u;
// `LightQuery::space` bit: skip infinite records flagged `LIGHT_RECORD_DIRECT_INFINITE`.
const LIGHT_QUERY_NO_DIRECT_INFINITE: u32 = 0x20000000u;
// `LightQuery::space` bit: a light that may move gives the point nothing (a
// bake's question: `light_query_takes`).
const LIGHT_QUERY_FIXED_LIGHTS: u32 = 0x10000000u;
// `LightQuery::space` bit: a point whose light goes on to others
// (`light_query_bounced`).
const LIGHT_QUERY_BOUNCED: u32 = 0x08000000u;

// `LightQuery::space` bits 16..21 and 21..24: `light_query_known`'s light (its
// exponent from LIGHT_KNOWN_LEAST) and samples (1 none, 2 one, 3 three, 4 seven or
// more; 0: not said).
const LIGHT_QUERY_KNOWN: u32 = 0x00ff0000u;
const LIGHT_KNOWN_LEAST: i32 = -14;

// Query `q`, whose asker knows that `irradiance` (a luminance) of the lights'
// light arrives round the point, the mean of `samples` samples of it (a
// radiance cache cell's direct light; 0: nothing yet). The tree cannot see that a
// roof keeps the sun out of a room: by what the lights would bring it unhindered
// it chooses the sun nearly always, for nothing, and a lamp of the room so seldom
// that it counts a thousand times over when it does.
fn light_query_known(q: LightQuery, irradiance: f32, samples: u32) -> LightQuery {
    let light = u32(clamp(i32(ceil(log2(max(irradiance, 1e-9)))) - LIGHT_KNOWN_LEAST, 0, 31));
    var known = q;
    known.space |= (light << 16u) | ((min(firstLeadingBit(samples + 1u), 3u) + 1u) << 21u);
    return known;
}

// How much of the irradiance `unhindered`, what an infinite light brings a point
// nothing keeps it from, query `q` holds to arrive, `finite` what the finite
// lights would bring unhindered: no more than what is known to arrive from all
// lights; but as much as the finite lights' while nothing is known, and an eighth
// of it always, so a sun that comes in is found. (Infinite lights alone: they
// shine on all a cell covers alike, where a lamp close by lights one end of it
// many times brighter than the mean.)
fn light_query_holds(q: LightQuery, unhindered: f32, finite: f32) -> f32 {
    let samples = (q.space >> 21u) & 7u;
    if samples == 0u || finite <= 0.0 { return unhindered; }
    let known = select(exp2(f32(i32((q.space >> 16u) & 31u) + LIGHT_KNOWN_LEAST)), 0.0, samples == 1u);
    return min(unhindered, max(known, finite * exp2(1.0 - f32(samples))));
}

// Whether query `q` takes light from a light that may move (`movable`) or not.
fn light_query_takes(q: LightQuery, movable: bool) -> bool {
    return !movable || (q.space & LIGHT_QUERY_FIXED_LIGHTS) == 0u;
}

// Query `q` of a point that passes the light it gets on to other surfaces (a hit
// of global illumination's rays, a radiance cache's cell): a light may be authored
// to bounce more or less than it lights.
fn light_query_bounced(q: LightQuery) -> LightQuery {
    var bounced = q;
    bounced.space |= LIGHT_QUERY_BOUNCED;
    return bounced;
}

fn light_query_is_bounced(q: LightQuery) -> bool {
    return (q.space & LIGHT_QUERY_BOUNCED) != 0u;
}

// The query's coordinate space (`SceneRay::space`'s encoding).
fn light_query_space(q: LightQuery) -> u32 {
    return q.space & 0xffffu;
}

// Whether a light authored in space slot `slot` lights query `q`'s point.
fn light_query_sees_space(q: LightQuery, slot: u32) -> bool {
    let space = light_query_space(q);
    return space == SCENE_SPACE_ANY || space == slot + 1u;
}

// Whether a light toward unit `dir` is on a side query `q` is lit from.
fn light_query_faces(q: LightQuery, dir: vec3<f32>) -> bool {
    return (q.space & LIGHT_QUERY_ANY_SIDE) != 0u || dot(scene_unpack_unit(q.normal), dir) > 0.0;
}

// One light sample at a point: the incident radiance over the probability of
// the whole choice (the tree's choice of the light times the density of the
// point on it: what the estimate above multiplies, `light_sample_radiance`),
// how far the light is (`distance`; a directional light:
// `LIGHT_SAMPLE_FAR`), toward it (`dir`, `scene_pack_unit`), the solid-angle
// density of `dir` with the tree's choice (`pdf`; 0: a delta light), the
// point on the light in the light's own coordinates (`point`: the sampler's
// encoding, opaque to consumers, which an "at" query names again) and the
// light (`light`: the sampler's number from 1 in bits 28..32, its own stable
// id of the light below; 0: no sample). A cleared row (zeros) holds no
// sample. 32 bytes.
//
// An "at" query's answer is the same row with `radiance` in the light's own
// measure: the incident radiance a unit of that measure at `point` sends the
// receiver, no probability divided out (a surface's area: `L cos_l / d^2`; a
// directional light's disc, a solid angle: `L`; a delta light, a point: its
// incidence). Its `pdf` is 0: what the frame's draw would have given that point
// costs a walk up every tree over the light, and is a question of its own
// (`light_evaluate_density`, `LightPdfQuery`). A resampling weight `target / density` is the same
// number in either measure, so a reservoir resamples fresh candidates from
// the draw's answers and takes its weight `W` into the light's measure from
// the kept candidate's "at" answer (its target there). The light gone, or
// sending nothing to this receiver: a cleared row.
struct LightSample {
    radiance: vec3<f32>,
    distance: f32,
    dir: u32,
    pdf: f32,
    point: u32,
    light: u32,
}

// How far a directional light is.
const LIGHT_SAMPLE_FAR: f32 = 1e30;

fn light_luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Uniform number `k` in [0, 1) from a 32-bit pick seed (`k`: 0 the first,
// then the tree's levels from 16).
fn light_pick_uniform(pick: u32, k: u32) -> f32 {
    let bits = select(pick, frame_hash(pick ^ (k * 0x9e3779b9u)), k != 0u);
    return f32(bits >> 8u) / 16777216.0;
}

// Uniform number `k` of query `q` in [0, 1) for a choice (`k`: 0 the first,
// then the tree's levels from 16), from its `pick`.
fn light_query_uniform(q: LightQuery, k: u32) -> f32 {
    return light_pick_uniform(q.pick, k);
}

// The query's two uniform numbers for where on a light.
fn light_query_position_uniforms(q: LightQuery) -> vec2<f32> {
    return (vec2<f32>(f32(q.random & 0xffffu), f32(q.random >> 16u)) + 0.5) / 65536.0;
}

// A query for the point `position` (frame space) of footprint `width`, lit
// from the side of `normal` (`any_side`: from every side), with uniform
// numbers `random` and `pick`, in coordinate space `space`.
fn light_query_point(position: vec3<f32>, width: f32, normal: vec3<f32>, any_side: bool, random: vec2<f32>, pick: u32, space: u32) -> LightQuery {
    let r = vec2<u32>(clamp(random, vec2<f32>(0.0), vec2<f32>(1.0)) * 65535.0 + 0.5);
    return LightQuery(position, width, scene_pack_unit(normal), r.x | (r.y << 16u), pick, (space & 0xffffu) | select(0u, LIGHT_QUERY_ANY_SIDE, any_side));
}

// Whether `q` is an "at" query.
fn light_query_is_at(q: LightQuery) -> bool {
    return (q.space & LIGHT_QUERY_AT) != 0u;
}

// The "at" query for light `light` (a light id) at its point `point` (a
// sample's `point`), from the frame point `position` of footprint `width`,
// lit from the side of `normal` (`any_side`: from every side), in coordinate
// space `space`.
fn light_query_at(position: vec3<f32>, width: f32, normal: vec3<f32>, any_side: bool, light: u32, point: u32, space: u32) -> LightQuery {
    return LightQuery(position, width, scene_pack_unit(normal), point, light, (space & 0xffffu) | LIGHT_QUERY_AT | select(0u, LIGHT_QUERY_ANY_SIDE, any_side));
}

// The light an "at" query asks about.
fn light_query_at_light(q: LightQuery) -> u32 {
    return q.pick;
}

// The point an "at" query asks about (the light's own coordinates).
fn light_query_at_point(q: LightQuery) -> u32 {
    return q.random;
}

// The sampler's number a light id names (0: none).
fn light_id_sampler(light: u32) -> u32 {
    return light >> 28u;
}

// The sampler's own stable id of the light a light id names.
fn light_id_local(light: u32) -> u32 {
    return light & 0x0fffffffu;
}

// A light id: sampler `sampler`'s (from 1) light `local`.
fn light_id(sampler: u32, local: u32) -> u32 {
    return (sampler << 28u) | (local & 0x0fffffffu);
}

// A sampler's answer to a drawing query, whose chosen light `light` the tree
// chose with probability `chosen`: the point on it drawn with the query's
// position numbers (`point`, in the light's own coordinates), toward unit
// `dir`, `distance` away, the radiance it sends to the query's point over
// that point's solid-angle density `density` (0: a delta light). No light
// (black, or nothing chosen): a cleared row.
fn light_sample_of(light: u32, chosen: f32, radiance: vec3<f32>, dir: vec3<f32>, distance: f32, density: f32, point: u32) -> LightSample {
    if !(chosen > 0.0) || !any(radiance > vec3<f32>(0.0)) {
        return LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
    }
    return LightSample(radiance / chosen, distance, scene_pack_unit(dir), density * chosen, point, light);
}

// A sampler's answer to "at" query `q`: the radiance a unit of the light's own
// measure at the asked point sends the query's point (`radiance`; see
// `LightSample`), toward unit `dir`, `distance` away. Black: a cleared row.
fn light_sample_at(q: LightQuery, radiance: vec3<f32>, dir: vec3<f32>, distance: f32) -> LightSample {
    if !any(radiance > vec3<f32>(0.0)) {
        return LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
    }
    return LightSample(radiance, distance, scene_pack_unit(dir), 0.0, light_query_at_point(q), light_query_at_light(q));
}

// The point on the light a sample names (for an "at" query).
fn light_sample_point(s: LightSample) -> u32 {
    return s.point;
}

// Whether the row holds a sample.
fn light_sample_found(s: LightSample) -> bool {
    return s.light != 0u;
}

// The light a sample is of (`light_id_sampler`, `light_id_local`).
fn light_sample_light(s: LightSample) -> u32 {
    return s.light;
}

fn light_sample_dir(s: LightSample) -> vec3<f32> {
    return scene_unpack_unit(s.dir);
}

fn light_sample_distance(s: LightSample) -> f32 {
    return s.distance;
}

// 3e-5 / sin(3.5 degrees).
const LIGHT_RAY_SHORT: f32 = 5e-4;

// The occlusion ray toward a light's point that lies `distance` from the surface
// point `x` along unit `dir` (a sample's or a draw's): off the surface by a
// ray's offset on the side of unit `side`, `far` long toward a light without a
// place. It aims at the point itself from where it starts: kept
// parallel to `dir` it would end the offset's length beside the point, which
// for an emitting surface seen at a slant is behind that surface (over 1 / cos
// of the offset along the ray), and every light would shadow itself where its
// cosine is under a half. It stops short of the point, so that the light's own
// surface is not in the way: by twice what positions there are known to (the
// offset of a ray without width), and by what the rounding of a
// row's direction (`scene_pack_unit`, 3e-5 of the distance at most) comes to
// along the ray at a surface seen 3.5 degrees from its plane. How wide the ray
// is (`cone`) has no say at either end: that is the patch it leaves, and a
// light's shade or fitting stands a few centimetres from it whoever asks.
fn light_occlusion_ray(x: vec3<f32>, side: vec3<f32>, dir: vec3<f32>, distance: f32, far: f32, cone: u32) -> SceneRay {
    let off = scene_surface_offset(x, 0.0);
    let origin = x + side * off;
    if distance >= LIGHT_SAMPLE_FAR { return SceneRay(origin, far, dir, cone); }
    let toward = dir * distance - side * off;
    let reach = length(toward);
    let short_of = 2.0 * scene_surface_offset(x + dir * distance, 0.0) + LIGHT_RAY_SHORT * distance;
    return SceneRay(origin, max(reach - short_of, 1e-4), toward / max(reach, 1e-30), cone);
}

// The incident radiance over the probability of the whole choice: what the
// estimate above multiplies.
fn light_sample_radiance(s: LightSample) -> vec3<f32> {
    return s.radiance;
}

// The solid-angle density of the sample's direction, the tree's choice
// included (for multiple importance sampling); 0 for a delta light and in an
// "at" query's answer.
fn light_sample_pdf(s: LightSample) -> f32 {
    return s.pdf;
}

// One light evaluated at a point (`light_evaluate_draw`,
// `light_evaluate_at` in `//!use frame_light_evaluate`): a sampler's own
// answer before the frame's choice probability `chosen` enters.
//
// - `draw`: `radiance` is incident radiance over the point's `density`
//   on the light, `density` is the point's solid-angle density on the
//   light (0: delta).
// - `at`: `radiance` is in the light's own measure (no density divided
//   out), `density` is 0: ask `light_evaluate_density`.
struct LightDraw {
    radiance: vec3<f32>,
    distance: f32,
    dir: vec3<f32>,
    density: f32,
    point: u32,
    // Nothing between shadows this light (its author turned shadows off): the
    // consumer's visibility is one, and it traces no ray for it.
    unshadowed: bool,
}

fn light_draw_none() -> LightDraw {
    return LightDraw(vec3<f32>(0.0), 0.0, vec3<f32>(0.0), 0.0, 0u, false);
}

// The part of a light its sampler chose for many receivers at once
// (`light_evaluate_part`; a mesh's triangle) and the probability of the
// choice (0: none of it reaches them). A light of one part is part 0.
struct LightPart {
    part: u32,
    probability: f32,
}

// A density question (`LightPdfQuery`): the point a ray left (frame space,
// its footprint, the side it is lit from, its space as in `LightQuery`: the
// query the point's light sample was asked with) and the row of the batch's
// stream (`LightPdfBatch::stream`) whose nearest hit the ray met. The
// sampler owning the hit's tracer answers the solid-angle density the
// point's light technique would have drawn the ray's direction with (the
// tree's probability times the point's density on the light); none: 0.
// 32 bytes.
struct LightPdfQuery {
    position: vec3<f32>,
    width: f32,
    normal: u32,
    space: u32,
    row: u32,
    _pad: u32,
}

// The light query a density question asks about (no numbers drawn).
fn light_pdf_query_point(p: LightPdfQuery) -> LightQuery {
    return LightQuery(p.position, p.width, p.normal, 0u, 0u, p.space);
}

// The density question for the point `q` was asked at, about stream row
// `row`.
fn light_pdf_query_of(q: LightQuery, row: u32) -> LightPdfQuery {
    return LightPdfQuery(q.position, q.width, q.normal, q.space, row, 0u);
}

// Whether a ray of the consumer's stream can meet the light of sample `s`:
// `met`, the samplers whose lights it can meet (`light_samples::pdf`'s
// answer, a bit a sampler number).
fn light_sample_met(s: LightSample, met: u32) -> bool {
    return ((met >> light_id_sampler(s.light)) & 1u) != 0u;
}

// Multiple importance sampling between a technique of density `a` and one of
// density `b` at the same direction (Veach 1997), the weight of `a`'s
// sample: the balance heuristic and the power heuristic (exponent 2). `a`
// with no density (a delta light's sample, which no other technique can
// produce): 1. Each pair of a sample's weights sums to 1.
fn light_mis_balance(a: f32, b: f32) -> f32 {
    if !(a > 0.0) { return 1.0; }
    return a / (a + max(b, 0.0));
}

fn light_mis_power(a: f32, b: f32) -> f32 {
    if !(a > 0.0) { return 1.0; }
    let b2 = max(b, 0.0) * max(b, 0.0);
    return a * a / (a * a + b2);
}
