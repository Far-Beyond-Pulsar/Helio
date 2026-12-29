// A ray stream's rows (`helio_frame_api::rays::stream`,
// `//!use frame_ray_stream`): the rays a consumer writes, the hits the
// kinds' tracers answer with, and the surfaces at those hits. Positions and
// directions are in the frame's space (relative to the frame's origin, as the
// TLAS and the G-buffer are).

// Invocations of a tracer's workgroup: a stream's header holds the dispatch
// for workgroups this size (`RAY_STREAM_GROUP` in Rust).
const RAY_STREAM_GROUP: u32 = 64u;

// Workgroups a dispatch over rows lays along x before it wraps into y
// (`ROW_GROUPS` in Rust): a dispatch's x is at most 65,535 groups, so rows
// past 4,194,240 (a ray a pixel at 4K is 8.3 M) need a second dimension.
// A row of y is a fixed 2,097,152 rows, so a row's index is
// `ray_stream_row`'s and every kernel over a stream's or a light batch's rows
// takes it from there.
const RAY_STREAM_ROW_GROUPS: u32 = 32768u;

// A stream's header: the indirect dispatch that covers its rays
// (`ray_stream_groups` of its count), and how many rays it holds this frame.
struct RayStreamHeader {
    groups: vec3<u32>,
    count: u32,
}

// The dispatch over `count` rows of a kernel of `RAY_STREAM_GROUP`
// invocations a workgroup reading its row by `ray_stream_row`: what a header
// written on the GPU holds (`StreamHeader::of` on the CPU).
fn ray_stream_groups(count: u32) -> vec3<u32> {
    let groups = (count + RAY_STREAM_GROUP - 1u) / RAY_STREAM_GROUP;
    let y = (groups + RAY_STREAM_ROW_GROUPS - 1u) / RAY_STREAM_ROW_GROUPS;
    return vec3<u32>(min(groups, RAY_STREAM_ROW_GROUPS), max(y, 1u), 1u);
}

// The row an invocation of a dispatch of `ray_stream_groups` answers, from its
// `global_invocation_id` (past the count in the last groups: the kernel checks
// the row against the count, as before).
fn ray_stream_row(id: vec3<u32>) -> u32 {
    return id.y * (RAY_STREAM_ROW_GROUPS * RAY_STREAM_GROUP) + id.x;
}

// A ray, 32 bytes: its origin and the most distance it travels (0 or less:
// no ray in this row), its unit direction, and `cone`: the ray's cone, the
// casters it sees and the coordinate space it travels in. A tracer traces
// from the origin itself, from distance 0: the consumer starts a ray off the
// surface it leaves.
//
// The cone (Akenine-Moller et al., "Texture Level of Detail Strategies for
// Real-Time Ray Tracing", Ray Tracing Gems): its footprint is `width`
// across at the origin and grows by `spread` a metre, so a tracer reads
// textures and tests cut-outs at the detail the ray can resolve
// (`scene_ray_footprint`). A camera or probe ray has no width; a ray that
// leaves a hit starts as wide as the ray that found the hit was there.
//
// The space is the authored coordinate space, encoded as a camera's
// (`Camera.view_info.w`): the space's slot plus one, or `SCENE_SPACE_ANY`
// (0) for a ray that sees every space, as an unrestricted camera does. A
// tracer answers only with geometry of that space (`scene_ray_sees_space`).
// A ray serving a view takes the view's (`cameras[0].view_info.w`); a ray
// leaving a hit keeps its parent's, or the hit's content space where a remap
// put the hit in another (`helio_frame_api::lighting::VIEW_REMAP_SPACES`).
//
// `cone`'s bits: 0..11 the spread (a half float's top 11 bits: its 5
// exponent bits and 6 of its mantissa, 0.8% at worst), 11..15 the caster
// mask the ray sees (`RAY_MASK_*`), 15..24 the space, 24..32 the width (0
// for none, else `2^((bits - 160) / 8)` metres: a micrometre to kilometres
// in steps of 9%).
struct SceneRay {
    origin: vec3<f32>,
    t_max: f32,
    dir: vec3<f32>,
    cone: u32,
}

// `SceneRay::space` of a ray that sees every coordinate space.
const SCENE_SPACE_ANY: u32 = 0u;

// `SceneRay::space` of a ray in authored space slot `slot` (0: the world).
fn scene_space_of_slot(slot: u32) -> u32 {
    return slot + 1u;
}

// The coordinate space `ray` travels in (`SCENE_SPACE_ANY`, or a slot plus
// one).
fn scene_ray_space(ray: SceneRay) -> u32 {
    return (ray.cone >> 15u) & 0x1ffu;
}

// `cone` (`scene_ray_cone`) for a ray in coordinate space `space`.
fn scene_cone_in_space(cone: u32, space: u32) -> u32 {
    return (cone & ~(0x1ffu << 15u)) | ((space & 0x1ffu) << 15u);
}

// Whether `ray` sees geometry authored in space slot `slot`
// (`helio_camera_sees_space` for rays).
fn scene_ray_sees_space(ray: SceneRay, slot: u32) -> bool {
    let space = scene_ray_space(ray);
    return space == SCENE_SPACE_ANY || space == slot + 1u;
}

// Casters that never move and casters that may; partial ones, whose triangles
// are mostly air (a far plant's picture on a card: right for what a ray's hit
// sees, coarser than what a pixel's own shadow takes); every surface; and
// everything (the mask holds four bits).
const RAY_MASK_STATIC: u32 = 1u;
const RAY_MASK_MOVABLE: u32 = 2u;
const RAY_MASK_PARTIAL: u32 = 4u;
const RAY_MASK_SURFACES: u32 = 3u;
const RAY_MASK_ALL: u32 = 0xfu;

// The cone of a footprint `width` across at the origin, growing by
// `spread` a metre, seeing the casters of `mask`, in every coordinate space
// (`scene_cone_in_space` puts it in one).
fn scene_ray_cone(width: f32, spread: f32, mask: u32) -> u32 {
    let w = select(0u, u32(clamp(round(log2(max(width, 1e-30)) * 8.0 + 160.0), 1.0, 255.0)), width > 0.0);
    let half = pack2x16float(vec2<f32>(max(spread, 0.0), 0.0)) & 0x7fffu;
    let s = min((half + 8u) >> 4u, 0x7bfu);
    return s | ((mask & 0xfu) << 11u) | (w << 24u);
}

fn scene_ray_spread(ray: SceneRay) -> f32 {
    return unpack2x16float((ray.cone & 0x7ffu) << 4u).x;
}

fn scene_ray_width(ray: SceneRay) -> f32 {
    let w = ray.cone >> 24u;
    return select(0.0, exp2((f32(w) - 160.0) / 8.0), w != 0u);
}

// How wide the ray's footprint is `t` along it.
fn scene_ray_footprint(ray: SceneRay, t: f32) -> f32 {
    return scene_ray_width(ray) + scene_ray_spread(ray) * t;
}

fn scene_ray_mask(ray: SceneRay) -> u32 {
    return (ray.cone >> 11u) & 0xfu;
}

// A hit, one a ray. Of a nearest-hit stream: the distance to the nearest
// surface any tracer found (0: none yet, and in `b` once every tracer traced
// what the way let through: `scene_way_through`); in `a`, the tracer that found it
// (bits 28..32, 1-based), whether the ray met the surface from its inside
// (`SCENE_HIT_INSIDE`) and 27 bits of the tracer's own; `b` and `c` are the
// tracer's own (what it needs to find the surface again: a triangle and its
// barycentrics, a voxel and its face). Of an occlusion stream: `t` above 0
// once nothing gets through (at the nearest blocker distance), below 0 while
// partially occluded (at nearest blocker distance `-t`, so subsequent tracers
// checking `row.t > 0.0` keep tracing), 0 when unoccluded or when no positive
// blocker distance was recorded (`scene_occlusion_distance`). In `b` the share
// of light stopped so far
// (`scene_occlusion_through`, bits 0..30) and whether a far field answered
// it (`SCENE_OCCLUSION_FAR`); `a` and `c` are the consumer's, which the
// tracers keep as they are (`scene_occlusion`). In `c` the light the ray
// asks about (`LightSample::light`; 0 names no light, a light's id holding
// its sampler's number from 1 in bits 28..32), in `a` the surface the ray
// leaves as a nearest hit names it (`scene_hit_origin`: its tracer in bits
// 28..32 and that tracer's payload, read back with `scene_hit_tracer` and
// `scene_hit_payload`; `SCENE_ORIGIN_SURFACE`: a surface the consumer
// cannot name, a pixel's; 0: not said), so one stream's rays can serve many
// lights and many askers and a tracer can tell a ray leaving its own
// surface. A consumer seeds them as it writes the row
// (`scene_occlusion_ask`); a cleared row says neither.
struct SceneHit {
    t: f32,
    a: u32,
    b: u32,
    c: u32,
}

const SCENE_HIT_INSIDE: u32 = 0x08000000u;
const SCENE_HIT_PAYLOAD: u32 = 0x07ffffffu;

// The row of a nearest-hit stream for a hit `t` along its ray, found by
// `tracer`.
fn scene_nearest(tracer: u32, t: f32, inside: bool, payload: u32, b: u32, c: u32) -> SceneHit {
    return SceneHit(t, (tracer << 28u) | select(0u, SCENE_HIT_INSIDE, inside) | (payload & SCENE_HIT_PAYLOAD), b, c);
}

fn scene_hit_tracer(hit: SceneHit) -> u32 {
    return hit.a >> 28u;
}

fn scene_hit_inside(hit: SceneHit) -> bool {
    return (hit.a & SCENE_HIT_INSIDE) != 0u;
}

fn scene_hit_payload(hit: SceneHit) -> u32 {
    return hit.a & SCENE_HIT_PAYLOAD;
}

// The distance a tracer still has to search along a ray whose row holds
// `hit`: up to the nearest hit so far, or the ray's whole length.
fn scene_hit_reach(ray: SceneRay, hit: SceneHit) -> f32 {
    return select(ray.t_max, min(hit.t, ray.t_max), hit.t > 0.0);
}

// The share of light that gets past what is stopped so far, per channel, in
// `word`: how much is stopped, 10 bits a channel (0: everything gets through),
// bits 30 and 31 the row's own.
fn scene_stopped_through(word: u32) -> vec3<f32> {
    let stopped = vec3<f32>(f32(word & 1023u), f32((word >> 10u) & 1023u), f32((word >> 20u) & 1023u)) / 1023.0;
    return 1.0 - stopped;
}

// `word` once something more lets only `through` pass (its bits 30 and 31
// kept).
fn scene_stopped(word: u32, through: vec3<f32>) -> u32 {
    let left = scene_stopped_through(word) * through;
    let stopped = vec3<u32>(clamp(1.0 - left, vec3<f32>(0.0), vec3<f32>(1.0)) * 1023.0 + 0.5);
    return stopped.x | (stopped.y << 10u) | (stopped.z << 20u) | (word & 0xc0000000u);
}

// What an occlusion stream's row lets through so far, per channel (a
// cleared row: everything).
fn scene_occlusion_through(hit: SceneHit) -> vec3<f32> {
    return scene_stopped_through(hit.b);
}

// Nearest positive blocker distance recorded on an occlusion row (0 when
// unoccluded or no positive distance was recorded), for both fully blocked
// (`hit.t > 0`) and partially occluded (`hit.t < 0`) rows.
fn scene_occlusion_distance(hit: SceneHit) -> f32 {
    return abs(hit.t);
}

// Occlusion row `row` once a tracer's geometry let `through` pass of what
// got by so far at blocker distance `distance` (when this tracer blocks any
// channel): what the row let through times `through`, its light and origin
// (`a`, `c`) kept. Fully blocked rows store positive `t` (so tracers early-out
// on `row.t > 0.0`); partially occluded rows store negative `-t` (so tracers
// keep tracing while preserving the nearest blocker distance).
fn scene_occlusion_at(row: SceneHit, through: vec3<f32>, distance: f32) -> SceneHit {
    let word = scene_stopped(row.b, through);
    let blocked = (word & 0x3fffffffu) == 0x3fffffffu;
    let any_stopped = (word & 0x3fffffffu) != 0u;
    let occluding = any(through < vec3<f32>(1.0));
    let d_clamped = max(distance, 1e-6);
    let prev_t = abs(row.t);
    let cur_t = select(
        prev_t,
        select(min(prev_t, d_clamped), d_clamped, prev_t <= 0.0),
        occluding && distance > 0.0,
    );
    let out_t = select(
        select(0.0, -cur_t, any_stopped && cur_t > 0.0),
        max(cur_t, 1e-6),
        blocked,
    );
    return SceneHit(out_t, row.a, word, row.c);
}

// Occlusion row `row` once a tracer's geometry let `through` pass of what
// got by so far: what the row let through times `through`, its light and
// origin (`a`, `c`) kept. Every tracer writes its answer with this.
fn scene_occlusion(row: SceneHit, through: vec3<f32>) -> SceneHit {
    return scene_occlusion_at(row, through, 1.0);
}

// `SceneHit::b`'s bit 30 of an occlusion row: a far field has answered the
// ray. A tracer whose far part is one shared answer for all its geometry
// (a depth map of the occluders past a walked band, as the voxel terrain's
// sun pages are for every volume) multiplies it in once a ray, however many
// of its volumes or instances the ray crosses: the first to answer sets the
// bit (`scene_occlusion_far`), the others see it
// (`scene_occlusion_far_answered`). `scene_occlusion` keeps it.
const SCENE_OCCLUSION_FAR: u32 = 0x40000000u;

fn scene_occlusion_far_answered(row: SceneHit) -> bool {
    return (row.b & SCENE_OCCLUSION_FAR) != 0u;
}

// Occlusion row `row` once a far field let `through` pass at conservative
// blocker distance `distance` (0 or less when unoccluded), marked answered.
fn scene_occlusion_far_at(row: SceneHit, through: vec3<f32>, distance: f32) -> SceneHit {
    var out = scene_occlusion_at(row, through, distance);
    out.b |= SCENE_OCCLUSION_FAR;
    return out;
}

// Occlusion row `row` once a far field let `through` pass, marked answered.
fn scene_occlusion_far(row: SceneHit, through: vec3<f32>) -> SceneHit {
    return scene_occlusion_far_at(row, through, 1.0);
}

// The origin word of the surface at nearest hit `hit` (its tracer and
// payload, without `SCENE_HIT_INSIDE`): what an occlusion ray leaving that
// surface carries in `a` (`scene_occlusion_ask`).
fn scene_hit_origin(hit: SceneHit) -> u32 {
    return hit.a & ~SCENE_HIT_INSIDE;
}

// An occlusion row before the tracers run: nothing stopped yet, asking about
// light `light` (`LightSample::light`, 0: none) for a ray leaving surface
// `origin` (`scene_hit_origin`, 0: none).
fn scene_occlusion_ask(light: u32, origin: u32) -> SceneHit {
    return SceneHit(0.0, origin & ~SCENE_HIT_INSIDE, 0u, light);
}

// The occlusion row of a ray that is not there (`SceneRay::t_max` 0), which no
// tracer touches: nothing gets through, so its reader need not read the ray
// again to know.
fn scene_occlusion_no_ray() -> SceneHit {
    return SceneHit(0.0, 0u, scene_stopped(0u, vec3<f32>(0.0)), 0u);
}

// The light occlusion row `row` asks about (0: none said).
fn scene_occlusion_light(row: SceneHit) -> u32 {
    return row.c;
}

// The origin word (`scene_occlusion_ask`) of a ray leaving a surface its
// consumer cannot name by a tracer: a G-buffer pixel's (the G-buffer holds a
// kind tag, never the tracer that drew it). Tracer 0 (no tracer is 0) and
// payload 1, so no tracer takes it for one of its own hits' words; 0 says no
// surface (a radiance cache cell's point, a probe).
//
// A ray that names its surface (this word, or a hit's `scene_hit_origin`)
// is started `scene_surface_offset(p, 0.0)` off it along the surface's
// normal, however wide it is; so its origin lies offset x |n . a| from a face
// of normal a, plus the point's own error, which the offset's ulp term
// already bounds. A tracer takes an origin within twice
// `scene_surface_offset(p, w)` of its own surface as on it, `w` the ray's
// width: it may hold the surface as coarsely as the ray is wide. What a tracer may then do: a surface it lights
// by a normal other than its geometry's (a filtered normal: a slope standing
// for steps) has that geometry's shadowing of itself in its normal, so the
// tracer answers the ray for everything except that geometry (it passes the
// steps the normal stands for), judging the normal at the footprint the ray
// carries, the one the surface was shaded at. A ray that names no surface
// is answered against all geometry.
const SCENE_ORIGIN_SURFACE: u32 = 1u;

// How far off its surface, at frame point `p`, a ray's origin is: 2 mm and a
// few ulps of f32 at the point, where a ray starts (`width` 0, whatever its
// own width: a start further off is another point, nearer to what lights the
// surface and past what shades it there; bounced rays a few metres wide
// started centimetres off, and Bistro's bar was 4% too bright). A tracer that
// asks whether the origin is on its own surface gives it the ray's width: a
// hundredth of it more (it resolves geometry about as fine as the footprint;
// a terrain then a level of cells about that wide).
fn scene_surface_offset(p: vec3<f32>, width: f32) -> f32 {
    return 0.002 + 4e-6 * max(abs(p.x), max(abs(p.y), abs(p.z))) + 0.01 * width;
}

// The surface at a nearest hit is a `SceneSurface` row
// (`//!use frame_ray_surface`, with `//!use frame_surface`).

// A unit vector in 32 bits (octahedral, 16 bits an axis).
fn scene_pack_unit(n: vec3<f32>) -> u32 {
    var p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-20);
    if n.z < 0.0 {
        p = (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    }
    let q = vec2<u32>(clamp(p * 0.5 + 0.5, vec2<f32>(0.0), vec2<f32>(1.0)) * 65535.0 + 0.5);
    return q.x | (q.y << 16u);
}

fn scene_unpack_unit(p: u32) -> vec3<f32> {
    let e = vec2<f32>(f32(p & 0xffffu), f32(p >> 16u)) / 65535.0 * 2.0 - 1.0;
    var n = vec3<f32>(e, 1.0 - abs(e.x) - abs(e.y));
    let fold = max(-n.z, 0.0);
    n.x += select(fold, -fold, n.x >= 0.0);
    n.y += select(fold, -fold, n.y >= 0.0);
    return normalize(n);
}

// Linear radiance in 32 bits (RGB9E5: 9 bits a channel, a shared 5-bit
// exponent), up to 65408.
fn scene_pack_radiance(c: vec3<f32>) -> u32 {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(65408.0));
    let most = max(v.r, max(v.g, v.b));
    var e = clamp(floor(log2(max(most, 1e-10))) + 1.0, -15.0, 16.0);
    // The largest channel rounding up to 512 takes the next exponent.
    if floor(most * exp2(9.0 - e) + 0.5) >= 512.0 {
        e += 1.0;
    }
    let q = vec3<u32>(floor(v * exp2(9.0 - e) + 0.5));
    return q.r | (q.g << 9u) | (q.b << 18u) | (u32(e + 15.0) << 27u);
}

fn scene_unpack_radiance(p: u32) -> vec3<f32> {
    let scale = exp2(f32(p >> 27u) - 24.0);
    return vec3<f32>(f32(p & 511u), f32((p >> 9u) & 511u), f32((p >> 18u) & 511u)) * scale;
}
