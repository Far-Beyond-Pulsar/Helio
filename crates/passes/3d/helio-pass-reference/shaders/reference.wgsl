//!use frame_ray_stream
//!use frame_ray_surface
//!use frame_ray_medium
//!use frame_surface
//!use frame_bsdf
//!use frame_hash
//!use frame_light_samples
//!use frame_sky
//!use sky_radiance
// The reference path tracer (`helio_pass_reference`): a wavefront path
// tracer over the frame's ray streams and light samples, knowing no kind.
// A frame traces one path for each pixel of a window of the image (the
// paths budget), stage by stage: camera rays from the eye (one run), then
// at every depth the nearest hits and their surfaces (the kinds' tracers),
// the hit's emission (or the sky on a miss), one light sample (the frame's
// light samplers) with its shadow ray, and the BSDF's sample for the next
// ray, live paths compacted into the next stage's stream. A light a sampler
// samples and a BSDF ray can meet (an emitter, a shaped light, a sun's
// disc) is counted by both techniques, each weighted by the power
// heuristic: the light sample against the BSDF's density of its direction,
// the emission a BSDF ray met against the light technique's density at the
// point it left (`light_samples::pdf`, asked by `reference_ask`). No cache,
// no denoiser, no clamp: each pixel's paths are summed in 32-bit floats over
// frames.

// The frame (`GpuFrame` in Rust, 176 bytes) and the stage's four words after
// it (192 bytes): one uniform a depth, so both take one of the buffer slots
// (Metal gives a stage 29).
struct ReferenceFrame {
    // Clip to frame space, without the camera's jitter.
    clip_to_frame: mat4x4<f32>,
    // The eye (frame space); w: a pixel's cone spread a metre out.
    eye: vec4<f32>,
    // The image's width, height and pixels; the first pixel of this frame's
    // window.
    size: vec4<u32>,
    // Paths this frame; the frame's seed; the rays' coordinate space
    // (`SceneRay::space`); the last depth (stages - 1).
    info: vec4<u32>,
    // Without an atmosphere: the sky's radiance above the horizon (rgb) and
    // below it. w: the depth Russian roulette starts at (sky.w); the tracers
    // that are media, bit `n` for tracer `n` (ground.w).
    sky: vec4<f32>,
    ground: vec4<f32>,
    // Where the starts' origin is in the frame (xyz). w: 1 where paths leave a
    // host's starts, 0 where they leave the eye.
    start: vec4<f32>,
    // x: the casters the paths meet (`RAY_MASK_*`); y: bits every light query
    // carries (`LIGHT_QUERY_FIXED_LIGHTS`).
    casters: vec4<u32>,
    // x: this stage's depth; y: the samplers whose lights the stage's rays can
    // meet (`light_samples::pdf`'s answer, a bit a sampler); z: those the next
    // stage's rays can meet (the BSDF rays this stage sends); w: technique bits
    // (bit 0: no light samples, bit 1: no BSDF light hits).
    stage: vec4<u32>,
}

// A point paths leave in place of the eye (`PathStart` in Rust, 32 bytes).
// `position`: against the starts' origin. `cone`: below 0, a diffuse surface's
// point, its paths about `dir`, its normal, by the cosine (their mean is the
// irradiance over pi); else the tangent of the half-angle about `dir` its paths
// spread over (their mean is the radiance from there).
struct PathStart {
    position: vec3<f32>,
    cone: f32,
    dir: vec3<f32>,
    _pad: f32,
}

// A path (48 bytes): what reaches the eye from here on is multiplied by
// `throughput`; `radiance` what reached it so far; `diffuse` the part that
// came by a first bounce off a diffuse lobe, less the light of a sampler's
// lights that bounce met (direct light): each later contribution times
// the diffuse lobe's share of the BSDF in the first bounce's direction
// (`REFERENCE_DIFFUSE_FIRST` set, the share in `flags`' upper bits, 10 bits
// a channel: `first_share`), so its mean is the first bounce's diffuse
// lobe's integral whichever lobe drew the direction (a draw's lobe would
// count a rough specular lobe's share as diffuse where the diffuse lobe's
// density covers it);
// `pdf` the density of its last BSDF sample.
struct Path {
    throughput: vec3<f32>,
    pixel: u32,
    radiance: vec3<f32>,
    flags: u32,
    diffuse: vec3<f32>,
    pdf: f32,
    // The path's own ray cone (`scene_ray_cone`'s encoding): the footprint
    // its hits stand for, the light query's footprint (`cone_ray`). Its
    // rays are sent with no width (`exact_cone`), so a ray leaving a hit
    // starts the contract's offset of no width off it
    // (`scene_surface_offset(at, 0.0)`), not one of the footprint: a ray
    // started a share of a wide cone off its point (6 to 15 cm after a
    // diffuse bounce) measures another point than the light sample taken at
    // it.
    cone: u32,
}

// A light query's path: the throughput at its hit, the stream row of the
// hit and the path's cone there (32 bytes: scalar padding, a `vec3` would
// align to 16 and make it 48).
struct Owner {
    throughput: vec3<f32>,
    path: u32,
    row: u32,
    cone: u32,
    _pad1: u32,
    _pad2: u32,
}

const REFERENCE_DIFFUSE_FIRST: u32 = 1u;
// The least alpha of a lobe past a wide one, and the spread that is wide
// (`settled`).
const REFERENCE_SETTLED: f32 = 0.3;
const REFERENCE_WIDE: f32 = 1.0;
// The path's first ray met the inside of something solid (a start within it).
const REFERENCE_FROM_INSIDE: u32 = 0x80000000u;
// How far a ray goes: past the far side of an Earth-sized planet.
const REFERENCE_REACH: f32 = 1e9;

@group(0) @binding(0) var<uniform> frame: ReferenceFrame;
@group(0) @binding(1) var<storage, read_write> paths: array<Path>;
@group(0) @binding(2) var<storage, read_write> cur_header: array<atomic<u32>, 4>;
@group(0) @binding(3) var<storage, read_write> cur_rays: array<SceneRay>;
@group(0) @binding(4) var<storage, read_write> cur_hits: array<SceneHit>;
@group(0) @binding(5) var<storage, read> cur_surfaces: array<SceneSurface>;
// A host's starts, for `reference_start` alone: it runs before there are
// surfaces, so it takes their slot (Metal has none left).
@group(0) @binding(5) var<storage, read> starts: array<PathStart>;
// Each stream row's path, for the current stream and the next: two halves of
// `frame.info.x` rows, taking turns by depth (`rows_at`).
@group(0) @binding(6) var<storage, read_write> rows: array<u32>;
@group(0) @binding(7) var<storage, read_write> next_header: array<atomic<u32>, 4>;
@group(0) @binding(8) var<storage, read_write> next_rays: array<SceneRay>;
@group(0) @binding(9) var<storage, read_write> next_hits: array<SceneHit>;
@group(0) @binding(11) var<storage, read_write> batch_header: array<atomic<u32>, 4>;
@group(0) @binding(12) var<storage, read_write> queries: array<LightQuery>;
@group(0) @binding(13) var<storage, read> samples: array<LightSample>;
@group(0) @binding(14) var<storage, read_write> owners: array<Owner>;
@group(0) @binding(15) var<storage, read_write> shadow_header: array<atomic<u32>, 4>;
@group(0) @binding(16) var<storage, read_write> shadow_rays: array<SceneRay>;
@group(0) @binding(17) var<storage, read_write> shadow_hits: array<SceneHit>;
// A shadow ray's light (rgb, as bits) and its path: the path is not
// stored as a float's bits, which a denormal flush would zero.
@group(0) @binding(18) var<storage, read_write> pending: array<vec4<u32>>;
@group(0) @binding(19) var<storage, read_write> image: array<vec4<f32>>;
@group(0) @binding(20) var<storage, read_write> image_diffuse: array<vec4<f32>>;
@group(0) @binding(21) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(22) var sky_radiance: texture_3d<f32>;
@group(0) @binding(23) var<storage, read_write> stats: array<atomic<u32>>;
@group(0) @binding(25) var sky_radiance_sampler: sampler;
// Each path's last light query (where its last BSDF ray left), the density
// questions about the current stage's hits, and their answers (`radiances.w > 0`
// where a light sampler supplies the hit light's linear `f32` radiance).
@group(0) @binding(26) var<storage, read_write> prev: array<LightPdfQuery>;
@group(0) @binding(27) var<storage, read_write> pdf_header: array<atomic<u32>, 4>;
@group(0) @binding(28) var<storage, read_write> pdf_queries: array<LightPdfQuery>;
@group(0) @binding(29) var<storage, read> densities: array<f32>;
@group(0) @binding(30) var<storage, read> radiances: array<vec4<f32>>;
@group(0) @binding(31) var<storage, read_write> cur_origins: array<u32>;
@group(0) @binding(32) var<storage, read_write> next_origins: array<u32>;

override REFERENCE_STAT: u32 = 0u;

// A workgroup's rows of a compacted stream, taken with one global atomic:
// its lanes count into these, one lane reserves the block.
var<workgroup> w_count: array<atomic<u32>, 2>;
var<workgroup> w_base: array<u32, 2>;

// Where `rows` holds row `r` of the stream `ahead` stages from this one (0:
// the current, 1: the next).
fn rows_at(ahead: u32, r: u32) -> u32 {
    return ((frame.stage.x + ahead) & 1u) * frame.info.x + r;
}

// Uniform number `dim` of pixel `pixel`'s path this frame at depth `depth`,
// in [0, 1): white noise from the frame's hash (an unbiased reference must
// not lean on a mask's correlation).
fn random(pixel: u32, depth: u32, dim: u32) -> f32 {
    return frame_unit(frame_hash(frame_hash(frame_hash(pixel) ^ frame.info.y) ^ (depth * 16u + dim)));
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Which side of a hit's surface the unit direction `wi` lies on, against
// `dot(face, wo)` for the side the path came from: the face's own, so that a
// normal bent off a wall (a normal map, a bevel) brings no light through it.
// A filtered normal (`scene_surface_filtered`) is the slope the face stands
// for among finer geometry, whose shade of itself it holds already
// (`docs/architecture/rendering.md`, part 6, "The steps' shadowing"): the
// slope's side is asked for, and the face, turned from the sun or not, is lit
// as the slope. The ray along `wi` still leaves on the side the path came
// from, names the surface, and passes only that geometry. `s`: the surface
// as seen from `wo` (`bsdf_facing`).
fn surface_side(row: SceneSurface, s: SurfaceData, face: vec3<f32>, wo: vec3<f32>, wi: vec3<f32>) -> f32 {
    if scene_surface_is_filtered(row) { return sign(dot(face, wo)) * dot(s.normal, wi); }
    return dot(face, wi);
}

// The cone a reference ray is sent with, in coordinate space `space`: no
// width and no spread, so every tracer answers with its exact geometry (a
// tracer may meet coarser geometry where a ray's footprint covers it, as the
// voxel terrain's walk does) and its surface's finest detail; the path keeps
// its own cone (`Path::cone`) for what it needs a footprint for.
fn exact_cone(space: u32) -> u32 {
    return scene_cone_in_space(scene_ray_cone(0.0, 0.0, frame.casters.x | RAY_MASK_LIGHTS), space);
}

// Surfaces a path left before the one its ray of depth `depth` meets: a
// start is a surface the camera would have met.
fn surfaces_left(depth: u32) -> u32 {
    return depth + u32(frame.start.w);
}

// What `path`'s light query at depth `depth` carries. Past the surface a host
// starts at (a cube's texel has none), the light a path finds is light that
// bounces on: a light may be authored to give more or less of it.
fn query_bits(path: Path, depth: u32) -> u32 {
    let is_seen = depth == 0u && (path.flags & REFERENCE_DIFFUSE_FIRST) == 0u;
    return frame.casters.y | select(LIGHT_QUERY_BOUNCED, 0u, frame.start.w == 0.0 || is_seen);
}

// The surface as a host's paths meet it. A path that left a surface any way
// finds what a mirror throws from a lamp about once in the lamp's share of the
// sky, and is then as bright as all the others together: a caustic, which no
// count of paths a host can wait for settles. Past such a surface (a path whose
// cone is as wide) a lobe is at least REFERENCE_SETTLED wide, as what the point
// gets of it is a mean over far more than the lobe (Kaplanyan and Dachsbacher
// 2013, "Path Space Regularization for Holistic and Robust Light Transport").
// The camera's paths meet surfaces as they are.
fn settled(s: SurfaceData, cone: u32) -> SurfaceData {
    if frame.start.w == 0.0 || scene_ray_spread(cone_ray(cone)) < REFERENCE_WIDE { return s; }
    var out = s;
    out.roughness = max(s.roughness, sqrt(REFERENCE_SETTLED));
    if (s.flags & SURFACE_FLAG_ANISOTROPIC) != 0u {
        out.roughness_aniso_x = max(s.roughness_aniso_x, REFERENCE_SETTLED);
        out.roughness_aniso_y = max(s.roughness_aniso_y, REFERENCE_SETTLED);
    }
    if (s.flags & SURFACE_FLAG_CLEARCOAT) != 0u {
        out.subsurface_radius = max(s.subsurface_radius, sqrt(REFERENCE_SETTLED));
    }
    return out;
}

// A ray of cone `cone`, for its footprint and spread.
fn cone_ray(cone: u32) -> SceneRay {
    return SceneRay(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 0.0, 1.0), cone);
}

// The sky's radiance along unit `d` from frame point `p`: the
// atmosphere's radiance table there (`sky_radiance_eval`, from the eye the
// sky the sky pass draws), as GI's probe rays take it; without an
// atmosphere, the flat sky and ground. The sun's disc is not in it: the sun
// is a light the samplers sample (a delta light no BSDF sample meets), so it
// is counted once.
fn sky_radiance_at(p: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    if sky_frame.planet.w < 0.5 { return select(frame.ground.rgb, frame.sky.rgb, d.y >= 0.0); }
    return sky_radiance_eval((p - frame.eye.xyz) * 0.001, d);
}

// Whether `hit` is a point in a medium (its row a `SceneMedium`).
fn in_medium(hit: SceneHit) -> bool {
    return ((u32(frame.ground.w) >> scene_hit_tracer(hit)) & 1u) == 1u;
}

// The diffuse lobe's share packed into a path's flags (bits 1 to 30).
fn first_share_bits(share: vec3<f32>) -> u32 {
    let q = vec3<u32>(clamp(share, vec3<f32>(0.0), vec3<f32>(1.0)) * 1023.0 + 0.5);
    return (q.x << 1u) | (q.y << 11u) | (q.z << 21u);
}

fn first_share(flags: u32) -> vec3<f32> {
    return vec3<f32>(f32((flags >> 1u) & 1023u), f32((flags >> 11u) & 1023u), f32((flags >> 21u) & 1023u)) / 1023.0;
}

// `c` reaching the eye along path `path`; `indirect`: not light a sampler's
// light gives the camera's hit itself.
fn add(path: ptr<function, Path>, c: vec3<f32>, indirect: bool) {
    (*path).radiance += c;
    if indirect && ((*path).flags & REFERENCE_DIFFUSE_FIRST) != 0u {
        (*path).diffuse += c * first_share((*path).flags);
    }
}

// The camera's rays: a path a pixel of this frame's window, from the eye
// through a uniformly jittered point of the pixel. Every ray leaves the eye
// (the stream's one run).
@compute @workgroup_size(RAY_STREAM_GROUP)
fn reference_camera(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = ray_stream_row(id);
    if p >= frame.info.x { return; }
    let pixel = (frame.size.w + p) % frame.size.z;
    let xy = vec2<f32>(f32(pixel % frame.size.x), f32(pixel / frame.size.x));
    let uv = (xy + vec2<f32>(random(pixel, 0u, 0u), random(pixel, 0u, 1u))) / vec2<f32>(frame.size.xy);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    // Reversed depth: the near plane at 1.
    let near = frame.clip_to_frame * vec4<f32>(ndc, 1.0, 1.0);
    let mid = frame.clip_to_frame * vec4<f32>(ndc, 0.5, 1.0);
    let dir = normalize(mid.xyz / mid.w - near.xyz / near.w);
    let cone = scene_cone_in_space(scene_ray_cone(0.0, frame.eye.w, RAY_MASK_ALL), frame.info.z);
    paths[p] = Path(vec3<f32>(1.0), pixel, vec3<f32>(0.0), 0u, vec3<f32>(0.0), 0.0, cone);
    rows[rows_at(0u, p)] = p;
    cur_rays[p] = SceneRay(frame.eye.xyz, REFERENCE_REACH, dir, cone);
    cur_hits[p] = SceneHit(0.0, 0u, 0u, 0u);
    cur_origins[p] = 0u;
}

// The starts' rays: a path a start of this frame's window. They pass the
// lights' own shapes: what a light shines on the start itself is direct
// light, which the lights give it at runtime.
@compute @workgroup_size(RAY_STREAM_GROUP)
fn reference_start(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = ray_stream_row(id);
    if p >= frame.info.x { return; }
    let pixel = (frame.size.w + p) % frame.size.z;
    let s = starts[pixel];
    let at = s.position + frame.start.xyz;
    let u = vec2<f32>(random(pixel, 0u, 0u), random(pixel, 0u, 1u));
    // Frisvad / Duff et al. 2017: a basis about `dir`.
    let side = select(-1.0, 1.0, s.dir.z >= 0.0);
    let a = -1.0 / (side + s.dir.z);
    let b = s.dir.x * s.dir.y * a;
    let t0 = vec3<f32>(1.0 + side * s.dir.x * s.dir.x * a, side * b, -side * s.dir.x);
    let t1 = vec3<f32>(b, side + s.dir.y * s.dir.y * a, -s.dir.y);
    let angle = 6.28318530718 * u.y;
    let disc = sqrt(u.x) * (t0 * cos(angle) + t1 * sin(angle));
    var origin = at;
    var dir = s.dir;
    var spread = 2.0;
    var flags = REFERENCE_DIFFUSE_FIRST | first_share_bits(vec3<f32>(1.0));
    if s.cone < 0.0 {
        dir = normalize(disc + s.dir * sqrt(max(1.0 - u.x, 1e-6)));
        origin += s.dir * scene_surface_offset(at, 0.0);
    } else {
        dir = normalize(s.dir + disc * s.cone);
        spread = 2.0 * s.cone;
        flags = 0u;
    }
    paths[p] = Path(vec3<f32>(1.0), pixel, vec3<f32>(0.0), flags, vec3<f32>(0.0), 0.0, scene_ray_cone(0.0, spread, RAY_MASK_ALL));
    rows[rows_at(0u, p)] = p;
    cur_rays[p] = SceneRay(origin, REFERENCE_REACH, dir, scene_cone_in_space(scene_ray_cone(0.0, 0.0, frame.casters.x), frame.info.z));
    cur_hits[p] = SceneHit(0.0, 0u, 0u, 0u);
    cur_origins[p] = 0u;
}

// The density and sampler-radiance questions about a stage's hits: at depth 0
// from the camera ray's origin, past depth 0 from the path's last light query
// (`densities[r]` and `radiances[r]` answer it).
@compute @workgroup_size(RAY_STREAM_GROUP)
fn reference_ask(@builtin(global_invocation_id) id: vec3<u32>) {
    let r = ray_stream_row(id);
    let count = atomicLoad(&cur_header[3]);
    if r == 0u {
        let pdf_header_groups = ray_stream_groups(count);
        atomicStore(&pdf_header[0], pdf_header_groups.x);
        atomicStore(&pdf_header[1], pdf_header_groups.y);
        atomicStore(&pdf_header[2], pdf_header_groups.z);
        atomicStore(&pdf_header[3], count);
    }
    if r >= count { return; }
    var q: LightPdfQuery;
    if frame.stage.x == 0u {
        let ray = cur_rays[r];
        q = light_pdf_query_of(
            light_query_point(
                ray.origin,
                0.0,
                vec3<f32>(0.0, 1.0, 0.0),
                true,
                vec2<f32>(0.0),
                0u,
                scene_ray_space(ray),
            ),
            r,
        );
    } else {
        q = prev[rows[rows_at(0u, r)]];
        q.row = r;
    }
    pdf_queries[r] = q;
}

// A stage's hits: emission (the sky on a miss) weighted against the light
// technique of the point the ray left, a light query a hit, and the BSDF's
// sample for the next ray (Russian roulette from depth `frame.sky.w`),
// compacted into the next stage's stream.
@compute @workgroup_size(RAY_STREAM_GROUP)
fn reference_shade(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if li == 0u {
        atomicStore(&w_count[0], 0u);
        atomicStore(&w_count[1], 0u);
    }
    workgroupBarrier();
    let r = ray_stream_row(id);
    let depth = frame.stage.x;
    let live = r < atomicLoad(&cur_header[3]);
    var path: Path;
    var p = 0u;
    var query: LightQuery;
    var owner: Owner;
    var next: SceneRay;
    var want_query = false;
    var want_next = false;
    if live {
        p = rows[rows_at(0u, r)];
        path = paths[p];
        let ray = cur_rays[r];
        let hit = cur_hits[r];
        // Everything the ray brings back came through the glass it passed.
        path.throughput *= scene_way_through(hit, cur_surfaces[r]);
        if hit.t <= 0.0 {
            add(&path, path.throughput * sky_radiance_at(ray.origin, ray.dir), surfaces_left(depth) >= 1u);
        } else if in_medium(hit) {
            // A point in a medium: lit from every side, and light leaves it
            // by its phase function. No face to leave, so its rays start at
            // the point itself.
            let m = scene_medium_unpack(cur_surfaces[r]);
            let at = ray.origin + ray.dir * hit.t;
            add(&path, path.throughput * m.emissive, surfaces_left(depth) >= 1u);
            let footprint = scene_ray_footprint(cone_ray(path.cone), hit.t);
            let pixel = path.pixel;
            let u = vec2<f32>(random(pixel, depth, 2u), random(pixel, depth, 3u));
            query = light_query_point(at, footprint, -ray.dir, true, u, frame_hash(frame_hash(pixel ^ frame.info.y) ^ (depth * 0x9e3779b9u)), scene_ray_space(ray));
            query.space |= query_bits(path, depth);
            owner = Owner(path.throughput, p, r, path.cone, 0u, 0u);
            want_query = any(m.albedo > vec3<f32>(0.0));
            prev[p] = light_pdf_query_of(query, 0u);
            if depth < frame.info.w {
                var throughput = path.throughput * m.albedo;
                let most = max(throughput.r, max(throughput.g, throughput.b));
                let survive = select(1.0, clamp(most, 0.05, 1.0), f32(depth + 1u) >= frame.sky.w);
                if most > 0.0 && random(pixel, depth, 7u) < survive {
                    let wi = medium_scatter(ray.dir, m.g, vec2<f32>(random(pixel, depth, 4u), random(pixel, depth, 5u)));
                    path.throughput = throughput / survive;
                    path.pdf = medium_phase(dot(ray.dir, wi), m.g);
                    path.cone = scene_ray_cone(footprint, scene_ray_spread(cone_ray(path.cone)) + 2.0, RAY_MASK_ALL);
                    next = SceneRay(at, REFERENCE_REACH, wi, exact_cone(scene_ray_space(ray)));
                    want_next = true;
                }
            }
        } else if scene_hit_inside(hit) {
            // The inside of something solid gives no light.
            if depth == 0u { path.flags |= REFERENCE_FROM_INSIDE; }
        } else {
            let row = cur_surfaces[r];
            let face = scene_surface_face(row);
            let wo = -ray.dir;
            // A two-sided surface met from behind is lit as its front seen
            // from that side, as a drawer turns it by `front_facing`.
            let s = settled(bsdf_facing(scene_surface_unpack(row), face, wo), path.cone);
            let at = ray.origin + ray.dir * hit.t;
            // Emission, found by the ray: take the light sampler's linear `f32`
            // radiance directly when it owns the hit light (never clamped by
            // `SceneSurface`'s RGB9E5 emission). Weight BSDF-hit emission
            // against the light technique at depth > 0 (MIS when both are on,
            // 0 on sampled lights when BSDF light hits are suppressed, 1 when
            // BSDF-only or at depth 0).
            let rad_ans = radiances[r];
            let emissive = select(s.emissive, rad_ans.xyz, rad_ans.w > 0.0);
            var w = 1.0;
            if depth > 0u {
                if (frame.stage.w & 2u) != 0u {
                    if rad_ans.w > 0.0 || densities[r] > 0.0 {
                        w = 0.0;
                    }
                } else if (frame.stage.w & 1u) == 0u {
                    w = light_mis_power(path.pdf, densities[r]);
                }
            }
            // What a first bounce meets of a light the samplers draw is the
            // camera's hit's direct light, the BSDF's share of it.
            add(&path, path.throughput * emissive * w, surfaces_left(depth) > 1u || (surfaces_left(depth) == 1u && densities[r] <= 0.0));
            let footprint = scene_ray_footprint(cone_ray(path.cone), hit.t);
            // One light sample at the hit (every kind's samplers'), lit from
            // both sides where light passes through it.
            let two_sided = (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u;
            let pixel = path.pixel;
            let u = vec2<f32>(random(pixel, depth, 2u), random(pixel, depth, 3u));
            // A path knows nothing of what arrives here: the suns and the lamps are
            // each other's equals, or a room under a sun its roof keeps out would
            // choose one of its lamps once in a thousand paths.
            query = light_query_known(light_query_point(at, footprint, s.normal, two_sided, u, frame_hash(frame_hash(pixel ^ frame.info.y) ^ (depth * 0x9e3779b9u)), scene_ray_space(ray)), 0.0, 0u);
            query.space |= query_bits(path, depth);
            owner = Owner(path.throughput, p, r, path.cone, 0u, 0u);
            want_query = true;
            // Where a BSDF ray from here leaves: its hit's density question.
            prev[p] = light_pdf_query_of(query, 0u);
            if depth < frame.info.w {
                let b = bsdf_sample(s, wo, vec3<f32>(random(pixel, depth, 4u), random(pixel, depth, 5u), random(pixel, depth, 6u)));
                let side_o = dot(face, wo);
                let side_i = surface_side(row, s, face, wo, b.wi);
                // A reflection stays on the side it came from, light through
                // a thin surface crosses it: a sample past the face its lobe
                // allows is lost (the shading normal's leak).
                let through = b.lobe == BSDF_LOBE_THROUGH;
                let kept = b.pdf > 0.0 && any(b.weight > vec3<f32>(0.0)) && ((side_o * side_i < 0.0) == through);
                var throughput = path.throughput * b.weight;
                var survive = 1.0;
                if f32(depth + 1u) >= frame.sky.w {
                    survive = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 1.0);
                }
                if kept && random(pixel, depth, 7u) < survive {
                    throughput /= survive;
                    if surfaces_left(depth) == 0u {
                        // The diffuse lobe's share of the BSDF along the
                        // direction (light through a thin surface is
                        // diffuse): the BSDF less the same surface with
                        // nothing to scatter (its specular lobe and
                        // layers alone, a layer's colour being its own).
                        var specular_only = s;
                        specular_only.albedo = vec4<f32>(vec3<f32>(0.0), s.albedo.a);
                        if (s.flags & BSDF_LAYERS) == 0u {
                            specular_only.subsurface_color = vec3<f32>(0.0);
                        }
                        let full = bsdf_eval(s, wo, b.wi);
                        let share = (full - bsdf_eval(specular_only, wo, b.wi)) / max(full, vec3<f32>(1e-30));
                        path.flags |= REFERENCE_DIFFUSE_FIRST | first_share_bits(select(share, vec3<f32>(1.0), through));
                    }
                    path.throughput = throughput;
                    path.pdf = b.pdf;
                    // The path's cone (Akenine-Moller et al., "Improved
                    // Shader and Texture Level of Detail Using Ray Cones",
                    // RTG II, 2021): it starts as wide as the footprint that
                    // found the hit (the contract's: a ray leaves a hit as
                    // wide as that footprint) and spreads by the lobe it was
                    // drawn from:
                    // twice a GGX lobe's alpha (the tangent of its width)
                    // for a specular sample, a diffuse lobe's 90-degree cone
                    // for the others.
                    var lobe = 2.0;
                    if b.lobe == BSDF_LOBE_SPECULAR || b.lobe == BSDF_LOBE_COAT {
                        let alpha = select(bsdf_alphas(s), bsdf_coat_alpha(s), b.lobe == BSDF_LOBE_COAT);
                        lobe = 2.0 * sqrt(alpha.x * alpha.y);
                    }
                    path.cone = scene_ray_cone(footprint, scene_ray_spread(cone_ray(path.cone)) + lobe, RAY_MASK_ALL);
                    next = SceneRay(at + face * (sign(side_i) * scene_surface_offset(at, 0.0)), REFERENCE_REACH, b.wi, exact_cone(scene_ray_space(ray)));
                    want_next = true;
                }
            }
        }
    }
    var q_slot = 0u;
    var n_slot = 0u;
    if want_query { q_slot = atomicAdd(&w_count[0], 1u); }
    if want_next { n_slot = atomicAdd(&w_count[1], 1u); }
    workgroupBarrier();
    if li == 0u {
        let queries_here = atomicLoad(&w_count[0]);
        let rays_here = atomicLoad(&w_count[1]);
        w_base[0] = select(0u, atomicAdd(&batch_header[3], queries_here), queries_here > 0u);
        w_base[1] = select(0u, atomicAdd(&next_header[3], rays_here), rays_here > 0u);
    }
    workgroupBarrier();
    if want_query {
        queries[w_base[0] + q_slot] = query;
        owners[w_base[0] + q_slot] = owner;
    }
    if want_next {
        let n = w_base[1] + n_slot;
        rows[rows_at(1u, n)] = p;
        next_rays[n] = next;
        next_hits[n] = SceneHit(0.0, 0u, 0u, 0u);
        next_origins[n] = select(scene_hit_origin(cur_hits[r]), 0u, in_medium(cur_hits[r]));
    }
    if live { paths[p] = path; }
}

// The next stage's and the light batch's dispatches, from their counts; the
// rays into the frame's statistics.
@compute @workgroup_size(1)
fn reference_shade_headers() {
    let next = atomicLoad(&next_header[3]);
    let next_header_groups = ray_stream_groups(next);
    atomicStore(&next_header[0], next_header_groups.x);
    atomicStore(&next_header[1], next_header_groups.y);
    atomicStore(&next_header[2], next_header_groups.z);
    let queries = atomicLoad(&batch_header[3]);
    let batch_header_groups = ray_stream_groups(queries);
    atomicStore(&batch_header[0], batch_header_groups.x);
    atomicStore(&batch_header[1], batch_header_groups.y);
    atomicStore(&batch_header[2], batch_header_groups.z);
    atomicAdd(&stats[REFERENCE_STAT], next);
}

// Each light sample's light off its hit, weighted against the BSDF's
// sample of its direction, waiting on a shadow ray toward the light, a
// workgroup's rows together.
@compute @workgroup_size(RAY_STREAM_GROUP)
fn reference_shadow(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if li == 0u { atomicStore(&w_count[0], 0u); }
    workgroupBarrier();
    let q = ray_stream_row(id);
    var want = false;
    var shadow: SceneRay;
    // The shadow row's question: the light sampled and the surface left.
    var asked = SceneHit(0.0, 0u, 0u, 0u);
    var light = vec4<u32>(0u);
    if q < atomicLoad(&batch_header[3]) {
        let sample = samples[q];
        if light_sample_found(sample) && (frame.stage.w & 1u) == 0u {
            let o = owners[q];
            let ray = cur_rays[o.row];
            let hit = cur_hits[o.row];
            let row = cur_surfaces[o.row];
            let at = ray.origin + ray.dir * hit.t;
            let dir = light_sample_dir(sample);
            // The surface's reflectance and the density of the path's own
            // sample along `dir`, and the side the shadow ray leaves a surface
            // on: a point in a medium has none.
            var scattered = vec3<f32>(0.0);
            var density = 0.0;
            var side = vec3<f32>(0.0);
            if in_medium(hit) {
                let m = scene_medium_unpack(row);
                density = medium_phase(dot(ray.dir, dir), m.g);
                scattered = m.albedo * density;
            } else {
                let face = scene_surface_face(row);
                let wo = -ray.dir;
                let s = settled(bsdf_facing(scene_surface_unpack(row), face, wo), o.cone);
                let side_o = dot(face, wo);
                let side_i = surface_side(row, s, face, wo, dir);
                let crosses = side_o * side_i < 0.0;
                if !crosses || (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u {
                    density = bsdf_pdf(s, wo, dir);
                    scattered = bsdf_eval(s, wo, dir);
                }
                side = face * sign(side_i);
            }
            // The power heuristic against the density of the path's own
            // sample of the direction, where the path draws one here (not at
            // the last depth) whose ray can meet this light (its sampler's
            // lights are met by the next stage's rays, the ones this stage's
            // samples send) and BSDF light hits are active; else weight 1,
            // and 1 for a delta light (density 0).
            var w = 1.0;
            if frame.stage.x < frame.info.w && light_sample_met(sample, frame.stage.z) && (frame.stage.w & 2u) == 0u {
                w = light_mis_power(light_sample_pdf(sample), density);
            }
            let c = o.throughput * scattered * light_sample_radiance(sample) * w;
            if luminance(c) > 0.0 {
                shadow = light_occlusion_ray(at, side, dir, light_sample_distance(sample), REFERENCE_REACH, exact_cone(scene_ray_space(ray)));
                light = vec4<u32>(bitcast<vec3<u32>>(c), o.path);
                asked = scene_occlusion_ask(sample.light, select(scene_hit_origin(hit), 0u, in_medium(hit)));
                want = true;
            }
        }
    }
    var slot = 0u;
    if want { slot = atomicAdd(&w_count[0], 1u); }
    workgroupBarrier();
    if li == 0u {
        let here = atomicLoad(&w_count[0]);
        w_base[0] = select(0u, atomicAdd(&shadow_header[3], here), here > 0u);
    }
    workgroupBarrier();
    if want {
        let n = w_base[0] + slot;
        shadow_rays[n] = shadow;
        shadow_hits[n] = asked;
        pending[n] = light;
    }
}

@compute @workgroup_size(1)
fn reference_shadow_header() {
    let count = atomicLoad(&shadow_header[3]);
    let shadow_header_groups = ray_stream_groups(count);
    atomicStore(&shadow_header[0], shadow_header_groups.x);
    atomicStore(&shadow_header[1], shadow_header_groups.y);
    atomicStore(&shadow_header[2], shadow_header_groups.z);
    atomicAdd(&stats[REFERENCE_STAT], count);
}

// What each shadow ray let through of its light (a path has one at most a
// stage).
@compute @workgroup_size(RAY_STREAM_GROUP)
fn reference_resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = ray_stream_row(id);
    if n >= atomicLoad(&shadow_header[3]) { return; }
    let c = pending[n];
    let p = c.w;
    var path = paths[p];
    add(&path, bitcast<vec3<f32>>(c.xyz) * scene_occlusion_through(shadow_hits[n]), surfaces_left(frame.stage.x) >= 1u);
    paths[p] = path;
}

// The frame's paths into the image: each pixel's sum and its count of
// paths, in 32-bit floats. A path that came back not finite (a fault
// upstream) is counted as no light, so one cannot erase a pixel's sum. The
// indirect diffuse's count leaves out the paths that started inside something
// solid, so a host knows the starts that are.
@compute @workgroup_size(RAY_STREAM_GROUP)
fn reference_accumulate(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = ray_stream_row(id);
    if p >= frame.info.x { return; }
    let path = paths[p];
    let finite = all(abs(path.radiance) < vec3<f32>(3e38)) && all(abs(path.diffuse) < vec3<f32>(3e38));
    let radiance = select(vec3<f32>(0.0), path.radiance, finite);
    let diffuse = select(vec3<f32>(0.0), path.diffuse, finite);
    image[path.pixel] += vec4<f32>(radiance, 1.0);
    image_diffuse[path.pixel] += vec4<f32>(diffuse, select(1.0, 0.0, frame.start.w > 0.0 && (path.flags & REFERENCE_FROM_INSIDE) != 0u));
}
