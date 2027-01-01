//!use helio_prelude
//!use frame_media

// ── The frame's media, over the scene colour ──────────────────────────────────
//
// The froxel grid holds the soft media; each layer is a detailed medium's own
// picture (`helio_frame_api::media`). Along a pixel's ray, nearest first:
//
//     L = sum_k T_1..T_k-1 [ S_g(z_k-1, z_k) + T_g(z_k) S_k ]
//       + T_1..T_n [ S_g(z_n, z_s) + T_g(z_s) L_surface ]
//
// where S_k and T_k are layer k's light and transmittance, z_k its distance,
// S_g and T_g the grid's, z_s the surface's. A layer stands at one distance:
// the mean of its light's.
//
// `fs_media` blends that over the scene colour in place (`dst * alpha + src`).
// `fs_media_front` also keeps, per pixel, the sum up to the first layer and up
// to the last, and where the two stand (`helio_frame_api::media::MediaFront`), and `cs_grid`
// writes the sum for every slice of the grid: both for what draws at its own
// depth later (glass, particles).

const MAX_LAYERS: u32 = 4u;
// How far the grid with the layers reaches when no soft medium sets it, metres.
const GRID_REACH: f32 = 4096.0;

struct LayerParams {
    // Metres per unit of the layer's distances.
    metres: f32,
    // The scene colour already holds it.
    in_scene_colour: u32,
    present: u32,
    _pad: u32,
}

struct Params {
    layers: array<LayerParams, 4>,
    // 0 the picture, 1 the media's light alone, 2 their transmittance, 3 the
    // layers' distances.
    debug_view: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct MediumParameters {
    first: vec4<f32>,
    // y: how far the grid reaches.
    distances: vec4<f32>,
    third: vec4<f32>,
    fourth: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var scene_depth: texture_depth_2d;
@group(0) @binding(3) var surface_depth: texture_depth_2d;
@group(0) @binding(4) var opening_mask: texture_2d<u32>;
@group(0) @binding(5) var medium: texture_3d<f32>;
@group(0) @binding(6) var medium_sampler: sampler;
@group(0) @binding(7) var<uniform> medium_parameters: MediumParameters;
@group(0) @binding(8) var colour_0: texture_2d<f32>;
@group(0) @binding(9) var info_0: texture_2d<f32>;
@group(0) @binding(10) var colour_1: texture_2d<f32>;
@group(0) @binding(11) var info_1: texture_2d<f32>;
@group(0) @binding(12) var colour_2: texture_2d<f32>;
@group(0) @binding(13) var info_2: texture_2d<f32>;
@group(0) @binding(14) var colour_3: texture_2d<f32>;
@group(0) @binding(15) var info_3: texture_2d<f32>;

@group(1) @binding(0) var out_grid: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var<storage, read_write> out_parameters: MediumParameters;

// ── The grid ──────────────────────────────────────────────────────────────────

fn medium_present() -> bool {
    return medium_parameters.distances.y > MEDIA_NEAR;
}

// The grid at a view depth: cubic B-spline across the screen, as four trilinear
// taps. Froxels span many pixels at high resolutions; linear reconstruction
// then shows the grid as diamonds and creases along shafts. Depth stays
// linear: a wider depth kernel would pull fog from behind the surface forward.
fn medium_at(uv: vec2<f32>, view_depth: f32) -> vec4<f32> {
    if !medium_present() { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let size = textureDimensions(medium);
    let w = media_grid_w(view_depth, medium_parameters.distances.y, size.z);
    let dims = vec2<f32>(size.xy);
    let t = uv * dims - 0.5;
    let base = floor(t);
    let f = t - base;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let g0 = w0 + w1;
    let g1 = 1.0 - g0;
    let c0 = (base - 1.0 + w1 / g0 + 0.5) / dims;
    let c1 = (base + 1.0 + w3 / max(g1, vec2<f32>(1e-6)) + 0.5) / dims;
    return g0.y * (g0.x * textureSampleLevel(medium, medium_sampler, vec3<f32>(c0.x, c0.y, w), 0.0)
                 + g1.x * textureSampleLevel(medium, medium_sampler, vec3<f32>(c1.x, c0.y, w), 0.0))
         + g1.y * (g0.x * textureSampleLevel(medium, medium_sampler, vec3<f32>(c0.x, c1.y, w), 0.0)
                 + g1.x * textureSampleLevel(medium, medium_sampler, vec3<f32>(c1.x, c1.y, w), 0.0));
}

// ── The layers ────────────────────────────────────────────────────────────────

fn layer_size(k: u32) -> vec2<i32> {
    switch k {
        case 0u: { return vec2<i32>(textureDimensions(colour_0)); }
        case 1u: { return vec2<i32>(textureDimensions(colour_1)); }
        case 2u: { return vec2<i32>(textureDimensions(colour_2)); }
        default: { return vec2<i32>(textureDimensions(colour_3)); }
    }
}

fn layer_colour(k: u32, p: vec2<i32>) -> vec4<f32> {
    var c: vec4<f32>;
    switch k {
        case 0u: { c = textureLoad(colour_0, p, 0); }
        case 1u: { c = textureLoad(colour_1, p, 0); }
        case 2u: { c = textureLoad(colour_2, p, 0); }
        default: { c = textureLoad(colour_3, p, 0); }
    }
    // A broken texel is no medium. By the exponent bits: a compiler may assume
    // there is no NaN and fold `c == c`.
    let finite = all((bitcast<vec4<u32>>(c) & vec4<u32>(0x7f800000u)) != vec4<u32>(0x7f800000u));
    return select(vec4<f32>(0.0), vec4<f32>(max(c.rgb, vec3<f32>(0.0)), clamp(c.a, 0.0, 1.0)), finite);
}

// The layer's distance and its surface's, metres.
fn layer_info(k: u32, p: vec2<i32>) -> vec2<f32> {
    var i: vec2<f32>;
    switch k {
        case 0u: { i = textureLoad(info_0, p, 0).xy; }
        case 1u: { i = textureLoad(info_1, p, 0).xy; }
        case 2u: { i = textureLoad(info_2, p, 0).xy; }
        default: { i = textureLoad(info_3, p, 0).xy; }
    }
    return i * params.layers[k].metres;
}

// View depth to distance along the ray through `uv` (1 in a parallel view).
fn metres_per_depth(uv: vec2<f32>) -> f32 {
    let proj = cameras[0].proj;
    if proj[3][3] == 1.0 { return 1.0; }
    let ndc = helio_uv_to_ndc(uv);
    return length(vec3<f32>(ndc.x / proj[0][0], ndc.y / proj[1][1], 1.0));
}

fn distance_of(raw: f32, stretch: f32) -> f32 {
    if helio_is_sky(raw) { return 1e30; }
    return helio_view_depth(cameras[0].proj, raw) * stretch;
}

// The nearer of what the scene holds and what is drawn over it.
fn drawn_depth(p: vec2<i32>) -> f32 {
    let size = vec2<i32>(textureDimensions(surface_depth));
    return helio_depth_nearest(textureLoad(scene_depth, p, 0), textureLoad(surface_depth, min(p, size - 1), 0));
}

// The surface the media end at, about this pixel: its depth, and how that
// changes over a pixel to the right and one down (a plane's is linear over the
// screen). A depth of 0: none, or none that says where a layer's texels are.
struct Ground {
    raw: f32,
    slope: vec2<f32>,
}

var<private> ground: Ground;

// How far a layer's texel at `q_uv` says its medium is, on this pixel's ray at
// `uv`. The texel is another ray, which can meet the surface much farther or
// nearer: seen from space the sea sinks away by more than clouds are high.
// What lies on the surface goes with it, and what is nearer to the eye by as
// much less.
fn on_this_ray(distance: f32, q_uv: vec2<f32>, uv: vec2<f32>) -> f32 {
    if ground.raw <= 0.0 { return distance; }
    let size = vec2<f32>(textureDimensions(scene_depth));
    // No farther than twice as far: past a horizon there is no such surface.
    let plane = max(ground.raw + dot(ground.slope, (q_uv - uv) * size), 0.5 * ground.raw);
    // A round surface bends away from its plane: what is drawn there, where
    // it is the same surface.
    let raster = (q_uv + cameras[0].jitter_frame.xy * vec2<f32>(0.5, -0.5)) * size;
    let at = clamp(floor(raster), vec2<f32>(0.0), size - 1.0);
    let met = drawn_depth(vec2<i32>(at)) + dot(ground.slope, raster - at - 0.5);
    let there = select(plane, met, abs(met - plane) < 0.1 * plane);
    return distance * distance_of(ground.raw, metres_per_depth(uv)) / distance_of(there, metres_per_depth(q_uv));
}

struct Placed {
    light: vec3<f32>,
    transmittance: f32,
    distance: f32,
    in_scene_colour: bool,
}

// Layer `k` at `uv`: the four nearest texels, by distance across the screen
// and by how near the surface each stopped at is to this pixel's (`scene`, the
// distance of the scene's own depth, or 0 to take every texel). So a medium
// does not bleed over a silhouette.
fn layer_at(k: u32, uv: vec2<f32>, scene: f32) -> Placed {
    let size = layer_size(k);
    let t = uv * vec2<f32>(size) - 0.5;
    let base = floor(t);
    let f = t - base;
    let here = min(scene, MEDIA_LAYER_FAR);
    var light = vec4<f32>(0.0);
    var total = 0.0;
    var distance = 0.0;
    var distance_weight = 0.0;
    var nearest = vec4<f32>(0.0);
    var nearest_distance = 0.0;
    var nearest_off = 1e30;
    for (var i = 0; i < 4; i++) {
        let o = vec2<i32>(i & 1, i >> 1);
        let q = clamp(vec2<i32>(base) + o, vec2<i32>(0), size - 1);
        let c = layer_colour(k, q);
        let info = layer_info(k, q);
        let stands = on_this_ray(info.x, (vec2<f32>(q) + 0.5) / vec2<f32>(size), uv);
        let off = abs(min(info.y, MEDIA_LAYER_FAR) - here);
        var w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        if scene > 0.0 {
            // A tenth of the pixel's own distance (and a decimetre) off weighs nothing.
            w *= clamp(1.0 - off / (0.1 * here + 0.1), 0.0, 1.0);
        }
        light += c * w;
        total += w;
        // An empty texel's distance says nothing.
        let presence = w * (c.a + max(c.r, max(c.g, c.b)));
        distance += stands * presence;
        distance_weight += presence;
        if off < nearest_off {
            nearest_off = off;
            nearest = c;
            nearest_distance = stands;
        }
    }
    var out: Placed;
    out.in_scene_colour = params.layers[k].in_scene_colour != 0u;
    if total > 1e-4 {
        light /= total;
        out.distance = distance / max(distance_weight, 1e-20);
    } else {
        // No texel lies on this pixel's surface: the one that comes nearest.
        light = nearest;
        out.distance = nearest_distance;
    }
    out.light = light.rgb;
    out.transmittance = 1.0 - light.a;
    return out;
}

var<private> placed: array<Placed, 4>;
var<private> placed_count: u32;

// Every layer that holds something at `uv`, nearest first.
fn place_layers(uv: vec2<f32>, scene: f32) {
    placed_count = 0u;
    for (var k = 0u; k < MAX_LAYERS; k++) {
        if params.layers[k].present == 0u { continue; }
        let layer = layer_at(k, uv, scene);
        if layer.transmittance >= 1.0 && all(layer.light <= vec3<f32>(0.0)) { continue; }
        var at = placed_count;
        for (; at > 0u; at--) {
            if placed[at - 1u].distance <= layer.distance { break; }
            placed[at] = placed[at - 1u];
        }
        placed[at] = layer;
        placed_count++;
    }
}

// ── The walk ──────────────────────────────────────────────────────────────────

// Where a ray's walk is: the light gathered so far, what the layers behind it
// let through, and the grid's value where it last stopped.
struct Walk {
    light: vec3<f32>,
    through: f32,
    grid: vec4<f32>,
}

fn walk_start() -> Walk {
    return Walk(vec3<f32>(0.0), 1.0, vec4<f32>(0.0, 0.0, 0.0, 1.0));
}

// The light up to a point with the grid's value `grid`.
fn walk_light(w: Walk, grid: vec4<f32>) -> vec3<f32> {
    return w.light + w.through * max(grid.rgb - w.grid.rgb, vec3<f32>(0.0));
}

fn walk_past(w: Walk, layer: Placed, grid: vec4<f32>) -> Walk {
    return Walk(walk_light(w, grid) + w.through * grid.a * layer.light, w.through * layer.transmittance, grid);
}

// ── Over the scene colour ─────────────────────────────────────────────────────

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> VOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: VOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

struct Composited {
    // Light to add as the scene colour holds it, and what dims that.
    @location(0) colour: vec4<f32>,
    // The media up to the first layer: light, and what it lets through.
    @location(1) front_first: vec4<f32>,
    // The same up to the last layer.
    @location(2) front: vec4<f32>,
    // The first layer's distance and the last one's, that one negative where
    // more stand between them.
    @location(3) reach: vec2<f32>,
}

// `helio_frame_api::media::FRONT_EMPTY`.
const FRONT_EMPTY: f32 = 65504.0;

// The slope of the surface with the depth `raw` at `p` along `step`: of the
// two sides the one that changes less, as the other can be past its edge.
fn slope_along(p: vec2<i32>, step: vec2<i32>, raw: f32) -> f32 {
    let last = vec2<i32>(textureDimensions(scene_depth)) - 1;
    let before = raw - drawn_depth(max(p - step, vec2<i32>(0)));
    let after = drawn_depth(min(p + step, last)) - raw;
    if any(p < step) { return after; }
    if any(p + step > last) { return before; }
    return select(after, before, abs(before) < abs(after));
}

fn composite_media(in: VOut) -> Composited {
    let pixel = vec2<i32>(in.pos.xy);
    let stretch = metres_per_depth(in.uv);
    let scene_raw = textureLoad(scene_depth, pixel, 0);
    let drawn_raw = textureLoad(surface_depth, min(pixel, vec2<i32>(textureDimensions(surface_depth)) - 1), 0);
    let drawn = helio_depth_is_nearer(drawn_raw, scene_raw);
    let opening = textureLoad(opening_mask, min(pixel, vec2<i32>(textureDimensions(opening_mask)) - 1), 0).rg;
    // The media end at the nearest of what the scene holds, what is drawn over
    // it, and an opening into another space.
    var raw = select(scene_raw, drawn_raw, drawn);
    if opening.r != 0u { raw = helio_depth_nearest(raw, bitcast<f32>(opening.g)); }
    let end = distance_of(raw, stretch);

    // The grid and the layers lie on the unjittered screen; this pixel's ray is
    // the jittered one.
    let uv = in.uv - cameras[0].jitter_frame.xy * vec2<f32>(0.5, -0.5);
    ground = Ground(0.0, vec2<f32>(0.0));
    if opening.r == 0u && !helio_is_sky(raw) {
        ground = Ground(raw, vec2<f32>(slope_along(pixel, vec2<i32>(1, 0), raw), slope_along(pixel, vec2<i32>(0, 1), raw)));
    }
    place_layers(uv, distance_of(scene_raw, stretch));
    var walk = walk_start();
    // What dims the surface's colour, and the light of the layers it already
    // holds (over one another, in order).
    var kept = 1.0;
    var held = vec3<f32>(0.0);
    var held_through = 1.0;
    var shown = vec3<f32>(0.0);
    var out: Composited;
    out.reach = vec2<f32>(FRONT_EMPTY);
    out.front_first = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    for (var k = 0u; k < placed_count; k++) {
        let layer = placed[k];
        if layer.distance >= end { break; }
        // At least a millimetre: 0 is a frame without layers.
        let at = clamp(layer.distance, 0.001, FRONT_EMPTY);
        walk = walk_past(walk, layer, medium_at(uv, layer.distance / stretch));
        if k == 0u {
            out.reach = vec2<f32>(at);
            out.front_first = vec4<f32>(walk.light, walk.through);
        } else {
            out.reach.y = select(at, -at, k > 1u);
        }
        if layer.in_scene_colour && !drawn {
            held += held_through * layer.light;
            held_through *= layer.transmittance;
        } else {
            kept *= layer.transmittance;
        }
        shown[min(k, 2u)] = 1.0 / (1.0 + layer.distance * 0.01);
    }
    out.front = vec4<f32>(walk.light, walk.through);
    let grid = medium_at(uv, helio_view_depth(cameras[0].proj, raw));
    kept *= clamp(grid.a, 0.0, 1.0);
    // A layer the colour already holds comes out of it at the surface and goes
    // back in at its own distance. The sum is never negative: nothing between
    // the eye and the layer dims it more than everything up to the surface.
    let light = max(walk_light(walk, grid) - held * kept, vec3<f32>(0.0));
    switch params.debug_view {
        case 1u: { out.colour = vec4<f32>(walk_light(walk, grid), 0.0); }
        case 2u: { out.colour = vec4<f32>(vec3<f32>(walk.through * grid.a), 0.0); }
        case 3u: { out.colour = vec4<f32>(shown, 0.0); }
        default: { out.colour = vec4<f32>(light, kept); }
    }
    out.colour = vec4<f32>(helio_scene_color(out.colour.rgb, cameras[0].view_info.z), out.colour.a);
    return out;
}

@fragment
fn fs_media(in: VOut) -> @location(0) vec4<f32> {
    return composite_media(in).colour;
}

@fragment
fn fs_media_front(in: VOut) -> Composited {
    return composite_media(in);
}

// ── Into the grid ─────────────────────────────────────────────────────────────

@compute @workgroup_size(8, 8)
fn cs_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_grid);
    let far = select(GRID_REACH, medium_parameters.distances.y, medium_present());
    if all(gid.xy == vec2<u32>(0u)) {
        out_parameters = medium_parameters;
        out_parameters.distances.y = far;
    }
    if any(gid.xy >= dims.xy) { return; }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims.xy);
    let stretch = metres_per_depth(uv);
    place_layers(uv, 0.0);
    var walk = walk_start();
    var next = 0u;
    for (var z = 0u; z < dims.z; z++) {
        let depth = media_view_depth_from_slice(f32(z + 1u) / f32(dims.z), far);
        for (; next < placed_count; next++) {
            let layer = placed[next];
            if layer.distance > depth * stretch { break; }
            walk = walk_past(walk, layer, medium_at(uv, layer.distance / stretch));
        }
        var grid = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if medium_present() { grid = textureLoad(medium, vec3<i32>(vec3<u32>(gid.xy, z)), 0); }
        textureStore(out_grid, vec3<i32>(vec3<u32>(gid.xy, z)), vec4<f32>(walk_light(walk, grid), walk.through * grid.a));
    }
}
