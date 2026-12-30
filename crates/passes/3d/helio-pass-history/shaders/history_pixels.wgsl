//!use helio_prelude
//!use frame_history
//!use frame_surface
// Where a pixel was (`helio_frame_api::history::PIXELS`) and this frame's
// guides for the next one, one thread a pixel at the internal resolution.
//
// For each pixel: its view depth, normal, roughness and drawn face go to this
// frame's guides; its previous position and view depth are the velocity's where the
// surface moves by itself (bit 0 of the velocity's w), the reprojection's elsewhere; each of
// the 2x2 texels of the previous guides around that position holds the same
// surface when
//
// - its view depth is the one the surface had there, within what the
//   surface's own slope moves depth by over the tap's offset. The pixel's
//   neighbours, where they were found the same way, map a step of one current pixel along each
//   axis to a displacement on the previous raster and a change of previous
//   depth (`Axis`); the tap's offset, solved in those two steps, times the
//   larger of each axis's two one-pixel changes bounds what a plane's depth
//   does there (depth along a plane is monotone and convex in screen
//   position, so the change over part of a pixel on either side is at most
//   that part of the larger side's; one side alone counts twice). The
//   neighbours are the same surface's
//   where there are any (a neighbour whose normal turns by more than CREASE
//   is another surface meeting this one, a wall at the ground, whose depth
//   says nothing of this surface's slope), and the larger side is held to
//   twice the smaller (`axis_of`: a step, a silhouette before a parallel
//   surface, is not slope); plus the precision floor below; and
// - its normal faces the same side (n . n' > 0): depth alone cannot tell the
//   two sides of a surface thinner than the tolerance apart (a leaf, a thin
//   wall), whose normals oppose; a stricter test would reject a normal-mapped
//   surface's own detail, which differs between texels of one surface.

@group(0) @binding(0) var depth_tex: texture_depth_2d;
@group(0) @binding(1) var normal_tex: texture_2d<u32>;
@group(0) @binding(2) var orm_tex: texture_2d<f32>;
@group(0) @binding(3) var velocity_tex: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(5) var<uniform> history: HistoryReprojection;
@group(0) @binding(6) var previous_depth: texture_2d<f32>;
@group(0) @binding(7) var previous_normal: texture_2d<f32>;
@group(0) @binding(12) var lobes_tex: texture_2d<u32>;
@group(0) @binding(8) var out_depth: texture_storage_2d<r32float, write>;
@group(0) @binding(9) var out_normal: texture_storage_2d<rgba16float, write>;
@group(0) @binding(14) var out_face: texture_storage_2d<r32uint, write>;
@group(0) @binding(10) var out_pixels: texture_storage_2d<rgba16float, write>;
// x: the previous guides hold this view's previous frame, y: the velocity is
// bound.
@group(0) @binding(11) var<uniform> info: vec4<u32>;

// The precision floor of the depth test, relative to view depth: an order
// above the f32 rounding of the depth buffer and of the frame-space position
// a drawer projects (2^-24 each, within the frame origin's cell) and of the
// reprojection's own f32 evaluation; 2^-12 is 0.24 mm at 1 m, 2.4 cm at 100 m.
const RELATIVE_DEPTH: f32 = 0.000244140625;
// Absolute floor: 2^-24 of the 4 km a frame-space position spans at most
// near the eye (the origin's 1024 m cell and the eye's offset in it), x4.
const ABSOLUTE_DEPTH: f32 = 0.001;
// Neighbours whose normals differ by more than 60 degrees are another
// surface for the slope: a crease (a wall on the ground is 90); a
// normal-mapped surface's own detail stays within it.
const CREASE: f32 = 0.5;
// What the velocity's change of view depth loses to its half floats, as a share
// of the change (a whole step of FP16).
const MOTION_ROUNDING: f32 = 0.0009765625;

// The workgroup's 8x8 pixels and a ring of one, each texel once: its
// previous position (pixels) and previous view depth, its view depth (0: sky
// or past the image), its normal and whether it moves by itself (w 1). Every
// pixel's four neighbours read from here rather than each loading and
// reprojecting them again.
const TILE: i32 = 10;
var<workgroup> tile_previous: array<vec4<f32>, 100>;
var<workgroup> tile_normal: array<vec4<f32>, 100>;

// Where the surface at texel `q`, drawn at view depth `vd`, was by its own
// motion: its previous position (pixels), its previous view depth, and 1 where
// it moves by itself (else nothing: the reprojection's).
fn own_motion(q: vec2<i32>, vd: f32) -> vec4<f32> {
    if info.y == 0u { return vec4<f32>(0.0); }
    let m = textureLoad(velocity_tex, q, 0);
    // A non-finite vector (a writer's division by a zero w) is none.
    let finite = all((bitcast<vec3<u32>>(m.xyz) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u));
    if !finite || (u32(m.w) & 1u) == 0u { return vec4<f32>(0.0); }
    return vec4<f32>(vec2<f32>(q) + 0.5 - m.xy, vd - m.z, 1.0);
}

fn tile_at(q: vec2<i32>, origin: vec2<i32>) -> u32 {
    let l = q - origin;
    return u32(l.y * TILE + l.x);
}

// One axis of the local map from the current pixel grid to the previous
// frame: the previous-raster displacement of one current pixel's step and
// the bound on the previous depth's change over it.
struct Axis {
    step: vec2<f32>,
    change: f32,
}

// Neighbour `p + axis` as seen from the pixel `p` (previous position `at`,
// previous depth `expected`): its previous displacement and depth change, w 1
// when it counts (a surface, and with `same` this surface by its normal). One
// that moves by itself where the pixel does not, or the other way round, went
// elsewhere: its step says nothing of this surface's, which is taken as
// unstretched.
fn neighbour(p: vec2<i32>, axis: vec2<i32>, origin: vec2<i32>, at: vec2<f32>, expected: f32, moves: bool, n: vec3<f32>, same: bool) -> vec4<f32> {
    let i = tile_at(p + axis, origin);
    let r = tile_previous[i];
    let m = tile_normal[i];
    let together = (m.w != 0.0) == moves;
    if r.w <= 0.0 || (same && (!together || dot(n, m.xyz) < CREASE)) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(select(vec2<f32>(axis), r.xy - at, together), abs(r.z - expected), 1.0);
}

// The axis `axis` of the pixel `p` (`Axis`): the same surface's neighbours
// where there are any, else any. One side alone stands for both at twice its
// change: along a plane, d = k / u in screen position u from its horizon,
// and the slope at the pixel exceeds the chord's to a neighbour one step
// away by a factor of 1 + step / u, under 2 unless the horizon is within the
// step.
fn axis_of(p: vec2<i32>, axis: vec2<i32>, origin: vec2<i32>, at: vec2<f32>, expected: f32, moves: bool, n: vec3<f32>) -> Axis {
    var minus = neighbour(p, -axis, origin, at, expected, moves, n, true);
    var plus = neighbour(p, axis, origin, at, expected, moves, n, true);
    if minus.w + plus.w == 0.0 {
        minus = neighbour(p, -axis, origin, at, expected, moves, n, false);
        plus = neighbour(p, axis, origin, at, expected, moves, n, false);
    }
    var a: Axis;
    if minus.w + plus.w == 0.0 {
        a.step = vec2<f32>(axis);
        return a;
    }
    if minus.w == 0.0 {
        minus = vec4<f32>(-plus.xy, 2.0 * plus.z, plus.w);
        plus.z *= 2.0;
    }
    if plus.w == 0.0 {
        plus = vec4<f32>(-minus.xy, 2.0 * minus.z, minus.w);
        minus.z *= 2.0;
    }
    a.step = 0.5 * (plus.xy - minus.xy);
    a.change = min(max(minus.z, plus.z), 2.0 * min(minus.z, plus.z));
    return a;
}

// The texels of the 2x2 around a position that held the pixel's surface, and
// how much of the bilinear footprint they are.
struct Taps {
    bits: u32,
    weight: f32,
}

// How little of a footprint may be missing for it to count as whole: the
// rounding of a position that lies on a texel's centre, in pixels.
const WHOLE: f32 = 0.001;

// What a texel of the previous frame is asked about: the surface that was at
// `seen` (view depth `expected`, normal `n`), or the sky.
struct Sought {
    seen: vec2<f32>,
    sky: bool,
    expected: f32,
    n: vec3<f32>,
    // The depth test's floor; the previous raster in steps of the current
    // pixels; the depth's change over a step (`Axis`).
    floor_tolerance: f32,
    inverse: mat2x2<f32>,
    change: vec2<f32>,
}

// Whether texel `t` of the previous guides held what is `sought`, its normal
// within `facing` (a cosine): its offset from `seen` in current pixel steps
// bounds how far its depth may be from it, by the change over a
// step in proportion, and past one step (the jitter's step moves a tap up to
// 1.75 away) as a plane's does: its inverse depth is linear on screen, so with
// a change c over one step from depth d it has lost q = o c / (d + c) of its
// inverse depth o steps away and lies d q / (1 - q) deeper (held to d: this close
// to a horizon a pixel spans more than its own distance).
fn held(t: vec2<i32>, size: vec2<i32>, sought: Sought, facing: f32) -> bool {
    if any(t < vec2<i32>(0)) || any(t >= size) { return false; }
    let d = textureLoad(previous_depth, t, 0).r;
    // Sky continues where the previous frame saw sky.
    if sought.sky { return d <= 0.0; }
    let o = abs(sought.inverse * (vec2<f32>(t) + 0.5 - sought.seen));
    let q = min(dot(o, sought.change / max(sought.expected + sought.change, vec2<f32>(1e-6))), 0.5);
    let tolerance = sought.floor_tolerance + max(dot(o, sought.change), sought.expected * q / (1.0 - q));
    return d > 0.0 && abs(d - sought.expected) <= tolerance
        && dot(sought.n, textureLoad(previous_normal, t, 0).xyz) > facing;
}

// The taps around `at` that held what is `sought`.
fn taps_at(at: vec2<f32>, size: vec2<i32>, sought: Sought) -> Taps {
    let base = floor(at - 0.5);
    let f = at - 0.5 - base;
    var out = Taps(0u, 0.0);
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        if held(vec2<i32>(base) + corner, size, sought, 0.0) {
            let w = select(1.0 - f, f, corner == vec2<i32>(1));
            out.bits |= 1u << i;
            out.weight += w.x * w.y;
        }
    }
    return out;
}

// The centre of the texel of the 4x4 around `at` whose surface was nearest to
// what is `sought` (z 0: none held it), a pixel being `width` wide there. A
// surface about as thin as a pixel (the side of a groove, a cable, a leaf's
// edge) is under a texel one frame and beside it the next, as the jitter moves,
// so a position's own taps often hold none of it while the next texel along it
// does: its history, a pixel or two off, is of the same light, and without it
// the surface starts over every other frame and never settles. The same face
// only (`CREASE`): this far there may be another.
fn beside(at: vec2<f32>, size: vec2<i32>, sought: Sought, width: f32) -> vec3<f32> {
    let base = vec2<i32>(floor(at - 0.5));
    var nearest = vec3<f32>(0.0);
    var least = 1e30;
    for (var i = 0; i < 16; i++) {
        let t = base + vec2<i32>(i % 4, i / 4) - 1;
        if !held(t, size, sought, CREASE) { continue; }
        let centre = vec2<f32>(t) + 0.5;
        let away = vec3<f32>((centre - at) * width, textureLoad(previous_depth, t, 0).r - sought.expected);
        if dot(away, away) < least {
            nearest = vec3<f32>(centre, 1.0);
            least = dot(away, away);
        }
    }
    return nearest;
}

// The view-space point of a pixel `q` of an image of `size` at view depth `d`.
fn view_point(q: vec2<i32>, size: vec2<i32>, d: f32) -> vec3<f32> {
    let proj = cameras[0].proj;
    let ndc = helio_uv_to_ndc((vec2<f32>(q) + 0.5) / vec2<f32>(size));
    let w = proj[3][3] - d * proj[2][3];
    let scale = vec2<f32>(proj[0][0], proj[1][1]);
    return vec3<f32>((ndc * w + d * proj[2].xy - proj[3].xy) / scale, -d);
}

// One side of the face at view point `x`: from it to the nearer in depth of
// its two neighbours along `axis` (none, zero, where neither is a surface).
fn edge_of(p: vec2<i32>, axis: vec2<i32>, origin: vec2<i32>, size: vec2<i32>, x: vec3<f32>) -> vec3<f32> {
    let before = tile_previous[tile_at(p - axis, origin)].w;
    let after = tile_previous[tile_at(p + axis, origin)].w;
    if before <= 0.0 && after <= 0.0 { return vec3<f32>(0.0); }
    if after <= 0.0 || (before > 0.0 && abs(before + x.z) < abs(after + x.z)) {
        return x - view_point(p - axis, size, before);
    }
    return view_point(p + axis, size, after) - x;
}

// The drawn face at pixel `p` (view depth `vd`, shading normal `n`), frame
// space. A face more than 60 degrees from the shading normal is not this
// surface's (`CREASE`): the neighbours are another's, behind a blade or past
// an edge.
fn face_at(p: vec2<i32>, origin: vec2<i32>, size: vec2<i32>, vd: f32, n: vec3<f32>) -> vec3<f32> {
    let x = view_point(p, size, vd);
    let c = cross(edge_of(p, vec2<i32>(1, 0), origin, size, x), edge_of(p, vec2<i32>(0, 1), origin, size, x));
    let view = cameras[0].view;
    let f = transpose(mat3x3<f32>(view[0].xyz, view[1].xyz, view[2].xyz)) * c;
    let along = dot(f, n);
    let long = length(f);
    if !(abs(along) >= CREASE * long && long > 0.0) { return n; }
    return f * (sign(along) / long);
}

@compute @workgroup_size(8, 8)
fn history_pixels(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>,
                  @builtin(local_invocation_index) thread: u32) {
    let size = vec2<i32>(textureDimensions(depth_tex));
    let origin = vec2<i32>(group.xy) * 8 - 1;
    for (var i = thread; i < 100u; i += 64u) {
        let q = origin + vec2<i32>(i32(i % 10u), i32(i / 10u));
        var r = vec4<f32>(0.0);
        var m = vec4<f32>(0.0);
        if all(q >= vec2<i32>(0)) && all(q < size) {
            let d = textureLoad(depth_tex, q, 0);
            if !helio_is_sky(d) {
                let h = history_reproject(history, (vec2<f32>(q) + 0.5) / vec2<f32>(size), d);
                let vd = helio_view_depth(cameras[0].proj, d);
                let own = own_motion(q, vd);
                r = vec4<f32>(select(vec3<f32>(h.xy * vec2<f32>(size), h.w), own.xyz, own.w != 0.0), vd);
                m = vec4<f32>(helio_gbuffer_normal(textureLoad(normal_tex, q, 0)), own.w);
            }
        }
        tile_previous[i] = r;
        tile_normal[i] = m;
    }
    workgroupBarrier();
    let p = vec2<i32>(id.xy);
    if any(p >= size) {
        return;
    }
    let depth = textureLoad(depth_tex, p, 0);
    let sky = helio_is_sky(depth);
    let vd = select(helio_view_depth(cameras[0].proj, depth), 0.0, sky);
    var n = vec3<f32>(0.0);
    var roughness = 0.0;
    if !sky {
        n = helio_gbuffer_normal(textureLoad(normal_tex, p, 0));
        let orm = textureLoad(orm_tex, p, 0);
        var lobes = vec2<u32>(0u);
        if gbuffer_has_lobes(orm) {
            // One texel where no drawer writes the lobes: zero, no coat.
            lobes = textureLoad(lobes_tex, min(p, vec2<i32>(textureDimensions(lobes_tex)) - 1), 0).xy;
        }
        roughness = gbuffer_sharpest_roughness(orm, lobes);
    }
    textureStore(out_depth, p, vec4<f32>(vd, 0.0, 0.0, 0.0));
    textureStore(out_normal, p, vec4<f32>(n, roughness));
    var face = 0u;
    if !sky {
        face = history_face_pack(face_at(p, origin, size, vd, n));
    }
    textureStore(out_face, p, vec4<u32>(face, 0u, 0u, 0u));

    let centre = vec2<f32>(p) + 0.5;
    let uv = centre / vec2<f32>(size);
    let r = history_reproject(history, uv, depth);
    var previous = r.xy * vec2<f32>(size);
    var expected = r.w;
    var flags = 0u;
    var in_front = r.z > 0.0;
    if !sky && tile_normal[tile_at(p, origin)].w != 0.0 {
        let own = tile_previous[tile_at(p, origin)];
        previous = own.xy;
        expected = own.z;
        flags |= HISTORY_PIXEL_MOVES;
        in_front = expected > 0.0;
    }
    var taps = 0u;
    if info.x != 0u && history.info.x != 0u && in_front {
        flags |= HISTORY_PIXEL_HAS_PREVIOUS;
        var floor_tolerance = 0.0;
        var ax: Axis;
        var ay: Axis;
        // The previous raster in steps of the current pixels (the axes'
        // inverse); none where the map is degenerate: whole previous pixels.
        var inverse = mat2x2<f32>(1.0, 0.0, 0.0, 1.0);
        if !sky {
            let moves = (flags & HISTORY_PIXEL_MOVES) != 0u;
            ax = axis_of(p, vec2<i32>(1, 0), origin, previous, expected, moves, n);
            ay = axis_of(p, vec2<i32>(0, 1), origin, previous, expected, moves, n);
            let j = mat2x2<f32>(ax.step, ay.step);
            let det = determinant(j);
            if abs(det) > 1e-6 {
                inverse = mat2x2<f32>(j[1][1], -j[0][1], -j[1][0], j[0][0]) * (1.0 / det);
            }
            floor_tolerance = ABSOLUTE_DEPTH + RELATIVE_DEPTH * expected;
            if moves {
                floor_tolerance += MOTION_ROUNDING * abs(vd - expected);
            }
        }
        // Where its history is: the position without the jitter's step, or
        // the position itself where more of the texels around it held this
        // surface (a silhouette, whose own texel the jitter may have given to
        // the other surface).
        let seen = previous;
        let still = history_unjittered(history, seen / vec2<f32>(size)) * vec2<f32>(size);
        let sought = Sought(seen, sky, expected, n, floor_tolerance, inverse, vec2<f32>(ax.change, ay.change));
        let own = taps_at(still, size, sought);
        previous = still;
        taps = own.bits;
        var weight = own.weight;
        if own.weight < 1.0 - WHOLE {
            let there = taps_at(seen, size, sought);
            if there.weight > own.weight {
                previous = seen;
                taps = there.bits;
                weight = there.weight;
            }
        }
        if weight < WHOLE && !sky {
            let next = beside(still, size, sought, expected * 2.0 / (abs(cameras[0].proj[1][1]) * f32(size.y)));
            if next.z > 0.0 {
                previous = next.xy;
                taps = 1u;
            }
        }
    }
    textureStore(out_pixels, p, vec4<f32>(previous - centre, f32(taps), f32(flags)));
}
