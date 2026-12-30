// What lies open to the sky round the eye (`helio_frame_api::shelter`,
// `//!use frame_shelter`): of each column of a square, how high the first thing
// is that something falling straight down meets.

// Columns along each side (`SIDE` in Rust).
const SHELTER_SIDE: i32 = 256;

struct FrameShelter {
    // From the frame's space: the column along each side, and the height over
    // the map's middle.
    ways: array<vec4<f32>, 2>,
    up: vec4<f32>,
    // 0 while there is no map.
    known: f32,
    // 1 while there is none and one is being made: what is in it counts as
    // sheltered until then.
    waits: f32,
    pad1: f32,
    pad2: f32,
}

// Where `p` (frame space) is in the map: its column along each side, and its
// height over the map's middle.
fn shelter_place(s: FrameShelter, p: vec3<f32>) -> vec3<f32> {
    let at = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(s.ways[0], at), dot(s.ways[1], at), dot(s.up, at));
}

const SHELTER_OPEN: f32 = -1.0e6;
const SHELTER_UNKNOWN: f32 = 1.0e6;

// How high the first thing in a column is, over the map's middle.
fn shelter_height(s: FrameShelter, map: texture_2d<f32>, column: vec2<i32>) -> f32 {
    if any(column < vec2<i32>(0)) || any(column >= vec2<i32>(SHELTER_SIDE)) { return SHELTER_OPEN; }
    if s.known == 0.0 { return select(SHELTER_OPEN, SHELTER_UNKNOWN, s.waits > 0.0); }
    return textureLoad(map, column, 0).x;
}

// Metres that `p` is under the first thing over it, which something falling
// would have met. 0 or less: it lies open. Open too outside of the map.
fn shelter_over(s: FrameShelter, map: texture_2d<f32>, p: vec3<f32>) -> f32 {
    let at = shelter_place(s, p);
    return max(shelter_height(s, map, vec2<i32>(floor(at.xy))) - at.z, SHELTER_OPEN);
}

// How much of the sky over `p` is open, 0 to 1, between the columns round it: a
// medium that comes from above is so thick there. What is less than `slack`
// metres under the first thing still counts as open.
fn shelter_open(s: FrameShelter, map: texture_2d<f32>, p: vec3<f32>, slack: f32) -> f32 {
    if s.known == 0.0 && s.waits == 0.0 { return 1.0; }
    let at = shelter_place(s, p);
    let from_middle = at.xy - 0.5;
    let first = vec2<i32>(floor(from_middle));
    let part = from_middle - floor(from_middle);
    var open = 0.0;
    for (var i = 0; i < 4; i++) {
        let corner = vec2<i32>(i & 1, i >> 1);
        let share = mix(1.0 - part, part, vec2<f32>(corner));
        let height = shelter_height(s, map, first + corner);
        open += share.x * share.y * select(0.0, 1.0, at.z > height - slack);
    }
    return open;
}

// The same from both maps, for a place on a surface that rises by `rise` metres
// a metre: the near one where it reaches, and the far one (`FAR_FRAME`,
// `FAR_MAP`) around it, into which it goes over in its last columns. A slope is
// no roof over itself: its next column lies higher by what it rises until there.
fn shelter_open_far(near: FrameShelter, near_map: texture_2d<f32>, far: FrameShelter, far_map: texture_2d<f32>, p: vec3<f32>, slack: f32, rise: f32) -> f32 {
    let at = shelter_place(near, p);
    let inside = min(min(at.x, at.y), f32(SHELTER_SIDE) - max(at.x, at.y));
    let share = clamp(inside / 16.0, 0.0, 1.0) * select(0.0, 1.0, near.known > 0.0 || near.waits > 0.0);
    var open = 0.0;
    if share > 0.0 {
        open += share * shelter_open(near, near_map, p, slack + 1.42 * rise / length(near.ways[0].xyz));
    }
    if share < 1.0 {
        open += (1.0 - share) * shelter_open(far, far_map, p, slack + 1.42 * rise / max(length(far.ways[0].xyz), 1.0e-3));
    }
    return open;
}
