// The rays of one part of the shelter map (`helio_frame_api::shelter`), each
// straight down a column, and what they found.
//!use frame_ray_stream

struct Ask {
    // The first column's middle, frame space, and which part this is.
    first: vec3<f32>,
    part: u32,
    // From a column to the next along each side.
    along: vec3<f32>,
    // Metres over the map's middle where the rays begin, and how far they go.
    above: f32,
    across: vec3<f32>,
    reach: f32,
    up: vec3<f32>,
    cone: u32,
}

// Columns along each side, and columns from one of a part to its next.
const SIDE: u32 = 256u;
const APART: u32 = 4u;
const NOTHING: f32 = -1.0e6;

@group(0) @binding(0) var<uniform> ask: Ask;
@group(0) @binding(1) var<storage, read_write> rays: array<SceneRay>;
@group(0) @binding(2) var<storage, read> hits: array<SceneHit>;
@group(0) @binding(3) var heights: texture_storage_2d<r32float, write>;

fn column_of(row: u32) -> vec2<u32> {
    let wide = SIDE / APART;
    return vec2<u32>(row % wide, row / wide) * APART + vec2<u32>(ask.part % APART, ask.part / APART);
}

@compute @workgroup_size(64)
fn cs_ask(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = vec2<f32>(column_of(id.x));
    let begins = ask.first + ask.along * at.x + ask.across * at.y + ask.up * ask.above;
    rays[id.x] = SceneRay(begins, ask.reach, -ask.up, ask.cone);
}

@compute @workgroup_size(64)
fn cs_keep(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = hits[id.x].t;
    let height = select(NOTHING, ask.above - t, t > 0.0);
    textureStore(heights, column_of(id.x), vec4<f32>(height, 0.0, 0.0, 0.0));
}
