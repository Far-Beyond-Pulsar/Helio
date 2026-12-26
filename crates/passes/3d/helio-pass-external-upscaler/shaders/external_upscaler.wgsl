//!use helio_prelude
//!use frame_history
// What the frame owes the library (`motion`), and the picture without it (`stretch`).

@group(0) @binding(0) var depth_tex: texture_depth_2d;
@group(0) @binding(1) var velocity_tex: texture_2d<f32>;
@group(0) @binding(2) var<uniform> history: HistoryReprojection;
// `velocity_tex` holds this frame's motion vectors.
override HAS_VELOCITY: bool = true;

@group(0) @binding(0) var color_tex: texture_2d<f32>;
@group(0) @binding(1) var color_sampler: sampler;

struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn fullscreen(@builtin(vertex_index) index: u32) -> Varyings {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return Varyings(vec4<f32>(helio_uv_to_ndc(uv), 0.0, 1.0), uv);
}

// Where each texel's surface was last frame, relative to where it is, in
// render pixels without either frame's jitter: what the library reprojects by.
@fragment
fn motion(in: Varyings) -> @location(0) vec2<f32> {
    if history.info.x == 0u { return vec2<f32>(0.0); }
    let texel = vec2<i32>(in.position.xy);
    let size = vec2<f32>(textureDimensions(depth_tex));
    let jitter_step = history.jitter * size;
    if HAS_VELOCITY {
        let v = textureLoad(velocity_tex, texel, 0);
        // A writer's division by a zero w gives no motion.
        let finite = all((bitcast<vec2<u32>>(v.xy) & vec2<u32>(0x7f800000u)) != vec2<u32>(0x7f800000u));
        if (u32(v.w) & 1u) != 0u && finite { return -v.xy - jitter_step; }
    }
    let uv = in.position.xy / size;
    let previous = history_reproject(history, uv, textureLoad(depth_tex, texel, 0));
    // Behind last frame's camera: from off the screen, where no history is.
    if previous.z <= 0.0 { return 2.0 * size; }
    return (previous.xy - uv) * size - jitter_step;
}

@fragment
fn stretch(in: Varyings) -> @location(0) vec4<f32> {
    return textureSampleLevel(color_tex, color_sampler, in.uv, 0.0);
}
