// The lit colour kept for the next frame (`helio_frame_api::history::
// PREVIOUS_LIT`): the scene colour as the lighting left it, with what no
// reader could take removed. A reader's light can end in this colour again
// (a reflection of a reflection), so a value that is not a number would stay
// for ever.

@group(0) @binding(0) var lit: texture_2d<f32>;
@group(0) @binding(1) var kept: texture_storage_2d<rgba16float, write>;

// The largest finite half float, below it.
const LIMIT: f32 = 65000.0;

@compute @workgroup_size(8, 8)
fn history_keep_lit(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(kept)) { return; }
    let colour = textureLoad(lit, vec2<i32>(id.xy), 0);
    // An exponent of all ones: infinite or not a number.
    let finite = (bitcast<vec3<u32>>(colour.rgb) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u);
    let safe = clamp(select(vec3<f32>(0.0), colour.rgb, finite), vec3<f32>(0.0), vec3<f32>(LIMIT));
    textureStore(kept, vec2<i32>(id.xy), vec4<f32>(safe, 1.0));
}
