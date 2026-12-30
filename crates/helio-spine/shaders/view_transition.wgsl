// The frame's view transition over the finished world image: the held image
// mixed in by `weights.y`, then the fade colour by `color.a`, as one
// premultiplied blend over what is there.

struct Transition {
    // rgb: the fade colour as the target stores it; a: the fade's weight.
    color: vec4<f32>,
    // y: the held image's weight (0 while nothing is held).
    weights: vec4<f32>,
}

@group(0) @binding(0) var<uniform> transition: Transition;
@group(0) @binding(1) var held: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let fade = transition.color.a;
    let dissolve = transition.weights.y;
    var colour = transition.color.rgb * fade;
    if dissolve > 0.0 {
        colour += textureLoad(held, vec2<i32>(position.xy), 0).rgb * dissolve * (1.0 - fade);
    }
    return vec4<f32>(colour, 1.0 - (1.0 - dissolve) * (1.0 - fade));
}
