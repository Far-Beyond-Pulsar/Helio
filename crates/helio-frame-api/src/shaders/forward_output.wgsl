// What a forward drawer's fragment writes: the frame's targets
// (`helio_frame_api::forward::TARGETS`) in location order.
struct ForwardOutput {
    @location(0) color:    vec4<f32>,
    // Motion vectors, as a G-buffer drawer writes them
    // (`helio_frame_api::gbuffer::VELOCITY`, `gbuffer_motion`).
    @location(1) velocity: vec4<f32>,
}

// A drawer's fragment output for a surface that sends `radiance` to the eye
// and moved by `velocity`. The alpha is the scene's coverage
// (`helio_frame_api::color`): whole where an opaque surface is.
fn forward_output(radiance: vec3<f32>, velocity: vec4<f32>) -> ForwardOutput {
    return ForwardOutput(vec4<f32>(radiance, 1.0), velocity);
}
