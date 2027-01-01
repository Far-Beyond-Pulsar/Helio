// The radiance a screen-space reflection reads at a point the screen shows.
//
// The frame lights a pixel after its reflections are traced, so a trace that
// composites into the lighting reads the view's last lit frame
// (`helio_frame_api::history::PREVIOUS_LIT`), found through "where a pixel was"
// (`PIXELS`): it follows surfaces that moved and rejects those the last frame
// did not show. A trace that runs after the lighting reads this frame's colour.

// True: the trace runs before the lighting.
override FROM_HISTORY: bool = false;

@group(1) @binding(7) var previous_lit: texture_2d<f32>;
@group(1) @binding(8) var history_pixels: texture_2d<f32>;

// rgb: the radiance at `uv` of this frame's raster. a: how much of it the
// screen holds (0: none, the reflection keeps what is under this layer).
fn ssr_radiance(uv: vec2<f32>) -> vec4<f32> {
    if !FROM_HISTORY {
        return vec4<f32>(helio_scene_light(
            textureSampleLevel(scene_color, linear_sampler, uv, 0.0).rgb, cameras[0].view_info.z), 1.0);
    }
    // One texel each where the frame has no history.
    let size = textureDimensions(history_pixels);
    if any(textureDimensions(previous_lit) != size) { return vec4<f32>(0.0); }
    let px = min(vec2<u32>(uv * vec2<f32>(size)), size - 1u);
    let pixel = history_pixel(textureLoad(history_pixels, vec2<i32>(px), 0), px);
    if (pixel.flags & HISTORY_PIXEL_HAS_PREVIOUS) == 0u { return vec4<f32>(0.0); }
    let taps = history_taps(pixel);
    let weight = history_taps_weight(taps);
    if weight <= 0.0 { return vec4<f32>(0.0); }
    var colour = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        if taps.weights[i] > 0.0 {
            colour += textureLoad(previous_lit, history_tap(taps, i), 0).rgb * taps.weights[i];
        }
    }
    // Half the footprint on the surface stands for it in full.
    return vec4<f32>(colour / weight, saturate(2.0 * weight));
}
