// What a canvas lit mask drawer's fragment returns
// (`helio_frame_api::canvas`): the channel of its class, with the pixel's
// coverage as alpha for the source-over blend. `class_word`: bit 0 unlit,
// bit 1 layer 1, bit 2 layer 2; zero (lit, layer 0) writes no channel, which
// still takes the pixel back from what was under it.
fn canvas_mask_fragment(class_word: u32, coverage: f32) -> vec4<f32> {
    return vec4<f32>(
        f32(class_word & 1u),
        f32((class_word >> 1u) & 1u),
        f32((class_word >> 2u) & 1u),
        coverage,
    );
}
