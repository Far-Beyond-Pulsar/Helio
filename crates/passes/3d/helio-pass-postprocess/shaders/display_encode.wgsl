// The finished picture into what the display is sent (`display.rs`). The
// picture is display-linear Rec.709 where 1 is the white of the user interface.

struct DisplayEncode {
    // What the picture's 1 is on the surface: cd/m² for PQ, a value for the rest.
    white: f32,
    // The brightest the display shows, as a value of the picture.
    headroom: f32,
    // The surface's steps from 0 to 1, for the dither; 0 for none.
    steps: f32,
    // What the surface holds: one of the constants below.
    encoding: u32,
}

const LINEAR: u32 = 0u;
// The surface stores what is written through the sRGB curve.
const SRGB_BY_FORMAT: u32 = 1u;
const SRGB: u32 = 2u;
const PQ: u32 = 3u;

@group(0) @binding(0) var<uniform> display: DisplayEncode;
@group(0) @binding(1) var picture: texture_2d<f32>;

@vertex
fn vs_display(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((vi << 1u) & 2u) * 2.0 - 1.0, 1.0 - f32(vi & 2u) * 2.0, 0.0, 1.0);
}

// Linear light in Rec.709's primaries, in those of BT.2020 (ITU-R BT.2087).
fn bt2020_from_rec709(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(vec3<f32>(0.6274, 0.3293, 0.0433), c),
        dot(vec3<f32>(0.0691, 0.9195, 0.0114), c),
        dot(vec3<f32>(0.0164, 0.0880, 0.8956), c));
}

// SMPTE ST 2084: cd/m² as the code value of HDR10.
fn pq_encode(nits: vec3<f32>) -> vec3<f32> {
    let y = pow(saturate(nits / 10000.0), vec3<f32>(0.1593017578125));
    return pow((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), vec3<f32>(78.84375));
}

@fragment
fn fs_display(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let read = textureLoad(picture, vec2<i32>(at.xy), 0).rgb;
    let shown = clamp(read, vec3<f32>(0.0), vec3<f32>(display.headroom)) * display.white;
    if display.encoding == LINEAR { return vec4<f32>(shown, 1.0); }
    var code: vec3<f32>;
    if display.encoding == PQ {
        code = pq_encode(bt2020_from_rec709(shown));
    } else {
        code = srgb_encode(shown);
    }
    if display.steps > 0.0 {
        code = saturate(code + dither_offsets(at.xy) / display.steps);
    }
    if display.encoding == SRGB_BY_FORMAT { code = srgb_decode(code); }
    return vec4<f32>(code, 1.0);
}
