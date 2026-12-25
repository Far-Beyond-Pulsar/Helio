// The status screen: one fullscreen pass that draws a neutral field and one
// card from a rounded-rectangle signed distance field, in physical pixels, so
// it is the same at any size and DPI. No images, no glow.
//
// Layers, back to front: the void with a soft vignette, the contact shadow,
// the card (flat fill, 1px edge, top rim light, a failure's accent line),
// chips, rules and progress bars, text from the font's distance field
// (`src/font.rs`), the icon, and grain last to stop banding.
//
// The structs below are the layout of `src/abi.rs`; `tests/abi.rs` compares
// them. Colours are sRGB (the design's), converted for an sRGB target at the end.

struct Params {
    screen: vec2<f32>,
    unit: f32,
    flags: u32,
    dialog: vec4<f32>,
    shape: vec4<f32>,
    counts: vec4<u32>,
    font: vec4<f32>,
    icon: vec4<f32>,
    void_color: vec4<f32>,
    shadow: vec4<f32>,
    panel: vec4<f32>,
    accent: vec4<f32>,
    edge: vec4<f32>,
    rim: vec4<f32>,
    chip_border: vec4<f32>,
    icon_ring: vec4<f32>,
    icon_ink: vec4<f32>,
}

struct Line {
    place: vec4<f32>,
    color: vec4<f32>,
    text: vec4<u32>,
}

struct Quad {
    bounds: vec4<f32>,
    atlas: vec4<f32>,
}

struct Rect {
    bounds: vec4<f32>,
    color: vec4<f32>,
    shape: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> lines: array<Line>;
@group(0) @binding(2) var<storage, read> rects: array<Rect>;
@group(0) @binding(3) var<storage, read> quads: array<Quad>;
@group(0) @binding(4) var font_tex: texture_2d<f32>;
@group(0) @binding(5) var font_sampler: sampler;

const FLAG_SRGB_TARGET: u32 = 1u;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32) -> VertexOutput {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return VertexOutput(vec4<f32>(corners[vertex], 0.0, 1.0));
}

// Signed distance to a rounded box centred on the origin, in pixels (< 0 inside).
fn sd_round_box(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let r = min(radius, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

// Pixel coverage of a shape from its signed distance.
fn coverage(d: f32) -> f32 {
    return clamp(0.5 - d, 0.0, 1.0);
}

fn over(base: vec3<f32>, color: vec4<f32>, amount: f32) -> vec3<f32> {
    return mix(base, color.rgb, color.a * amount);
}

// Distance from `p` to the segment `a`-`b`.
fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}

// Coverage of one line's text at `p`, from the distance field.
fn text_alpha(p: vec2<f32>, line: Line) -> f32 {
    let size = line.place.w;
    let lo = line.place.xy - vec2<f32>(0.3, 0.25) * size;
    let hi = line.place.xy + vec2<f32>(line.place.z + 0.3 * size, 1.35 * size);
    if p.x < lo.x || p.y < lo.y || p.x > hi.x || p.y > hi.y {
        return 0.0;
    }
    var alpha = 0.0;
    for (var i = line.text.x; i < line.text.x + line.text.y; i = i + 1u) {
        let quad = quads[i];
        let rel = p - quad.bounds.xy;
        if rel.x < 0.0 || rel.y < 0.0 || rel.x >= quad.bounds.z || rel.y >= quad.bounds.w {
            continue;
        }
        // Atlas texels per pixel.
        let scale = quad.atlas.zw / quad.bounds.zw;
        let uv = (quad.atlas.xy + rel * scale) / params.font.xy;
        let field = textureSampleLevel(font_tex, font_sampler, uv, 0.0).r;
        // The distance to the edge in pixels, inside positive.
        let distance = (field - 0.5) * 2.0 * params.font.z / scale.x;
        alpha = max(alpha, clamp(distance + 0.5, 0.0, 1.0));
    }
    return alpha;
}

// The icon, drawn in a 48 unit square like the design's SVG.
fn icon_color(base: vec3<f32>, p: vec2<f32>) -> vec3<f32> {
    let size = params.icon.z;
    let k = size / 48.0;
    let q = (p - params.icon.xy) / k;
    if abs(q.x) > 26.0 || abs(q.y) > 26.0 {
        return base;
    }
    var color = base;
    let ring = abs(length(q) - 21.0);
    if params.icon.w < 0.5 {
        // Ring, an exclamation mark.
        color = over(color, params.icon_ring, coverage((ring - 1.1) * k));
        let bar = sd_segment(q, vec2<f32>(0.0, -10.5), vec2<f32>(0.0, 3.0)) - 1.6;
        let dot_ = length(q - vec2<f32>(0.0, 9.5)) - 2.2;
        color = over(color, params.icon_ink, coverage(min(bar, dot_) * k));
    } else {
        // Dashed ring (3 on, 5 off along the circle, from 3 o'clock, clockwise), a dash.
        let angle = atan2(q.y, q.x);
        let arc = (angle + select(0.0, 6.2831853, angle < 0.0)) * 21.0;
        let m = arc - floor(arc / 8.0) * 8.0;
        let dash = clamp(min(m, 3.0 - m) * k + 0.5, 0.0, 1.0);
        color = over(color, params.icon_ring, coverage((ring - 1.0) * k) * dash);
        let bar = sd_segment(q, vec2<f32>(-9.0, 0.0), vec2<f32>(9.0, 0.0)) - 1.5;
        color = over(color, params.icon_ink, coverage(bar * k));
    }
    return color;
}

fn hash(p: vec2<u32>) -> f32 {
    var h = p.x * 374761393u + p.y * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h & 0xffffu) / 65535.0;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = frag.xy;

    // The void, with a soft vignette (0 at the centre, 1 at the corners).
    let corner = length((p / params.screen - vec2<f32>(0.5)) * 2.0) * 0.70710678;
    var color = params.void_color.rgb * (1.0 - params.void_color.a * smoothstep(0.6, 1.0, corner));

    let half_size = params.dialog.zw * 0.5;
    let center = params.dialog.xy + half_size;
    let radius = params.shape.x;
    let border = params.shape.y;
    let local = p - center;
    let d = sd_round_box(local, half_size, radius);

    // The contact shadow: a Gaussian falloff of the distance, offset down.
    let sigma = params.shape.z;
    let ds = sd_round_box(local - vec2<f32>(0.0, params.shape.w), half_size, radius);
    if ds < 3.0 * sigma {
        color = over(color, params.shadow, 0.5 * (1.0 - tanh(0.85 * ds / sigma)));
    }

    if d < 1.0 {
        let fill = coverage(d);
        var surface = params.panel.rgb;

        // The 1px edge, inside the shape.
        let inner = coverage(d + border);
        surface = over(surface, params.edge, 1.0 - inner);

        // The rim light: inside the edge, and not inside it moved down a pixel.
        let padding = coverage(d + border);
        let lowered = coverage(sd_round_box(local - vec2<f32>(0.0, 1.0), half_size, radius) + border);
        surface = over(surface, params.rim, padding * (1.0 - lowered));

        // The accent line along the top, clipped to the card's corners.
        let accent_height = max(round(0.2 * params.unit), 2.0);
        surface = over(surface, params.accent, coverage(p.y - (params.dialog.y + accent_height)));

        // Rectangles: chips, rules, dots, progress segments.
        for (var i = 0u; i < params.counts.y; i = i + 1u) {
            let r = rects[i];
            if p.x < r.bounds.x - 2.0 || p.y < r.bounds.y - 2.0
                || p.x > r.bounds.x + r.bounds.z + 2.0 || p.y > r.bounds.y + r.bounds.w + 2.0 {
                continue;
            }
            let rc = r.bounds.xy + r.bounds.zw * 0.5;
            let rd = sd_round_box(p - rc, r.bounds.zw * 0.5, r.shape.x);
            var alpha = coverage(rd);
            if r.shape.y > 0.5 && r.shape.y < 1.5 {
                alpha = alpha * (1.0 - clamp((p.x - r.bounds.x) / r.bounds.z, 0.0, 1.0));
            }
            surface = over(surface, r.color, alpha);
            if r.shape.y > 1.5 {
                surface = over(surface, params.chip_border, alpha * (1.0 - coverage(rd + 1.0)));
            }
        }

        // Text.
        for (var i = 0u; i < params.counts.x; i = i + 1u) {
            let line = lines[i];
            let alpha = text_alpha(p, line);
            if alpha > 0.0 {
                surface = over(surface, line.color, alpha);
            }
        }

        surface = icon_color(surface, p);
        color = mix(color, surface, fill);
    }

    // Grain, last: about one 8-bit step, so the dark gradients do not band.
    color = color + vec3<f32>((hash(vec2<u32>(frag.xy)) - 0.5) * (1.5 / 255.0));
    color = max(color, vec3<f32>(0.0));
    if (params.flags & FLAG_SRGB_TARGET) != 0u {
        color = srgb_to_linear(color);
    }
    return vec4<f32>(color, 1.0);
}
