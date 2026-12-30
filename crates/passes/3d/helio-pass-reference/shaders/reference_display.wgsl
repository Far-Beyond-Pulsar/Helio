//!use helio_prelude
// The reference's image on screen (`helio_pass_reference`): each pixel of
// the resolved scene colour takes the mean of the paths of the image's pixels
// around it, bilinearly (the image may be smaller: an upscaled frame's
// internal resolution, the reference's own scale; at the same size each pixel
// takes its own), the whole image or (`view.mode.x` 1) its indirect diffuse
// part. And the snapshot: the
// scene colour the real-time lighting wrote, at the image's pixels, for a
// host that compares the two.

struct DisplayView {
    // The image's width and height; the scene colour's.
    size: vec4<u32>,
    // x: 0 the image, 1 its indirect diffuse; y: the camera's `view_info.z`,
    // for the scene colour's pre-exposure (the image is light).
    mode: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> image: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> image_diffuse: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> view: DisplayView;

struct VsOut {
    @builtin(position) position: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    let p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return VsOut(vec4<f32>(p[i], 0.0, 1.0));
}

// The mean of the paths of image pixel `at` (clamped to the image).
fn image_mean(at: vec2<i32>) -> vec3<f32> {
    let p = vec2<u32>(clamp(at, vec2<i32>(0), vec2<i32>(view.size.xy) - 1));
    let i = p.y * view.size.x + p.x;
    let sum = select(image[i], image_diffuse[i], view.mode.x == 1u);
    return sum.rgb / max(sum.w, 1.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let at = in.position.xy * vec2<f32>(view.size.xy) / vec2<f32>(view.size.zw) - 0.5;
    let base = floor(at);
    let f = at - base;
    let p = vec2<i32>(base);
    let top = mix(image_mean(p), image_mean(p + vec2<i32>(1, 0)), f.x);
    let bottom = mix(image_mean(p + vec2<i32>(0, 1)), image_mean(p + vec2<i32>(1, 1)), f.x);
    return vec4<f32>(helio_scene_color(mix(top, bottom, f.y), view.mode.y), 1.0);
}

@group(0) @binding(3) var scene_color: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> snapshot: array<vec4<f32>>;

// The scene colour at the centre of each image pixel.
@compute @workgroup_size(64)
fn reference_snapshot(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= view.size.x * view.size.y { return; }
    let xy = vec2<u32>(id.x % view.size.x, id.x / view.size.x);
    let at = min((2u * xy + 1u) * view.size.zw / (2u * view.size.xy), view.size.zw - 1u);
    let color = textureLoad(scene_color, vec2<i32>(at), 0);
    snapshot[id.x] = vec4<f32>(helio_scene_light(color.rgb, view.mode.y), color.a);
}
