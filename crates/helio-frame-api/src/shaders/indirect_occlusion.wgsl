// The frame's indirect occlusion (`helio_frame_api::lighting::indirect_occlusion::
// TEXTURE`, `//!use frame_indirect_occlusion`): how much of its hemisphere
// each pixel's surface sees, from the depth and normals of the frame, and
// the direction of what it sees. A lighting model multiplies the indirect
// diffuse and the indirect specular by what these functions make of it.
//
// A texel (`Rgba8Unorm`, internal resolution):
//   r    visibility V: the cosine-weighted share of the hemisphere that is
//        open (1 unoccluded). Not yet multi-bounced: that needs the albedo,
//        which the reader holds (`indirect_occlusion_diffuse`).
//   g, b the bent normal (the mean open direction, frame space) in the
//        octahedral map (`indirect_occlusion_oct_encode`).
//   a    1 (spare).
//
// The far occlusion (`indirect_occlusion::FAR`, below) is a second texture:
// the sky beyond the screen-space reach and the light its occluders return.
//
// Needs nothing else; opt in with `//!use frame_indirect_occlusion`.

const INDIRECT_OCCLUSION_PI: f32 = 3.14159265359;

struct IndirectOcclusion {
    // The cosine-weighted visibility of the hemisphere.
    visibility: f32,
    // The bent normal (unit, frame space).
    bent: vec3<f32>,
}

// A pixel nothing occludes, facing `normal`: what a reader uses where no
// publisher wrote the texture or the pixel is outside it.
fn indirect_occlusion_none(normal: vec3<f32>) -> IndirectOcclusion {
    return IndirectOcclusion(1.0, normal);
}

fn indirect_occlusion_sign(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

// A unit vector in the octahedral map, in [0, 1]^2 (Cigolle et al. 2014,
// "A Survey of Efficient Representations for Independent Unit Vectors").
fn indirect_occlusion_oct_encode(n: vec3<f32>) -> vec2<f32> {
    let a = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = a;
    if n.z < 0.0 {
        p = (vec2<f32>(1.0) - abs(a.yx)) * indirect_occlusion_sign(a);
    }
    return p * 0.5 + vec2<f32>(0.5);
}

fn indirect_occlusion_oct_decode(e: vec2<f32>) -> vec3<f32> {
    let f = e * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    if n.z < 0.0 {
        let xy = (vec2<f32>(1.0) - abs(n.yx)) * indirect_occlusion_sign(n.xy);
        n = vec3<f32>(xy.x, xy.y, n.z);
    }
    return normalize(n);
}

// The texel a publisher writes.
fn indirect_occlusion_texel(visibility: f32, bent: vec3<f32>) -> vec4<f32> {
    let e = indirect_occlusion_oct_encode(bent);
    return vec4<f32>(saturate(visibility), e.x, e.y, 1.0);
}

// What a texel holds.
fn indirect_occlusion_decode(texel: vec4<f32>) -> IndirectOcclusion {
    return IndirectOcclusion(texel.r, indirect_occlusion_oct_decode(texel.gb));
}

// The multi-bounce visibility of a diffuse surface of `albedo`: light that
// bounces off the occluders lights the crease again, the more so the
// brighter the surfaces (Jimenez et al. 2016, "Practical Real-Time
// Strategies for Accurate Indirect Occlusion", eq. 10). Applied to the
// luminance of the albedo, one number for the three channels.
fn indirect_occlusion_diffuse(o: IndirectOcclusion, albedo: vec3<f32>) -> f32 {
    let rho = clamp(dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    let a = 2.0404 * rho - 0.3324;
    let b = -4.7951 * rho + 0.6417;
    let c = 2.7552 * rho + 0.6903;
    let x = o.visibility;
    return max(x, ((x * a + b) * x + c) * x);
}

// The angle (half the aperture) of the cone of directions a cosine-weighted
// visibility `v` holds: the visibility of a cone of half-angle a around the
// normal is sin^2(a).
fn indirect_occlusion_cone_angle(v: f32) -> f32 {
    return asin(sqrt(saturate(v)));
}

// The solid angle of a cone of half-angle `a`, over 2 pi (`1 - cos(a) = 2 sin^2(a / 2)`
// avoids f32 cancellation for narrow mirror cones).
fn indirect_occlusion_cone_area(a: f32) -> f32 {
    let s = sin(0.5 * a);
    return 2.0 * s * s;
}

// The share of the specular lobe around `reflected` that sees the sky the
// diffuse visibility says is open (Jimenez et al. 2016, section on specular
// occlusion): the visibility cone (half-angle from the visibility, around
// the bent normal) intersected with the specular cone (half-angle from the
// roughness, around the reflection), by the paper's smoothstep over the
// angle between the cones; the intersection's area over the specular
// cone's. The specular cone's half-angle is twice the half-vector angle
// whose tangent is the GGX alpha (roughness squared), at most a right
// angle: a mirror sees one direction, a rough surface its whole hemisphere.
fn indirect_specular_occlusion(o: IndirectOcclusion, reflected: vec3<f32>, roughness: f32) -> f32 {
    let alpha = roughness * roughness;
    let spec = min(2.0 * atan(alpha), 0.5 * INDIRECT_OCCLUSION_PI);
    let open = indirect_occlusion_cone_angle(o.visibility);
    let between = acos(clamp(dot(o.bent, reflected), -1.0, 1.0));
    let small = min(open, spec);
    let reach = abs(open - spec);
    let t = saturate((between - reach) / max(open + spec - reach, 1e-4));
    let overlap = 1.0 - smoothstep(0.0, 1.0, t);
    if spec <= 1e-6 {
        return select(overlap, 0.0, open <= 1e-6);
    }
    let ratio = sin(0.5 * small) / sin(0.5 * spec);
    return saturate(ratio * ratio * overlap);
}

// Whether `pix` reads no publisher's texel of `tex`: outside it, or `tex` is
// a reader's 1x1 stand-in (whose texel says nothing).
fn indirect_occlusion_unwritten(tex: texture_2d<f32>, pix: vec2<i32>) -> bool {
    let size = vec2<i32>(textureDimensions(tex));
    return all(size <= vec2<i32>(1)) || any(pix < vec2<i32>(0)) || any(pix >= size);
}

// The occlusion at lighting pixel `pix` of `tex`, or none (facing `normal`)
// where the texture is the 1x1 stand-in or `pix` is outside it.
fn indirect_occlusion_load(tex: texture_2d<f32>, pix: vec2<i32>, normal: vec3<f32>) -> IndirectOcclusion {
    if indirect_occlusion_unwritten(tex, pix) {
        return indirect_occlusion_none(normal);
    }
    return indirect_occlusion_decode(textureLoad(tex, pix, 0));
}

// The far occlusion (`helio_frame_api::lighting::indirect_occlusion::FAR`,
// `Rgba16Float`, internal resolution): what lies farther than the
// screen-space term reaches and no indirect diffuse resolves (a forest's
// crowns over the ground).
struct IndirectOcclusionFar {
    // The cosine-weighted share of the sky the far occluders leave open: the
    // sky's light (diffuse and specular) is multiplied by it, with the near
    // visibility.
    visibility: f32,
    // Irradiance / pi the far occluders send to the surface instead (light
    // they scatter), in `surface_ambient`'s units: added times the surface's
    // diffuse reflectance, occluded by the near term alone.
    returned: vec3<f32>,
}

// Nothing far: the sky open, nothing returned.
fn indirect_occlusion_far_none() -> IndirectOcclusionFar {
    return IndirectOcclusionFar(1.0, vec3<f32>(0.0));
}

// The texel the far publisher writes.
fn indirect_occlusion_far_texel(visibility: f32, returned: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(max(returned, vec3<f32>(0.0)), saturate(visibility));
}

// The far occlusion at lighting pixel `pix` of `tex`, or none where the
// texture is the 1x1 stand-in or `pix` is outside it.
fn indirect_occlusion_far_load(tex: texture_2d<f32>, pix: vec2<i32>) -> IndirectOcclusionFar {
    if indirect_occlusion_unwritten(tex, pix) {
        return indirect_occlusion_far_none();
    }
    let texel = textureLoad(tex, pix, 0);
    return IndirectOcclusionFar(texel.a, texel.rgb);
}
