//! The collision source contract: the WGSL structs lie where their Rust
//! mirrors do, the snippet's constants are the Rust ones, and the frame's
//! placement compiles as the row join builds it.

use helio_frame_api::collision::{
    self, effects, shape, CollisionSourceRow, PlacedCollider, PLACED_WORDS, SOURCE_WORDS,
};

fn module(source: &str) -> naga::Module {
    naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)))
}

/// `(member name, byte offset)` of struct `name`, and its size.
fn layout(source: &str, name: &str) -> (Vec<(String, u32)>, u32) {
    let module = module(source);
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).expect("the module lays out");
    let (handle, ty) = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("no struct `{name}`"));
    let naga::TypeInner::Struct { members, .. } = &ty.inner else {
        panic!("`{name}` is not a struct");
    };
    let members = members
        .iter()
        .map(|m| (m.name.clone().unwrap_or_default(), m.offset))
        .collect();
    (members, layouter[handle].size)
}

fn snippet_source() -> String {
    helio_core::shader::resolve_with(
        "//!use frame_collision\n@group(0) @binding(0) var<storage, read> s: array<CollisionSource>;\n\
         @group(0) @binding(1) var<storage, read> p: array<PlacedCollider>;\n",
        &[collision::SNIPPET],
    )
    .into_owned()
}

fn validate(source: &str) {
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module(source))
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
}

#[test]
fn the_source_row_lies_where_its_rust_mirror_does() {
    let (members, size) = layout(&snippet_source(), "CollisionSource");
    assert_eq!(size as usize, std::mem::size_of::<CollisionSourceRow>());
    assert_eq!(size, SOURCE_WORDS * 4);
    let rust = [
        ("effects", std::mem::offset_of!(CollisionSourceRow, effects)),
        ("layers", std::mem::offset_of!(CollisionSourceRow, layers)),
        ("kind", std::mem::offset_of!(CollisionSourceRow, kind)),
        ("axis", std::mem::offset_of!(CollisionSourceRow, axis)),
        ("center", std::mem::offset_of!(CollisionSourceRow, center)),
        ("dims", std::mem::offset_of!(CollisionSourceRow, dims)),
        ("linear_velocity", std::mem::offset_of!(CollisionSourceRow, linear_velocity)),
        ("angular_velocity", std::mem::offset_of!(CollisionSourceRow, angular_velocity)),
    ];
    let wgsl: Vec<(String, usize)> = members.into_iter().map(|(n, o)| (n, o as usize)).collect();
    let rust: Vec<(String, usize)> = rust.iter().map(|(n, o)| (n.to_string(), *o)).collect();
    assert_eq!(wgsl, rust);
}

#[test]
fn the_placed_row_lies_where_its_rust_mirror_does() {
    let (members, size) = layout(&snippet_source(), "PlacedCollider");
    assert_eq!(size as usize, std::mem::size_of::<PlacedCollider>());
    assert_eq!(size, PLACED_WORDS * 4);
    let offset = |name: &str| {
        members
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no member `{name}`"))
            .1 as usize
    };
    assert_eq!(offset("inv0"), std::mem::offset_of!(PlacedCollider, inv));
    assert_eq!(offset("centre"), std::mem::offset_of!(PlacedCollider, centre));
    assert_eq!(offset("kind"), std::mem::offset_of!(PlacedCollider, kind));
    assert_eq!(offset("axis"), std::mem::offset_of!(PlacedCollider, axis));
    assert_eq!(offset("effects"), std::mem::offset_of!(PlacedCollider, effects));
    assert_eq!(offset("layers"), std::mem::offset_of!(PlacedCollider, layers));
    assert_eq!(offset("dims"), std::mem::offset_of!(PlacedCollider, dims));
    assert_eq!(
        offset("linear_velocity"),
        std::mem::offset_of!(PlacedCollider, linear_velocity)
    );
    assert_eq!(
        offset("angular_velocity"),
        std::mem::offset_of!(PlacedCollider, angular_velocity)
    );
}

/// Every WGSL constant of the snippet is the Rust constant of that name.
#[test]
fn the_snippets_constants_are_the_rust_ones() {
    let constant = |name: &str| -> u32 {
        let line = collision::SNIPPET
            .source
            .lines()
            .find(|l| l.starts_with(&format!("const {name}: u32 = ")))
            .unwrap_or_else(|| panic!("no `{name}`"));
        let value = line.split('=').nth(1).unwrap().trim().trim_end_matches(';');
        let value = value.trim_end_matches('u');
        match value.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).unwrap(),
            None => value.parse().unwrap(),
        }
    };
    let expected = [
        ("COLLISION_SOURCE_WORDS", SOURCE_WORDS),
        ("COLLISION_EFFECTS_WORD", collision::EFFECTS_WORD),
        ("COLLISION_SHAPE_NONE", shape::NONE),
        ("COLLISION_SHAPE_BOX", shape::BOX),
        ("COLLISION_SHAPE_SPHERE", shape::SPHERE),
        ("COLLISION_SHAPE_CAPSULE", shape::CAPSULE),
        ("COLLISION_SHAPE_CYLINDER", shape::CYLINDER),
        ("COLLISION_SHAPE_CONE", shape::CONE),
        ("COLLISION_SHAPE_LAST", shape::LAST),
        ("COLLISION_EFFECT_FLUIDS", effects::FLUIDS),
        ("COLLISION_EFFECT_LIQUID_SURFACES", effects::LIQUID_SURFACES),
        ("COLLISION_EFFECT_POINT_SIMULATIONS", effects::POINT_SIMULATIONS),
        ("COLLISION_EFFECT_SOUND", effects::SOUND),
        ("COLLISION_EFFECT_NAVIGATION", effects::NAVIGATION),
        ("COLLISION_EFFECT_ALL", effects::ALL),
    ];
    for (name, value) in expected {
        assert_eq!(constant(name), value, "{name}");
    }
}

/// The snippet's point tests validate in a consumer's shader.
#[test]
fn a_consumer_shader_validates() {
    let source = helio_core::shader::resolve_with(
        "//!use frame_collision\n\
         @group(0) @binding(0) var<storage, read> colliders: array<PlacedCollider>;\n\
         @group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;\n\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {\n\
             let c = colliders[id.x];\n\
             let p = vec3<f32>(f32(id.x), 0.0, 0.0);\n\
             if collision_applies(c.effects, COLLISION_EFFECT_FLUIDS) {\n\
                 out[id.x] = vec4<f32>(placed_collider_velocity(c, p), placed_collider_sdf(c, p));\n\
             }\n\
         }\n",
        &[collision::SNIPPET],
    );
    validate(&source);
}

/// The placement compiles as the row join builds it (its hooks after the
/// join's own shader).
#[test]
fn the_placement_validates_in_the_join() {
    validate(&helio_scene_join::placement_source(Some(&collision::PLACEMENT)));
}
