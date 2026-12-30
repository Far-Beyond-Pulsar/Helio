//! The collision source contract: the WGSL structs lie where their Rust
//! mirrors do, the snippet's constants are the Rust ones, and the frame's
//! placement compiles as the row join builds it and scales what follows its
//! owner.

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
    layouter
        .update(module.to_ctx())
        .expect("the module lays out");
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
        (
            "linear_velocity",
            std::mem::offset_of!(CollisionSourceRow, linear_velocity),
        ),
        (
            "angular_velocity",
            std::mem::offset_of!(CollisionSourceRow, angular_velocity),
        ),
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
    assert_eq!(
        offset("centre"),
        std::mem::offset_of!(PlacedCollider, centre)
    );
    assert_eq!(offset("kind"), std::mem::offset_of!(PlacedCollider, kind));
    assert_eq!(offset("axis"), std::mem::offset_of!(PlacedCollider, axis));
    assert_eq!(
        offset("effects"),
        std::mem::offset_of!(PlacedCollider, effects)
    );
    assert_eq!(
        offset("layers"),
        std::mem::offset_of!(PlacedCollider, layers)
    );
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
        (
            "COLLISION_EFFECT_POINT_SIMULATIONS",
            effects::POINT_SIMULATIONS,
        ),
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
    validate(&helio_scene_join::placement_source(Some(
        &collision::PLACEMENT,
    )));
}

/// Each row placed by the frame's placement at an owner of the place, YXZ
/// turn in degrees and scale beside it. Runs on a real device; `None` without
/// one.
fn placed(rows: &[(CollisionSourceRow, [[f32; 3]; 3])]) -> Option<Vec<PlacedCollider>> {
    use wgpu::util::DeviceExt;
    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })?;
    // The join's own shader, with an entry that places every row.
    let source = helio_scene_join::placement_source(Some(&collision::PLACEMENT))
        + "\n@compute @workgroup_size(1)\n\
           fn place_all(@builtin(global_invocation_id) id: vec3<u32>) {\n\
               placement_write_row(id.x, id.x, id.x * 32u);\n\
           }\n";
    #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("place_all"),
        compilation_options: Default::default(),
        cache: None,
    });
    let owners: Vec<[u32; 3]> = (0..rows.len() as u32).map(|i| [i, 0, 1]).collect();
    // `ObjectTransform`: the position's high and low part, the turn, the scale.
    let transforms: Vec<[[f32; 3]; 4]> = rows
        .iter()
        .map(|&(_, [position, turn, scale])| [position, [0.0; 3], turn, scale])
        .collect();
    let sources: Vec<CollisionSourceRow> = rows.iter().map(|(row, _)| *row).collect();
    let size = rows.len() as u64 * u64::from(PLACED_WORDS) * 4;
    let buffer = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let input = wgpu::BufferUsages::STORAGE;
    // `JoinUniforms`: of it, the placement reads the words of a source row and
    // the frame's origin, here 0 with the 1 its high part ends in.
    let mut uniforms = [0u32; 20];
    (uniforms[1], uniforms[15]) = (SOURCE_WORDS, 1.0f32.to_bits());
    let uniforms = buffer(bytemuck::cast_slice(&uniforms), wgpu::BufferUsages::UNIFORM);
    let owners = buffer(bytemuck::cast_slice(&owners), input);
    let transforms = buffer(bytemuck::cast_slice(transforms.as_flattened()), input);
    let sources = buffer(bytemuck::cast_slice(&sources), input);
    let out = buffer(
        &vec![0; size as usize],
        input | wgpu::BufferUsages::COPY_SRC,
    );
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let entries = [
        (0, &uniforms),
        (1, &owners),
        (4, &transforms),
        (5, &sources),
        (6, &out),
    ]
    .map(|(binding, buffer)| wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(rows.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().expect("mapped");
    Some(bytemuck::cast_slice(&mapped).to_vec())
}

fn row(kind: u32, axis: u32, unit: f32, dims: [f32; 3]) -> CollisionSourceRow {
    CollisionSourceRow {
        effects: effects::ALL,
        kind,
        axis,
        center: [1.0, 2.0, 3.0, unit],
        dims: [dims[0], dims[1], dims[2], 0.0],
        ..Default::default()
    }
}

/// A row in metres is placed as it is; one in its owner's units grows as the
/// simulated shape does.
#[test]
fn a_row_follows_its_owners_scale_only_when_it_says_so() {
    let (metres, follows) = (collision::METRES, collision::OWNER_SCALE);
    let cases = [
        (shape::BOX, 1, metres, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
        (shape::BOX, 1, follows, [1.0, 2.0, 3.0], [2.0, 10.0, 9.0]),
        (shape::SPHERE, 1, follows, [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]),
        (
            shape::CYLINDER,
            1,
            follows,
            [1.0, 2.0, 0.0],
            [3.0, 10.0, 0.0],
        ),
        (shape::CONE, 0, follows, [1.0, 2.0, 0.0], [5.0, 4.0, 0.0]),
        // 4 m from tip to tip, five times that, less the caps.
        (
            shape::CAPSULE,
            1,
            follows,
            [1.0, 2.0, 0.0],
            [3.0, 14.0, 0.0],
        ),
        // Too wide for its length: a ball.
        (shape::CAPSULE, 0, follows, [1.0, 2.0, 0.0], [5.0, 0.0, 0.0]),
    ];
    let owner = [[10.0, 0.0, 0.0], [0.0; 3], [2.0, -5.0, 3.0]];
    let rows = cases.map(|(kind, axis, unit, dims, _)| (row(kind, axis, unit, dims), owner));
    let Some(found) = placed(&rows) else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    for ((kind, _, unit, _, [x, y, z]), found) in cases.into_iter().zip(found) {
        assert_eq!(found.dims, [x, y, z, 0.0], "kind {kind}");
        let centre = if unit == metres {
            [11.0, 2.0, 3.0]
        } else {
            [12.0, -10.0, 9.0]
        };
        assert_eq!(found.centre[..3], centre, "kind {kind}");
        assert_eq!(found.local(centre), [0.0; 3], "kind {kind}");
    }
}

/// The apex of a cone (at `+length / 2` along its axis in its local space) is
/// where the owner's mirror takes it; other shapes keep the owner's axes.
#[test]
fn a_mirrored_owner_turns_a_cone_over() {
    let follows = collision::OWNER_SCALE;
    let owner = |scale| [[0.0; 3], [0.0; 3], scale];
    let cone = row(shape::CONE, 1, follows, [1.0, 2.0, 0.0]);
    let metres = row(shape::CONE, 1, collision::METRES, [1.0, 2.0, 0.0]);
    let block = row(shape::BOX, 1, follows, [1.0, 1.0, 1.0]);
    let rows = [
        (cone, owner([1.0, -2.0, 1.0])),
        (cone, owner([-1.0, 2.0, 1.0])),
        (metres, owner([1.0, -2.0, 1.0])),
        (block, owner([1.0, -2.0, 1.0])),
    ];
    let Some(found) = placed(&rows) else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let above = [
        ([1.0, -4.0 + 0.5, 3.0], -0.5),
        ([-1.0, 4.0 + 0.5, 3.0], 0.5),
        ([1.0, 2.0 + 0.5, 3.0], 0.5),
        ([1.0, -4.0 + 0.5, 3.0], 0.5),
    ];
    for (i, (found, (point, height))) in found.iter().zip(above).enumerate() {
        assert_eq!(found.local(point), [0.0, height, 0.0], "row {i}");
    }
}
