// The frame's placement of collision sources (`collision::PLACEMENT`, a
// `helio_scene_join::Placement`; compiled after `collision.wgsl`): a source
// row at its owner's transform, written as a `PlacedCollider` (32 words).

// Rows of an unknown or absent shape place nothing.
fn placement_placed(row: u32) -> bool {
    return collision_shape_known(sources[source_base(row) + 2u]);
}

fn placement_write_row(row: u32, slot: u32, output: u32) -> bool {
    var words: array<u32, 20>;
    let base = source_base(row);
    for (var i = 0u; i < COLLISION_SOURCE_WORDS; i++) {
        words[i] = sources[base + i];
    }
    let source = collision_source_from_words(words);
    let t = transforms[owners[row].owner_index];
    let r = object_rotation(t);
    let origin = placed_position(t);
    let offset = source.center.xyz;
    // Row `i` of the frame-to-local map: the owner's axis `i`. Physics places
    // a collider at its owner's position and rotation, never its scale, so
    // the shape here is the one bodies collide with.
    for (var i = 0u; i < 3u; i++) {
        let axis = r[i];
        rows_out[output + i * 4u] = bitcast<u32>(axis.x);
        rows_out[output + i * 4u + 1u] = bitcast<u32>(axis.y);
        rows_out[output + i * 4u + 2u] = bitcast<u32>(axis.z);
        rows_out[output + i * 4u + 3u] = bitcast<u32>(-(dot(axis, origin) + offset[i]));
    }
    let centre = origin + r * offset;
    rows_out[output + 12u] = bitcast<u32>(centre.x);
    rows_out[output + 13u] = bitcast<u32>(centre.y);
    rows_out[output + 14u] = bitcast<u32>(centre.z);
    rows_out[output + 15u] = 0u;
    rows_out[output + 16u] = source.kind;
    rows_out[output + 17u] = source.axis;
    rows_out[output + 18u] = source.effects;
    rows_out[output + 19u] = source.layers;
    // Dimensions, then both velocities: world axes are the frame's, so they
    // are copied as they are.
    for (var i = 0u; i < 3u; i++) {
        rows_out[output + 20u + i] = words[8u + i];
        rows_out[output + 24u + i] = words[12u + i];
        rows_out[output + 28u + i] = words[16u + i];
    }
    rows_out[output + 23u] = 0u;
    rows_out[output + 27u] = 0u;
    rows_out[output + 31u] = 0u;
    return true;
}
