//!use frame_ray_stream
//!use frame_hash
//!use frame_light_samples
//!use frame_light_records
//!use frame_light_tree
// One batch's choice (`helio_pass_light_tree::LightChoosePass`): for each
// query, one record of the frame's light tree by importance, written into
// the query's row as the record's light id, its slot (`point`, until the
// sampler writes the point on the light) and the probability of the choice
// (`pdf`), for the record's sampler to evaluate. A query no light can reach
// keeps its cleared row. An "at" query (`light_query_is_at`) draws nothing:
// its row gets the light it names and the probability the tree's choice
// gives that light's record at its point (`light_tree_probability`), for the
// light's sampler to evaluate at the named point; a light no longer in the
// tree keeps its cleared row.

@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> queries: array<LightQuery>;
@group(0) @binding(2) var<storage, read_write> samples: array<LightSample>;
@group(0) @binding(3) var<storage, read> light_tree_nodes: array<LightTreeNode>;
@group(0) @binding(4) var<storage, read> light_tree_leaves: array<u32>;
@group(0) @binding(5) var<storage, read> light_tree_info: LightTreeInfo;

@compute @workgroup_size(RAY_STREAM_GROUP)
fn choose(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count { return; }
    let q = queries[row];
    if light_query_is_at(q) {
        let light = light_query_at_light(q);
        let sampler = light_id_sampler(light);
        if sampler == 0u || sampler > 15u { return; }
        let record = light_tree_record(sampler, light_id_local(light));
        if record >= light_tree_info.records { return; }
        // The slot's leaf must hold that light (a sampler not in this frame,
        // or an id past its slots, lands on another's).
        let leaf = light_tree_leaves[record];
        if leaf == LIGHT_TREE_NONE || light_tree_nodes[leaf].first != light { return; }
        samples[row] = LightSample(vec3<f32>(0.0), 0.0, 0u, light_tree_probability(q, record), record, light);
        return;
    }
    let c = light_tree_choose(q);
    if c.light == 0u { return; }
    samples[row] = LightSample(vec3<f32>(0.0), 0.0, 0u, c.probability, c.record, c.light);
}
