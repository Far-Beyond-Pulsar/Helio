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
// keeps its cleared row.

@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> queries: array<LightQuery>;
@group(0) @binding(2) var<storage, read_write> samples: array<LightSample>;
@group(0) @binding(3) var<storage, read> light_tree_nodes: array<LightTreeNode>;
@group(0) @binding(4) var<storage, read> light_tree_leaves: array<u32>;
@group(0) @binding(5) var<storage, read> light_tree_info: LightTreeInfo;

@compute @workgroup_size(RAY_STREAM_GROUP)
fn choose(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= header.count { return; }
    let c = light_tree_choose(queries[id.x]);
    if c.light == 0u { return; }
    samples[id.x] = LightSample(vec3<f32>(0.0), 0.0, 0u, c.probability, c.record, c.light);
}
