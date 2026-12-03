//!use frame_ray_stream
//!use frame_light_samples
//!use frame_light_evaluate

// One batch's light samples (`helio_pass_light_tree::LightSamplePass`):
// evaluates each query over the frame's composed light-evaluation group
// (`//!use frame_light_evaluate`, `@group(1)`) by calling
// `light_evaluate_sample(q)` (the tree's choice + the owning sampler's draw,
// or for an "at" query the tree's probability + the sampler's "at" answer).
// Any post-pass a sampler registers (`LightSampler::resolve`: emitters' exact
// textured emission) runs over the resulting batch afterward.

@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> queries: array<LightQuery>;
@group(0) @binding(2) var<storage, read_write> samples: array<LightSample>;

@compute @workgroup_size(RAY_STREAM_GROUP)
fn sample_batch(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count { return; }
    samples[row] = light_evaluate_sample(queries[row]);
}
