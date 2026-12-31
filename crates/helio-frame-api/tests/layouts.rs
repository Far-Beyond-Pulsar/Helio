//! The frame's WGSL contracts have the sizes their Rust constants promise:
//! a consumer sizes and binds the buffers by the constants, a shader reads
//! them by the structs.

use helio_frame_api::lighting::sky::{SKY_FRAME_BYTES, SKY_SNIPPET};

/// Byte size of struct `name` in `source` (naga's WGSL layout).
fn struct_size(source: &str, name: &str) -> u64 {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let mut layouter = naga::proc::Layouter::default();
    layouter
        .update(module.to_ctx())
        .expect("the module lays out");
    let (handle, _) = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("no struct `{name}`"));
    u64::from(layouter[handle].size)
}

#[test]
fn the_sky_frame_has_its_contract_size() {
    let source = helio_core::shader::resolve_with(
        "//!use frame_sky\n@group(0) @binding(0) var<storage, read> sky_frame: SkyFrame;\n",
        &[SKY_SNIPPET],
    );
    assert_eq!(struct_size(&source, "SkyFrame"), SKY_FRAME_BYTES);
}

#[test]
fn the_sun_transmittance_frame_has_its_contract_size() {
    use helio_frame_api::lighting::sun_transmittance::{
        FRAME_BYTES, HAZE_BYTES, MAPS_BYTES, SNIPPET, WRITER_SNIPPET,
    };
    // With the writers' part, which validates beside the readers'.
    let source = helio_core::shader::resolve_with(
        "//!use sun_transmittance\n//!use sun_transmittance_writer\n\
         @group(0) @binding(0) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;\n\
         @group(0) @binding(1) var sun_transmittance_map: texture_2d<f32>;\n",
        &[SNIPPET, WRITER_SNIPPET],
    );
    assert_eq!(struct_size(&source, "SunTransmittanceFrame"), FRAME_BYTES);
    assert_eq!(struct_size(&source, "SunMaps"), MAPS_BYTES);
    assert_eq!(struct_size(&source, "SunHaze"), HAZE_BYTES);
}

/// The sky tables' WGSL dimensions are the ones their Rust constants size
/// the buffers and textures by.
#[test]
fn the_sky_tables_have_their_contract_sizes() {
    use helio_frame_api::lighting::sky::{
        SKY_RADIANCE_SIZE, SKY_TABLE_BYTES, SKY_TABLE_ENTRIES, SKY_VIEW_SIZE,
    };
    let constant = |name: &str| -> u64 {
        let line = SKY_SNIPPET
            .source
            .lines()
            .find(|l| l.starts_with(&format!("const {name}: u32 = ")))
            .unwrap_or_else(|| panic!("no `{name}`"));
        line.split('=')
            .nth(1)
            .unwrap()
            .trim()
            .trim_end_matches(';')
            .trim_end_matches('u')
            .parse()
            .unwrap()
    };
    let entries = constant("SKY_TABLE_R") * constant("SKY_TABLE_MU");
    assert_eq!(entries, SKY_TABLE_ENTRIES);
    assert_eq!(SKY_TABLE_BYTES, entries * constant("SKY_TABLE_COEFFS") * 16);
    assert_eq!(
        SKY_RADIANCE_SIZE.map(u64::from),
        [
            constant("SKY_RADIANCE_AZIMUTH"),
            constant("SKY_RADIANCE_ZENITH"),
            entries
        ]
    );
    let view = SKY_SNIPPET
        .source
        .lines()
        .find(|l| l.starts_with("const SKY_VIEW_SIZE: vec2<f32> = "))
        .expect("no `SKY_VIEW_SIZE`");
    assert!(
        view.contains(&format!(
            "vec2<f32>({}.0, {}.0)",
            SKY_VIEW_SIZE[0], SKY_VIEW_SIZE[1]
        )),
        "{view} against {SKY_VIEW_SIZE:?}"
    );
}

/// Parses and validates `source` (types, packing builtins).
fn validate(source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
}

/// The ray stream's rows are the sizes their Rust mirrors are
/// (`helio_frame_api::rays::stream`), and a surface goes to a row and back
/// through the frame's `SurfaceData`.
#[test]
fn the_ray_stream_rows_have_their_contract_sizes() {
    use helio_frame_api::gbuffer::SURFACE_SNIPPET;
    use helio_frame_api::rays::stream::{
        SceneHit, SceneRay, SceneSurface, StreamHeader, SNIPPET, SURFACE_SNIPPET as ROWS,
    };
    let source = helio_core::shader::resolve_with(
        "//!use frame_ray_stream
         //!use frame_ray_surface
         //!use frame_surface
         @group(0) @binding(0) var<storage, read> header: RayStreamHeader;
         @group(0) @binding(1) var<storage, read> rays: array<SceneRay>;
         @group(0) @binding(2) var<storage, read_write> hits: array<SceneHit>;
         @group(0) @binding(3) var<storage, read_write> surfaces: array<SceneSurface>;
         @compute @workgroup_size(RAY_STREAM_GROUP)
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {
             let i = ray_stream_row(id);
             if i >= header.count { return; }
             var ray = rays[i];
             ray.cone = scene_ray_cone(scene_ray_width(ray), scene_ray_spread(ray), RAY_MASK_ALL);
             if !scene_ray_sees_space(ray, 3u) { ray.cone = scene_cone_in_space(ray.cone, scene_space_of_slot(0u)); }
             if scene_ray_space(ray) == SCENE_SPACE_ANY { return; }
             let reach = scene_hit_reach(ray, hits[i]);
             let n = scene_unpack_unit(scene_pack_unit(ray.dir));
             hits[i] = scene_nearest(1u, reach, false, scene_ray_mask(ray), 0u, 0u);
             var asked = scene_occlusion_ask(scene_occlusion_light(hits[i]), scene_hit_origin(hits[i]));
             if scene_hit_origin(asked) == SCENE_ORIGIN_SURFACE { ray.origin += ray.dir * scene_surface_offset(ray.origin, scene_ray_width(ray)); }
             hits[i] = scene_occlusion(asked, vec3<f32>(scene_ray_footprint(ray, reach)));
             if !scene_occlusion_far_answered(hits[i]) { hits[i] = scene_occlusion_far(hits[i], vec3<f32>(0.5)); }
             let blocker_d = scene_occlusion_distance(hits[i]);
             let s = surface_with_transmission(surface_data(vec3<f32>(0.5), n, 1.0, 0.0, scene_unpack_radiance(scene_pack_radiance(n))), vec3<f32>(0.25 + blocker_d * 0.0));
             surfaces[i] = scene_surface_pack(s, n);
             let back = scene_surface_unpack(surfaces[i]);
             surfaces[i].face = scene_pack_unit(scene_surface_face(surfaces[i]) + surface_transmission(back));
             surfaces[i].way = scene_stopped(surfaces[i].way, scene_way_through(hits[i], surfaces[i]));
         }
",
        &[SNIPPET, ROWS, SURFACE_SNIPPET],
    );
    assert_eq!(struct_size(&source, "RayStreamHeader"), StreamHeader::BYTES);
    // The dispatch's wrap is the Rust one.
    let wrap = format!(
        "const RAY_STREAM_ROW_GROUPS: u32 = {}u;",
        helio_frame_api::rays::stream::ROW_GROUPS
    );
    assert!(SNIPPET.source.contains(&wrap), "{wrap}");
    assert_eq!(struct_size(&source, "SceneRay"), SceneRay::BYTES);
    assert_eq!(struct_size(&source, "SceneHit"), SceneHit::BYTES);
    assert_eq!(struct_size(&source, "SceneSurface"), SceneSurface::BYTES);
    validate(&source);
}

/// A dispatch over rows wraps into y past `ROW_GROUPS` workgroups, so a
/// stream or a batch of any count (a ray a pixel at 4K is 8.3 M rows) is
/// dispatched within the API's 65,535 workgroups a dimension, every row
/// covered: what `StreamHeader::of` writes and `ray_stream_groups` computes.
#[test]
fn a_dispatch_covers_its_rows_past_the_widest_x() {
    use helio_frame_api::rays::stream::{groups, StreamHeader, GROUP, ROW_GROUPS};
    let wide = ROW_GROUPS * GROUP;
    assert_eq!(StreamHeader::of(0).groups, [0, 1, 1]);
    assert_eq!(StreamHeader::of(65).groups, [2, 1, 1]);
    assert_eq!(StreamHeader::of(wide).groups, [ROW_GROUPS, 1, 1]);
    assert_eq!(StreamHeader::of(wide + 1).groups, [ROW_GROUPS, 2, 1]);
    assert_eq!(StreamHeader::of(8_294_400).groups, [ROW_GROUPS, 4, 1]);
    for count in [
        1,
        63,
        64,
        wide - 1,
        wide,
        wide + 1,
        3 * wide + 5,
        u32::MAX / 2,
    ] {
        let [x, y, z] = groups(count);
        assert!(x <= 65_535 && y <= 65_535 && z == 1, "{count}");
        // Every row has an invocation, and a row of y is `wide` rows.
        assert!(u64::from(x) * u64::from(y) * u64::from(GROUP) >= u64::from(count));
        assert!(y == 1 || x == ROW_GROUPS);
    }
}

/// The G-buffer's encoding of a surface: a drawer's output and a lighting
/// model's decode validate against the frame's targets.
#[test]
fn the_gbuffer_encodes_and_decodes_a_surface() {
    use helio_frame_api::gbuffer::{OUTPUT_SNIPPET, SURFACE_SNIPPET};
    let source = helio_core::shader::resolve_with(
        "//!use gbuffer_output
         //!use frame_surface
         @group(0) @binding(0) var albedo: texture_2d<f32>;
         @fragment
         fn main(@builtin(position) p: vec4<f32>) -> GBufferOutput {
             let t = textureLoad(albedo, vec2<i32>(p.xy), 0);
             let s = gbuffer_surface_at(GBufferSurfaceTexels(t, 1u, t, 2u, vec2<u32>(3u), 4u));
             return gbuffer_output(s, vec2<f32>(-1.0), vec4<f32>(0.0));
         }
         @fragment
         fn with_depth(@builtin(position) p: vec4<f32>) -> GBufferDepthOutput {
             let s = surface_data(vec3<f32>(0.5), vec3<f32>(0.0, 1.0, 0.0), 0.5, 0.0, vec3<f32>(0.0));
             return gbuffer_depth_output(s, vec2<f32>(-1.0), vec4<f32>(0.0), 0.5);
         }
",
        &[OUTPUT_SNIPPET, SURFACE_SNIPPET],
    );
    validate(&source);
}

/// The light contract's rows are the sizes their Rust mirrors are, and a
/// sampler, a consumer and a reader of the tree written against the
/// snippets validate: a test sampler's record and its evaluation of the row
/// the tree chose, a consumer's read, the tree's choice and probability.
#[test]
fn the_light_sample_rows_have_their_contract_sizes() {
    use helio_frame_api::rays::light_samples::{
        LightPdfQuery, LightQuery, LightRecord, LightSample, LightTreeInfo, LightTreeNode,
        RECORDS_SNIPPET, SNIPPET, TREE_SNIPPET,
    };
    use helio_frame_api::rays::stream::SNIPPET as STREAM;
    let source = helio_core::shader::resolve_with(
        "//!use frame_ray_stream
         //!use frame_hash
         //!use frame_light_samples
         //!use frame_light_records
         //!use frame_light_tree
         @group(0) @binding(0) var<storage, read> header: RayStreamHeader;
         @group(0) @binding(1) var<storage, read> queries: array<LightQuery>;
         @group(0) @binding(2) var<storage, read_write> samples: array<LightSample>;
         @group(0) @binding(3) var<storage, read_write> records: array<LightRecord>;
         @group(0) @binding(4) var<storage, read> pdf_queries: array<LightPdfQuery>;
         @group(0) @binding(5) var<storage, read_write> densities: array<f32>;
         @group(1) @binding(0) var<storage, read> light_tree_nodes: array<LightTreeNode>;
         @group(1) @binding(1) var<storage, read> light_tree_leaves: array<u32>;
         @group(1) @binding(2) var<storage, read> light_tree_info: LightTreeInfo;
         // A point light's record: at (0, 4, 0), omnidirectional.
         @compute @workgroup_size(RAY_STREAM_GROUP)
         fn publish(@builtin(global_invocation_id) id: vec3<u32>) {
             let i = ray_stream_row(id);
             let at = vec3<f32>(0.0, 4.0, 0.0);
             records[0] = LightRecord(at, 100.0, at, 10.0, scene_pack_unit(vec3<f32>(0.0, -1.0, 0.0)), light_record_cones(-1.0, 0.0), light_id(1u, 0u), light_record_info(LIGHT_RECORD_DELTA, 0u));
         }
         @compute @workgroup_size(RAY_STREAM_GROUP)
         fn choose(@builtin(global_invocation_id) id: vec3<u32>) {
             let i = ray_stream_row(id);
             if i >= header.count { return; }
             let c = light_tree_choose(queries[i]);
             var draw = light_box_draw(0.5, queries[i].pick);
             let b = light_tree_choose_box(light_tree_box(queries[i].position - vec3<f32>(1.0), queries[i].position + vec3<f32>(1.0)), queries[i].space, &draw);
             samples[i] = LightSample(vec3<f32>(b.probability), 0.0, 0u, c.probability, c.record, c.light);
         }
         @compute @workgroup_size(RAY_STREAM_GROUP)
         fn evaluate(@builtin(global_invocation_id) id: vec3<u32>) {
             let i = ray_stream_row(id);
             if i >= header.count { return; }
             let q = queries[i];
             let row = samples[i];
             if light_id_sampler(row.light) != 1u { return; }
             let to = vec3<f32>(0.0, 4.0, 0.0) - q.position;
             let d = length(to);
             samples[i] = light_sample_of(row.light, row.pdf, vec3<f32>(100.0) / (d * d), to / d, d, 0.0, 0u);
         }
         @compute @workgroup_size(RAY_STREAM_GROUP)
         fn consume(@builtin(global_invocation_id) id: vec3<u32>) {
             let i = ray_stream_row(id);
             let s = samples[i];
             if !light_sample_found(s) { return; }
             let q = light_query_point(vec3<f32>(0.0), 0.01, light_sample_dir(s), false, light_query_position_uniforms(queries[i]), 7u, SCENE_SPACE_ANY);
             var out = s;
             out.radiance = light_sample_radiance(s) * light_sample_pdf(s) * light_sample_distance(s) * f32(q.space);
             samples[i] = out;
         }
         // A kept sample's point asked again at another receiver, and its
         // answer.
         @compute @workgroup_size(RAY_STREAM_GROUP)
         fn ask_at(@builtin(global_invocation_id) id: vec3<u32>) {
             let i = ray_stream_row(id);
             let s = samples[i];
             let q = light_query_at(vec3<f32>(1.0), 0.0, vec3<f32>(0.0, 1.0, 0.0), false, light_sample_light(s), light_sample_point(s), SCENE_SPACE_ANY);
             if light_query_is_at(q) && light_query_at_light(q) == s.light && light_query_at_point(q) == s.point {
                 samples[i] = light_sample_at(q, vec3<f32>(1.0), vec3<f32>(0.0, 1.0, 0.0), 2.0);
             }
         }
         @compute @workgroup_size(RAY_STREAM_GROUP)
         fn density(@builtin(global_invocation_id) id: vec3<u32>) {
             let i = ray_stream_row(id);
             let q = light_pdf_query_point(pdf_queries[i]);
             densities[i] = light_tree_probability(q, light_tree_record(1u, 0u));
         }
",
        &[
            STREAM,
            helio_frame_api::sampling::HASH_SNIPPET,
            SNIPPET,
            RECORDS_SNIPPET,
            TREE_SNIPPET,
        ],
    );
    assert_eq!(struct_size(&source, "LightQuery"), LightQuery::BYTES);
    assert_eq!(struct_size(&source, "LightSample"), LightSample::BYTES);
    assert_eq!(struct_size(&source, "LightRecord"), LightRecord::BYTES);
    assert_eq!(struct_size(&source, "LightTreeNode"), LightTreeNode::BYTES);
    assert_eq!(struct_size(&source, "LightTreeInfo"), LightTreeInfo::BYTES);
    assert_eq!(struct_size(&source, "LightPdfQuery"), LightPdfQuery::BYTES);
    // The query's flags are the contract's.
    for (name, value) in [
        (
            "LIGHT_QUERY_ANY_SIDE",
            helio_frame_api::rays::light_samples::QUERY_ANY_SIDE,
        ),
        (
            "LIGHT_QUERY_AT",
            helio_frame_api::rays::light_samples::QUERY_AT,
        ),
        (
            "LIGHT_QUERY_NO_DIRECT_INFINITE",
            helio_frame_api::rays::light_samples::QUERY_NO_DIRECT_INFINITE,
        ),
    ] {
        assert!(
            source.contains(&format!("const {name}: u32 = 0x{value:08x}u;")),
            "{name} is {value:#x} in WGSL"
        );
    }
    assert!(source.contains(&format!(
        "const LIGHT_RECORD_DIRECT_INFINITE: u32 = {}u;",
        helio_frame_api::rays::light_samples::RECORD_DIRECT_INFINITE
    )));
    validate(&source);
}

/// A sampler's bottom-level tree reader validates against the snippets: a
/// descent, a probability walk, a node taken to the frame; and a consumer's
/// multiple importance sampling (a density question of its query, which
/// samplers its rays meet, the two heuristics).
#[test]
fn a_bottom_tree_reader_and_a_weighing_consumer_validate() {
    use helio_frame_api::rays::light_samples::{
        BOTTOM_SNIPPET, RECORDS_SNIPPET, SNIPPET, TREE_SNIPPET,
    };
    use helio_frame_api::rays::stream::SNIPPET as STREAM;
    let source = helio_core::shader::resolve_with(
        "//!use frame_ray_stream
         //!use frame_hash
         //!use frame_light_samples
         //!use frame_light_records
         //!use frame_light_tree
         //!use frame_light_bottom
         @group(0) @binding(0) var<storage, read> queries: array<LightQuery>;
         @group(0) @binding(1) var<storage, read_write> samples: array<LightSample>;
         @group(0) @binding(2) var<storage, read_write> asked: array<LightPdfQuery>;
         @group(0) @binding(3) var<storage, read_write> out: array<f32>;
         @group(1) @binding(0) var<storage, read> light_tree_nodes: array<LightTreeNode>;
         @group(1) @binding(1) var<storage, read> light_tree_leaves: array<u32>;
         @group(1) @binding(2) var<storage, read> light_tree_info: LightTreeInfo;
         @group(2) @binding(0) var<storage, read> light_bottom_nodes: array<LightTreeNode>;
         @group(2) @binding(1) var<storage, read> light_bottom_leaves: array<u32>;
         @compute @workgroup_size(RAY_STREAM_GROUP)
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {
             let i = ray_stream_row(id);
             let q = queries[i];
             let t = LightBottomTree(0u, 0u, 0u, 0u);
             let x = LightBottomTransform(array<vec4<f32>, 3>(vec4<f32>(2.0, 0.0, 0.0, 1.0), vec4<f32>(0.0, 2.0, 0.0, 0.0), vec4<f32>(0.0, 0.0, 2.0, 0.0)));
             let c = light_bottom_choose(q, t, x);
             let p = light_bottom_probability(q, t, x, c.record);
             let n = light_bottom_in_frame(light_bottom_nodes[0], x);
             asked[i] = light_pdf_query_of(q, i);
             let met = light_sample_met(samples[i], 6u);
             out[i] = p * c.probability * n.power * light_bottom_area_scale(x)
                 + light_mis_balance(1.0, 2.0) + light_mis_power(0.0, 1.0) + select(0.0, 1.0, met && light_bottom_keeps_angles(x));
         }
",
        &[
            STREAM,
            helio_frame_api::sampling::HASH_SNIPPET,
            SNIPPET,
            RECORDS_SNIPPET,
            TREE_SNIPPET,
            BOTTOM_SNIPPET,
        ],
    );
    validate(&source);
}

/// The radiance cache's rows are the sizes their Rust mirrors are, and a
/// reader's read and mark validate (a probe or a pixel with a hit).
#[test]
fn the_radiance_cache_rows_have_their_contract_sizes() {
    use helio_frame_api::rays::radiance_cache::{
        RadianceCacheEntry, RadianceCacheFrame, RadianceCacheKey, RadianceCacheSlot, SNIPPET,
    };
    use helio_frame_api::rays::stream::SNIPPET as STREAM;
    let source = helio_core::shader::resolve_with(
        "//!use frame_ray_stream
         //!use frame_radiance_cache
         //!use frame_surface_stops
         @group(0) @binding(0) var<uniform> radiance_cache_frame: RadianceCacheFrame;
         @group(0) @binding(1) var<storage, read_write> radiance_cache_slots: array<RadianceCacheSlot>;
         @group(0) @binding(2) var<storage, read_write> radiance_cache_entries: array<RadianceCacheEntry>;
         @group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;
         @compute @workgroup_size(64)
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {
             let p = vec3<f32>(f32(id.x), 1.0, 2.0);
             let n = vec3<f32>(0.0, 1.0, 0.0);
             let e = radiance_cache_read(p, n, SCENE_SPACE_ANY, 0.0, false);
             radiance_cache_mark(p, n, SCENE_SPACE_ANY, 0.0, false);
             let m = radiance_cache_read_mark(p, n, SCENE_SPACE_ANY, 1.0, true);
             let at = radiance_cache_entry_point(radiance_cache_entries[id.x]);
             out[id.x] = vec4<f32>(e.direct + e.indirect + m.direct + at, select(0.0, 1.0, e.found) + f32(e.level) * radiance_cache_size(e.level));
         }
",
        &[
            STREAM,
            SNIPPET,
            helio_frame_api::history::SURFACE_STOPS_SNIPPET,
        ],
    );
    assert_eq!(
        struct_size(&source, "RadianceCacheFrame"),
        RadianceCacheFrame::BYTES
    );
    assert_eq!(
        struct_size(&source, "RadianceCacheSlot"),
        RadianceCacheSlot::BYTES
    );
    assert_eq!(
        struct_size(&source, "RadianceCacheKey"),
        std::mem::size_of::<RadianceCacheKey>() as u64
    );
    assert_eq!(
        struct_size(&source, "RadianceCacheEntry"),
        RadianceCacheEntry::BYTES
    );
    validate(&source);
}

/// The history's reprojection uniform is the size its Rust mirror is, and
/// the history and irradiance snippets validate with what they decode.
#[test]
fn the_history_and_denoise_contracts_have_their_sizes() {
    use helio_frame_api::denoise::{IRRADIANCE_SNIPPET, VISIBILITY_SNIPPET};
    use helio_frame_api::history::{HistoryReprojection, SNIPPET};
    let source = helio_core::shader::resolve_with(
        "//!use helio_prelude
         //!use frame_history
         //!use frame_denoise_irradiance
         //!use frame_denoise_visibility
         @group(0) @binding(0) var<uniform> history: HistoryReprojection;
         @group(0) @binding(1) var pixels: texture_2d<f32>;
         @group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;
         @compute @workgroup_size(8, 8)
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {
             let r = history_reproject(history, vec2<f32>(0.5), 0.25);
             let p = history_pixel(textureLoad(pixels, vec2<i32>(id.xy), 0), id.xy);
             let t = history_taps(p);
             let at = history_tap(t, 3u);
             var input: DenoiseIrradianceInput;
             input = denoise_irradiance_add(input, vec3<f32>(1.0), vec3<f32>(0.0, 0.0, 1.0));
             let l = denoise_irradiance_linear(input.signal0, input.signal1, vec3<f32>(0.0, 0.0, 1.0));
             let e = denoise_irradiance(vec4<f32>(l.x, 0.0, 0.0, 0.0), vec4<f32>(l.yzw, 0.0), vec3<f32>(0.0, 1.0, 0.0))
                 + denoise_irradiance_input(input.signal0, input.signal1, vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0));
             let vis = denoise_visibility(vec4<f32>(0.5, 1.0, 0.25, DENOISE_VISIBILITY_MISS))
                 + denoise_visibility(DENOISE_VISIBILITY_NONE);
             let px = denoise_traced_pixel(id.xy / 4u, 7u, 4u, vec2<u32>(64u));
             out[id.x] = vec4<f32>(r.xy + vec2<f32>(at) + vec2<f32>(px), history_taps_weight(t), e.x + vis.x);
         }
",
        &[SNIPPET, IRRADIANCE_SNIPPET, VISIBILITY_SNIPPET],
    );
    validate(&source);
    assert_eq!(
        struct_size(&source, "HistoryReprojection"),
        HistoryReprojection::BYTES
    );
}

/// The sampling snippets' constants are the contract's, and a shader that
/// binds the masks under the snippet's names validates with every function
/// of both.
#[test]
fn the_sampling_masks_have_their_contract_sizes() {
    use helio_frame_api::sampling::{FRAMES, HASH_SNIPPET, SIZE, SNIPPET, VERSION};
    let constant = |name: &str| -> u32 {
        let line = SNIPPET
            .source
            .lines()
            .find(|l| l.starts_with(&format!("const {name}: u32 = ")))
            .unwrap_or_else(|| panic!("no `{name}`"));
        line.split('=')
            .nth(1)
            .unwrap()
            .trim()
            .trim_end_matches(';')
            .trim_end_matches('u')
            .parse()
            .unwrap()
    };
    assert_eq!(constant("FRAME_SAMPLING_SIZE"), SIZE);
    assert_eq!(constant("FRAME_SAMPLING_FRAMES"), FRAMES);
    assert_eq!(constant("FRAME_SAMPLING_VERSION"), VERSION);
    validate(&helio_core::shader::resolve_with(
        "//!use frame_hash\n//!use frame_sampling\n\
         @group(0) @binding(0) var frame_sampling_scalar: texture_2d_array<u32>;\n\
         @group(0) @binding(1) var frame_sampling_vec2: texture_2d_array<u32>;\n\
         @group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;\n\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {\n\
             let h = frame_hash(id.x) ^ frame_hash2(id.xy).x ^ frame_hash3(id).y ^ frame_hash4(id.xyzx).w;\n\
             out[id.x] = vec4<f32>(frame_sample1(id.xy, id.z, 0u), frame_sample2(id.xy, id.z, 1u), frame_unit(h));\n\
         }\n",
        &[HASH_SNIPPET, SNIPPET],
    ));
    // The hash alone needs no binding.
    validate(&helio_core::shader::resolve_with(
        "//!use frame_hash\n\
         @group(0) @binding(0) var<storage, read_write> out: array<u32>;\n\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(global_invocation_id) id: vec3<u32>) { out[id.x] = frame_hash(id.x); }\n",
        &[HASH_SNIPPET],
    ));
}

/// A resampling consumer written against the frame's reservoir snippet
/// validates: a receiver kept from the eye, a temporal pair and a combine.
#[test]
fn a_resampling_consumer_validates() {
    use helio_frame_api::rays::stream::SNIPPET as STREAM;
    use helio_frame_api::reservoir::SNIPPET;
    validate(&helio_core::shader::resolve_with(
        "//!use frame_ray_stream
         //!use frame_reservoir
         @group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;
         @compute @workgroup_size(64)
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {
             let eye = vec3<f32>(1.0, 2.0, 3.0);
             let kept = reservoir_from_eye(vec3<f32>(f32(id.x)), eye);
             let word = reservoir_normal_word(vec3<f32>(0.0, 1.0, 0.0)) | (7u << 16u);
             let share = reservoir_pair_share(1.0, 4.0, 1.0, 5.0);
             var c = reservoir_combine();
             c = reservoir_add(c, 0u, reservoir_pairwise(1.0, 2.0, 4.0, 3.0, share) * 2.0, 2.0, 1.0, 0.0);
             c = reservoir_add(c, 1u, reservoir_pairwise(4.0, 3.0, 1.0, 2.0, share) * 2.5, 2.5, 4.0, 0.5);
             let m = reservoir_m_of(reservoir_m_bits(reservoir_m(c, 8.0)));
             out[id.x] = vec4<f32>(kept + reservoir_normal(word), reservoir_weight(c) * m + f32(c.chosen));
         }
",
        &[STREAM, SNIPPET],
    ));
}

#[test]
fn light_evaluation_composes_zero_and_two_samplers_and_reflects_bindings() {
    use helio_core::shader::reflection::{reflect_entry, BindingKind};
    use helio_core::shader::ShaderSnippet;
    use helio_frame_api::rays::light_samples::{
        resolve_evaluation_for_test, SamplerBinding, SamplerEvaluation, SamplerId,
    };
    use std::sync::Arc;

    const KERNEL: &str = r#"
//!use frame_light_evaluate

@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn main() {
    let q = light_query_at(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 1.0, 0.0), true, 1u, 0u, 0u);
    let d = light_evaluate_draw(q, 1u);
    let a = light_evaluate_at(q, 1u, 0u);
    let p = light_evaluate_density(q, 1u, 0u);
    let chosen = light_evaluate_sample(q);
    let eye = light_evaluate_eye();
    out[0] = vec4<f32>(d.radiance + a.radiance + chosen.radiance + eye, d.density + a.density + p + chosen.pdf);
}
"#;

    // 0 samplers: bindings 0..=3 at @group(1)
    let zero_wgsl = resolve_evaluation_for_test(1, &[], KERNEL, &[]);
    let zero_bindings = reflect_entry(&zero_wgsl, "main")
        .unwrap_or_else(|e| panic!("0-sampler compose failed: {e}\n{zero_wgsl}"));
    let group1_zero: Vec<_> = zero_bindings.iter().filter(|b| b.group == 1).collect();
    assert_eq!(group1_zero.len(), 4);
    assert_eq!(
        group1_zero.iter().map(|b| b.binding).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(group1_zero[3].kind, BindingKind::UniformBuffer);

    // 2 samplers: transitive //!use snippet + literal bindings 4..=6 at @group(1)
    const S0_HELPER: ShaderSnippet = ShaderSnippet::new(
        "//!use test_s0_helper",
        "fn s0_helper(light: u32) -> f32 { return f32(light) + 1.0; }\n",
    );
    const S0_SRC: &str = "//!use test_s0_helper\nfn s0_draw(q: LightQuery, light: u32) -> LightDraw { var d = light_draw_none(); d.radiance = vec3<f32>(s0_helper(light), test_s0_buf[0].x, 0.0); return d; }\nfn s0_at(q: LightQuery, light: u32, point: u32) -> LightDraw { var d = light_draw_none(); d.radiance = vec3<f32>(test_s0_buf[0].y, f32(point), 0.0); return d; }\nfn s0_density(q: LightQuery, light: u32, point: u32) -> f32 { return test_s0_buf[0].z; }\n";
    const S1_SRC: &str = "fn s1_draw(q: LightQuery, light: u32) -> LightDraw { return light_draw_none(); }\nfn s1_at(q: LightQuery, light: u32, point: u32) -> LightDraw { var d = light_draw_none(); d.radiance = test_s1_a[0].xyz + test_s1_b[0].xyz; return d; }\nfn s1_density(q: LightQuery, light: u32, point: u32) -> f32 { return 0.5; }\n";
    const STORAGE_RO: wgpu::BindingType = wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    const S0_BINDINGS: &[SamplerBinding] = &[SamplerBinding {
        name: "test_s0_buf",
        wgsl: "var<storage, read> test_s0_buf: array<vec4<f32>>",
        ty: STORAGE_RO,
    }];
    const S1_BINDINGS: &[SamplerBinding] = &[
        SamplerBinding {
            name: "test_s1_a",
            wgsl: "var<storage, read> test_s1_a: array<vec4<f32>>",
            ty: STORAGE_RO,
        },
        SamplerBinding {
            name: "test_s1_b",
            wgsl: "var<storage, read> test_s1_b: array<vec4<f32>>",
            ty: STORAGE_RO,
        },
    ];
    let eval0 = SamplerEvaluation {
        prefix: "s0",
        parts: false,
        source: S0_SRC,
        snippets: &[S0_HELPER],
        bindings: S0_BINDINGS,
        make_binder: Arc::new(|_, _| panic!("unused")),
    };
    let eval1 = SamplerEvaluation {
        prefix: "s1",
        parts: false,
        source: S1_SRC,
        snippets: &[],
        bindings: S1_BINDINGS,
        make_binder: Arc::new(|_, _| panic!("unused")),
    };
    let two_wgsl = resolve_evaluation_for_test(
        1,
        &[(SamplerId(1), "s0", &eval0), (SamplerId(2), "s1", &eval1)],
        KERNEL,
        &[],
    );
    let two_bindings = reflect_entry(&two_wgsl, "main")
        .unwrap_or_else(|e| panic!("2-sampler compose failed: {e}\n{two_wgsl}"));
    let group1_two: Vec<_> = two_bindings.iter().filter(|b| b.group == 1).collect();
    assert_eq!(group1_two.len(), 7);
    assert_eq!(
        group1_two.iter().map(|b| b.binding).collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5, 6]
    );

    // Cache key includes `source` and `bindings`, so distinct samplers sharing
    // `(group, id, name, prefix)` never collide.
    let eval_alt_source = SamplerEvaluation {
        prefix: "s0",
        parts: false,
        source: "//!use test_s0_helper\nfn s0_draw(q: LightQuery, light: u32) -> LightDraw { var d = light_draw_none(); d.radiance = vec3<f32>(s0_helper(light), test_s0_buf[0].x * 2.0, 1.0); return d; }\nfn s0_at(q: LightQuery, light: u32, point: u32) -> LightDraw { return light_draw_none(); }\nfn s0_density(q: LightQuery, light: u32, point: u32) -> f32 { return 0.0; }\n",
        snippets: &[S0_HELPER],
        bindings: S0_BINDINGS,
        make_binder: Arc::new(|_, _| panic!("unused")),
    };
    const S0_ALT_BINDINGS: &[SamplerBinding] = &[SamplerBinding {
        name: "test_s0_buf_alt",
        wgsl: "var<storage, read> test_s0_buf_alt: array<vec4<f32>>",
        ty: STORAGE_RO,
    }];
    let eval_alt_bindings = SamplerEvaluation {
        prefix: "s0",
        parts: false,
        source: "//!use test_s0_helper\nfn s0_draw(q: LightQuery, light: u32) -> LightDraw { var d = light_draw_none(); d.radiance = vec3<f32>(s0_helper(light), test_s0_buf_alt[0].x, 0.0); return d; }\nfn s0_at(q: LightQuery, light: u32, point: u32) -> LightDraw { return light_draw_none(); }\nfn s0_density(q: LightQuery, light: u32, point: u32) -> f32 { return 0.0; }\n",
        snippets: &[S0_HELPER],
        bindings: S0_ALT_BINDINGS,
        make_binder: Arc::new(|_, _| panic!("unused")),
    };
    let wgsl_a = resolve_evaluation_for_test(1, &[(SamplerId(1), "s0", &eval0)], KERNEL, &[]);
    let wgsl_b =
        resolve_evaluation_for_test(1, &[(SamplerId(1), "s0", &eval_alt_source)], KERNEL, &[]);
    let wgsl_c =
        resolve_evaluation_for_test(1, &[(SamplerId(1), "s0", &eval_alt_bindings)], KERNEL, &[]);
    assert_ne!(wgsl_a, wgsl_b);
    assert_ne!(wgsl_a, wgsl_c);
    assert!(wgsl_b.contains("test_s0_buf[0].x * 2.0"));
    assert!(wgsl_c.contains("test_s0_buf_alt: array<vec4<f32>>"));
}

/// The sky's cloud capture writes `SkyFrame.cover_sky` at the offset the
/// contract names.
#[test]
fn the_cover_harmonics_sit_where_the_capture_writes_them() {
    let source = helio_core::shader::resolve_with(
        "//!use frame_sky\n@group(0) @binding(0) var<storage, read> sky_frame: SkyFrame;\n",
        &[SKY_SNIPPET],
    );
    let module = naga::front::wgsl::parse_str(&source).expect("frame_sky parses");
    let offset = module.types.iter().find_map(|(_, ty)| match &ty.inner {
        naga::TypeInner::Struct { members, .. } if ty.name.as_deref() == Some("SkyFrame") => {
            members
                .iter()
                .find(|m| m.name.as_deref() == Some("cover_sky"))
                .map(|m| u64::from(m.offset))
        }
        _ => None,
    });
    assert_eq!(
        offset,
        Some(helio_frame_api::lighting::sky::SKY_FRAME_COVER_OFFSET)
    );
}
