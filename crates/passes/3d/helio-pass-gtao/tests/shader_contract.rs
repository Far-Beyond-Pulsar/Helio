use helio_pass_gtao::{reach, AoQuality, AoSettings, MIN_RADIUS, PARAMS_BYTES, SNIPPETS};

fn resolved() -> String {
    helio_core::shader::resolve_with(include_str!("../shaders/gtao.wgsl"), &SNIPPETS).into_owned()
}

#[test]
fn the_shader_validates_with_the_frames_contracts() {
    let source = resolved();
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("GTAO shader validation");
    let entries: Vec<_> = module
        .entry_points
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    assert!(
        entries.contains(&"trace") && entries.contains(&"resolve"),
        "{entries:?}"
    );
    // The prelude's and the frame's functions, never a copy of them.
    let own = include_str!("../shaders/gtao.wgsl");
    assert!(helio_core::shader::uses_prelude(own));
    for copied in [
        "fn helio_gbuffer_normal",
        "fn history_reproject",
        "fn indirect_occlusion_oct_encode",
        "fn indirect_occlusion_texel",
    ] {
        assert!(!own.contains(copied), "{copied} is the frame's");
    }
}

#[test]
fn the_params_have_their_rust_size() {
    let source = resolved();
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).unwrap();
    let (handle, _) = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some("GtaoParams"))
        .expect("GtaoParams");
    assert_eq!(u64::from(layouter[handle].size), PARAMS_BYTES);
}

#[test]
fn the_frames_snippet_validates_alone_and_holds_the_papers_functions() {
    let source = helio_core::shader::resolve_with(
        "//!use frame_indirect_occlusion\n",
        &[helio_frame_api::lighting::indirect_occlusion::SNIPPET],
    );
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("indirect occlusion snippet validation");
    for function in [
        "indirect_occlusion_diffuse",
        "indirect_specular_occlusion",
        "indirect_occlusion_load",
        "indirect_occlusion_texel",
        "indirect_occlusion_decode",
    ] {
        assert!(
            module
                .functions
                .iter()
                .any(|(_, f)| f.name.as_deref() == Some(function)),
            "{function}"
        );
    }
}

#[test]
fn the_defaults_are_the_settings_defaults_and_every_choice_maps() {
    let group = &helio_settings::AMBIENT_OCCLUSION;
    let defaults = AoSettings::from_settings(&group.defaults());
    assert_eq!(AoSettings::default(), defaults);
    for setting in group.settings {
        let helio_settings::Kind::Choice(options) = setting.kind else {
            continue;
        };
        for option in options {
            let resolved = group.resolve(|key| {
                (key == setting.key).then(|| helio_settings::Value::Text(option.value.into()))
            });
            let quality = AoSettings::from_settings(&resolved).quality;
            assert_eq!(
                quality.search().is_some(),
                option.value != "off",
                "{}",
                option.value
            );
            let is_default = setting.default == helio_settings::Value::Text(option.value.into());
            assert_eq!(quality == defaults.quality, is_default, "{}", option.value);
        }
    }
    // More quality is more search, never less.
    let cost = |q: AoQuality| q.search().map_or(0, |(slices, steps)| slices * steps);
    assert!(
        cost(AoQuality::Low) < cost(AoQuality::Medium)
            && cost(AoQuality::Medium) < cost(AoQuality::High)
            && cost(AoQuality::High) < cost(AoQuality::Ultra)
    );
}

#[test]
fn the_radius_stops_where_the_indirect_diffuse_resolves() {
    let settings = AoSettings::default();
    // No indirect diffuse: the setting's own reach.
    assert_eq!(reach(&settings, None), Some(settings.radius));
    // Probes at two metres resolve what is farther: the setting stands.
    assert_eq!(reach(&settings, Some(2.0)), Some(settings.radius));
    // Probes at 0.3 m resolve what is farther than that: the term stops there.
    assert_eq!(reach(&settings, Some(0.3)), Some(0.3));
    // GI's per-pixel gather (rays start millimetres off): no pass.
    assert_eq!(reach(&settings, Some(0.002)), None);
    assert!(MIN_RADIUS > 0.002);
}
