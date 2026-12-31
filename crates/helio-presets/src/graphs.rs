//! Helio's default pipelines as node graphs.
//!
//! The shipped pipelines are graphs of the pass nodes in [`crate::features`]
//! ([`crate::presets`]). This module has the registry that holds those nodes
//! and the laid-out template of a preset.
//!
//! - [`base_registry`]: the core nodes, every pass node and the performance
//!   marker. A node's pins are the ports its passes declare.
//! - [`graph_asset`]: a preset, laid out: **On Frame Start** begins an
//!   execution chain through every pass in build order to the Output, and every
//!   port records the column it is wired to.

use helio_graph_asset::{auto_layout, wiring, write_records, GraphAsset, NodeRegistry};

use crate::features;

/// Core nodes plus everything `features` register.
pub fn registry_for(features: &helio_feature_api::FeatureSet) -> NodeRegistry {
    let mut registry = helio_graph_asset::core_registry();
    features.register_into(&mut registry);
    // The frame setup resolves the lighting models the features registered.
    let models = helio_frame_api::lighting::registered_models(&registry)
        .into_iter()
        .cloned()
        .collect();
    let stand_ins = helio_frame_api::surface_route::StandIns::of(&registry);
    let changes = helio_frame_api::surface_change::SurfaceChanges::registered(&registry);
    registry.register(features::frame_setup_node(models, stand_ins, changes));
    registry
}

/// Core nodes, the default features and an engine's `extra` features.
pub fn registry_with(extra: &helio_feature_api::FeatureSet) -> NodeRegistry {
    registry_for(&features::default_features().extended(extra))
}

/// Core nodes and the default features ([`features::default_features`]).
pub fn base_registry() -> NodeRegistry {
    registry_for(&features::default_features())
}

/// The default deferred pipeline as a laid-out graph.
pub fn deferred_graph_asset(registry: &NodeRegistry) -> GraphAsset {
    graph_asset(crate::presets::Preset::Deferred, registry)
}

/// `preset` as a laid-out graph: On Frame Start, every node of the preset on
/// one execution chain, the Output, every port wired to its column, and each
/// run of one category in a section. The same for every renderer config: the
/// anti-aliasing node follows the project's setting when the graph builds.
///
/// Every node comes from the preset's own node list, so the nodes that
/// features placed at the frame's slots and draw phases (any plugin's, by
/// `NodeDescriptor::at`/`in_slot`/`drawer`) are in the asset in their place.
pub fn graph_asset(preset: crate::presets::Preset, registry: &NodeRegistry) -> GraphAsset {
    let mut asset = preset.asset(registry);
    asset.name = preset.name().into();
    asset.description = format!(
        "{}: the frame's slots and draw phases with every installed node, one node per pass.",
        preset.name()
    );
    let order: Vec<usize> = (0..asset.nodes.len()).collect();
    let wired = wiring(&asset, &order, registry);
    write_records(&mut asset, &wired);
    auto_layout(&mut asset, registry);
    helio_graph_asset::sections::sectionize(&mut asset, registry);
    asset
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::kind;
    use helio_graph_asset::{core_nodes, validate};

    #[test]
    fn every_default_pass_is_registered() {
        let registry = base_registry();
        for preset in crate::presets::Preset::ALL {
            for node in preset.nodes(&registry) {
                assert!(
                    registry.get(&node.kind).is_some(),
                    "{}: no node for `{}`",
                    preset.name(),
                    node.kind
                );
            }
        }
        assert!(registry.get(core_nodes::ON_FRAME_START).is_some());
        assert!(registry.marker().is_some());
    }

    #[test]
    fn the_default_is_one_execution_chain_and_validates() {
        let registry = base_registry();
        let asset = deferred_graph_asset(&registry);
        let validation = validate(&asset, &registry);
        assert!(!validation.has_errors(), "{:?}", validation.diagnostics);
        assert!(
            !validation
                .diagnostics
                .iter()
                .any(|d| d.message.contains("execution chain")),
            "every pass is on the chain: {:?}",
            validation.diagnostics
        );
        let flat = validation.flat.expect("expanded");
        let plan = validation.plan.expect("valid");
        let ids: Vec<_> = plan
            .order
            .iter()
            .map(|i| flat.nodes[*i].id.as_str())
            .collect();
        let at = |id: &str| ids.iter().position(|k| *k == id).unwrap();
        assert!(at("start") < at("background") && at("background") < at("hiz"));
        // Without the lights, the G-buffer resolves unlit.
        assert!(at("hiz") < at("unlit"));
        assert!(at("unlit") < at("post_process"));
        assert_eq!(ids.last(), Some(&"output"), "{ids:?}");
        // Laid out: each lane is a section, and the main graph is the chain through them.
        assert!(asset.sections.len() >= 4, "{:?}", asset.sections.len());
        assert!(asset.nodes.iter().any(|n| asset.section_of(n).is_some()));
        assert!(
            asset.nodes.len() < 12,
            "the passes are inside sections: {}",
            asset.nodes.len()
        );
        // Every input the graph has a writer for is wired in the file.
        assert!(!asset.columns.is_empty());
        let reread = GraphAsset::from_json(&asset.to_json()).unwrap();
        assert_eq!(reread, asset);
    }

    type Built = Vec<(String, String, helio_graph_asset::Params)>;

    /// The nodes of an asset in the order the compiler builds them, sections
    /// expanded.
    fn built_order(asset: &GraphAsset, registry: &NodeRegistry) -> Built {
        let validation = validate(asset, registry);
        assert!(!validation.has_errors(), "{:?}", validation.diagnostics);
        let flat = validation.flat.expect("expanded");
        let plan = validation.plan.expect("valid");
        plan.order
            .iter()
            .map(|i| &flat.nodes[*i])
            .map(|node| (node.id.clone(), node.kind.clone(), node.params.clone()))
            .collect()
    }

    /// The preset's chain: On Frame Start, the preset's nodes, the Output.
    fn preset_order(preset: crate::presets::Preset, registry: &NodeRegistry) -> Built {
        let mut expected: Built = vec![(
            "start".into(),
            core_nodes::ON_FRAME_START.into(),
            Default::default(),
        )];
        expected.extend(
            preset
                .nodes(registry)
                .into_iter()
                .map(|node| (node.id, node.kind, node.params)),
        );
        expected.push((
            "output".into(),
            core_nodes::OUTPUT.into(),
            Default::default(),
        ));
        expected
    }

    /// The graph is the preset: the laid-out, sectioned asset builds its nodes
    /// in the preset's order with the preset's parameters.
    #[test]
    fn the_graph_builds_the_presets_nodes_in_the_presets_order() {
        use crate::presets::Preset;
        let registry = base_registry();
        for preset in Preset::ALL {
            let asset = graph_asset(preset, &registry);
            assert_eq!(
                built_order(&asset, &registry),
                preset_order(preset, &registry),
                "{}",
                preset.name()
            );
        }
    }

    /// The deferred graph follows the project's anti-aliasing through one
    /// node, so the same asset is TSR under a TSR config and FXAA without; a
    /// preset that never resolves temporally names FXAA itself.
    #[test]
    fn the_deferred_graph_names_the_antialiasing_node_and_no_tsr_or_fxaa() {
        use crate::presets::Preset;
        let registry = base_registry();
        let has = |order: &Built, name: &str| order.iter().any(|(_, k, _)| *k == kind(name));
        let deferred = built_order(&deferred_graph_asset(&registry), &registry);
        assert!(has(&deferred, "antialiasing"));
        assert!(!has(&deferred, "tsr") && !has(&deferred, "fxaa"));
        let at = |name: &str| {
            deferred
                .iter()
                .position(|(_, k, _)| *k == kind(name))
                .unwrap()
        };
        assert_eq!(deferred[at("antialiasing")].2["fallback"], "fxaa");
        assert!(at("antialiasing") < at("post_process"));
        let fxaa = built_order(&graph_asset(Preset::DeferredFxaa, &registry), &registry);
        assert!(has(&fxaa, "fxaa") && !has(&fxaa, "antialiasing"));
    }

    /// The reference's image is shown on the resolved colour: anti-aliasing
    /// removes part of its speckles' light, and every picture judged against
    /// it would read as too bright.
    #[test]
    fn the_reference_is_shown_after_anti_aliasing() {
        use crate::presets::Preset;
        let registry = base_registry();
        for (preset, resolve) in [
            (Preset::Deferred, "antialiasing"),
            (Preset::DeferredFxaa, "fxaa"),
        ] {
            let order = built_order(&graph_asset(preset, &registry), &registry);
            let at = |name: &str| {
                order
                    .iter()
                    .position(|(_, k, _)| *k == kind(name))
                    .unwrap_or_else(|| panic!("no {name}: {order:?}"))
            };
            assert!(at("reference") < at(resolve), "{order:?}");
            assert!(at(resolve) < at("reference_display"), "{order:?}");
            assert!(at("reference_display") < at("post_process"), "{order:?}");
        }
    }

    /// The frame setup leads the chain and carries the lighting model the
    /// preset chose, by id, whether or not a plugin registered it.
    #[test]
    fn the_frame_setup_leads_the_chain() {
        let registry = base_registry();
        let order = built_order(&deferred_graph_asset(&registry), &registry);
        assert_eq!(order[1].1, features::FRAME_SETUP, "{order:?}");
        assert_eq!(order[1].2["model"], "deferred");
        // The unlit stand-in leaves no transparency to TSR.
        assert_eq!(order[1].2["reactive_mask"], false);
    }

    /// Nodes a plugin registered at the frame's slots and phases are in the
    /// default graph, in their place, with no preset naming them: the seam is
    /// `NodeDescriptor::in_slot` / `drawer` (`helio_frame_api::FrameNode`).
    #[test]
    fn a_node_placed_in_a_slot_joins_the_default_graph_and_a_section() {
        use helio_feature_api::{pass_node, Feature, FeatureRegistrar, FeatureSet};
        use helio_frame_api::{FrameNode, Slot};

        struct Plugin;
        impl Feature for Plugin {
            fn id(&self) -> &'static str {
                "test.slot_node"
            }
            fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
                registrar.node(
                    pass_node(
                        "slot_test",
                        "Test: Slot node",
                        "Passes: Geometry",
                        "",
                        |_| Ok(()),
                    )
                    .in_slot(Slot::Geometry, 0),
                );
            }
        }

        let registry = registry_with(&FeatureSet::new().with(Plugin));
        let asset = deferred_graph_asset(&registry);
        let order = built_order(&asset, &registry);
        let at = |name: &str| order.iter().position(|(_, k, _)| *k == kind(name));
        let placed = at("slot_test").expect("the node joined the default graph");
        assert!(at("background").unwrap() < placed && placed < at("unlit").unwrap());
        // It sits in a section of the sectioned graph, not loose on the main graph.
        assert!(asset.nodes.iter().all(|n| n.kind != kind("slot_test")));
        assert!(asset
            .sections
            .iter()
            .any(|s| s.nodes.iter().any(|n| n.kind == kind("slot_test"))));
    }
}
