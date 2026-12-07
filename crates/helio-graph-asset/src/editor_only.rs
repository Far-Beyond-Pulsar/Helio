//! Leaving the editor's nodes out of a graph that ships in a game.
//!
//! Some nodes draw what only an editor shows (`NodeDescriptor::editor_only`):
//! selection outlines, editor grids, a VR editor's panels. A game does not
//! have them, and a graph naming a node it lacks does not build. Whoever ships
//! a graph takes them out first ([`without_editor_only`]), where the node
//! types are still known.

use std::collections::{HashSet, VecDeque};

use helio_feature_api::{NodeRegistry, PinDesc, PinKind};

use crate::asset::{Connection, GraphAsset, NodeInstance, PinRef};
use crate::buffers::is_buffer_node;
use crate::core_nodes::BUFFER_SET;
use crate::validate::{Diagnostic, Severity};

/// `asset` without its editor-only nodes, as a game runs it: the flow chain is
/// joined over each one, and what read something it wrote reads what the node
/// itself read, or what the last pass before it wrote. `None` when the graph has
/// none. The result has its sections expanded (they are canvas organisation).
/// Fails when the sections cannot be expanded.
pub fn without_editor_only(
    asset: &GraphAsset,
    registry: &NodeRegistry,
) -> Result<Option<GraphAsset>, Vec<Diagnostic>> {
    let editors = |kind: &str| registry.get(kind).is_some_and(|d| d.editor_only);
    let kinds: HashSet<String> = asset
        .kinds()
        .into_iter()
        .filter(|kind| editors(kind))
        .map(str::to_owned)
        .collect();
    if kinds.is_empty() {
        return Ok(None);
    }

    let expanded = crate::sections::expand(asset);
    if expanded
        .diagnostics
        .iter()
        .any(|d| d.severity == Severity::Error)
    {
        return Err(expanded.diagnostics);
    }
    let mut out = expanded.asset;
    let registry = registry.with_pin_fallback(&asset.pins);
    // Buffer nodes that were wired to a removed node.
    let mut beside: HashSet<String> = HashSet::new();
    while let Some(index) = out.nodes.iter().position(|n| kinds.contains(&n.kind)) {
        remove(&mut out, &registry, index, &mut beside);
    }

    // A buffer node left with no wire says nothing.
    let wired: HashSet<&str> = out
        .connections
        .iter()
        .flat_map(|c| [c.from.node.as_str(), c.to.node.as_str()])
        .collect();
    let unused: HashSet<String> = beside
        .into_iter()
        .filter(|id| !wired.contains(id.as_str()))
        .collect();
    out.nodes.retain(|n| !unused.contains(&n.id));
    out.pins.retain(|kind, _| !kinds.contains(kind));
    out.zip_ties.clear();
    let present: HashSet<&str> = out.nodes.iter().map(|n| n.id.as_str()).collect();
    for comment in &mut out.comments {
        comment.nodes.retain(|id| present.contains(id.as_str()));
    }
    Ok(Some(out))
}

/// Takes the node at `index` out of the flat graph `asset`, joining what it was
/// between.
fn remove(
    asset: &mut GraphAsset,
    registry: &NodeRegistry,
    index: usize,
    beside: &mut HashSet<String>,
) {
    let node = asset.nodes[index].clone();
    let pins = pins_of(registry, &node);
    let input = |name: &str| pins.0.iter().find(|p| p.name == name);
    let output = |name: &str| pins.1.iter().find(|p| p.name == name);
    let incoming: Vec<Connection> = asset
        .connections
        .iter()
        .filter(|c| c.to.node == node.id)
        .cloned()
        .collect();
    let outgoing: Vec<Connection> = asset
        .connections
        .iter()
        .filter(|c| c.from.node == node.id)
        .cloned()
        .collect();
    let is_flow = |pin: Option<&PinDesc>| pin.is_some_and(|p| p.ty.kind == PinKind::Flow);
    let before: Vec<&PinRef> = incoming
        .iter()
        .filter(|c| is_flow(input(&c.to.pin)))
        .map(|c| &c.from)
        .collect();

    let mut added: Vec<Connection> = Vec::new();
    let mut dropped: HashSet<String> = HashSet::from([node.id.clone()]);
    for wire in &outgoing {
        let Some(written) = output(&wire.from.pin) else {
            continue;
        };
        if written.ty.kind == PinKind::Flow {
            added.extend(before.iter().map(|from| Connection {
                from: (*from).clone(),
                to: wire.to.clone(),
            }));
            continue;
        }
        let target = asset.nodes.iter().find(|n| n.id == wire.to.node);
        // The version of a buffer the node wrote is gone with it: Gets read
        // the Set before.
        if target.is_some_and(|n| n.kind == BUFFER_SET) {
            dropped.insert(wire.to.node.clone());
            continue;
        }
        // What the node itself read of the same resource, else what the last
        // pass before it wrote.
        let passed = incoming.iter().find(|c| {
            input(&c.to.pin).is_some_and(|p| p.ty.kind != PinKind::Flow && written.connects_to(p))
        });
        let source = passed
            .map(|c| c.from.clone())
            .or_else(|| earlier_writer(asset, registry, &before, written));
        if let Some(from) = source {
            added.push(Connection {
                from,
                to: wire.to.clone(),
            });
        }
    }

    for wire in incoming.iter().chain(&outgoing) {
        for end in [&wire.from.node, &wire.to.node] {
            if asset
                .nodes
                .iter()
                .any(|n| n.id == *end && is_buffer_node(n))
            {
                beside.insert(end.clone());
            }
        }
    }
    asset.nodes.retain(|n| !dropped.contains(&n.id));
    asset
        .connections
        .retain(|c| !dropped.contains(&c.from.node) && !dropped.contains(&c.to.node));
    for wire in added {
        if !dropped.contains(&wire.to.node) && !asset.connections.contains(&wire) {
            asset.connections.push(wire);
        }
    }
}

fn pins_of(registry: &NodeRegistry, node: &NodeInstance) -> (Vec<PinDesc>, Vec<PinDesc>) {
    registry
        .get(&node.kind)
        .map(|d| d.pins(&node.params))
        .map(|pins| (pins.inputs, pins.outputs))
        .unwrap_or_default()
}

/// The output that supplies what `wanted` carries on the nearest node of the
/// flow chain at or before `from`.
fn earlier_writer(
    asset: &GraphAsset,
    registry: &NodeRegistry,
    from: &[&PinRef],
    wanted: &PinDesc,
) -> Option<PinRef> {
    let mut pending: VecDeque<&str> = from.iter().map(|pin| pin.node.as_str()).collect();
    let mut seen: HashSet<&str> = HashSet::new();
    while let Some(id) = pending.pop_front() {
        if !seen.insert(id) {
            continue;
        }
        let Some(node) = asset.nodes.iter().find(|n| n.id == id) else {
            continue;
        };
        let (inputs, outputs) = pins_of(registry, node);
        if let Some(pin) = outputs.iter().find(|pin| pin.connects_to(wanted)) {
            return Some(PinRef::new(id, &pin.name));
        }
        pending.extend(
            asset
                .connections
                .iter()
                .filter(|c| c.to.node == id)
                .filter(|c| {
                    inputs
                        .iter()
                        .any(|p| p.name == c.to.pin && p.ty.kind == PinKind::Flow)
                })
                .map(|c| c.from.node.as_str()),
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use helio_feature_api::{NodeDescriptor, PinType};

    use super::*;
    use crate::core_nodes::{BUFFER_GET, FRAME_PIN, ON_FRAME_START, OUTPUT};
    use crate::validate;

    fn pass(kind: &str, inputs: Vec<PinDesc>, outputs: Vec<PinDesc>) -> NodeDescriptor {
        let mut all_inputs = vec![PinDesc::flow("in")];
        all_inputs.extend(inputs);
        let mut all_outputs = vec![PinDesc::flow("out")];
        all_outputs.extend(outputs);
        NodeDescriptor::new(kind, kind, "Passes", "", |_| Ok(())).with_pins(all_inputs, all_outputs)
    }

    fn registry() -> NodeRegistry {
        let mut registry = crate::core_registry();
        let colour = || PinDesc::resource(PinType::TEXTURE, "colour");
        registry.register(pass(
            "scene",
            vec![],
            vec![colour(), PinDesc::frame("drawn")],
        ));
        registry.register(
            pass("panels", vec![], vec![colour(), PinDesc::frame("drawn")]).editor_only(),
        );
        registry.register(pass("hud", vec![colour()], vec![]));
        registry
    }

    fn node(id: &str, kind: &str) -> NodeInstance {
        NodeInstance {
            id: id.into(),
            kind: kind.into(),
            params: Default::default(),
            position: [0.0, 0.0],
        }
    }

    fn buffer(id: &str, kind: &str) -> NodeInstance {
        let mut node = node(id, kind);
        node.params.insert("buffer".into(), "tex:colour".into());
        node
    }

    fn wire(from: &str, from_pin: &str, to: &str, to_pin: &str) -> Connection {
        Connection {
            from: PinRef::new(from, from_pin),
            to: PinRef::new(to, to_pin),
        }
    }

    /// start, scene, panels (editor-only), hud; the colour goes through
    /// buffers and the frame from the editor's pass.
    fn graph() -> GraphAsset {
        GraphAsset {
            nodes: vec![
                node("start", ON_FRAME_START),
                node("scene", "scene"),
                node("panels", "panels"),
                node("hud", "hud"),
                node("output", OUTPUT),
                buffer("set_scene", BUFFER_SET),
                buffer("set_panels", BUFFER_SET),
                buffer("get_hud", BUFFER_GET),
            ],
            connections: vec![
                wire("start", "out", "scene", "in"),
                wire("scene", "out", "panels", "in"),
                wire("panels", "out", "hud", "in"),
                wire("hud", "out", "output", "in"),
                wire("scene", "colour", "set_scene", "colour"),
                wire("panels", "colour", "set_panels", "colour"),
                wire("get_hud", "colour", "hud", "colour"),
                wire("panels", "drawn", "output", FRAME_PIN),
            ],
            ..Default::default()
        }
    }

    #[test]
    fn a_game_graph_joins_what_the_editor_node_was_between() {
        let registry = registry();
        let shipped = without_editor_only(&graph(), &registry)
            .expect("expands")
            .expect("has an editor node");
        assert!(shipped.nodes.iter().all(|n| n.kind != "panels"));
        assert!(shipped.nodes.iter().all(|n| n.id != "set_panels"));
        assert!(shipped
            .connections
            .contains(&wire("scene", "out", "hud", "in")));
        assert!(shipped
            .connections
            .contains(&wire("scene", "drawn", "output", FRAME_PIN)));

        // It builds where the editor's node does not exist.
        let mut game = crate::core_registry();
        for kind in ["scene", "hud"] {
            game.register((**registry.get(kind).expect("registered")).clone());
        }
        let validation = validate(&shipped, &game);
        assert!(!validation.has_errors(), "{:?}", validation.diagnostics);
        let flat = validation.flat.expect("flattened");
        assert!(flat
            .connections
            .contains(&wire("scene", "colour", "hud", "colour")));
    }

    #[test]
    fn a_graph_without_editor_nodes_is_left_alone() {
        let registry = registry();
        let shipped = without_editor_only(&graph(), &registry)
            .expect("expands")
            .expect("has an editor node");
        assert!(without_editor_only(&shipped, &registry)
            .expect("expands")
            .is_none());
    }
}
