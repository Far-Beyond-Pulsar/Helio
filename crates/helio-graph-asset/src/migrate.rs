//! Converts a format 1 graph (data wires, Get/Set buffer nodes, pin records)
//! to format 2 (columns and bindings, execution wires only).
//!
//! Version 1 found a pass's data by name at run time; the wiring written here
//! is that rule ([`bind_defaults`](helio_core::graph::ports::bind_defaults))
//! over the passes' declared ports.

use std::collections::{HashMap, HashSet};

use helio_core::graph::ports::split_names;
use helio_feature_api::NodeRegistry;

use crate::asset::{format_version, Connection, GraphAsset, NodeInstance, PinRef, FORMAT_VERSION};
use crate::core_nodes::{ON_FRAME_START, OUTPUT};
use crate::sections::{box_nodes, expand};
use crate::validate::{topological_order, Severity};
use crate::wiring::{wiring, write_records};

/// Node kinds that only carried data and have no version 2 form.
fn carries_data_only(kind: &str, registry: &NodeRegistry) -> bool {
    matches!(
        kind,
        "core.buffer_get" | "core.buffer_set" | "core.external"
    ) || ((kind.starts_with("host.") || kind.starts_with("scenedb."))
        && registry.get(kind).is_none())
}

/// Reads a graph file of any format as the current one. Returns the graph and
/// what the person should be told. A format 1 graph naming a node that is not
/// available is an error, so the file is left as it is.
pub fn migrate_v1(
    text: &str,
    registry: &NodeRegistry,
) -> Result<(GraphAsset, Vec<String>), String> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("invalid render graph: {e}"))?;
    if format_version(&value) >= FORMAT_VERSION {
        return GraphAsset::from_json(text).map(|asset| (asset, Vec::new()));
    }
    let mut old: GraphAsset =
        serde_json::from_value(value).map_err(|e| format!("invalid render graph: {e}"))?;
    old.format_version = FORMAT_VERSION;
    old.columns.clear();

    let expanded = expand(&old);
    if let Some(error) = expanded
        .diagnostics
        .iter()
        .find(|d| d.severity == Severity::Error)
    {
        return Err(error.to_string());
    }
    let flat = expanded.asset;
    let removed: HashSet<&str> = flat
        .nodes
        .iter()
        .filter(|n| carries_data_only(&n.kind, registry))
        .map(|n| n.id.as_str())
        .collect();
    if let Some(node) = flat
        .nodes
        .iter()
        .find(|n| !removed.contains(n.id.as_str()) && registry.get(&n.kind).is_none())
    {
        return Err(match registry.absence(&node.kind) {
            Some(reason) => format!("missing node `{}` ({reason})", node.kind),
            None => format!("unknown node kind `{}`", node.kind),
        });
    }
    let kept: Vec<&NodeInstance> = flat
        .nodes
        .iter()
        .filter(|n| !removed.contains(n.id.as_str()))
        .collect();
    let order = chain_order(&flat, &kept);

    // The sections keep their nodes (nested ones join the outermost).
    let mut boxes = Vec::new();
    for placeholder in &old.nodes {
        let Some(section) = old.section_of(placeholder) else {
            continue;
        };
        let single = GraphAsset {
            nodes: vec![placeholder.clone()],
            sections: old.sections.clone(),
            ..GraphAsset::default()
        };
        let members: HashSet<String> = expand(&single)
            .asset
            .nodes
            .into_iter()
            .filter(|n| !removed.contains(n.id.as_str()))
            .map(|n| n.id)
            .collect();
        if !members.is_empty() {
            boxes.push((
                section.id.clone(),
                section.name.clone(),
                placeholder.position,
                members,
            ));
        }
    }

    let mut out = GraphAsset {
        format_version: FORMAT_VERSION,
        name: flat.name.clone(),
        description: flat.description.clone(),
        nodes: order.iter().map(|&n| kept[n].clone()).collect(),
        comments: flat.comments.clone(),
        ..GraphAsset::default()
    };
    out.connections = out
        .nodes
        .windows(2)
        .map(|pair| Connection {
            from: PinRef::new(&pair[0].id, "out"),
            to: PinRef::new(&pair[1].id, "in"),
        })
        .collect();
    for comment in &mut out.comments {
        comment.nodes.retain(|id| !removed.contains(id.as_str()));
    }

    let all: Vec<usize> = (0..out.nodes.len()).collect();
    let wired = wiring(&out, &all, registry);
    let mut findings = wired.problems.clone();
    for (name, columns) in split_names(&wired.table) {
        let types: Vec<String> = columns.iter().map(|c| c.ty.to_string()).collect();
        findings.push(format!(
            "`{name}` was one buffer and is now {}: {}",
            columns.len(),
            types.join(", ")
        ));
    }
    write_records(&mut out, &wired);

    for (id, name, position, members) in boxes {
        box_nodes(&mut out, id, name, &members);
        if let Some(node) = out.nodes.last_mut() {
            node.position = position;
        }
    }
    Ok((out, findings))
}

/// The nodes `kept` in execution order: On Frame Start, the resource nodes,
/// the chain (data wires ordering it too, where that makes no cycle) and the
/// Output.
fn chain_order(flat: &GraphAsset, kept: &[&NodeInstance]) -> Vec<usize> {
    let index: HashMap<&str, usize> = kept
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.as_str(), i))
        .collect();
    let mut flow = Vec::new();
    let mut data = Vec::new();
    for wire in &flat.connections {
        let (Some(&from), Some(&to)) = (
            index.get(wire.from.node.as_str()),
            index.get(wire.to.node.as_str()),
        ) else {
            continue;
        };
        if wire.from.pin == "out" && wire.to.pin == "in" {
            flow.push((from, to));
        } else {
            data.push((from, to));
        }
    }
    let mut edges = flow.clone();
    for &edge in &data {
        edges.push(edge);
        if topological_order(kept.len(), &edges).len() < kept.len() {
            edges.pop();
        }
    }
    let mut order = topological_order(kept.len(), &edges);
    order.extend(
        (0..kept.len())
            .filter(|i| !order.contains(i))
            .collect::<Vec<_>>(),
    );
    let chained: HashSet<usize> = flow.iter().flat_map(|&(a, b)| [a, b]).collect();
    let rank = |i: usize| match kept[i].kind.as_str() {
        ON_FRAME_START => 0,
        OUTPUT => 3,
        _ if !chained.contains(&i) => 1,
        _ => 2,
    };
    order.sort_by_key(|&i| rank(i));
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::BindingRecord;
    use helio_core::graph::ports::{Access, Contract, Io, Port, Ports, Texture, TextureType};
    use helio_feature_api::NodeDescriptor;

    const COLOR: Contract<Texture> = Contract::texture(
        "color",
        TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
    );

    #[allow(dead_code)]
    struct Draw(Port<Texture>);
    impl Ports for Draw {
        fn declare(io: &mut Io) -> Self {
            Self(io.write("color", COLOR, Access::ColorAttachment))
        }
    }
    #[allow(dead_code)]
    struct Read(Port<Texture>);
    impl Ports for Read {
        fn declare(io: &mut Io) -> Self {
            Self(io.read("color", COLOR))
        }
    }

    #[test]
    fn data_wires_become_bindings_and_a_flow_chain() {
        let mut registry = crate::core_registry();
        registry
            .register(NodeDescriptor::new("t.draw", "D", "T", "", |_| Ok(())).with_ports::<Draw>());
        registry
            .register(NodeDescriptor::new("t.read", "R", "T", "", |_| Ok(())).with_ports::<Read>());
        // The reader is authored first; only the data wire orders it.
        let text = r#"{"format_version":1,"name":"old","space_pins":true,"pins":{},
            "nodes":[{"id":"start","kind":"core.on_frame_start"},
                     {"id":"r","kind":"t.read"},{"id":"d","kind":"t.draw"},
                     {"id":"get","kind":"core.buffer_get"},
                     {"id":"end","kind":"core.output"}],
            "connections":[{"from":{"node":"start","pin":"out"},"to":{"node":"d","pin":"in"}},
                           {"from":{"node":"start","pin":"out"},"to":{"node":"r","pin":"in"}},
                           {"from":{"node":"d","pin":"color"},"to":{"node":"r","pin":"color"}},
                           {"from":{"node":"d","pin":"out"},"to":{"node":"end","pin":"in"}}]}"#;
        let (asset, findings) = migrate_v1(text, &registry).unwrap();
        assert!(findings.is_empty(), "{findings:?}");
        assert_eq!(asset.format_version, FORMAT_VERSION);
        let ids: Vec<&str> = asset.nodes.iter().map(|n| n.id.as_str()).collect();
        assert_eq!(ids, ["start", "d", "r", "end"]);
        assert_eq!(asset.connections.len(), 3);
        assert_eq!(
            asset.node("r").unwrap().inputs["color"],
            BindingRecord::Current(match &asset.node("d").unwrap().outputs["color"] {
                BindingRecord::Current(id) => id.clone(),
                other => panic!("{other:?}"),
            })
        );
        assert!(migrate_v1(&asset.to_json(), &registry)
            .unwrap()
            .1
            .is_empty());
        assert!(migrate_v1(
            r#"{"format_version":1,"nodes":[{"id":"x","kind":"gone"}]}"#,
            &registry
        )
        .is_err());
    }
}
