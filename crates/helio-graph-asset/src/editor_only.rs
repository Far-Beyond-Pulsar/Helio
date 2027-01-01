//! Leaving the editor's nodes out of a graph that ships in a game.
//!
//! Some nodes draw what only an editor shows (`NodeDescriptor::editor_only`):
//! selection outlines, editor grids, a VR editor's panels. A game does not
//! have them, and a graph naming a node it lacks does not build. Whoever ships
//! a graph takes them out first ([`without_editor_only`]), where the node
//! types are still known.

use helio_core::graph::ports::{apply_bypass, Node};
use helio_feature_api::NodeRegistry;

use crate::asset::{Connection, GraphAsset};
use crate::validate::{topological_order, Diagnostic, Severity};
use crate::wiring::{wiring, write_records};

/// `asset` without its editor-only nodes, as a game runs it: the flow chain is
/// joined over each one, and what read something it drew over reads what the
/// node itself read. `None` when the graph has none. The result has its
/// sections expanded (they are canvas organisation). Fails when the sections
/// cannot be expanded.
pub fn without_editor_only(
    asset: &GraphAsset,
    registry: &NodeRegistry,
) -> Result<Option<GraphAsset>, Vec<Diagnostic>> {
    let editors = |kind: &str| registry.get(kind).is_some_and(|d| d.editor_only);
    if !asset.kinds().into_iter().any(editors) {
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

    let index: std::collections::HashMap<&str, usize> = out
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.as_str(), i))
        .collect();
    let edges: Vec<(usize, usize)> = out
        .connections
        .iter()
        .filter_map(|c| {
            Some((
                *index.get(c.from.node.as_str())?,
                *index.get(c.to.node.as_str())?,
            ))
        })
        .collect();
    let mut order = topological_order(out.nodes.len(), &edges);
    order.extend(
        (0..out.nodes.len())
            .filter(|i| !order.contains(i))
            .collect::<Vec<_>>(),
    );
    let mut wiring = wiring(&out, &order, registry);
    let runs: Vec<bool> = order
        .iter()
        .map(|&i| !editors(&out.nodes[i].kind))
        .collect();
    let nodes: Vec<Node<'_>> = wiring
        .ids
        .iter()
        .zip(&wiring.ports)
        .map(|(id, ports)| Node { id, ports })
        .collect();
    apply_bypass(&mut wiring.table, &nodes, &runs);
    drop(nodes);
    write_records(&mut out, &wiring);

    // In the nodes' order: the wires joined over them are added in it, and
    // the same graph has to ship as the same bytes every time.
    let removed: Vec<String> = out
        .nodes
        .iter()
        .filter(|n| editors(&n.kind))
        .map(|n| n.id.clone())
        .collect();
    for id in &removed {
        let (into, out_of): (Vec<Connection>, Vec<Connection>) = (
            out.connections
                .iter()
                .filter(|c| &c.to.node == id)
                .cloned()
                .collect(),
            out.connections
                .iter()
                .filter(|c| &c.from.node == id)
                .cloned()
                .collect(),
        );
        out.connections
            .retain(|c| &c.to.node != id && &c.from.node != id);
        for before in &into {
            for after in &out_of {
                let joined = Connection {
                    from: before.from.clone(),
                    to: after.to.clone(),
                };
                if !out.connections.contains(&joined) {
                    out.connections.push(joined);
                }
            }
        }
    }
    out.nodes.retain(|n| !removed.contains(&n.id));
    out.zip_ties.clear();
    for comment in &mut out.comments {
        comment.nodes.retain(|id| !removed.contains(id));
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::{NodeInstance, PinRef};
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
    struct Outline(Port<Texture>, Port<Texture>);
    impl Ports for Outline {
        fn declare(io: &mut Io) -> Self {
            let color = io.read("color", COLOR);
            let out = io.write(
                "outlined",
                Contract::texture(
                    "outlined",
                    TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
                ),
                Access::ColorAttachment,
            );
            io.bypass(color, out);
            Self(color, out)
        }
    }
    #[allow(dead_code)]
    struct Read(Port<Texture>);
    impl Ports for Read {
        fn declare(io: &mut Io) -> Self {
            Self(io.read(
                "in",
                Contract::texture(
                    "outlined",
                    TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
                ),
            ))
        }
    }

    #[test]
    fn consumers_of_an_editor_node_read_what_it_read() {
        let mut registry = crate::core_registry();
        registry
            .register(NodeDescriptor::new("t.draw", "D", "T", "", |_| Ok(())).with_ports::<Draw>());
        registry.register(
            NodeDescriptor::new("t.outline", "O", "T", "", |_| Ok(()))
                .with_ports::<Outline>()
                .editor_only(),
        );
        registry
            .register(NodeDescriptor::new("t.read", "R", "T", "", |_| Ok(())).with_ports::<Read>());
        let mut asset = GraphAsset::default();
        for (id, kind) in [("d", "t.draw"), ("o", "t.outline"), ("r", "t.read")] {
            asset.nodes.push(NodeInstance::new(id, kind));
        }
        for (a, b) in [("d", "o"), ("o", "r")] {
            asset.connections.push(Connection {
                from: PinRef::new(a, "out"),
                to: PinRef::new(b, "in"),
            });
        }
        let game = without_editor_only(&asset, &registry)
            .unwrap()
            .expect("there is an editor node");
        assert!(game.node("o").is_none());
        assert_eq!(game.connections.len(), 1);
        let column = |record: &BindingRecord| match record {
            BindingRecord::Current(id) => game
                .columns
                .iter()
                .find(|c| &c.id == id)
                .map(|c| c.name.clone()),
            _ => None,
        };
        assert_eq!(
            column(&game.node("r").unwrap().inputs["in"]).as_deref(),
            Some("color")
        );
        assert!(without_editor_only(&game, &registry).unwrap().is_none());
    }

    #[test]
    fn the_same_graph_ships_the_same_way_every_time() {
        let mut registry = crate::core_registry();
        for kind in ["t.draw", "t.read"] {
            registry.register(NodeDescriptor::new(kind, kind, "T", "", |_| Ok(())));
        }
        registry.register(NodeDescriptor::new("t.editor", "E", "T", "", |_| Ok(())).editor_only());
        let mut asset = GraphAsset::default();
        for i in 0..16 {
            for (name, kind) in [("d", "t.draw"), ("e", "t.editor"), ("r", "t.read")] {
                asset
                    .nodes
                    .push(NodeInstance::new(format!("{name}{i}"), kind));
            }
            for (a, b) in [("d", "e"), ("e", "r")] {
                asset.connections.push(Connection {
                    from: PinRef::new(format!("{a}{i}"), "out"),
                    to: PinRef::new(format!("{b}{i}"), "in"),
                });
            }
        }
        let game = without_editor_only(&asset, &registry)
            .unwrap()
            .expect("there are editor nodes");
        let joined: Vec<(&str, &str)> = game
            .connections
            .iter()
            .map(|wire| (wire.from.node.as_str(), wire.to.node.as_str()))
            .collect();
        let expected: Vec<(String, String)> = (0..16)
            .map(|i| (format!("d{i}"), format!("r{i}")))
            .collect();
        let expected: Vec<(&str, &str)> = expected
            .iter()
            .map(|(from, to)| (from.as_str(), to.as_str()))
            .collect();
        assert_eq!(joined, expected);
    }
}
