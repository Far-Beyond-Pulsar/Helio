//! Automatic layout of a render graph.
//!
//! Nodes are ordered by a stable topological sort of the execution wires (On
//! Frame Start first, the Output last). Runs of one palette category form a
//! lane (a row of the page): Scene Prep, Geometry, Lighting, and so on. A lane
//! wraps when it gets too wide, and each gets a labelled comment box.

use std::collections::HashMap;

use crate::asset::{GraphAsset, GraphComment};
use helio_feature_api::NodeRegistry;

/// Prefix of the ids of the comments this module creates. It replaces its own
/// on every run and leaves the author's alone.
pub const LANE_PREFIX: &str = "lane:";

// The editor's node metrics (Graphy's `LayoutMetrics` defaults), for a node
// with one pin row.
const NODE_HEIGHT: f32 = 60.0;
const HEADER_PAD_X: f32 = 9.0;
const GRID: f32 = 10.0;
/// Average glyph width of the title font, and slack on top: an estimate that is
/// a little wide only costs space.
const TITLE_GLYPH: f32 = 7.4;
const SLACK_X: f32 = 24.0;

const NODE_GAP: f32 = 110.0;
const ROW_GAP: f32 = 120.0;
const LANE_GAP: f32 = 170.0;
const COMMENT_PAD: f32 = 50.0;
const COMMENT_TITLE: f32 = 56.0;
const MAX_ROW_WIDTH: f32 = 5200.0;

fn width(title: &str) -> f32 {
    let header = HEADER_PAD_X * 2.0 + title.chars().count() as f32 * TITLE_GLYPH;
    (header.max(160.0) / GRID).ceil() * GRID + SLACK_X
}

fn title_of(asset: &GraphAsset, registry: &NodeRegistry, index: usize) -> String {
    let node = &asset.nodes[index];
    match asset.section_of(node) {
        Some(section) => section.name.clone(),
        None => registry
            .get(&node.kind)
            .map_or_else(|| node.kind.clone(), |d| d.title.clone()),
    }
}

/// The nodes in execution order.
fn order(asset: &GraphAsset) -> Vec<usize> {
    let index: HashMap<&str, usize> = asset
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.as_str(), i))
        .collect();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for wire in &asset.connections {
        if let (Some(&from), Some(&to)) = (
            index.get(wire.from.node.as_str()),
            index.get(wire.to.node.as_str()),
        ) {
            if from != to && !edges.contains(&(from, to)) {
                edges.push((from, to));
            }
        }
    }
    let mut order = crate::validate::topological_order(asset.nodes.len(), &edges);
    // A cycle leaves nodes out; they follow, so every node is placed.
    order.extend(
        (0..asset.nodes.len())
            .filter(|i| !order.contains(i))
            .collect::<Vec<_>>(),
    );
    order
}

/// Lays `asset` out. Positions every node and replaces the lane comments. A
/// graph with sections is one row (with each section's own nodes laid out as a
/// graph of their own).
pub fn auto_layout(asset: &mut GraphAsset, registry: &NodeRegistry) {
    asset.comments.retain(|c| !c.id.starts_with(LANE_PREFIX));
    let sectioned = asset.nodes.iter().any(|n| asset.section_of(n).is_some());
    if sectioned {
        for section in &mut asset.sections {
            let mut inner = GraphAsset {
                nodes: std::mem::take(&mut section.nodes),
                connections: section.connections.clone(),
                ..GraphAsset::default()
            };
            auto_layout(&mut inner, registry);
            section.nodes = inner.nodes;
        }
        let mut x = 0.0;
        for index in order(asset) {
            let next = x + width(&title_of(asset, registry, index)) + NODE_GAP;
            asset.nodes[index].position = [x, 0.0];
            x = next;
        }
        return;
    }

    let category = |asset: &GraphAsset, i: usize| {
        registry
            .get(&asset.nodes[i].kind)
            .map_or_else(String::new, |d| d.category.clone())
    };
    let mut lanes: Vec<(String, Vec<usize>)> = Vec::new();
    for index in order(asset) {
        let key = category(asset, index);
        match lanes.last_mut() {
            Some((last, members)) if *last == key => members.push(index),
            _ => lanes.push((key, vec![index])),
        }
    }
    let mut y = 0.0;
    for (lane, (key, members)) in lanes.iter().enumerate() {
        let (mut x, mut row_y, mut max_x) = (0.0_f32, y, 0.0_f32);
        for &index in members {
            let w = width(&title_of(asset, registry, index));
            if x > 0.0 && x + w > MAX_ROW_WIDTH {
                x = 0.0;
                row_y += NODE_HEIGHT + ROW_GAP;
            }
            asset.nodes[index].position = [x, row_y];
            x += w;
            max_x = max_x.max(x);
            x += NODE_GAP;
        }
        let comment = lane_comment(
            asset,
            lane,
            key,
            members,
            (0.0, y, max_x, row_y + NODE_HEIGHT),
        );
        asset.comments.push(comment);
        y = row_y + NODE_HEIGHT + LANE_GAP;
    }
}

/// A comment box around a lane.
fn lane_comment(
    asset: &GraphAsset,
    lane: usize,
    key: &str,
    members: &[usize],
    bounds: (f32, f32, f32, f32),
) -> GraphComment {
    const PALETTE: [[f32; 4]; 6] = [
        [0.20, 0.45, 0.80, 0.16],
        [0.80, 0.50, 0.15, 0.16],
        [0.30, 0.70, 0.40, 0.16],
        [0.70, 0.35, 0.75, 0.16],
        [0.80, 0.30, 0.30, 0.16],
        [0.45, 0.65, 0.75, 0.16],
    ];
    let title = key.strip_prefix("Passes: ").unwrap_or(key);
    let title = if title.is_empty() || title == "Graph" {
        "Frame"
    } else {
        title
    };
    GraphComment {
        id: format!("{LANE_PREFIX}{lane}"),
        text: title.to_string(),
        position: [
            bounds.0 - COMMENT_PAD,
            bounds.1 - COMMENT_PAD - COMMENT_TITLE,
        ],
        size: [
            bounds.2 - bounds.0 + COMMENT_PAD * 2.0,
            bounds.3 - bounds.1 + COMMENT_PAD * 2.0 + COMMENT_TITLE,
        ],
        color: PALETTE[lane % PALETTE.len()],
        nodes: members.iter().map(|&i| asset.nodes[i].id.clone()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::{Connection, NodeInstance, PinRef};
    use helio_feature_api::NodeDescriptor;

    #[test]
    fn lanes_follow_the_chain_and_nodes_do_not_overlap() {
        let mut registry = crate::core_registry();
        for (kind, category) in [("t.a", "Passes: Alpha"), ("t.b", "Passes: Beta")] {
            registry.register(NodeDescriptor::new(kind, kind, category, "", |_| Ok(())));
        }
        let mut asset = GraphAsset::default();
        for (id, kind) in [("b", "t.b"), ("a1", "t.a"), ("a2", "t.a")] {
            asset.nodes.push(NodeInstance::new(id, kind));
        }
        for (a, b) in [("a1", "a2"), ("a2", "b")] {
            asset.connections.push(Connection {
                from: PinRef::new(a, "out"),
                to: PinRef::new(b, "in"),
            });
        }
        auto_layout(&mut asset, &registry);
        let at = |id: &str| asset.node(id).unwrap().position;
        assert!(at("a1")[0] < at("a2")[0]);
        assert!(at("b")[1] > at("a1")[1]);
        assert_eq!(asset.comments.len(), 2);
        assert_eq!(asset.comments[0].text, "Alpha");
    }
}
