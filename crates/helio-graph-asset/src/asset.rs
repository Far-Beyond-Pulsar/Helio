//! The saved form of a render graph (format 2): nodes with parameters, the
//! column each port is bound to, and the execution (flow) wires.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::v2::{BindingRecord, ColumnRecord};

/// File extension of a render-graph asset.
pub const EXTENSION: &str = "rendergraph";
/// Current `format_version`. Older files are converted by [`crate::migrate_v1`].
pub const FORMAT_VERSION: u32 = 2;

/// Node parameters by key.
pub use helio_feature_api::Params;

/// Editor-only wire grouping, persisted with the graph so canvas layout survives reloads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphZipTie {
    pub position: [f32; 2],
    #[serde(default = "default_zip_tie_straight_length")]
    pub straight_length: f32,
    pub wires: Vec<GraphZipTieEdge>,
}

fn default_zip_tie_straight_length() -> f32 {
    80.0
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphZipTieEdge {
    pub source_node: String,
    pub source_pin: String,
    pub target_node: String,
    pub target_pin: String,
}

/// One end of a flow wire.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PinRef {
    pub node: String,
    pub pin: String,
}

impl PinRef {
    pub fn new(node: impl Into<String>, pin: impl Into<String>) -> Self {
        Self {
            node: node.into(),
            pin: pin.into(),
        }
    }
}

/// An execution wire. Data is not wired: each port names its column.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Connection {
    pub from: PinRef,
    pub to: PinRef,
}

/// A node placed in the graph.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeInstance {
    /// Unique within the asset.
    pub id: String,
    /// The [`NodeDescriptor::kind`](crate::NodeDescriptor::kind) it instantiates.
    pub kind: String,
    #[serde(default)]
    pub params: Params,
    /// Canvas position, editor-only.
    #[serde(default)]
    pub position: [f32; 2],
    /// The column each input port is bound to, by port label. A port left out
    /// is wired by default when the graph is built; the empty column id keeps
    /// it disconnected.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, BindingRecord>,
    /// Outputs, and ports that read and write one column.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub outputs: BTreeMap<String, BindingRecord>,
}

impl NodeInstance {
    pub fn new(id: impl Into<String>, kind: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            kind: kind.into(),
            params: Params::default(),
            position: [0.0; 2],
            inputs: BTreeMap::new(),
            outputs: BTreeMap::new(),
        }
    }
}

/// A labelled box drawn around a group of nodes, editor-only.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphComment {
    pub id: String,
    pub text: String,
    pub position: [f32; 2],
    pub size: [f32; 2],
    /// Normalised RGBA.
    pub color: [f32; 4],
    /// Nodes the box surrounds.
    #[serde(default)]
    pub nodes: Vec<String>,
}

/// A flow pin a section shows on the outside: where the chain crosses its
/// boundary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SectionPort {
    /// Id of the pin on the section's node, and of the matching pin on its
    /// entry or exit inside.
    pub name: String,
}

/// A named group of nodes shown as one node (a collapsed graph in the editor).
/// A section is organisation only: it is expanded in place before the graph is
/// checked or built, so the pipeline is the one its nodes would make unboxed.
///
/// Inside, [`SECTION_ENTRY`] stands for the section's input pins (as the source
/// of wires) and [`SECTION_EXIT`] for its output pins (as their target).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphSection {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub inputs: Vec<SectionPort>,
    #[serde(default)]
    pub outputs: Vec<SectionPort>,
    #[serde(default)]
    pub nodes: Vec<NodeInstance>,
    #[serde(default)]
    pub connections: Vec<Connection>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zip_ties: Vec<GraphZipTie>,
}

/// Prefix of the kind of a node standing for a section: `section:<id>`.
pub const SECTION_PREFIX: &str = "section:";
/// The pseudo node inside a section whose output pins are the section's inputs.
pub const SECTION_ENTRY: &str = "$entry";
/// The pseudo node inside a section whose input pins are the section's outputs.
pub const SECTION_EXIT: &str = "$exit";

/// A render graph asset (`.rendergraph`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphAsset {
    pub format_version: u32,
    pub name: String,
    pub description: String,
    /// The buffers the ports are bound to, identified by `(name, type)`.
    pub columns: Vec<ColumnRecord>,
    pub nodes: Vec<NodeInstance>,
    pub connections: Vec<Connection>,
    #[serde(default)]
    pub comments: Vec<GraphComment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zip_ties: Vec<GraphZipTie>,
    /// Groups of nodes shown as single nodes; each is placed by a `section:<id>` node.
    #[serde(default)]
    pub sections: Vec<GraphSection>,
}

impl Default for GraphAsset {
    fn default() -> Self {
        Self {
            format_version: FORMAT_VERSION,
            name: String::new(),
            description: String::new(),
            columns: Vec::new(),
            nodes: Vec::new(),
            connections: Vec::new(),
            comments: Vec::new(),
            zip_ties: Vec::new(),
            sections: Vec::new(),
        }
    }
}

impl GraphAsset {
    pub fn node(&self, id: &str) -> Option<&NodeInstance> {
        self.nodes.iter().find(|node| node.id == id)
    }

    /// The section a `section:<id>` node stands for.
    pub fn section_of(&self, node: &NodeInstance) -> Option<&GraphSection> {
        let id = node.kind.strip_prefix(SECTION_PREFIX)?;
        self.sections.iter().find(|section| section.id == id)
    }

    /// Every node kind the graph uses, its sections' included.
    pub fn kinds(&self) -> std::collections::BTreeSet<&str> {
        self.nodes
            .iter()
            .chain(self.sections.iter().flat_map(|section| &section.nodes))
            .map(|node| node.kind.as_str())
            .collect()
    }

    /// An id not used by any node, `prefix` followed by a number.
    pub fn fresh_id(&self, prefix: &str) -> String {
        (1..)
            .map(|n| format!("{prefix}{n}"))
            .find(|id| self.node(id).is_none())
            .expect("an unbounded range yields an unused id")
    }

    /// Reads a file of the current format. An older one is an error here;
    /// [`crate::migrate_v1`] reads it.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let value: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("invalid render graph: {e}"))?;
        let version = format_version(&value);
        if version != FORMAT_VERSION {
            return Err(if version > FORMAT_VERSION {
                format!(
                    "render graph format {version} is newer than this build supports ({FORMAT_VERSION})"
                )
            } else {
                format!("render graph format {version} needs converting to {FORMAT_VERSION}")
            });
        }
        serde_json::from_value(value).map_err(|e| format!("invalid render graph: {e}"))
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("a graph asset is always serializable")
    }
}

/// The `format_version` a parsed file states; a file without one is current.
pub(crate) fn format_version(value: &serde_json::Value) -> u32 {
    value
        .get("format_version")
        .and_then(serde_json::Value::as_u64)
        .map_or(FORMAT_VERSION, |v| u32::try_from(v).unwrap_or(u32::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_rejects_other_formats() {
        let mut asset = GraphAsset {
            name: "x".into(),
            ..Default::default()
        };
        let mut node = NodeInstance::new("n1", "core.output");
        node.position = [1.0, 2.0];
        node.inputs
            .insert("in".into(), BindingRecord::Current(String::new()));
        asset.nodes.push(node);
        assert_eq!(GraphAsset::from_json(&asset.to_json()).unwrap(), asset);
        assert!(GraphAsset::from_json(r#"{"format_version": 99}"#).is_err());
        assert!(GraphAsset::from_json(r#"{"format_version": 1}"#)
            .unwrap_err()
            .contains("converting"));
        assert_eq!(asset.fresh_id("n"), "n2");
    }
}
