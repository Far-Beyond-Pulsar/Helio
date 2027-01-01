//! A graph's binding table: its nodes' ports, the records the file holds, and
//! default wiring for what it leaves out. Pure data: no device. The compiler,
//! validation and editors all wire a graph this way.

use std::collections::{BTreeMap, HashMap, HashSet};

use helio_core::graph::host;
use helio_core::graph::ports::{
    bind_defaults, Bindings, ColumnType, Direction, Node, PortDecl, Source,
};
use helio_feature_api::NodeRegistry;

use crate::asset::{GraphAsset, NodeInstance};
use crate::v2::{from_records, to_records, BindingRecord, ColumnRecord, NodeBindings};

/// The nodes of a flat (sections expanded) graph in execution order, their
/// ports and what those are bound to.
pub struct Wiring {
    /// Node ids, in the order given.
    pub ids: Vec<String>,
    /// Each node's ports: its pins.
    pub ports: Vec<Vec<PortDecl>>,
    pub table: Bindings,
    /// Records the file holds that no longer fit the passes.
    pub problems: Vec<String>,
}

impl Wiring {
    pub fn nodes(&self) -> Vec<Node<'_>> {
        nodes(&self.ids, &self.ports)
    }

    pub fn index_of(&self) -> HashMap<&str, usize> {
        self.ids
            .iter()
            .enumerate()
            .map(|(n, id)| (id.as_str(), n))
            .collect()
    }
}

fn nodes<'a>(ids: &'a [String], ports: &'a [Vec<PortDecl>]) -> Vec<Node<'a>> {
    ids.iter()
        .zip(ports)
        .map(|(id, ports)| Node { id, ports })
        .collect()
}

/// What the file says `node`'s ports are bound to.
pub(crate) fn saved(node: &NodeInstance) -> NodeBindings {
    NodeBindings {
        inputs: node.inputs.clone(),
        outputs: node.outputs.clone(),
    }
}

/// Binds `ids`/`ports`: `records` (by node id) first, default wiring for the
/// rest. `supplied` are columns something outside these nodes produces.
pub fn wire(
    ids: Vec<String>,
    ports: Vec<Vec<PortDecl>>,
    records: &BTreeMap<String, NodeBindings>,
    columns: &[ColumnRecord],
    supplied: &[(String, ColumnType, Source)],
) -> Wiring {
    let nodes = nodes(&ids, &ports);
    let mut table = Bindings::new(&nodes);
    for port in ports.iter().flatten() {
        if let Some(source) = port.external {
            table.column(port.column, port.ty.ty, source);
        }
    }
    for (name, ty, source) in supplied {
        let column = table.column(name, *ty, *source);
        table.columns[column].source = *source;
    }
    // The renderer's depth, unless a node makes one (as the graph does).
    let writes_depth = ports.iter().flatten().any(|p| {
        p.direction != Direction::Input && p.external.is_none() && p.column == host::DEPTH.name
    });
    if !writes_depth {
        table.column(host::DEPTH.name, host::DEPTH.ty, Source::Host);
    }
    let problems = from_records(&mut table, &nodes, columns, records);
    bind_defaults(&mut table, &nodes);
    drop(nodes);
    Wiring {
        ids,
        ports,
        table,
        problems,
    }
}

/// Wires the nodes of `asset` named by `order` (indices into its nodes).
/// Sections must have been expanded ([`crate::sections::expand`]).
pub fn wiring(asset: &GraphAsset, order: &[usize], registry: &NodeRegistry) -> Wiring {
    let ids = order.iter().map(|&i| asset.nodes[i].id.clone()).collect();
    let ports = order
        .iter()
        .map(|&i| {
            let node = &asset.nodes[i];
            registry
                .get(&node.kind)
                .map_or_else(Vec::new, |d| d.ports(&node.params))
        })
        .collect();
    let records = order
        .iter()
        .map(|&i| (asset.nodes[i].id.clone(), saved(&asset.nodes[i])))
        .collect();
    wire(ids, ports, &records, &asset.columns, &[])
}

/// Writes `wiring` into `asset`: its column table and every node's records, so
/// nothing is left to default wiring. `asset` may hold sections; its nodes are
/// found wherever they are.
///
/// An input a node reads and writes through different ports (two passes of one
/// node), or one that would read last frame's value without asking for it, is
/// left out: the built passes decide it.
pub fn write_records(asset: &mut GraphAsset, wiring: &Wiring) {
    let mut table = wiring.table.clone();
    for (n, ports) in wiring.ports.iter().enumerate() {
        let written: HashSet<usize> = ports
            .iter()
            .zip(&table.ports[n])
            .filter(|(p, _)| p.direction != Direction::Input)
            .filter_map(|(_, b)| b.map(|b| b.column))
            .collect();
        for (p, port) in ports.iter().enumerate() {
            if port.direction == Direction::Input
                && table.ports[n][p]
                    .is_some_and(|b| written.contains(&b.column) || (b.previous && !port.previous))
            {
                table.ports[n][p] = None;
            }
        }
    }
    let (columns, mut records) = to_records(&table, &wiring.nodes());
    let mut used = HashSet::new();
    for node in asset
        .nodes
        .iter_mut()
        .chain(asset.sections.iter_mut().flat_map(|s| s.nodes.iter_mut()))
    {
        let Some(record) = records.remove(&node.id) else {
            continue;
        };
        for binding in record.inputs.values().chain(record.outputs.values()) {
            match binding {
                BindingRecord::Current(c) | BindingRecord::Previous { column: c, .. } => {
                    used.insert(c.clone());
                }
                BindingRecord::List(entries) => used.extend(entries.iter().cloned()),
            }
        }
        node.inputs = record.inputs;
        node.outputs = record.outputs;
    }
    asset.columns = columns
        .into_iter()
        .filter(|c| used.contains(&c.id))
        .collect();
}
