//! Checks a graph asset against the node registry, orders its nodes and checks
//! their wiring.
//!
//! Rules a graph follows:
//!
//! * a connection is an execution wire; data is not wired, each port names a
//!   column ([`crate::wiring`]);
//! * every node builds, ordered by the chain (ties by the order the nodes were
//!   authored). A node with `enabled` set to `false` is bypassed instead;
//! * exactly one On Frame Start node starts and one Output node ends the chain.

use std::collections::{HashMap, HashSet};
use std::fmt;

use helio_core::graph::host;
use helio_core::graph::ports::{check, run_set, BindErrorKind, Direction};
use helio_feature_api::NodeRegistry;
use serde_json::Value;

use crate::asset::{GraphAsset, NodeInstance};
use crate::core_nodes::{ON_FRAME_START, OUTPUT};
use crate::wiring::{wiring, Wiring};

/// The flow pins of every node.
const FLOW_IN: &str = "in";
const FLOW_OUT: &str = "out";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    /// The graph cannot be built.
    Error,
    /// The graph builds; the author probably wants to look.
    Warning,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: Severity,
    /// The node it concerns, if one.
    pub node: Option<String>,
    pub message: String,
}

impl Diagnostic {
    pub(crate) fn error(node: Option<&str>, message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Error,
            node: node.map(str::to_owned),
            message: message.into(),
        }
    }

    pub(crate) fn warning(node: Option<&str>, message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Warning,
            node: node.map(str::to_owned),
            message: message.into(),
        }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let level = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
        };
        match &self.node {
            Some(node) => write!(f, "{level}: {node}: {}", self.message),
            None => write!(f, "{level}: {}", self.message),
        }
    }
}

/// Which nodes to build, and in what order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// Node indices into [`Validation::flat`]'s nodes, in execution order.
    /// Disabled nodes are not in it.
    pub order: Vec<usize>,
    /// Every node in execution order, disabled ones in their place: what the
    /// wiring is made over.
    pub all: Vec<usize>,
    /// Nodes with `enabled: false`, which build nothing.
    pub disabled: Vec<usize>,
}

/// The result of [`validate`]: every finding, and a plan if none is an error.
#[derive(Clone, Debug, Default)]
pub struct Validation {
    pub diagnostics: Vec<Diagnostic>,
    pub plan: Option<Plan>,
    /// The graph the plan is about: the asset with its sections expanded.
    pub flat: Option<GraphAsset>,
}

impl Validation {
    pub fn errors(&self) -> impl Iterator<Item = &Diagnostic> {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == Severity::Error)
    }

    pub fn has_errors(&self) -> bool {
        self.errors().next().is_some()
    }

    /// What the graph builds, as a hash: the nodes that execute, in build
    /// order, with their ids, parameters and wiring. Layout, comments and
    /// sections are not in it, so two files with one key build the same
    /// pipeline (a host rebuilds a renderer only when the key changes).
    /// `None` when the graph does not validate.
    pub fn build_key(&self, registry: &NodeRegistry) -> Option<u64> {
        use std::hash::{Hash, Hasher};
        let plan = self.plan.as_ref()?;
        let flat = self.flat.as_ref()?;
        let wiring = wiring(flat, &plan.all, registry);
        let index = wiring.index_of();
        let table = &wiring.table;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        let column = |c: usize| (&table.columns[c].name, table.columns[c].ty.to_string());
        for &i in &plan.order {
            let node = &flat.nodes[i];
            let Some(descriptor) = registry.get(&node.kind) else {
                continue;
            };
            node.id.hash(&mut hasher);
            node.kind.hash(&mut hasher);
            serde_json::to_string(&descriptor.effective_params(&node.params))
                .unwrap_or_default()
                .hash(&mut hasher);
            let n = index[node.id.as_str()];
            for (p, port) in wiring.ports[n].iter().enumerate() {
                port.label.hash(&mut hasher);
                table.ports[n][p]
                    .map(|b| (column(b.column), b.previous))
                    .hash(&mut hasher);
                if let Some(entries) = table.lists.get(&(n, p)) {
                    entries
                        .iter()
                        .map(|b| column(b.column))
                        .collect::<Vec<_>>()
                        .hash(&mut hasher);
                }
            }
        }
        Some(hasher.finish())
    }
}

/// Whether a node is bypassed.
pub fn is_disabled(node: &NodeInstance) -> bool {
    matches!(node.params.get("enabled"), Some(Value::Bool(false)))
}

/// Checks `asset` as a pipeline: its sections are expanded, the graph is
/// ordered and its wiring checked, that something draws the output included.
pub fn validate(asset: &GraphAsset, registry: &NodeRegistry) -> Validation {
    validate_with(asset, registry, true)
}

/// [`validate`], with or without the check that something writes the output (a
/// secondary view's graph ends where its requester reads it).
pub(crate) fn validate_with(
    asset: &GraphAsset,
    registry: &NodeRegistry,
    output: bool,
) -> Validation {
    let expanded = crate::sections::expand(asset);
    let mut validation = validate_flat(&expanded.asset, registry);
    if let Some(plan) = &validation.plan {
        let wiring = wiring(&expanded.asset, &plan.all, registry);
        let found = check_wiring(&expanded.asset, plan, &wiring, registry, output);
        validation.diagnostics.extend(found);
    }
    validation.diagnostics.splice(0..0, expanded.diagnostics);
    if validation.has_errors() {
        validation.plan = None;
    }
    validation.flat = Some(expanded.asset);
    validation
}

/// What the binding table says: ports that do not fit, and what has no producer.
fn check_wiring(
    asset: &GraphAsset,
    plan: &Plan,
    wiring: &Wiring,
    registry: &NodeRegistry,
    output: bool,
) -> Vec<Diagnostic> {
    let mut found = Vec::new();
    for problem in &wiring.problems {
        found.push(Diagnostic::warning(None, problem.clone()));
    }
    let nodes = wiring.nodes();
    let table = &wiring.table;
    for error in check(table, &nodes) {
        let message = match error.kind {
            BindErrorKind::Refused(why) => {
                format!("port `{}`: the column does not fit ({why:?})", error.port)
            }
            // A node of several passes may read what its own later pass
            // writes: the built graph checks that per pass.
            BindErrorKind::NoWriter => {
                let n = wiring.ids.iter().position(|id| *id == error.node);
                let own = n.is_some_and(|n| {
                    let bound = wiring.ports[n]
                        .iter()
                        .position(|p| p.label == error.port)
                        .and_then(|p| table.ports[n][p]);
                    wiring.ports[n].iter().zip(&table.ports[n]).any(|(p, b)| {
                        p.direction != Direction::Input
                            && b.zip(bound).is_some_and(|(a, b)| a.column == b.column)
                    })
                });
                if own {
                    continue;
                }
                format!("port `{}`: read before anything writes it", error.port)
            }
            // Checked per pass when the graph is built.
            BindErrorKind::Conflict | BindErrorKind::Attachments => continue,
        };
        found.push(Diagnostic::error(Some(&error.node), message));
    }
    let disabled: HashSet<usize> = plan.disabled.iter().copied().collect();
    let member: Vec<bool> = plan.all.iter().map(|i| !disabled.contains(i)).collect();
    let present = vec![true; table.columns.len()];
    let run = run_set(table, &nodes, &member, &present);
    for (standins, what) in [
        (&run.off, "the pass is off"),
        (&run.blank, "it reads a blank"),
    ] {
        for s in standins.iter() {
            // What a pass added on request writes is connected in the built
            // graph, though no node here has a port for it.
            let on_request = wiring
                .ids
                .iter()
                .position(|id| *id == s.node)
                .and_then(|n| wiring.ports[n].iter().find(|p| p.label == s.port))
                .is_some_and(|port| registry.supplied().contains(&port.column));
            if on_request {
                continue;
            }
            let column = if s.column.is_empty() {
                "nothing is connected".to_owned()
            } else {
                format!("nothing writes `{}`", s.column)
            };
            found.push(Diagnostic::warning(
                Some(&s.node),
                format!("port `{}`: {column}; {what}", s.port),
            ));
        }
    }
    // Something must draw the frame (graphs of nodes without ports aside).
    let has_ports = wiring.ports.iter().any(|p| !p.is_empty());
    let draws = wiring
        .ports
        .iter()
        .enumerate()
        .filter(|(n, _)| member[*n])
        .flat_map(|(n, ports)| ports.iter().zip(&table.ports[n]))
        .any(|(p, b)| {
            p.direction != Direction::Input
                && b.is_some_and(|b| table.columns[b.column].name == host::TARGET.name)
        });
    // Or the presenter shows what the nodes made of the chain it reads.
    let presented = registry.presenter().is_some_and(|presenter| {
        presenter
            .ports
            .iter()
            .filter(|p| p.direction == Direction::Input && p.chain)
            .all(|read| {
                wiring.ports.iter().enumerate().any(|(n, ports)| {
                    member[n]
                        && ports.iter().any(|p| {
                            p.direction != Direction::Input && p.chain && p.column == read.column
                        })
                })
            })
    });
    if output && has_ports && !draws && !presented {
        found.push(Diagnostic::error(
            None,
            "the final output is never written: no node writes `target`",
        ));
    }
    let _ = asset;
    found
}

fn validate_flat(asset: &GraphAsset, registry: &NodeRegistry) -> Validation {
    let mut diagnostics: Vec<Diagnostic> = Vec::new();
    let mut index_of: HashMap<&str, usize> = HashMap::new();
    for (index, node) in asset.nodes.iter().enumerate() {
        if index_of.insert(node.id.as_str(), index).is_some() {
            diagnostics.push(Diagnostic::error(
                Some(&node.id),
                "node id is used more than once",
            ));
        }
    }
    let mut columns = HashSet::new();
    let mut column_ids = HashSet::new();
    for column in &asset.columns {
        if !columns.insert((&column.name, &column.ty)) || !column_ids.insert(&column.id) {
            diagnostics.push(Diagnostic::error(
                None,
                format!("column `{}` ({}) is listed twice", column.name, column.ty),
            ));
        }
    }

    for node in &asset.nodes {
        match registry.get(&node.kind) {
            Some(descriptor) => {
                if let Some(reason) = descriptor.unsupported {
                    if !is_disabled(node) {
                        diagnostics.push(Diagnostic::warning(
                            Some(&node.id),
                            format!("builds nothing: {reason}"),
                        ));
                    }
                }
                let ports = descriptor.ports(&node.params);
                for label in node.inputs.keys().chain(node.outputs.keys()) {
                    if !ports.iter().any(|p| p.label == label) {
                        diagnostics.push(Diagnostic::warning(
                            Some(&node.id),
                            format!("has no port `{label}`"),
                        ));
                    }
                }
            }
            None => diagnostics.push(Diagnostic::error(
                Some(&node.id),
                match registry.absence(&node.kind) {
                    Some(reason) => format!("missing node `{}` ({reason})", node.kind),
                    None => format!("unknown node kind `{}`", node.kind),
                },
            )),
        }
    }

    let mut edges: Vec<(usize, usize)> = Vec::new();
    for connection in &asset.connections {
        let (from, to) = (&connection.from, &connection.to);
        let (Some(&from_idx), Some(&to_idx)) = (
            index_of.get(from.node.as_str()),
            index_of.get(to.node.as_str()),
        ) else {
            diagnostics.push(Diagnostic::error(
                None,
                format!(
                    "wire {}.{} -> {}.{} names a missing node",
                    from.node, from.pin, to.node, to.pin
                ),
            ));
            continue;
        };
        if from.pin != FLOW_OUT || to.pin != FLOW_IN {
            diagnostics.push(Diagnostic::error(
                Some(&to.node),
                format!(
                    "`{}.{}` -> `{}.{}` is not an execution wire",
                    from.node, from.pin, to.node, to.pin
                ),
            ));
            continue;
        }
        if !edges.contains(&(from_idx, to_idx)) {
            edges.push((from_idx, to_idx));
        }
    }

    for (kind, name) in [(OUTPUT, "Output"), (ON_FRAME_START, "On Frame Start")] {
        let found = asset.nodes.iter().filter(|n| n.kind == kind).count();
        if found != 1 {
            diagnostics.push(Diagnostic::error(
                None,
                format!("a render graph needs exactly one {name} node, found {found}"),
            ));
        }
    }
    if let Some(node) = find_cycle(asset.nodes.len(), &edges) {
        diagnostics.push(Diagnostic::error(
            Some(&asset.nodes[node].id),
            "is part of a cycle",
        ));
    }
    if diagnostics.iter().any(|d| d.severity == Severity::Error) {
        return Validation {
            diagnostics,
            plan: None,
            flat: None,
        };
    }

    let disabled: Vec<usize> = (0..asset.nodes.len())
        .filter(|&i| is_disabled(&asset.nodes[i]))
        .collect();

    // A node the chain from On Frame Start does not reach still builds, but
    // nothing orders it.
    if let Some(start) = asset.nodes.iter().position(|n| n.kind == ON_FRAME_START) {
        let mut reached: HashSet<usize> = HashSet::from([start]);
        let mut pending = vec![start];
        while let Some(node) = pending.pop() {
            for &(from, to) in &edges {
                if from == node && reached.insert(to) {
                    pending.push(to);
                }
            }
        }
        for index in 0..asset.nodes.len() {
            if !reached.contains(&index) && !disabled.contains(&index) {
                diagnostics.push(Diagnostic::warning(
                    Some(&asset.nodes[index].id),
                    "is not on the execution chain from On Frame Start",
                ));
            }
        }
    }

    let all = topological_order(asset.nodes.len(), &edges);
    let order = all
        .iter()
        .copied()
        .filter(|i| !disabled.contains(i))
        .collect();
    Validation {
        diagnostics,
        plan: Some(Plan {
            order,
            all,
            disabled,
        }),
        flat: None,
    }
}

/// Dependencies first, ties by the order nodes were authored. `edges` is
/// acyclic.
pub(crate) fn topological_order(count: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    let mut remaining = vec![0usize; count];
    for &(_, to) in edges {
        remaining[to] += 1;
    }
    let mut ready: std::collections::BTreeSet<usize> =
        (0..count).filter(|&i| remaining[i] == 0).collect();
    let mut order = Vec::with_capacity(count);
    while let Some(next) = ready.pop_first() {
        order.push(next);
        for &(from, to) in edges {
            if from == next {
                remaining[to] -= 1;
                if remaining[to] == 0 {
                    ready.insert(to);
                }
            }
        }
    }
    order
}

/// A node on a cycle, if the edges have one.
fn find_cycle(count: usize, edges: &[(usize, usize)]) -> Option<usize> {
    let order = topological_order(count, edges);
    (order.len() < count).then(|| {
        (0..count)
            .find(|i| !order.contains(i))
            .expect("a remaining node")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::{Connection, PinRef};
    use helio_core::graph::ports::{Access, Contract, Io, Port, Ports, Texture, TextureType};
    use helio_feature_api::NodeDescriptor;
    use serde_json::json;

    const COLOR: Contract<Texture> = Contract::texture(
        "color",
        TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
    );

    #[allow(dead_code)] // only declared, never built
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

    fn registry() -> NodeRegistry {
        let mut registry = crate::core_registry();
        registry.register(NodeDescriptor::new("t.flow", "F", "Test", "", |_| Ok(())));
        registry.register(
            NodeDescriptor::new("t.draw", "D", "Test", "", |_| Ok(())).with_ports::<Draw>(),
        );
        registry.register(
            NodeDescriptor::new("t.read", "R", "Test", "", |_| Ok(())).with_ports::<Read>(),
        );
        registry
    }

    fn graph() -> GraphAsset {
        let mut asset = GraphAsset::default();
        asset.nodes.push(NodeInstance::new("start", ON_FRAME_START));
        asset.nodes.push(NodeInstance::new("out", OUTPUT));
        asset
    }

    fn wire(a: &str, b: &str) -> Connection {
        Connection {
            from: PinRef::new(a, "out"),
            to: PinRef::new(b, "in"),
        }
    }

    #[test]
    fn requires_one_start_and_one_output() {
        assert!(validate(&GraphAsset::default(), &registry()).has_errors());
        assert!(!validate(&graph(), &registry()).has_errors());
    }

    #[test]
    fn disabled_nodes_keep_their_place_but_do_not_build() {
        let mut asset = graph();
        asset.nodes.push(NodeInstance::new("a", "t.flow"));
        asset.nodes.push(NodeInstance::new("b", "t.flow"));
        asset.nodes[3].params.insert("enabled".into(), json!(false));
        asset.connections = vec![wire("start", "a"), wire("a", "b"), wire("b", "out")];
        let plan = validate(&asset, &registry()).plan.expect("valid");
        assert_eq!(plan.disabled, vec![3]);
        assert!(!plan.order.contains(&3) && plan.all.contains(&3));
    }

    #[test]
    fn a_node_of_an_absent_kind_names_why_it_is_missing() {
        let mut asset = graph();
        asset
            .nodes
            .push(NodeInstance::new("gone", "plugin.pass.gone"));
        let mut registry = registry();
        registry.mark_absent("plugin.pass.gone", "plugin pulsar.x disabled");
        let result = validate(&asset, &registry);
        let messages: Vec<_> = result.errors().map(|d| d.message.clone()).collect();
        assert_eq!(
            messages,
            ["missing node `plugin.pass.gone` (plugin pulsar.x disabled)"]
        );
        assert!(result.plan.is_none());
    }

    #[test]
    fn rejects_data_wires_and_cycles() {
        let mut asset = graph();
        asset.nodes.push(NodeInstance::new("a", "t.flow"));
        asset.nodes.push(NodeInstance::new("b", "t.flow"));
        let mut data = wire("a", "b");
        data.from.pin = "color".into();
        asset.connections = vec![data, wire("b", "a")];
        assert!(validate(&asset, &registry())
            .errors()
            .any(|d| d.message.contains("not an execution wire")));
        asset.connections = vec![wire("a", "b"), wire("b", "a")];
        assert!(validate(&asset, &registry())
            .errors()
            .any(|d| d.message.contains("cycle")));
    }

    #[test]
    fn reports_missing_output_and_unread_inputs() {
        let mut asset = graph();
        asset.nodes.push(NodeInstance::new("r", "t.read"));
        asset.connections = vec![wire("start", "r"), wire("r", "out")];
        let validation = validate(&asset, &registry());
        assert!(validation
            .errors()
            .any(|d| d.message.contains("final output")));
        assert!(validation
            .diagnostics
            .iter()
            .any(|d| d.severity == Severity::Warning && d.message.contains("nothing")));
    }

    #[test]
    fn an_unsupported_node_is_reported_but_still_builds() {
        let mut registry = registry();
        registry.register(
            NodeDescriptor::new("t.caps", "Caps", "Test", "", |_| Ok(()))
                .with_unsupported("the platform cannot do this"),
        );
        let mut asset = graph();
        asset.nodes.push(NodeInstance::new("caps", "t.caps"));
        asset.connections = vec![wire("start", "caps"), wire("caps", "out")];
        let validation = validate(&asset, &registry);
        assert!(validation
            .diagnostics
            .iter()
            .any(|d| d.message.contains("builds nothing")));
        assert!(validation.plan.is_some());
    }
}
