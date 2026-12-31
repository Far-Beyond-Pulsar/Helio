//! Columns, bindings and their checks: what a graph is wired to, decided once
//! at build. Matching a port to a column by name happens only in
//! [`bind_defaults`], which writes a binding table; everything else reads it.

use super::io::{Direction, PortDecl};
use super::ty::{Access, ColumnType, Mismatch};
use std::collections::{BTreeMap, BTreeSet};

/// Index of a column in a [`Bindings`] table, and of its slot in a frame.
pub type ColumnId = usize;

/// Who puts a column's value there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Passes,
    /// The renderer: target, depth, camera, environment.
    Host,
    Publisher,
    /// A SceneDB GPU buffer under this key.
    Scene(&'static str),
    Payload(&'static str),
    /// In a view graph: the requester's column.
    Requester,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Column {
    pub name: String,
    pub ty: ColumnType,
    pub source: Source,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub column: ColumnId,
    pub previous: bool,
}

/// A node as binding sees it. Nodes are given in execution order.
#[derive(Clone, Debug)]
pub struct Node<'a> {
    pub id: &'a str,
    pub ports: &'a [PortDecl],
}

/// The columns of a graph and what each node's ports are bound to
/// (`ports[node][port]`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bindings {
    pub columns: Vec<Column>,
    pub ports: Vec<Vec<Option<Binding>>>,
    /// The entries bound to each list input, by `(node, port)`.
    pub lists: BTreeMap<(usize, usize), Vec<Binding>>,
    /// Inputs `(node, port)` the user disconnected: [`bind_defaults`] leaves
    /// them unbound, so they read a blank or turn their node off.
    pub unwired: BTreeSet<(usize, usize)>,
}

impl Bindings {
    pub fn new(nodes: &[Node<'_>]) -> Self {
        Self {
            columns: Vec::new(),
            ports: nodes.iter().map(|n| vec![None; n.ports.len()]).collect(),
            lists: BTreeMap::new(),
            unwired: BTreeSet::new(),
        }
    }

    /// The column `(name, type)`, made if there is none. One name with two
    /// types is two unrelated columns.
    pub fn column(&mut self, name: &str, ty: ColumnType, source: Source) -> ColumnId {
        match self
            .columns
            .iter()
            .position(|c| c.name == name && c.ty == ty)
        {
            Some(id) => id,
            None => {
                self.columns.push(Column {
                    name: name.to_string(),
                    ty,
                    source,
                });
                self.columns.len() - 1
            }
        }
    }

    fn writers<'s>(
        &'s self,
        nodes: &'s [Node<'_>],
        column: ColumnId,
    ) -> impl Iterator<Item = usize> + 's {
        (0..nodes.len()).filter(move |&n| {
            nodes[n].ports.iter().zip(&self.ports[n]).any(|(p, b)| {
                p.direction != Direction::Input && b.is_some_and(|b| b.column == column)
            })
        })
    }
}

/// The column name of `node`'s entry of the list contract `column`.
fn entry_name(column: &str, node: &str) -> String {
    format!("{column}#{node}")
}

/// Whether `name` is a column a port naming `column` can be wired to.
fn names(port: &PortDecl, name: &str) -> bool {
    name == port.column
        || (port.chain
            && name
                .strip_prefix(port.column)
                .is_some_and(|rest| rest.starts_with('#')))
}

/// The column of `port`'s chain last written before node `n`.
fn chain_head(table: &Bindings, nodes: &[Node<'_>], port: &PortDecl, n: usize) -> Option<ColumnId> {
    (0..table.columns.len())
        .filter(|&c| names(port, &table.columns[c].name))
        .filter_map(|c| {
            let last = table.writers(nodes, c).filter(|&w| w < n).last()?;
            Some((last, c))
        })
        .max()
        .map(|(_, c)| c)
}

/// Binds every port that has no binding, by the column its contract names.
///
/// Outputs first make or join their column. An input then takes the column of
/// its name whose type it accepts: from the latest earlier writer; else one
/// the host or scene supplies; else, as last frame's value, from a later
/// writer (how the by-name graph ran, so this is also the v1 migration). It is
/// left unbound otherwise. Bindings already there (the user's) are kept.
///
/// `table` already holds the external columns (host, scene, payload).
pub fn bind_defaults(table: &mut Bindings, nodes: &[Node<'_>]) {
    for (n, node) in nodes.iter().enumerate() {
        for (p, port) in node.ports.iter().enumerate() {
            if port.direction == Direction::Input || table.ports[n][p].is_some() {
                continue;
            }
            // A modify port joins the column of its name that it can use.
            let head = port
                .chain
                .then(|| chain_head(table, nodes, port, n))
                .flatten();
            let joined = (port.direction == Direction::Modify)
                .then(|| {
                    head.filter(|&c| port.ty.accepts(&table.columns[c].ty).is_ok())
                        .or_else(|| {
                            table.columns.iter().position(|c| {
                                c.name == port.column && port.ty.accepts(&c.ty).is_ok()
                            })
                        })
                })
                .flatten();
            let source = port.external.unwrap_or(Source::Passes);
            let column = joined.unwrap_or_else(|| {
                if port.list || (head.is_some() && port.direction == Direction::Output) {
                    let name = entry_name(port.column, node.id);
                    table.column(&name, port.ty.ty, source)
                } else {
                    table.column(port.column, port.ty.ty, source)
                }
            });
            table.ports[n][p] = Some(Binding {
                column,
                previous: false,
            });
        }
    }
    for (n, node) in nodes.iter().enumerate() {
        for (p, port) in node.ports.iter().enumerate() {
            if port.direction != Direction::Input
                || table.ports[n][p].is_some()
                || table.unwired.contains(&(n, p))
            {
                continue;
            }
            if port.list {
                let prefix = entry_name(port.column, "");
                let entries: Vec<Binding> = (0..table.columns.len())
                    .filter(|&c| {
                        let column = &table.columns[c];
                        column.name.starts_with(&prefix)
                            && port.ty.accepts(&column.ty).is_ok()
                            && table.writers(nodes, c).any(|w| w < n)
                    })
                    .map(|column| Binding {
                        column,
                        previous: false,
                    })
                    .collect();
                table.lists.entry((n, p)).or_insert(entries);
                continue;
            }
            // A host or scene input has its own column when nothing made one.
            if let Some(source) = port.external {
                table.column(port.column, port.ty.ty, source);
            }
            let fits: Vec<ColumnId> = (0..table.columns.len())
                .filter(|&c| {
                    let column = &table.columns[c];
                    names(port, &column.name) && port.ty.accepts(&column.ty).is_ok()
                })
                .collect();
            let earlier = fits
                .iter()
                .filter_map(|&c| {
                    let last = table.writers(nodes, c).filter(|&w| w < n).last()?;
                    Some((last, c))
                })
                .max()
                .map(|(_, c)| (c, port.previous));
            let external = fits
                .iter()
                .find(|&&c| table.columns[c].source != Source::Passes)
                .map(|&c| (c, port.previous));
            // A chain's input is the link before its node: with none, a later
            // link is another image, not this one's last frame.
            let later = (port.previous || !port.chain)
                .then(|| {
                    fits.iter()
                        // Its own output is its last frame only when it asks for that.
                        .find(|&&c| {
                            table
                                .writers(nodes, c)
                                .any(|w| w > n || (port.previous && w == n))
                        })
                })
                .flatten()
                .map(|&c| (c, true));
            // A previous-frame port wants the frame's final value.
            let found = if port.previous {
                later.or(earlier).or(external)
            } else {
                earlier.or(external).or(later)
            };
            table.ports[n][p] = found.map(|(column, previous)| Binding { column, previous });
        }
    }
}

/// Names that became two or more columns, for the migration's report: the
/// by-name graph gave them one allocation.
pub fn split_names(table: &Bindings) -> Vec<(&str, Vec<&Column>)> {
    let mut by_name: std::collections::BTreeMap<&str, Vec<&Column>> = Default::default();
    for column in &table.columns {
        by_name.entry(&column.name).or_default().push(column);
    }
    by_name.into_iter().filter(|(_, c)| c.len() > 1).collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindErrorKind {
    Refused(Mismatch),
    /// A column read as current before the only pass that writes it.
    NoWriter,
    /// One pass samples and writes one column through two ports.
    Conflict,
    /// Attachments of one pass differ in size or sample count.
    Attachments,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindError {
    pub node: String,
    pub port: &'static str,
    pub kind: BindErrorKind,
}

/// Checks a binding table. Empty means the graph may be built. A port with no
/// producer is not an error: see [`run_set`].
pub fn check(table: &Bindings, nodes: &[Node<'_>]) -> Vec<BindError> {
    let mut errors = Vec::new();
    for (n, node) in nodes.iter().enumerate() {
        let mut attachment = None;
        for (p, port) in node.ports.iter().enumerate() {
            let mut error = |kind| {
                errors.push(BindError {
                    node: node.id.to_string(),
                    port: port.label,
                    kind,
                })
            };
            let Some(binding) = table.ports[n][p] else {
                continue;
            };
            let column = &table.columns[binding.column];
            if let Err(mismatch) = port.ty.accepts(&column.ty) {
                error(BindErrorKind::Refused(mismatch));
                continue;
            }
            if port.direction == Direction::Input
                && !binding.previous
                && column.source == Source::Passes
                && table.writers(nodes, binding.column).any(|_| true)
                && !table.writers(nodes, binding.column).any(|w| w < n)
            {
                error(BindErrorKind::NoWriter);
            }
            let conflicts = node
                .ports
                .iter()
                .zip(&table.ports[n])
                .take(p)
                .any(|(q, b)| {
                    b.is_some_and(|b| b.column == binding.column && b.previous == binding.previous)
                        && port.direction != Direction::Modify
                        && q.direction != Direction::Modify
                        && q.forwards.is_none()
                        && port.forwards.is_none()
                        && (port.ty.access.writes() || q.ty.access.writes())
                });
            if conflicts {
                error(BindErrorKind::Conflict);
            }
            // The renderer sizes its own columns; only the graph's compare.
            if let (true, ColumnType::Texture(t), Source::Passes) =
                (port.ty.access.is_attachment(), &column.ty, column.source)
            {
                let shape = (t.extent, t.samples);
                if *attachment.get_or_insert(shape) != shape {
                    error(BindErrorKind::Attachments);
                }
            }
        }
    }
    errors
}

/// A required input with no producer this frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StandIn {
    pub node: String,
    pub port: &'static str,
    /// Empty when the port is bound to nothing.
    pub column: String,
    pub ty: ColumnType,
}

/// Which nodes run this frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunSet {
    pub active: Vec<bool>,
    /// Inputs of running nodes that read a blank. A warning.
    pub blank: Vec<StandIn>,
    /// Why each node that was turned off was: a required input with no
    /// producer and no blank. A warning.
    pub off: Vec<StandIn>,
}

/// Decides the frame's passes. `member[n]`: the node has work and is enabled.
/// `present[c]`: the host or scene supplied external column `c`.
pub fn run_set(table: &Bindings, nodes: &[Node<'_>], member: &[bool], present: &[bool]) -> RunSet {
    let mut set = RunSet {
        active: member.to_vec(),
        ..RunSet::default()
    };
    // Offered values exist whether or not their pass runs.
    let offered = |column: ColumnId| {
        nodes.iter().zip(&table.ports).any(|(node, ports)| {
            node.ports
                .iter()
                .zip(ports)
                .any(|(p, b)| p.offered && b.is_some_and(|b| b.column == column))
        })
    };
    let produced = |active: &[bool], n: usize, binding: Option<Binding>| {
        let Some(binding) = binding else { return false };
        let column = &table.columns[binding.column];
        (column.source != Source::Passes && present.get(binding.column) == Some(&true))
            || offered(binding.column)
            // A previous-frame read takes any writer; history not yet made is
            // the pass's own first-frame case.
            || table
                .writers(nodes, binding.column)
                .any(|w| active[w] && (binding.previous || w < n))
    };
    let missing = |active: &[bool], n: usize, p: usize| {
        let port = &nodes[n].ports[p];
        let binding = table.ports[n][p];
        (port.direction == Direction::Input && !port.optional && !produced(active, n, binding))
            .then(|| StandIn {
                node: nodes[n].id.to_string(),
                port: port.label,
                column: binding.map_or_else(String::new, |b| table.columns[b.column].name.clone()),
                ty: port.ty.ty,
            })
    };
    // Turning one pass off can take another's input away.
    loop {
        let mut changed = false;
        for (n, node) in nodes.iter().enumerate() {
            if !set.active[n] {
                continue;
            }
            let why = (0..node.ports.len())
                .filter(|&p| !node.ports[p].has_blank())
                .find_map(|p| missing(&set.active, n, p));
            if let Some(why) = why {
                set.active[n] = false;
                set.off.push(why);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for n in (0..nodes.len()).filter(|&n| set.active[n]) {
        set.blank
            .extend((0..nodes[n].ports.len()).filter_map(|p| missing(&set.active, n, p)));
    }
    set
}

/// Columns to clear before their first writer this frame: the first running
/// writer reads what is there (a `modify` port), and nothing running wrote it
/// before (its producer is off). No warning: the pass produces the column.
pub fn needs_clear(table: &Bindings, nodes: &[Node<'_>], active: &[bool]) -> Vec<ColumnId> {
    (0..table.columns.len())
        .filter(|&column| table.columns[column].source == Source::Passes)
        .filter(|&column| {
            let first = table.writers(nodes, column).find(|&w| active[w]);
            first.is_some_and(|w| {
                nodes[w].ports.iter().zip(&table.ports[w]).any(|(p, b)| {
                    p.direction == Direction::Modify && b.is_some_and(|b| b.column == column)
                })
            })
        })
        .collect()
}

/// Whether the graph still draws without node `n`: what it writes of the
/// host's (the picture is one such) another node drew before it, and no other
/// node loses an input or a texture it goes on drawing over.
pub fn can_do_without(
    table: &Bindings,
    nodes: &[Node<'_>],
    member: &[bool],
    present: &[bool],
    n: usize,
) -> bool {
    let with = run_set(table, nodes, member, present);
    let mut bound = nodes[n].ports.iter().zip(&table.ports[n]);
    let makes_the_hosts = bound.any(|(port, binding)| {
        let Some(column) = binding.map(|b| b.column) else {
            return false;
        };
        let of_the_host = matches!(
            table.columns[column].source,
            Source::Host | Source::Requester
        );
        let drawn_before = port.direction == Direction::Modify
            && (table.writers(nodes, column)).any(|w| w < n && with.active[w]);
        of_the_host && port.direction != Direction::Input && !drawn_before
    });
    if makes_the_hosts {
        return false;
    }
    let mut member = member.to_vec();
    member[n] = false;
    let without = run_set(table, nodes, &member, present);
    let cleared = needs_clear(table, nodes, &with.active);
    without.off.iter().all(|off| with.off.contains(off))
        && without.blank.iter().all(|blank| with.blank.contains(blank))
        && needs_clear(table, nodes, &without.active)
            .iter()
            .all(|column| cleared.contains(column))
}

/// Turns the per-frame warnings into changes, so a host publishes them only
/// when they differ.
#[derive(Default)]
pub struct StandInReport {
    current: Vec<StandIn>,
}

impl StandInReport {
    /// The new complete set when it changed, else `None`.
    pub fn update(&mut self, now: Vec<StandIn>) -> Option<&[StandIn]> {
        (now != self.current).then(|| {
            self.current = now;
            self.current.as_slice()
        })
    }

    pub fn current(&self) -> &[StandIn] {
        &self.current
    }
}

/// Rewires the consumers of a node that does not run (disabled, or left out
/// of a view) past it, along the input each output bypasses to. Nodes are
/// taken in order, so a chain of skipped nodes collapses.
pub fn apply_bypass(table: &mut Bindings, nodes: &[Node<'_>], runs: &[bool]) {
    for n in (0..nodes.len()).filter(|&n| !runs[n]) {
        for (p, port) in nodes[n].ports.iter().enumerate() {
            let (Some(input), Some(out)) = (port.bypass, table.ports[n][p]) else {
                continue;
            };
            let Some(source) = table.ports[n][input as usize] else {
                continue;
            };
            let replace = |b: &mut Binding| {
                if b.column == out.column {
                    b.column = source.column;
                }
            };
            for (node, bound) in nodes.iter().zip(&mut table.ports).skip(n + 1) {
                for (q, binding) in node.ports.iter().zip(bound) {
                    if q.direction != Direction::Output {
                        binding.iter_mut().for_each(replace);
                    }
                }
            }
            for ((m, _), entries) in table.lists.iter_mut() {
                if *m > n {
                    entries.iter_mut().for_each(replace);
                }
            }
        }
    }
}

/// How a node takes part in a secondary view (a reflection capture, a probe).
/// Each node declares it where it is registered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViewPolicy {
    /// The view runs its own instance.
    #[default]
    PerView,
    /// Runs once per frame; the view reads what the main view's produced.
    Shared,
    /// Screen, temporal, overlay and media stages: the view goes without, and
    /// consumers read the input the node bypasses to.
    MainOnly,
}

/// A view graph derived from a graph: the same nodes, parameters and wires,
/// less what a view does not run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ViewGraph {
    /// Indices of the nodes the view runs, in order.
    pub nodes: Vec<usize>,
    /// Over those nodes; a column the view reads and a shared node makes has
    /// the source [`Source::Requester`].
    pub bindings: Bindings,
}

/// Cuts a view graph from `table` by each node's [`ViewPolicy`].
pub fn view_bindings(table: &Bindings, nodes: &[Node<'_>], policy: &[ViewPolicy]) -> ViewGraph {
    let mut table = table.clone();
    let runs: Vec<bool> = policy.iter().map(|p| *p != ViewPolicy::MainOnly).collect();
    apply_bypass(&mut table, nodes, &runs);
    let kept: Vec<usize> = (0..nodes.len())
        .filter(|&n| policy[n] == ViewPolicy::PerView)
        .collect();
    let mut view = Bindings {
        columns: table.columns.clone(),
        ports: kept.iter().map(|&n| table.ports[n].clone()).collect(),
        lists: table
            .lists
            .iter()
            .filter_map(|((n, p), entries)| {
                let at = kept.iter().position(|k| k == n)?;
                Some(((at, *p), entries.clone()))
            })
            .collect(),
        unwired: table
            .unwired
            .iter()
            .filter_map(|(n, p)| Some((kept.iter().position(|k| k == n)?, *p)))
            .collect(),
    };
    for (id, column) in view.columns.iter_mut().enumerate() {
        // Whoever makes the column is its first writer that runs. What a view's
        // own node only adds to (the clouds' cover, in the frame's sky) is
        // still the shared node's.
        let made_by = table
            .writers(nodes, id)
            .map(|w| policy[w])
            .find(|p| *p != ViewPolicy::MainOnly);
        if column.source == Source::Passes && made_by == Some(ViewPolicy::Shared) {
            column.source = Source::Requester;
        }
    }
    ViewGraph {
        nodes: kept,
        bindings: view,
    }
}

/// Every binding of every node, list entries included.
fn all(table: &Bindings) -> impl Iterator<Item = &Binding> {
    table
        .ports
        .iter()
        .flatten()
        .flatten()
        .chain(table.lists.values().flatten())
}

/// Whether a column must survive the frame.
pub fn retained(table: &Bindings, column: ColumnId) -> bool {
    all(table).any(|b| b.column == column && b.previous)
}

/// Every access the bound ports make of a column: its allocation's usage.
pub fn accesses<'a>(
    table: &'a Bindings,
    nodes: &'a [Node<'_>],
    column: ColumnId,
) -> impl Iterator<Item = Access> + 'a {
    let listed = table
        .lists
        .iter()
        .filter(move |(_, entries)| entries.iter().any(|b| b.column == column))
        .map(move |((n, p), _)| nodes[*n].ports[*p].ty.access);
    nodes
        .iter()
        .zip(&table.ports)
        .flat_map(move |(node, ports)| {
            node.ports
                .iter()
                .zip(ports)
                .filter(move |(_, b)| b.is_some_and(|b| b.column == column))
                .map(|(p, _)| p.ty.access)
        })
        .chain(listed)
}
