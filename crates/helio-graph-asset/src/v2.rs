//! The saved form of bindings in format 2
//! (`docs/architecture/typed-bindings.md`, section 9): a column table and, per
//! node, the column each port is bound to.

use std::collections::BTreeMap;

use helio_core::graph::ports::{Binding, Bindings, ColumnType, Direction, Node, Source};
use serde::{Deserialize, Serialize};

/// The column id of a binding that keeps a port disconnected.
pub const UNBOUND: &str = "";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColumnRecord {
    pub id: String,
    pub name: String,
    /// The type's signature when the file was written. The producer's live
    /// declaration wins over it.
    #[serde(rename = "type")]
    pub ty: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BindingRecord {
    Current(String),
    Previous { column: String, previous: bool },
    /// The entries of a list input.
    List(Vec<String>),
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NodeBindings {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, BindingRecord>,
    /// Outputs, and ports that read and write one column.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub outputs: BTreeMap<String, BindingRecord>,
}

/// The column records of `table` and each node's bindings, by node id.
pub fn to_records(
    table: &Bindings,
    nodes: &[Node<'_>],
) -> (Vec<ColumnRecord>, BTreeMap<String, NodeBindings>) {
    let id = |column: usize| format!("c{}", column + 1);
    let columns = table
        .columns
        .iter()
        .enumerate()
        .map(|(i, c)| ColumnRecord {
            id: id(i),
            name: c.name.clone(),
            ty: c.ty.to_string(),
        })
        .collect();
    let bindings = nodes
        .iter()
        .enumerate()
        .map(|(n, node)| {
            let mut record = NodeBindings::default();
            for (p, port) in node.ports.iter().enumerate() {
                let value = if let Some(entries) = table.lists.get(&(n, p)) {
                    BindingRecord::List(entries.iter().map(|b| id(b.column)).collect())
                } else if table.unwired.contains(&(n, p)) {
                    BindingRecord::Current(UNBOUND.to_string())
                } else {
                    match table.ports[n][p] {
                        Some(binding) if binding.previous => BindingRecord::Previous {
                            column: id(binding.column),
                            previous: true,
                        },
                        Some(binding) => BindingRecord::Current(id(binding.column)),
                        None => continue,
                    }
                };
                let side = if port.direction == Direction::Input {
                    &mut record.inputs
                } else {
                    &mut record.outputs
                };
                side.insert(port.label.to_string(), value);
            }
            (node.id.to_string(), record)
        })
        .collect();
    (columns, bindings)
}

/// A file's bindings against the passes as they are now. `table` holds the
/// external columns already. Returns what could not be restored; those ports
/// stay unbound and are wired by default.
///
/// A column takes the type its producer declares today: the declared type of
/// that name whose signature the file recorded, or the only declared type of
/// that name.
pub fn from_records(
    table: &mut Bindings,
    nodes: &[Node<'_>],
    columns: &[ColumnRecord],
    bindings: &BTreeMap<String, NodeBindings>,
) -> Vec<String> {
    let mut problems = Vec::new();
    let declared: Vec<(&str, ColumnType)> = nodes
        .iter()
        .enumerate()
        .flat_map(|(n, node)| {
            node.ports.iter().filter_map(move |port| {
                if port.direction == Direction::Input {
                    return None;
                }
                match bindings.get(nodes[n].id)?.outputs.get(port.label)? {
                    BindingRecord::Current(column) | BindingRecord::Previous { column, .. } => {
                        Some((column.as_str(), port.ty.ty))
                    }
                    BindingRecord::List(_) => None,
                }
            })
        })
        .collect();
    let mut ids = BTreeMap::new();
    for record in columns {
        let external = table
            .columns
            .iter()
            .position(|c| c.name == record.name && c.ty.to_string() == record.ty);
        if let Some(column) = external {
            ids.insert(record.id.as_str(), column);
            continue;
        }
        let writers: Vec<ColumnType> = declared
            .iter()
            .filter(|(id, _)| *id == record.id)
            .map(|(_, ty)| *ty)
            .collect();
        let found = writers
            .iter()
            .find(|ty| ty.to_string() == record.ty)
            .or_else(|| writers.first());
        match found {
            Some(&ty) => {
                ids.insert(
                    record.id.as_str(),
                    table.column(&record.name, ty, Source::Passes),
                );
            }
            None => problems.push(format!(
                "column `{}` ({}) has no producer",
                record.name, record.ty
            )),
        }
    }
    for (n, node) in nodes.iter().enumerate() {
        let Some(saved) = bindings.get(node.id) else {
            continue;
        };
        for (p, port) in node.ports.iter().enumerate() {
            let side = if port.direction == Direction::Input {
                &saved.inputs
            } else {
                &saved.outputs
            };
            let Some(record) = side.get(port.label) else {
                continue;
            };
            let mut find = |column: &String| {
                let found = ids.get(column.as_str()).copied();
                if found.is_none() {
                    problems.push(format!(
                        "{}: port `{}` is bound to the missing column `{column}`",
                        node.id, port.label
                    ));
                }
                found
            };
            match record {
                BindingRecord::Current(column) if column == UNBOUND => {
                    table.unwired.insert((n, p));
                }
                BindingRecord::Current(column) => {
                    table.ports[n][p] = find(column).map(|column| Binding {
                        column,
                        previous: false,
                    });
                }
                BindingRecord::Previous { column, previous } => {
                    table.ports[n][p] = find(column).map(|column| Binding {
                        column,
                        previous: *previous,
                    });
                }
                BindingRecord::List(entries) => {
                    let entries = entries
                        .iter()
                        .filter_map(&mut find)
                        .map(|column| Binding {
                            column,
                            previous: false,
                        })
                        .collect();
                    table.lists.insert((n, p), entries);
                }
            }
        }
    }
    problems
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_core::graph::ports::{
        bind_defaults, Access, Contract, Io, Layout, Texture, TextureType,
    };

    #[test]
    fn bindings_survive_a_round_trip_and_a_format_change() {
        let color: Contract<Texture> = Contract::texture(
            "color",
            TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
        );
        let mut writer = Io::default();
        writer.write("color", color, Access::ColorAttachment);
        writer.entry("layer", color);
        let writer = writer.into_ports();
        let mut reader = Io::default();
        reader.read("color", color);
        reader.previous(
            "last",
            Contract::buffer("rows", Layout { id: "t", stride: 4 }),
        );
        reader.list("layers", color);
        reader.optional("off", color);
        let reader = reader.into_ports();
        let nodes = [
            Node {
                id: "a",
                ports: &writer,
            },
            Node {
                id: "b",
                ports: &reader,
            },
        ];
        let mut table = Bindings::new(&nodes);
        table.unwired.insert((1, 3));
        bind_defaults(&mut table, &nodes);
        assert!(table.ports[1][3].is_none());
        let (mut columns, bindings) = to_records(&table, &nodes);
        let mut loaded = Bindings::new(&nodes);
        assert!(from_records(&mut loaded, &nodes, &columns, &bindings).is_empty());
        assert_eq!(loaded, table);

        columns[0].ty = "tex<something older>".into();
        let mut loaded = Bindings::new(&nodes);
        assert!(from_records(&mut loaded, &nodes, &columns, &bindings).is_empty());
        assert_eq!(loaded, table);
    }
}
