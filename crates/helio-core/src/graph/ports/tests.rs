use super::*;
use wgpu::TextureFormat as F;

const ALBEDO: Contract<Texture> = Contract::texture("albedo", TextureType::internal(F::Rgba8Unorm));
const WIDE: Contract<Texture> = Contract::texture("albedo", TextureType::internal(F::Rgba16Float));
const DEPTH: Contract<Texture> = Contract::texture(
    "depth",
    TextureType::internal(F::Depth32Float).tag(Tag::Depth),
);
const TARGET: Contract<Texture> = Contract::texture("target", TextureType::internal(F::Rgba8Unorm));
const PLAIN_DEPTH: Contract<Texture> =
    Contract::texture("depth", TextureType::internal(F::Depth32Float));
const ROWS: Contract<Buffer> = Contract::buffer(
    "decals",
    Layout {
        id: "test.decal",
        stride: 112,
    },
);

fn ports(declare: impl FnOnce(&mut Io)) -> Vec<PortDecl> {
    let mut io = Io::default();
    declare(&mut io);
    io.into_ports()
}

fn writer() -> Vec<PortDecl> {
    ports(|io| {
        io.write("albedo", ALBEDO, Access::ColorAttachment);
        io.write("depth", DEPTH, Access::DepthAttachment);
    })
}

/// Reads and modifies like the decal pass.
fn decal() -> Vec<PortDecl> {
    ports(|io| {
        io.modify("albedo", ALBEDO, Access::StorageReadWrite);
        io.read("depth", DEPTH);
        io.read("decals", ROWS);
    })
}

fn bound<'a>(nodes: &[Node<'a>]) -> Bindings {
    let mut table = Bindings::new(nodes);
    table.column("decals", ROWS.ty, Source::Scene("decals"));
    bind_defaults(&mut table, nodes);
    table
}

#[test]
fn defaults_wire_a_chain_and_it_checks() {
    let (a, b) = (writer(), decal());
    let nodes = [
        Node {
            id: "producer",
            ports: &a,
        },
        Node {
            id: "decal",
            ports: &b,
        },
    ];
    let table = bound(&nodes);
    assert!(check(&table, &nodes).is_empty());
    assert_eq!(table.ports[1][0], table.ports[0][0]);
    assert_eq!(table.ports[1][1], table.ports[0][1]);
    assert_eq!(table.columns.len(), 3);
}

#[test]
fn a_disconnected_input_is_not_wired_by_default() {
    let (a, b) = (writer(), decal());
    let nodes = [
        Node {
            id: "producer",
            ports: &a,
        },
        Node {
            id: "decal",
            ports: &b,
        },
    ];
    let mut table = Bindings::new(&nodes);
    table.column("decals", ROWS.ty, Source::Scene("decals"));
    table.unwired.insert((1, 1));
    bind_defaults(&mut table, &nodes);
    assert_eq!(table.ports[1][1], None);
    assert_eq!(table.ports[1][0], table.ports[0][0]);
    let run = run_set(
        &table,
        &nodes,
        &[true, true],
        &vec![true; table.columns.len()],
    );
    // A depth has a blank, so the pass runs and warns.
    assert_eq!(run.active, [true, true]);
    assert_eq!(run.blank[0].port, "depth");
}

#[test]
fn one_name_with_two_types_is_two_columns() {
    let a = ports(|io| {
        io.write("out", ALBEDO, Access::ColorAttachment);
    });
    let b = ports(|io| {
        io.write("out", WIDE, Access::ColorAttachment);
    });
    let nodes = [Node { id: "a", ports: &a }, Node { id: "b", ports: &b }];
    let table = bound(&nodes);
    assert_ne!(table.ports[0][0], table.ports[1][0]);
    assert_eq!(split_names(&table).len(), 1);
}

#[test]
fn a_tag_is_part_of_the_match() {
    let a = writer();
    let b = ports(|io| {
        io.read("depth", PLAIN_DEPTH);
    });
    let nodes = [Node { id: "a", ports: &a }, Node { id: "b", ports: &b }];
    let mut table = bound(&nodes);
    assert_eq!(table.ports[1][0], None);
    table.ports[1][0] = table.ports[0][1];
    assert_eq!(
        check(&table, &nodes)[0].kind,
        BindErrorKind::Refused(Mismatch::Tag)
    );
}

#[test]
fn a_read_of_a_later_write_is_last_frame() {
    let a = ports(|io| {
        io.read("depth", DEPTH);
    });
    let b = writer();
    let nodes = [
        Node {
            id: "hiz",
            ports: &a,
        },
        Node {
            id: "producer",
            ports: &b,
        },
    ];
    let table = bound(&nodes);
    let binding = table.ports[0][0].expect("bound");
    assert!(binding.previous);
    assert!(retained(&table, binding.column));
    assert!(check(&table, &nodes).is_empty());
}

fn two<'a>(a: &'a [PortDecl], b: &'a [PortDecl]) -> [Node<'a>; 2] {
    [
        Node {
            id: "producer",
            ports: a,
        },
        Node {
            id: "decal",
            ports: b,
        },
    ]
}

#[test]
fn an_inactive_producer_gives_a_blank_reported_once() {
    let (a, b) = (writer(), decal());
    let nodes = two(&a, &b);
    let table = bound(&nodes);
    // The scene's rows are there.
    let present: Vec<bool> = table
        .columns
        .iter()
        .map(|c| c.source != Source::Passes)
        .collect();
    let mut report = StandInReport::default();
    let all = run_set(&table, &nodes, &[true, true], &present);
    assert_eq!(report.update(all.blank), None);
    let set = run_set(&table, &nodes, &[false, true], &present);
    assert_eq!(set.active, [false, true]);
    assert_eq!(
        set.blank.len(),
        1,
        "depth only: modify and scene rows are not missing"
    );
    assert_eq!(set.blank[0].port, "depth");
    assert!(report.update(set.blank.clone()).is_some());
    assert_eq!(report.update(set.blank), None);
    assert_eq!(report.update(Vec::new()).map(<[_]>::len), Some(0));
}

#[test]
fn a_required_value_without_a_blank_turns_its_reader_off_and_so_on() {
    let tlas = Contract::<Value<u32>>::value("tlas", "test.tlas");
    let count = Contract::<Value<u64>>::value("count", "test.count");
    let a = ports(|io| {
        io.publish("tlas", tlas);
    });
    let b = ports(|io| {
        io.read("tlas", tlas);
        io.publish("count", count);
    });
    let c = ports(|io| {
        io.read("count", count);
    });
    let nodes = [
        Node { id: "a", ports: &a },
        Node { id: "b", ports: &b },
        Node { id: "c", ports: &c },
    ];
    let table = bound(&nodes);
    let present = vec![false; table.columns.len()];
    let set = run_set(&table, &nodes, &[false, true, true], &present);
    assert_eq!(set.active, [false, false, false]);
    assert_eq!(set.off.len(), 2);
    assert!(set.blank.is_empty());
}

#[test]
fn a_view_drops_main_only_nodes_and_takes_shared_columns_from_its_requester() {
    let a = writer();
    let b = ports(|io| {
        let input = io.read("in", ALBEDO);
        let out = io.write("out", WIDE, Access::StorageWrite);
        io.bypass(input, out);
    });
    let c = ports(|io| {
        io.read("colour", WIDE).index();
        io.read("depth", DEPTH);
    });
    // `colour` accepts the bypassed input only when the types agree.
    let nodes = [
        Node {
            id: "producer",
            ports: &a,
        },
        Node {
            id: "post",
            ports: &b,
        },
        Node {
            id: "lit",
            ports: &c,
        },
    ];
    let mut table = bound(&nodes);
    table.ports[2][0] = table.ports[1][1];
    let view = view_bindings(
        &table,
        &nodes,
        &[
            ViewPolicy::Shared,
            ViewPolicy::MainOnly,
            ViewPolicy::PerView,
        ],
    );
    assert_eq!(view.nodes, [2]);
    assert_eq!(
        view.bindings.ports[0][0], table.ports[1][0],
        "read past the skipped node"
    );
    let depth = table.ports[0][1].expect("bound").column;
    assert_eq!(view.bindings.columns[depth].source, Source::Requester);
}

#[test]
fn a_view_reads_the_shared_column_its_own_node_adds_to_later() {
    let (made, added) = (writer(), decal());
    let reads = ports(|io| {
        io.read("albedo", ALBEDO);
    });
    let nodes = [
        Node {
            id: "producer",
            ports: &made,
        },
        Node {
            id: "early",
            ports: &reads,
        },
        Node {
            id: "decal",
            ports: &added,
        },
    ];
    let table = bound(&nodes);
    let view = view_bindings(
        &table,
        &nodes,
        &[ViewPolicy::Shared, ViewPolicy::PerView, ViewPolicy::PerView],
    );
    let albedo = table.ports[1][0].expect("bound").column;
    assert_eq!(view.bindings.columns[albedo].source, Source::Requester);
    assert!(check(&view.bindings, &nodes[1..]).is_empty());
}

#[test]
fn a_list_binds_every_earlier_entry() {
    let one = Contract::<Value<u32>>::value("shadows", "test.shadows");
    let entry = ports(|io| {
        io.entry("out", one);
    });
    let list = ports(|io| {
        io.list("in", one);
    });
    let nodes = [
        Node {
            id: "a",
            ports: &entry,
        },
        Node {
            id: "b",
            ports: &entry,
        },
        Node {
            id: "c",
            ports: &list,
        },
    ];
    let table = bound(&nodes);
    let entries = &table.lists[&(2, 0)];
    assert_eq!(entries.len(), 2);
    assert_ne!(entries[0].column, entries[1].column);
    assert!(check(&table, &nodes).is_empty());
}

#[test]
fn sampling_and_writing_one_column_is_refused() {
    let a = writer();
    let b = ports(|io| {
        io.read("in", ALBEDO);
        io.write("out", ALBEDO, Access::StorageWrite);
    });
    let nodes = [Node { id: "a", ports: &a }, Node { id: "b", ports: &b }];
    let table = bound(&nodes);
    assert!(check(&table, &nodes)
        .iter()
        .any(|e| e.kind == BindErrorKind::Conflict));
}

#[test]
fn a_modified_column_whose_producer_is_off_is_cleared_first() {
    let (a, b) = (writer(), decal());
    let nodes = [
        Node {
            id: "producer",
            ports: &a,
        },
        Node {
            id: "decal",
            ports: &b,
        },
    ];
    let table = bound(&nodes);
    assert!(needs_clear(&table, &nodes, &[true, true]).is_empty());
    let albedo = table.ports[0][0].expect("bound").column;
    assert_eq!(needs_clear(&table, &nodes, &[false, true]), vec![albedo]);
}

const SCENE: Contract<Texture> =
    Contract::texture("scene", TextureType::internal(F::Rgba16Float)).chain();

/// A chain: the lit image, an effect replacing it, an overlay drawing over it
/// and a reader. Each takes the latest link; a skipped effect is passed by.
#[test]
fn a_chain_contract_wires_each_port_to_the_latest_link() {
    let lit = ports(|io| {
        io.draw("color", SCENE);
    });
    let effect = ports(|io| {
        let input = io.read("color", SCENE);
        let out = io.write("out", SCENE, Access::StorageWrite);
        io.bypass(input, out);
    });
    let overlay = ports(|io| {
        io.draw("color", SCENE);
    });
    let tone = ports(|io| {
        io.read("color", SCENE);
    });
    let decls = [&lit, &effect, &effect, &overlay, &tone];
    let nodes: Vec<Node> = ["lit", "a", "b", "overlay", "tone"]
        .into_iter()
        .zip(decls)
        .map(|(id, ports)| Node { id, ports })
        .collect();
    let mut table = Bindings::new(&nodes);
    bind_defaults(&mut table, &nodes);
    assert_eq!(check(&table, &nodes), []);
    let name = |n: usize, p: usize| {
        table.columns[table.ports[n][p].unwrap().column]
            .name
            .as_str()
    };
    assert_eq!(name(0, 0), "scene");
    assert_eq!((name(1, 0), name(1, 1)), ("scene", "scene#a"));
    assert_eq!((name(2, 0), name(2, 1)), ("scene#a", "scene#b"));
    assert_eq!(name(3, 0), "scene#b");
    assert_eq!(name(4, 0), "scene#b");

    let mut skipped = table.clone();
    apply_bypass(&mut skipped, &nodes, &[true, true, false, true, true]);
    let name = |n: usize| {
        skipped.columns[skipped.ports[n][0].unwrap().column]
            .name
            .clone()
    };
    assert_eq!((name(3), name(4)), ("scene#a".into(), "scene#a".into()));
}

#[test]
fn a_pass_does_not_read_its_own_output_unless_it_asks_for_last_frame() {
    let occluder = ports(|io| {
        io.maybe("earlier", ALBEDO);
        io.write("albedo", ALBEDO, Access::StorageWrite);
    });
    let history = ports(|io| {
        io.previous("last", ROWS);
        io.publish("out", ROWS);
    });
    let nodes = [
        Node {
            id: "occluder",
            ports: &occluder,
        },
        Node {
            id: "history",
            ports: &history,
        },
    ];
    let mut table = Bindings::new(&nodes);
    bind_defaults(&mut table, &nodes);
    assert_eq!(table.ports[0][0], None);
    assert!(table.ports[1][0].expect("its own last frame").previous);
    assert_eq!(check(&table, &nodes), []);
}

#[test]
fn only_a_node_nobody_needs_can_be_done_without() {
    let make = writer();
    let draw_over = decal();
    let show = ports(|io| {
        io.read("albedo", ALBEDO);
        io.host_write("target", TARGET);
    });
    let mark = ports(|io| {
        io.read("depth", DEPTH);
        io.host_target("target", TARGET);
    });
    let node = |id, ports| Node { id, ports };
    let nodes = [
        node("make", &make),
        node("draw over", &draw_over),
        node("show", &show),
        node("mark", &mark),
    ];
    let mut table = Bindings::new(&nodes);
    table.column("decals", ROWS.ty, Source::Scene("decals"));
    table.column("target", TARGET.ty, Source::Host);
    bind_defaults(&mut table, &nodes);
    let present = vec![true; table.columns.len()];
    let without = |n| can_do_without(&table, &nodes, &[true; 4], &present, n);
    // "show" makes the picture; "mark" only adds to it.
    assert_eq!([0, 1, 2, 3].map(without), [false, true, false, true]);
    // With nothing before it, what "draw over" draws over is its own.
    let alone = [false, true, true, true];
    assert!(!can_do_without(&table, &nodes, &alone, &present, 1));
}
