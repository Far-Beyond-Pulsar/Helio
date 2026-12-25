//! What a pass sees through its handles while a graph runs: blanks, passes
//! turned off, host columns, offered handles, list inputs, forwarded outputs
//! and the load operation of a shared column.

mod support;

use helio_core::graph::ports::{Access, Contract, Port, PortDecl, Texture, TextureType, Value};
use helio_core::graph::PassRead;
use helio_core::{PassContext, PassIo, PortReads, RenderGraph, RenderPass, Result};
use std::sync::{Arc, Mutex};

const TABLE: Contract<Value<u32>> =
    Contract::<Value<u32>>::value("table", "test.number").with_blank();
const REQUIRED: Contract<Value<u64>> = Contract::<Value<u64>>::value("required", "test.required");
const HOSTED: Contract<Value<u32>> =
    Contract::<Value<u32>>::value("hosted", "test.number").with_blank();
const SEEN: Contract<Value<Mutex<Vec<String>>>> =
    Contract::<Value<Mutex<Vec<String>>>>::value("seen", "test.seen");
const ENTRY: Contract<Value<u32>> = Contract::<Value<u32>>::value("entries", "test.number");
const SHARED: Contract<Texture> = Contract::texture(
    "shared",
    TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
);
const ABSENT: Contract<Texture> = Contract::texture(
    "absent",
    TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
);

type Log = Arc<Mutex<Vec<String>>>;

type Run = Box<dyn FnMut(&mut PassContext) + Send + Sync>;
type Publish = Box<dyn Fn(&mut PassIo<'_>) + Send + Sync>;

/// A pass made of closures.
struct Probe {
    name: &'static str,
    ports: Vec<PortDecl>,
    run: Run,
    publish: Publish,
    offer: Publish,
}

impl Probe {
    fn new(name: &'static str, ports: Vec<PortDecl>, run: Run) -> Box<Self> {
        Box::new(Self {
            name,
            ports,
            run,
            publish: Box::new(|_| {}),
            offer: Box::new(|_| {}),
        })
    }
}

impl RenderPass for Probe {
    fn name(&self) -> &'static str {
        self.name
    }
    fn ports(&self) -> &[PortDecl] {
        &self.ports
    }
    fn offer(&self, ports: &mut PassIo<'_>) {
        (self.offer)(ports)
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        (self.publish)(ports)
    }
    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        (self.run)(ctx);
        Ok(())
    }
}

fn frame() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, wgpu::TextureView)> {
    let (device, queue) = wgpu::Device::noop(&Default::default());
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&Default::default());
    Some((device, queue, view))
}

fn note(log: &Log, line: impl Into<String>) {
    log.lock().unwrap().push(line.into());
}

#[test]
fn blanks_stand_in_and_a_required_value_without_one_turns_the_pass_off() {
    let (device, queue, target) = frame().expect("noop device");
    let log = Log::default();
    let mut graph = RenderGraph::new(&device, &queue);

    let (ports, (table, texture)) =
        support::declared(|io| (io.read("table", TABLE), io.read("absent", ABSENT)));
    let seen = log.clone();
    graph.add_pass(Probe::new(
        "blank reader",
        ports,
        Box::new(move |ctx| {
            let size = ctx.view(texture).texture().size();
            note(&seen, format!("blank {} {}", *ctx.value(table), size.width));
        }),
    ));
    let (ports, _) = support::declared(|io| io.read("required", REQUIRED));
    let seen = log.clone();
    graph.add_pass(Probe::new(
        "needs it",
        ports,
        Box::new(move |_| note(&seen, "ran without its input")),
    ));
    graph.lock(4, 4);
    graph.validate_dependencies().expect("nothing is mis-wired");
    let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());
    graph.execute(&scene, &target, &target).unwrap();

    assert_eq!(*log.lock().unwrap(), ["blank 0 1"]);
    let why: Vec<(&str, &str)> = graph
        .stand_ins()
        .iter()
        .map(|s| (s.node.as_str(), s.port))
        .collect();
    assert!(why.contains(&("needs it", "required")), "{why:?}");
    assert!(why.contains(&("blank reader", "table")), "{why:?}");
}

#[test]
fn a_host_reaches_columns_and_offered_handles_by_contract() {
    let (device, queue, target) = frame().expect("noop device");
    let log = Log::default();
    let mut graph = RenderGraph::new(&device, &queue);

    let (ports, (hosted, offered)) =
        support::declared(|io| (io.host("hosted", HOSTED), io.offer("seen", SEEN)));
    let seen = log.clone();
    let mut probe = Probe::new(
        "host reader",
        ports,
        Box::new(move |ctx| note(&seen, format!("hosted {}", *ctx.value(hosted)))),
    );
    probe.offer = Box::new(move |ports| ports.publish(offered, Mutex::new(vec!["offer".into()])));
    graph.add_pass(probe);
    graph.lock(4, 4);
    let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());

    assert_eq!(
        *graph
            .offered(SEEN)
            .expect("offered at lock")
            .lock()
            .unwrap(),
        ["offer"]
    );
    let hosted = graph.host(HOSTED).expect("a column");
    graph.set_value(hosted, 5);
    graph.execute(&scene, &target, &target).unwrap();
    graph.execute(&scene, &target, &target).unwrap();
    assert_eq!(*log.lock().unwrap(), ["hosted 5", "hosted 5"]);
    assert!(graph.offered(SEEN).is_some(), "it stays across frames");
}

#[test]
fn a_list_reads_every_entry_and_a_forward_is_the_inputs_own_view() {
    let (device, queue, target) = frame().expect("noop device");
    let log = Log::default();
    let mut graph = RenderGraph::new(&device, &queue);

    for value in [3u32, 4] {
        let (ports, out): (_, Port<Value<u32>>) = support::declared(|io| io.entry("out", ENTRY));
        let mut probe = Probe::new("entry", ports, Box::new(|_| {}));
        probe.publish = Box::new(move |ports| ports.publish(out, value));
        graph.add_pass(probe);
    }
    let (ports, all) = support::declared(|io| io.list("all", ENTRY));
    let seen = log.clone();
    graph.add_pass(Probe::new(
        "sum",
        ports,
        Box::new(move |ctx| {
            let sum: u32 = ctx.ports.read().values(all).map(|v| *v).sum();
            note(&seen, format!("sum {sum}"));
        }),
    ));

    let (ports, made) = support::declared(|io| io.write("out", SHARED, Access::ColorAttachment));
    let seen = log.clone();
    graph.add_pass(Probe::new(
        "maker",
        ports,
        Box::new(move |ctx| {
            note(&seen, format!("{:?}", ctx.load_op(made, 0u8)));
        }),
    ));
    let (ports, (input, output)) = support::declared(|io| {
        let input = io.read("in", SHARED);
        let filtered: Contract<Texture> = Contract::texture(
            "filtered",
            match SHARED.ty {
                helio_core::graph::ports::ColumnType::Texture(t) => t,
                _ => unreachable!(),
            },
        );
        (
            input,
            io.forward("out", filtered, input, Access::ColorAttachment),
        )
    });
    graph.add_pass(Probe::new(
        "off switch",
        ports,
        Box::new(move |ctx| ctx.forward(output, input)),
    ));
    let filtered: Contract<Texture> = Contract::texture(
        "filtered",
        match SHARED.ty {
            helio_core::graph::ports::ColumnType::Texture(t) => t,
            _ => unreachable!(),
        },
    );
    let (ports, (last, first)) =
        support::declared(|io| (io.read("filtered", filtered), io.read("shared", SHARED)));
    let seen = log.clone();
    graph.add_pass(Probe::new(
        "reader",
        ports,
        Box::new(move |ctx| {
            note(&seen, format!("same {}", ctx.view(last) == ctx.view(first)));
        }),
    ));
    graph.lock(4, 4);
    graph.validate_dependencies().expect("wired");
    let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());
    for _ in 0..2 {
        graph.execute(&scene, &target, &target).unwrap();
    }
    let once = ["sum 7", "Clear(0)", "same true"];
    assert_eq!(*log.lock().unwrap(), [once, once].concat());
    let _: Option<PassRead<'_>> = None;
}

#[test]
fn reading_a_column_before_its_only_writer_is_an_error() {
    let (device, queue, _) = frame().expect("noop device");
    let mut graph = RenderGraph::new(&device, &queue);
    let (ports, _) = support::declared(|io| io.read("in", SHARED));
    graph.add_pass(Probe::new("early", ports, Box::new(|_| {})));
    let (ports, _) = support::declared(|io| io.write("out", SHARED, Access::ColorAttachment));
    graph.add_pass(Probe::new("late", ports, Box::new(|_| {})));
    let mut table = helio_core::graph::ports::Bindings::default();
    table.columns.push(helio_core::graph::ports::Column {
        name: SHARED.name.into(),
        ty: SHARED.ty,
        source: helio_core::graph::ports::Source::Passes,
    });
    let current = Some(helio_core::graph::ports::Binding {
        column: 0,
        previous: false,
    });
    table.ports = vec![vec![current], vec![current]];
    graph.set_bindings(table);
    graph.lock(4, 4);
    let err = graph.validate_dependencies().expect_err("no writer yet");
    assert!(err.contains("early.in"), "{err}");
}

#[test]
fn an_output_the_pass_makes_itself_may_be_the_inputs_view_for_a_frame() {
    const OWN: Contract<Texture> = Contract::texture(
        "own",
        TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
    );
    let (device, queue, target) = frame().expect("noop device");
    let log = Log::default();
    let mut graph = RenderGraph::new(&device, &queue);
    let (ports, _) = support::declared(|io| io.write("out", SHARED, Access::ColorAttachment));
    graph.add_pass(Probe::new("maker", ports, Box::new(|_| {})));

    let own = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("own"),
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let own_view = own.create_view(&Default::default());
    let idle = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let (ports, (input, output)) = support::declared(|io| {
        let input = io.read("in", SHARED);
        let output = io.publish("out", OWN);
        io.may_forward(input, output);
        (input, output)
    });
    let mut probe = Probe::new("filter", ports, Box::new(|_| {}));
    let off = idle.clone();
    probe.publish = Box::new(move |ports| {
        if off.load(std::sync::atomic::Ordering::Relaxed) {
            ports.forward(output, input);
        } else {
            ports.publish_view(output, &own_view);
        }
    });
    graph.add_pass(probe);

    let (ports, (made, first)) =
        support::declared(|io| (io.read("own", OWN), io.read("shared", SHARED)));
    let seen = log.clone();
    graph.add_pass(Probe::new(
        "reader",
        ports,
        Box::new(move |ctx| {
            let read = ctx.ports.read();
            let forwarded = read.view(made) == read.view(first);
            let texture = read.texture(made) == Some(read.view(made).texture());
            note(&seen, format!("forwarded {forwarded}, texture {texture}"));
        }),
    ));
    graph.lock(4, 4);
    graph.validate_dependencies().expect("wired");
    let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());
    for off in [true, false, true] {
        idle.store(off, std::sync::atomic::Ordering::Relaxed);
        graph.execute(&scene, &target, &target).unwrap();
    }
    assert_eq!(
        *log.lock().unwrap(),
        [
            "forwarded true, texture true",
            "forwarded false, texture true",
            "forwarded true, texture true"
        ]
    );
}
