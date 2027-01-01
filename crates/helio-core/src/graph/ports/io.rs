//! The pass author's half: one `declare` that yields the pins and the handles.

use super::bind::Source;
use super::ty::{Access, ColumnType, Layout, PortType, TextureType};
use crate::{BufferContract, PayloadContract};
use std::any::Any;
use std::marker::PhantomData;
use std::sync::Arc;

/// A value as a slot holds it.
pub type BoxedValue = Arc<dyn Any + Send + Sync>;

/// The value a required value input reads when its producer is off.
#[derive(Clone, Copy, Debug)]
pub struct Blank(pub fn() -> BoxedValue);

impl PartialEq for Blank {
    /// Whether there is one is what a declaration says; which function makes
    /// it is not compared.
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl Eq for Blank {}

fn default_value<T: Default + Any + Send + Sync>() -> BoxedValue {
    Arc::new(T::default())
}

/// A column a contract names: the default binding of a port and its type.
/// Api crates declare these as constants.
pub struct Contract<K> {
    pub name: &'static str,
    pub ty: ColumnType,
    blank: Option<Blank>,
    blank_bytes: u64,
    chain: bool,
    _kind: PhantomData<fn() -> K>,
}

impl<K> std::fmt::Debug for Contract<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Contract({}: {})", self.name, self.ty)
    }
}

impl<K> Clone for Contract<K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K> Copy for Contract<K> {}

/// The kind of a texture contract or handle.
#[derive(Debug)]
pub enum Texture {}
/// The kind of a buffer contract or handle.
#[derive(Debug)]
pub enum Buffer {}
/// The kind of a contract or handle of a Rust value of type `T`.
#[derive(Debug)]
pub struct Value<T>(PhantomData<fn() -> T>, std::convert::Infallible);

impl Contract<Texture> {
    pub const fn texture(name: &'static str, ty: TextureType) -> Self {
        Self::of(name, ColumnType::Texture(ty))
    }
}

impl Contract<Buffer> {
    pub const fn buffer(name: &'static str, layout: Layout) -> Self {
        Self::of(name, ColumnType::Buffer(layout))
    }

    /// The size of the zeroed buffer that stands in for a missing producer,
    /// when the reader's shader needs more than one row (a fixed-size array).
    pub const fn with_blank_size(mut self, bytes: u64) -> Self {
        self.blank_bytes = bytes;
        self
    }
}

impl<T: Any + Send + Sync> Contract<Value<T>> {
    pub const fn value(name: &'static str, id: &'static str) -> Self {
        Self::of(
            name,
            ColumnType::Value {
                id,
                size: std::mem::size_of::<T>(),
                align: std::mem::align_of::<T>(),
            },
        )
    }

    /// `T::default()` stands in when the producer is off (an empty table).
    /// Without it a pass that requires the value is turned off instead.
    /// Textures (zero texels) and buffers (no rows) always have a blank.
    pub const fn with_blank(mut self) -> Self
    where
        T: Default,
    {
        self.blank = Some(Blank(default_value::<T>));
        self
    }
}

impl<K> Contract<K> {
    const fn of(name: &'static str, ty: ColumnType) -> Self {
        Self {
            name,
            ty,
            blank: None,
            blank_bytes: 0,
            chain: false,
            _kind: PhantomData,
        }
    }

    /// An image later passes each replace (the scene colour). Wired by
    /// default: an input or a modify port takes the latest link written
    /// before it, and every output after the first writes a new link, the
    /// column `name#node`.
    pub const fn chain(mut self) -> Self {
        self.chain = true;
        self
    }
}

/// A pass's handle to one of its ports: the port's index in its declaration.
/// The graph turns it into a column slot once, at build.
pub struct Port<K> {
    pub(crate) index: u16,
    _kind: PhantomData<fn() -> K>,
}

impl<K> Clone for Port<K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K> Copy for Port<K> {}
impl<K> std::fmt::Debug for Port<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Port({})", self.index)
    }
}

impl<K> Port<K> {
    pub fn index(self) -> usize {
        self.index as usize
    }
}

/// An input the pass does without and has no use for a blank of: reading it
/// gives `None` when nothing produced it this frame.
pub struct Opt<K>(pub(crate) Port<K>);

impl<K> Clone for Opt<K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K> Copy for Opt<K> {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Input,
    Output,
    /// Reads and writes one column, listed with the outputs.
    Modify,
}

/// One pin of a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortDecl {
    /// The pin's name, unique in the pass; graph files bind by it.
    pub label: &'static str,
    /// The column default wiring looks for. Never used at build or execute.
    pub column: &'static str,
    pub ty: PortType,
    pub direction: Direction,
    /// An input the pass does without (a silent stand-in). A required one
    /// with no producer gets a blank and a warning, or turns the pass off
    /// when its type has none.
    pub optional: bool,
    /// Reads last frame's value.
    pub previous: bool,
    /// An output the pass makes itself and publishes; the graph allocates
    /// nothing for it.
    pub owned: bool,
    /// An owned value set once per graph, readable by hosts and other passes
    /// whether or not the pass runs (a control or stats handle).
    pub offered: bool,
    /// Where the column comes from when no pass makes it.
    pub external: Option<Source>,
    /// An output that may be this input's own view.
    pub forwards: Option<u16>,
    /// What consumers of this output read instead when the node is disabled
    /// or left out of a view.
    pub bypass: Option<u16>,
    /// An input that reads every entry of its contract, or one such entry.
    pub list: bool,
    /// A port of a chain contract ([`Contract::chain`]).
    pub chain: bool,
    pub blank: Option<Blank>,
    /// The least size of a buffer blank (0: one row).
    pub blank_bytes: u64,
}

impl PortDecl {
    /// Whether a required input of this port can be given a blank.
    pub fn has_blank(&self) -> bool {
        !matches!(self.ty.ty, ColumnType::Value { .. }) || self.blank.is_some()
    }
}

/// A parameter's value, as a graph file or a feature's settings give it.
#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

/// A parameter a pass declared.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamDecl {
    pub key: &'static str,
    pub label: &'static str,
    pub default: ParamValue,
    /// Numeric bounds, for the editor's widget.
    pub range: Option<(f64, f64)>,
    /// The values of a choice.
    pub choices: &'static [&'static str],
}

/// Collects a pass's ports and parameters. Needs no device: ports may depend
/// on parameters only, so the editor reads pins by running `declare`.
#[derive(Default)]
pub struct Io {
    ports: Vec<PortDecl>,
    params: Vec<ParamDecl>,
    values: Vec<(String, ParamValue)>,
}

/// A pass's ports, declared once. Run at registration (pins) and at build
/// (handles).
pub trait Ports: Sized {
    fn declare(io: &mut Io) -> Self;

    /// The declarations and handles under a node's saved parameter values
    /// (empty: the defaults).
    fn declared(values: Vec<(String, ParamValue)>) -> (Vec<PortDecl>, Self) {
        let mut io = Io::with_params(values);
        let handles = Self::declare(&mut io);
        (io.into_ports(), handles)
    }
}

impl Io {
    /// Declaring with a node's saved parameter values.
    pub fn with_params(values: Vec<(String, ParamValue)>) -> Self {
        Self {
            values,
            ..Self::default()
        }
    }

    pub fn into_ports(self) -> Vec<PortDecl> {
        self.ports
    }

    pub fn params(&self) -> &[ParamDecl] {
        &self.params
    }

    /// A required input.
    pub fn read<K>(&mut self, label: &'static str, c: Contract<K>) -> Port<K> {
        self.add(label, c, read_access(&c.ty), Direction::Input, |_| {})
    }

    /// An input used another way than its kind's plain read (copied from).
    pub fn read_as<K>(&mut self, label: &'static str, c: Contract<K>, access: Access) -> Port<K> {
        self.add(label, c, access, Direction::Input, |_| {})
    }

    /// An input the pass does without: its blank is read, silently.
    pub fn optional<K>(&mut self, label: &'static str, c: Contract<K>) -> Port<K> {
        self.add(label, c, read_access(&c.ty), Direction::Input, |p| {
            p.optional = true
        })
    }

    /// An input the pass branches on.
    pub fn maybe<K>(&mut self, label: &'static str, c: Contract<K>) -> Opt<K> {
        Opt(self.optional(label, c))
    }

    /// Last frame's value of a column.
    pub fn previous<K>(&mut self, label: &'static str, c: Contract<K>) -> Port<K> {
        self.add(label, c, read_access(&c.ty), Direction::Input, |p| {
            p.optional = true;
            p.previous = true;
        })
    }

    /// An output the graph allocates (textures). Buffers and values are
    /// always the pass's own, so for them this is [`Self::publish`].
    pub fn write<K>(&mut self, label: &'static str, c: Contract<K>, access: Access) -> Port<K> {
        self.add(label, c, access, Direction::Output, |_| {})
    }

    /// An output the pass makes itself and publishes every frame it runs.
    pub fn publish<K>(&mut self, label: &'static str, c: Contract<K>) -> Port<K> {
        self.add(label, c, write_access(&c.ty), Direction::Output, |p| {
            p.owned = true
        })
    }

    /// A value the pass offers once per built graph: a control or stats
    /// handle hosts and tests reach with [`crate::RenderGraph::host`].
    pub fn offer<T: Any + Send + Sync>(
        &mut self,
        label: &'static str,
        c: Contract<Value<T>>,
    ) -> Port<Value<T>> {
        self.add(label, c, Access::Cpu, Direction::Output, |p| {
            p.owned = true;
            p.offered = true;
        })
    }

    /// Reads and writes one column.
    pub fn modify<K>(&mut self, label: &'static str, c: Contract<K>, access: Access) -> Port<K> {
        self.add(label, c, access, Direction::Modify, |_| {})
    }

    /// Draws over an attachment; it starts cleared when nothing wrote it.
    pub fn draw(&mut self, label: &'static str, c: Contract<Texture>) -> Port<Texture> {
        let access = match c.ty {
            ColumnType::Texture(t) if is_depth(t) => Access::DepthAttachment,
            _ => Access::ColorAttachment,
        };
        self.modify(label, c, access)
    }

    /// One of several writers of a column. The graph clears it for the first
    /// one that runs ([`crate::PassContext::load_op`]).
    pub fn contribute<K>(
        &mut self,
        label: &'static str,
        c: Contract<K>,
        access: Access,
    ) -> Port<K> {
        self.modify(label, c, access)
    }

    /// An output that may be `input`'s own view this frame
    /// ([`crate::PassContext::forward`]).
    pub fn forward<K>(
        &mut self,
        label: &'static str,
        c: Contract<K>,
        input: Port<K>,
        access: Access,
    ) -> Port<K> {
        let output = self.add(label, c, access, Direction::Output, |_| {});
        self.may_forward(input, output);
        output
    }

    /// `output`, which the pass makes itself ([`Self::publish`]), may be
    /// `input`'s own view this frame, as [`Self::forward`]'s output may.
    pub fn may_forward<K>(&mut self, input: Port<K>, output: Port<K>) {
        self.ports[output.index()].forwards = Some(input.index);
        self.bypass(input, output);
    }

    /// Consumers of `output` read `input`'s column when this node is off.
    pub fn bypass<K>(&mut self, input: Port<K>, output: Port<K>) {
        self.ports[output.index()].bypass = Some(input.index);
    }

    /// The scene's rows under a contract. Absent rows read as an empty buffer.
    /// Declaring the same rows twice (two parts of a pass that both read them)
    /// gives the one port.
    pub fn scene<R>(&mut self, c: BufferContract<R>) -> Port<Buffer> {
        let contract: Contract<Buffer> = Contract::buffer(
            c.name(),
            Layout {
                id: c.name(),
                stride: BufferContract::<R>::ROW_BYTES,
            },
        );
        if let Some(index) = self
            .ports
            .iter()
            .position(|p| p.external == Some(Source::Scene(c.name())) && p.ty.ty == contract.ty)
        {
            return Port {
                index: index as u16,
                _kind: PhantomData,
            };
        }
        self.add(
            c.name(),
            contract,
            Access::StorageRead,
            Direction::Input,
            |p| {
                p.optional = true;
                p.external = Some(Source::Scene(c.name()));
            },
        )
    }

    /// The CPU payload the host published under a contract.
    pub fn payload<T: Any + Send + Sync>(&mut self, c: PayloadContract<T>) -> Opt<Value<T>> {
        let contract = Contract::<Value<T>>::value(c.key(), c.key());
        Opt(
            self.add(c.key(), contract, Access::Cpu, Direction::Input, |p| {
                p.optional = true;
                p.external = Some(Source::Payload(c.key()));
            }),
        )
    }

    /// An input the renderer (or a test) sets
    /// ([`crate::RenderGraph::set_value`] and friends).
    pub fn host<K>(&mut self, label: &'static str, c: Contract<K>) -> Port<K> {
        self.add(label, c, read_access(&c.ty), Direction::Input, |p| {
            p.external = Some(Source::Host)
        })
    }

    /// A host input the pass branches on: what the renderer only has for
    /// some scenes (a buffer beside the TLAS). Absent without a warning.
    pub fn host_maybe<K>(&mut self, label: &'static str, c: Contract<K>) -> Opt<K> {
        Opt(
            self.add(label, c, read_access(&c.ty), Direction::Input, |p| {
                p.optional = true;
                p.external = Some(Source::Host);
            }),
        )
    }

    /// Draws into or writes a column the renderer provides (target, depth).
    pub fn host_target(&mut self, label: &'static str, c: Contract<Texture>) -> Port<Texture> {
        let port = self.draw(label, c);
        self.ports[port.index()].external = Some(Source::Host);
        port
    }

    /// First writer of a column the renderer provides (the pass that
    /// initialises the target); [`Self::host_target`] draws over one.
    pub fn host_write(&mut self, label: &'static str, c: Contract<Texture>) -> Port<Texture> {
        let port = self.add(label, c, write_access(&c.ty), Direction::Output, |p| {
            p.external = Some(Source::Host)
        });
        if matches!(c.ty, ColumnType::Texture(t) if !is_depth(t)) {
            self.ports[port.index()].ty.access = Access::ColorAttachment;
        }
        port
    }

    /// Every entry of a contract, however many nodes make one.
    pub fn list<K>(&mut self, label: &'static str, c: Contract<K>) -> Port<K> {
        self.add(label, c, read_access(&c.ty), Direction::Input, |p| {
            p.optional = true;
            p.list = true;
        })
    }

    /// This node's entry of a list contract; published by the pass.
    pub fn entry<K>(&mut self, label: &'static str, c: Contract<K>) -> Port<K> {
        self.add(label, c, write_access(&c.ty), Direction::Output, |p| {
            p.owned = true;
            p.list = true;
        })
    }

    /// Declares the port just added as reading by UV: any size will do.
    pub fn any_extent(&mut self) -> &mut Self {
        if let Some(last) = self.ports.last_mut() {
            last.ty.any_extent = true;
        }
        self
    }

    pub fn text(
        &mut self,
        key: &'static str,
        label: &'static str,
        default: &'static str,
    ) -> String {
        match self.param(key, label, ParamValue::Text(default.to_string()), None, &[]) {
            ParamValue::Text(v) => v,
            _ => default.to_string(),
        }
    }

    pub fn toggle(&mut self, key: &'static str, label: &'static str, default: bool) -> bool {
        match self.param(key, label, ParamValue::Bool(default), None, &[]) {
            ParamValue::Bool(v) => v,
            _ => default,
        }
    }

    pub fn int(
        &mut self,
        key: &'static str,
        label: &'static str,
        (min, max): (i64, i64),
        default: i64,
    ) -> i64 {
        let range = Some((min as f64, max as f64));
        match self.param(key, label, ParamValue::Int(default), range, &[]) {
            ParamValue::Int(v) => v.clamp(min, max),
            ParamValue::Float(v) => (v as i64).clamp(min, max),
            _ => default,
        }
    }

    pub fn float(
        &mut self,
        key: &'static str,
        label: &'static str,
        (min, max): (f64, f64),
        default: f64,
    ) -> f64 {
        match self.param(
            key,
            label,
            ParamValue::Float(default),
            Some((min, max)),
            &[],
        ) {
            ParamValue::Float(v) => v.clamp(min, max),
            ParamValue::Int(v) => (v as f64).clamp(min, max),
            _ => default,
        }
    }

    /// The chosen index of `choices`.
    pub fn choice(
        &mut self,
        key: &'static str,
        label: &'static str,
        choices: &'static [&'static str],
        default: usize,
    ) -> usize {
        let text = ParamValue::Text(choices[default].to_string());
        match self.param(key, label, text, None, choices) {
            ParamValue::Text(v) => choices.iter().position(|c| *c == v).unwrap_or(default),
            _ => default,
        }
    }

    fn param(
        &mut self,
        key: &'static str,
        label: &'static str,
        default: ParamValue,
        range: Option<(f64, f64)>,
        choices: &'static [&'static str],
    ) -> ParamValue {
        let value = self
            .values
            .iter()
            .find(|(k, _)| k == key)
            .map_or_else(|| default.clone(), |(_, v)| v.clone());
        self.params.push(ParamDecl {
            key,
            label,
            default,
            range,
            choices,
        });
        value
    }

    fn add<K>(
        &mut self,
        label: &'static str,
        c: Contract<K>,
        access: Access,
        direction: Direction,
        set: impl FnOnce(&mut PortDecl),
    ) -> Port<K> {
        debug_assert!(
            self.ports.iter().all(|p| p.label != label),
            "two ports called `{label}`"
        );
        let index = u16::try_from(self.ports.len()).expect("a pass has fewer than 65536 ports");
        let mut decl = PortDecl {
            label,
            column: c.name,
            ty: PortType {
                ty: c.ty,
                access,
                any_extent: false,
            },
            direction,
            optional: false,
            previous: false,
            // Only textures can be allocated by the graph.
            owned: direction == Direction::Output && !matches!(c.ty, ColumnType::Texture(_)),
            offered: false,
            external: None,
            forwards: None,
            bypass: None,
            list: false,
            chain: c.chain,
            blank: c.blank,
            blank_bytes: c.blank_bytes,
        };
        set(&mut decl);
        self.ports.push(decl);
        Port {
            index,
            _kind: PhantomData,
        }
    }
}

fn is_depth(t: TextureType) -> bool {
    matches!(t.format, super::ty::Format::Exact(f) if f.is_depth_stencil_format())
}

fn read_access(ty: &ColumnType) -> Access {
    match ty {
        ColumnType::Texture(_) => Access::Sampled,
        ColumnType::Buffer(_) => Access::StorageRead,
        ColumnType::Value { .. } => Access::Cpu,
    }
}

fn write_access(ty: &ColumnType) -> Access {
    match ty {
        ColumnType::Texture(t) if is_depth(*t) => Access::DepthAttachment,
        ColumnType::Texture(_) => Access::StorageWrite,
        ColumnType::Buffer(_) => Access::StorageReadWrite,
        ColumnType::Value { .. } => Access::Cpu,
    }
}
