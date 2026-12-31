//! The frame's column slots and what a pass sees of them.
//!
//! The graph keeps one [`Slot`] per column. A pass reads and publishes through
//! its handles: a handle is an index into the pass's [`PortMap`], which holds
//! the column each port was bound to when the graph was built. No frame-time
//! path looks anything up by name.

use super::ports::{Binding, Buffer, ColumnId, Opt, Port, PortDecl, Texture, Value};
use super::TransientBufferPool;
use crate::scene_input::{BufferHandle, FlushedRows};
use std::any::Any;
use std::sync::Arc;

/// One column this frame (or, on a port, the blank it falls back to).
#[derive(Clone, Default)]
pub(crate) struct Slot {
    pub texture: Option<wgpu::Texture>,
    pub view: Option<wgpu::TextureView>,
    /// A layered column seen as its first layer.
    pub view_2d: Option<wgpu::TextureView>,
    pub buffer: Option<wgpu::Buffer>,
    /// A scene column's buffer with its row count and generations.
    pub scene: Option<BufferHandle>,
    pub flushed: Option<FlushedRows>,
    pub value: Option<super::ports::BoxedValue>,
    /// Something put this frame's contents here.
    pub written: bool,
    pub demanded: bool,
}

impl Slot {
    /// Starts a frame: the resources stay, so a previous-frame read and an
    /// offered value still find them.
    pub(crate) fn begin_frame(&mut self, offered: bool) {
        self.written = offered;
        self.demanded = false;
    }

    /// Drops the slot's texture and views, returning the texture.
    pub(crate) fn forget_texture(&mut self) -> Option<wgpu::Texture> {
        self.view = None;
        self.view_2d = None;
        self.texture.take()
    }
}

/// What one pass's handles stand for, made when the graph is built.
#[derive(Default)]
pub(crate) struct PortMap {
    pub decls: Vec<PortDecl>,
    pub bound: Vec<Option<Binding>>,
    /// The entries of each list port, by port index.
    pub lists: Vec<(usize, Vec<ColumnId>)>,
    /// Per port: the blank read when nothing produced its column.
    pub blanks: Vec<Slot>,
    /// Per port: this pass is the first to write the column this frame.
    pub first_writer: Vec<bool>,
}

/// A pass's ports over the frame's slots.
#[derive(Clone, Copy)]
pub struct PassRead<'a> {
    pub(crate) slots: &'a [Slot],
    pub(crate) map: &'a PortMap,
}

impl<'a> PassRead<'a> {
    fn bound(&self, port: usize) -> Option<(&'a Slot, Binding)> {
        let binding = self.map.bound.get(port).copied().flatten()?;
        Some((&self.slots[binding.column], binding))
    }

    /// The column's slot if it has contents this pass may read.
    fn live(&self, port: usize) -> Option<&'a Slot> {
        let (slot, binding) = self.bound(port)?;
        (slot.written || binding.previous || !self.is_input(port)).then_some(slot)
    }

    fn is_input(&self, port: usize) -> bool {
        self.map.decls[port].direction == super::ports::Direction::Input
    }

    fn pick<T>(&self, port: usize, get: impl Fn(&'a Slot) -> Option<T>) -> Option<T> {
        self.live(port)
            .and_then(&get)
            .or_else(|| self.map.blanks.get(port).and_then(&get))
    }

    fn missing(&self, port: usize, what: &str) -> ! {
        panic!(
            "port `{}` has no {what}: it is an output nothing published yet, or an optional \
             value (declare it with `maybe` and read `try_value`)",
            self.map.decls[port].label
        )
    }

    pub fn view(&self, h: Port<Texture>) -> &'a wgpu::TextureView {
        self.pick(h.index(), |s| s.view.as_ref())
            .unwrap_or_else(|| self.missing(h.index(), "texture"))
    }

    /// The first layer of a layered column; the view itself otherwise.
    pub fn view_2d(&self, h: Port<Texture>) -> &'a wgpu::TextureView {
        self.pick(h.index(), |s| s.view_2d.as_ref().or(s.view.as_ref()))
            .unwrap_or_else(|| self.missing(h.index(), "texture"))
    }

    pub fn texture(&self, h: Port<Texture>) -> Option<&'a wgpu::Texture> {
        self.pick(h.index(), |s| s.texture.as_ref())
    }

    pub fn try_view(&self, h: Opt<Texture>) -> Option<&'a wgpu::TextureView> {
        let (slot, binding) = self.bound(h.0.index())?;
        (slot.written || binding.previous)
            .then_some(slot.view.as_ref())
            .flatten()
    }

    pub fn buffer(&self, h: Port<Buffer>) -> &'a wgpu::Buffer {
        self.pick(h.index(), |s| s.buffer.as_ref())
            .unwrap_or_else(|| self.missing(h.index(), "buffer"))
    }

    pub fn try_buffer(&self, h: Opt<Buffer>) -> Option<&'a wgpu::Buffer> {
        let (slot, binding) = self.bound(h.0.index())?;
        (slot.written || binding.previous)
            .then_some(slot.buffer.as_ref())
            .flatten()
    }

    /// A scene column's rows: the buffer with its size and generations.
    pub fn rows(&self, h: Port<Buffer>) -> Option<&'a BufferHandle> {
        self.live(h.index()).and_then(|s| s.scene.as_ref())
    }

    /// The rows a scene column received in its last flush, when kept.
    pub fn flushed_rows(&self, h: Port<Buffer>) -> Option<&'a FlushedRows> {
        self.live(h.index()).and_then(|s| s.flushed.as_ref())
    }

    pub fn value<T: Any + Send + Sync>(&self, h: Port<Value<T>>) -> Arc<T> {
        let value = self
            .pick(h.index(), |s| s.value.clone())
            .unwrap_or_else(|| self.missing(h.index(), "value"));
        downcast(value, self.map.decls[h.index()].label)
    }

    pub fn try_value<T: Any + Send + Sync>(&self, h: Opt<Value<T>>) -> Option<Arc<T>> {
        let (slot, binding) = self.bound(h.0.index())?;
        let value = (slot.written || binding.previous)
            .then(|| slot.value.clone())
            .flatten()?;
        Some(downcast(value, self.map.decls[h.0.index()].label))
    }

    fn entries<K>(&self, h: Port<K>) -> impl Iterator<Item = &'a Slot> + 'a {
        let slots = self.slots;
        self.map
            .lists
            .iter()
            .find(|(port, _)| *port == h.index())
            .into_iter()
            .flat_map(|(_, columns)| columns.iter())
            .map(move |&c| &slots[c])
            .filter(|slot| slot.written)
    }

    /// The textures of a list port, one per node that wrote its entry.
    pub fn views(&self, h: Port<Texture>) -> impl Iterator<Item = &'a wgpu::TextureView> + 'a {
        self.entries(h).filter_map(|s| s.view.as_ref())
    }

    pub fn buffers(&self, h: Port<Buffer>) -> impl Iterator<Item = &'a wgpu::Buffer> + 'a {
        self.entries(h).filter_map(|s| s.buffer.as_ref())
    }

    pub fn values<T: Any + Send + Sync>(
        &self,
        h: Port<Value<T>>,
    ) -> impl Iterator<Item = Arc<T>> + 'a {
        let label = self.map.decls[h.index()].label;
        self.entries(h)
            .filter_map(|s| s.value.clone())
            .map(move |v| downcast(v, label))
    }

    /// Whether something produced this port's column this frame.
    pub fn written<K>(&self, h: Port<K>) -> bool {
        self.bound(h.index()).is_some_and(|(slot, _)| slot.written)
    }

    /// Whether a reader asked for this output this frame.
    pub fn demanded<K>(&self, h: Port<K>) -> bool {
        self.bound(h.index()).is_some_and(|(slot, _)| slot.demanded)
    }

    /// Whether the port is bound to a column at all.
    pub fn is_bound<K>(&self, h: Port<K>) -> bool {
        self.map.bound.get(h.index()).copied().flatten().is_some()
    }

    /// Clear for the first pass that writes the column this frame, load for
    /// the ones after it.
    pub fn load_op<V>(&self, h: Port<Texture>, clear: V) -> wgpu::LoadOp<V> {
        if self.map.first_writer.get(h.index()) == Some(&true) {
            wgpu::LoadOp::Clear(clear)
        } else {
            wgpu::LoadOp::Load
        }
    }

    pub(crate) fn column<K>(&self, h: Port<K>) -> Option<ColumnId> {
        self.bound(h.index()).map(|(_, b)| b.column)
    }
}

/// A pass's ports with the right to publish into its outputs.
pub struct PassIo<'a> {
    pub(crate) slots: &'a mut [Slot],
    pub(crate) map: &'a PortMap,
}

impl PassIo<'_> {
    pub fn read(&self) -> PassRead<'_> {
        PassRead {
            slots: self.slots,
            map: self.map,
        }
    }

    fn slot<K>(&mut self, h: Port<K>) -> Option<&mut Slot> {
        let decl = &self.map.decls[h.index()];
        assert!(
            decl.direction != super::ports::Direction::Input,
            "`{}` is an input",
            decl.label
        );
        let binding = self.map.bound.get(h.index()).copied().flatten()?;
        Some(&mut self.slots[binding.column])
    }

    pub fn publish_view(&mut self, h: Port<Texture>, view: &wgpu::TextureView) {
        if let Some(slot) = self.slot(h) {
            slot.texture = Some(view.texture().clone());
            slot.view = Some(view.clone());
            slot.view_2d = None;
            slot.written = true;
        }
    }

    pub fn publish_texture(
        &mut self,
        h: Port<Texture>,
        texture: &wgpu::Texture,
        view: &wgpu::TextureView,
    ) {
        if let Some(slot) = self.slot(h) {
            slot.texture = Some(texture.clone());
            slot.view = Some(view.clone());
            slot.view_2d = None;
            slot.written = true;
        }
    }

    pub fn publish_buffer(&mut self, h: Port<Buffer>, buffer: &wgpu::Buffer) {
        if let Some(slot) = self.slot(h) {
            slot.buffer = Some(buffer.clone());
            slot.written = true;
        }
    }

    pub fn publish<T: Any + Send + Sync>(&mut self, h: Port<Value<T>>, value: T) {
        if let Some(slot) = self.slot(h) {
            store(slot, value);
        }
    }

    /// Makes `output` the input's own resource for this frame.
    pub fn forward<K>(&mut self, output: Port<K>, input: Port<K>) {
        let Some(binding) = self.map.bound.get(input.index()).copied().flatten() else {
            return;
        };
        let source = self.slots[binding.column].clone();
        if let Some(slot) = self.slot(output) {
            let demanded = slot.demanded;
            *slot = source;
            slot.demanded = demanded;
            slot.written = true;
        }
    }
}

/// Stores a value in a slot, reusing its allocation while nobody holds it.
pub(crate) fn store<T: Any + Send + Sync>(slot: &mut Slot, value: T) {
    slot.written = true;
    if let Some(held) = slot.value.as_mut().and_then(Arc::get_mut) {
        if let Some(held) = held.downcast_mut::<T>() {
            *held = value;
            return;
        }
    }
    slot.value = Some(Arc::new(value));
}

pub(crate) fn downcast<T: Any + Send + Sync>(
    value: super::ports::BoxedValue,
    label: &str,
) -> Arc<T> {
    value.downcast::<T>().unwrap_or_else(|_| {
        panic!(
            "`{label}` holds another type than {}: two contracts share one value id",
            std::any::type_name::<T>()
        )
    })
}

/// Accessors every pass-facing context has.
pub trait PortReads {
    fn reads(&self) -> PassRead<'_>;

    fn view(&self, h: Port<Texture>) -> wgpu::TextureView {
        self.reads().view(h).clone()
    }
    fn view_2d(&self, h: Port<Texture>) -> wgpu::TextureView {
        self.reads().view_2d(h).clone()
    }
    fn texture(&self, h: Port<Texture>) -> Option<wgpu::Texture> {
        self.reads().texture(h).cloned()
    }
    fn try_view(&self, h: Opt<Texture>) -> Option<wgpu::TextureView> {
        self.reads().try_view(h).cloned()
    }
    fn buffer(&self, h: Port<Buffer>) -> wgpu::Buffer {
        self.reads().buffer(h).clone()
    }
    fn try_buffer(&self, h: Opt<Buffer>) -> Option<wgpu::Buffer> {
        self.reads().try_buffer(h).cloned()
    }
    fn rows(&self, h: Port<Buffer>) -> Option<BufferHandle> {
        self.reads().rows(h).cloned()
    }
    fn value<T: Any + Send + Sync>(&self, h: Port<Value<T>>) -> Arc<T> {
        self.reads().value(h)
    }
    fn try_value<T: Any + Send + Sync>(&self, h: Opt<Value<T>>) -> Option<Arc<T>> {
        self.reads().try_value(h)
    }
    fn written<K>(&self, h: Port<K>) -> bool {
        self.reads().written(h)
    }
    fn demanded<K>(&self, h: Port<K>) -> bool {
        self.reads().demanded(h)
    }
    fn load_op<V>(&self, h: Port<Texture>, clear: V) -> wgpu::LoadOp<V> {
        self.reads().load_op(h, clear)
    }
}

impl PortReads for PassRead<'_> {
    fn reads(&self) -> PassRead<'_> {
        *self
    }
}

impl PortReads for PassIo<'_> {
    fn reads(&self) -> PassRead<'_> {
        self.read()
    }
}

/// Where a pass asks, before the frame, for outputs it will use only when its
/// producer makes them.
pub struct Demands<'a> {
    pub(crate) columns: &'a mut Vec<ColumnId>,
    pub(crate) map: &'a PortMap,
}

impl Demands<'_> {
    pub fn demand<K>(&mut self, h: Port<K>) {
        if let Some(binding) = self.map.bound.get(h.index()).copied().flatten() {
            self.columns.push(binding.column);
        }
    }
}

/// Buffers leased for a column this frame.
pub(crate) fn lease<K>(
    pool: &TransientBufferPool,
    device: &wgpu::Device,
    read: PassRead<'_>,
    h: Port<K>,
    label: &'static str,
    size: u64,
) -> wgpu::Buffer {
    let column = read.column(h).expect("a leased port is bound");
    pool.lease(device, column, label, size)
}

/// A pass's ports with no graph, for a unit test that prepares a pass by
/// hand: every port is bound to a column of its own, and has contents only
/// where the test gives them.
pub struct StandalonePorts {
    slots: Vec<Slot>,
    map: PortMap,
}

impl StandalonePorts {
    /// The ports of a pass ([`crate::RenderPass::ports`]).
    pub fn new(decls: &[PortDecl]) -> Self {
        Self {
            slots: vec![Slot::default(); decls.len()],
            map: PortMap {
                decls: decls.to_vec(),
                bound: decls
                    .iter()
                    .enumerate()
                    .map(|(column, decl)| {
                        Some(Binding {
                            column,
                            previous: decl.previous,
                        })
                    })
                    .collect(),
                lists: Vec::new(),
                blanks: vec![Slot::default(); decls.len()],
                first_writer: vec![false; decls.len()],
            },
        }
    }

    /// Gives the port called `label` this frame's contents.
    ///
    /// # Panics
    ///
    /// When the pass has no such port.
    pub fn with_view(mut self, label: &str, view: &wgpu::TextureView) -> Self {
        let port = self.port(label);
        self.slots[port].view = Some(view.clone());
        self.slots[port].written = true;
        self
    }

    /// Gives every port of the scene column `column` this frame's rows; a
    /// pass that reads no such column is unchanged.
    pub fn with_rows(mut self, column: &str, rows: &BufferHandle) -> Self {
        for (port, decl) in self.map.decls.iter().enumerate() {
            if decl.column == column {
                let slot = &mut self.slots[port];
                slot.buffer = Some(rows.buffer.clone());
                slot.scene = Some(rows.clone());
                slot.written = true;
            }
        }
        self
    }

    /// Gives every port of the value column `column` this frame's value, as
    /// a host sets it; a pass that reads no such column is unchanged.
    pub fn with_value<T: Any + Send + Sync + Clone>(mut self, column: &str, value: T) -> Self {
        for (port, decl) in self.map.decls.iter().enumerate() {
            if decl.column == column {
                store(&mut self.slots[port], value.clone());
            }
        }
        self
    }

    /// Marks the output called `label` as demanded this frame, as a reader's
    /// [`Demands::demand`] does (`written` stays false).
    ///
    /// # Panics
    ///
    /// When the pass has no such port.
    pub fn with_demanded(mut self, label: &str) -> Self {
        let port = self.port(label);
        self.slots[port].demanded = true;
        self
    }

    /// The labels of the ports `declare` demands, as
    /// [`crate::RenderPass::declare_frame_demands`] declares them.
    pub fn demands(&self, declare: impl FnOnce(&mut Demands<'_>)) -> Vec<&'static str> {
        let mut columns = Vec::new();
        declare(&mut Demands {
            columns: &mut columns,
            map: &self.map,
        });
        // Each port has the column of its own index.
        columns
            .into_iter()
            .map(|c| self.map.decls[c].label)
            .collect()
    }

    fn port(&self, label: &str) -> usize {
        self.map
            .decls
            .iter()
            .position(|d| d.label == label)
            .unwrap_or_else(|| panic!("no port `{label}`"))
    }

    pub fn read(&self) -> PassRead<'_> {
        PassRead {
            slots: &self.slots,
            map: &self.map,
        }
    }

    /// To publish the pass's outputs into ([`crate::RenderPass::publish`]).
    pub fn io(&mut self) -> PassIo<'_> {
        PassIo {
            slots: &mut self.slots,
            map: &self.map,
        }
    }
}
