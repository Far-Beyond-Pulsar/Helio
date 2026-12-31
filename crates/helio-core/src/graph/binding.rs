//! Wiring a graph: its column table, each pass's handles, the frame's slots,
//! and what hosts reach columns with.
//!
//! The table is built once, at lock, over every pass of the graph in build
//! order (dormant ones too), so a column keeps its index whatever joins or
//! leaves. Only the per-member maps are rebuilt on a reschedule.

use std::any::Any;
use std::marker::PhantomData;
use std::sync::Arc;

use super::execution::{PassPlace, RenderGraph};
use super::ports::{
    apply_bypass, bind_defaults, check, needs_clear, run_set, Access, BindError, BindErrorKind,
    Bindings, BoxedValue, Buffer, Column, ColumnId, ColumnType, Contract, Direction, Node,
    PortDecl, Source, StandIn, Texture, TextureType, Value,
};
use super::slots::{store, PassIo, PortMap, Slot};

/// The columns the renderer provides every frame.
pub mod host {
    use super::super::ports::{Contract, Extent, Format, Layers, Tag, Texture, TextureType};

    /// The presented surface, the `target` of
    /// [`RenderGraph::execute`](crate::RenderGraph::execute). Declare it with
    /// `Io::host_target` (draws over it) or `Io::host_write` (initializes it).
    pub const TARGET: Contract<Texture> = Contract::texture(
        "target",
        TextureType {
            format: Format::Target,
            dim: wgpu::TextureViewDimension::D2,
            layers: Layers::Fixed(1),
            extent: Extent::Output(1),
            samples: 1,
            mips: 1,
            tag: None,
        },
    );

    /// The frame's depth buffer: the `depth` of
    /// [`RenderGraph::execute`](crate::RenderGraph::execute), or the graph's
    /// own when a pass `write`s it.
    pub const DEPTH: Contract<Texture> = Contract::texture(
        "depth",
        TextureType::internal(wgpu::TextureFormat::Depth32Float).tag(Tag::Depth),
    );
}

/// A host's handle to a column of one built graph.
pub struct HostColumn<K> {
    column: ColumnId,
    _kind: PhantomData<fn() -> K>,
}

impl<K> Clone for HostColumn<K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K> Copy for HostColumn<K> {}

/// Where a scene column's rows are in the projection.
pub(crate) struct SceneColumn {
    pub column: ColumnId,
    pub key: &'static str,
    pub stride: u64,
    pub at: usize,
    warned: bool,
}

/// The members as the binding code takes them, in `passes` order.
pub(crate) fn member_nodes<'a>(
    member_slots: &[usize],
    node_ids: &'a [String],
    port_maps: &'a [PortMap],
) -> Vec<Node<'a>> {
    let members = member_slots.iter().zip(port_maps);
    members
        .map(|(&node, map)| Node {
            id: &node_ids[node],
            ports: &map.decls,
        })
        .collect()
}

impl RenderGraph {
    /// Binds a graph file's wiring instead of wiring by the columns the
    /// contracts name. `table.ports` is in the order passes were added;
    /// whatever it leaves unbound is wired by default.
    pub fn set_bindings(&mut self, table: Bindings) {
        assert!(!self.locked, "bindings are set before lock()");
        self.explicit = Some(table);
    }

    /// In a view graph: `contract`'s column is the requester's (a seed, or
    /// what a once-per-frame pass of the main view produced).
    pub fn from_requester<K>(&mut self, contract: Contract<K>) {
        assert!(!self.locked, "requester columns are set before lock()");
        self.requester_columns.push((contract.name, contract.ty));
    }

    /// The passes in build order as binding sees them: a node id and its
    /// ports. What a graph file is compiled against.
    pub fn nodes(&self) -> Vec<(String, Vec<PortDecl>)> {
        let mut seen: Vec<String> = Vec::new();
        self.build_order()
            .into_iter()
            .map(|place| {
                let pass = self.pass_at(place);
                let mut id = pass.name().to_string();
                let mut n = 1;
                while seen.contains(&id) {
                    n += 1;
                    id = format!("{}#{n}", pass.name());
                }
                seen.push(id.clone());
                (id, pass.ports().to_vec())
            })
            .collect()
    }

    /// What is wrong with the wiring; empty for a graph that may run.
    pub fn bind_errors(&self) -> &[BindError] {
        &self.bind_errors
    }

    pub fn validate_dependencies(&self) -> Result<(), String> {
        if self.bind_errors.is_empty() {
            return Ok(());
        }
        let list: Vec<String> = self
            .bind_errors
            .iter()
            .map(|e| format!("{}.{}: {}", e.node, e.port, describe(&e.kind)))
            .collect();
        Err(format!("RenderGraph wiring is wrong: {}", list.join("; ")))
    }

    /// The columns, for tools (memory maps, inspectors, captures).
    pub fn columns(&self) -> &[Column] {
        &self.table.columns
    }

    /// Passes turned off or reading blanks in the last frame, and why.
    pub fn stand_ins(&self) -> &[StandIn] {
        self.report.current()
    }

    /// Sizes a column whose layer count a renderer setting holds.
    pub fn set_layer_setting(&mut self, id: &'static str, layers: u32) {
        match self.layer_settings.iter_mut().find(|(k, _)| *k == id) {
            Some((_, n)) => *n = layers,
            None => self.layer_settings.push((id, layers)),
        }
        self.relock_textures();
    }

    /// The format of `scene_color` columns.
    pub fn set_scene_color_format(&mut self, format: wgpu::TextureFormat) {
        if self.scene_color_format != format {
            self.scene_color_format = format;
            self.relock_textures();
        }
    }

    fn relock_textures(&mut self) {
        if self.locked {
            self.locked = false;
            self.bind_columns();
            self.schedule();
            self.resize_pending = true;
        }
    }

    // ── Host access ─────────────────────────────────────────────────────

    /// The handle of `contract`'s column; `None` when no pass of this graph
    /// has a port of it. Resolve once per built graph, then use the handle.
    pub fn host<K>(&self, contract: Contract<K>) -> Option<HostColumn<K>> {
        self.table
            .columns
            .iter()
            .position(|c| c.name == contract.name && c.ty == contract.ty)
            .map(|column| HostColumn {
                column,
                _kind: PhantomData,
            })
    }

    pub fn set_value<T: Any + Send + Sync>(&mut self, h: HostColumn<Value<T>>, value: T) {
        store(&mut self.slots[h.column], value);
    }

    pub fn set_view(&mut self, h: HostColumn<Texture>, view: &wgpu::TextureView) {
        let slot = &mut self.slots[h.column];
        slot.view = Some(view.clone());
        slot.written = true;
    }

    pub fn set_texture(
        &mut self,
        h: HostColumn<Texture>,
        texture: &wgpu::Texture,
        view: &wgpu::TextureView,
    ) {
        self.set_view(h, view);
        self.slots[h.column].texture = Some(texture.clone());
    }

    /// Takes back what a host put in a column: its readers see no producer
    /// until it is set again (what a frame's ray tracing published is good
    /// for that frame only).
    pub fn clear_host<K>(&mut self, h: HostColumn<K>) {
        self.slots[h.column] = Slot::default();
    }

    /// The texture behind a column whose view is set elsewhere.
    pub(crate) fn slots_texture(&mut self, h: HostColumn<Texture>, texture: &wgpu::Texture) {
        self.slots[h.column].texture = Some(texture.clone());
    }

    pub fn set_buffer(&mut self, h: HostColumn<Buffer>, buffer: &wgpu::Buffer) {
        let slot = &mut self.slots[h.column];
        slot.buffer = Some(buffer.clone());
        slot.written = true;
    }

    /// A column's value: what a pass offered or published.
    pub fn value<T: Any + Send + Sync>(&self, h: HostColumn<Value<T>>) -> Option<Arc<T>> {
        let value: BoxedValue = self.slots[h.column].value.clone()?;
        Some(super::slots::downcast(
            value,
            &self.table.columns[h.column].name,
        ))
    }

    /// The offered handle under `contract`, in one call: what a host or a
    /// test holds to control or watch a pass.
    pub fn offered<T: Any + Send + Sync>(&self, contract: Contract<Value<T>>) -> Option<Arc<T>> {
        self.value(self.host(contract)?)
    }

    pub fn view_of(&self, h: HostColumn<Texture>) -> Option<&wgpu::TextureView> {
        self.slots[h.column].view.as_ref()
    }

    pub fn texture_of(&self, h: HostColumn<Texture>) -> Option<&wgpu::Texture> {
        self.slots[h.column].texture.as_ref()
    }

    pub fn buffer_of(&self, h: HostColumn<Buffer>) -> Option<&wgpu::Buffer> {
        self.slots[h.column].buffer.as_ref()
    }

    // ── Building the wiring ─────────────────────────────────────────────

    /// Builds the column table and the slots. Once per built graph; a change
    /// of the pass list builds them again, and host handles with them.
    pub(crate) fn bind_columns(&mut self) {
        let named = self.nodes();
        let nodes: Vec<Node<'_>> = named.iter().map(|(id, ports)| Node { id, ports }).collect();
        let mut table = match &self.explicit {
            Some(table) => table.clone(),
            None => Bindings::new(&nodes),
        };
        assert_eq!(
            table.ports.len(),
            nodes.len(),
            "explicit bindings are for another pass list"
        );
        for (name, ty) in &self.requester_columns {
            let column = table.column(name, *ty, Source::Requester);
            table.columns[column].source = Source::Requester;
        }
        let publisher_ports: Vec<Vec<PortDecl>> = self
            .frame_input_publishers
            .iter()
            .map(|p| p.ports().to_vec())
            .collect();
        let publisher_columns: Vec<Vec<ColumnId>> = publisher_ports
            .iter()
            .map(|ports| {
                ports
                    .iter()
                    .map(|p| {
                        // A file's table may already name the column (a consumer's
                        // binding made it); the publisher is still its source.
                        let column = table.column(p.column, p.ty.ty, Source::Publisher);
                        if table.columns[column].source == Source::Passes {
                            table.columns[column].source = Source::Publisher;
                        }
                        column
                    })
                    .collect()
            })
            .collect();
        // The frame's depth is the renderer's own unless a pass writes it
        // (then the graph allocates one), so a reader of a depth nothing
        // writes reads the renderer's, not a blank.
        let depth = host::DEPTH;
        let written = nodes.iter().flat_map(|n| n.ports).any(|p| {
            p.direction != Direction::Input && p.external.is_none() && p.column == depth.name
        });
        if !written {
            table.column(depth.name, depth.ty, Source::Host);
        }
        bind_defaults(&mut table, &nodes);
        self.bind_errors = check(&table, &nodes);
        for error in &self.bind_errors {
            log::error!(
                "[RenderGraph] {}.{}: {}",
                error.node,
                error.port,
                describe(&error.kind)
            );
        }

        self.views.clear();
        self.table = table;
        self.node_ids = named.iter().map(|(id, _)| id.clone()).collect();
        self.node_decls = named.into_iter().map(|(_, ports)| ports).collect();
        self.slots = vec![Slot::default(); self.table.columns.len()];
        self.publisher_maps = publisher_ports
            .into_iter()
            .zip(publisher_columns)
            .map(|(decls, columns)| PortMap {
                bound: columns
                    .into_iter()
                    .map(|column| {
                        Some(super::ports::Binding {
                            column,
                            previous: false,
                        })
                    })
                    .collect(),
                blanks: vec![Slot::default(); decls.len()],
                first_writer: vec![false; decls.len()],
                lists: Vec::new(),
                decls,
            })
            .collect();
        self.node_blanks = self
            .node_decls
            .iter()
            .map(|decls| decls.iter().map(|d| self.blank(d)).collect())
            .collect();
        self.allocated = self.graph_allocated();
        self.offered_columns = vec![false; self.table.columns.len()];
        for (decls, bound) in self.node_decls.iter().zip(&self.table.ports) {
            for (decl, binding) in decls.iter().zip(bound) {
                if let (true, Some(binding)) = (decl.offered, binding) {
                    self.offered_columns[binding.column] = true;
                }
            }
        }
        self.scene_columns = self
            .table
            .columns
            .iter()
            .enumerate()
            .filter_map(|(column, c)| match (c.source, c.ty) {
                (Source::Scene(key), ColumnType::Buffer(layout)) => Some(SceneColumn {
                    column,
                    key,
                    stride: layout.stride,
                    at: 0,
                    warned: false,
                }),
                _ => None,
            })
            .collect();
        // A requester's texture stands as a blank until a view run copies it,
        // so the lock-time attachment probe has a view to look at.
        for column in 0..self.table.columns.len() {
            let info = &self.table.columns[column];
            if info.source == Source::Requester && matches!(info.ty, ColumnType::Texture(_)) {
                let ColumnType::Texture(t) = info.ty else {
                    continue;
                };
                self.slots[column] = self.blank_texture(&t, Access::ColorAttachment);
            }
        }
        self.offer_values();
    }

    /// Passes publish their graph-lifetime handles.
    pub(crate) fn offer_values(&mut self) {
        let order = self.build_order();
        for (node, place) in order.into_iter().enumerate() {
            let map = self.node_map(node, &self.table);
            let pass: &dyn crate::RenderPass = match place {
                PassPlace::Member(i) => &*self.passes[i],
                PassPlace::Dormant(i) => &*self.dormant[i].1,
            };
            pass.offer(&mut PassIo {
                slots: &mut self.slots,
                map: &map,
            });
        }
    }

    /// `node`'s map over `table`'s bindings.
    fn node_map(&self, node: usize, table: &Bindings) -> PortMap {
        let decls = self.node_decls[node].clone();
        PortMap {
            bound: table.ports[node].clone(),
            lists: table
                .lists
                .range((node, 0)..(node + 1, 0))
                .map(|((_, port), entries)| (*port, entries.iter().map(|b| b.column).collect()))
                .collect(),
            blanks: self.node_blanks[node].clone(),
            first_writer: vec![false; decls.len()],
            decls,
        }
    }

    /// The members' maps and table, after the member set changed.
    pub(crate) fn build_port_maps(&mut self) {
        // What a dormant pass would have replaced, later members take as it
        // was before it.
        let mut table = self.table.clone();
        let runs: Vec<bool> = (0..self.node_decls.len())
            .map(|node| self.member_slots.contains(&node))
            .collect();
        let nodes: Vec<Node<'_>> = self
            .node_ids
            .iter()
            .zip(&self.node_decls)
            .map(|(id, ports)| Node { id, ports })
            .collect();
        apply_bypass(&mut table, &nodes, &runs);
        drop(nodes);
        self.port_maps = self
            .member_slots
            .iter()
            .map(|&node| self.node_map(node, &table))
            .collect();
        self.member_table = Bindings {
            columns: table.columns,
            ports: self
                .member_slots
                .iter()
                .map(|&node| table.ports[node].clone())
                .collect(),
            lists: table
                .lists
                .iter()
                .filter_map(|((node, port), entries)| {
                    let at = self.member_slots.iter().position(|n| n == node)?;
                    Some(((at, *port), entries.clone()))
                })
                .collect(),
            unwired: Default::default(),
        };
        self.forwarded = self
            .port_maps
            .iter()
            .flat_map(|map| map.decls.iter().zip(&map.bound))
            .filter(|(d, _)| d.forwards.is_some())
            .filter_map(|(_, b)| b.map(|b| b.column))
            .collect();
        // Forces the run set to be decided again.
        self.run_present = false;
    }

    // ── The frame ───────────────────────────────────────────────────────

    /// Fills the slots the passes do not: target, depth, scene rows,
    /// payloads and publisher values.
    pub(crate) fn begin_columns(
        &mut self,
        scene: &crate::SceneBufferProjection,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
    ) {
        for (column, slot) in self.slots.iter_mut().enumerate() {
            let info = &self.table.columns[column];
            let offered = self.offered_columns[column];
            match info.source {
                // Set by the host or the requester; it stays until replaced.
                Source::Host | Source::Requester => slot.demanded = false,
                _ => slot.begin_frame(offered),
            }
            if info.source == Source::Host && !self.allocated[column] {
                let view = match info.name.as_str() {
                    "target" => Some(target),
                    "depth" => Some(depth),
                    _ => None,
                };
                if let Some(view) = view {
                    // Passes that copy it need the texture.
                    slot.texture = Some(view.texture().clone());
                    slot.view = Some(view.clone());
                    slot.written = true;
                }
            }
        }
        // A forwarded output was its input's view last frame.
        for i in 0..self.forwarded.len() {
            self.home_slot(self.forwarded[i]);
        }
        for source in &mut self.scene_columns {
            let slot = &mut self.slots[source.column];
            let key = crate::BufferKey::of(source.key);
            let found = scene.get_at(key, &mut source.at);
            let usable = found.filter(|h| h.row_bytes == 0 || h.row_bytes == source.stride);
            if found.is_some() && usable.is_none() && !source.warned {
                source.warned = true;
                log::error!(
                    "[RenderGraph] scene buffer `{}` has {}-byte rows; its contract expects {}",
                    source.key,
                    found.map_or(0, |h| h.row_bytes),
                    source.stride
                );
            }
            slot.buffer = usable.map(|h| h.buffer.clone());
            slot.scene = usable.cloned();
            slot.flushed = usable.and_then(|_| scene.flushed_rows(key).cloned());
            slot.written = usable.is_some();
        }
        for (column, info) in self.table.columns.iter().enumerate() {
            if let Source::Payload(key) = info.source {
                let slot = &mut self.slots[column];
                slot.value = scene.payload_any(key);
                slot.written = slot.value.is_some();
            }
        }
        for (publisher, map) in self.frame_input_publishers.iter().zip(&self.publisher_maps) {
            publisher.publish(&mut PassIo {
                slots: &mut self.slots,
                map,
            });
        }
    }

    /// Which members run, from what is present this frame. Decided again only
    /// when presence or the member set changed.
    pub(crate) fn decide_run_set(&mut self) {
        let now = self
            .slots
            .iter()
            .zip(&self.table.columns)
            .map(|(slot, c)| slot.written && c.source != Source::Passes);
        if self.run_present && self.external.iter().copied().eq(now.clone()) {
            return;
        }
        self.external.clear();
        self.external.extend(now);
        let nodes = member_nodes(&self.member_slots, &self.node_ids, &self.port_maps);
        let member = self.wanted_members();
        self.run = run_set(&self.member_table, &nodes, &member, &self.external);
        let cleared = needs_clear(&self.member_table, &nodes, &self.run.active);
        // The first running writer of each column.
        let mut first: Vec<Option<usize>> = vec![None; self.table.columns.len()];
        for (pass, bound) in self.member_table.ports.iter().enumerate() {
            if !self.run.active[pass] {
                continue;
            }
            for (decl, binding) in nodes[pass].ports.iter().zip(bound) {
                if let Some(binding) = binding {
                    if decl.direction != Direction::Input {
                        first[binding.column].get_or_insert(pass);
                    }
                }
            }
        }
        for (pass, map) in self.port_maps.iter_mut().enumerate() {
            for (port, binding) in map.bound.iter().enumerate() {
                map.first_writer[port] = map.decls[port].direction != Direction::Input
                    && binding.is_some_and(|b| first[b.column] == Some(pass));
            }
        }
        self.clears = vec![Vec::new(); self.port_maps.len()];
        for column in cleared {
            if let Some(pass) = first[column] {
                self.clears[pass].push(column);
            }
        }
        let warnings: Vec<StandIn> = self
            .run
            .off
            .iter()
            .chain(&self.run.blank)
            .cloned()
            .collect();
        if let Some(changed) = self.report.update(warnings) {
            for w in changed {
                let off = self.run.off.contains(w);
                log::warn!(
                    "[RenderGraph] {}.{}: nothing produces `{}` ({}); {}",
                    w.node,
                    w.port,
                    w.column,
                    w.ty,
                    if off {
                        "the pass is off"
                    } else {
                        "it reads a blank"
                    }
                );
            }
        }
        self.run_present = true;
    }

    /// Clears the graph textures `pass` draws over before anything wrote
    /// them this frame.
    pub(crate) fn clear_columns(
        pool: &super::GraphTexturePool,
        columns: &[ColumnId],
        encoder: &mut wgpu::CommandEncoder,
    ) {
        for &column in columns {
            let Some(texture) = pool.column(column) else {
                continue;
            };
            if !texture
                .desc
                .usage
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
            {
                continue;
            }
            let attachment = !texture.desc.format.is_depth_stencil_format();
            let color = [attachment.then_some(wgpu::RenderPassColorAttachment {
                view: &texture.view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })];
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Clear unwritten column"),
                color_attachments: if attachment { &color } else { &[] },
                depth_stencil_attachment: (!attachment).then_some(
                    wgpu::RenderPassDepthStencilAttachment {
                        view: &texture.view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(crate::depth::CLEAR),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    },
                ),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
    }

    /// Marks what a pass that just recorded produced.
    pub(crate) fn mark_written(slots: &mut [Slot], map: &PortMap) {
        for (decl, binding) in map.decls.iter().zip(&map.bound) {
            if let Some(binding) = binding {
                if decl.direction != Direction::Input && !decl.owned {
                    slots[binding.column].written = true;
                }
            }
        }
    }

    // ── Blanks ──────────────────────────────────────────────────────────

    fn blank(&self, decl: &PortDecl) -> Slot {
        if decl.direction == Direction::Output {
            return Slot::default();
        }
        match decl.ty.ty {
            ColumnType::Texture(t) => self.blank_texture(&t, decl.ty.access),
            ColumnType::Buffer(layout) => Slot {
                buffer: Some(
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("Blank column"),
                        size: layout
                            .stride
                            .max(decl.blank_bytes)
                            .max(16)
                            .next_multiple_of(16),
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::UNIFORM
                            | wgpu::BufferUsages::VERTEX
                            | wgpu::BufferUsages::INDEX
                            | wgpu::BufferUsages::INDIRECT
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                ),
                ..Slot::default()
            },
            ColumnType::Value { .. } => Slot {
                value: decl.blank.map(|b| (b.0)()),
                ..Slot::default()
            },
        }
    }

    /// One zero texel of the type: reversed-Z depth reads "nothing there".
    fn blank_texture(&self, t: &TextureType, access: Access) -> Slot {
        let format = self
            .column_format(t.format)
            .unwrap_or(self.scene_color_format);
        let cube = matches!(
            t.dim,
            wgpu::TextureViewDimension::Cube | wgpu::TextureViewDimension::CubeArray
        );
        let layers = self.texture_layers(t) * if cube { 6 } else { 1 };
        let mut usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
        if matches!(
            access,
            Access::StorageRead | Access::StorageWrite | Access::StorageReadWrite
        ) {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        if access.is_attachment() {
            usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
        }
        let dimension = match t.dim {
            wgpu::TextureViewDimension::D1 => wgpu::TextureDimension::D1,
            wgpu::TextureViewDimension::D3 => wgpu::TextureDimension::D3,
            _ => wgpu::TextureDimension::D2,
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Blank column"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: t.samples,
            dimension,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(t.dim),
            ..Default::default()
        });
        Slot {
            texture: Some(texture),
            view: Some(view),
            ..Slot::default()
        }
    }
}

fn describe(kind: &BindErrorKind) -> String {
    match kind {
        BindErrorKind::Refused(why) => format!("the column does not fit the port ({why:?})"),
        BindErrorKind::NoWriter => "read before the only pass that writes it".into(),
        BindErrorKind::Conflict => "read and written through two ports".into(),
        BindErrorKind::Attachments => "attachments differ in size or sample count".into(),
    }
}
