//! Which columns the graph allocates, for how long each is live, and which
//! may share a texture. All by column index.

use std::collections::BTreeMap;

use super::execution::RenderGraph;
use super::ports::{
    Access, ColumnId, ColumnType, Direction, Extent, Format, Layers, PortDecl, Source, TextureType,
};
use super::resource::TextureDescriptor;
use super::transient_pool::TransientKey;

#[derive(Clone, Debug)]
pub(crate) struct ResourceLifetime {
    pub(crate) name: String,
    pub(crate) first_write_pass: usize,
    pub(crate) last_read_pass: usize,
    pub(crate) format: wgpu::TextureFormat,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth_or_array_layers: u32,
    pub(crate) mip_level_count: u32,
    pub(crate) usage: wgpu::TextureUsages,
    /// Read as last frame's value: never shares a texture.
    pub(crate) retained: bool,
    pub(crate) alias_group: Option<String>,
    pub(crate) chain_local: bool,
}

/// What the scheduled passes do with one column, in schedule order.
#[derive(Clone, Copy, Default)]
struct Use {
    first_write: Option<usize>,
    last: usize,
    retained: bool,
}

/// One scheduled pass's uses: `(column, port)`.
pub(crate) fn pass_uses<'a>(
    decls: &'a [PortDecl],
    bound: &'a [Option<super::ports::Binding>],
    lists: &'a [(usize, Vec<ColumnId>)],
) -> impl Iterator<Item = (ColumnId, &'a PortDecl, bool)> + 'a {
    decls
        .iter()
        .zip(bound)
        .filter_map(|(decl, b)| b.map(|b| (b.column, decl, b.previous)))
        .chain(lists.iter().flat_map(move |(port, columns)| {
            columns.iter().map(move |&c| (c, &decls[*port], false))
        }))
}

fn usage_of(access: Access) -> wgpu::TextureUsages {
    match access {
        Access::Sampled => wgpu::TextureUsages::TEXTURE_BINDING,
        Access::StorageRead | Access::StorageWrite | Access::StorageReadWrite => {
            wgpu::TextureUsages::STORAGE_BINDING
        }
        Access::ColorAttachment | Access::DepthAttachment => wgpu::TextureUsages::RENDER_ATTACHMENT,
        Access::CopySrc => wgpu::TextureUsages::COPY_SRC,
        Access::CopyDst => wgpu::TextureUsages::COPY_DST,
        Access::Uniform | Access::Cpu => wgpu::TextureUsages::empty(),
    }
}

impl RenderGraph {
    /// The pixel format of a texture column, `None` for the target's.
    pub(crate) fn column_format(&self, format: Format) -> Option<wgpu::TextureFormat> {
        match format {
            Format::Exact(format) => Some(format),
            Format::SceneColor => Some(self.scene_color_format),
            Format::Target => None,
        }
    }

    pub(crate) fn texture_size(&self, t: &TextureType) -> Option<(u32, u32)> {
        let divided = |w: u32, h: u32, d: u32| ((w / d.max(1)).max(1), (h / d.max(1)).max(1));
        match t.extent {
            Extent::Internal(d) => Some(divided(self.internal_w, self.internal_h, d)),
            Extent::Output(d) => Some(divided(self.output_w, self.output_h, d)),
            Extent::Absolute(w, h) => Some((w.max(1), h.max(1))),
            Extent::Owned(_) => None,
        }
    }

    pub(crate) fn texture_layers(&self, t: &TextureType) -> u32 {
        match t.layers {
            Layers::Fixed(n) => n.max(1),
            Layers::Setting(id) => self
                .layer_settings
                .iter()
                .find(|(key, _)| *key == id)
                .map_or(1, |(_, n)| (*n).max(1)),
        }
    }

    /// Columns the graph allocates a texture for: some pass writes it through
    /// a port whose resource is the graph's (not published by the pass, not
    /// the renderer's). The frame's depth is the renderer's when a pass takes
    /// it from the host, whoever draws into it.
    pub(crate) fn graph_allocated(&self) -> Vec<bool> {
        let mut allocated = vec![false; self.table.columns.len()];
        for (decls, bound) in self.node_decls.iter().zip(&self.table.ports) {
            for (decl, binding) in decls.iter().zip(bound) {
                let Some(binding) = binding else { continue };
                if decl.direction != Direction::Input
                    && !decl.owned
                    && decl.external.is_none()
                    && self.table.columns[binding.column].source != Source::Requester
                    && !{
                        let column = &self.table.columns[binding.column];
                        column.source == Source::Host
                            && column.name == crate::graph::binding::host::DEPTH.name
                    }
                {
                    allocated[binding.column] = true;
                }
            }
        }
        allocated
    }

    /// Lifetimes of the graph's textures over the scheduled passes, and the
    /// last reader of every column (for transient buffer leases).
    pub(crate) fn build_resource_lifetimes(&mut self) {
        let allocated = self.graph_allocated();
        let mut uses = vec![Use::default(); self.table.columns.len()];
        let mut usage = vec![wgpu::TextureUsages::empty(); self.table.columns.len()];
        for (pass, map) in self.port_maps.iter().enumerate() {
            for (column, decl, previous) in pass_uses(&map.decls, &map.bound, &map.lists) {
                let entry = &mut uses[column];
                entry.last = entry.last.max(pass);
                entry.retained |= previous;
                usage[column] |= usage_of(decl.ty.access);
                if decl.direction != Direction::Input && entry.first_write.is_none() {
                    entry.first_write = Some(pass);
                }
            }
        }
        // A forwarded output is its input's view: the input lives as long.
        let mut moved = true;
        while moved {
            moved = false;
            for map in &self.port_maps {
                for (decl, binding) in map.decls.iter().zip(&map.bound) {
                    let (Some(from), Some(out)) = (decl.forwards, binding) else {
                        continue;
                    };
                    let Some(input) = map.bound[from as usize] else {
                        continue;
                    };
                    let through = uses[out.column];
                    let entry = &mut uses[input.column];
                    let last = entry.last.max(through.last);
                    let retained = entry.retained || through.retained;
                    if (last, retained) != (entry.last, entry.retained) {
                        entry.last = last;
                        entry.retained = retained;
                        moved = true;
                    }
                }
            }
        }

        self.transient_buffers.set_last_uses(
            uses.iter()
                .enumerate()
                .map(|(column, u)| {
                    let last = if u.retained { usize::MAX } else { u.last };
                    (TransientKey::Column(column), last)
                })
                .collect(),
        );

        let mut resources = BTreeMap::new();
        for (column, info) in self.table.columns.iter().enumerate() {
            let (Some(first), true, ColumnType::Texture(t)) =
                (uses[column].first_write, allocated[column], &info.ty)
            else {
                continue;
            };
            let (Some(format), Some((width, height))) =
                (self.column_format(t.format), self.texture_size(t))
            else {
                continue;
            };
            assert!(
                matches!(
                    t.dim,
                    wgpu::TextureViewDimension::D2 | wgpu::TextureViewDimension::D2Array
                ),
                "column `{}`: the graph allocates 2D textures; a pass publishes others",
                info.name
            );
            let mut usage = usage[column] | wgpu::TextureUsages::TEXTURE_BINDING;
            // A column drawn over starts cleared when nothing wrote it, and
            // a clear is a render pass.
            let renderable = format
                .guaranteed_format_features(self.device.features())
                .allowed_usages
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT);
            if renderable {
                usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
            }
            // A mip chain's first level is seeded by a copy (a depth pyramid).
            if t.mips != 1 {
                usage |= wgpu::TextureUsages::COPY_DST;
            }
            resources.insert(
                column,
                ResourceLifetime {
                    name: info.name.clone(),
                    first_write_pass: first,
                    last_read_pass: uses[column].last,
                    format,
                    width,
                    height,
                    depth_or_array_layers: self.texture_layers(t),
                    mip_level_count: t
                        .mips
                        .clamp(1, u32::BITS - width.max(height).leading_zeros()),
                    usage,
                    retained: uses[column].retained,
                    alias_group: None,
                    chain_local: false,
                },
            );
        }
        self.resources = resources;
    }

    /// Assign alias groups so chain-local and non-chain-local resources never
    /// share a physical allocation.  Runs after `chain_local` is computed on
    /// every `ResourceLifetime`, before the final `allocate_textures()` call.
    pub(crate) fn assign_chain_aware_alias_groups(&mut self) {
        let mut order: Vec<ColumnId> = self.resources.keys().copied().collect();
        order.sort_by_key(|c| self.resources[c].first_write_pass);

        // Each group's shape is its first member's; `ends` is its last reader.
        let mut groups: Vec<(ResourceLifetime, usize)> = Vec::new();
        for column in order {
            let resource = self.resources[&column].clone();
            if resource.retained {
                continue;
            }
            let found = groups.iter().position(|(shape, ends)| {
                shape.chain_local == resource.chain_local
                    && shape.format == resource.format
                    && shape.width == resource.width
                    && shape.height == resource.height
                    && shape.depth_or_array_layers == resource.depth_or_array_layers
                    && shape.mip_level_count == resource.mip_level_count
                    && shape.usage.contains(resource.usage)
                    && *ends < resource.first_write_pass
            });
            let index = found.unwrap_or_else(|| {
                groups.push((resource.clone(), resource.last_read_pass));
                groups.len() - 1
            });
            groups[index].1 = resource.last_read_pass;
            let kind = if resource.chain_local {
                "chain"
            } else {
                "frame"
            };
            self.resources
                .get_mut(&column)
                .expect("collected from the map")
                .alias_group = Some(format!("{kind}_alias_{index}"));
        }
    }

    /// Allocates the textures and puts each in its column's slot, where it
    /// stays until the next allocation.
    pub(crate) fn allocate_textures(&mut self) {
        let mut order: Vec<ColumnId> = self.resources.keys().copied().collect();
        order.sort_by_key(|c| self.resources[c].first_write_pass);
        let mut active: Vec<ColumnId> = Vec::new();
        for column in order {
            let lifetime = &self.resources[&column];
            active.retain(|&other| {
                if self.resources[&other].last_read_pass < lifetime.first_write_pass {
                    self.pool.release(other);
                    false
                } else {
                    true
                }
            });
            self.pool.allocate(
                &self.device,
                column,
                TextureDescriptor {
                    name: lifetime.name.clone(),
                    format: lifetime.format,
                    width: lifetime.width,
                    height: lifetime.height,
                    depth_or_array_layers: lifetime.depth_or_array_layers,
                    mip_level_count: lifetime.mip_level_count,
                    sample_count: 1,
                    usage: lifetime.usage,
                    alias_group: lifetime.alias_group.clone(),
                },
            );
            active.push(column);
        }
        for column in 0..self.table.columns.len() {
            self.home_slot(column);
        }
    }

    /// Puts the column's graph texture (back) in its slot.
    pub(crate) fn home_slot(&mut self, column: ColumnId) {
        let Some(texture) = self.pool.column(column) else {
            return;
        };
        let slot = &mut self.slots[column];
        slot.texture = Some(texture.texture.clone());
        slot.view = Some(texture.view.clone());
        slot.view_2d = Some(texture.view_2d.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// A few pseudo-random numbers, the same on every run.
    struct Dice(u32);

    impl Dice {
        fn roll(&mut self, sides: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 % sides
        }
    }

    fn lifetime(name: usize, first: usize, last: usize, dice: &mut Dice) -> ResourceLifetime {
        ResourceLifetime {
            name: format!("column {name}"),
            first_write_pass: first,
            last_read_pass: last,
            format: wgpu::TextureFormat::Rgba8Unorm,
            // Two sizes and two uses: some may share and some never.
            width: 8 << dice.roll(2),
            height: 8,
            depth_or_array_layers: 1,
            mip_level_count: 1,
            usage: if dice.roll(3) == 0 {
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING
            } else {
                wgpu::TextureUsages::TEXTURE_BINDING
            },
            retained: dice.roll(8) == 0,
            alias_group: None,
            chain_local: dice.roll(4) == 0,
        }
    }

    /// Two columns that one pass may both touch are never one texture, and
    /// neither is one that keeps its value for the next frame and any other;
    /// those whose uses are apart do share.
    #[test]
    fn columns_in_use_at_the_same_time_never_share_a_texture() {
        let (device, queue) = wgpu::Device::noop(&Default::default());
        let mut dice = Dice(0x9e37_79b9);
        let mut shared = 0;
        for schedule in 0..200 {
            let mut graph = RenderGraph::new(&Arc::new(device.clone()), &queue);
            let resources: BTreeMap<ColumnId, ResourceLifetime> = (0..12)
                .map(|column| {
                    let first = dice.roll(10) as usize;
                    let last = first + dice.roll(5) as usize;
                    (column, lifetime(column, first, last, &mut dice))
                })
                .collect();
            graph.resources = resources;
            graph.assign_chain_aware_alias_groups();
            graph.allocate_textures();
            for (a, one) in &graph.resources {
                for (b, other) in graph.resources.range(a + 1..) {
                    if graph.pool.allocation_id(*a) != graph.pool.allocation_id(*b) {
                        continue;
                    }
                    shared += 1;
                    assert!(
                        one.last_read_pass < other.first_write_pass
                            || other.last_read_pass < one.first_write_pass,
                        "schedule {schedule}: {one:?} and {other:?} are one texture"
                    );
                    assert!(
                        !one.retained && !other.retained,
                        "schedule {schedule}: {one:?} and {other:?}: one is read next frame"
                    );
                }
            }
        }
        assert!(shared > 0, "nothing ever shared a texture");
    }
}
