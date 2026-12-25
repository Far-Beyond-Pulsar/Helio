use std::collections::HashMap;

use super::executor::format_bpp;

// ── Graph Texture Pool (owns and aliases inter-pass textures) ──────────────

/// Size reference for graph-allocated textures.
#[derive(Debug, Clone, Copy)]
pub enum ResSize {
    Internal,
    Output,
    Absolute(u32, u32),
}

/// Descriptor for creating a graph-managed texture.
#[derive(Debug, Clone)]
pub struct TextureDescriptor {
    pub name: String,
    pub format: wgpu::TextureFormat,
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
    pub mip_level_count: u32,
    pub sample_count: u32,
    pub usage: wgpu::TextureUsages,
    /// Same alias_group → same backing allocation (lifetime must not overlap).
    pub alias_group: Option<String>,
}

/// A texture allocation owned by the graph.
#[derive(Clone)]
pub struct GraphTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    /// Layer-zero 2D view for passes whose shader consumes a conventional
    /// `texture_2d` while XR render attachments use the two-layer `view`.
    pub view_2d: wgpu::TextureView,
    pub desc: TextureDescriptor,
    allocation_id: usize,
}

/// Pool of graph-owned textures with lifetime-based aliasing.
///
/// Non-overlapping textures in the same alias group share a single
/// `wgpu::Texture` allocation, dramatically reducing peak VRAM.
pub struct GraphTexturePool {
    textures: Vec<GraphTexture>,
    /// The previous schedule's textures while the graph is scheduled again
    /// (see [`retire`](Self::retire)): an allocation of the same resource on
    /// the same physical texture takes its texture and views back, so bind
    /// groups passes built over them stay valid.
    retired: Vec<GraphTexture>,
    columns: HashMap<usize, usize>,
    alias_refs: HashMap<String, u32>,
    physical_allocations: usize,
    xr_active: bool,
}

impl GraphTexturePool {
    pub fn new() -> Self {
        Self {
            textures: Vec::new(),
            retired: Vec::new(),
            columns: HashMap::new(),
            alias_refs: HashMap::new(),
            physical_allocations: 0,
            xr_active: false,
        }
    }

    pub fn set_xr_mode(&mut self, active: bool) {
        self.xr_active = active;
    }

    /// Allocate a texture. If `alias_group` matches a released compatible
    /// texture, reuses the existing underlying GPU allocation.
    pub fn allocate(
        &mut self,
        device: &wgpu::Device,
        column: usize,
        desc: TextureDescriptor,
    ) -> &GraphTexture {
        let array_layers = if self.xr_active {
            desc.depth_or_array_layers.max(1).max(2)
        } else {
            desc.depth_or_array_layers.max(1)
        };

        if let Some(group) = desc.alias_group.as_deref() {
            if self.alias_refs.get(group).copied().unwrap_or(0) == 0 {
                if let Some(source_index) = self.textures.iter().position(|candidate| {
                    candidate.desc.alias_group.as_deref() == Some(group)
                        && candidate.desc.format == desc.format
                        // A texture view cannot crop a larger base mip. Reusing
                        // it changes sampling dimensions and invalidates MRT/depth
                        // attachment sizes, even when byte capacity is sufficient.
                        && candidate.desc.width.max(1) == desc.width.max(1)
                        && candidate.desc.height.max(1) == desc.height.max(1)
                        && candidate.desc.depth_or_array_layers.max(if self.xr_active {
                            2
                        } else {
                            1
                        }) == array_layers
                        && candidate.desc.mip_level_count.max(1) == desc.mip_level_count.max(1)
                        && candidate.desc.sample_count == desc.sample_count.max(1)
                        && candidate.desc.usage.contains(desc.usage)
                }) {
                    let source_texture = self.textures[source_index].texture.clone();
                    if let Some(old) = self.take_retired(&desc, Some(&source_texture)) {
                        let idx = self.textures.len();
                        self.textures.push(GraphTexture {
                            desc: desc.clone(),
                            allocation_id: self.textures[source_index].allocation_id,
                            ..old
                        });
                        self.columns.insert(column, idx);
                        *self.alias_refs.entry(group.to_owned()).or_insert(0) += 1;
                        return &self.textures[idx];
                    }
                    let view = if self.xr_active {
                        source_texture.create_view(&wgpu::TextureViewDescriptor {
                            label: Some(&desc.name),
                            dimension: Some(wgpu::TextureViewDimension::D2Array),
                            array_layer_count: Some(2),
                            ..Default::default()
                        })
                    } else {
                        source_texture.create_view(&wgpu::TextureViewDescriptor {
                            label: Some(&desc.name),
                            ..Default::default()
                        })
                    };
                    let view_2d = source_texture.create_view(&wgpu::TextureViewDescriptor {
                        label: Some(&desc.name),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        array_layer_count: Some(1),
                        ..Default::default()
                    });
                    let idx = self.textures.len();
                    self.textures.push(GraphTexture {
                        texture: source_texture,
                        view,
                        view_2d,
                        desc: desc.clone(),
                        allocation_id: self.textures[source_index].allocation_id,
                    });
                    self.columns.insert(column, idx);
                    *self.alias_refs.entry(group.to_owned()).or_insert(0) += 1;
                    return &self.textures[idx];
                }
            }
        }

        if let Some(old) = self.take_retired(&desc, None) {
            let idx = self.textures.len();
            let allocation_id = self.physical_allocations;
            self.physical_allocations += 1;
            self.textures.push(GraphTexture {
                desc: desc.clone(),
                allocation_id,
                ..old
            });
            self.columns.insert(column, idx);
            if let Some(group) = &desc.alias_group {
                *self.alias_refs.entry(group.clone()).or_insert(0) += 1;
            }
            return &self.textures[idx];
        }

        // The graph's targets, whoever declared them (`crate::vram`).
        let _vram_owner = crate::vram::root_scope(crate::vram::GRAPH_TARGETS);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&desc.name),
            size: wgpu::Extent3d {
                width: desc.width.max(1),
                height: desc.height.max(1),
                depth_or_array_layers: array_layers,
            },
            mip_level_count: desc.mip_level_count.max(1),
            sample_count: desc.sample_count.max(1),
            dimension: wgpu::TextureDimension::D2,
            format: desc.format,
            usage: desc.usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = if self.xr_active {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(&desc.name),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                array_layer_count: Some(2),
                ..Default::default()
            })
        } else {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(&desc.name),
                ..Default::default()
            })
        };
        let view_2d = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(&desc.name),
            dimension: Some(wgpu::TextureViewDimension::D2),
            array_layer_count: Some(1),
            ..Default::default()
        });

        let idx = self.textures.len();
        let allocation_id = self.physical_allocations;
        self.physical_allocations += 1;
        self.textures.push(GraphTexture {
            texture,
            view,
            view_2d,
            desc: desc.clone(),
            allocation_id,
        });
        self.columns.insert(column, idx);

        if let Some(group) = &desc.alias_group {
            *self.alias_refs.entry(group.clone()).or_insert(0) += 1;
        }

        &self.textures[idx]
    }

    /// The textures of the pool (aliased ones once per resource).
    /// The texture allocated for a column.
    pub fn column(&self, column: usize) -> Option<&GraphTexture> {
        self.columns.get(&column).map(|&idx| &self.textures[idx])
    }

    pub(crate) fn textures(&self) -> Vec<wgpu::Texture> {
        self.textures
            .iter()
            .map(|entry| entry.texture.clone())
            .collect()
    }

    /// Number of logical graph resources currently mapped in the pool.
    pub fn resource_count(&self) -> usize {
        self.textures.len()
    }

    /// Number of physical `wgpu::Texture` objects created by this pool.
    /// Aliased logical resources share one physical allocation.
    pub fn physical_allocation_count(&self) -> usize {
        self.physical_allocations
    }

    /// Estimated bytes reserved by physical textures. Aliased logical views
    /// are counted once, using the largest descriptor that owns an allocation.
    pub fn physical_vram_bytes(&self) -> u64 {
        let mut by_allocation = HashMap::<usize, u64>::new();
        for texture in &self.textures {
            let bytes = texture.desc.width.max(1) as u64
                * texture.desc.height.max(1) as u64
                * texture.desc.depth_or_array_layers.max(1) as u64
                * texture.desc.sample_count.max(1) as u64
                * format_bpp(texture.desc.format) as u64
                / 8;
            by_allocation
                .entry(texture.allocation_id)
                .and_modify(|current| *current = (*current).max(bytes))
                .or_insert(bytes);
        }
        by_allocation.values().sum()
    }

    /// Returns the physical allocation identity for a logical resource.
    /// Intended for diagnostics and aliasing contract tests.
    pub fn allocation_id(&self, column: usize) -> Option<usize> {
        self.columns
            .get(&column)
            .map(|&idx| self.textures[idx].allocation_id)
    }

    /// Release a texture in an alias group, decrementing its ref count.
    pub fn release(&mut self, column: usize) {
        if let Some(&idx) = self.columns.get(&column) {
            if let Some(ref group) = self.textures[idx].desc.alias_group {
                if let Some(count) = self.alias_refs.get_mut(group.as_str()) {
                    *count = count.saturating_sub(1);
                }
            }
        }
    }

    pub fn clear(&mut self) {
        self.textures.clear();
        self.columns.clear();
        self.alias_refs.clear();
        self.physical_allocations = 0;
    }

    /// Empties the pool but keeps its textures for the allocations that
    /// follow, until [`drop_retired`](Self::drop_retired): a resource
    /// allocated again with the same descriptor (on the same physical
    /// texture, when it aliases) gets its old texture and views back.
    pub fn retire(&mut self) {
        if self.retired.is_empty() {
            self.retired = std::mem::take(&mut self.textures);
        }
        self.clear();
    }

    /// Frees the retired textures no allocation took back.
    pub fn drop_retired(&mut self) {
        self.retired.clear();
    }

    /// A retired texture for `desc`: same name and shape, on `physical` when
    /// the allocation aliases it, otherwise on a physical texture no current
    /// resource uses. Views are cloned; the retired entry stays for later
    /// rounds of the same schedule.
    fn take_retired(
        &self,
        desc: &TextureDescriptor,
        physical: Option<&wgpu::Texture>,
    ) -> Option<GraphTexture> {
        self.retired
            .iter()
            .find(|old| {
                old.desc.name == desc.name
                    && old.desc.format == desc.format
                    && old.desc.width == desc.width
                    && old.desc.height == desc.height
                    && old.desc.depth_or_array_layers == desc.depth_or_array_layers
                    && old.desc.mip_level_count == desc.mip_level_count
                    && old.desc.sample_count == desc.sample_count
                    && old.desc.usage == desc.usage
                    && match physical {
                        Some(physical) => old.texture == *physical,
                        None => !self.textures.iter().any(|t| t.texture == old.texture),
                    }
            })
            .cloned()
    }

    /// Each resource's view, to tell after a new schedule which ones changed.
    pub(crate) fn views(&self) -> Vec<(usize, wgpu::TextureView)> {
        self.columns
            .iter()
            .map(|(&column, &index)| (column, self.textures[index].view.clone()))
            .collect()
    }
}
