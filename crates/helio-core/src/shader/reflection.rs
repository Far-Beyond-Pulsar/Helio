//! Runtime WGSL reflection used by opt-in automated pass construction.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingKind {
    UniformBuffer,
    StorageBuffer,
    SampledTexture,
    DepthTexture,
    StorageTexture,
    Sampler,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReflectedLayout {
    UniformBuffer,
    StorageBuffer {
        read_only: bool,
    },
    Sampler {
        comparison: bool,
    },
    SampledTexture {
        dimension: naga::ImageDimension,
        arrayed: bool,
        multisampled: bool,
        kind: naga::ScalarKind,
    },
    DepthTexture {
        dimension: naga::ImageDimension,
        arrayed: bool,
        multisampled: bool,
    },
    StorageTexture {
        dimension: naga::ImageDimension,
        arrayed: bool,
        format: naga::StorageFormat,
        access: naga::StorageAccess,
    },
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReflectedBinding {
    pub name: String,
    pub group: u32,
    pub binding: u32,
    pub kind: BindingKind,
    pub layout: ReflectedLayout,
}

impl ReflectedLayout {
    /// Converts reflected WGSL resource metadata into a wgpu layout entry.
    /// Visibility is intentionally supplied by the caller because a global
    /// can be referenced from more than one entry point and naga's global
    /// declaration alone does not encode the host's desired visibility mask.
    pub fn to_layout_entry(
        self,
        binding: u32,
        visibility: wgpu::ShaderStages,
    ) -> Option<wgpu::BindGroupLayoutEntry> {
        use wgpu::{
            BindGroupLayoutEntry, BindingType, BufferBindingType, SamplerBindingType,
            StorageTextureAccess, TextureSampleType, TextureViewDimension,
        };
        let view_dimension =
            |dimension: naga::ImageDimension, arrayed: bool| match (dimension, arrayed) {
                (naga::ImageDimension::D1, false) => Some(TextureViewDimension::D1),
                (naga::ImageDimension::D1, true) => None,
                (naga::ImageDimension::D2, false) => Some(TextureViewDimension::D2),
                (naga::ImageDimension::D2, true) => Some(TextureViewDimension::D2Array),
                (naga::ImageDimension::D3, _) => Some(TextureViewDimension::D3),
                (naga::ImageDimension::Cube, false) => Some(TextureViewDimension::Cube),
                (naga::ImageDimension::Cube, true) => Some(TextureViewDimension::CubeArray),
            };
        let storage_format = |format: naga::StorageFormat| match format {
            naga::StorageFormat::R8Unorm => Some(wgpu::TextureFormat::R8Unorm),
            naga::StorageFormat::R8Snorm => Some(wgpu::TextureFormat::R8Snorm),
            naga::StorageFormat::R8Uint => Some(wgpu::TextureFormat::R8Uint),
            naga::StorageFormat::R8Sint => Some(wgpu::TextureFormat::R8Sint),
            naga::StorageFormat::R16Uint => Some(wgpu::TextureFormat::R16Uint),
            naga::StorageFormat::R16Sint => Some(wgpu::TextureFormat::R16Sint),
            naga::StorageFormat::R16Float => Some(wgpu::TextureFormat::R16Float),
            naga::StorageFormat::Rg8Unorm => Some(wgpu::TextureFormat::Rg8Unorm),
            naga::StorageFormat::Rg8Snorm => Some(wgpu::TextureFormat::Rg8Snorm),
            naga::StorageFormat::Rg8Uint => Some(wgpu::TextureFormat::Rg8Uint),
            naga::StorageFormat::Rg8Sint => Some(wgpu::TextureFormat::Rg8Sint),
            naga::StorageFormat::R32Uint => Some(wgpu::TextureFormat::R32Uint),
            naga::StorageFormat::R32Sint => Some(wgpu::TextureFormat::R32Sint),
            naga::StorageFormat::R32Float => Some(wgpu::TextureFormat::R32Float),
            naga::StorageFormat::Rg16Uint => Some(wgpu::TextureFormat::Rg16Uint),
            naga::StorageFormat::Rg16Sint => Some(wgpu::TextureFormat::Rg16Sint),
            naga::StorageFormat::Rg16Float => Some(wgpu::TextureFormat::Rg16Float),
            naga::StorageFormat::Rgba8Unorm => Some(wgpu::TextureFormat::Rgba8Unorm),
            naga::StorageFormat::Rgba8Snorm => Some(wgpu::TextureFormat::Rgba8Snorm),
            naga::StorageFormat::Rgba8Uint => Some(wgpu::TextureFormat::Rgba8Uint),
            naga::StorageFormat::Rgba8Sint => Some(wgpu::TextureFormat::Rgba8Sint),
            naga::StorageFormat::Bgra8Unorm => Some(wgpu::TextureFormat::Bgra8Unorm),
            naga::StorageFormat::Rg32Uint => Some(wgpu::TextureFormat::Rg32Uint),
            naga::StorageFormat::Rg32Sint => Some(wgpu::TextureFormat::Rg32Sint),
            naga::StorageFormat::Rg32Float => Some(wgpu::TextureFormat::Rg32Float),
            naga::StorageFormat::Rgba16Uint => Some(wgpu::TextureFormat::Rgba16Uint),
            naga::StorageFormat::Rgba16Sint => Some(wgpu::TextureFormat::Rgba16Sint),
            naga::StorageFormat::Rgba16Float => Some(wgpu::TextureFormat::Rgba16Float),
            naga::StorageFormat::Rgba32Uint => Some(wgpu::TextureFormat::Rgba32Uint),
            naga::StorageFormat::Rgba32Sint => Some(wgpu::TextureFormat::Rgba32Sint),
            naga::StorageFormat::Rgba32Float => Some(wgpu::TextureFormat::Rgba32Float),
            // Do not manufacture a compatible-looking layout for a format
            // that WebGPU cannot represent. The caller turns this into the
            // typed UnsupportedBinding error.
            _ => return None,
        };
        let entry = match self {
            Self::UniformBuffer => BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            Self::StorageBuffer { read_only } => BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            Self::Sampler { comparison } => BindingType::Sampler(if comparison {
                SamplerBindingType::Comparison
            } else {
                SamplerBindingType::Filtering
            }),
            Self::SampledTexture {
                dimension,
                arrayed,
                multisampled,
                kind,
            } => BindingType::Texture {
                sample_type: match kind {
                    naga::ScalarKind::Sint => TextureSampleType::Sint,
                    naga::ScalarKind::Uint => TextureSampleType::Uint,
                    _ => TextureSampleType::Float { filterable: true },
                },
                view_dimension: view_dimension(dimension, arrayed)?,
                multisampled,
            },
            Self::DepthTexture {
                dimension,
                arrayed,
                multisampled,
            } => BindingType::Texture {
                sample_type: TextureSampleType::Depth,
                view_dimension: view_dimension(dimension, arrayed)?,
                multisampled,
            },
            Self::StorageTexture {
                dimension,
                arrayed,
                format,
                access,
            } => BindingType::StorageTexture {
                access: if access.contains(naga::StorageAccess::STORE)
                    && access.contains(naga::StorageAccess::LOAD)
                {
                    StorageTextureAccess::ReadWrite
                } else if access.contains(naga::StorageAccess::STORE) {
                    StorageTextureAccess::WriteOnly
                } else {
                    StorageTextureAccess::ReadOnly
                },
                format: storage_format(format)?,
                view_dimension: view_dimension(dimension, arrayed)?,
            },
            Self::Other => return None,
        };
        Some(BindGroupLayoutEntry {
            binding,
            visibility,
            ty: entry,
            count: None,
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ReflectionError {
    #[error("WGSL parse failed: {0}")]
    Parse(String),
    #[error("WGSL validation failed: {0}")]
    Validation(String),
    #[error("reflected binding '{0}' has no published resource")]
    MissingResource(String),
    #[error("reflected binding '{0}' uses an unsupported resource type")]
    UnsupportedBinding(String),
}

/// Builds bind-group entries by matching reflected shader globals to the
/// generic per-frame binding projection.
pub fn populate_bind_group_entries<'a>(
    bindings: &[ReflectedBinding],
    group: u32,
    overrides: &crate::graph::BindingOverrideBuilder,
    resources: &crate::ResourceRegistry<'a>,
) -> Result<Vec<wgpu::BindGroupEntry<'a>>, ReflectionError> {
    collect_bind_group_entries(bindings, group, overrides, resources)
}

fn collect_bind_group_entries<'a, C: FromIterator<wgpu::BindGroupEntry<'a>>>(
    bindings: &[ReflectedBinding],
    group: u32,
    overrides: &crate::graph::BindingOverrideBuilder,
    resources: &crate::ResourceRegistry<'a>,
) -> Result<C, ReflectionError> {
    bindings
        .iter()
        .filter(|binding| binding.group == group)
        .map(|binding| {
            if binding.layout == ReflectedLayout::Other
                || binding
                    .layout
                    .to_layout_entry(binding.binding, wgpu::ShaderStages::all())
                    .is_none()
            {
                return Err(ReflectionError::UnsupportedBinding(binding.name.clone()));
            }
            let resource_name = overrides.resolve(&binding.name);
            let resource = resources
                .binding(resource_name.as_ref())
                .ok_or_else(|| ReflectionError::MissingResource(resource_name.into_owned()))?;
            Ok(wgpu::BindGroupEntry {
                binding: binding.binding,
                resource,
            })
        })
        .collect()
}

/// A reflected shader declaration used by the executor's opt-in generic path.
/// The source is kept by the pass (normally an `include_str!`), while the
/// executor owns the derived layouts and per-frame bind groups.
#[derive(Debug, Clone, Copy)]
pub struct ReflectedShader<'a> {
    pub source: &'a str,
    pub visibility: wgpu::ShaderStages,
}

/// Executor-owned reflection products for one opt-in pass. Bind-group layouts
/// and the pipeline layout are created once when the graph is locked and stay
/// alive for every bind group and pipeline that uses them.
pub struct ReflectedPipeline {
    pub bindings: Vec<ReflectedBinding>,
    pub layouts: Vec<wgpu::BindGroupLayout>,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub directives: crate::shader::PipelineDirectives,
    pub overrides: crate::graph::BindingOverrideBuilder,
}

impl ReflectedPipeline {
    pub fn primitive_state(&self) -> wgpu::PrimitiveState {
        self.directives.primitive_state()
    }

    pub fn blend_state(&self) -> Option<wgpu::BlendState> {
        self.directives.blend_state()
    }

    pub fn depth_stencil_state(
        &self,
        format: wgpu::TextureFormat,
    ) -> Option<wgpu::DepthStencilState> {
        self.directives.depth_stencil_state(format)
    }
}

pub fn create_reflected_pipeline(
    device: &wgpu::Device,
    label: &str,
    shader: ReflectedShader<'_>,
) -> Result<ReflectedPipeline, ReflectionError> {
    let source = crate::shader::resolve(shader.source);
    let bindings = reflect(&source)?;
    let directives = crate::shader::parse_directives(&source)
        .map_err(|error| ReflectionError::Parse(error.to_string()))?;
    let layouts = create_bind_group_layouts(device, label, &bindings, shader.visibility);
    let layout_refs: Vec<&wgpu::BindGroupLayout> = layouts.iter().collect();
    let pipeline_layout = create_pipeline_layout(device, label, &layout_refs);
    Ok(ReflectedPipeline {
        bindings,
        layouts,
        pipeline_layout,
        directives,
        overrides: crate::graph::BindingOverrideBuilder::new(),
    })
}

/// Creates bind groups using layouts prepared at graph-lock time.
pub fn create_reflected_bind_groups_with_layouts<'a>(
    label: &str,
    bindings: &[ReflectedBinding],
    layouts: &[wgpu::BindGroupLayout],
    overrides: &crate::graph::BindingOverrideBuilder,
    resources: &crate::ResourceRegistry<'a>,
    device: &wgpu::Device,
) -> Result<Vec<wgpu::BindGroup>, ReflectionError> {
    layouts
        .iter()
        .enumerate()
        .map(|(group, layout)| {
            let entries =
                populate_bind_group_entries(bindings, group as u32, overrides, resources)?;
            Ok(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{label} Group {group}")),
                layout,
                entries: &entries,
            }))
        })
        .collect()
}

/// What one bind-group entry binds, by resource identity: equal keys mean
/// an existing bind group binds exactly the same resources.
#[derive(Clone, PartialEq, Eq)]
enum BindingIdentity {
    Buffer(wgpu::Buffer, wgpu::BufferAddress, Option<wgpu::BufferSize>),
    Buffers(Vec<(wgpu::Buffer, wgpu::BufferAddress, Option<wgpu::BufferSize>)>),
    Sampler(wgpu::Sampler),
    Samplers(Vec<wgpu::Sampler>),
    TextureView(wgpu::TextureView),
    TextureViews(Vec<wgpu::TextureView>),
    AccelerationStructure(wgpu::Tlas),
    AccelerationStructures(Vec<wgpu::Tlas>),
}

/// `None` for a resource kind without a known identity; such a group is
/// rebuilt every time, as all of them used to be.
fn binding_identity(entry: &wgpu::BindGroupEntry<'_>) -> Option<(u32, BindingIdentity)> {
    let buffer = |b: &wgpu::BufferBinding<'_>| (b.buffer.clone(), b.offset, b.size);
    let identity = match &entry.resource {
        wgpu::BindingResource::Buffer(binding) => {
            let (buffer, offset, size) = buffer(binding);
            BindingIdentity::Buffer(buffer, offset, size)
        }
        wgpu::BindingResource::BufferArray(bindings) => {
            BindingIdentity::Buffers(bindings.iter().map(buffer).collect())
        }
        wgpu::BindingResource::Sampler(sampler) => BindingIdentity::Sampler((*sampler).clone()),
        wgpu::BindingResource::SamplerArray(samplers) => {
            BindingIdentity::Samplers(samplers.iter().map(|s| (*s).clone()).collect())
        }
        wgpu::BindingResource::TextureView(view) => BindingIdentity::TextureView((*view).clone()),
        wgpu::BindingResource::TextureViewArray(views) => {
            BindingIdentity::TextureViews(views.iter().map(|v| (*v).clone()).collect())
        }
        wgpu::BindingResource::AccelerationStructure(tlas) => {
            BindingIdentity::AccelerationStructure((*tlas).clone())
        }
        wgpu::BindingResource::AccelerationStructureArray(tlases) => {
            BindingIdentity::AccelerationStructures(tlases.iter().map(|t| (*t).clone()).collect())
        }
        _ => return None,
    };
    Some((entry.binding, identity))
}

/// Compare borrowed entries to the retained key. Building another owned key
/// on a hit used to allocate a vector (and every resource array) per draw.
fn binding_key_matches(
    key: &[(u32, BindingIdentity)],
    entries: &[wgpu::BindGroupEntry<'_>],
) -> bool {
    key.len() == entries.len()
        && key.iter().zip(entries).all(|((binding, identity), entry)| {
            *binding == entry.binding
                && match (identity, &entry.resource) {
                    (
                        BindingIdentity::Buffer(buffer, offset, size),
                        wgpu::BindingResource::Buffer(actual),
                    ) => {
                        buffer == actual.buffer && *offset == actual.offset && *size == actual.size
                    }
                    (
                        BindingIdentity::Buffers(buffers),
                        wgpu::BindingResource::BufferArray(actual),
                    ) => {
                        buffers.len() == actual.len()
                            && buffers.iter().zip(*actual).all(
                                |((buffer, offset, size), actual)| {
                                    buffer == actual.buffer
                                        && *offset == actual.offset
                                        && *size == actual.size
                                },
                            )
                    }
                    (BindingIdentity::Sampler(cached), wgpu::BindingResource::Sampler(actual)) => {
                        cached == *actual
                    }
                    (
                        BindingIdentity::Samplers(cached),
                        wgpu::BindingResource::SamplerArray(actual),
                    ) => cached.iter().eq(actual.iter().copied()),
                    (
                        BindingIdentity::TextureView(cached),
                        wgpu::BindingResource::TextureView(actual),
                    ) => cached == *actual,
                    (
                        BindingIdentity::TextureViews(cached),
                        wgpu::BindingResource::TextureViewArray(actual),
                    ) => cached.iter().eq(actual.iter().copied()),
                    (
                        BindingIdentity::AccelerationStructure(cached),
                        wgpu::BindingResource::AccelerationStructure(actual),
                    ) => cached == *actual,
                    (
                        BindingIdentity::AccelerationStructures(cached),
                        wgpu::BindingResource::AccelerationStructureArray(actual),
                    ) => cached.iter().eq(actual.iter().copied()),
                    _ => false,
                }
        })
}

/// A bind group kept across frames by a pass, rebuilt only when its layout
/// or a resource it binds changes. Resources compare by identity, so a
/// buffer SceneDB reallocated, or a view recreated on resize, is a change
/// even when it sits at the same address as the old one.
///
/// ```ignore
/// let group = self.lighting_group.get_or_create(&ctx.device, &wgpu::BindGroupDescriptor { .. });
/// pass.set_bind_group(0, group, &[]);
/// ```
#[derive(Default)]
pub struct CachedBindGroup {
    cached: Option<(
        wgpu::BindGroupLayout,
        Option<Vec<(u32, BindingIdentity)>>,
        wgpu::BindGroup,
    )>,
}

impl CachedBindGroup {
    pub fn new() -> Self {
        Self::default()
    }

    /// The group `desc` describes: last call's, if it had the same layout
    /// and bound the same resources, otherwise a new one. A group binding a
    /// resource kind without an identity (an external texture) is never
    /// reused.
    pub fn get_or_create(
        &mut self,
        device: &wgpu::Device,
        desc: &wgpu::BindGroupDescriptor<'_>,
    ) -> &wgpu::BindGroup {
        let reusable = matches!(
            &self.cached,
            Some((layout, Some(cached), _)) if layout == desc.layout && binding_key_matches(cached, desc.entries)
        );
        if !reusable {
            let key: Option<Vec<_>> = desc.entries.iter().map(binding_identity).collect();
            let group = device.create_bind_group(desc);
            self.cached = Some((desc.layout.clone(), key, group));
        }
        &self.cached.as_ref().expect("filled above").2
    }

    /// The group from the last [`Self::get_or_create`], if any.
    pub fn get(&self) -> Option<&wgpu::BindGroup> {
        self.cached.as_ref().map(|(_, _, group)| group)
    }

    /// Drop the group, so the next call rebuilds it.
    pub fn clear(&mut self) {
        self.cached = None;
    }
}

/// A reflected bind group kept across frames, with what it was built from.
pub struct CachedReflectedGroup {
    layout: wgpu::BindGroupLayout,
    key: Vec<(u32, BindingIdentity)>,
    group: wgpu::BindGroup,
}

/// [`create_reflected_bind_groups_with_layouts`], reusing each group from
/// `cache` while its layout and bound resources are unchanged (Helio#307).
///
/// Resolving the entries each frame is a few registry lookups; creating a
/// bind group is wgpu-side validation and a descriptor allocation, and the
/// graph used to do that for every reflected group of every pass on every
/// frame. `cache` holds one slot per group and is resized to fit.
pub fn reuse_or_create_reflected_bind_groups<'a>(
    label: &str,
    bindings: &[ReflectedBinding],
    layouts: &[wgpu::BindGroupLayout],
    overrides: &crate::graph::BindingOverrideBuilder,
    resources: &crate::ResourceRegistry<'a>,
    device: &wgpu::Device,
    cache: &mut Vec<Option<CachedReflectedGroup>>,
) -> Result<Vec<wgpu::BindGroup>, ReflectionError> {
    let mut groups = Vec::new();
    reuse_or_create_reflected_bind_groups_into(
        label,
        bindings,
        layouts,
        overrides,
        resources,
        device,
        cache,
        &mut groups,
    )?;
    Ok(groups)
}

pub(crate) fn reuse_or_create_reflected_bind_groups_into<'a>(
    label: &str,
    bindings: &[ReflectedBinding],
    layouts: &[wgpu::BindGroupLayout],
    overrides: &crate::graph::BindingOverrideBuilder,
    resources: &crate::ResourceRegistry<'a>,
    device: &wgpu::Device,
    cache: &mut Vec<Option<CachedReflectedGroup>>,
    groups: &mut Vec<wgpu::BindGroup>,
) -> Result<(), ReflectionError> {
    groups.clear();
    cache.truncate(layouts.len());
    cache.resize_with(layouts.len(), || None);
    for (group, layout) in layouts.iter().enumerate() {
        let entries: smallvec::SmallVec<[wgpu::BindGroupEntry<'a>; 16]> =
            collect_bind_group_entries(bindings, group as u32, overrides, resources)?;
        if let Some(cached) = cache[group].as_ref() {
            if cached.layout == *layout && binding_key_matches(&cached.key, &entries) {
                groups.push(cached.group.clone());
                continue;
            }
        }
        let key: Option<Vec<_>> = entries.iter().map(binding_identity).collect();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label} Group {group}")),
            layout,
            entries: &entries,
        });
        cache[group] = key.map(|key| CachedReflectedGroup {
            layout: layout.clone(),
            key,
            group: bind_group.clone(),
        });
        groups.push(bind_group);
    }
    Ok(())
}

/// Creates all bind groups for a reflected shader from the generic resource
/// projection. Layouts and groups are returned together so callers can keep
/// the layouts alive for pipelines and reuse the groups until their resource
/// generation changes.
pub fn create_reflected_bind_groups<'a>(
    device: &wgpu::Device,
    label: &str,
    bindings: &[ReflectedBinding],
    overrides: &crate::graph::BindingOverrideBuilder,
    resources: &crate::ResourceRegistry<'a>,
    visibility: wgpu::ShaderStages,
) -> Result<(Vec<wgpu::BindGroupLayout>, Vec<wgpu::BindGroup>), ReflectionError> {
    let layouts = create_bind_group_layouts(device, label, bindings, visibility);
    let groups = layouts
        .iter()
        .enumerate()
        .map(|(group, layout)| {
            let entries =
                populate_bind_group_entries(bindings, group as u32, overrides, resources)?;
            Ok(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{label} Group {group}")),
                layout,
                entries: &entries,
            }))
        })
        .collect::<Result<Vec<_>, ReflectionError>>()?;
    Ok((layouts, groups))
}

/// Reflects resource globals from a WGSL module after Helio include expansion.
/// Binding names are retained for the default name-matching contract; callers
/// can apply `BindingOverrideBuilder` for exceptional mappings.
pub fn reflect(source: &str) -> Result<Vec<ReflectedBinding>, ReflectionError> {
    let (module, _) = parse_and_validate(source)?;
    let mut bindings: Vec<ReflectedBinding> = module
        .global_variables
        .iter()
        .filter_map(|(_, global)| describe(&module, global))
        .collect();
    bindings.sort_by_key(|binding| (binding.group, binding.binding));
    Ok(bindings)
}

/// The resource globals entry point `entry` of a WGSL module (after Helio
/// include expansion) uses, directly or through the functions it calls, as
/// [`reflect`] describes them: what the pipeline layout of a pipeline made
/// for that entry point must hold (wgpu takes a layout that holds more). A
/// kernel whose layout is written by hand checks it against this in its
/// shader test, so a binding the kernel reads that its layout does not list
/// fails there and not first at a graph's pipeline build.
pub fn reflect_entry(source: &str, entry: &str) -> Result<Vec<ReflectedBinding>, ReflectionError> {
    let (module, info) = parse_and_validate(source)?;
    let index = module
        .entry_points
        .iter()
        .position(|point| point.name == entry)
        .ok_or_else(|| ReflectionError::Validation(format!("no entry point `{entry}`")))?;
    let uses = info.get_entry_point(index);
    let mut bindings: Vec<ReflectedBinding> = module
        .global_variables
        .iter()
        .filter(|(handle, _)| !uses[*handle].is_empty())
        .filter_map(|(_, global)| describe(&module, global))
        .collect();
    bindings.sort_by_key(|binding| (binding.group, binding.binding));
    Ok(bindings)
}

/// Verifies that every `@group(g) @binding(b)` resource statically used by
/// `entry` in `source` is present in `groups` with a compatible `wgpu::BindingType`
/// (matching uniform vs storage + `read_only`, sampler comparison mode, texture
/// view dimension & sample type, and storage texture format/access).
///
/// Passes with hand-written `BindGroupLayoutEntry` descriptors call this in unit
/// tests so WGSL binding edits cannot silently drift from Rust layouts.
pub fn verify_entry_layout(
    source: &str,
    entry: &str,
    groups: &[(u32, &[wgpu::BindGroupLayoutEntry])],
) -> Result<(), String> {
    let used = reflect_entry(source, entry).map_err(|e| format!("{entry}: {e}"))?;
    for binding in &used {
        let Some((_, entries)) = groups.iter().find(|(g, _)| *g == binding.group) else {
            return Err(format!(
                "{entry}: uses @group({}) @binding({}) `{}` ({:?}) but group {} is missing from layout",
                binding.group, binding.binding, binding.name, binding.layout, binding.group
            ));
        };
        let Some(actual) = entries.iter().find(|e| e.binding == binding.binding) else {
            return Err(format!(
                "{entry}: uses @group({}) @binding({}) `{}` ({:?}) but binding {} is missing from group {}",
                binding.group, binding.binding, binding.name, binding.layout, binding.binding, binding.group
            ));
        };
        if !layout_matches(binding.layout, actual.ty) {
            return Err(format!(
                "{entry}: @group({}) @binding({}) `{}` expects {:?}, but layout has {:?}",
                binding.group, binding.binding, binding.name, binding.layout, actual.ty
            ));
        }
    }
    Ok(())
}

fn layout_matches(expected: ReflectedLayout, actual: wgpu::BindingType) -> bool {
    use wgpu::{
        BindingType, BufferBindingType, SamplerBindingType, StorageTextureAccess,
        TextureSampleType, TextureViewDimension,
    };
    let dim_matches = |d: naga::ImageDimension, arrayed: bool, view: TextureViewDimension| {
        matches!(
            (d, arrayed, view),
            (naga::ImageDimension::D1, false, TextureViewDimension::D1)
                | (naga::ImageDimension::D2, false, TextureViewDimension::D2)
                | (
                    naga::ImageDimension::D2,
                    true,
                    TextureViewDimension::D2Array
                )
                | (naga::ImageDimension::D3, _, TextureViewDimension::D3)
                | (
                    naga::ImageDimension::Cube,
                    false,
                    TextureViewDimension::Cube
                )
                | (
                    naga::ImageDimension::Cube,
                    true,
                    TextureViewDimension::CubeArray
                )
        )
    };
    match (expected, actual) {
        (
            ReflectedLayout::UniformBuffer,
            BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                ..
            },
        ) => true,
        (
            ReflectedLayout::StorageBuffer { read_only: exp_ro },
            BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: act_ro },
                ..
            },
        ) => exp_ro == act_ro,
        (
            ReflectedLayout::Sampler { comparison: true },
            BindingType::Sampler(SamplerBindingType::Comparison),
        ) => true,
        (
            ReflectedLayout::Sampler { comparison: false },
            BindingType::Sampler(SamplerBindingType::Filtering | SamplerBindingType::NonFiltering),
        ) => true,
        (
            ReflectedLayout::SampledTexture {
                dimension,
                arrayed,
                multisampled,
                kind,
            },
            BindingType::Texture {
                sample_type,
                view_dimension,
                multisampled: act_ms,
            },
        ) => {
            dim_matches(dimension, arrayed, view_dimension)
                && multisampled == act_ms
                && match (kind, sample_type) {
                    (naga::ScalarKind::Sint, TextureSampleType::Sint) => true,
                    (naga::ScalarKind::Uint, TextureSampleType::Uint) => true,
                    (
                        naga::ScalarKind::Float,
                        TextureSampleType::Float { .. } | TextureSampleType::Depth,
                    ) => true,
                    _ => false,
                }
        }
        (
            ReflectedLayout::DepthTexture {
                dimension,
                arrayed,
                multisampled,
            },
            BindingType::Texture {
                sample_type: TextureSampleType::Depth,
                view_dimension,
                multisampled: act_ms,
            },
        ) => dim_matches(dimension, arrayed, view_dimension) && multisampled == act_ms,
        (
            ReflectedLayout::StorageTexture {
                dimension,
                arrayed,
                access,
                ..
            },
            BindingType::StorageTexture {
                access: act_access,
                view_dimension,
                ..
            },
        ) => {
            dim_matches(dimension, arrayed, view_dimension)
                && match act_access {
                    StorageTextureAccess::ReadWrite => {
                        access.contains(naga::StorageAccess::LOAD)
                            && access.contains(naga::StorageAccess::STORE)
                    }
                    StorageTextureAccess::ReadOnly => {
                        access.contains(naga::StorageAccess::LOAD)
                            && !access.contains(naga::StorageAccess::STORE)
                    }
                    StorageTextureAccess::WriteOnly => {
                        access.contains(naga::StorageAccess::STORE)
                            && !access.contains(naga::StorageAccess::LOAD)
                    }
                    _ => false,
                }
        }
        (ReflectedLayout::Other, BindingType::AccelerationStructure { .. }) => true,
        (ReflectedLayout::Other, _) => true,
        _ => false,
    }
}

fn parse_and_validate(
    source: &str,
) -> Result<(naga::Module, naga::valid::ModuleInfo), ReflectionError> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|error| ReflectionError::Parse(error.emit_to_string(source)))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| ReflectionError::Validation(format!("{error:?}")))?;
    Ok((module, info))
}

/// A resource global as a binding (`None`: not a resource).
fn describe(module: &naga::Module, global: &naga::GlobalVariable) -> Option<ReflectedBinding> {
    let resource = global.binding.as_ref()?;
    let (kind, layout) = match global.space {
        naga::AddressSpace::Uniform => (BindingKind::UniformBuffer, ReflectedLayout::UniformBuffer),
        naga::AddressSpace::Storage { access } => (
            BindingKind::StorageBuffer,
            ReflectedLayout::StorageBuffer {
                read_only: !access.contains(naga::StorageAccess::STORE),
            },
        ),
        naga::AddressSpace::Handle => match &module.types[global.ty].inner {
            naga::TypeInner::Sampler { comparison } => (
                BindingKind::Sampler,
                ReflectedLayout::Sampler {
                    comparison: *comparison,
                },
            ),
            naga::TypeInner::Image { class, .. } => match class {
                naga::ImageClass::Storage { format, access } => {
                    if let naga::TypeInner::Image { dim, arrayed, .. } =
                        &module.types[global.ty].inner
                    {
                        (
                            BindingKind::StorageTexture,
                            ReflectedLayout::StorageTexture {
                                dimension: *dim,
                                arrayed: *arrayed,
                                format: *format,
                                access: *access,
                            },
                        )
                    } else {
                        unreachable!()
                    }
                }
                naga::ImageClass::Sampled { kind, multi } => {
                    if let naga::TypeInner::Image { dim, arrayed, .. } =
                        &module.types[global.ty].inner
                    {
                        (
                            BindingKind::SampledTexture,
                            ReflectedLayout::SampledTexture {
                                dimension: *dim,
                                arrayed: *arrayed,
                                multisampled: *multi,
                                kind: *kind,
                            },
                        )
                    } else {
                        unreachable!()
                    }
                }
                naga::ImageClass::Depth { multi } => {
                    if let naga::TypeInner::Image { dim, arrayed, .. } =
                        &module.types[global.ty].inner
                    {
                        (
                            BindingKind::DepthTexture,
                            ReflectedLayout::DepthTexture {
                                dimension: *dim,
                                arrayed: *arrayed,
                                multisampled: *multi,
                            },
                        )
                    } else {
                        unreachable!()
                    }
                }
                naga::ImageClass::External => (BindingKind::SampledTexture, ReflectedLayout::Other),
            },
            _ => (BindingKind::Other, ReflectedLayout::Other),
        },
        _ => (BindingKind::Other, ReflectedLayout::Other),
    };
    Some(ReflectedBinding {
        name: global
            .name
            .clone()
            .unwrap_or_else(|| format!("group{}_binding{}", resource.group, resource.binding)),
        group: resource.group,
        binding: resource.binding,
        kind,
        layout,
    })
}

/// Builds deterministic bind-group layout entries for one reflected group.
/// Unsupported resource classes are omitted instead of silently receiving an
/// incompatible layout; callers can then report the shader variable name.
pub fn layout_entries(
    bindings: &[ReflectedBinding],
    group: u32,
    visibility: wgpu::ShaderStages,
) -> Vec<wgpu::BindGroupLayoutEntry> {
    bindings
        .iter()
        .filter(|binding| binding.group == group)
        .filter_map(|binding| binding.layout.to_layout_entry(binding.binding, visibility))
        .collect()
}

/// Creates one bind-group layout for every reflected group, preserving group
/// numbering by inserting an empty layout for groups with no supported
/// resources. This is the executor-facing half of runtime reflection: shader
/// authors do not need to duplicate the binding layout in Rust just to keep a
/// generated WGSL variant valid.
pub fn create_bind_group_layouts(
    device: &wgpu::Device,
    label: &str,
    bindings: &[ReflectedBinding],
    visibility: wgpu::ShaderStages,
) -> Vec<wgpu::BindGroupLayout> {
    let group_count = bindings
        .iter()
        .map(|binding| binding.group)
        .max()
        .map_or(0, |group| group + 1);
    (0..group_count)
        .map(|group| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(&format!("{label} Group {group}")),
                entries: &layout_entries(bindings, group, visibility),
            })
        })
        .collect()
}

/// Creates a pipeline layout from layouts synthesized by
/// [`create_bind_group_layouts`]. The caller owns the returned layouts and must
/// keep them alive for the lifetime of pipelines created from this layout.
pub fn create_pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    layouts: &[&wgpu::BindGroupLayout],
) -> wgpu::PipelineLayout {
    let layouts: Vec<Option<&wgpu::BindGroupLayout>> = layouts.iter().copied().map(Some).collect();
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &layouts,
        immediate_size: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::BindingOverrideBuilder;
    #[test]
    fn reflects_named_resources_in_binding_order() {
        let bindings = reflect(r#"
            @group(1) @binding(2) var tex: texture_2d<f32>;
            @group(0) @binding(0) var<uniform> globals: vec4<f32>;
            @group(1) @binding(0) var samp: sampler;
            @fragment fn main() -> @location(0) vec4<f32> { return textureSample(tex, samp, vec2(0.0)); }
        "#).unwrap();
        assert_eq!(bindings[0].name, "globals");
        assert_eq!(bindings[1].name, "samp");
        assert_eq!(bindings[2].name, "tex");
        assert_eq!(bindings[2].kind, BindingKind::SampledTexture);
        assert!(bindings[0]
            .layout
            .to_layout_entry(0, wgpu::ShaderStages::FRAGMENT)
            .is_some());
        assert_eq!(
            layout_entries(&bindings, 0, wgpu::ShaderStages::VERTEX).len(),
            1
        );
        assert!(bindings[2]
            .layout
            .to_layout_entry(2, wgpu::ShaderStages::FRAGMENT)
            .is_some());
    }

    /// An entry point's bindings are the globals it reaches, through the
    /// functions it calls too, and no other's.
    #[test]
    fn an_entry_point_reflects_the_bindings_it_uses() {
        let source = r#"
            @group(0) @binding(0) var<uniform> params: vec4<u32>;
            @group(0) @binding(1) var<storage, read> input: array<u32>;
            @group(0) @binding(2) var<storage, read_write> output: array<u32>;
            @group(0) @binding(3) var<storage, read> other: array<u32>;
            fn read_input(i: u32) -> u32 { return input[i]; }
            @compute @workgroup_size(1) fn first(@builtin(global_invocation_id) id: vec3<u32>) {
                output[id.x] = read_input(id.x) + params.x;
            }
            @compute @workgroup_size(1) fn second(@builtin(global_invocation_id) id: vec3<u32>) {
                output[id.x] = other[id.x];
            }
        "#;
        let used = |entry: &str| -> Vec<(u32, ReflectedLayout)> {
            reflect_entry(source, entry)
                .unwrap()
                .into_iter()
                .map(|b| (b.binding, b.layout))
                .collect()
        };
        let read = ReflectedLayout::StorageBuffer { read_only: true };
        let write = ReflectedLayout::StorageBuffer { read_only: false };
        assert_eq!(
            used("first"),
            vec![(0, ReflectedLayout::UniformBuffer), (1, read), (2, write)]
        );
        assert_eq!(used("second"), vec![(2, write), (3, read)]);
        assert!(reflect_entry(source, "third").is_err());
    }

    #[test]
    fn reflected_entries_report_missing_resources() {
        let bindings = reflect(
            r#"
            @group(0) @binding(0) var t_color: texture_2d<f32>;
            @fragment fn main() -> @location(0) vec4<f32> {
                return textureLoad(t_color, vec2<i32>(0), 0);
            }
        "#,
        )
        .unwrap();
        let resources = crate::ResourceRegistry::empty();
        let result =
            populate_bind_group_entries(&bindings, 0, &BindingOverrideBuilder::new(), &resources);
        assert!(matches!(result, Err(ReflectionError::MissingResource(name)) if name == "color"));
    }

    #[test]
    fn unsupported_reflected_bindings_are_typed_errors() {
        let bindings = [ReflectedBinding {
            name: "external".into(),
            group: 0,
            binding: 0,
            kind: BindingKind::Other,
            layout: ReflectedLayout::Other,
        }];
        let result = populate_bind_group_entries(
            &bindings,
            0,
            &BindingOverrideBuilder::new(),
            &crate::ResourceRegistry::empty(),
        );
        assert!(
            matches!(result, Err(ReflectionError::UnsupportedBinding(name)) if name == "external")
        );
    }

    #[test]
    fn bindless_array_shape_remains_an_explicit_unsupported_binding() {
        let bindings = [ReflectedBinding {
            name: "textures".into(),
            group: 0,
            binding: 0,
            kind: BindingKind::Other,
            layout: ReflectedLayout::Other,
        }];
        let result = populate_bind_group_entries(
            &bindings,
            0,
            &BindingOverrideBuilder::new(),
            &crate::ResourceRegistry::empty(),
        );
        assert!(
            matches!(result, Err(ReflectionError::UnsupportedBinding(name)) if name == "textures")
        );
    }

    #[test]
    fn directive_state_is_available_as_pipeline_state() {
        let directives = crate::shader::parse_directives(
            "//!blend alpha\n//!depth less_equal no_write\n//!cull none\n//!topology line",
        )
        .unwrap();
        assert_eq!(
            directives.primitive_state().topology,
            wgpu::PrimitiveTopology::LineList
        );
        assert_eq!(directives.primitive_state().cull_mode, None);
        assert!(directives.blend_state().is_some());
        let depth = directives
            .depth_stencil_state(wgpu::TextureFormat::Depth32Float)
            .unwrap();
        assert_eq!(depth.depth_write_enabled, Some(false));
        assert_eq!(depth.depth_compare, Some(wgpu::CompareFunction::LessEqual));
    }
}
