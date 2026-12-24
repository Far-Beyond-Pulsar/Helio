use crate::graph::ResourceBuilder;

use super::execution::RenderGraph;
use super::scheduling::PrePassAction;

pub(crate) struct ResourceLifetime {
    pub(crate) first_write_pass: usize,
    #[allow(dead_code)]
    pub(crate) last_read_pass: usize,
    pub(crate) format: wgpu::TextureFormat,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth_or_array_layers: u32,
    pub(crate) mip_level_count: u32,
    pub(crate) extra_usage: wgpu::TextureUsages,
    pub(crate) alias_group: Option<String>,
    pub(crate) chain_local: bool,
}

impl RenderGraph {
    /// Asks every member, in frame order, what it reads, writes and allocates,
    /// first telling it what the members before it write
    /// ([`RenderPass::on_schedule`](crate::RenderPass::on_schedule)).
    pub(crate) fn collect_declarations(&mut self) {
        self.resources.clear();
        self.resource_groups.clear();
        let mut builders: Vec<ResourceBuilder> = (0..self.passes.len())
            .map(|_| ResourceBuilder::new())
            .collect();
        let mut written = std::collections::HashSet::<&'static str>::new();
        for (i, pass) in self.passes.iter_mut().enumerate() {
            pass.on_schedule(&|name| written.contains(name));
            written.extend(pass.writes());
            pass.declare_resources(&mut builders[i]);
            for &name in pass.reads() {
                builders[i].read(name);
            }
        }
        let writes = self.passes.iter().map(|pass| pass.writes());
        self.transient_buffers
            .set_last_uses(last_uses(&builders, writes));
        self.build_resource_lifetimes(&builders);
    }

    pub(crate) fn build_resource_lifetimes(&mut self, builders: &[ResourceBuilder]) {
        // Record `write_group` membership in declaration order — a plain
        // `Vec` built by walking `builders` (deterministic), not the
        // `self.resources` hash map (iteration order is unspecified) — so
        // `allocate_textures()` can later combine each group's writes into
        // one `PrePassAction::Group` with members in the order the pass
        // declared them, for any arity, without pattern-matching names.
        self.resource_groups.clear();
        for (i, builder) in builders.iter().enumerate() {
            for d in builder.declarations() {
                if d.access != crate::graph::ResourceAccess::Write {
                    continue;
                }
                let Some(group) = d.group else { continue };
                match self
                    .resource_groups
                    .iter_mut()
                    .find(|(pi, g, _)| *pi == i && *g == group)
                {
                    Some((_, _, members)) => members.push(d.name),
                    None => self.resource_groups.push((i, group, vec![d.name])),
                }
            }
        }

        #[derive(Clone)]
        struct DeclWrite {
            name: String,
            format: Option<wgpu::TextureFormat>,
            size: crate::graph::ResourceSize,
            pass_index: usize,
            layers: u32,
            extra_usage: wgpu::TextureUsages,
        }
        let mut writes: Vec<DeclWrite> = Vec::new();

        for (i, builder) in builders.iter().enumerate() {
            for d in builder.declarations() {
                // `write_buffer` declarations (format: None) track a pass's
                // buffer/typed-value output for scheduling only -- the pass
                // publishes it itself via `frame.write(...)`. They must not
                // reach the pool: allocating a phantom pool texture for them
                // used to make `allocate_textures()` fire an automatic
                // `PrePassAction::Route` that (once the route also populated
                // the typed slot) collided with the pass's own, differently-
                // typed publish under the same resource name.
                if d.format.is_none() {
                    continue;
                }
                if matches!(d.access, crate::graph::ResourceAccess::Write) {
                    let fmt = d.format.map(|f| f.to_wgpu());
                    writes.push(DeclWrite {
                        name: d.name.to_string(),
                        format: fmt,
                        size: d.size.unwrap_or(crate::graph::ResourceSize::MatchSurface),
                        pass_index: i,
                        layers: d.layers,
                        extra_usage: d.extra_usage,
                    });
                }
            }
        }

        for w in &writes {
            let mut last_read = w.pass_index;
            // A pass can publish a pooled view under a logical name (water's
            // output becomes pre_aa; a quiet pass publishes its input as its
            // output). Reusing that allocation before the logical consumers
            // finish creates read/write aliasing on GPU. Any pass may declare
            // such a publication, and they chain (one quiet pass's
            // output is the next one's input), so follow them to every name the view can have.
            let names = published_names(&w.name, builders);
            for (j, builder) in builders.iter().enumerate() {
                for d in builder.declarations() {
                    // Reading a `write_group` name (e.g. the G-buffer group) reads
                    // every member texture of that group.
                    let reads_group = self.resource_groups.iter().any(|(_, group, members)| {
                        *group == d.name && members.iter().any(|m| *m == w.name)
                    });
                    if d.access == crate::graph::ResourceAccess::Read
                        && (reads_group || names.iter().any(|name| *name == d.name))
                        && j > last_read
                    {
                        last_read = j;
                    }
                }
            }

            let (width, height) = match w.size {
                crate::graph::ResourceSize::MatchSurface => (self.internal_w, self.internal_h),
                crate::graph::ResourceSize::Output => (self.output_w, self.output_h),
                crate::graph::ResourceSize::Absolute { width, height } => (width, height),
                crate::graph::ResourceSize::Scaled { divisor } => (
                    self.output_w / divisor.max(1),
                    self.output_h / divisor.max(1),
                ),
                crate::graph::ResourceSize::ScaledInternal { divisor } => (
                    (self.internal_w / divisor.max(1)).max(1),
                    (self.internal_h / divisor.max(1)).max(1),
                ),
            };
            let fmt = w.format.unwrap_or(wgpu::TextureFormat::Rgba16Float);

            let mip_level_count = if fmt == wgpu::TextureFormat::R32Float {
                let max_dim = width.max(height);
                (u32::BITS - max_dim.leading_zeros()).max(1).min(12)
            } else {
                1
            };

            self.resources
                .entry(w.name.clone())
                .or_insert(ResourceLifetime {
                    first_write_pass: w.pass_index,
                    last_read_pass: last_read,
                    format: fmt,
                    width,
                    height,
                    depth_or_array_layers: w.layers.max(1),
                    mip_level_count,
                    extra_usage: w.extra_usage,
                    alias_group: None,
                    chain_local: false,
                });
        }
    }

    /// Assign alias groups so chain-local and non-chain-local resources never
    /// share a physical allocation.  Runs after `chain_local` is computed on
    /// every `ResourceLifetime`, before the final `allocate_textures()` call.
    pub(crate) fn assign_chain_aware_alias_groups(&mut self) {
        #[derive(Clone)]
        struct AliasGroup {
            name: String,
            chain_local: bool,
            format: wgpu::TextureFormat,
            width: u32,
            height: u32,
            depth_or_array_layers: u32,
            mip_level_count: u32,
            extra_usage: wgpu::TextureUsages,
            last_read_pass: usize,
        }

        let mut names: Vec<String> = self.resources.keys().cloned().collect();
        names.sort();
        names.sort_by_key(|name| self.resources[name].first_write_pass);

        let mut groups = Vec::<AliasGroup>::new();
        for (resource_index, name) in names.iter().enumerate() {
            let resource = &self.resources[name];
            let compatible = |group: &AliasGroup| {
                group.chain_local == resource.chain_local
                    && group.format == resource.format
                    && group.width == resource.width
                    && group.height == resource.height
                    && group.depth_or_array_layers == resource.depth_or_array_layers
                    && group.mip_level_count == resource.mip_level_count
                    && group.extra_usage.contains(resource.extra_usage)
                    && group.last_read_pass < resource.first_write_pass
            };

            let group_index = groups.iter().position(compatible).unwrap_or_else(|| {
                let name = if resource.chain_local {
                    format!("chain_alias_{resource_index}")
                } else {
                    format!("frame_alias_{}", groups.len())
                };
                groups.push(AliasGroup {
                    name,
                    chain_local: resource.chain_local,
                    format: resource.format,
                    width: resource.width,
                    height: resource.height,
                    depth_or_array_layers: resource.depth_or_array_layers,
                    mip_level_count: resource.mip_level_count,
                    extra_usage: resource.extra_usage,
                    last_read_pass: resource.last_read_pass,
                });
                groups.len() - 1
            });

            let group = &mut groups[group_index];
            group.last_read_pass = resource.last_read_pass;
            self.resources
                .get_mut(name)
                .expect("resource was collected from the map")
                .alias_group = Some(group.name.clone());
        }
    }

    pub(crate) fn allocate_textures(&mut self) {
        use crate::graph::resource::TextureDescriptor;

        self.pre_pass_actions.clear();
        if self.resources.is_empty() {
            return;
        }

        let mut allocation_order: Vec<&String> = self.resources.keys().collect();
        allocation_order.sort_by_key(|name| self.resources[*name].first_write_pass);
        let mut active: Vec<&str> = Vec::new();
        for name in allocation_order {
            let rl = &self.resources[name];
            active.retain(|active_name| {
                let active_rl = &self.resources[*active_name];
                if active_rl.last_read_pass < rl.first_write_pass {
                    self.pool.release(active_name);
                    false
                } else {
                    true
                }
            });
            let usage = if rl.format == wgpu::TextureFormat::R32Float {
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING
            } else {
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
            } | rl.extra_usage;
            // An imported resource is the executor's (an inline view draws
            // into its requester's G-buffer): its texture here is a 1x1
            // stand-in of its format, for what probes the passes at lock; each
            // frame the graph keeps the view it was handed (`execute`).
            let imported = self.is_imported(name);
            let tex_desc = TextureDescriptor {
                name: name.clone(),
                format: rl.format,
                width: if imported { 1 } else { rl.width },
                height: if imported { 1 } else { rl.height },
                depth_or_array_layers: rl.depth_or_array_layers,
                mip_level_count: 1.max(if imported { 1 } else { rl.mip_level_count }),
                sample_count: 1,
                usage,
                alias_group: if imported {
                    None
                } else {
                    rl.alias_group.clone()
                },
            };
            self.pool.allocate(&self.device, tex_desc);
            active.push(name.as_str());
        }

        let mut actions: Vec<Vec<PrePassAction>> =
            (0..self.passes.len()).map(|_| Vec::new()).collect();
        self.route_names.clear();
        self.route_names.extend(
            self.resources
                .keys()
                .map(|name| name.clone().into_boxed_str()),
        );
        for (name, rl) in &self.resources {
            let pi = rl.first_write_pass;
            if pi >= actions.len() {
                continue;
            }
            if let Some(view) = self.pool.get_view(name) {
                actions[pi].push(PrePassAction::Route {
                    // The graph owns these names for its lifetime. This keeps
                    // the registry's static-key API without leaking on every
                    // graph lock or resize.
                    name: unsafe {
                        std::mem::transmute::<&str, &'static str>(
                            self.route_names
                                .iter()
                                .find(|route_name| route_name.as_ref() == name.as_str())
                                .map(|route_name| route_name.as_ref())
                                .expect("route name was populated above"),
                        )
                    },
                    view: wgpu::TextureView::clone(view),
                });
            }
        }

        // Combine each declared `write_group`'s individual `Route` entries
        // into one `PrePassAction::Group`, generically over the group's name
        // and arity — not a scan for specific string literals. Any pass that
        // calls `write_group` gets this for free.
        for (pi, group_name, member_names) in &self.resource_groups {
            let pi = *pi;
            if pi >= actions.len() {
                continue;
            }
            let mut members = Vec::with_capacity(member_names.len());
            for &member_name in member_names {
                let Some(idx) = actions[pi].iter().position(
                    |a| matches!(a, PrePassAction::Route { name, .. } if *name == member_name),
                ) else {
                    continue;
                };
                if let PrePassAction::Route { view, .. } = actions[pi].remove(idx) {
                    members.push((member_name, view));
                }
            }
            if !members.is_empty() {
                actions[pi].push(PrePassAction::Group {
                    name: *group_name,
                    members,
                });
            }
        }

        self.pre_pass_actions = actions;
    }
}

/// The last pass that declares each name, reading or writing it, under any
/// name it is published as ([`ResourceBuilder::publish_alias`]).
fn last_uses(
    builders: &[ResourceBuilder],
    writes: impl Iterator<Item = &'static [&'static str]>,
) -> std::collections::HashMap<&'static str, usize> {
    let mut last = std::collections::HashMap::new();
    for (pass, (builder, writes)) in builders.iter().zip(writes).enumerate() {
        for d in builder.declarations() {
            last.insert(d.name, pass);
        }
        for &name in writes {
            last.insert(name, pass);
        }
    }
    // A use only ever moves to a later pass, so this ends.
    let mut moved = true;
    while moved {
        moved = false;
        for &(from, to) in builders.iter().flat_map(|b| &b.published_aliases) {
            let Some(&use_of_to) = last.get(to) else {
                continue;
            };
            let use_of_from = last.entry(from).or_insert(use_of_to);
            if *use_of_from < use_of_to {
                *use_of_from = use_of_to;
                moved = true;
            }
        }
    }
    last
}

/// `allocation` and every name its view can be published under, through any
/// chain of the passes' [`ResourceBuilder::publish_alias`] declarations.
fn published_names<'a>(allocation: &'a str, builders: &[ResourceBuilder]) -> Vec<&'a str> {
    let mut names = vec![allocation];
    // `names` only grows and holds no name twice, so this ends.
    let mut next = 0;
    while next < names.len() {
        let current = names[next];
        for &(from, to) in builders.iter().flat_map(|b| &b.published_aliases) {
            if from == current && !names.contains(&to) {
                names.push(to);
            }
        }
        next += 1;
    }
    names
}

#[cfg(test)]
mod publication_alias_tests {
    use super::*;

    #[test]
    fn a_name_is_used_until_the_last_pass_that_declares_it_or_what_it_is_published_as() {
        let mut passes: [ResourceBuilder; 4] = std::array::from_fn(|_| ResourceBuilder::new());
        passes[1].read("rays");
        passes[1].publish_alias("rays", "shown");
        passes[2].read_optional("hits");
        passes[3].read("shown");
        let writes: [&'static [&'static str]; 4] = [&["rays", "hits", "unread"], &[], &[], &[]];
        let last = last_uses(&passes, writes.into_iter());
        assert_eq!(last["rays"], 3, "through its other name");
        assert_eq!(last["hits"], 2, "an optional read too");
        assert_eq!(last["unread"], 0);
    }

    #[test]
    fn a_chain_of_publications_is_followed_to_every_name() {
        let builder = |aliases: &[(&'static str, &'static str)]| {
            let mut builder = ResourceBuilder::new();
            for &(from, to) in aliases {
                builder.publish_alias(from, to);
            }
            builder
        };
        // Declared out of order, by passes that write neither end, with a cycle.
        let builders = [
            builder(&[("fogged", "ray_fogged")]),
            builder(&[("pre_aa", "fogged"), ("ray_fogged", "pre_aa")]),
        ];
        assert_eq!(
            published_names("pre_aa", &builders),
            ["pre_aa", "fogged", "ray_fogged"]
        );
        assert_eq!(published_names("other", &builders), ["other"]);
    }

    /// Two quiet passes publish the lit image onward: it must stay allocated
    /// until whatever reads the last name is done (the black viewport).
    #[test]
    #[ignore = "requires a GPU device"]
    fn a_twice_published_view_is_not_reused_before_its_last_reader() {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(crate::wgpu_instance_descriptor().with_env());
            let adapter = instance.request_adapter(&Default::default()).await.unwrap();
            let (device, queue) = adapter.request_device(&Default::default()).await.unwrap();
            let device = std::sync::Arc::new(device);
            let queue = std::sync::Arc::new(queue);
            let mut graph = RenderGraph::new(&device, &queue);
            let write = |builder: &mut ResourceBuilder, name| {
                builder.write_color_raw(
                    name,
                    wgpu::TextureFormat::Rgba16Float,
                    crate::graph::ResourceSize::MatchSurface,
                );
            };
            let mut lit = ResourceBuilder::new();
            write(&mut lit, "pre_aa");
            let mut fog = ResourceBuilder::new();
            fog.read("pre_aa");
            write(&mut fog, "fogged");
            fog.publish_alias("pre_aa", "fogged");
            let mut ray = ResourceBuilder::new();
            ray.read("fogged");
            write(&mut ray, "ray_fogged");
            ray.publish_alias("fogged", "ray_fogged");
            let mut composite = ResourceBuilder::new();
            composite.read("ray_fogged");
            write(&mut composite, "composited");
            graph.build_resource_lifetimes(&[lit, fog, ray, composite]);
            assert_eq!(graph.resources["pre_aa"].last_read_pass, 3);
            graph.assign_chain_aware_alias_groups();
            assert_ne!(
                graph.resources["pre_aa"].alias_group,
                graph.resources["composited"].alias_group
            );
        });
    }

    #[test]
    #[ignore = "requires a GPU device"]
    fn published_view_outlives_its_allocation_name() {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(crate::wgpu_instance_descriptor().with_env());
            let adapter = instance.request_adapter(&Default::default()).await.unwrap();
            let (device, queue) = adapter.request_device(&Default::default()).await.unwrap();
            let device = std::sync::Arc::new(device);
            let queue = std::sync::Arc::new(queue);
            let mut graph = RenderGraph::new(&device, &queue);
            let mut producer = ResourceBuilder::new();
            producer.write_color_raw(
                "water_output",
                wgpu::TextureFormat::Rgba16Float,
                crate::graph::ResourceSize::MatchSurface,
            );
            producer.publish_alias("water_output", "pre_aa");
            let mut filter = ResourceBuilder::new();
            filter.read("pre_aa");
            filter.write_color_raw(
                "filtered",
                wgpu::TextureFormat::Rgba16Float,
                crate::graph::ResourceSize::MatchSurface,
            );
            let mut consumer = ResourceBuilder::new();
            consumer.read("filtered");
            graph.build_resource_lifetimes(&[producer, filter, consumer]);
            assert_eq!(graph.resources["water_output"].last_read_pass, 1);
            graph.assign_chain_aware_alias_groups();
            assert_ne!(
                graph.resources["water_output"].alias_group,
                graph.resources["filtered"].alias_group
            );
        });
    }
}
