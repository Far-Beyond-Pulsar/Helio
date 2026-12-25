//! The frame's light tree: one tree over every light kind's records
//! (`helio_frame_api::rays::light_samples`), and its choice of one light a
//! point.
//!
//! **What it is.** Every [`LightSampler`](helio_frame_api::rays::light_samples::LightSampler)
//! publishes its lights as records ([`LightRecord`]: bounds, an orientation
//! cone, power, range, a stable id) in record slots of its own; this pass
//! gathers them into one array (sampler s's slots at `bases[s]`) and keeps a
//! binary tree over the finite ones whose every node bounds the lights below
//! it (Conty Estevez and Kulla, HPG 2018: box, normal cone, emission spread,
//! power; here also the farthest range and the coordinate spaces).
//! Directional lights are infinite records beside the root. A point's choice
//! ([`LightSamplePass`] for batches, or consumer kernels over
//! `//!use frame_light_evaluate`) descends the tree by the importance it
//! gives each child (`light_tree_choose`, `//!use frame_light_tree`), and
//! the probability of any record is the same importance walked up its path
//! (`light_tree_probability`): what multiple importance sampling needs.
//!
//! **How it is kept** ([`LightTreePass`], once a graph, after the samplers'
//! records passes):
//!
//! - **Built** on the GPU when a record has no place in it: the CPU knows it
//!   when a sampler's slot count or buffer changes (at once), and learns that
//!   a light appeared in a slot that holds no place for it or changed between
//!   finite and infinite from the tree's own counters, read back without
//!   waiting (a few frames later: until then the change is a refit, so the
//!   light is chosen at once, from a leaf placed where its slot sorted at the
//!   last build). A light that goes out keeps its last place, through builds
//!   too, so lights that blink cost refits.
//!   The build is Karras's linear BVH (HPG 2012): 64-bit keys (a 57-bit
//!   Morton code of the record's centre and 4 bits of its axis) sorted by
//!   Helio's radix sort, each internal node's range and split found from the
//!   sorted keys in parallel, every node's bound computed level by level
//!   from the deepest (no node reads a bound another workgroup is writing).
//! - **Refitted** where records changed: a sampler lists the slots whose
//!   record changed; their leaves are rewritten and their ancestors (each
//!   once) recomputed level by level. Work: the changed records times the
//!   tree's depth.
//! - **Shifted** on a frame-origin move: one pass over the nodes adds the
//!   move (the samplers compare their records against the shifted ones, so a
//!   light that did not move is no change).
//! - **Nothing** on a frame no sampler wrote and the origin stayed: no
//!   dispatch is recorded.
//!
//! **Bottom-level trees.** A sampler whose record stands for many lights (an
//! emitting mesh instance, `RECORD_INSTANCE`) asks for a tree over them
//! (`BottomBuild`: records it wrote, in the object's space); this pass builds
//! each the frame it is asked, with the same kernels as its own build, into
//! the sampler's buffers (bound at the tree's offsets), so the frame has one
//! light tree builder and every tree has the frame's nodes, importance and
//! probability walk. A build costs what the top tree's does over its
//! records; a sampler asks once a shape (when its lights change), never a
//! frame.
//!
//! **Why here.** The choice is the frame's (any kind's lights compete in
//! it, and a scene of emitters alone needs it with the lights plugin
//! absent), so it lives in Helio's feature layer beside the reference and
//! the denoiser, and knows no kind: it reads records and writes nodes.
//!
//! **Scale.** Memory: a 48-byte record slot, two 64-byte nodes and 32 bytes
//! of keys and lists a slot. A build is O(N log N) in the sort's passes
//! (eight 4-bit digits a key word, two words); a refit O(changed x depth);
//! a choice O(depth) nodes; nothing depends on the world's extent (a lamp
//! 400 km away is a leaf like any other).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::gpu_cache::{GpuCache, PooledBuffer, ReadbackPool};
use helio_core::radix_sort::{RadixSort, RadixSortBinds, RADIX_SORT_BLOCK};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_feature_api::{Feature, FeatureRegistrar, NodeBuild};
use helio_frame_api::rays::light_samples::{
    self, BottomBuffers, BottomBuild, LightBatch, LightEvaluation, LightRecord, LightRecords,
    LightTree, LightTreeInfo, LightTreeNode, RecordsFrame, RegisterLightTree, SamplerId,
    ShaderResourceCounts, BOTTOM_INFO_STRIDE, LIGHT_TREE_INFO, LIGHT_TREE_LEAVES, LIGHT_TREE_NODES,
    MAX_SAMPLERS,
};
use helio_frame_api::rays::stream;

/// Levels a refit can have: a node's depth is the length of the common
/// prefix of its range's keys, at most 95 (64 key bits and 31 of the
/// positions'), and grows by at least one a level.
pub const TREE_LEVELS: u32 = 96;
const GROUP: u32 = 64;
/// `light_tree_build.wgsl`'s indirect slots (words).
const TAKE_ARGS: u64 = 0;
const APPLY_ARGS: u64 = 48;
const SCATTER_ARGS: u64 = 51;
const LEVEL_ARGS: u64 = 54;
const ARGS_WORDS: u64 = LEVEL_ARGS + 3 * TREE_LEVELS as u64;
/// Scratch sections a slot (keys high and low, dirty flags, dirty list,
/// levels' list, changed slots).
const SCRATCH_SECTIONS: u64 = 6;
/// `Control`'s bytes (`light_tree_build.wgsl`).
const CONTROL_BYTES: u64 = 64 + 3 * 4 * TREE_LEVELS as u64;
/// The level uniforms' stride (the dynamic offset's alignment).
const LEVEL_STRIDE: u64 = 256;

/// The snippets the tree's shaders are built with.
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 5] = [
    helio_frame_api::sampling::HASH_SNIPPET,
    stream::SNIPPET,
    light_samples::SNIPPET,
    light_samples::RECORDS_SNIPPET,
    light_samples::TREE_SNIPPET,
];

/// `Params` (`light_tree_build.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    records: u32,
    capacity: u32,
    rebuild: u32,
    _pad: u32,
    delta: [f32; 4],
}

/// `SamplerParams` (`light_tree_build.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SamplerParams {
    base: u32,
    capacity: u32,
    number: u32,
    _pad: u32,
}

/// The light tree as a feature: it registers itself with the frame's light
/// contract.
pub struct LightTreeFeature;

impl Feature for LightTreeFeature {
    fn id(&self) -> &'static str {
        "helio.light_tree"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.light_tree(tree());
    }
}

/// The tree this crate registers (a test or a host without features offers
/// it with [`light_samples::offer_tree`]).
pub fn tree() -> LightTree {
    LightTree {
        build: Arc::new(
            |build: &mut NodeBuild<'_, '_>, samplers: &[(SamplerId, LightRecords)]| {
                let pass = LightTreePass::new(build.env.device, samplers.to_vec());
                build.graph.add_pass(Box::new(pass));
                Ok(())
            },
        ),
        batch: Arc::new(|build: &mut NodeBuild<'_, '_>, batch: &LightBatch| {
            if let Some(pass) = LightSamplePass::new(build.env, *batch)? {
                build.graph.add_pass(Box::new(pass));
            }
            Ok(())
        }),
    }
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform(binding: u32, size: u64, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

fn groups(n: u32) -> u32 {
    n.div_ceil(GROUP)
}

/// The tree's bind group layouts (`light_tree_build.wgsl`'s groups).
struct Layouts {
    common: wgpu::BindGroupLayout,
    direct: wgpu::BindGroupLayout,
    indirect: wgpu::BindGroupLayout,
    sort: wgpu::BindGroupLayout,
    header: wgpu::BindGroupLayout,
    take: wgpu::BindGroupLayout,
    level: wgpu::BindGroupLayout,
}

struct Pipelines {
    shift: helio_core::shader::DeferredCompute,
    begin: helio_core::shader::DeferredCompute,
    take_header: helio_core::shader::DeferredCompute,
    take: helio_core::shader::DeferredCompute,
    plan: helio_core::shader::DeferredCompute,
    bounds: helio_core::shader::DeferredCompute,
    keys: helio_core::shader::DeferredCompute,
    gather: helio_core::shader::DeferredCompute,
    leaves: helio_core::shader::DeferredCompute,
    hierarchy: helio_core::shader::DeferredCompute,
    mark_all: helio_core::shader::DeferredCompute,
    apply: helio_core::shader::DeferredCompute,
    prefix: helio_core::shader::DeferredCompute,
    scatter: helio_core::shader::DeferredCompute,
    refit: helio_core::shader::DeferredCompute,
    finish: helio_core::shader::DeferredCompute,
}

impl Layouts {
    fn new(device: &wgpu::Device) -> Self {
        let params = std::mem::size_of::<Params>() as u64;
        Self {
            common: layout(
                device,
                "Light tree common",
                &[
                    uniform(0, params, false),
                    storage(1, false),
                    storage(2, false),
                    storage(3, false),
                ],
            ),
            direct: layout(
                device,
                "Light tree direct",
                &[
                    storage(0, false),
                    storage(1, false),
                    storage(2, false),
                    storage(3, false),
                ],
            ),
            indirect: layout(
                device,
                "Light tree indirect",
                &[storage(0, false), storage(1, false), storage(2, false)],
            ),
            sort: layout(
                device,
                "Light tree sort",
                &[
                    storage(0, false),
                    storage(1, false),
                    storage(4, false),
                    storage(5, false),
                    storage(6, false),
                ],
            ),
            header: layout(
                device,
                "Light tree sampler header",
                &[storage(1, true), uniform(2, 16, false)],
            ),
            take: layout(
                device,
                "Light tree sampler records",
                &[storage(0, true), storage(1, true), uniform(2, 16, false)],
            ),
            level: layout(device, "Light tree level", &[uniform(3, 16, true)]),
        }
    }

    fn pipelines(&self, device: &wgpu::Device) -> Pipelines {
        let module = helio_core::shader::module_with(
            device,
            "Light tree build",
            helio_core::include_wgsl!("../shaders/light_tree_build.wgsl"),
            &SNIPPETS,
        );
        let make = |groups: &[&wgpu::BindGroupLayout], entry: &str| {
            let layouts: Vec<Option<&wgpu::BindGroupLayout>> =
                groups.iter().map(|l| Some(*l)).collect();
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &layouts,
                immediate_size: 0,
            });
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let direct = [&self.common, &self.direct];
        let indirect = [&self.common, &self.indirect];
        let sort = [&self.common, &self.sort];
        Pipelines {
            shift: make(&direct, "tree_shift"),
            begin: make(&direct, "tree_begin"),
            take_header: make(
                &[&self.common, &self.direct, &self.header],
                "tree_take_header",
            ),
            take: make(&[&self.common, &self.indirect, &self.take], "tree_take"),
            plan: make(&direct, "tree_plan"),
            bounds: make(&indirect, "tree_bounds"),
            keys: make(&sort, "tree_keys"),
            gather: make(&sort, "tree_gather"),
            leaves: make(&sort, "tree_leaves"),
            hierarchy: make(&sort, "tree_hierarchy"),
            mark_all: make(&indirect, "tree_mark_all"),
            apply: make(&indirect, "tree_apply"),
            prefix: make(&direct, "tree_prefix"),
            scatter: make(&indirect, "tree_scatter"),
            refit: make(&[&self.common, &self.indirect, &self.level], "tree_refit"),
            finish: make(&direct, "tree_finish"),
        }
    }
}

/// The tree's buffers, for `capacity` record slots.
struct Buffers {
    capacity: u32,
    control: wgpu::Buffer,
    nodes: wgpu::Buffer,
    scratch: wgpu::Buffer,
    records: wgpu::Buffer,
    leaves: wgpu::Buffer,
    info: wgpu::Buffer,
    args: wgpu::Buffer,
    keys: [wgpu::Buffer; 2],
    indices: [wgpu::Buffer; 2],
    /// The sort's `(count, num_blocks)` at 0, its dispatch at 16.
    sort_frame: wgpu::Buffer,
    sort: RadixSortBinds,
}

impl Buffers {
    fn new(device: &wgpu::Device, sort: &RadixSort, capacity: u32) -> Self {
        let c = u64::from(capacity);
        let words = |label: &str, n: u64| buffer(device, label, n * 4, STORAGE);
        let keys = [
            words("Light tree keys", c),
            words("Light tree keys scratch", c),
        ];
        let indices = [
            words("Light tree order", c),
            words("Light tree order scratch", c),
        ];
        let sort_frame = buffer(
            device,
            "Light tree sort frame",
            32,
            STORAGE | wgpu::BufferUsages::INDIRECT,
        );
        let binds = sort.bind(
            device,
            &sort_frame,
            [&keys[0], &keys[1]],
            [&indices[0], &indices[1]],
            capacity,
        );
        Self {
            capacity,
            control: buffer(device, "Light tree control", CONTROL_BYTES, STORAGE),
            nodes: buffer(
                device,
                "Light tree nodes",
                2 * c * LightTreeNode::BYTES,
                STORAGE,
            ),
            scratch: words("Light tree scratch", SCRATCH_SECTIONS * c),
            records: buffer(
                device,
                "Light tree records",
                c * LightRecord::BYTES,
                STORAGE,
            ),
            leaves: words("Light tree leaves", c),
            info: buffer(device, "Light tree info", LightTreeInfo::BYTES, STORAGE),
            args: buffer(
                device,
                "Light tree dispatches",
                ARGS_WORDS * 4,
                STORAGE | wgpu::BufferUsages::INDIRECT,
            ),
            keys,
            indices,
            sort_frame,
            sort: binds,
        }
    }
}

/// A build's bind groups (`light_tree_build.wgsl`'s groups 0 to 2).
struct BuildGroups<'a> {
    common: &'a wgpu::BindGroup,
    direct: &'a wgpu::BindGroup,
    indirect: &'a wgpu::BindGroup,
    sort: &'a wgpu::BindGroup,
    level: &'a wgpu::BindGroup,
}

/// A build's or refit's dispatches after its records are in place (and the
/// begin's): the refit's plan; with `build` records, the build over them
/// (bounds, keys, the 64-bit sort, Karras's hierarchy, every node marked);
/// then the marked nodes refitted level by level from the deepest of
/// `levels`, and the counts the choice reads. The top tree and every
/// bottom-level tree are built by this one sequence.
#[allow(clippy::too_many_arguments)]
fn record_tail(
    pass: &mut helio_core::cmd::ComputeCmds<'_>,
    p: &Pipelines,
    radix: &RadixSort,
    g: BuildGroups<'_>,
    sort_binds: &RadixSortBinds,
    sort_frame: &wgpu::Buffer,
    args: &wgpu::Buffer,
    build: u32,
    levels: u32,
) {
    pass.set_bind_group(0, Some(g.common), &[]);
    pass.set_bind_group(1, Some(g.direct), &[]);
    pass.set_pipeline(&p.plan);
    pass.dispatch_workgroups(1, 1, 1);
    if build > 0 {
        pass.set_bind_group(1, Some(g.indirect), &[]);
        pass.set_pipeline(&p.bounds);
        pass.dispatch_workgroups(groups(build), 1, 1);
        pass.set_bind_group(1, Some(g.sort), &[]);
        pass.set_pipeline(&p.keys);
        pass.dispatch_workgroups(groups(build), 1, 1);
        // The low words, then the high words (a stable sort: 64 bits).
        radix.record(pass, sort_binds, sort_frame, 16);
        pass.set_bind_group(0, Some(g.common), &[]);
        pass.set_bind_group(1, Some(g.sort), &[]);
        pass.set_pipeline(&p.gather);
        pass.dispatch_workgroups(groups(build), 1, 1);
        radix.record(pass, sort_binds, sort_frame, 16);
        pass.set_bind_group(0, Some(g.common), &[]);
        pass.set_bind_group(1, Some(g.sort), &[]);
        pass.set_pipeline(&p.leaves);
        pass.dispatch_workgroups(groups(build), 1, 1);
        pass.set_pipeline(&p.hierarchy);
        pass.dispatch_workgroups(groups(build), 1, 1);
        pass.set_bind_group(1, Some(g.indirect), &[]);
        pass.set_pipeline(&p.mark_all);
        pass.dispatch_workgroups(groups(build), 1, 1);
    }
    pass.set_bind_group(1, Some(g.indirect), &[]);
    pass.set_pipeline(&p.apply);
    pass.dispatch_workgroups_indirect(args, APPLY_ARGS * 4);
    pass.set_bind_group(1, Some(g.direct), &[]);
    pass.set_pipeline(&p.prefix);
    pass.dispatch_workgroups(1, 1, 1);
    pass.set_bind_group(1, Some(g.indirect), &[]);
    pass.set_pipeline(&p.scatter);
    pass.dispatch_workgroups_indirect(args, SCATTER_ARGS * 4);
    pass.set_pipeline(&p.refit);
    for d in (0..levels).rev() {
        let offset = (u64::from(d) * LEVEL_STRIDE) as wgpu::DynamicOffset;
        pass.set_bind_group(2, Some(g.level), &[offset]);
        pass.dispatch_workgroups_indirect(args, (LEVEL_ARGS + u64::from(d) * 3) * 4);
    }
    pass.set_bind_group(1, Some(g.direct), &[]);
    pass.set_pipeline(&p.finish);
    pass.dispatch_workgroups(1, 1, 1);
}

/// The working buffers of bottom-level builds (shared by every build of a
/// frame, which run one after another), for trees of up to `capacity`
/// records.
struct BottomScratch {
    capacity: u32,
    control: wgpu::Buffer,
    scratch: wgpu::Buffer,
    args: wgpu::Buffer,
    keys: [wgpu::Buffer; 2],
    indices: [wgpu::Buffer; 2],
}

impl BottomScratch {
    fn new(device: &wgpu::Device, capacity: u32) -> Self {
        let c = u64::from(capacity);
        let words = |label: &str, n: u64| buffer(device, label, n * 4, STORAGE);
        Self {
            capacity,
            control: buffer(device, "Light bottom control", CONTROL_BYTES, STORAGE),
            scratch: words("Light bottom scratch", SCRATCH_SECTIONS * c),
            args: buffer(
                device,
                "Light bottom dispatches",
                ARGS_WORDS * 4,
                STORAGE | wgpu::BufferUsages::INDIRECT,
            ),
            keys: [
                words("Light bottom keys", c),
                words("Light bottom keys scratch", c),
            ],
            indices: [
                words("Light bottom order", c),
                words("Light bottom order scratch", c),
            ],
        }
    }
}

/// One bottom build's own uniforms (a slot a build, in the frame's order):
/// its params and its sort's count, and the sort's binds over the scratch
/// of the capacity they were made for.
struct BottomSlot {
    params: wgpu::Buffer,
    sort_frame: wgpu::Buffer,
    sort: Option<(u32, RadixSortBinds)>,
}

/// What the tree is built from: each sampler's slots and records buffer's
/// generation, and the buffers' capacity. A difference: a build.
type BuiltKey = (Vec<(u32, u64)>, u32);

/// An info read-back in flight.
struct Pending {
    buffer: PooledBuffer,
    mapping: bool,
    ready: Arc<AtomicBool>,
}

/// This frame's work (`prepare`'s decision).
#[derive(Default)]
struct Plan {
    work: bool,
    rebuild: bool,
    /// Take every sampler's records whole (a forced build).
    copy_all: bool,
    shift: bool,
    records: u32,
    levels: u32,
    samplers: Vec<(SamplerId, RecordsFrame, u32)>,
}

/// The tree's build, refit and shift (module docs), once a graph, after the
/// samplers' records passes. Its buffers persist over graph rebuilds.
pub struct LightTreePass {
    samplers: Vec<(SamplerId, LightRecords)>,
    reads: &'static [&'static str],
    layouts: Layouts,
    pipelines: Pipelines,
    sort: RadixSort,
    buffers: Buffers,
    params: wgpu::Buffer,
    levels: wgpu::Buffer,
    sampler_params: Vec<wgpu::Buffer>,
    built: Option<BuiltKey>,
    origin: Option<glam::DVec3>,
    /// Builds this pass recorded (the GPU's `builds` counts the same).
    builds: u32,
    /// `set_changes` at the last build a read-back asked for.
    set_changes: u32,
    /// A light with no place read back: build on the next frame.
    wanted: bool,
    /// The deepest level of the last build, once read back.
    depth: Option<u32>,
    readbacks: ReadbackPool,
    pending: Option<Pending>,
    /// Counters changed since the last read-back was recorded.
    unread: bool,
    plan: Plan,
    /// This frame's bottom-level builds, with the buffers they are built in.
    bottoms: Vec<(BottomBuffers, BottomBuild)>,
    bottom_scratch: Option<BottomScratch>,
    bottom_slots: Vec<BottomSlot>,
    /// Bottom-level trees built so far.
    bottom_builds: u64,
    cache: GpuCache,
}

impl LightTreePass {
    /// The tree over `samplers`' records.
    pub fn new(device: &wgpu::Device, samplers: Vec<(SamplerId, LightRecords)>) -> Self {
        use wgpu::util::DeviceExt;
        let layouts = Layouts::new(device);
        let pipelines = layouts.pipelines(device);
        let sort = RadixSort::new(device);
        let buffers = Buffers::new(device, &sort, 1);
        let mut levels = vec![0u8; (LEVEL_STRIDE * u64::from(TREE_LEVELS)) as usize];
        for d in 0..TREE_LEVELS {
            let at = (LEVEL_STRIDE * u64::from(d)) as usize;
            levels[at..at + 4].copy_from_slice(&d.to_le_bytes());
        }
        let mut reads = Vec::new();
        for (_, records) in &samplers {
            reads.extend([records.records, records.changes]);
        }
        Self {
            reads: helio_frame_api::static_names(&reads),
            sampler_params: samplers
                .iter()
                .map(|_| {
                    buffer(
                        device,
                        "Light tree sampler",
                        std::mem::size_of::<SamplerParams>() as u64,
                        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    )
                })
                .collect(),
            samplers,
            layouts,
            pipelines,
            sort,
            buffers,
            params: buffer(
                device,
                "Light tree params",
                std::mem::size_of::<Params>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            levels: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Light tree levels"),
                contents: &levels,
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            built: None,
            origin: None,
            builds: 0,
            set_changes: 0,
            wanted: false,
            depth: None,
            readbacks: ReadbackPool::new("Light tree info read-back"),
            pending: None,
            unread: false,
            plan: Plan::default(),
            bottoms: Vec::new(),
            bottom_scratch: None,
            bottom_slots: Vec::new(),
            bottom_builds: 0,
            cache: GpuCache::new(),
        }
    }

    /// Bottom-level trees this pass has built.
    pub fn bottom_builds(&self) -> u64 {
        self.bottom_builds
    }

    /// Takes the samplers' bottom builds for this frame and writes their
    /// uniforms and the CPU words of their infos.
    fn prepare_bottoms(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.bottoms.clear();
        for (_, published) in &self.samplers {
            let mut asked = published.bottoms.lock().unwrap();
            let builds = std::mem::take(&mut asked.builds);
            let Some(buffers) = asked.buffers.clone() else {
                continue;
            };
            for build in builds {
                if build.count > 0 {
                    self.bottoms.push((buffers.clone(), build));
                }
            }
        }
        let Some(largest) = self.bottoms.iter().map(|(_, b)| b.count).max() else {
            return;
        };
        if self
            .bottom_scratch
            .as_ref()
            .is_none_or(|s| s.capacity < largest)
        {
            self.bottom_scratch = Some(BottomScratch::new(device, largest.next_power_of_two()));
        }
        while self.bottom_slots.len() < self.bottoms.len() {
            self.bottom_slots.push(BottomSlot {
                params: buffer(
                    device,
                    "Light bottom params",
                    std::mem::size_of::<Params>() as u64,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                ),
                sort_frame: buffer(
                    device,
                    "Light bottom sort frame",
                    32,
                    STORAGE | wgpu::BufferUsages::INDIRECT,
                ),
                sort: None,
            });
        }
        for ((buffers, build), slot) in self.bottoms.iter().zip(&self.bottom_slots) {
            let params = Params {
                records: build.count,
                capacity: build.count,
                rebuild: 1,
                _pad: 0,
                delta: [0.0; 4],
            };
            helio_core::upload::write_buffer(queue, &slot.params, 0, bytemuck::bytes_of(&params));
            let blocks = build.count.div_ceil(RADIX_SORT_BLOCK).max(1);
            helio_core::upload::write_buffer(
                queue,
                &slot.sort_frame,
                0,
                bytemuck::cast_slice(&[build.count, blocks, 0, 0, blocks, 1, 1, 0]),
            );
            // The info's CPU words: its leaves' first node and its records.
            helio_core::upload::write_buffer(
                queue,
                &buffers.infos,
                u64::from(build.info) * BOTTOM_INFO_STRIDE + 12,
                bytemuck::cast_slice(&[build.count, build.count]),
            );
        }
    }

    /// Records this frame's bottom-level builds: each the top tree's build
    /// sequence over its records, bound at its offsets.
    fn record_bottoms(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut helio_core::CommandRecorder<'_>,
    ) {
        if self.bottoms.is_empty() {
            return;
        }
        let Some(scratch) = &self.bottom_scratch else {
            return;
        };
        for slot in self.bottom_slots.iter_mut().take(self.bottoms.len()) {
            if slot
                .sort
                .as_ref()
                .is_none_or(|(c, _)| *c != scratch.capacity)
            {
                let binds = self.sort.bind(
                    device,
                    &slot.sort_frame,
                    [&scratch.keys[0], &scratch.keys[1]],
                    [&scratch.indices[0], &scratch.indices[1]],
                    scratch.capacity,
                );
                slot.sort = Some((scratch.capacity, binds));
            }
        }
        fn range(buffer: &wgpu::Buffer, offset: u64, size: u64) -> wgpu::BindingResource<'_> {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset,
                size: wgpu::BufferSize::new(size),
            })
        }
        fn at(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource }
        }
        let mut groups = Vec::with_capacity(self.bottoms.len());
        for (k, (buffers, build)) in self.bottoms.iter().enumerate() {
            let n = u64::from(build.count);
            let records = || {
                range(
                    &buffers.records,
                    u64::from(build.record_base) * LightRecord::BYTES,
                    n * LightRecord::BYTES,
                )
            };
            let leaves = || range(&buffers.leaves, u64::from(build.record_base) * 4, n * 4);
            let info = range(
                &buffers.infos,
                u64::from(build.info) * BOTTOM_INFO_STRIDE,
                LightTreeInfo::BYTES,
            );
            let nodes = range(
                &buffers.nodes,
                u64::from(build.node_base) * LightTreeNode::BYTES,
                2 * n * LightTreeNode::BYTES,
            );
            let make = |layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry<'_>]| {
                self.cache.bind_group(
                    device,
                    &wgpu::BindGroupDescriptor {
                        label: Some("Light bottom tree"),
                        layout,
                        entries,
                    },
                )
            };
            let common = make(
                &self.layouts.common,
                &[
                    entry(0, &self.bottom_slots[k].params),
                    entry(1, &scratch.control),
                    at(2, nodes),
                    entry(3, &scratch.scratch),
                ],
            );
            let direct = make(
                &self.layouts.direct,
                &[
                    at(0, records()),
                    at(1, leaves()),
                    at(2, info.clone()),
                    entry(3, &scratch.args),
                ],
            );
            let indirect = make(
                &self.layouts.indirect,
                &[at(0, records()), at(1, leaves()), at(2, info)],
            );
            let sort = make(
                &self.layouts.sort,
                &[
                    at(0, records()),
                    at(1, leaves()),
                    entry(4, &scratch.keys[0]),
                    entry(5, &scratch.indices[0]),
                    entry(6, &scratch.keys[1]),
                ],
            );
            groups.push((build.count, common, direct, indirect, sort));
        }
        let level = self.level_group(device);
        let p = &self.pipelines;
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Light bottom trees"),
            timestamp_writes: None,
        });
        for (k, (n, common, direct, indirect, sort)) in groups.iter().enumerate() {
            let slot = &self.bottom_slots[k];
            let binds = &slot.sort.as_ref().expect("bound above").1;
            pass.set_bind_group(0, Some(common), &[]);
            pass.set_bind_group(1, Some(direct), &[]);
            pass.set_pipeline(&p.begin);
            pass.dispatch_workgroups(1, 1, 1);
            record_tail(
                &mut pass,
                p,
                &self.sort,
                BuildGroups {
                    common,
                    direct,
                    indirect,
                    sort,
                    level: &level,
                },
                binds,
                &slot.sort_frame,
                &scratch.args,
                *n,
                TREE_LEVELS,
            );
        }
        drop(pass);
        self.bottom_builds += groups.len() as u64;
        self.bottoms.clear();
    }

    /// The refit's level uniforms (a dynamic offset a depth).
    fn level_group(&self, device: &wgpu::Device) -> wgpu::BindGroup {
        self.cache.bind_group(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("Light tree level"),
                layout: &self.layouts.level,
                entries: &[wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.levels,
                        offset: 0,
                        size: wgpu::BufferSize::new(16),
                    }),
                }],
            },
        )
    }

    /// The read-back of the tree's counters: the deepest level once a build
    /// is read, and a build asked for when a light was taken with no place.
    fn read_back(&mut self) {
        let Some(pending) = self.pending.as_mut() else {
            return;
        };
        if !pending.mapping {
            pending.buffer.map_read(pending.ready.clone());
            pending.mapping = true;
            return;
        }
        if !pending.ready.load(Ordering::Acquire) {
            return;
        }
        let info = match pending.buffer.slice(..).get_mapped_range() {
            Ok(mapped) => Some(bytemuck::pod_read_unaligned::<LightTreeInfo>(
                &mapped[..LightTreeInfo::BYTES as usize],
            )),
            Err(_) => None,
        };
        pending.buffer.unmap();
        self.pending = None;
        // Unreadable: read again on a later frame.
        let Some(info) = info else {
            self.unread = true;
            return;
        };
        if info.builds == self.builds {
            self.depth = Some(info.depth);
        }
        if info.set_changes != self.set_changes {
            self.set_changes = info.set_changes;
            self.wanted = true;
        }
    }
}

impl RenderPass for LightTreePass {
    fn name(&self) -> &'static str {
        "LightTree"
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        &[LIGHT_TREE_NODES, LIGHT_TREE_LEAVES, LIGHT_TREE_INFO]
    }

    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        std::mem::swap(&mut self.buffers, &mut previous.buffers);
        self.built = previous.built.take();
        self.origin = previous.origin;
        self.builds = previous.builds;
        self.set_changes = previous.set_changes;
        self.wanted = previous.wanted;
        self.depth = previous.depth;
        self.pending = previous.pending.take();
        self.unread = previous.unread;
        self.bottom_builds = previous.bottom_builds;
        true
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.read_back();
        self.prepare_bottoms(ctx.device, ctx.queue);
        let mut plan = Plan::default();
        let mut bases = [0u32; MAX_SAMPLERS + 1];
        let mut records = 0u32;
        let mut key = Vec::with_capacity(self.samplers.len());
        let mut any_written = false;
        for (id, published) in &self.samplers {
            let frame = *published.frame.lock().unwrap();
            bases[id.0 as usize] = records;
            plan.samplers.push((*id, frame, records));
            records += frame.capacity;
            key.push((frame.capacity, frame.generation));
            any_written |= frame.written && frame.capacity > 0;
        }
        let capacity = records.max(1).next_power_of_two();
        if capacity > self.buffers.capacity {
            self.buffers = Buffers::new(ctx.device, &self.sort, capacity);
            // The new info's counters start from 0.
            self.set_changes = 0;
        }
        let key = (key, self.buffers.capacity);
        let forced = self.built.as_ref() != Some(&key);
        let origin = ctx.world_origin;
        let moved = self.origin.is_some_and(|o| o != origin);
        let delta = self.origin.map_or(glam::DVec3::ZERO, |o| o - origin);
        plan.rebuild = forced || self.wanted;
        plan.copy_all = forced;
        plan.shift = moved && !forced;
        plan.work = plan.rebuild || any_written || plan.shift;
        plan.records = records;
        plan.levels = if plan.rebuild {
            TREE_LEVELS
        } else {
            self.depth.map_or(TREE_LEVELS, |d| (d + 1).min(TREE_LEVELS))
        };
        self.origin = Some(origin);
        if plan.work {
            let params = Params {
                records,
                capacity: self.buffers.capacity,
                rebuild: u32::from(plan.rebuild),
                _pad: 0,
                delta: [delta.x as f32, delta.y as f32, delta.z as f32, 0.0],
            };
            helio_core::upload::write_buffer(
                ctx.queue,
                &self.params,
                0,
                bytemuck::bytes_of(&params),
            );
            // The info's CPU words: leaf_base, records, and the bases.
            let info = &self.buffers.info;
            helio_core::upload::write_buffer(
                ctx.queue,
                info,
                12,
                bytemuck::cast_slice(&[self.buffers.capacity, records]),
            );
            helio_core::upload::write_buffer(ctx.queue, info, 48, bytemuck::cast_slice(&bases));
            for ((id, frame, base), uniform) in plan.samplers.iter().zip(&self.sampler_params) {
                let p = SamplerParams {
                    base: *base,
                    capacity: frame.capacity,
                    number: id.0,
                    _pad: 0,
                };
                helio_core::upload::write_buffer(ctx.queue, uniform, 0, bytemuck::bytes_of(&p));
            }
            if plan.rebuild {
                let blocks = records.div_ceil(RADIX_SORT_BLOCK).max(1);
                helio_core::upload::write_buffer(
                    ctx.queue,
                    &self.buffers.sort_frame,
                    0,
                    bytemuck::cast_slice(&[records, blocks, 0, 0, blocks, 1, 1, 0]),
                );
                self.builds += 1;
                // `builds` is the CPU's count (it decides every build).
                helio_core::upload::write_buffer(
                    ctx.queue,
                    &self.buffers.info,
                    20,
                    bytemuck::bytes_of(&self.builds),
                );
                self.depth = None;
                self.wanted = false;
                self.built = Some(key);
            }
        }
        self.plan = plan;
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.cache.end_frame();
        if !self.bottoms.is_empty() {
            let device = ctx.device.clone();
            let mut cmds = ctx.graphics_cmds();
            self.record_bottoms(&device, &mut cmds);
        }
        if !self.plan.work {
            // Counters a busy read-back could not take: read them now.
            if self.unread && self.pending.is_none() {
                let staging = self.readbacks.get(ctx.device, LightTreeInfo::BYTES);
                let mut cmds = ctx.graphics_cmds();
                cmds.copy_buffer_to_buffer(
                    &self.buffers.info,
                    0,
                    &staging,
                    0,
                    LightTreeInfo::BYTES,
                );
                self.pending = Some(Pending {
                    buffer: staging,
                    mapping: false,
                    ready: Arc::new(AtomicBool::new(false)),
                });
                self.unread = false;
            }
            return Ok(());
        }
        let b = &self.buffers;
        // Each sampler's records and changes as it published them this
        // frame (a sampler with no slots publishes none).
        let mut sources = Vec::new();
        for ((_, published), (id, frame, base)) in self.samplers.iter().zip(&self.plan.samplers) {
            let (Some(records), Some(changes)) = (
                ctx.registry.buffer_binding(published.records),
                ctx.registry.buffer_binding(published.changes),
            ) else {
                continue;
            };
            if frame.capacity > 0 {
                sources.push((*id, *frame, *base, records.clone(), changes.clone()));
            }
        }
        let device = ctx.device;
        let group = |layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry<'_>]| {
            self.cache.bind_group(
                device,
                &wgpu::BindGroupDescriptor {
                    label: Some("Light tree"),
                    layout,
                    entries,
                },
            )
        };
        let common = group(
            &self.layouts.common,
            &[
                entry(0, &self.params),
                entry(1, &b.control),
                entry(2, &b.nodes),
                entry(3, &b.scratch),
            ],
        );
        let direct = group(
            &self.layouts.direct,
            &[
                entry(0, &b.records),
                entry(1, &b.leaves),
                entry(2, &b.info),
                entry(3, &b.args),
            ],
        );
        let indirect = group(
            &self.layouts.indirect,
            &[entry(0, &b.records), entry(1, &b.leaves), entry(2, &b.info)],
        );
        let sort = group(
            &self.layouts.sort,
            &[
                entry(0, &b.records),
                entry(1, &b.leaves),
                entry(4, &b.keys[0]),
                entry(5, &b.indices[0]),
                entry(6, &b.keys[1]),
            ],
        );
        let level = self.level_group(device);
        let per_sampler: Vec<_> = sources
            .iter()
            .map(|(id, frame, _, records, changes)| {
                let uniform = &self.sampler_params[self
                    .samplers
                    .iter()
                    .position(|(s, _)| s == id)
                    .expect("a source is one of the samplers")];
                (
                    frame.written,
                    id.0,
                    group(
                        &self.layouts.header,
                        &[entry(1, changes), entry(2, uniform)],
                    ),
                    group(
                        &self.layouts.take,
                        &[entry(0, records), entry(1, changes), entry(2, uniform)],
                    ),
                )
            })
            .collect();
        let plan = &self.plan;
        let p = &self.pipelines;
        let mut cmds = ctx.graphics_cmds();
        if plan.copy_all {
            for (_, frame, base, records, _) in &sources {
                cmds.copy_buffer_to_buffer(
                    records,
                    0,
                    &b.records,
                    u64::from(*base) * LightRecord::BYTES,
                    u64::from(frame.capacity) * LightRecord::BYTES,
                );
            }
        }
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Light tree"),
            timestamp_writes: None,
        });
        let n = plan.records;
        pass.set_bind_group(0, Some(&common), &[]);
        pass.set_bind_group(1, Some(&direct), &[]);
        if plan.shift {
            pass.set_pipeline(&p.shift);
            pass.dispatch_workgroups(groups(2 * b.capacity), 1, 1);
        }
        pass.set_pipeline(&p.begin);
        pass.dispatch_workgroups(1, 1, 1);
        for (written, _, header, _) in &per_sampler {
            if *written {
                pass.set_bind_group(2, Some(header), &[]);
                pass.set_pipeline(&p.take_header);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        pass.set_bind_group(1, Some(&indirect), &[]);
        for (written, number, _, take) in &per_sampler {
            if *written {
                pass.set_bind_group(2, Some(take), &[]);
                pass.set_pipeline(&p.take);
                pass.dispatch_workgroups_indirect(
                    &b.args,
                    (TAKE_ARGS + u64::from(*number) * 3) * 4,
                );
            }
        }
        record_tail(
            &mut pass,
            p,
            &self.sort,
            BuildGroups {
                common: &common,
                direct: &direct,
                indirect: &indirect,
                sort: &sort,
                level: &level,
            },
            &b.sort,
            &b.sort_frame,
            &b.args,
            if plan.rebuild { n } else { 0 },
            plan.levels,
        );
        drop(pass);
        if self.pending.is_none() {
            let staging = self.readbacks.get(device, LightTreeInfo::BYTES);
            cmds.copy_buffer_to_buffer(&b.info, 0, &staging, 0, LightTreeInfo::BYTES);
            self.pending = Some(Pending {
                buffer: staging,
                mapping: false,
                ready: Arc::new(AtomicBool::new(false)),
            });
            self.unread = false;
        } else {
            self.unread = true;
        }
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        frame.write_buffer_binding(LIGHT_TREE_NODES, &self.buffers.nodes, "LightTree");
        frame.write_buffer_binding(LIGHT_TREE_LEAVES, &self.buffers.leaves, "LightTree");
        frame.write_buffer_binding(LIGHT_TREE_INFO, &self.buffers.info, "LightTree");
    }
}

/// The sample kernels a graph build made, by the shader's composed text.
#[derive(Default)]
struct SampleKernels(std::collections::HashMap<String, SampleKernel>);

/// A batch's own group layout and the kernel over it.
type SampleKernel = (wgpu::BindGroupLayout, helio_core::shader::DeferredCompute);

/// The kernel over `source`, whose group 1 is `evaluation`'s.
fn sample_kernel(
    device: &wgpu::Device,
    source: &str,
    evaluation: &wgpu::BindGroupLayout,
) -> SampleKernel {
    let layout = layout(
        device,
        "Light sample batch",
        &[storage(0, true), storage(1, true), storage(2, false)],
    );
    let module = helio_core::shader::module(device, "Light sample batch", source);
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Light sample batch"),
        bind_group_layouts: &[Some(&layout), Some(evaluation)],
        immediate_size: 0,
    });
    let pipeline = helio_core::shader::create_compute_pipeline_deferred(
        device,
        wgpu::ComputePipelineDescriptor {
            label: Some("Light sample batch"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("sample_batch"),
            compilation_options: Default::default(),
            cache: None,
        },
    );
    (layout, pipeline)
}

/// Evaluates one [`LightBatch`] in a single pass over the frame's composed
/// light-evaluation group (`//!use frame_light_evaluate`, `@group(1)`):
/// every query gets `light_evaluate_sample(q)` (the tree's choice + the owning
/// sampler's draw, or for an "at" query the tree's probability + the sampler's
/// "at" answer). Registered [`LightSampler::resolve`] post-passes run over the
/// resulting rows afterward.
pub struct LightSamplePass {
    batch: LightBatch,
    layout: wgpu::BindGroupLayout,
    evaluation: LightEvaluation,
    pipeline: helio_core::shader::DeferredCompute,
    cache: GpuCache,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl LightSamplePass {
    pub fn new(
        env: &mut helio_feature_api::BuildEnv<'_>,
        batch: LightBatch,
    ) -> Result<Option<Self>, String> {
        let Some(mut evaluation) = light_samples::evaluation(env, 1) else {
            return Ok(None);
        };
        if batch.media {
            evaluation = evaluation.through_media();
        }
        evaluation.check_limits(
            env.device,
            ShaderResourceCounts {
                bind_groups: 2,
                storage_buffers: 3,
                ..Default::default()
            },
        )?;
        let source = helio_core::shader::source_text(
            "Light sample batch",
            helio_core::include_wgsl!("../shaders/light_batch.wgsl"),
        );
        let resolved = evaluation.resolve(&source, &[stream::SNIPPET, light_samples::SNIPPET]);
        // Every batch of a graph runs the same kernel (a batch names only the
        // buffers bound at run time), so the first one's is every one's.
        let kernels = &mut env.shared(SampleKernels::default).0;
        let (layout, pipeline) = match kernels.get(resolved.as_str()) {
            Some(made) => made.clone(),
            None => {
                let made = sample_kernel(env.device, resolved.as_str(), evaluation.layout());
                env.shared(SampleKernels::default)
                    .0
                    .insert(resolved.as_str().to_owned(), made.clone());
                made
            }
        };
        let mut reads = vec![batch.header, batch.queries, batch.samples];
        for &r in evaluation.reads() {
            if !reads.contains(&r) {
                reads.push(r);
            }
        }
        Ok(Some(Self {
            batch,
            layout,
            evaluation,
            pipeline,
            cache: GpuCache::new(),
            reads: helio_frame_api::static_names(&reads),
            writes: helio_frame_api::static_names(&[batch.samples]),
        }))
    }
}

impl RenderPass for LightSamplePass {
    fn name(&self) -> &'static str {
        "LightSample"
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        self.evaluation.scene_buffers()
    }

    fn declare_resources(&self, builder: &mut helio_core::graph::ResourceBuilder) {
        for &name in self.evaluation.optional_reads() {
            builder.read_optional(name);
        }
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.evaluation.prepare(ctx);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.cache.end_frame();
        let binding = |name: &str| ctx.registry.buffer_binding(name);
        let (Some(header), Some(queries), Some(samples)) = (
            binding(self.batch.header),
            binding(self.batch.queries),
            binding(self.batch.samples),
        ) else {
            return Ok(());
        };
        let group0 = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Light sample batch"),
                layout: &self.layout,
                entries: &[entry(0, header), entry(1, queries), entry(2, samples)],
            },
        );
        let group1 = self.evaluation.bind_group(ctx);
        let header = header.clone();
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Light sample batch"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group0), &[]);
        pass.set_bind_group(1, Some(&group1), &[]);
        pass.set_pipeline(&self.pipeline);
        pass.dispatch_workgroups_indirect(&header, 0);
        Ok(())
    }
}

/// The batch shader as a frame composes it, keyed by its file, for Helio's
/// shader validation test: its light evaluation is made of the graph's
/// samplers when the pass is built, here of one that returns no light.
#[doc(hidden)]
pub fn validation_sources() -> Vec<(String, String)> {
    let sampler = light_samples::SamplerEvaluation {
        prefix: "noop",
        source: "fn noop_draw(q: LightQuery, light: u32) -> LightDraw { return light_draw_none(); }\n\
                 fn noop_at(q: LightQuery, light: u32, point: u32) -> LightDraw { return light_draw_none(); }\n\
                 fn noop_density(q: LightQuery, light: u32, point: u32) -> f32 { return 0.0; }\n",
        snippets: &[],
        bindings: &[],
        make_binder: Arc::new(|_, _| panic!("unused in shader validation")),
    };
    vec![(
        concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/light_batch.wgsl").to_string(),
        light_samples::resolve_evaluation_for_test(
            1,
            &[(SamplerId(1), "noop", &sampler)],
            include_str!("../shaders/light_batch.wgsl"),
            &[stream::SNIPPET, light_samples::SNIPPET],
        ),
    )]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The build and batch shaders parse and validate as their passes compose
    /// them, and the build's constants are this crate's.
    #[test]
    fn the_shaders_validate() {
        let build_text = helio_core::shader::resolve_with(
            include_str!("../shaders/light_tree_build.wgsl"),
            &SNIPPETS,
        );
        let module = wgpu::naga::front::wgsl::parse_str(&build_text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&build_text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&build_text)));

        let (_, batch_text) = validation_sources().remove(0);
        let reflected = helio_core::shader::reflection::reflect_entry(&batch_text, "sample_batch")
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(reflected.iter().any(|b| b.group == 0));
        assert!(reflected.iter().any(|b| b.group == 1));

        let build = include_str!("../shaders/light_tree_build.wgsl");
        assert!(build.contains(&format!("const TREE_LEVELS: u32 = {TREE_LEVELS}u;")));
        assert!(build.contains(&format!("const APPLY_ARGS: u32 = {APPLY_ARGS}u;")));
        assert!(build.contains(&format!("const SCATTER_ARGS: u32 = {SCATTER_ARGS}u;")));
        assert!(build.contains(&format!("const LEVEL_ARGS: u32 = {LEVEL_ARGS}u;")));
        assert_eq!(std::mem::size_of::<Params>(), 32);
    }
}
