use crate::graph::executor::{format_bpp, format_name};
use crate::graph::resource::GraphTexturePool;
use crate::graph::{PipelineFormatCache, TransientBufferPool};
use crate::{
    PassContext, PrepareContext, Profiler, RenderFrameStorage, RenderPass, Result, SceneInput,
};
use std::any::TypeId;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::binding::SceneColumn;
use super::finish::{EncoderFinisher, FinishedCommands};
use super::ports::{
    BindError, Bindings, ColumnId, ColumnType, Direction, PortDecl, RunSet, Source, StandInReport,
};
use super::resource_lifetime::{pass_uses, ResourceLifetime};
use super::scheduling::{compute_parallel_layers, CachedPass};
use super::slots::{Demands, PassIo, PassRead, PortMap, Slot};
use super::stepping;
use super::transient_pool::TransientKey;
use super::{DebugPassInfo, DebugResourceInfo, FrameDebugData};
use crate::context::DescriptorContext;

/// Per-frame vectors reused across successful frames. They are drained before
/// they go back to the graph, so they keep capacity, never command buffers or
/// resources; a frame that fails drops its own.
#[derive(Default)]
struct FrameScratch {
    compute: Vec<wgpu::CommandBuffer>,
    graphics: Vec<FinishedCommands>,
    segment_passes: Vec<&'static str>,
}

/// How long `CommandEncoder::finish` took for one run of passes, recorded
/// when [`RenderGraph::set_finish_breakdown`] is on.
///
/// wgpu does its validation and encoding in `finish`, so its cost follows the
/// number of commands recorded; passes draw on raw `wgpu` passes the graph
/// cannot count, so this measures that cost per pass directly instead
/// (Pulsar-Native#813). Passes fused into one render-pass chain cannot be
/// split, so they share a segment.
#[derive(Clone, Debug)]
pub struct FinishSegment {
    /// The passes recorded into this segment, in graph order.
    pub passes: Vec<&'static str>,
    pub compute: std::time::Duration,
    pub graphics: std::time::Duration,
}

/// Environment variable that turns [`FinishSegment`] recording on for every
/// graph built, including ones rebuilt after a resize or settings change.
const FINISH_BREAKDOWN_ENV: &str = "HELIO_FINISH_BREAKDOWN";

/// Recording time (summed pass `execute` spans) after which the graphics
/// encoder is cut into a new segment. wgpu's `finish` costs several times
/// what recording the same commands did: small segments spread that over the
/// finish threads. Hosts set it ([`RenderGraph::set_finish_segment_budget`]).
const DEFAULT_FINISH_SEGMENT_BUDGET: std::time::Duration = std::time::Duration::from_micros(100);

/// Threads of a graph's own [`EncoderFinisher`], when nobody gives it the
/// frame's ([`RenderGraph::set_finisher`]).
const DEFAULT_FINISH_WORKERS: usize = 4;

pub struct RenderGraph {
    /// The scheduled passes: the members of the current frame, in build
    /// order. Everything per pass (pipelines, caches, chains) is indexed by
    /// position in this list.
    pub(crate) passes: Vec<Box<dyn RenderPass>>,
    /// Build-order slot of each scheduled pass, so a repartition can merge
    /// members and dormant passes back into build order.
    pub(crate) member_slots: Vec<usize>,
    /// Passes that are not members of the frame (see
    /// [`RenderPass::is_member`]), with their build-order slots.
    pub(crate) dormant: Vec<(usize, Box<dyn RenderPass>)>,
    next_slot: usize,
    /// The gate of each build-order slot's pass, if it was added under one
    /// ([`Self::set_member_gate`]).
    member_gates: Vec<Option<crate::graph::MemberGate>>,
    /// Per build-order slot, what added the pass ([`Self::set_origin`]).
    origins: Vec<Option<Arc<str>>>,
    current_origin: Option<Arc<str>>,
    /// The video-memory owner each pass was built under (`crate::vram`), by
    /// the pass's address, which stays put while the box moves between
    /// `passes` and `dormant`. Its `prepare` and `execute` run in it.
    pass_owners: HashMap<usize, &'static str>,
    /// The gate passes added now are put under.
    current_gate: Option<crate::graph::MemberGate>,
    /// Per build-order slot, the gate asked once the groups are settled
    /// ([`Self::set_follower_gate`]).
    follower_gates: Vec<Option<crate::graph::MemberGate>>,
    current_follower_gate: Option<crate::graph::MemberGate>,
    /// The groups follower gates read ([`Self::member_group`]).
    member_groups: Vec<crate::graph::MemberGroup>,
    /// Per-frame membership answers, kept to avoid an allocation a frame.
    membership_scratch: Vec<bool>,
    /// The readers behind [`SceneContent`](crate::graph::SceneContent).
    scene_rows: crate::graph::SceneRows,
    profiler: Profiler,
    pub(crate) pool: GraphTexturePool,
    pub(crate) transient_buffers: TransientBufferPool,
    /// Dynamic-rendering pipeline cache shared by every pass's `PassContext`
    /// this frame, keyed by runtime attachment formats. See
    /// [`PipelineFormatCache`] for why a `RefCell` here doesn't violate the
    /// "zero locks in the render path" guarantee.
    pub(crate) pipeline_cache: PipelineFormatCache,
    pub(crate) device: std::sync::Arc<wgpu::Device>,
    pub(crate) internal_w: u32,
    pub(crate) internal_h: u32,
    pub(crate) output_w: u32,
    pub(crate) output_h: u32,
    delta_time: f32,
    /// The frame clock and its advance this frame (`PrepareContext::time`).
    frame_time: f32,
    frame_time_delta: f32,
    owns_device: bool,
    gpu_render_bundles: Vec<Option<wgpu::RenderBundle>>,
    resources_allocated: bool,
    pub(crate) subpass_chains: Vec<std::ops::Range<usize>>,
    pub(crate) parallel_layers: Vec<Vec<usize>>,
    /// Finishes graphics segments while recording continues: the frame's
    /// ([`Self::set_finisher`]), or one of its own made on the first frame.
    finisher: Option<Arc<EncoderFinisher>>,
    /// Recording time after which the graphics encoder is cut into a new
    /// segment for the finish pool.
    finish_segment_budget: std::time::Duration,
    /// Whether to split the encoders at every pass boundary and time each
    /// segment's finish on the render thread instead. Diagnostic only: many
    /// small command buffers cost more in total than a few large ones.
    finish_breakdown_enabled: bool,
    /// The last frame's segments while `finish_breakdown_enabled`.
    finish_breakdown: Vec<FinishSegment>,
    /// `Some` while passes are submitted one at a time
    /// ([`Self::set_pass_stepping`]).
    pass_stepping: Option<stepping::PassStepping>,
    /// Each recorded segment goes to the queue in a submission of its own
    /// ([`Self::set_split_submissions`]).
    split_submissions: bool,
    frame_scratch: FrameScratch,
    chain_membership: Vec<bool>,
    /// Previous frame's chain membership, used to detect which passes changed
    /// so only their bundles (and everything after) need rebuilding.
    prev_chain_membership: Vec<bool>,
    /// Generation counter incremented whenever chain membership changes.
    chain_generation: u64,
    last_bundle_chain_gen: Vec<u64>,
    pub(crate) locked: bool,
    pub(crate) xr_active: bool,
    pass_cache: Vec<Option<CachedPass>>,
    frame_count: u64,
    /// The scene frame this graph last executed: its views' current frame.
    scene_frame: Option<u64>,
    /// The views this graph's passes render ([`crate::view`]), retained per
    /// requesting pass and request key while the pass wants them
    /// ([`Self::free_unwanted_views`]).
    pub(crate) views: HashMap<(&'static str, u64), ViewSlot>,
    /// Builds the graphs of those views (the graph builder's).
    view_source: Option<Arc<dyn crate::ViewGraphSource>>,
    /// View graphs being built off the frame.
    #[cfg(not(target_arch = "wasm32"))]
    view_builds: HashMap<(&'static str, u64), ViewGraphBuild>,
    /// Whether a missing view graph is built in the frame that asks for it
    /// ([`Self::set_blocking_view_builds`]).
    blocking_view_builds: bool,
    /// The frame's views, shared with every view graph this one runs.
    view_frame: Arc<Mutex<crate::view::ViewFrame>>,
    /// What view this graph renders.
    view_description: crate::ViewDescription,
    /// Host command buffers for the next frame's first submission
    /// ([`Self::submit_with_next_frame`]).
    host_work: Vec<FinishedCommands>,
    /// Set by [`set_render_size`](Self::set_render_size) and consumed only
    /// after the first successful frame at the new size. Passes use this
    /// one-frame pulse through [`PrepareContext::resize`] to rebuild resources
    /// that depend on graph-owned texture dimensions.
    pub(crate) resize_pending: bool,
    /// Opaque storage for cross-crate data (e.g. a GraphRebuilder).
    /// Set by graph builders, consumed by the Renderer on construction.
    graph_data: Option<Box<dyn std::any::Any + Send + Sync>>,
    /// Which pass types a graph builder allows to be swapped selectively.
    /// Kept apart from `graph_data` (which holds a single value, the
    /// rebuilder) so a builder can set both. See [`SwapPolicy`].
    swap_policy: Option<crate::graph::SwapPolicy>,
    /// What the graph's build made, for the build of an edited shader to take
    /// over (`shader::reuse`).
    #[cfg(all(feature = "shader-hot-reload", not(target_arch = "wasm32")))]
    built_pipelines: Option<Arc<crate::shader::reuse::BuiltPipelines>>,
    /// The scene derivations the graph's features bring
    /// ([`crate::SceneDerivationFactory`]), taken by the renderer that
    /// installs the graph.
    scene_derivations: Vec<crate::SceneDerivationFactory>,
    /// Scene buffers of drawn geometry the scene's ray tracing does not see,
    /// as the graph's features declared them.
    untraced_geometry: Vec<&'static str>,
    /// Frame inputs features supply ([`Self::add_frame_input_publisher`]).
    pub(crate) frame_input_publishers: Vec<Box<dyn crate::FrameInputPublisher>>,
    /// Executor-owned transient descriptor storage. Passes that build dynamic
    /// attachment slices can retain them here for the duration of a frame.
    pub(crate) frame_storage: RenderFrameStorage,
    /// The frame's buffer writes through the pass contexts
    /// (`PrepareContext::write_buffer`), one upload copied ahead of the
    /// frame's work (`FrameUploads::defer`).
    pub(crate) uploads: crate::upload::FrameUploads,
    /// How far [`crate::gpu_cache::release_late_binds`] has read.
    replaced_seen: u64,

    /// Textures the graph allocated, by column.
    pub(crate) resources: std::collections::BTreeMap<ColumnId, ResourceLifetime>,
    /// The columns and every pass's bindings, in build order.
    pub(crate) table: Bindings,
    pub(crate) node_ids: Vec<String>,
    pub(crate) node_decls: Vec<Vec<PortDecl>>,
    pub(crate) node_blanks: Vec<Vec<Slot>>,
    /// Wiring a graph file gave, and columns a view takes from its requester.
    pub(crate) explicit: Option<Bindings>,
    pub(crate) requester_columns: Vec<(&'static str, ColumnType)>,
    pub(crate) bind_errors: Vec<BindError>,
    /// One per column.
    pub(crate) slots: Vec<Slot>,
    /// Per column, decided at bind: the graph allocates it; a pass offers it.
    pub(crate) allocated: Vec<bool>,
    pub(crate) offered_columns: Vec<bool>,
    /// The members' forwarded outputs.
    pub(crate) forwarded: Vec<ColumnId>,
    /// Which external columns this frame has (reused every frame).
    pub(crate) external: Vec<bool>,
    /// One per member, in `passes` order, with the table restricted to them.
    pub(crate) port_maps: Vec<PortMap>,
    pub(crate) member_table: Bindings,
    pub(crate) publisher_maps: Vec<PortMap>,
    pub(crate) scene_columns: Vec<SceneColumn>,
    /// Which members run, and the external columns that was decided from.
    pub(crate) run: RunSet,
    /// `run` was decided from `external` for the current members.
    pub(crate) run_present: bool,
    pub(crate) failing: super::failing::Failing,
    pub(crate) report: StandInReport,
    /// Per member, the columns to clear before it records.
    pub(crate) clears: Vec<Vec<ColumnId>>,
    demanded: Vec<ColumnId>,
    pub(crate) scene_color_format: wgpu::TextureFormat,
    pub(crate) layer_settings: Vec<(&'static str, u32)>,
}

/// One pass of a graph, as [`RenderGraph::pass_states`] reports it.
#[derive(Clone, Debug)]
pub struct PassState {
    /// The node that added it, when the graph was compiled from a file.
    pub origin: Option<Arc<str>>,
    pub pass: &'static str,
    pub state: RunState,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunState {
    Running,
    /// Turned off: a required input has no producer and no blank.
    Off(super::ports::StandIn),
    /// Left out: it failed frame after frame, with this error.
    Failed(String),
    /// The frame has nothing for it ([`RenderPass::is_member`]).
    NotMember,
}

/// Where a graph holds one of its passes now: in its schedule, or among the
/// passes the scene has nothing for.
#[derive(Clone, Copy)]
pub(crate) enum PassPlace {
    Member(usize),
    Dormant(usize),
}

/// Everything about a pass that the locked schedule was computed from. Two
/// passes with equal interfaces can trade places without re-locking the graph
/// (see [`RenderGraph::swap_passes_from`]).
#[derive(PartialEq)]
struct PassInterface {
    ports: Vec<PortDecl>,
    chain_transparent: bool,
    requires_ray_tracing: bool,
    requires_camera_jitter: bool,
    debug_views: Vec<(&'static str, u32)>,
}

impl PassInterface {
    fn of(pass: &dyn RenderPass) -> Self {
        Self {
            ports: pass.ports().to_vec(),
            chain_transparent: pass.chain_transparent(),
            requires_ray_tracing: pass.requires_ray_tracing(),
            requires_camera_jitter: pass.requires_camera_jitter(),
            debug_views: pass
                .debug_views()
                .iter()
                .map(|view| (view.name, view.debug_mode))
                .collect(),
        }
    }
}

impl RenderGraph {
    pub fn requires_ray_tracing(&self) -> bool {
        self.passes.iter().any(|pass| pass.requires_ray_tracing())
    }

    pub fn new(device: &std::sync::Arc<wgpu::Device>, queue: &wgpu::Queue) -> Self {
        let view_frame = crate::view::ViewFrame::new();
        Self {
            passes: Vec::new(),
            member_slots: Vec::new(),
            dormant: Vec::new(),
            next_slot: 0,
            member_gates: Vec::new(),
            follower_gates: Vec::new(),
            current_follower_gate: None,
            member_groups: Vec::new(),
            origins: Vec::new(),
            current_origin: None,
            pass_owners: HashMap::new(),
            current_gate: None,
            membership_scratch: Vec::new(),
            scene_rows: Default::default(),
            profiler: Profiler::new(device, queue),
            pool: GraphTexturePool::new(),
            transient_buffers: TransientBufferPool::new(),
            pipeline_cache: PipelineFormatCache::with_device(device),
            device: device.clone(),
            internal_w: 0,
            internal_h: 0,
            output_w: 0,
            output_h: 0,
            delta_time: 0.0,
            frame_time: 0.0,
            frame_time_delta: 0.0,
            owns_device: true,
            gpu_render_bundles: Vec::new(),
            resources_allocated: false,
            subpass_chains: Vec::new(),
            parallel_layers: Vec::new(),
            finisher: None,
            finish_segment_budget: DEFAULT_FINISH_SEGMENT_BUDGET,
            finish_breakdown_enabled: std::env::var_os(FINISH_BREAKDOWN_ENV)
                .is_some_and(|value| value != "0"),
            finish_breakdown: Vec::new(),
            pass_stepping: None,
            split_submissions: false,
            frame_scratch: FrameScratch::default(),
            chain_membership: Vec::new(),
            prev_chain_membership: Vec::new(),
            chain_generation: 0,
            last_bundle_chain_gen: Vec::new(),
            locked: false,
            xr_active: false,
            pass_cache: Vec::new(),
            frame_count: 0,
            scene_frame: None,
            views: HashMap::new(),
            view_source: None,
            #[cfg(not(target_arch = "wasm32"))]
            view_builds: HashMap::new(),
            blocking_view_builds: true,
            view_frame: Arc::clone(&view_frame),
            view_description: crate::ViewDescription::PRIMARY,
            host_work: Vec::new(),
            resize_pending: false,
            graph_data: None,
            swap_policy: None,
            #[cfg(all(feature = "shader-hot-reload", not(target_arch = "wasm32")))]
            built_pipelines: None,
            scene_derivations: Vec::new(),
            untraced_geometry: Vec::new(),
            frame_input_publishers: Vec::new(),
            frame_storage: RenderFrameStorage::new(),
            uploads: crate::upload::FrameUploads::new(device, queue, "graph uploads"),
            replaced_seen: 0,
            resources: Default::default(),
            table: Default::default(),
            node_ids: Vec::new(),
            node_decls: Vec::new(),
            node_blanks: Vec::new(),
            explicit: None,
            requester_columns: Vec::new(),
            bind_errors: Vec::new(),
            slots: Vec::new(),
            allocated: Vec::new(),
            offered_columns: Vec::new(),
            forwarded: Vec::new(),
            external: Vec::new(),
            port_maps: Vec::new(),
            member_table: Default::default(),
            publisher_maps: Vec::new(),
            scene_columns: Vec::new(),
            run: Default::default(),
            run_present: false,
            failing: Default::default(),
            report: Default::default(),
            clears: Vec::new(),
            demanded: Vec::new(),
            scene_color_format: wgpu::TextureFormat::Rgba16Float,
            layer_settings: Vec::new(),
        }
    }

    pub fn new_with_external_device(
        device: &std::sync::Arc<wgpu::Device>,
        queue: &wgpu::Queue,
    ) -> Self {
        let mut graph = Self::new(device, queue);
        graph.owns_device = false;
        graph
    }

    pub fn set_delta_time(&mut self, dt: f32) {
        self.delta_time = dt;
    }

    /// Set the frame clock animation reads (`PrepareContext::time`) and how
    /// far it advanced since the previous frame (`time_delta`).
    pub fn set_frame_clock(&mut self, time: f32, delta: f32) {
        self.frame_time = time;
        self.frame_time_delta = delta;
    }

    /// Record how long encoder finishing takes per pass, readable afterwards
    /// from [`Self::finish_breakdown`] and shown in the flamegraph as
    /// `encoder.finish: <passes>` scopes. Also enabled by setting the
    /// `HELIO_FINISH_BREAKDOWN` environment variable. Adds overhead; leave it
    /// off outside profiling.
    pub fn set_finish_breakdown(&mut self, enabled: bool) {
        self.finish_breakdown_enabled = enabled;
        if !enabled {
            self.finish_breakdown.clear();
        }
    }

    /// Submit and wait for each pass on its own, naming the slow ones in the
    /// log: finds the work a GPU timeout comes from. The command buffers go
    /// out in their usual order. Stalls every frame; for diagnosis only.
    pub fn set_pass_stepping(&mut self, enabled: bool) {
        if enabled != self.pass_stepping.is_some() {
            self.pass_stepping = enabled.then(Default::default);
        }
    }

    /// Send the frame to the GPU as one submission per pass (a fused chain
    /// stays whole), in the usual order, without waiting, instead of one
    /// submission for the whole frame. The image is the same. A very heavy
    /// frame then gives the system's GPU timeout many short pieces of work and
    /// not one long one; a single pass is still one piece. Costs a submit a
    /// pass on the CPU. Views the graph renders follow it.
    pub fn set_split_submissions(&mut self, enabled: bool) {
        self.split_submissions = enabled;
    }

    /// How much pass recording goes into each graphics segment handed to the
    /// finish threads. Smaller budgets give more, shorter segments to spread
    /// across threads, at some per-command-buffer submit cost; zero cuts at
    /// every pass boundary outside a fused chain.
    pub fn set_finish_segment_budget(&mut self, budget: std::time::Duration) {
        self.finish_segment_budget = budget;
    }

    /// The threads that finish the frame's encoders. One set serves the whole
    /// frame: the host's work, this graph and the views it renders.
    pub fn set_finisher(&mut self, finisher: Arc<EncoderFinisher>) {
        self.finisher = Some(finisher);
    }

    /// The last frame's per-pass finish cost; empty unless
    /// [`Self::set_finish_breakdown`] is on.
    pub fn finish_breakdown(&self) -> &[FinishSegment] {
        &self.finish_breakdown
    }

    /// Enables the driver-validated persistent pipeline cache. Must be called
    /// before the graph is locked so all recipe construction observes the
    /// same cache object.
    pub fn enable_pipeline_cache_persistence(&mut self, path: impl Into<std::path::PathBuf>) {
        assert!(
            !self.locked,
            "pipeline cache persistence must be configured before lock()"
        );
        self.pipeline_cache = PipelineFormatCache::with_persistent_path(&self.device, path);
    }

    /// Flushes the driver cache blob immediately. `PipelineFormatCache` also
    /// flushes it on graph teardown, but hosts can call this at a safe save
    /// point or during an orderly shutdown.
    pub fn persist_pipeline_cache(&self) -> std::io::Result<()> {
        self.pipeline_cache.persist()
    }

    pub fn with_xr_mode(&mut self, active: bool) -> &mut Self {
        self.xr_active = active;
        // The pool must know *before* `lock()`/`init_transients()` allocates:
        // in XR mode every pool texture is created as a 2-layer array so the
        // passes' D2Array views match the `multiview_mask = 0b11` the executor
        // forces on them.
        self.pool.set_xr_mode(active);
        self
    }

    /// Returns true when at least one pass reconstructs the renderer's
    /// subpixel camera-jitter sequence.
    pub fn requires_camera_jitter(&self) -> bool {
        self.passes.iter().any(|pass| pass.requires_camera_jitter())
    }

    // ── Public API ──────────────────────────────────────────────────────

    /// Store opaque data (e.g. a GraphRebuilder) on the graph so the Renderer
    /// can retrieve it later without the caller having to pass it explicitly.
    pub fn set_graph_data<T: Send + Sync + 'static>(&mut self, data: T) {
        self.graph_data = Some(Box::new(data));
    }

    /// Take the stored opaque data, if it matches type `T`.
    pub fn take_graph_data<T: Send + Sync + 'static>(&mut self) -> Option<T> {
        self.graph_data.take().map(|b| *b.downcast::<T>().unwrap())
    }

    /// Declares which pass types of this graph may be swapped on their own or
    /// together when only some passes need replacing (shader hot reload). A
    /// graph without a policy is always rebuilt whole.
    pub fn set_swap_policy(&mut self, policy: crate::graph::SwapPolicy) {
        self.swap_policy = Some(policy);
    }

    /// Records the scene derivations the graph's features bring, for the
    /// renderer that installs it ([`take_scene_derivations`](Self::take_scene_derivations)).
    pub fn set_scene_derivations(&mut self, derivations: Vec<crate::SceneDerivationFactory>) {
        self.scene_derivations = derivations;
    }

    /// The scene derivations the graph's features bring (once: the renderer
    /// makes each it has not made yet).
    pub fn take_scene_derivations(&mut self) -> Vec<crate::SceneDerivationFactory> {
        std::mem::take(&mut self.scene_derivations)
    }

    /// Records the scene buffers of drawn geometry the scene's ray tracing
    /// does not see (the features' declarations).
    pub fn set_untraced_geometry(&mut self, buffers: Vec<&'static str>) {
        self.untraced_geometry = buffers;
    }

    /// The scene buffers of drawn geometry the scene's ray tracing does not
    /// see: a ray-tracing projection refuses a scene holding their rows.
    pub fn untraced_geometry(&self) -> &[&'static str] {
        &self.untraced_geometry
    }

    /// What this graph's build made (`shader::reuse::recorded`).
    #[cfg(all(feature = "shader-hot-reload", not(target_arch = "wasm32")))]
    pub fn built_pipelines(&self) -> Option<Arc<crate::shader::reuse::BuiltPipelines>> {
        self.built_pipelines.clone()
    }

    /// Sets what this graph's build made; after a swap of its passes, what the
    /// build they came from did.
    #[cfg(all(feature = "shader-hot-reload", not(target_arch = "wasm32")))]
    pub fn set_built_pipelines(
        &mut self,
        built: Option<Arc<crate::shader::reuse::BuiltPipelines>>,
    ) {
        self.built_pipelines = built;
    }

    /// The policy set by [`set_swap_policy`](Self::set_swap_policy), if any.
    pub fn swap_policy(&self) -> Option<&crate::graph::SwapPolicy> {
        self.swap_policy.as_ref()
    }

    /// Identity of every pass, scheduled or dormant, in build order, for
    /// matching this graph's passes against another graph's: which of them are
    /// members depends on the scene, which a graph just built has not seen.
    pub fn pass_identities(&self) -> Vec<crate::graph::PassIdentity> {
        self.build_order()
            .into_iter()
            .map(|at| self.pass_at(at))
            .map(|pass| crate::graph::PassIdentity {
                type_id: pass.as_any().type_id(),
                name: pass.name(),
                type_name: pass.type_name(),
            })
            .collect()
    }

    /// Where each pass is now, in build order.
    pub(crate) fn build_order(&self) -> Vec<PassPlace> {
        let members = self.member_slots.iter().enumerate();
        let dormant = self.dormant.iter().enumerate();
        let mut order: Vec<(usize, PassPlace)> = members
            .map(|(index, slot)| (*slot, PassPlace::Member(index)))
            .chain(dormant.map(|(index, (slot, _))| (*slot, PassPlace::Dormant(index))))
            .collect();
        order.sort_by_key(|(slot, _)| *slot);
        order.into_iter().map(|(_, place)| place).collect()
    }

    pub(crate) fn pass_at(&self, place: PassPlace) -> &dyn RenderPass {
        match place {
            PassPlace::Member(index) => &*self.passes[index],
            PassPlace::Dormant(index) => &*self.dormant[index].1,
        }
    }

    fn pass_at_mut(&mut self, place: PassPlace) -> &mut Box<dyn RenderPass> {
        match place {
            PassPlace::Member(index) => &mut self.passes[index],
            PassPlace::Dormant(index) => &mut self.dormant[index].1,
        }
    }

    /// Has this graph's passes start building what they need to draw what
    /// `drawing` draws, the graph they are about to replace
    /// ([`RenderPass::prewarm`]): the passes of `picks` (`(index in drawing,
    /// index in self)`, in build order), or every pass both graphs have.
    pub fn prewarm(&mut self, drawing: &RenderGraph, picks: Option<&[(usize, usize)]>) {
        let (theirs, ours) = (drawing.build_order(), self.build_order());
        let every: Vec<(usize, usize)>;
        let picks = match picks {
            Some(picks) => picks,
            None => {
                let mut left = drawing.pass_identities();
                let mut at: Vec<usize> = (0..left.len()).collect();
                every = self
                    .pass_identities()
                    .iter()
                    .enumerate()
                    .filter_map(|(new, pass)| {
                        let found = left.iter().position(|old| old == pass)?;
                        left.remove(found);
                        Some((at.remove(found), new))
                    })
                    .collect();
                &every
            }
        };
        let device = self.device.clone();
        for &(live, new) in picks {
            self.pass_at_mut(ours[new])
                .prewarm(&device, drawing.pass_at(theirs[live]));
        }
    }

    /// Whether what [`Self::prewarm`] started is built, waiting for it with
    /// `wait`; why, if something of it does not build.
    pub fn prewarmed(&self, wait: bool) -> std::result::Result<bool, String> {
        let mut warm = true;
        for (_, pass) in self.all_passes() {
            warm &= pass
                .prewarmed(wait)
                .map_err(|reason| format!("{}: {reason}", pass.name()))?;
        }
        Ok(warm)
    }

    /// [`resize`](Self::resize) to `width` x `height` at both resolutions.
    pub fn set_render_size(&mut self, width: u32, height: u32) {
        self.resize(crate::graph::RenderSize::uniform(width, height));
    }

    /// Resizes the graph in place: its textures are reallocated at the new
    /// resolutions and every pass, scheduled or dormant, gets
    /// [`RenderPass::on_resize`]. Passes, pipelines and the schedule are kept,
    /// so a resize costs the textures, not a rebuild.
    pub fn resize(&mut self, size: crate::graph::RenderSize) {
        if self.render_size() == size && self.resources_allocated {
            return;
        }
        let started = std::time::Instant::now();
        let old = self.render_size();
        let replaced = self.pool.textures();
        self.set_size(size);
        // Not for a step of the render scale alone: a pass that cannot run
        // would fail anew, and freeze the picture, at every step.
        if old.output != size.output {
            self.retry_failed();
        }
        self.resize_pending = true;
        // What keeps its shape (the targets at the output's size, on a step of
        // the render scale) keeps its texture and views.
        self.pool.retire();
        if self.locked {
            self.reallocate_textures();
        } else {
            self.allocate_transients();
        }
        self.pool.drop_retired();
        let textures = started.elapsed();
        let device = self.device.clone();
        for pass in self.all_passes_mut() {
            pass.on_resize(&device, size);
        }
        // Passes' caches still hold bind groups over the old targets.
        let old_sizes: Vec<[u32; 2]> = [old.internal, old.output]
            .into_iter()
            .filter(|was| *was != size.internal && *was != size.output)
            .collect();
        let kept = self.pool.textures();
        let replaced: Vec<_> = replaced
            .into_iter()
            .filter(|was| !kept.contains(was))
            .collect();
        crate::gpu_cache::release_replaced(&replaced, &old_sizes);
        let passes = started.elapsed() - textures;
        self.gpu_render_bundles.clear();
        self.rebuild_gpu_render_bundles();
        let elapsed = started.elapsed();
        if elapsed >= std::time::Duration::from_millis(100) {
            log::warn!(
                "[RenderGraph] slow resize to {:?} (output {:?}) took {:.1} ms (textures {:.1} ms,                  pass callbacks {:.1} ms, bundles {:.1} ms)",
                size.internal,
                size.output,
                elapsed.as_secs_f64() * 1000.0,
                textures.as_secs_f64() * 1000.0,
                passes.as_secs_f64() * 1000.0,
                (elapsed - textures - passes).as_secs_f64() * 1000.0,
            );
        }
    }

    fn set_size(&mut self, size: crate::graph::RenderSize) {
        [self.internal_w, self.internal_h] = size.internal;
        [self.output_w, self.output_h] = size.output;
    }

    /// Reallocates the graph textures of a locked graph at its current size,
    /// keeping its chains and passes (the textures' alias groups depend only
    /// on the schedule).
    fn reallocate_textures(&mut self) {
        self.pool.clear();
        self.collect_declarations();
        for rl in self.resources.values_mut() {
            rl.chain_local = self
                .subpass_chains
                .iter()
                .any(|c| c.start <= rl.first_write_pass && rl.last_read_pass < c.end);
        }
        self.assign_chain_aware_alias_groups();
        self.allocate_textures();
        self.resources_allocated = true;
        // Recorded units bind the textures just replaced.
    }

    pub fn init_transients(&mut self, width: u32, height: u32) {
        self.set_size(crate::graph::RenderSize::uniform(width, height));
        self.bind_columns();
        self.allocate_transients();
    }

    /// Allocates the graph textures of a graph that is not locked.
    fn allocate_transients(&mut self) {
        self.pool.clear();
        self.collect_declarations();
        let (writes, reads, _) = self.chain_read_write_sets();
        self.parallel_layers = compute_parallel_layers(&writes, &reads);
        self.allocate_textures();
        self.detect_subpass_chains();
        self.resources_allocated = true;
        self.rebuild_gpu_render_bundles();
    }

    /// Tells each member what is produced before it, then works out the
    /// textures' lifetimes.
    pub(crate) fn collect_declarations(&mut self) {
        self.build_port_maps();
        let mut written: Vec<bool> = self
            .table
            .columns
            .iter()
            .map(|c| c.source != Source::Passes)
            .collect();
        for (pass, map) in self.passes.iter_mut().zip(&self.port_maps) {
            pass.on_schedule(&|port| {
                map.bound
                    .get(port)
                    .copied()
                    .flatten()
                    .is_some_and(|b| written[b.column])
            });
            for (decl, binding) in map.decls.iter().zip(&map.bound) {
                if let Some(binding) = binding {
                    if decl.direction != Direction::Input {
                        written[binding.column] = true;
                    }
                }
            }
        }
        self.build_resource_lifetimes();
    }

    /// Submits `work` ahead of everything the next
    /// [`Self::execute_with_registry`] records, in that frame's own first
    /// submission: a host's small command buffers (a target clear, scene
    /// derivations) cost no submit of their own. Call
    /// [`Self::submit_host_work`] after executing, for a frame that failed.
    pub fn submit_with_next_frame(&mut self, work: impl Into<FinishedCommands>) {
        self.host_work.push(work.into());
    }

    /// Submits what [`Self::submit_with_next_frame`] queued and no frame took.
    pub fn submit_host_work(&mut self, queue: &wgpu::Queue) {
        if !self.host_work.is_empty() {
            queue.submit(self.host_work.drain(..).map(FinishedCommands::wait));
        }
    }

    /// Whether a view graph that does not exist yet is built in the frame
    /// that asks for it (the default: tests and offline tools get their view
    /// in that frame), or off the frame while the requester shows its
    /// fallback. A host that must keep drawing sets `false`: building one
    /// compiles pipelines and can take seconds.
    pub fn set_blocking_view_builds(&mut self, blocking: bool) {
        self.blocking_view_builds = blocking;
    }

    /// Sets what builds the graphs of the views this graph's passes render
    /// ([`crate::view`]): the graph builder's.
    pub fn set_view_source(&mut self, source: Arc<dyn crate::ViewGraphSource>) {
        self.view_source = Some(source);
    }

    /// Sets how many views a frame of this graph may render.
    pub fn set_view_budget(&mut self, budget: crate::ViewBudget) {
        self.view_frame
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .budget = budget;
    }

    /// What view this graph renders ([`crate::ViewDescription`]).
    pub fn view_description(&self) -> crate::ViewDescription {
        self.view_description
    }

    /// The graphs of the views this graph's passes rendered in its last
    /// frame, with the requesting pass, the request key and each one's last
    /// measured GPU time: a view's cost. A retained view not rendered that
    /// frame (its requester skipped it) is not listed.
    pub fn view_graphs(&self) -> Vec<(&'static str, u64, &RenderGraph)> {
        self.views
            .iter()
            .filter(|(_, slot)| Some(slot.rendered_frame) == self.scene_frame)
            .map(|((pass, key), slot)| (*pass, *key, &slot.graph))
            .collect()
    }

    /// Adds a feature's frame-input publisher (see
    /// [`crate::FrameInputPublisher`]): updated and published every frame
    /// before any pass runs. The node adding it also declares what it
    /// publishes ([`Self::declare_external_input`]).
    pub fn add_frame_input_publisher(&mut self, publisher: Box<dyn crate::FrameInputPublisher>) {
        self.frame_input_publishers.push(publisher);
    }

    /// Refreshes every frame-input publisher; the host calls this once a
    /// frame, before [`Self::publish_frame_inputs`].
    pub fn update_frame_inputs(&mut self, ctx: &crate::FrameInputContext<'_>) -> crate::Result<()> {
        for publisher in &mut self.frame_input_publishers {
            let _scope = crate::CpuScope::new(publisher.name());
            publisher.update(ctx)?;
        }
        Ok(())
    }

    pub fn add_pass(&mut self, pass: Box<dyn RenderPass>) {
        assert!(!self.locked, "RenderGraph: cannot add_pass() after lock()");
        if let Some(table) = &mut self.explicit {
            table.ports.push(vec![None; pass.ports().len()]);
        }
        // The owner the pass is built under (its node's, `crate::vram`), or the
        // renderer's when it is added outside any.
        let owner =
            crate::vram::current().map_or(crate::vram::HELIO, |owner| crate::vram::intern(&owner));
        self.pass_owners.insert(pass_key(&*pass), owner);
        self.passes.push(pass);
        self.member_slots.push(self.next_slot);
        self.member_gates.push(self.current_gate.clone());
        self.follower_gates.push(self.current_follower_gate.clone());
        self.origins.push(self.current_origin.clone());
        self.next_slot += 1;
        self.gpu_render_bundles.push(None);
    }

    /// Puts the passes added from now on under `gate` (none: no gate) and
    /// returns the gate they were put under before: a pass under a gate is a
    /// member only while the gate is open and the pass is one
    /// ([`RenderPass::is_member`]); while it is closed the pass is not asked,
    /// prepared, executed or given textures (module docs of
    /// [`MemberGate`](crate::graph::MemberGate)).
    pub fn set_member_gate(
        &mut self,
        gate: Option<crate::graph::MemberGate>,
    ) -> Option<crate::graph::MemberGate> {
        std::mem::replace(&mut self.current_gate, gate)
    }

    /// A group whose passes the graph tells apart from the rest: count the
    /// passes in it as they are added ([`MemberGroup::count`]).
    ///
    /// [`MemberGroup::count`]: crate::graph::MemberGroup::count
    pub fn member_group(&mut self) -> crate::graph::MemberGroup {
        let group = crate::graph::MemberGroup::default();
        self.member_groups.push(group.clone());
        group
    }

    /// Puts the passes added from now on under `gate` beside their member gate
    /// ([`Self::set_member_gate`]), and returns the one before. It is asked
    /// after every pass without one was, so it may read this frame's
    /// [`MemberGroup`](crate::graph::MemberGroup)s. A pass under one is counted
    /// in no group.
    pub fn set_follower_gate(
        &mut self,
        gate: Option<crate::graph::MemberGate>,
    ) -> Option<crate::graph::MemberGate> {
        std::mem::replace(&mut self.current_follower_gate, gate)
    }

    /// The gate passes added now are put under ([`Self::set_member_gate`]).
    pub fn member_gate(&self) -> Option<crate::graph::MemberGate> {
        self.current_gate.clone()
    }

    /// Append a pass to a graph that may already be locked, for passes that
    /// only exist once something has happened at runtime (a finished bake).
    /// A locked graph is relocked like [`Self::replace_pass_at`] does, so
    /// the schedule and resource declarations include the new pass.
    pub fn add_pass_live(&mut self, pass: Box<dyn RenderPass>) {
        if !self.locked {
            self.add_pass(pass);
            return;
        }
        self.locked = false;
        self.add_pass(pass);
        self.gpu_render_bundles.clear();
        self.pass_cache.clear();
        let size = self.render_size();
        if let Some(pass) = self.passes.last_mut() {
            pass.on_resize(&self.device, size);
        }
        self.bind_columns();
        self.schedule();
        self.resize_pending = true;
    }

    /// Every pass with its build-order slot: the scheduled ones, then the
    /// dormant ones.
    fn all_passes(&self) -> impl Iterator<Item = (usize, &Box<dyn RenderPass>)> {
        self.member_slots
            .iter()
            .copied()
            .zip(self.passes.iter())
            .chain(self.dormant.iter().map(|(slot, pass)| (*slot, pass)))
    }

    fn all_passes_mut(&mut self) -> impl Iterator<Item = &mut Box<dyn RenderPass>> {
        self.passes
            .iter_mut()
            .chain(self.dormant.iter_mut().map(|(_, pass)| pass))
    }

    /// The most frames any pass keeps improving after a change
    /// ([`RenderPass::settling_frames`]).
    pub fn settling_frames(&self) -> u32 {
        self.all_passes()
            .map(|(_, pass)| pass.settling_frames())
            .max()
            .unwrap_or(0)
    }

    /// The most frames a still capture draws before the one it keeps
    /// ([`RenderPass::capture_settling_frames`]).
    pub fn capture_settling_frames(&self) -> u32 {
        self.all_passes()
            .map(|(_, pass)| pass.capture_settling_frames())
            .max()
            .unwrap_or(0)
    }

    /// Whether any pass needs more frames ([`RenderPass::needs_frame`]).
    pub fn needs_frame(&self) -> bool {
        self.all_passes().any(|(_, pass)| pass.needs_frame()) || self.awaits_view_graphs()
    }

    /// Whether a view graph is being built, or is built and was asked for in
    /// the last frame: frames keep coming until it renders.
    fn awaits_view_graphs(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let building = self.view_builds.values().any(|build| {
                build.graph.is_pending()
                    || (matches!(build.graph.ready(), Some(Ok(_)))
                        && Some(build.requested_frame) == self.scene_frame)
            });
            if building {
                return true;
            }
        }
        self.views
            .values()
            .any(|slot| slot.graph.awaits_view_graphs())
    }

    /// Frees the view graphs no pass of this frame wants any more
    /// ([`RenderPass::retains_view`]): each is a whole graph with its own
    /// targets, and declares its passes' demands every frame.
    fn free_unwanted_views(&mut self) {
        let passes = &self.passes;
        let wanted = |(requester, key): &(&'static str, u64)| {
            passes
                .iter()
                .any(|pass| pass.name() == *requester && pass.retains_view(*key))
        };
        self.views.retain(|key, _| wanted(key));
        #[cfg(not(target_arch = "wasm32"))]
        self.view_builds.retain(|key, _| wanted(key));
    }

    /// Takes `buffer`, which the frame's pool dropped, out of every column it
    /// was last given to, a view's copies of them included. A column no pass
    /// writes any more would keep its memory.
    fn forget_buffer(&mut self, buffer: &wgpu::Buffer) {
        for slot in &mut self.slots {
            if slot.buffer.as_ref() == Some(buffer) {
                slot.buffer = None;
            }
        }
        for view in self.views.values_mut() {
            view.graph.forget_buffer(buffer);
        }
    }

    /// Every pass's diagnostics line ([`RenderPass::diagnostics`]).
    pub fn diagnostics(&self) -> Vec<String> {
        let views = self.all_passes().flat_map(|(_, pass)| {
            let owner = pass_owner(&self.pass_owners, &**pass);
            pass.debug_views()
                .iter()
                .map(move |view| (owner, pass.name(), view))
        });
        self.all_passes()
            .filter_map(|(_, pass)| pass.diagnostics())
            .chain(debug_view_conflicts(views))
            .collect()
    }

    /// Passes added from now on came from `origin`, a graph file's node, so
    /// that [`Self::pass_states`] can report them under it.
    pub fn set_origin(&mut self, origin: Option<&str>) {
        self.current_origin = origin.map(Arc::from);
    }

    /// Every pass in build order, with where it came from and whether it ran
    /// in the last frame: what an editor shows on its nodes. `pass` is also
    /// the name its CPU and GPU times are recorded under.
    pub fn pass_states(&self) -> Vec<PassState> {
        let slot_of = |place: PassPlace| match place {
            PassPlace::Member(index) => self.member_slots[index],
            PassPlace::Dormant(index) => self.dormant[index].0,
        };
        self.build_order()
            .into_iter()
            .map(|place| {
                let slot = slot_of(place);
                let state = match place {
                    PassPlace::Dormant(_) => RunState::NotMember,
                    PassPlace::Member(_) => match self.failing.why(slot) {
                        Some(why) => RunState::Failed(why.to_owned()),
                        None => self
                            .run
                            .off
                            .iter()
                            .find(|off| self.node_ids.get(slot) == Some(&off.node))
                            .map_or(RunState::Running, |off| RunState::Off(off.clone())),
                    },
                };
                PassState {
                    origin: self.origins.get(slot).cloned().flatten(),
                    pass: self.pass_at(place).name(),
                    state,
                }
            })
            .collect()
    }

    /// Number of passes that are not members of the current frame.
    pub fn dormant_count(&self) -> usize {
        self.dormant.len()
    }

    /// Names of the scheduled passes, in execution order.
    pub fn member_names(&self) -> Vec<&'static str> {
        self.passes.iter().map(|pass| pass.name()).collect()
    }

    /// Preserve opt-in streaming state when rebuilding a graph on this device.
    /// New pass configuration and graph resources remain authoritative.
    /// Dormant passes inherit too, from scheduled or dormant predecessors.
    pub fn inherit_persistent_state(&mut self, previous: &mut RenderGraph) {
        let size = self.render_size();
        let device = self.device.clone();
        let mut used = std::collections::HashSet::new();
        let mut olds: Vec<&mut Box<dyn RenderPass>> = previous.all_passes_mut().collect();
        for pass in self.all_passes_mut() {
            for (index, old) in olds.iter_mut().enumerate() {
                if !used.contains(&index)
                    && pass.name() == old.name()
                    && pass.as_any().type_id() == old.as_any().type_id()
                    && pass.inherit_persistent_state(&mut ***old)
                {
                    used.insert(index);
                    pass.on_resize(&device, size);
                    break;
                }
            }
        }
        drop(olds);

        // Same scene: start with the members the old graph had, and its row
        // readers, rather than a readback later.
        self.scene_rows = std::mem::take(&mut previous.scene_rows);
        let members: Vec<(TypeId, &'static str)> = previous
            .passes
            .iter()
            .map(|pass| (pass.as_any().type_id(), pass.name()))
            .collect();
        let join: Vec<bool> = self
            .dormant
            .iter()
            .map(|(_, pass)| members.contains(&(pass.as_any().type_id(), pass.name())))
            .collect();
        if join.contains(&true) {
            let stay = vec![true; self.passes.len()];
            self.repartition(&stay, &join, true);
            if self.locked {
                self.reschedule_members();
            }
        }
    }

    /// The graph's current resolutions.
    pub fn render_size(&self) -> crate::graph::RenderSize {
        crate::graph::RenderSize::new(
            [self.internal_w, self.internal_h],
            [self.output_w, self.output_h],
        )
    }

    /// Whether this graph has completed [`Self::lock`] and can execute.
    pub fn is_locked(&self) -> bool {
        self.locked
    }

    /// Find the index of the first pass whose [`RenderPass::name`] is `name`.
    pub fn pass_index_named(&self, name: &str) -> Option<usize> {
        self.passes.iter().position(|p| p.name() == name)
    }

    /// Propagate a game/editor-mode toggle to every pass via
    /// `RenderPass::set_editor_mode` — a plain virtual dispatch, no downcasting,
    /// so this works without the graph (or its caller) knowing which concrete
    /// pass types actually care. See that trait method's docs for why callers
    /// should call this every frame rather than only on the transition.
    pub fn set_editor_mode(&mut self, enabled: bool) {
        for pass in self.all_passes_mut() {
            pass.set_editor_mode(enabled);
        }
    }

    /// Broadcast generic per-frame projection inputs to every pass.
    ///
    /// Passes interpret only the fields they own; the graph and renderer
    /// facade never downcast into concrete pass implementations.
    pub fn set_frame_inputs(&mut self, inputs: &crate::RenderFrameInputs<'_>) {
        for pass in self.all_passes_mut() {
            pass.set_frame_inputs(inputs);
        }
    }

    /// Publish pass-owned resources required before the first pass executes.
    ///
    /// These resources are borrowed from graph-owned pass state and therefore
    /// need the same narrowly-scoped lifetime extension used by the executor's
    /// output publication path. The graph remains the sole owner of this
    /// bridge; callers only receive the typed registry view.
    /// Whether a pass overwrites every pixel of the frame target before
    /// anything reads it (see [`RenderPass::initializes_target`]), so the
    /// host need not clear the target first.
    pub fn initializes_target(&self) -> bool {
        self.port_maps.iter().any(|map| {
            map.decls
                .iter()
                .any(|d| d.column == "target" && d.direction == Direction::Output)
        })
    }

    /// Replace the pass at `index` with a new one.
    ///
    /// On a locked graph this re-locks it, which recreates every pooled
    /// texture and the reflected pipelines of every pass; only the replaced
    /// pass gets `on_resize`. Callers that need the rest of the graph left
    /// exactly as it is (shader hot reload) use
    /// [`swap_passes_from`](Self::swap_passes_from) instead.
    pub fn replace_pass_at(&mut self, index: usize, pass: Box<dyn RenderPass>) {
        if index < self.passes.len() {
            // Pipelines in the cache are keyed by pass name, so neither the
            // old nor the new pass may be handed the other's.
            self.pipeline_cache
                .invalidate_pass(self.passes[index].name());
            self.pipeline_cache.invalidate_pass(pass.name());
            self.passes[index] = pass;
            // Replacing one type can also expose a later instance of the old
            // type. Rebuild the first-instance map rather than patching one key.
            if let Some(table) = &mut self.explicit {
                let node = self.member_slots[index];
                table.ports[node].resize(self.passes[index].ports().len(), None);
            }
            // The replacement can publish different resources to later passes.
            // Chain membership alone cannot detect stale dependent bundles.
            self.gpu_render_bundles.clear();
            self.pass_cache.clear();
            let size = self.render_size();
            if self.locked {
                self.passes[index].on_resize(&self.device, size);
                self.locked = false;
                self.bind_columns();
                self.schedule();
                self.resize_pending = true;
            } else if self.resources_allocated {
                self.passes[index].on_resize(&self.device, size);
                self.bind_columns();
                self.allocate_transients();
                self.resize_pending = true;
            }
        }
    }

    /// Checks whether `picks` (`(index in self, index in replacement)`, both in
    /// build order as [`pass_identities`](Self::pass_identities) lists them)
    /// can be swapped in with [`swap_passes_from`](Self::swap_passes_from), without
    /// changing anything. The error says why not.
    ///
    /// A swap leaves the schedule, the pooled textures and every other pass
    /// alone, so it is only sound when the incoming pass has the same shape as
    /// the one it replaces: same type and name, same declared reads, writes,
    /// resources and chaining behaviour. A change of shader text cannot alter
    /// those (they come from Rust code and configuration); one that does is
    /// refused rather than risking a stale schedule.
    pub fn check_swap(
        &self,
        replacement: &RenderGraph,
        picks: &[(usize, usize)],
    ) -> std::result::Result<(), String> {
        if !self.locked || !replacement.locked {
            return Err("a graph is not locked".into());
        }
        if self.gpu_render_bundles.iter().any(Option::is_some) {
            // A prebuilt bundle bakes in pipelines and the bindings earlier
            // passes published; rebuilding it needs the whole schedule.
            return Err("the graph has prebuilt render bundles".into());
        }
        if self.pass_cache.len() != self.passes.len() {
            return Err("the graph's per-pass tables are out of step with its passes".into());
        }
        let (ours, theirs) = (self.build_order(), replacement.build_order());
        let mut seen_live = std::collections::HashSet::new();
        let mut seen_new = std::collections::HashSet::new();
        for &(live, new) in picks {
            if !seen_live.insert(live) || !seen_new.insert(new) {
                return Err("a pass was picked twice".into());
            }
            let (Some(&old), Some(&fresh)) = (ours.get(live), theirs.get(new)) else {
                return Err(format!("pass index {live}/{new} is out of range"));
            };
            let (old, fresh) = (self.pass_at(old), replacement.pass_at(fresh));
            if old.as_any().type_id() != fresh.as_any().type_id() || old.name() != fresh.name() {
                return Err(format!(
                    "pass '{}' is not the same pass as '{}'",
                    old.name(),
                    fresh.name()
                ));
            }
            if PassInterface::of(old) != PassInterface::of(fresh) {
                return Err(format!(
                    "pass '{}' declares different resources or scheduling after the edit",
                    old.name()
                ));
            }
        }
        Ok(())
    }

    /// Moves the passes `picks` selects out of `replacement` into this graph,
    /// leaving every other pass of this graph, its pooled textures and its
    /// schedule untouched.
    ///
    /// Each incoming pass takes over what its predecessor opted to pass on
    /// ([`RenderPass::inherit_persistent_state`]), and goes where its
    /// predecessor was: into the schedule with a reflected pipeline of its own
    /// shader, or among the dormant passes. The graph's pipeline cache entries for the swapped pass are invalidated and its recipes
    /// re-declared from the new instance.
    ///
    /// Validated by [`check_swap`](Self::check_swap) first: on `Err` nothing
    /// has changed and `replacement` is intact. On `Ok`, `replacement` has been
    /// emptied of passes and should be dropped.
    pub fn swap_passes_from(
        &mut self,
        replacement: &mut RenderGraph,
        picks: &[(usize, usize)],
    ) -> std::result::Result<(), String> {
        self.check_swap(replacement, picks)?;

        let ours = self.build_order();
        let mut incoming: Vec<(usize, Option<Box<dyn RenderPass>>)> =
            std::mem::take(&mut replacement.member_slots)
                .into_iter()
                .zip(std::mem::take(&mut replacement.passes))
                .chain(std::mem::take(&mut replacement.dormant))
                .map(|(slot, pass)| (slot, Some(pass)))
                .collect();
        incoming.sort_by_key(|(slot, _)| *slot);
        let (device, size) = (self.device.clone(), self.render_size());
        for &(live, new) in picks {
            let mut fresh = incoming[new]
                .1
                .take()
                .expect("check_swap rejects repeated picks");
            let old = self.pass_at_mut(ours[live]);
            if fresh.inherit_persistent_state(&mut **old) {
                fresh.on_resize(&device, size);
            }
            let name = old.name();
            *old = fresh;
            let slot = match ours[live] {
                PassPlace::Member(index) => self.member_slots[index],
                PassPlace::Dormant(index) => self.dormant[index].0,
            };
            self.origins[slot] = replacement.origins.get(incoming[new].0).cloned().flatten();
            self.pipeline_cache.invalidate_pass(name);
        }
        self.offer_values();
        Ok(())
    }

    /// The debug views of every pass, dormant ones included: a view joins its
    /// pass when it is selected.
    pub fn collect_debug_views(&self) -> Vec<crate::DebugViewDescriptor> {
        self.all_passes()
            .flat_map(|(_, p)| p.debug_views().iter().copied())
            .collect()
    }

    pub fn collect_debug_view_legends(&self) -> Vec<(u32, crate::DebugViewLegend)> {
        self.all_passes()
            .flat_map(|(_, pass)| {
                pass.debug_views().iter().filter_map(|view| {
                    pass.debug_view_legend(view.debug_mode)
                        .map(|legend| (view.debug_mode, legend))
                })
            })
            .collect()
    }

    pub fn collect_debug_view_categories(&self) -> Vec<(u32, &'static str)> {
        self.all_passes()
            .flat_map(|(_, pass)| {
                pass.debug_views()
                    .iter()
                    .map(|view| (view.debug_mode, pass.debug_view_category(view.debug_mode)))
                    .filter(|(_, category)| !category.is_empty())
            })
            .collect()
    }

    /// Propagate a renderer-wide debug mode change to every pass.
    pub fn set_debug_mode(&mut self, mode: u32) {
        let unlit = self
            .all_passes()
            .any(|(_, pass)| pass.debug_view_unlit(mode));
        for pass in self.all_passes_mut() {
            pass.set_debug_mode(mode);
            pass.set_unlit_debug_view(unlit);
        }
    }

    /// Number of passes added so far.
    pub fn pass_count(&self) -> usize {
        self.passes.len()
    }

    /// Estimated bytes of the textures the graph allocates for its passes
    /// (aliased views counted once). A host lists it per renderer; it walks
    /// the pool, so read it now and then, not per frame.
    pub fn texture_bytes(&self) -> u64 {
        self.pool.physical_vram_bytes()
    }

    /// The size passes are prepared and recorded at, set by
    /// [`lock`](Self::lock).
    pub fn internal_size(&self) -> (u32, u32) {
        (self.internal_w, self.internal_h)
    }

    /// Hands each scheduled pass its own GPU time from the latest timing
    /// snapshot ([`RenderPass::set_measured_gpu_ms`]). Returns whether any
    /// pass's output changes, so a host idling between frames knows to draw
    /// one.
    pub fn feed_measured_gpu_times(&mut self) -> bool {
        let times: Vec<(&'static str, f32)> = self
            .profiler
            .timing_snapshot()
            .passes
            .iter()
            .filter_map(|pass| pass.gpu_ms.map(|ms| (pass.name, ms)))
            .collect();
        let mut changed = false;
        for pass in &mut self.passes {
            if let Some(&(_, ms)) = times.iter().find(|(name, _)| *name == pass.name()) {
                changed |= pass.set_measured_gpu_ms(ms);
            }
        }
        changed
    }

    pub fn profiler(&self) -> &Profiler {
        &self.profiler
    }

    /// Mutable profiler access for renderer-owned command buffers that are
    /// submitted outside the graph (for example the target clear).
    pub fn profiler_mut(&mut self) -> &mut Profiler {
        &mut self.profiler
    }

    /// Collect an owned snapshot of all resource and pass data for a debug
    /// overlay or inspector.
    pub fn collect_frame_debug_data(&self) -> FrameDebugData {
        let mut data = FrameDebugData::default();
        data.frame_count = self.frame_count;
        data.delta_time = self.delta_time;

        let mut total_bytes = 0u64;
        let mut alias_groups: HashMap<&str, Vec<ColumnId>> = HashMap::new();

        for (column, rl) in &self.resources {
            let bpp = format_bpp(rl.format);
            let bytes =
                rl.width as u64 * rl.height as u64 * rl.depth_or_array_layers as u64 * bpp as u64
                    / 8;
            total_bytes += bytes;
            let alias = rl.alias_group.as_deref().unwrap_or("-").to_string();
            if rl.alias_group.is_some() {
                alias_groups
                    .entry(rl.alias_group.as_ref().unwrap())
                    .or_default()
                    .push(*column);
            }
            data.resources.push(DebugResourceInfo {
                name: rl.name.clone(),
                width: rl.width,
                height: rl.height,
                layers: rl.depth_or_array_layers,
                format_name: format_name(rl.format).to_string(),
                size_kb: bytes / 1024,
                alias,
                chain_local: rl.chain_local,
                first_write_pass: rl.first_write_pass,
                last_read_pass: rl.last_read_pass,
                kept: rl.retained,
            });
        }
        data.total_vram_kb = total_bytes / 1024;
        data.physical_vram_kb = self.pool.physical_vram_bytes() / 1024;
        data.buffers = self.debug_buffers();

        for (group, members) in &alias_groups {
            let t: u64 = members
                .iter()
                .filter_map(|n| {
                    self.resources.get(n).map(|rl| {
                        let bpp = format_bpp(rl.format);
                        rl.width as u64
                            * rl.height as u64
                            * rl.depth_or_array_layers as u64
                            * bpp as u64
                            / 8
                    })
                })
                .sum();
            let saved = t * (members.len().saturating_sub(1) as u64);
            data.passes.push(DebugPassInfo {
                index: 999,
                name: format!(
                    "alias group '{}': {} members, ~{} KB saved",
                    group,
                    members.len(),
                    saved / 1024
                ),
                kind: String::new(),
                writes: Vec::new(),
                reads: Vec::new(),
                chain_marker: String::new(),
                parallel_layer: 0,
                after: Vec::new(),
            });
        }

        let mut pass_chain: Vec<Option<usize>> = vec![None; self.passes.len()];
        for (ci, chain) in self.subpass_chains.iter().enumerate() {
            for pi in chain.clone() {
                pass_chain[pi] = Some(ci);
            }
        }

        // The last pass so far to write each column.
        let mut writers: HashMap<ColumnId, usize> = HashMap::new();
        for (i, pass) in self.passes.iter().enumerate() {
            let map = &self.port_maps[i];
            let (mut reads, mut writes) = (Vec::new(), Vec::new());
            let (mut written, mut after) = (Vec::new(), Vec::new());
            for (column, decl, previous) in pass_uses(&map.decls, &map.bound, &map.lists) {
                let name = &self.table.columns[column].name;
                if decl.direction != Direction::Output {
                    reads.push(name.clone());
                    if !previous {
                        after.extend(writers.get(&column).copied());
                    }
                }
                if decl.direction != Direction::Input {
                    writes.push(name.clone());
                    written.push(column);
                }
            }
            writers.extend(written.into_iter().map(|column| (column, i)));
            after.sort_unstable();
            after.dedup();
            let r_or_c = if writes.is_empty() { "C" } else { "R" };
            let marker = match pass_chain[i] {
                Some(ci) => {
                    let chain = &self.subpass_chains[ci];
                    if i == chain.start {
                        format!("[{}.{}]", ci, chain.len())
                    } else {
                        format!("|.{}", chain.len())
                    }
                }
                None => String::new(),
            };
            data.passes.push(DebugPassInfo {
                index: i,
                name: pass.name().to_string(),
                kind: r_or_c.to_string(),
                writes,
                reads,
                chain_marker: marker,
                parallel_layer: self
                    .parallel_layers
                    .iter()
                    .position(|layer| layer.contains(&i))
                    .unwrap_or(0),
                after,
            });
        }

        for (ci, chain) in self.subpass_chains.iter().enumerate() {
            let names: Vec<String> = self.passes[chain.start..chain.end]
                .iter()
                .map(|p| p.name().to_string())
                .collect();
            data.subpass_chains
                .push(format!("chain {}: {}", ci, names.join(" → ")));
        }

        data
    }

    /// The last frame's buffer leases, with the scheduled passes that declare
    /// each resource. A lease under a pass's own name has no declaration and
    /// spans the frame.
    fn debug_buffers(&self) -> Vec<crate::graph::executor::DebugBufferInfo> {
        // First writer, last declaring pass and whether last frame's is read.
        let mut uses: HashMap<ColumnId, (Option<usize>, usize, bool)> = HashMap::new();
        for (pass, map) in self.port_maps.iter().enumerate() {
            for (column, decl, previous) in pass_uses(&map.decls, &map.bound, &map.lists) {
                let entry = uses.entry(column).or_default();
                if decl.direction != Direction::Input {
                    entry.0.get_or_insert(pass);
                }
                entry.1 = pass;
                entry.2 |= previous;
            }
        }
        let whole = self.passes.len().saturating_sub(1);
        self.transient_buffers
            .leased()
            .into_iter()
            .map(|lease| {
                let (name, (first, last, kept)) = match lease.key {
                    TransientKey::Column(column) => (
                        self.table.columns[column].name.clone(),
                        uses.get(&column).copied().unwrap_or_default(),
                    ),
                    TransientKey::Scratch(name) => (name.to_owned(), (None, whole, false)),
                };
                crate::graph::executor::DebugBufferInfo {
                    name,
                    size_kb: lease.size / 1024,
                    memory: lease.memory,
                    first_write_pass: first.unwrap_or(0),
                    last_read_pass: last,
                    kept,
                }
            })
            .collect()
    }

    /// Combine the current graph capture with the latest CPU/GPU timing
    /// snapshot into an owned host-facing payload.
    ///
    /// GPU timings are asynchronous; a pass has `None` for a timing that is
    /// not present in the latest completed profiler snapshot.
    pub fn collect_graph_timeline(&self) -> crate::GraphTimelineData {
        let debug = self.collect_frame_debug_data();
        let timing = self.profiler.timing_snapshot();
        let mut timing_by_name = std::collections::HashMap::new();
        for pass in &timing.passes {
            timing_by_name.insert(pass.name, (pass.cpu_ms, pass.gpu_ms));
        }
        let passes = debug
            .passes
            .into_iter()
            .filter(|pass| pass.index < self.passes.len())
            .map(|pass| {
                let (cpu_ms, gpu_ms) = timing_by_name
                    .get(self.passes[pass.index].name())
                    .copied()
                    .unwrap_or((None, None));
                crate::GraphTimelinePass {
                    index: pass.index,
                    name: pass.name,
                    reads: pass.reads,
                    writes: pass.writes,
                    cpu_ms,
                    gpu_ms,
                    parallel_layer: pass.parallel_layer,
                    chain_marker: pass.chain_marker,
                    after: pass.after,
                }
            })
            .collect();
        crate::GraphTimelineData {
            frame_count: debug.frame_count,
            total_vram_kb: debug.total_vram_kb,
            physical_vram_kb: debug.physical_vram_kb,
            passes,
            resources: debug.resources,
            buffers: debug.buffers,
        }
    }

    /// Executes the graph with no host-provided resources. Returns what
    /// [`Self::execute_with_registry`] does.
    ///
    /// A pass's error ends the frame. After a few in a row from one pass, the
    /// graph goes on without it where the others can (`graph::failing`).
    pub fn execute(
        &mut self,
        scene: &dyn SceneInput,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
    ) -> Result<Option<wgpu::SubmissionIndex>> {
        let frame = self.execute_frame(scene, target, depth);
        self.note_frame_end(&frame);
        crate::gpu_cache::release_late_binds(&mut self.replaced_seen);
        frame
    }

    fn execute_frame(
        &mut self,
        scene: &dyn SceneInput,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
    ) -> Result<Option<wgpu::SubmissionIndex>> {
        #[cfg(not(target_arch = "wasm32"))]
        profiling::profile_scope!("RenderGraph::execute");
        #[cfg(not(target_arch = "wasm32"))]
        let setup_scope = profiling::ProfileScope::new_static("RenderGraph: frame setup");
        self.frame_storage.reset();
        for buffer in self.transient_buffers.begin_frame() {
            self.forget_buffer(&buffer);
        }
        assert!(
            self.locked,
            "RenderGraph::execute() requires lock() to be called first"
        );
        self.scene_frame = Some(scene.frame_count());
        self.free_unwanted_views();
        // The frame's captures ([`crate::view`]): the first graph of the
        // frame starts the budget.
        self.view_frame
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .begin(scene.frame_count());
        #[cfg(not(target_arch = "wasm32"))]
        drop(setup_scope);
        #[cfg(not(target_arch = "wasm32"))]
        let members_scope = profiling::ProfileScope::new_static("RenderGraph: update members");
        // The frame's members: passes join and leave with the scene's content
        // before anything of the frame is recorded.
        if self.update_membership(scene) {
            #[cfg(not(target_arch = "wasm32"))]
            profiling::profile_scope!("RenderGraph: reschedule for new members");
            self.reschedule_members();
        }

        #[cfg(not(target_arch = "wasm32"))]
        drop(members_scope);

        // External device owners drive wgpu polling. Consume callbacks from
        // that host cadence before reserving a bounded readback slot for this
        // frame; this never polls or waits.
        #[cfg(not(target_arch = "wasm32"))]
        let timestamps_scope =
            profiling::ProfileScope::new_static("RenderGraph: read pending GPU timestamps");
        if !self.owns_device {
            self.profiler.read_gpu_timestamps_deferred();
        }
        self.profiler.clear_cpu_timings();
        #[cfg(not(target_arch = "wasm32"))]
        drop(timestamps_scope);

        #[cfg(not(target_arch = "wasm32"))]
        let encoders_scope =
            profiling::ProfileScope::new_static("RenderGraph: create command encoders");
        let mut encoder = scene
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Render Graph"),
            });
        let mut compute_encoder =
            scene
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Compute Graph"),
                });
        #[cfg(not(target_arch = "wasm32"))]
        drop(encoders_scope);

        // Compute and graphics are submitted as separate command buffers. Keep
        // their frame spans separate: a timestamp that begins on one encoder
        // and ends on the other includes queue/encoder gaps and is not a GPU
        // work duration.
        self.profiler
            .begin_gpu_pass(&mut compute_encoder, "__graph_compute");
        #[cfg(not(target_arch = "wasm32"))]
        let columns_scope = profiling::ProfileScope::new_static("RenderGraph: begin columns");
        self.begin_columns(scene.scene_buffers(), target, depth);
        #[cfg(not(target_arch = "wasm32"))]
        drop(columns_scope);
        #[cfg(not(target_arch = "wasm32"))]
        let run_set_scope = profiling::ProfileScope::new_static("RenderGraph: decide run set");
        self.decide_run_set();
        #[cfg(not(target_arch = "wasm32"))]
        drop(run_set_scope);
        #[cfg(not(target_arch = "wasm32"))]
        let signature_scope = profiling::ProfileScope::new_static("RenderGraph: scene signature");
        let scene_signature = scene.scene_buffers().content_signature();
        #[cfg(not(target_arch = "wasm32"))]
        drop(signature_scope);
        let resized_this_frame = self.resize_pending;

        let mut chain_rp: Option<std::mem::ManuallyDrop<wgpu::RenderPass<'_>>> = None;
        // Label of the GPU timing span around the open chain, if any; closed
        // wherever `chain_rp` is dropped (see `CachedPass::chain_label`).
        let mut chain_span: Option<&'static str> = None;
        // End the open chain's render pass, then its timing span. The span's
        // end timestamp must come after the pass closes: the encoder accepts
        // no other commands while a render pass is open.
        macro_rules! close_chain {
            () => {
                if let Some(mut rp) = chain_rp.take() {
                    unsafe {
                        std::mem::ManuallyDrop::drop(&mut rp);
                    }
                }
                if let Some(label) = chain_span.take() {
                    self.profiler.end_gpu_pass(&mut encoder, label);
                }
            };
        }
        let mut chain_patch: smallvec::SmallVec<
            [Option<wgpu::RenderPassColorAttachment<'static>>; 8],
        > = smallvec::SmallVec::new();

        // Encoder segments. The graphics encoder is cut at pass boundaries
        // (never inside an open chain) and each cut segment goes straight to
        // the finish pool; the breakdown diagnostic instead cuts both encoders
        // at every boundary and finishes them here, timed. Either way the
        // frame submits all compute, then all graphics, in recording order —
        // the same order as the two whole encoders.
        // Stepping through passes needs the same per-pass segments.
        let finish_breakdown = self.finish_breakdown_enabled || self.pass_stepping.is_some();
        self.finish_breakdown.clear();
        // The segments a mid-frame submission (for views) already sent.
        let mut submitted_segments = 0usize;
        let split_submissions = self.split_submissions;
        // Splitting cuts at every pass.
        let finish_segment_budget = if split_submissions {
            std::time::Duration::ZERO
        } else {
            self.finish_segment_budget
        };
        let finisher = Arc::clone(
            self.finisher
                .get_or_insert_with(|| Arc::new(EncoderFinisher::new(DEFAULT_FINISH_WORKERS))),
        );
        // A device the graph owns is polled on this thread instead, so its
        // readbacks arrive in the frame that polls for them.
        #[cfg(not(target_arch = "wasm32"))]
        if !self.owns_device {
            finisher.retire(&self.device);
        }
        let FrameScratch {
            compute: mut compute_segments,
            graphics: mut graphics_segments,
            mut segment_passes,
        } = std::mem::take(&mut self.frame_scratch);
        let mut segment_recording = std::time::Duration::ZERO;
        let new_encoder = |label: &'static str| {
            scene
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        };
        // The owners of the passes in the open segment, kept for the breakdown.
        let mut segment_owners: Vec<&'static str> = Vec::new();
        // Close the current segment and carry on recording into fresh
        // encoders. Only valid while no chain render pass is open.
        macro_rules! cut_segment {
            () => {
                if !segment_passes.is_empty() {
                    let done_graphics =
                        std::mem::replace(&mut encoder, new_encoder("Render Graph"));
                    let passes = if finish_breakdown {
                        std::mem::take(&mut segment_passes)
                    } else {
                        segment_passes.clear();
                        Vec::new()
                    };
                    if finish_breakdown {
                        let done_compute =
                            std::mem::replace(&mut compute_encoder, new_encoder("Compute Graph"));
                        #[cfg(not(target_arch = "wasm32"))]
                        let _finish_scope = profiling::is_profiling_enabled().then(|| {
                            profiling::ProfileScope::new(format!(
                                "encoder.finish: {}",
                                passes.join(" + ")
                            ))
                        });
                        let _owners = finishing_scopes(&segment_owners);
                        segment_owners.clear();
                        let start = std::time::Instant::now();
                        compute_segments.push(done_compute.finish());
                        let compute = start.elapsed();
                        let start = std::time::Instant::now();
                        graphics_segments.push(done_graphics.finish().into());
                        let graphics = start.elapsed();
                        self.finish_breakdown.push(FinishSegment {
                            passes,
                            compute,
                            graphics,
                        });
                    } else {
                        // Compute is submitted ahead of graphics in the order
                        // it was recorded, so its pieces can be cut too.
                        if split_submissions {
                            let done_compute = std::mem::replace(
                                &mut compute_encoder,
                                new_encoder("Compute Graph"),
                            );
                            let _owner = crate::vram::root_scope(COMPUTE_STREAM);
                            compute_segments.push(done_compute.finish());
                        }
                        graphics_segments
                            .push(finisher.finish_owned(done_graphics, GRAPHICS_STREAM));
                    }
                }
            };
        }
        // Whether this pass boundary should close the current segment.
        let pipelined = !finish_breakdown && cfg!(not(target_arch = "wasm32"));

        self.profiler
            .begin_gpu_pass(&mut encoder, "__graph_graphics");

        #[cfg(not(target_arch = "wasm32"))]
        let demands_scope = profiling::ProfileScope::new_static("RenderGraph: declare demands");
        // Every running pass says what it will use before any prepares.
        self.demanded.clear();
        for (i, pass) in self.passes.iter_mut().enumerate() {
            if !self.run.active[i] {
                continue;
            }
            let map = &self.port_maps[i];
            let plan_ctx = PrepareContext {
                device: scene.device(),
                queue: scene.queue(),
                frame_num: scene.frame_count(),
                camera: scene.camera(),
                camera_data: scene.camera_data(),
                camera_generation: scene.camera_generation(),
                world_origin: scene.world_origin(),
                scene_signature,
                ports: PassRead {
                    slots: &self.slots,
                    map,
                },
                resize: resized_this_frame,
                width: self.internal_w,
                height: self.internal_h,
                display: [self.output_w, self.output_h],
                delta_time: self.delta_time,
                time: self.frame_time,
                time_delta: self.frame_time_delta,
                owns_device: self.owns_device,
                uploads: Some(&self.uploads),
            };
            pass.declare_frame_demands(
                &plan_ctx,
                &mut Demands {
                    columns: &mut self.demanded,
                    map,
                },
            );
        }
        for &column in &self.demanded {
            self.slots[column].demanded = true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        drop(demands_scope);
        let pass_count = self.passes.len();

        {
            macro_rules! prepare_pass {
                ($pass:expr, $pass_index:expr) => {{
                    let _scope = self.profiler.scope($pass.name());
                    let prepare_ctx = PrepareContext {
                        device: scene.device(),
                        queue: scene.queue(),
                        frame_num: scene.frame_count(),
                        camera: scene.camera(),
                        camera_data: scene.camera_data(),
                        camera_generation: scene.camera_generation(),
                        world_origin: scene.world_origin(),
                        scene_signature,
                        ports: PassRead {
                            slots: &self.slots,
                            map: &self.port_maps[$pass_index],
                        },
                        resize: resized_this_frame,
                        width: self.internal_w,
                        height: self.internal_h,
                        display: [self.output_w, self.output_h],
                        delta_time: self.delta_time,
                        time: self.frame_time,
                        time_delta: self.frame_time_delta,
                        owns_device: self.owns_device,
                        uploads: Some(&self.uploads),
                    };
                    #[cfg(not(target_arch = "wasm32"))]
                    let _prepare_scope = profiling::is_profiling_enabled().then(|| {
                        profiling::ProfileScope::new(format!("{}::prepare", $pass.name()))
                    });
                    let _vram_owner =
                        crate::vram::root_scope(pass_owner(&self.pass_owners, &**$pass));
                    $pass.prepare(&prepare_ctx)?;
                }};
            }
            // Encloses every pass's spans: its own time is the graph's work between them
            // (attachment descriptors, chain passes, contexts).
            #[cfg(not(target_arch = "wasm32"))]
            profiling::profile_scope!("RenderGraph: record passes");
            for (pass_index, pass) in self.passes.iter_mut().enumerate() {
                self.failing.now = Some(pass_index);
                // Left out for its errors, or turned off: a required input has no producer and no blank.
                if !self.run.active[pass_index] {
                    if self
                        .pass_cache
                        .get(pass_index)
                        .and_then(|c| c.as_ref())
                        .is_some_and(|c| !c.chain_range.is_empty())
                    {
                        close_chain!();
                    }
                    continue;
                }
                if !self.clears[pass_index].is_empty() {
                    close_chain!();
                    Self::clear_columns(&self.pool, &self.clears[pass_index], &mut encoder);
                }
                // A chain's passes share one render pass on the encoder, so
                // they stay in one segment until it closes. The final pass
                // always starts a segment of its own: the render thread
                // finishes the last segment itself, so keep it small.
                if chain_rp.is_none()
                    && (finish_breakdown
                        || (pipelined
                            && (segment_recording >= finish_segment_budget
                                || pass_index + 1 == pass_count)))
                {
                    cut_segment!();
                    // The new segment has recorded nothing yet (an empty one
                    // was never cut, and recorded nothing either).
                    segment_recording = std::time::Duration::ZERO;
                }
                segment_passes.push(pass.name());
                if finish_breakdown {
                    segment_owners.push(pass_owner(&self.pass_owners, &**pass));
                }
                if let Some(bundle) = &self.gpu_render_bundles[pass_index] {
                    let pass_name = pass.name();
                    let execute_start = std::time::Instant::now();
                    let descriptor_ctx = DescriptorContext {
                        target,
                        ports: PassRead {
                            slots: &self.slots,
                            map: &self.port_maps[pass_index],
                        },
                    };
                    let desc =
                        pass.render_pass_descriptor(&descriptor_ctx, &mut self.frame_storage);
                    if let Some(desc) = desc {
                        self.profiler.begin_gpu_pass(&mut encoder, pass_name);
                        self.profiler
                            .begin_gpu_pass(&mut compute_encoder, pass_name);
                        let mut pass_encoder = crate::profiling::boundary::begin_render_pass(
                            self.profiler.pass_times(),
                            &mut encoder,
                            &desc,
                        );
                        pass_encoder.execute_bundles(std::iter::once(bundle));
                    } else {
                        self.profiler.begin_gpu_pass(&mut encoder, pass_name);
                        self.profiler
                            .begin_gpu_pass(&mut compute_encoder, pass_name);
                        let mut ctx = PassContext {
                            encoder_ptr: &mut encoder as *mut _,
                            queue: scene.queue(),
                            compute_encoder_ptr: std::ptr::addr_of_mut!(compute_encoder),
                            target,
                            camera: scene.camera(),
                            camera_data: scene.camera_data(),
                            camera_generation: scene.camera_generation(),
                            world_origin: scene.world_origin(),
                            scene_signature,
                            profiler: &mut self.profiler,
                            frame_num: scene.frame_count(),
                            width: self.internal_w,
                            height: self.internal_h,
                            display: [self.output_w, self.output_h],
                            device: scene.device(),
                            ports: PassIo {
                                slots: &mut self.slots,
                                map: &self.port_maps[pass_index],
                            },
                            owns_device: self.owns_device,
                            transient_buffers: &self.transient_buffers,
                            subpass_index: 0,
                            subpass_count: 0,
                            active_render_pass: None,
                            active_compute_pass: None,
                            pipeline_cache: &self.pipeline_cache,
                            uploads: &self.uploads,
                            own_commands: None,
                            #[cfg(debug_assertions)]
                            chain_transparent: false,
                        };
                        #[cfg(not(target_arch = "wasm32"))]
                        let _pass_scope = profiling::ProfileScope::new_static(pass.name());
                        let _vram_owner =
                            crate::vram::root_scope(pass_owner(&self.pass_owners, &**pass));
                        pass.execute(&mut ctx)?;
                    }

                    self.profiler.end_gpu_pass(&mut compute_encoder, pass_name);
                    self.profiler.end_gpu_pass(&mut encoder, pass_name);
                    {
                        // Named: a pass's publish is outside its execute scope and was the frame's unnamed time.
                        #[cfg(not(target_arch = "wasm32"))]
                        let _publish_scope = profiling::is_profiling_enabled().then(|| {
                            profiling::ProfileScope::new(format!("{}::publish", pass.name()))
                        });
                        pass.publish(&mut PassIo {
                            slots: &mut self.slots,
                            map: &self.port_maps[pass_index],
                        });
                        Self::mark_written(&mut self.slots, &self.port_maps[pass_index]);
                    }
                    self.transient_buffers.end_pass(pass_index);
                    let recorded = execute_start.elapsed();
                    segment_recording += recorded;
                    self.profiler
                        .record_external_cpu_timing(pass_name, recorded);
                    continue;
                }

                prepare_pass!(pass, pass_index);

                // Views the pass renders ([`crate::view`]). Its own work
                // goes into the graph's encoders; the graph submits what it
                // recorded only when a view actually renders
                // (`GraphViews::flush`), so a pass that renders none this
                // frame costs no extra submission.
                if pass.renders_views() {
                    close_chain!();
                    let mut runner = GraphViews {
                        device: scene.device(),
                        queue: scene.queue(),
                        views: &mut self.views,
                        #[cfg(not(target_arch = "wasm32"))]
                        builds: &mut self.view_builds,
                        blocking: self.blocking_view_builds,
                        source: self.view_source.as_ref(),
                        frame: &self.view_frame,
                        stats: self.profiler.frame_stats().cloned(),
                        requester: pass.name(),
                        finisher: &finisher,
                        step_passes: self.pass_stepping.is_some(),
                        split_submissions,
                        recorded: RecordedStreams {
                            encoder: &mut encoder,
                            compute_encoder: &mut compute_encoder,
                            compute_segments: &mut compute_segments,
                            graphics_segments: &mut graphics_segments,
                            segment_passes: &mut segment_passes,
                            segment_recording: &mut segment_recording,
                            uploads: &self.uploads,
                            host_work: &mut self.host_work,
                            pass_stepping: &mut self.pass_stepping,
                            split_submissions,
                            finish_breakdown: &self.finish_breakdown,
                            submitted_segments: &mut submitted_segments,
                            profiler: &mut self.profiler,
                        },
                    };
                    let mut views = crate::ViewContext {
                        device: scene.device(),
                        queue: scene.queue(),
                        camera: scene.camera(),
                        camera_data: scene.camera_data(),
                        world_origin: scene.world_origin(),
                        scene_buffers: scene.scene_buffers(),
                        ports: PassRead {
                            slots: &self.slots,
                            map: &self.port_maps[pass_index],
                        },
                        columns: &self.table.columns,
                        frame_num: scene.frame_count(),
                        width: self.internal_w,
                        height: self.internal_h,
                        target,
                        depth,
                        description: self.view_description,
                        runner: &mut runner,
                    };
                    // Timed by hand: `runner` holds the profiler, which
                    // times the flush of a view that renders.
                    let views_start = std::time::Instant::now();
                    let rendered = pass.render_views(&mut views);
                    runner
                        .recorded
                        .profiler
                        .record_external_cpu_timing(pass.name(), views_start.elapsed());
                    rendered?;
                }

                // execute()
                let pass_name = pass.name();
                let execute_start = std::time::Instant::now();

                // Migrated path: executor manages render pass (pass implements render_pass_descriptor).
                let descriptor_ctx = DescriptorContext {
                    target,
                    ports: PassRead {
                        slots: &self.slots,
                        map: &self.port_maps[pass_index],
                    },
                };
                let desc = pass.render_pass_descriptor(&descriptor_ctx, &mut self.frame_storage);
                // Which encoders get this pass's own begin/end timestamps.
                let mut timed_main = false;
                let mut timed_compute = false;
                if let Some(desc) = desc {
                    let cache = self.pass_cache.get(pass_index).and_then(|c| c.as_ref());
                    // Chains fuse whether or not GPU timing is on (Helio#298):
                    // a chain is timed as one span around its single hardware
                    // pass, since nothing can be written into the encoder
                    // while that pass is open. Its members keep CPU timings.
                    let is_chained = cache.map_or(false, |c| !c.chain_range.is_empty());
                    if !is_chained {
                        close_chain!();
                        self.profiler.begin_gpu_pass(&mut encoder, pass_name);
                        self.profiler
                            .begin_gpu_pass(&mut compute_encoder, pass_name);
                        timed_main = true;
                        timed_compute = true;
                    }

                    if is_chained {
                        let c = cache.unwrap();
                        if pass_index == c.chain_range.start {
                            self.profiler.begin_gpu_pass(&mut encoder, c.chain_label);
                            chain_span = Some(c.chain_label);
                            chain_patch.clear();
                            chain_patch.extend(desc.color_attachments.iter().enumerate().map(
                                |(i, opt)| {
                                    let mut a = opt.clone();
                                    if let Some(store) = c.store_ops.get(i).copied().flatten() {
                                        if let Some(ref mut att) = a {
                                            att.ops.store = store;
                                        }
                                    }
                                    unsafe {
                                        std::mem::transmute::<
                                            Option<wgpu::RenderPassColorAttachment<'_>>,
                                            Option<wgpu::RenderPassColorAttachment<'static>>,
                                        >(a)
                                    }
                                },
                            ));
                            let chain_desc = wgpu::RenderPassDescriptor {
                                label: desc.label,
                                color_attachments: &chain_patch,
                                depth_stencil_attachment: desc.depth_stencil_attachment,
                                timestamp_writes: desc.timestamp_writes,
                                occlusion_query_set: desc.occlusion_query_set,
                                multiview_mask: if self.xr_active {
                                    Some(std::num::NonZeroU32::new(0b11).unwrap())
                                } else {
                                    desc.multiview_mask
                                },
                            };
                            let rp = unsafe {
                                let enc = &mut *std::ptr::addr_of_mut!(encoder);
                                crate::profiling::boundary::begin_render_pass(
                                    self.profiler.pass_times(),
                                    enc,
                                    &chain_desc,
                                )
                            };
                            chain_rp = Some(std::mem::ManuallyDrop::new(rp));
                        }

                        let mut ctx = PassContext {
                            encoder_ptr: std::ptr::addr_of_mut!(encoder),
                            queue: scene.queue(),
                            compute_encoder_ptr: std::ptr::addr_of_mut!(compute_encoder),
                            target,
                            camera: scene.camera(),
                            camera_data: scene.camera_data(),
                            camera_generation: scene.camera_generation(),
                            world_origin: scene.world_origin(),
                            scene_signature,
                            profiler: &mut self.profiler,
                            frame_num: scene.frame_count(),
                            width: self.internal_w,
                            height: self.internal_h,
                            display: [self.output_w, self.output_h],
                            device: scene.device(),
                            ports: PassIo {
                                slots: &mut self.slots,
                                map: &self.port_maps[pass_index],
                            },
                            owns_device: self.owns_device,
                            transient_buffers: &self.transient_buffers,
                            subpass_index: c.subpass_index,
                            subpass_count: c.subpass_count,
                            active_render_pass: chain_rp
                                .as_mut()
                                .map(|rp| &mut **rp as *mut _ as *mut _),
                            active_compute_pass: None,
                            pipeline_cache: &self.pipeline_cache,
                            uploads: &self.uploads,
                            own_commands: None,
                            #[cfg(debug_assertions)]
                            chain_transparent: false,
                        };
                        #[cfg(not(target_arch = "wasm32"))]
                        let _pass_scope = profiling::ProfileScope::new_static(pass.name());
                        let _vram_owner =
                            crate::vram::root_scope(pass_owner(&self.pass_owners, &**pass));
                        pass.execute(&mut ctx)?;

                        if pass_index + 1 >= c.chain_range.end {
                            close_chain!();
                        }
                    } else {
                        let standalone_atts: Vec<Option<wgpu::RenderPassColorAttachment<'_>>> =
                            desc.color_attachments
                                .iter()
                                .enumerate()
                                .map(|(i, opt)| {
                                    let mut a = opt.clone();
                                    if let Some(store) =
                                        cache.and_then(|c| c.store_ops.get(i).copied()).flatten()
                                    {
                                        if let Some(ref mut att) = a {
                                            att.ops.store = store;
                                        }
                                    }
                                    a
                                })
                                .collect();
                        let standalone_desc = wgpu::RenderPassDescriptor {
                            label: desc.label,
                            color_attachments: &standalone_atts,
                            depth_stencil_attachment: desc.depth_stencil_attachment,
                            timestamp_writes: desc.timestamp_writes,
                            occlusion_query_set: desc.occlusion_query_set,
                            multiview_mask: if self.xr_active {
                                Some(std::num::NonZeroU32::new(0b11).unwrap())
                            } else {
                                desc.multiview_mask
                            },
                        };

                        let mut rp = unsafe {
                            let enc = &mut *std::ptr::addr_of_mut!(encoder);
                            crate::profiling::boundary::begin_render_pass(
                                self.profiler.pass_times(),
                                enc,
                                &standalone_desc,
                            )
                        };
                        // The views borrow the slots the pass publishes into.
                        drop(standalone_atts);
                        {
                            let mut ctx = PassContext {
                                encoder_ptr: std::ptr::addr_of_mut!(encoder),
                                queue: scene.queue(),
                                compute_encoder_ptr: std::ptr::addr_of_mut!(compute_encoder),
                                target,
                                camera: scene.camera(),
                                camera_data: scene.camera_data(),
                                camera_generation: scene.camera_generation(),
                                world_origin: scene.world_origin(),
                                scene_signature,
                                profiler: &mut self.profiler,
                                frame_num: scene.frame_count(),
                                width: self.internal_w,
                                height: self.internal_h,
                                display: [self.output_w, self.output_h],
                                device: scene.device(),
                                ports: PassIo {
                                    slots: &mut self.slots,
                                    map: &self.port_maps[pass_index],
                                },
                                owns_device: self.owns_device,
                                transient_buffers: &self.transient_buffers,
                                subpass_index: 0,
                                subpass_count: 0,
                                active_render_pass: Some(&mut rp as *mut _ as *mut _),
                                active_compute_pass: None,
                                pipeline_cache: &self.pipeline_cache,
                                uploads: &self.uploads,
                                own_commands: None,
                                #[cfg(debug_assertions)]
                                chain_transparent: false,
                            };
                            #[cfg(not(target_arch = "wasm32"))]
                            let _pass_scope = profiling::ProfileScope::new_static(pass.name());
                            let _vram_owner =
                                crate::vram::root_scope(pass_owner(&self.pass_owners, &**pass));
                            pass.execute(&mut ctx)?;
                        }
                    }
                } else {
                    let bridged = self
                        .chain_membership
                        .get(pass_index)
                        .copied()
                        .unwrap_or(false)
                        && pass.chain_transparent();
                    if bridged {
                        // Inside an open chain: the main encoder is locked by
                        // the chain's render pass, and a chain-transparent
                        // pass only records on the compute encoder anyway.
                        self.profiler
                            .begin_gpu_pass(&mut compute_encoder, pass_name);
                        timed_compute = true;
                    } else {
                        close_chain!();
                        self.profiler.begin_gpu_pass(&mut encoder, pass_name);
                        self.profiler
                            .begin_gpu_pass(&mut compute_encoder, pass_name);
                        timed_main = true;
                        timed_compute = true;
                    }

                    let mut ctx = PassContext {
                        encoder_ptr: std::ptr::addr_of_mut!(encoder),
                        queue: scene.queue(),
                        compute_encoder_ptr: std::ptr::addr_of_mut!(compute_encoder),
                        target,
                        camera: scene.camera(),
                        camera_data: scene.camera_data(),
                        camera_generation: scene.camera_generation(),
                        world_origin: scene.world_origin(),
                        scene_signature,
                        profiler: &mut self.profiler,
                        frame_num: scene.frame_count(),
                        width: self.internal_w,
                        height: self.internal_h,
                        display: [self.output_w, self.output_h],
                        device: scene.device(),
                        ports: PassIo {
                            slots: &mut self.slots,
                            map: &self.port_maps[pass_index],
                        },
                        owns_device: self.owns_device,
                        transient_buffers: &self.transient_buffers,
                        subpass_index: 0,
                        subpass_count: 0,
                        active_render_pass: None,
                        active_compute_pass: None,
                        pipeline_cache: &self.pipeline_cache,
                        uploads: &self.uploads,
                        own_commands: (!bridged).then(Vec::new),
                        #[cfg(debug_assertions)]
                        chain_transparent: bridged,
                    };
                    #[cfg(not(target_arch = "wasm32"))]
                    let _pass_scope = profiling::ProfileScope::new_static(pass.name());
                    let _vram_owner =
                        crate::vram::root_scope(pass_owner(&self.pass_owners, &**pass));
                    pass.execute(&mut ctx)?;
                    let own_commands = ctx.own_commands.take().unwrap_or_default();
                    if !own_commands.is_empty() {
                        cut_segment!();
                        if finish_breakdown {
                            // A segment of both streams, as every other.
                            compute_segments.push(new_encoder("Compute Graph").finish());
                            self.finish_breakdown.push(FinishSegment {
                                passes: vec![pass_name],
                                compute: std::time::Duration::ZERO,
                                graphics: std::time::Duration::ZERO,
                            });
                        }
                        graphics_segments
                            .extend(own_commands.into_iter().map(FinishedCommands::from));
                    }
                }

                // execute() may record raw commands on either encoder even
                // without a render-pass descriptor. Close the nested scopes
                // in reverse order; the profiler sums both stream durations.
                if timed_compute {
                    self.profiler.end_gpu_pass(&mut compute_encoder, pass_name);
                }
                if timed_main {
                    self.profiler.end_gpu_pass(&mut encoder, pass_name);
                }

                {
                    // Named: a pass's publish is outside its execute scope and was the frame's unnamed time.

                    #[cfg(not(target_arch = "wasm32"))]
                    let _publish_scope = profiling::is_profiling_enabled()
                        .then(|| profiling::ProfileScope::new(format!("{}::publish", pass.name())));

                    pass.publish(&mut PassIo {
                        slots: &mut self.slots,
                        map: &self.port_maps[pass_index],
                    });
                    Self::mark_written(&mut self.slots, &self.port_maps[pass_index]);
                }
                self.transient_buffers.end_pass(pass_index);
                let recorded = execute_start.elapsed();
                segment_recording += recorded;
                self.profiler
                    .record_external_cpu_timing(pass_name, recorded);
            }
        }

        close_chain!();
        self.profiler.end_gpu_pass(&mut encoder, "__graph_graphics");
        self.profiler
            .end_gpu_pass(&mut compute_encoder, "__graph_compute");
        // The passes' writes, copied ahead of everything (as queue writes).
        // Recorded before the resolve, which takes their timestamps too.
        let deferred = {
            #[cfg(not(target_arch = "wasm32"))]
            profiling::profile_scope!("RenderGraph: record deferred uploads");
            self.uploads
                .record_deferred(scene.device(), Some(&mut self.profiler))
        };
        // Resolve after the final graphics timestamp, not before graphics runs.
        self.profiler
            .resolve_gpu_queries(&mut encoder, self.frame_count);
        // The breakdown times the last pass's segment on its own; it carries
        // the graph's closing timestamps and query resolve.
        if finish_breakdown {
            cut_segment!();
        }
        let finish_start = std::time::Instant::now();
        let command_buffers = {
            // Finishing runs wgpu's full command validation and encoding.
            #[cfg(not(target_arch = "wasm32"))]
            profiling::profile_scope!("RenderGraph: encoder.finish");
            // The compute encoder is small; a finish thread takes it while this
            // one finishes the last graphics segment.
            let compute_last = finisher.finish_owned(compute_encoder, COMPUTE_STREAM);
            let graphics_last = {
                #[cfg(not(target_arch = "wasm32"))]
                profiling::profile_scope!("RenderGraph: graphics encoder.finish (last segment)");
                let _owner = crate::vram::root_scope(GRAPHICS_STREAM);
                encoder.finish()
            };
            #[cfg(not(target_arch = "wasm32"))]
            profiling::profile_scope!("RenderGraph: wait for encoder-finish threads");
            let mut command_buffers = compute_segments;
            command_buffers.push(compute_last.wait());
            command_buffers.extend(graphics_segments.drain(..).map(FinishedCommands::wait));
            command_buffers.push(graphics_last);
            command_buffers
        };
        self.profiler
            .record_external_cpu_timing(crate::profiling::FINISH_SCOPE, finish_start.elapsed());
        let mut command_buffers = command_buffers;
        let mut uploads_recorded = false;
        if let Some(uploads) = deferred {
            command_buffers.insert(0, uploads);
            uploads_recorded = true;
        }
        let host_buffers = self.host_work.len();
        command_buffers.splice(0..0, self.host_work.drain(..).map(FinishedCommands::wait));
        let submit_start = std::time::Instant::now();
        let submission_index = {
            #[cfg(not(target_arch = "wasm32"))]
            profiling::profile_scope!("RenderGraph: queue.submit (graph)");
            if let Some(stepping) = &mut self.pass_stepping {
                let segments = &self.finish_breakdown[submitted_segments..];
                let labels = std::iter::repeat_n("host work".to_owned(), host_buffers)
                    .chain(uploads_recorded.then(|| "graph uploads".to_owned()))
                    .chain(stepping::stream_labels(segments, "compute", "end of frame"))
                    .chain(stepping::stream_labels(
                        segments,
                        "graphics",
                        "end of frame",
                    ))
                    .collect();
                stepping.wait_for_earlier_work(scene.device());
                let index = stepping.submit(
                    scene.device(),
                    scene.queue(),
                    labels,
                    command_buffers.drain(..),
                );
                stepping.end_frame();
                index
            } else {
                submit_buffers(scene.queue(), split_submissions, &mut command_buffers)
            }
        };
        self.profiler
            .record_external_cpu_timing(crate::profiling::SUBMIT_SCOPE, submit_start.elapsed());
        segment_passes.clear();
        self.frame_scratch = FrameScratch {
            compute: command_buffers,
            graphics: graphics_segments,
            segment_passes,
        };
        {
            #[cfg(not(target_arch = "wasm32"))]
            profiling::profile_scope!("RenderGraph: upload::finish_frame");
            crate::upload::finish_frame();
            self.uploads.end_frame();
        }

        #[cfg(not(target_arch = "wasm32"))]
        let readback_scope =
            profiling::ProfileScope::new_static("RenderGraph: read GPU timestamps");
        // Never wait for the GPU here: a blocking readback serialises the CPU
        // with the frame it just submitted (the CPU idles for the GPU's whole
        // frame, every frame, and the frame after starts late), which costs
        // the frame rate and the input latency the timings are meant to
        // help with. The timings arrive a frame or two late instead
        // (`gpu_lag_frames`); a device the graph owns gets a non-blocking
        // poll so the map callbacks of finished frames are delivered.
        if self.owns_device {
            let _ = scene.device().poll(wgpu::PollType::Poll);
        }
        self.profiler.read_gpu_timestamps_deferred();
        #[cfg(not(target_arch = "wasm32"))]
        drop(readback_scope);
        {
            #[cfg(not(target_arch = "wasm32"))]
            profiling::profile_scope!("RenderGraph: update_snapshot");
            self.profiler
                .update_snapshot(self.frame_count, self.passes.iter().map(|pass| pass.name()));
        }

        // Once the first pipelines have been built, save the driver cache so
        // other processes (and the next run) skip compiling them. No-op unless
        // persistence was enabled.
        if self.frame_count == 300 {
            let _ = self.pipeline_cache.persist();
        }
        self.frame_count += 1;
        self.resize_pending = false;

        Ok(submission_index)
    }

    /// [`lock_sized`](Self::lock_sized) with both resolutions `width` x `height`.
    pub fn lock(&mut self, width: u32, height: u32) {
        self.lock_sized(crate::graph::RenderSize::uniform(width, height));
    }

    /// Finishes the graph after every pass has been added: decides the first
    /// members (with no scene yet, so passes that need scene content start
    /// dormant; see [`RenderPass::is_member`]), then schedules them and
    /// allocates their textures at `size`.
    pub fn lock_sized(&mut self, size: crate::graph::RenderSize) {
        assert!(!self.locked, "RenderGraph::lock() called twice");
        self.set_size(size);
        self.bind_columns();
        let mut content = self.scene_rows.content(None, None, None, self.frame_count);
        let mut stay = Vec::new();
        ask_members(
            &mut self.passes,
            &self.member_slots,
            &mut self.dormant,
            [&self.member_gates, &self.follower_gates],
            &self.member_groups,
            &mut content,
            &mut stay,
        );
        let join = stay.split_off(self.passes.len());
        // Nothing has run yet, so nothing leaves.
        self.repartition(&stay, &join, false);
        self.schedule();
    }

    /// Schedules the graph's new members, keeping every graph texture whose
    /// resource is unchanged (same views, so bind groups built over them stay
    /// valid). If one had to change, every pass is told as on a resize.
    fn reschedule_members(&mut self) {
        let started = std::time::Instant::now();
        let before = self.pool.views();
        self.pool.retire();
        self.locked = false;
        self.schedule_reporting(false);
        let changed = before.iter().any(|(column, view)| {
            self.pool
                .column(*column)
                .is_some_and(|now| now.view != *view)
        });
        if changed {
            let size = self.render_size();
            let device = self.device.clone();
            for pass in self.all_passes_mut() {
                pass.on_resize(&device, size);
            }
            self.resize_pending = true;
        }
        log::info!(
            "[RenderGraph] {} scheduled, {} dormant ({:.2} ms{}): {}",
            self.passes.len(),
            self.dormant.len(),
            started.elapsed().as_secs_f64() * 1000.0,
            if changed { ", textures moved" } else { "" },
            self.member_names().join(", ")
        );
    }

    /// [`schedule_reporting`](Self::schedule_reporting), printing the schedule.
    pub(crate) fn schedule(&mut self) {
        self.schedule_reporting(true);
    }

    /// Asks every pass whether it is a member of this frame and moves those
    /// that changed. True when the members changed (the graph must be
    /// scheduled again).
    fn update_membership(&mut self, scene: &dyn SceneInput) -> bool {
        let mut content = self.scene_rows.content(
            Some(scene.device().as_ref()),
            Some(scene.queue().as_ref()),
            Some(scene.scene_buffers()),
            self.frame_count,
        );
        ask_members(
            &mut self.passes,
            &self.member_slots,
            &mut self.dormant,
            [&self.member_gates, &self.follower_gates],
            &self.member_groups,
            &mut content,
            &mut self.membership_scratch,
        );
        let members = self.passes.len();
        let (stay, join) = self.membership_scratch.split_at(members);
        let changed = stay.contains(&false) || join.contains(&true);
        if !changed {
            return false;
        }
        let scratch = std::mem::take(&mut self.membership_scratch);
        self.repartition(&scratch[..members], &scratch[members..], true);
        self.membership_scratch = scratch;
        true
    }

    /// Moves passes between the schedule and the dormant list: scheduled pass
    /// `i` stays when `stay[i]`, dormant pass `j` joins when `join[j]`. The
    /// schedule keeps build order. With `leave`, passes that leave get
    /// [`RenderPass::on_leave`]. The caller schedules the graph again.
    fn repartition(&mut self, stay: &[bool], join: &[bool], leave: bool) {
        let members = std::mem::take(&mut self.passes);
        let slots = std::mem::take(&mut self.member_slots);
        let dormant = std::mem::take(&mut self.dormant);
        let mut all: Vec<(usize, Box<dyn RenderPass>, bool)> =
            Vec::with_capacity(members.len() + dormant.len());
        for ((slot, mut pass), &stays) in slots.into_iter().zip(members).zip(stay) {
            if leave && !stays {
                pass.on_leave(&self.device);
            }
            all.push((slot, pass, stays));
        }
        for ((slot, pass), &joins) in dormant.into_iter().zip(join) {
            all.push((slot, pass, joins));
        }
        all.sort_by_key(|(slot, _, _)| *slot);
        for (slot, pass, member) in all {
            if member {
                self.passes.push(pass);
                self.member_slots.push(slot);
            } else {
                self.dormant.push((slot, pass));
            }
        }
        // Everything per pass is rebuilt by the next schedule.
        self.gpu_render_bundles = (0..self.passes.len()).map(|_| None).collect();
        self.pass_cache.clear();
        self.chain_membership.clear();
        self.prev_chain_membership.clear();
        self.last_bundle_chain_gen.clear();
    }

    /// Schedules the current members: their declared resources, chains,
    /// pipelines and textures. Sizes are the graph's current ones. `report`
    /// prints the schedule.
    fn schedule_reporting(&mut self, report: bool) {
        assert!(!self.locked, "RenderGraph::lock() called twice");
        self.pool.clear();
        self.collect_declarations();
        let (writes, reads, _) = self.chain_read_write_sets();
        self.parallel_layers = compute_parallel_layers(&writes, &reads);

        // Phase 1: first texture allocation (no alias groups).
        self.allocate_textures();

        // Build a "canon" `ResourceRegistry` for the attachment probe below by
        // replaying the exact same pre-pass routing the real per-frame loop
        // performs (see `execute_with_registry`), generically: plain
        // named routes via `route_named_texture`, and any `write_group`
        // bundle via the owning pass's `publish_group` — core never
        // special-cases a specific group's name here.
        let dummy_target = {
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Lock Dummy Target"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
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
            tex.create_view(&wgpu::TextureViewDescriptor::default())
        };
        let probes: Vec<Option<(usize, Vec<usize>)>> = self
            .passes
            .iter()
            .enumerate()
            .map(|(index, pass)| {
                let ctx = DescriptorContext {
                    target: &dummy_target,
                    ports: PassRead {
                        slots: &self.slots,
                        map: &self.port_maps[index],
                    },
                };
                let desc = pass.render_pass_descriptor(&ctx, &mut self.frame_storage)?;
                let color_len = desc.color_attachments.len();
                let mut signature: Vec<usize> = desc
                    .color_attachments
                    .iter()
                    .map(|opt| {
                        opt.as_ref()
                            .map(|a| a.view as *const wgpu::TextureView as usize)
                            .unwrap_or(0)
                    })
                    .collect();
                signature.push(
                    desc.depth_stencil_attachment
                        .as_ref()
                        .map(|d| d.view as *const wgpu::TextureView as usize)
                        .unwrap_or(0),
                );
                // A pass that renders views ends the graph's submission
                // before it runs, so it never shares a render pass.
                if pass.renders_views() {
                    signature = vec![usize::MAX - index];
                }
                Some((color_len, signature))
            })
            .collect();
        let attachments: Vec<Option<Vec<usize>>> = probes
            .iter()
            .map(|p| p.as_ref().map(|(_, sig)| sig.clone()))
            .collect();

        // Phase 2: detect chains and compute chain_local BEFORE final allocation.
        // Save previous membership so incremental bundle rebuild can find
        // the first divergent pass and rebuild from there.
        self.prev_chain_membership = self.chain_membership.clone();
        self.detect_subpass_chains_probed(&attachments);
        self.chain_membership = vec![false; self.passes.len()];
        for chain in &self.subpass_chains {
            for pi in chain.clone() {
                self.chain_membership[pi] = true;
            }
        }
        for rl in self.resources.values_mut() {
            rl.chain_local = self
                .subpass_chains
                .iter()
                .any(|c| c.start <= rl.first_write_pass && rl.last_read_pass < c.end);
        }

        // Phase 3: assign alias groups so chain-local and non-chain-local
        // resources never share a physical allocation.  This prevents the
        // situation where a chain-local resource is forced to use
        // StoreOp::Store because its backing memory is shared with a
        // non-chain-local resource.
        self.assign_chain_aware_alias_groups();

        // Phase 4: re-allocate textures with chain-aware alias groups.
        self.pool.clear();
        self.allocate_textures();
        self.resources_allocated = true;

        // Phase 5: detect chain membership changes for incremental bundle rebuild.
        // Only advance the generation if membership actually changed.
        let membership_dirty = self.passes.len() != self.prev_chain_membership.len()
            || self
                .chain_membership
                .iter()
                .zip(&self.prev_chain_membership)
                .any(|(c, p)| c != p);
        if membership_dirty {
            self.chain_generation = self.chain_generation.wrapping_add(1);
        }

        // Phase 6: build pass cache and render bundles.
        self.pass_cache = probes
            .into_iter()
            .enumerate()
            .map(|(pi, probe)| {
                let (color_len, _) = probe?;
                let chain = self.subpass_chains.iter().find(|c| c.contains(&pi));
                let chain_range = chain.cloned().unwrap_or(0..0);
                let subpass_index = chain.map_or(0, |c| (pi - c.start) as u32);
                let subpass_count = chain.map_or(0, |c| c.len() as u32);
                let store_ops: Vec<Option<wgpu::StoreOp>> = vec![None; color_len];
                let chain_label = match chain {
                    Some(c) => {
                        let names: Vec<&'static str> = self.passes[c.clone()]
                            .iter()
                            .map(|pass| pass.name())
                            .collect();
                        super::scheduling::chain_label(&names)
                    }
                    None => "",
                };
                Some(CachedPass {
                    store_ops,
                    subpass_index,
                    subpass_count,
                    chain_range,
                    chain_label,
                })
            })
            .collect();

        self.rebuild_gpu_render_bundles_incremental();
        self.pool.drop_retired();

        if report {
            let (w_set, r_set, _) = self.chain_read_write_sets();
            let names = |columns: &[ColumnId]| -> Vec<&str> {
                columns
                    .iter()
                    .map(|&c| self.table.columns[c].name.as_str())
                    .collect()
            };
            log::info!(
                "[RenderGraph] {} passes, {} chain(s):",
                self.passes.len(),
                self.subpass_chains.len()
            );
            for i in 0..self.passes.len() {
                let name = self.passes[i].name();
                let is_chain_start = self.subpass_chains.iter().any(|c| c.start == i);
                let is_chain_mid = self.subpass_chains.iter().any(|c| i > c.start && i < c.end);
                let marker = if is_chain_start {
                    " ──chain──►"
                } else if is_chain_mid {
                    " │         "
                } else {
                    "           "
                };
                let w_str = if names(&w_set[i]).is_empty() {
                    "–".to_string()
                } else {
                    names(&w_set[i]).join(",")
                };
                let r_str = if names(&r_set[i]).is_empty() {
                    "–".to_string()
                } else {
                    names(&r_set[i]).join(",")
                };
                log::info!("  {:>2}. {:<28} W: {}  R: {}", i, name, w_str, r_str);
                if i + 1 < self.passes.len() {
                    let can_fuse = names(&w_set[i])
                        .iter()
                        .any(|w| names(&r_set[i + 1]).contains(w));
                    let is_fused = self
                        .subpass_chains
                        .iter()
                        .any(|c| c.contains(&i) && c.contains(&(i + 1)));
                    if is_fused && !can_fuse && self.passes[i + 1].chain_transparent() {
                        log::info!(
                            "  {:>2}.{:>2} CHAINED  (bridged over transparent pass '{}')",
                            "",
                            "",
                            self.passes[i + 1].name()
                        );
                    } else {
                        let why = if can_fuse {
                            let common: Vec<&str> = names(&w_set[i])
                                .iter()
                                .filter(|w| names(&r_set[i + 1]).contains(w))
                                .copied()
                                .collect();
                            format!("fusable via {}", common.join(","))
                        } else {
                            let mut reasons = Vec::new();
                            for w in &names(&w_set[i]) {
                                if !names(&r_set[i + 1]).contains(w) {
                                    reasons.push(format!("{} not read by next", w));
                                }
                            }
                            if reasons.is_empty() {
                                reasons.push("no writes from this pass".to_string());
                            }
                            reasons.join("; ")
                        };
                        if is_fused {
                            log::info!("  {:>2}.{:>2} CHAINED  ({})", "", "", why);
                        } else if can_fuse {
                            log::info!("  {:>2}.{:>2} NOT CHAINED — both must implement render_pass_descriptor. ({})", "", "", why);
                        }
                    }
                }
                log::info!("  {}", marker);
            }
        }
        self.locked = true;
    }

    /// Rebuild all GPU render bundles from scratch.
    fn rebuild_gpu_render_bundles(&mut self) {
        self.gpu_render_bundles.clear();
        self.build_bundles_from(0);
        self.last_bundle_chain_gen = vec![self.chain_generation; self.passes.len()];
    }

    fn build_bundles_from(&mut self, start: usize) {
        for (i, pass) in self.passes.iter_mut().enumerate() {
            let map = &self.port_maps[i];
            if i >= start {
                let bundle = pass.build_gpu_render_bundle(
                    &self.device,
                    PassRead {
                        slots: &self.slots,
                        map,
                    },
                );
                self.gpu_render_bundles.push(bundle);
            }
            pass.publish(&mut PassIo {
                slots: &mut self.slots,
                map,
            });
        }
    }

    fn rebuild_gpu_render_bundles_incremental(&mut self) {
        if self.passes.is_empty() || self.gpu_render_bundles.len() != self.passes.len() {
            self.rebuild_gpu_render_bundles();
            return;
        }
        let first_dirty = self
            .prev_chain_membership
            .iter()
            .zip(&self.chain_membership)
            .position(|(old, new)| old != new);
        let start = first_dirty.unwrap_or_else(|| {
            self.prev_chain_membership
                .len()
                .min(self.chain_membership.len())
        });
        if start == self.passes.len() {
            return; // no change — existing bundles are valid
        }
        self.gpu_render_bundles.truncate(start);
        self.build_bundles_from(start);
        self.last_bundle_chain_gen.truncate(start);
        self.last_bundle_chain_gen
            .resize(self.passes.len(), self.chain_generation);
    }
}

pub(crate) struct ViewSlot {
    graph: RenderGraph,
    /// The view's camera (two cameras, as the primary's buffer).
    camera_buffer: wgpu::Buffer,
    camera: crate::GpuCameraUniforms,
    camera_generation: u64,
    description: crate::ViewDescription,
    seeds: Vec<(&'static str, ColumnType)>,
    /// `(view column, requester column)` copied before each run.
    links: Vec<(ColumnId, ColumnId)>,
    /// The scene frame it last rendered.
    rendered_frame: u64,
}

/// The frame as a view graph sees it: the requester's scene, the view's
/// camera.
struct ViewScene<'a> {
    device: &'a Arc<wgpu::Device>,
    queue: &'a Arc<wgpu::Queue>,
    camera: &'a wgpu::Buffer,
    camera_data: &'a crate::GpuCameraUniforms,
    camera_generation: u64,
    frame: u64,
    scene_buffers: &'a crate::SceneBufferProjection,
    world_origin: glam::DVec3,
}

impl SceneInput for ViewScene<'_> {
    fn device(&self) -> &Arc<wgpu::Device> {
        self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        self.queue
    }
    fn frame_count(&self) -> u64 {
        self.frame
    }
    fn camera(&self) -> &wgpu::Buffer {
        self.camera
    }
    fn camera_data(&self) -> &crate::GpuCameraUniforms {
        self.camera_data
    }
    fn camera_generation(&self) -> u64 {
        self.camera_generation
    }
    fn scene_buffers(&self) -> &crate::SceneBufferProjection {
        self.scene_buffers
    }
    fn world_origin(&self) -> glam::DVec3 {
        self.world_origin
    }
}

/// A view graph being built off the frame.
#[cfg(not(target_arch = "wasm32"))]
struct ViewGraphBuild {
    description: crate::ViewDescription,
    seeds: Vec<(&'static str, ColumnType)>,
    camera_buffer: wgpu::Buffer,
    /// The last scene frame a pass asked for it.
    requested_frame: u64,
    graph: crate::compile::Compiling<std::result::Result<Mutex<Option<RenderGraph>>, String>>,
}

/// What a view graph is built from, owned so the build can run off the frame.
struct ViewGraphInputs {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    source: Arc<dyn crate::ViewGraphSource>,
    frame: Arc<Mutex<crate::view::ViewFrame>>,
    description: crate::ViewDescription,
    width: u32,
    height: u32,
    seeds: Vec<(&'static str, ColumnType)>,
    camera_buffer: wgpu::Buffer,
    stats: crate::FrameStats,
}

impl ViewGraphInputs {
    fn build(self) -> std::result::Result<RenderGraph, String> {
        let mut graph = self.source.build(&crate::ViewBuild {
            device: &self.device,
            queue: &self.queue,
            description: self.description,
            width: self.width,
            height: self.height,
            camera_buffer: &self.camera_buffer,
            stats: &self.stats,
        })?;
        graph.requester_columns.extend(self.seeds.iter().copied());
        graph.view_description = self.description;
        graph.view_source = Some(self.source);
        graph.view_frame = self.frame;
        graph.owns_device = false;
        // A view's draws are the frame's: they count into its stats.
        graph.profiler_mut().set_frame_stats(Some(self.stats));
        graph.lock(self.width, self.height);
        Ok(graph)
    }
}

/// The requesting graph's recording, as its pass's view requests see it: the
/// pass's own work goes into the current encoder, and [`Self::flush`] submits
/// everything recorded so far ahead of a view.
struct RecordedStreams<'g> {
    encoder: &'g mut wgpu::CommandEncoder,
    compute_encoder: &'g mut wgpu::CommandEncoder,
    compute_segments: &'g mut Vec<wgpu::CommandBuffer>,
    graphics_segments: &'g mut Vec<FinishedCommands>,
    segment_passes: &'g mut Vec<&'static str>,
    segment_recording: &'g mut std::time::Duration,
    uploads: &'g crate::upload::FrameUploads,
    host_work: &'g mut Vec<FinishedCommands>,
    pass_stepping: &'g mut Option<stepping::PassStepping>,
    split_submissions: bool,
    finish_breakdown: &'g [FinishSegment],
    submitted_segments: &'g mut usize,
    /// Times the uploads, finish and submit of a flush, as the frame's own.
    profiler: &'g mut crate::Profiler,
}

impl RecordedStreams<'_> {
    fn flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, requester: &str) {
        let new_encoder = |label: &'static str| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        };
        let done_compute = std::mem::replace(self.compute_encoder, new_encoder("Compute Graph"));
        let done_graphics = std::mem::replace(self.encoder, new_encoder("Render Graph"));
        let mut recorded: Vec<wgpu::CommandBuffer> = self
            .host_work
            .drain(..)
            .map(FinishedCommands::wait)
            .collect();
        let host_buffers = recorded.len();
        recorded.extend(self.uploads.record_deferred(device, Some(self.profiler)));
        let uploads_recorded = recorded.len() != host_buffers;
        let finish_start = std::time::Instant::now();
        recorded.append(self.compute_segments);
        recorded.push(done_compute.finish());
        recorded.extend(self.graphics_segments.drain(..).map(FinishedCommands::wait));
        recorded.push(done_graphics.finish());
        self.profiler
            .record_external_cpu_timing(crate::profiling::FINISH_SCOPE, finish_start.elapsed());
        let submit_start = std::time::Instant::now();
        if let Some(stepping) = self.pass_stepping.as_mut() {
            let segments = &self.finish_breakdown[*self.submitted_segments..];
            let open = format!("{requester} before its views");
            let labels = std::iter::repeat_n("host work".to_owned(), host_buffers)
                .chain(uploads_recorded.then(|| "graph uploads".to_owned()))
                .chain(stepping::stream_labels(segments, "compute", &open))
                .chain(stepping::stream_labels(segments, "graphics", &open))
                .collect();
            stepping.wait_for_earlier_work(device);
            stepping.submit(device, queue, labels, recorded);
            *self.submitted_segments = self.finish_breakdown.len();
        } else {
            submit_buffers(queue, self.split_submissions, &mut recorded);
        }
        self.profiler
            .record_external_cpu_timing(crate::profiling::SUBMIT_SCOPE, submit_start.elapsed());
        self.segment_passes.clear();
        *self.segment_recording = std::time::Duration::ZERO;
    }
}

/// Asks every pass whether it is a member of the frame, into `out`: the
/// scheduled ones, then the dormant ones. `gates` are the member gates and the
/// follower gates by build-order slot; the passes under a follower gate are
/// asked last, once `groups` say which of the others are members. A pass in a
/// group is a member only if it draws something.
fn ask_members(
    passes: &mut [Box<dyn RenderPass>],
    slots: &[usize],
    dormant: &mut [(usize, Box<dyn RenderPass>)],
    gates: [&[Option<crate::graph::MemberGate>]; 2],
    groups: &[crate::graph::MemberGroup],
    content: &mut crate::graph::SceneContent<'_>,
    out: &mut Vec<bool>,
) {
    let gate = |which: usize, slot: usize| gates[which].get(slot).and_then(Option::as_ref);
    let open = |which: usize, slot: usize| gate(which, slot).is_none_or(|gate| gate());
    out.clear();
    out.resize(passes.len() + dormant.len(), false);
    let mut members = HashMap::new();
    for following in [false, true] {
        if following {
            if gates[1].iter().all(Option::is_none) {
                return;
            }
            for group in groups {
                group.settle(&members);
            }
        }
        let scheduled = slots.iter().copied().zip(passes.iter_mut());
        let rest = dormant.iter_mut().map(|(slot, pass)| (*slot, pass));
        for (member, (slot, pass)) in out.iter_mut().zip(scheduled.chain(rest)) {
            if gate(1, slot).is_some() != following {
                continue;
            }
            *member = open(0, slot)
                && open(1, slot)
                && pass.is_member(content)
                && !(groups.iter().any(|group| group.counts(slot)) && pass.draws_nothing(content));
            if *member && !groups.is_empty() {
                members.insert(slot, pass.name());
            }
        }
    }
}

/// Sends `buffers` to the queue in order: together, or each in a submission of
/// its own. Returns the last submission's index, `None` as for
/// [`wgpu::Queue::submit`].
fn submit_buffers(
    queue: &wgpu::Queue,
    split: bool,
    buffers: &mut Vec<wgpu::CommandBuffer>,
) -> Option<wgpu::SubmissionIndex> {
    if !split {
        return queue.submit(buffers.drain(..));
    }
    let mut last = None;
    for buffer in buffers.drain(..) {
        last = Some(queue.submit([buffer]));
    }
    last.unwrap_or_else(|| queue.submit([]))
}

/// Runs one pass's view requests against the graph's retained views.
struct GraphViews<'g> {
    device: &'g Arc<wgpu::Device>,
    queue: &'g Arc<wgpu::Queue>,
    views: &'g mut HashMap<(&'static str, u64), ViewSlot>,
    #[cfg(not(target_arch = "wasm32"))]
    builds: &'g mut HashMap<(&'static str, u64), ViewGraphBuild>,
    /// Build a missing view graph in the frame instead of off it.
    blocking: bool,
    recorded: RecordedStreams<'g>,
    source: Option<&'g Arc<dyn crate::ViewGraphSource>>,
    frame: &'g Arc<Mutex<crate::view::ViewFrame>>,
    stats: Option<crate::FrameStats>,
    requester: &'static str,
    /// The frame's finish threads, for the view's graph too.
    finisher: &'g Arc<EncoderFinisher>,
    /// Whether the requesting graph steps its passes, for the view's graph.
    step_passes: bool,
    /// Whether it splits its submissions, likewise.
    split_submissions: bool,
}

impl GraphViews<'_> {
    /// The view graph for `key`, when it can render now. With builds off the
    /// frame, a missing or outdated one starts building and `None` is returned
    /// until it is done (the requester shows its fallback).
    fn view_graph(
        &mut self,
        key: (&'static str, u64),
        frame_num: u64,
        source: &Arc<dyn crate::ViewGraphSource>,
        description: crate::ViewDescription,
        seeds: Vec<(&'static str, ColumnType)>,
        (width, height): (u32, u32),
    ) -> Result<Option<(RenderGraph, wgpu::Buffer)>> {
        let inputs =
            |camera_buffer: wgpu::Buffer, seeds: Vec<(&'static str, ColumnType)>| ViewGraphInputs {
                device: Arc::clone(self.device),
                queue: Arc::clone(self.queue),
                source: Arc::clone(source),
                frame: Arc::clone(self.frame),
                description,
                width,
                height,
                seeds,
                camera_buffer,
                stats: self
                    .stats
                    .clone()
                    .unwrap_or_else(|| crate::FrameStats::new(self.device)),
            };
        let camera_buffer = || {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("View camera"),
                size: 2 * std::mem::size_of::<crate::GpuCameraUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let refused = |message: String| {
            crate::Error::InvalidPassConfig(format!(
                "the {:?} view `{}` asked for does not build: {message}",
                description.kind, key.0
            ))
        };
        #[cfg(not(target_arch = "wasm32"))]
        if !self.blocking {
            let outdated = self
                .builds
                .get(&key)
                .is_none_or(|build| build.description != description || build.seeds != seeds);
            if outdated {
                let camera_buffer = camera_buffer();
                let inputs = inputs(camera_buffer.clone(), seeds.clone());
                let graph = crate::compile::Compiling::start(
                    self.device,
                    format!("{:?} view graph of {}", description.kind, key.0),
                    move |_| {
                        crate::shader::batched(|| inputs.build())
                            .map(|graph| Mutex::new(Some(graph)))
                            .inspect_err(|message| {
                                log::error!("a view graph does not build: {message}")
                            })
                    },
                );
                self.builds.insert(
                    key,
                    ViewGraphBuild {
                        description,
                        seeds,
                        camera_buffer,
                        requested_frame: frame_num,
                        graph,
                    },
                );
            }
            let build = self.builds.get_mut(&key).expect("inserted above");
            build.requested_frame = frame_num;
            // A failed build stays, so it is not tried again every frame.
            let built = match build.graph.ready() {
                Some(Ok(built)) => built.lock().unwrap_or_else(|e| e.into_inner()).take(),
                _ => None,
            };
            return Ok(built.map(|graph| {
                let build = self.builds.remove(&key).expect("present");
                (graph, build.camera_buffer)
            }));
        }
        let _ = frame_num;
        let camera_buffer = camera_buffer();
        let graph = inputs(camera_buffer.clone(), seeds)
            .build()
            .map_err(refused)?;
        Ok(Some((graph, camera_buffer)))
    }
}

impl crate::view::ViewRunner for GraphViews<'_> {
    fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        self.recorded.encoder
    }

    fn can_render(&self, requester: &crate::ViewDescription) -> bool {
        let frame = self
            .frame
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.source.is_some()
            && requester.depth < frame.budget.max_depth
            && frame.views_rendered < frame.budget.max_views
    }

    fn run(
        &mut self,
        parent: &crate::view::ViewParent<'_>,
        request: &crate::ViewRequest<'_>,
    ) -> Result<bool> {
        let Some(source) = self.source else {
            return Ok(false);
        };
        let description = crate::ViewDescription {
            kind: crate::ViewKind::Capture,
            mirrored: request.mirrored,
            clipped: request.camera.clip_plane != [0.0; 4],
            depth: parent.description.depth + 1,
        };
        let mut camera = request.camera;
        camera.view_info = [0, description.flags(), description.depth, 0];
        // A cut of the requesting view is a cut of what it captures.
        camera = camera.with_cut_count(parent.cut_count);
        let (width, height) = (request.width.max(1), request.height.max(1));
        let seeds: Vec<(&'static str, ColumnType)> = request
            .seeds
            .iter()
            .map(|(c, _, _)| (c.name, c.ty))
            .collect();
        let key = (self.requester, request.key);
        let stale = self
            .views
            .get(&key)
            .is_none_or(|slot| slot.description != description || slot.seeds != seeds);
        if stale {
            let Some((graph, camera_buffer)) = self.view_graph(
                key,
                parent.frame_num,
                source,
                description,
                seeds.clone(),
                (width, height),
            )?
            else {
                return Ok(false);
            };
            self.views.insert(
                key,
                ViewSlot {
                    graph,
                    camera_buffer,
                    camera,
                    camera_generation: 0,
                    description,
                    seeds,
                    links: Vec::new(),
                    rendered_frame: parent.frame_num,
                },
            );
        }
        // Spend the budget.
        self.frame
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .views_rendered += 1;
        // The view reads this frame's work (shadows, batches, probes, the
        // requester's depth): it goes out ahead of the view's submission.
        self.recorded.flush(self.device, self.queue, self.requester);
        let slot = self.views.get_mut(&key).expect("inserted above");
        slot.rendered_frame = parent.frame_num;
        if slot.graph.render_size().internal != [width, height] {
            slot.graph.set_render_size(width, height);
        }
        if bytemuck::bytes_of(&slot.camera) != bytemuck::bytes_of(&camera) {
            slot.camera_generation += 1;
        }
        slot.camera = camera;
        // The view's camera goes out with the next submission: the view's
        // own.
        parent.queue.write_buffer(
            &slot.camera_buffer,
            0,
            bytemuck::cast_slice(&[camera, camera]),
        );
        let scene = ViewScene {
            device: self.device,
            queue: self.queue,
            camera: &slot.camera_buffer,
            camera_data: &slot.camera,
            camera_generation: slot.camera_generation,
            frame: parent.frame_num,
            scene_buffers: parent.scene_buffers,
            world_origin: parent.world_origin,
        };
        // The requester's columns the view shares.
        if slot.links.is_empty() {
            slot.links = slot
                .graph
                .table
                .columns
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    matches!(c.source, Source::Requester | Source::Host)
                        && c.name != "target"
                        && c.name != "depth"
                })
                .filter_map(|(mine, c)| {
                    let theirs = parent
                        .columns
                        .iter()
                        .position(|p| p.name == c.name && p.ty == c.ty)?;
                    Some((mine, theirs))
                })
                .collect();
        }
        for &(mine, theirs) in &slot.links {
            slot.graph.slots[mine] = parent.ports.slots[theirs].clone();
        }
        for (contract, texture, view) in request.seeds {
            if let Some(column) = slot.graph.host(*contract) {
                slot.graph.set_texture(column, texture, view);
            }
        }
        if let Some(depth) = slot.graph.host(super::host::DEPTH) {
            slot.graph.slots_texture(depth, request.depth_texture);
        }
        slot.graph.set_pass_stepping(self.step_passes);
        slot.graph.set_finisher(Arc::clone(self.finisher));
        slot.graph.set_split_submissions(self.split_submissions);
        slot.graph.blocking_view_builds = self.blocking;
        slot.graph.execute(&scene, request.target, request.depth)?;
        Ok(true)
    }
}

/// A pass's key in [`RenderGraph::pass_owners`]: its address.
fn pass_key(pass: &dyn RenderPass) -> usize {
    pass as *const dyn RenderPass as *const () as usize
}

/// Whose work the frame's compute stream is while it is finished whole. One
/// encoder holds many passes' work, so no one node can be named.
const COMPUTE_STREAM: &str = "Helio/frame compute (HELIO_FINISH_BREAKDOWN=1 names the node)";
/// [`COMPUTE_STREAM`], of the graphics stream.
const GRAPHICS_STREAM: &str = "Helio/frame graphics (HELIO_FINISH_BREAKDOWN=1 names the node)";

/// The owner of a segment while it is finished: its passes' node, or their
/// nodes joined by `/` where passes share the segment (a fused chain).
fn finishing_scopes(owners: &[&'static str]) -> Vec<crate::vram::OwnerScope> {
    let Some((first, rest)) = owners.split_first() else {
        return vec![crate::vram::root_scope(GRAPHICS_STREAM)];
    };
    std::iter::once(crate::vram::root_scope(*first))
        .chain(rest.iter().map(|owner| crate::vram::scope(*owner)))
        .collect()
}

/// The video-memory owner `pass` was built under ([`RenderGraph::add_pass`]).
fn pass_owner(owners: &HashMap<usize, &'static str>, pass: &dyn RenderPass) -> &'static str {
    owners
        .get(&pass_key(pass))
        .copied()
        .unwrap_or(crate::vram::HELIO)
}

/// A `WARNING:` line for each debug view id that names two different views:
/// the id selects a view in every pass of a graph, so both switch on. `views`:
/// each pass's (owner, pass name, view); the owner is the node or plugin it
/// was built under ([`RenderGraph::add_pass`]). The same view (name and
/// description) advertised by several passes is one view.
fn debug_view_conflicts<'a>(
    views: impl Iterator<Item = (&'a str, &'a str, &'a crate::DebugViewDescriptor)>,
) -> Vec<String> {
    let mut first = std::collections::BTreeMap::new();
    let mut conflicts = Vec::new();
    for (owner, pass, view) in views {
        let (their_owner, their_pass, theirs) =
            *first.entry(view.debug_mode).or_insert((owner, pass, view));
        if (theirs.name, theirs.description) == (view.name, view.description) {
            continue;
        }
        let line = format!(
            "WARNING: debug views `{}` and `{}` share an id. Id {} is registered by pass {} \
             ({}) and by pass {} ({}), so both switch on with it; give one another id.",
            theirs.name, view.name, view.debug_mode, their_pass, their_owner, pass, owner,
        );
        if !conflicts.contains(&line) {
            conflicts.push(line);
        }
    }
    conflicts
}

#[cfg(test)]
mod debug_view_conflict_tests {
    use super::debug_view_conflicts;
    use crate::DebugViewDescriptor;

    const fn view(name: &'static str, debug_mode: u32) -> DebugViewDescriptor {
        DebugViewDescriptor {
            name,
            debug_mode,
            description: name,
        }
    }

    #[test]
    fn an_id_two_views_share_is_reported_with_both_owners() {
        let levels = view("Levels", 35);
        let links = view("Links", 35);
        let other = view("Other", 36);
        let found = debug_view_conflicts(
            [
                ("voxels", "VoxelPass", &levels),
                ("voxels", "VoxelPass", &other),
                ("portals", "PortalPass", &links),
            ]
            .into_iter(),
        );
        assert_eq!(found.len(), 1, "{found:?}");
        for part in ["WARNING:", "35", "Levels", "Links", "voxels", "portals"] {
            assert!(found[0].contains(part), "{part}: {}", found[0]);
        }
        assert!(found[0].contains("VoxelPass") && found[0].contains("PortalPass"));
    }

    #[test]
    fn one_view_advertised_by_several_passes_is_no_conflict() {
        let shared = view("UV", 1);
        let found =
            debug_view_conflicts([("meshes", "A", &shared), ("meshes", "B", &shared)].into_iter());
        assert!(found.is_empty(), "{found:?}");
    }
}
