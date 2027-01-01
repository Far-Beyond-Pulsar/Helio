//! Node types: what a node looks like (pins, parameters) and how it adds its
//! passes to a graph.
//!
//! This crate knows no pass and no renderer. Features register
//! [`NodeDescriptor`]s for what they own (see [`crate::Feature`]); editors list
//! whatever is registered, and `helio-graph-asset` compiles graphs of them.

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use helio_core::graph::ports::{Direction, Io, ParamDecl, ParamValue, PortDecl, Ports, ViewPolicy};
use helio_core::RenderGraph;
use serde_json::Value;

/// A node instance's parameters, by key.
pub type Params = BTreeMap<String, Value>;

/// How an editor edits a parameter.
#[derive(Clone, Debug, PartialEq)]
pub enum ParamType {
    Text,
    Bool,
    Int { min: i64, max: i64 },
    Float { min: f64, max: f64 },
    Choice(Vec<String>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParamDesc {
    pub key: String,
    pub label: String,
    pub ty: ParamType,
    pub default: Value,
}

impl ParamDesc {
    pub fn new(key: &str, label: &str, ty: ParamType, default: Value) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            ty,
            default,
        }
    }

    pub fn text(key: &str, label: &str, default: &str) -> Self {
        Self::new(key, label, ParamType::Text, Value::from(default))
    }

    pub fn boolean(key: &str, label: &str, default: bool) -> Self {
        Self::new(key, label, ParamType::Bool, Value::from(default))
    }

    pub fn int(key: &str, label: &str, min: i64, max: i64, default: i64) -> Self {
        Self::new(
            key,
            label,
            ParamType::Int { min, max },
            Value::from(default),
        )
    }

    pub fn choice(key: &str, label: &str, options: &[&str], default: &str) -> Self {
        Self::new(
            key,
            label,
            ParamType::Choice(options.iter().map(|o| o.to_string()).collect()),
            Value::from(default),
        )
    }
}

impl From<&ParamDecl> for ParamDesc {
    /// A parameter a pass declared ([`Io::toggle`] and friends) as an editor
    /// edits it.
    fn from(decl: &ParamDecl) -> Self {
        let (min, max) = decl.range.unwrap_or((f64::MIN, f64::MAX));
        let (ty, default) = match &decl.default {
            ParamValue::Bool(v) => (ParamType::Bool, Value::from(*v)),
            ParamValue::Int(v) => (
                ParamType::Int {
                    min: min as i64,
                    max: max as i64,
                },
                Value::from(*v),
            ),
            ParamValue::Float(v) => (ParamType::Float { min, max }, Value::from(*v)),
            ParamValue::Text(v) if decl.choices.is_empty() => {
                (ParamType::Text, Value::from(v.as_str()))
            }
            ParamValue::Text(v) => (
                ParamType::Choice(decl.choices.iter().map(|c| c.to_string()).collect()),
                Value::from(v.as_str()),
            ),
        };
        Self::new(decl.key, decl.label, ty, default)
    }
}

/// A node instance's parameters as a port declaration reads them.
pub fn param_values(params: &Params) -> Vec<(String, ParamValue)> {
    params
        .iter()
        .filter_map(|(key, value)| {
            let value = match value {
                Value::Bool(v) => ParamValue::Bool(*v),
                Value::Number(n) => match n.as_i64() {
                    Some(v) => ParamValue::Int(v),
                    None => ParamValue::Float(n.as_f64()?),
                },
                Value::String(v) => ParamValue::Text(v.clone()),
                _ => return None,
            };
            Some((key.clone(), value))
        })
        .collect()
}

/// Declares one pass's ports into `io`.
type DeclareFn = Arc<dyn Fn(&mut Io) + Send + Sync>;

fn declare<P: Ports>(io: &mut Io) {
    P::declare(io);
}

/// The frame a graph is built for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameDesc {
    /// Output size.
    pub width: u32,
    pub height: u32,
    /// Size passes render at (render scale applied).
    pub internal_width: u32,
    pub internal_height: u32,
    pub surface_format: wgpu::TextureFormat,
    /// Rendering stereo views for a headset.
    pub xr: bool,
}

impl FrameDesc {
    pub fn render_size(&self) -> helio_core::RenderSize {
        helio_core::RenderSize::new(
            [self.internal_width, self.internal_height],
            [self.width, self.height],
        )
    }
}

/// What a node build gets from whoever builds the graph, plus a place for
/// nodes to share state with each other.
///
/// Renderer-wide facts are fields. Everything else a node needs (its
/// feature's settings, host objects such as a debug-draw state or the scene
/// handle) is a **setting**: a value of its own type the builder of the graph
/// supplies ([`Self::insert_setting`]) and the node asks for by type
/// ([`Self::setting`], [`Self::require`]). The renderer knows no feature's
/// settings type, and a feature knows no other feature's.
pub struct BuildEnv<'e> {
    pub device: &'e Arc<wgpu::Device>,
    pub queue: &'e Arc<wgpu::Queue>,
    pub frame: FrameDesc,
    pub camera_buffer: &'e wgpu::Buffer,
    pub debug_camera_buffer: &'e wgpu::Buffer,
    /// The renderer's named frame statistics (`helio_core::stats`): a node
    /// takes the slots of the stats its passes count into here, at build
    /// time, creating any stat no one has contributed to yet.
    pub stats: &'e helio_core::FrameStats,
    pub owns_device: bool,
    settings: HashMap<TypeId, Arc<dyn Any + Send + Sync>>,
    shared: HashMap<TypeId, Box<dyn Any>>,
    /// The passes build-time services added ([`NodeBuild::hidden`]), as
    /// indices in the graph; not the pins of the node that asked.
    hidden: Vec<std::ops::Range<usize>>,
}

impl<'e> BuildEnv<'e> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &'e Arc<wgpu::Device>,
        queue: &'e Arc<wgpu::Queue>,
        frame: FrameDesc,
        camera_buffer: &'e wgpu::Buffer,
        debug_camera_buffer: &'e wgpu::Buffer,
        stats: &'e helio_core::FrameStats,
        owns_device: bool,
    ) -> Self {
        Self {
            device,
            queue,
            frame,
            camera_buffer,
            debug_camera_buffer,
            stats,
            owns_device,
            settings: HashMap::new(),
            shared: HashMap::new(),
            hidden: Vec::new(),
        }
    }

    /// Supplies a setting of type `T`, replacing one already there.
    pub fn insert_setting<T: Any + Send + Sync>(&mut self, value: T) {
        self.settings.insert(TypeId::of::<T>(), Arc::new(value));
    }

    /// [`Self::insert_setting`], by value.
    pub fn with_setting<T: Any + Send + Sync>(mut self, value: T) -> Self {
        self.insert_setting(value);
        self
    }

    /// Supplies every feature's settings (a renderer config carries them).
    pub fn with_feature_settings(mut self, settings: &crate::FeatureSettings) -> Self {
        self.settings.extend(settings.values());
        self
    }

    /// The setting of type `T`, if the graph's builder supplied one.
    pub fn setting<T: Any>(&self) -> Option<&T> {
        self.settings
            .get(&TypeId::of::<T>())
            .and_then(|value| value.downcast_ref::<T>())
    }

    /// The setting of type `T`, or an error naming it: a node that cannot
    /// build without it fails by name instead of guessing.
    pub fn require<T: Any>(&self) -> Result<&T, String> {
        self.setting::<T>().ok_or_else(|| {
            format!(
                "this graph's builder supplies no `{}` setting",
                std::any::type_name::<T>()
            )
        })
    }

    /// Whether the graph being built builds a node of `kind`: the
    /// [`PlannedNodes`] its builder supplied (a node the graph does not hold,
    /// or holds bypassed, builds nothing); without them, yes. What a
    /// preparer asks when what it offers depends on a node of its feature
    /// building later in the graph.
    pub fn plans(&self, kind: &str) -> bool {
        self.setting::<PlannedNodes>()
            .is_none_or(|planned| planned.0.iter().any(|k| k == kind))
    }

    /// Render size passes are prepared at (`render_scale` applied).
    /// The format the scene-linear colour is lit, fogged and anti-aliased in
    /// up to the tone map: the [`SceneColorFormat`] setting, or
    /// [`DEFAULT_SCENE_FORMAT`].
    pub fn scene_format(&self) -> wgpu::TextureFormat {
        self.setting::<SceneColorFormat>()
            .map_or(DEFAULT_SCENE_FORMAT, |format| format.0)
    }

    pub fn internal_size(&self) -> (u32, u32) {
        (self.frame.internal_width, self.frame.internal_height)
    }

    /// The shared value of type `T`, if an earlier node created it.
    pub fn shared_existing<T: Any>(&mut self) -> Option<&mut T> {
        self.shared
            .get_mut(&TypeId::of::<T>())
            .and_then(|value| value.downcast_mut::<T>())
    }

    /// State shared between the nodes of one build, created on first use by
    /// whichever node needs it. Keyed by type, so a feature's node types
    /// can share a value no one else knows about.
    pub fn shared<T: Any>(&mut self, init: impl FnOnce() -> T) -> &mut T {
        self.shared
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::new(init()))
            .downcast_mut::<T>()
            .expect("shared state is stored under its own type id")
    }
}

/// The node kinds a graph builds, in its order, bypassed nodes left out: a
/// setting the graph's builder supplies before the preparers run
/// ([`BuildEnv::plans`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlannedNodes(pub Vec<String>);

/// What a node's build function works with.
pub struct NodeBuild<'a, 'e> {
    pub graph: &'a mut RenderGraph,
    pub env: &'a mut BuildEnv<'e>,
    /// The instance's parameters, defaults filled in.
    pub params: &'a Params,
    pub node_id: &'a str,
}

impl NodeBuild<'_, '_> {
    /// Runs `add`, whose passes are a build-time service's (history, the
    /// denoiser, a tracer): added on behalf of the node, they are not its
    /// pins, and the columns between them and it are not the user's to wire
    /// through it.
    pub fn hidden<T>(&mut self, add: impl FnOnce(&mut Self) -> T) -> T {
        let first = self.graph.pass_count();
        let added = add(self);
        self.env.hidden.push(first..self.graph.pass_count());
        added
    }

    /// Runs `add`, whose passes the graph holds once for everyone counted in
    /// `askers`, under their shared gate instead of this node's.
    pub fn for_askers<T>(
        &mut self,
        askers: &helio_core::SharedGate,
        add: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let outer = self.graph.set_member_gate(Some(askers.gate()));
        let added = add(self);
        self.graph.set_member_gate(outer);
        added
    }

    pub fn text(&self, key: &str) -> String {
        self.params
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    }

    pub fn int(&self, key: &str) -> i64 {
        self.params
            .get(key)
            .and_then(Value::as_i64)
            .unwrap_or_default()
    }

    pub fn boolean(&self, key: &str) -> bool {
        self.params
            .get(key)
            .and_then(Value::as_bool)
            .unwrap_or_default()
    }
}

pub type BuildFn = Arc<dyn Fn(&mut NodeBuild<'_, '_>) -> Result<(), String> + Send + Sync>;

/// The scene-linear colour's format when a graph's builder sets none: half
/// floats, so emitters above 1.0 reach bloom and flare unclamped.
pub const DEFAULT_SCENE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The format the scene-linear colour is lit, fogged and anti-aliased in up
/// to the tone map, as a setting (a lighting model sets the format their lighting
/// prefers). Read it with [`BuildEnv::scene_format`].
#[derive(Clone, Copy, Debug)]
pub struct SceneColorFormat(pub wgpu::TextureFormat);

/// Renderer-level gate for hardware ray queries (`RendererConfig::hardware_ray_queries`).
/// When absent, defaults to `true` (follow the device's capabilities). Read via
/// [`ray_queries_supported`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwareRayQueries(pub bool);

/// Whether this graph build may use hardware ray queries: both the device
/// supports `EXPERIMENTAL_RAY_QUERY` with a non-zero TLAS limit AND the
/// renderer configuration has not opted out via [`HardwareRayQueries(false)`].
pub fn ray_queries_supported(env: &BuildEnv<'_>) -> bool {
    let allowed = env
        .setting::<HardwareRayQueries>()
        .map_or(true, |flag| flag.0);
    allowed
        && env
            .device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        && env.device.limits().max_tlas_instance_count > 0
}

/// The kind of the node that builds pass `name`: `helio.pass.<name>`.
pub fn pass_kind(name: &str) -> String {
    format!("helio.pass.{name}")
}

/// A pass node: kind `helio.pass.<name>`, one constructor and an `Enabled`
/// toggle. Its pins are the ports of its passes ([`NodeDescriptor::with_ports`]).
pub fn pass_node(
    name: &str,
    title: &str,
    category: &str,
    description: &str,
    build: impl Fn(&mut NodeBuild<'_, '_>) -> Result<(), String> + Send + Sync + 'static,
) -> NodeDescriptor {
    NodeDescriptor::new(&pass_kind(name), title, category, description, build)
        .with_param(ParamDesc::boolean("enabled", "Enabled", true))
}

/// The error a node gives when a node it needs was not built before it.
pub fn missing(node: &str, needs: &str) -> String {
    format!("{node} needs the {needs} node to be built before it")
}

/// A named place in a preset graph where features' nodes join it (an
/// extension point: a slot or a draw phase's stage, which `helio-frame-api`
/// defines). A preset places the nodes registered at a point there, by order,
/// then kind, so a feature joins the pipeline without the preset naming it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExtensionPoint(pub &'static str);

/// Checks the passes a node added (their indices in the graph) once it has
/// built: where a node type enforces a contract on what its passes declare
/// (a draw phase's attachments, say).
pub type CheckFn = Arc<
    dyn Fn(&BuildEnv<'_>, &RenderGraph, std::ops::Range<usize>) -> Result<(), String> + Send + Sync,
>;

/// The follower gate of a node's passes in the graph being built
/// ([`RenderGraph::set_follower_gate`]); none where they follow nothing.
pub type GateFn = Arc<dyn Fn(&BuildEnv<'_>) -> Option<helio_core::MemberGate> + Send + Sync>;

/// A node type.
#[derive(Clone)]
pub struct NodeDescriptor {
    /// Stable id stored in assets, e.g. `helio.stage.geometry`.
    pub kind: String,
    pub title: String,
    /// Palette group, e.g. `Resources`.
    pub category: String,
    pub description: String,
    pub params: Vec<ParamDesc>,
    /// A performance marker follows this node (see [`NodeRegistry::set_marker`]).
    pub marker_after: bool,
    /// Why the node builds nothing where a capability it needs is absent (a
    /// platform, say): validation reports it so the graph that claims the pass
    /// is detectably short of it. `None` when the node always builds.
    pub unsupported: Option<&'static str>,
    /// The extension point the node joins a preset graph at, and its order
    /// there (lower first). `None`: the preset places it by name.
    pub placement: Option<(ExtensionPoint, i32)>,
    /// How the node takes part in a secondary view (a capture): what a view
    /// graph is cut by ([`helio_core::graph::ports::view_bindings`]).
    view: ViewPolicy,
    /// The node is the editor's: it draws what only an editor shows. A graph
    /// shipped in a game leaves it out
    /// (`helio_graph_asset::without_editor_only`), so a game need not have it.
    pub editor_only: bool,
    /// The ports of its passes: its pins.
    declares: Vec<DeclareFn>,
    build: BuildFn,
    checks: Vec<CheckFn>,
    /// When its passes are members ([`Self::with_follower_gate`]).
    follower_gate: Option<GateFn>,
    /// The kinds it draws instead of ([`Self::stands_in_for`]).
    stands_in_for: Vec<String>,
    /// Whether it only works on what other nodes drew ([`Self::draws_no_kind`]).
    draws_no_kind: bool,
}

impl NodeDescriptor {
    pub fn new(
        kind: &str,
        title: &str,
        category: &str,
        description: &str,
        build: impl Fn(&mut NodeBuild<'_, '_>) -> Result<(), String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            kind: kind.into(),
            title: title.into(),
            category: category.into(),
            description: description.into(),
            params: Vec::new(),
            marker_after: false,
            unsupported: None,
            placement: None,
            view: ViewPolicy::PerView,
            editor_only: false,
            declares: Vec::new(),
            build: Arc::new(build),
            checks: Vec::new(),
            follower_gate: None,
            stands_in_for: Vec::new(),
            draws_no_kind: false,
        }
    }

    /// Joins preset graphs at `point`, `order` among the point's nodes.
    pub fn at(mut self, point: ExtensionPoint, order: i32) -> Self {
        self.placement = Some((point, order));
        self
    }

    /// Adds a check run on the passes the node added, once it has built.
    pub fn with_check(mut self, check: CheckFn) -> Self {
        self.checks.push(check);
        self
    }

    /// The node's passes are members only while the gate `gate` gives is open,
    /// besides what each says itself. A later one replaces it.
    pub fn with_follower_gate(mut self, gate: GateFn) -> Self {
        self.follower_gate = Some(gate);
        self
    }

    /// The node draws what the node of `kind` draws, another way. Which of the
    /// two a graph that holds both runs is the frame's to say.
    pub fn stands_in_for(mut self, kind: &str) -> Self {
        self.stands_in_for.push(kind.to_owned());
        self
    }

    /// The node only works on what the nodes of its phase drew (a clear, a
    /// filter): it brings no kind of object into the picture.
    pub fn draws_no_kind(mut self) -> Self {
        self.draws_no_kind = true;
        self
    }

    /// Whether the node brings no kind of object ([`Self::draws_no_kind`]).
    pub fn is_without_kind(&self) -> bool {
        self.draws_no_kind
    }

    /// The kinds the node draws instead of ([`Self::stands_in_for`]).
    pub fn stood_in_for(&self) -> &[String] {
        &self.stands_in_for
    }

    pub fn with_param(mut self, param: ParamDesc) -> Self {
        self.params.push(param);
        self
    }

    /// The node builds a pass of ports `P`: they are its pins, and the
    /// parameters `P` declares are the node's. Once per pass of a node that
    /// builds several.
    pub fn with_ports<P: Ports + 'static>(self) -> Self {
        self.with_declare(declare::<P>)
    }

    /// [`Self::with_ports`] for a pass whose ports the node's own code
    /// declares (their contracts are picked when the node is registered).
    pub fn with_declare(mut self, declare: impl Fn(&mut Io) + Send + Sync + 'static) -> Self {
        let mut io = Io::default();
        declare(&mut io);
        for decl in io.params() {
            if !self.params.iter().any(|p| p.key == decl.key) {
                self.params.push(decl.into());
            }
        }
        self.declares.push(Arc::new(declare));
        self
    }

    /// A performance marker is inserted after this node by the registry's marker.
    pub fn with_marker_after(mut self) -> Self {
        self.marker_after = true;
        self
    }

    /// The node's work is the frame's, done once whatever views it renders
    /// (an object kind's batches, shadow maps, simulation): a view does not
    /// run it and reads what it produced ([`ViewPolicy::Shared`]).
    pub fn once_per_frame(mut self) -> Self {
        self.view = ViewPolicy::Shared;
        self
    }

    /// A screen, temporal, overlay or media stage: a view goes without it,
    /// and consumers read what its outputs bypass to
    /// ([`ViewPolicy::MainOnly`]). [`Self::once_per_frame`] wins over it.
    pub fn main_only(mut self) -> Self {
        if self.view == ViewPolicy::PerView {
            self.view = ViewPolicy::MainOnly;
        }
        self
    }

    pub fn view_policy(&self) -> ViewPolicy {
        self.view
    }

    /// Marks the node as the editor's ([`Self::editor_only`]); it is not part
    /// of a secondary view.
    pub fn editor_only(mut self) -> Self {
        self.editor_only = true;
        self.main_only()
    }

    /// Registers why this node builds nothing where the capability it needs
    /// is absent; validation reports it as a warning.
    pub fn with_unsupported(mut self, reason: &'static str) -> Self {
        self.unsupported = Some(reason);
        self
    }

    /// [`with_unsupported`](Self::with_unsupported) where `supported` is false.
    pub fn with_unsupported_when(mut self, supported: bool, reason: &'static str) -> Self {
        if !supported {
            self.unsupported = Some(reason);
        }
        self
    }

    /// `params` with every declared parameter present.
    pub fn effective_params(&self, params: &Params) -> Params {
        let mut out = params.clone();
        for param in &self.params {
            out.entry(param.key.clone())
                .or_insert_with(|| param.default.clone());
        }
        out
    }

    /// The node's pins under `params`: the ports of its passes. Needs no
    /// device.
    pub fn ports(&self, params: &Params) -> Vec<PortDecl> {
        let values = param_values(&self.effective_params(params));
        let mut ports: Vec<PortDecl> = Vec::new();
        for declare in &self.declares {
            let mut io = Io::with_params(values.clone());
            declare(&mut io);
            for port in io.into_ports() {
                if !ports.contains(&port) {
                    ports.push(port);
                }
            }
        }
        ports
    }

    /// Adds the node's passes to `build.graph`, then checks them: every port
    /// of a pass the node adds itself is one of the node's pins (the passes of
    /// a [`NodeBuild::hidden`] service aside), and then runs its checks.
    pub fn run(&self, build: &mut NodeBuild<'_, '_>) -> Result<(), String> {
        let first = build.graph.pass_count();
        let gate = self.follower_gate.as_ref().and_then(|gate| gate(build.env));
        let outer = match gate {
            Some(gate) => Some(build.graph.set_follower_gate(Some(gate))),
            None => None,
        };
        let built = (self.build)(build);
        if let Some(outer) = outer {
            build.graph.set_follower_gate(outer);
        }
        built?;
        let added = first..build.graph.pass_count();
        self.check_pins(build, added.clone())?;
        for check in &self.checks {
            check(build.env, build.graph, added.clone())?;
        }
        Ok(())
    }

    /// The graph file wires a node by its pins, so a pass port the node did
    /// not declare could never be wired.
    fn check_pins(
        &self,
        build: &NodeBuild<'_, '_>,
        added: std::ops::Range<usize>,
    ) -> Result<(), String> {
        if added.is_empty() {
            return Ok(());
        }
        let pins = self.ports(build.params);
        // A node's inputs and outputs are saved apart, so a label is unique
        // on each side.
        let input = |pin: &PortDecl| pin.direction == Direction::Input;
        for (n, pin) in pins.iter().enumerate() {
            if pins[..n]
                .iter()
                .any(|other| other.label == pin.label && input(other) == input(pin))
            {
                return Err(format!(
                    "node `{}` declares two different ports called `{}`",
                    self.kind, pin.label
                ));
            }
        }
        let hidden = &build.env.hidden;
        for (index, (name, ports)) in build.graph.nodes().into_iter().enumerate() {
            if !added.contains(&index) || hidden.iter().any(|range| range.contains(&index)) {
                continue;
            }
            if let Some(port) = ports.iter().find(|port| !pins.contains(port)) {
                return Err(format!(
                    "node `{}` adds pass `{name}` whose port `{}` it does not declare \
                     (`NodeDescriptor::with_ports`)",
                    self.kind, port.label
                ));
            }
        }
        Ok(())
    }
}

/// The node types available to editors and the compiler.
#[derive(Clone, Default)]
pub struct NodeRegistry {
    nodes: BTreeMap<String, Arc<NodeDescriptor>>,
    /// The feature that registered each node kind ([`crate::Feature::id`]),
    /// for kinds a feature added through its [`crate::FeatureRegistrar`].
    /// A kind registered directly (the core nodes every graph has) has no
    /// entry: no feature owns it.
    owners: BTreeMap<String, &'static str>,
    /// Kinds a host knows exist but did not register, with why (a plugin that
    /// owns them is disabled). Validation names the reason instead of
    /// reporting an unknown kind.
    absent: BTreeMap<String, String>,
    marker: Option<MarkerFn>,
    preparers: Vec<PrepareFn>,
    finishers: Vec<FinishFn>,
    presenter: Option<Presenter>,
    /// Columns passes added on request write ([`NodeRegistry::supplies`]).
    supplied: Vec<&'static str>,
    scene_derivations: Vec<helio_core::SceneDerivationFactory>,
    swap_policy: helio_core::SwapPolicy,
    untraced_geometry: Vec<&'static str>,
    provisions: HashMap<TypeId, Vec<Arc<dyn Any + Send + Sync>>>,
}

/// Adds a performance marker after a node that asked for one; the second
/// argument is the node's kind.
pub type MarkerFn = Arc<dyn Fn(&mut NodeBuild<'_, '_>, &str) + Send + Sync>;

/// Runs once before any node of a graph is built: where the graph's builder
/// turns what it knows (a renderer's config, say) into the settings features
/// read, so a feature never reads the builder's own types.
pub type PrepareFn = Arc<dyn Fn(&mut BuildEnv<'_>) + Send + Sync>;

/// Runs once every node of a graph is built: where features that meet are
/// joined (a terrain's ground handed to foliage placement, say), since each
/// node only sees the graph built before it.
pub type FinishFn =
    Arc<dyn Fn(&mut BuildEnv<'_>, &mut RenderGraph) -> Result<(), String> + Send + Sync>;

/// What adds the pass presenting a graph no node of which writes the target:
/// run at build where that pass belongs, before whatever draws over the target.
/// `ports` are the pass's, so a checker knows what it needs.
#[derive(Clone)]
pub struct Presenter {
    pub ports: Vec<PortDecl>,
    pub build: FinishFn,
}

impl NodeRegistry {
    /// An empty registry (`helio_graph_asset::core_registry` adds the
    /// resource, scene-input and output nodes every graph needs).
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds or replaces a node type that no feature owns (a core node every
    /// graph has). A feature adds its nodes through
    /// [`crate::FeatureRegistrar::node`], which records it as their owner.
    pub fn register(&mut self, descriptor: NodeDescriptor) {
        self.owners.remove(&descriptor.kind);
        self.insert(descriptor);
    }

    /// Adds or replaces a node type registered by feature `feature`.
    pub(crate) fn register_owned(&mut self, descriptor: NodeDescriptor, feature: &'static str) {
        self.owners.insert(descriptor.kind.clone(), feature);
        self.insert(descriptor);
    }

    /// The feature that registered the node of `kind` (`None`: a core node,
    /// or no such node).
    pub fn feature_of(&self, kind: &str) -> Option<&'static str> {
        self.owners.get(kind).copied()
    }

    /// Every feature's node kinds, by feature id, each list in kind order:
    /// which feature contributed which nodes (a later feature that replaces
    /// a kind owns it).
    pub fn feature_nodes(&self) -> BTreeMap<&'static str, Vec<&str>> {
        let mut by_feature: BTreeMap<&'static str, Vec<&str>> = BTreeMap::new();
        for (kind, feature) in &self.owners {
            by_feature.entry(feature).or_default().push(kind.as_str());
        }
        by_feature
    }

    /// Records that node `kind` is not registered because of `reason` (a plugin
    /// that owns it is disabled): a graph naming it reports the reason (see
    /// [`Self::absence`]). A kind that is registered is not absent.
    pub fn mark_absent(&mut self, kind: impl Into<String>, reason: impl Into<String>) {
        let kind = kind.into();
        if !self.nodes.contains_key(&kind) {
            self.absent.insert(kind, reason.into());
        }
    }

    /// Why node `kind` is not registered, when a host said ([`Self::mark_absent`]).
    pub fn absence(&self, kind: &str) -> Option<&str> {
        self.absent.get(kind).map(String::as_str)
    }

    fn insert(&mut self, descriptor: NodeDescriptor) {
        self.absent.remove(&descriptor.kind);
        self.nodes
            .insert(descriptor.kind.clone(), Arc::new(descriptor));
    }

    /// Sets what adds a performance marker after nodes built `with_marker_after`.
    pub fn set_marker(&mut self, marker: MarkerFn) {
        self.marker = Some(marker);
    }

    pub fn marker(&self) -> Option<&MarkerFn> {
        self.marker.as_ref()
    }

    /// Names columns that passes added at build, on a reader's request, write
    /// (no node has a port for them), so a checker of a graph's asset does not
    /// report their readers as unconnected.
    pub fn supplies(&mut self, columns: &[&'static str]) {
        self.supplied.extend_from_slice(columns);
    }

    pub fn supplied(&self) -> &[&'static str] {
        &self.supplied
    }

    pub fn set_presenter(&mut self, presenter: Presenter) {
        self.presenter = Some(presenter);
    }

    pub fn presenter(&self) -> Option<&Presenter> {
        self.presenter.as_ref()
    }

    /// Adds a step run after every node of a graph is built.
    pub fn add_finisher(&mut self, finish: FinishFn) {
        self.finishers.push(finish);
    }

    /// Adds a step run before any node of a graph is built.
    pub fn add_preparer(&mut self, prepare: PrepareFn) {
        self.preparers.push(prepare);
    }

    /// Adds a scene derivation the registry's graphs bring (see
    /// [`helio_core::SceneDerivationFactory`]); a later one with the same
    /// name replaces the earlier.
    pub fn add_scene_derivation(&mut self, derivation: helio_core::SceneDerivationFactory) {
        self.scene_derivations
            .retain(|existing| existing.name != derivation.name);
        self.scene_derivations.push(derivation);
    }

    /// The scene derivations the features registered, in registration order.
    pub fn scene_derivations(&self) -> &[helio_core::SceneDerivationFactory] {
        &self.scene_derivations
    }

    /// Declares a scene buffer of drawn geometry that the scene's ray tracing
    /// does not see (see [`crate::FeatureRegistrar::untraced_geometry`]).
    pub fn add_untraced_geometry(&mut self, buffer: &'static str) {
        if !self.untraced_geometry.contains(&buffer) {
            self.untraced_geometry.push(buffer);
        }
    }

    /// The scene buffers of drawn geometry the scene's ray tracing does not
    /// see, as the features declared them.
    pub fn untraced_geometry(&self) -> &[&'static str] {
        &self.untraced_geometry
    }

    /// Adds a `value` of a type a frame contract defines (a lighting model,
    /// say); whoever reads the contract finds it with [`Self::provided`].
    /// The registry holds it by type and knows nothing of it.
    pub fn provide<T: Any + Send + Sync>(&mut self, value: T) {
        self.provisions
            .entry(TypeId::of::<T>())
            .or_default()
            .push(Arc::new(value));
    }

    /// The values of type `T` the features provided, in registration order.
    pub fn provided<T: Any>(&self) -> impl Iterator<Item = &T> {
        self.provisions
            .get(&TypeId::of::<T>())
            .into_iter()
            .flatten()
            .filter_map(|value| value.downcast_ref::<T>())
    }

    /// Declares what of the features' passes shader hot reload may swap
    /// without rebuilding the graph (see [`helio_core::SwapPolicy`]).
    pub fn add_swap_policy(&mut self, policy: &helio_core::SwapPolicy) {
        self.swap_policy = std::mem::take(&mut self.swap_policy).merged(policy);
    }

    /// What the features declared swappable.
    pub fn swap_policy(&self) -> &helio_core::SwapPolicy {
        &self.swap_policy
    }

    /// The steps run before any node is built, in registration order.
    pub fn preparers(&self) -> &[PrepareFn] {
        &self.preparers
    }

    /// The steps run after every node is built, in registration order.
    pub fn finishers(&self) -> &[FinishFn] {
        &self.finishers
    }

    /// The node types placed at `point`, by order then kind.
    pub fn placed(&self, point: ExtensionPoint) -> Vec<Arc<NodeDescriptor>> {
        let mut nodes: Vec<_> = self
            .nodes
            .values()
            .filter(|d| d.placement.is_some_and(|(p, _)| p == point))
            .cloned()
            .collect();
        nodes.sort_by(|a, b| {
            (a.placement.map(|(_, o)| o), &a.kind).cmp(&(b.placement.map(|(_, o)| o), &b.kind))
        });
        nodes
    }

    pub fn get(&self, kind: &str) -> Option<&Arc<NodeDescriptor>> {
        self.nodes.get(kind)
    }

    /// Every node type, ordered by category then title.
    pub fn list(&self) -> Vec<Arc<NodeDescriptor>> {
        let mut nodes: Vec<_> = self.nodes.values().cloned().collect();
        nodes.sort_by(|a, b| (&a.category, &a.title).cmp(&(&b.category, &b.title)));
        nodes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_core::graph::ports::{Access, Contract, Port, Texture, TextureType};

    const COLOR: Contract<Texture> = Contract::texture(
        "color",
        TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
    );

    #[allow(dead_code)] // only declared, never built
    struct Glow {
        color: Port<Texture>,
        history: Option<Port<Texture>>,
    }

    impl Ports for Glow {
        fn declare(io: &mut Io) -> Self {
            let temporal = io.toggle("temporal", "Temporal", false);
            Self {
                color: io.write("color", COLOR, Access::ColorAttachment),
                history: temporal.then(|| io.previous("history", COLOR)),
            }
        }
    }

    #[test]
    fn pins_and_parameters_come_from_the_declaration() {
        let node = pass_node("glow", "Glow", "Test", "", |_| Ok(())).with_ports::<Glow>();
        let keys: Vec<&str> = node.params.iter().map(|p| p.key.as_str()).collect();
        assert_eq!(keys, ["enabled", "temporal"]);
        let labels =
            |params: &Params| -> Vec<&str> { node.ports(params).iter().map(|p| p.label).collect() };
        assert_eq!(labels(&Params::new()), ["color"]);
        let on = Params::from([("temporal".to_string(), Value::from(true))]);
        assert_eq!(labels(&on), ["color", "history"]);
    }

    struct GlowPass(Vec<PortDecl>);

    impl helio_core::RenderPass for GlowPass {
        fn name(&self) -> &'static str {
            "Glow"
        }

        fn ports(&self) -> &[PortDecl] {
            &self.0
        }

        fn execute(&mut self, _: &mut helio_core::PassContext) -> helio_core::Result<()> {
            Ok(())
        }
    }

    /// The anti-aliasing node runs the resolve's own node, which may be the
    /// first to ask for the history: its passes are the pins of neither.
    #[test]
    fn a_services_passes_are_the_pins_of_no_node_around_it() {
        let glow = |build: &mut NodeBuild<'_, '_>| {
            let mut io = Io::default();
            Glow::declare(&mut io);
            build.graph.add_pass(Box::new(GlowPass(io.into_ports())));
            Ok(())
        };
        let around = |inner: NodeDescriptor| {
            NodeDescriptor::new("outer", "Outer", "Test", "", move |build| inner.run(build))
        };
        let asks = NodeDescriptor::new("inner", "Inner", "Test", "", move |b| b.hidden(glow));
        let adds = NodeDescriptor::new("inner", "Inner", "Test", "", glow).with_ports::<Glow>();

        let (device, queue) = wgpu::Device::noop(&Default::default());
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let camera = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let stats = helio_core::FrameStats::new(&device);
        let frame = FrameDesc {
            width: 64,
            height: 64,
            internal_width: 64,
            internal_height: 64,
            surface_format: wgpu::TextureFormat::Rgba8Unorm,
            xr: false,
        };
        let run = |node: NodeDescriptor| {
            let mut env = BuildEnv::new(&device, &queue, frame, &camera, &camera, &stats, true);
            node.run(&mut NodeBuild {
                graph: &mut RenderGraph::new(&device, &queue),
                env: &mut env,
                params: &Params::new(),
                node_id: "node",
            })
        };
        assert_eq!(run(around(asks)), Ok(()));
        // What the inner node adds itself is still the outer's to declare.
        assert!(run(around(adds)).is_err());
    }

    #[test]
    fn once_per_frame_wins_over_main_only() {
        let node = || NodeDescriptor::new("n", "N", "Test", "", |_| Ok(()));
        assert_eq!(node().view_policy(), ViewPolicy::PerView);
        assert_eq!(node().main_only().view_policy(), ViewPolicy::MainOnly);
        assert_eq!(node().editor_only().view_policy(), ViewPolicy::MainOnly);
        for both in [
            node().main_only().once_per_frame(),
            node().once_per_frame().main_only(),
        ] {
            assert_eq!(both.view_policy(), ViewPolicy::Shared);
        }
    }
}
