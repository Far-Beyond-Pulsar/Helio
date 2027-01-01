//! Compiles a graph asset into a Helio [`RenderGraph`], and wraps it as an
//! [`IntoGraph`] pipeline.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use helio::{GraphRebuilder, IntoGraph, PassBuildContext, PipelineFailure};
use helio_core::graph::host;
use helio_core::graph::ports::{
    apply_bypass, view_bindings, ColumnType, Direction, Node, Source, ViewPolicy,
};
use helio_core::RenderGraph;

use crate::asset::GraphAsset;
use crate::validate::{validate_with, Diagnostic, Plan, Severity};
use crate::wiring::{saved, wire, wiring};
use helio_feature_api::{BuildEnv, NodeBuild, NodeRegistry};

/// Builds `asset`'s graph. Fails with the validation errors, the message of
/// the first node that cannot build, or what is wrong with the built wiring.
pub fn compile(
    asset: &GraphAsset,
    registry: &NodeRegistry,
    env: &mut BuildEnv<'_>,
) -> Result<RenderGraph, Vec<Diagnostic>> {
    build_graph(asset, registry, env, Purpose::Pipeline)
}

/// Builds the graph of a secondary view (`env` holds its
/// [`helio_core::ViewDescription`]) from the pipeline's own asset: the nodes
/// that run per view, wired as the user wired them
/// ([`view_bindings`]). It is left unlocked; its requester imports what it
/// shares and locks it (`helio_core::view`).
pub fn compile_view(
    asset: &GraphAsset,
    registry: &NodeRegistry,
    env: &mut BuildEnv<'_>,
) -> Result<RenderGraph, Vec<Diagnostic>> {
    build_graph(asset, registry, env, Purpose::View)
}

/// What a graph is built for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Purpose {
    /// A pipeline a renderer runs: checked whole and locked.
    Pipeline,
    /// A secondary view's graph: it ends where its requester reads it.
    View,
}

/// What is reported when a node cannot build: whose it is, then why.
fn node_failure(registry: &NodeRegistry, id: &str, kind: &str, message: &str) -> String {
    let owner = match registry.feature_of(kind) {
        Some(feature) => format!(" of feature `{feature}`"),
        None => String::new(),
    };
    format!("node `{id}` (`{kind}`{owner}): {message}")
}

/// A node that takes this long to build is named in the log.
const SLOW_NODE_MS: f64 = 150.0;

/// The nodes a build adds passes for, and what a secondary view takes from its
/// requester.
struct Scope {
    /// Indices into the flat graph's nodes, in build order.
    build: Vec<usize>,
    /// Columns the requester supplies (a view's shared work).
    supplied: Vec<(String, ColumnType, Source)>,
    /// Nodes of the plan that run nowhere here, bypassed where they can be.
    skipped: Vec<usize>,
}

fn scope(flat: &GraphAsset, plan: &Plan, registry: &NodeRegistry, purpose: Purpose) -> Scope {
    let disabled: HashSet<usize> = plan.disabled.iter().copied().collect();
    if purpose == Purpose::Pipeline {
        return Scope {
            build: plan.order.clone(),
            supplied: Vec::new(),
            skipped: plan.disabled.clone(),
        };
    }
    let wiring = wiring(flat, &plan.all, registry);
    let nodes = wiring.nodes();
    let policy: Vec<ViewPolicy> = plan
        .all
        .iter()
        .map(|i| {
            if disabled.contains(i) {
                return ViewPolicy::MainOnly;
            }
            registry
                .get(&flat.nodes[*i].kind)
                .map_or(ViewPolicy::PerView, |d| d.view_policy())
        })
        .collect();
    let view = view_bindings(&wiring.table, &nodes, &policy);
    let skipped = plan
        .all
        .iter()
        .zip(&policy)
        .filter(|(_, p)| **p == ViewPolicy::MainOnly)
        .map(|(i, _)| *i)
        .collect();
    Scope {
        build: view.nodes.iter().map(|&n| plan.all[n]).collect(),
        supplied: view
            .bindings
            .columns
            .iter()
            .filter(|c| c.source == Source::Requester)
            .map(|c| (c.name.clone(), c.ty, Source::Requester))
            .collect(),
        skipped,
    }
}

/// Where the presenter goes among the nodes built, each given as its ports'
/// columns: nowhere when a node writes the target, or when none writes what the
/// presenter `reads` (there is nothing to present, and the target stays as the
/// host cleared it for whatever draws over it). Otherwise before the first node
/// that draws over the target, else after the last.
fn presenter_position(nodes: &[Vec<(&str, Direction)>], reads: &[&str]) -> Option<usize> {
    let written = |column: &str| {
        nodes
            .iter()
            .flatten()
            .any(|&(c, direction)| c == column && direction != Direction::Input)
    };
    let target_initialised = nodes
        .iter()
        .flatten()
        .any(|&(c, direction)| c == host::TARGET.name && direction == Direction::Output);
    if target_initialised || !reads.iter().all(|&column| written(column)) {
        return None;
    }
    let draws_over = |node: &Vec<(&str, Direction)>| {
        node.iter()
            .any(|&(c, direction)| c == host::TARGET.name && direction != Direction::Input)
    };
    Some(nodes.iter().position(draws_over).unwrap_or(nodes.len()))
}

fn build_graph(
    asset: &GraphAsset,
    registry: &NodeRegistry,
    env: &mut BuildEnv<'_>,
    purpose: Purpose,
) -> Result<RenderGraph, Vec<Diagnostic>> {
    let build_started = std::time::Instant::now();
    let mut node_times: Vec<(String, f64)> = Vec::new();
    let validation = validate_with(asset, registry, purpose == Purpose::Pipeline);
    for diagnostic in &validation.diagnostics {
        if diagnostic.severity == Severity::Warning {
            log::debug!("render graph `{}`: {diagnostic}", asset.name);
        }
    }
    let Some(plan) = validation.plan else {
        return Err(validation.diagnostics);
    };
    // The plan is about the flattened graph.
    let flat = validation.flat.unwrap_or_else(|| asset.clone());
    let scope = scope(&flat, &plan, registry, purpose);
    let mut graph = if env.owns_device {
        RenderGraph::new(env.device, env.queue)
    } else {
        RenderGraph::new_with_external_device(env.device, env.queue)
    };
    // OpenXR renders one D2 swapchain-layer view per eye, so graph targets stay
    // single-layer: the two-layer multiview allocator would mix D2Array
    // G-buffer attachments with the renderer's single-layer depth and fail wgpu
    // validation in the G-buffer.
    graph.with_xr_mode(false);
    if let Some(path) = std::env::var_os("PULSAR_PIPELINE_CACHE") {
        graph.enable_pipeline_cache_persistence(path);
    }

    env.insert_setting(helio_feature_api::PlannedNodes(
        scope
            .build
            .iter()
            .map(|&index| flat.nodes[index].kind.clone())
            .collect(),
    ));
    for prepare in registry.preparers() {
        prepare(env);
    }
    let mut present_before = None;
    if let (Purpose::Pipeline, Some(presenter)) = (purpose, registry.presenter()) {
        let columns: Vec<Vec<(&str, Direction)>> = scope
            .build
            .iter()
            .map(|&index| {
                let node = &flat.nodes[index];
                registry
                    .get(&node.kind)
                    .map_or_else(Vec::new, |descriptor| {
                        descriptor
                            .ports(&node.params)
                            .iter()
                            .map(|port| (port.column, port.direction))
                            .collect()
                    })
            })
            .collect();
        let reads: Vec<&str> = presenter
            .ports
            .iter()
            .filter(|port| port.direction == Direction::Input)
            .map(|port| port.column)
            .collect();
        present_before = presenter_position(&columns, &reads).map(|at| (at, presenter));
    }
    let present = |env: &mut BuildEnv<'_>, graph: &mut RenderGraph, at: usize| match present_before
    {
        Some((before, presenter)) if before == at => {
            (presenter.build)(env, graph).map_err(|message| {
                vec![Diagnostic {
                    severity: Severity::Error,
                    node: None,
                    message,
                }]
            })
        }
        _ => Ok(()),
    };
    // A secondary view's graph is not the build being counted.
    let counted = purpose == Purpose::Pipeline;
    for (built, &index) in scope.build.iter().enumerate() {
        if counted {
            helio_core::shader::report_build_nodes(built, scope.build.len());
        }
        if helio_core::shader::build_cancelled() {
            return Err(vec![Diagnostic {
                severity: Severity::Error,
                node: None,
                message: "the build was abandoned: the renderer's configuration changed".to_owned(),
            }]);
        }
        present(env, &mut graph, built)?;
        let node = &flat.nodes[index];
        let descriptor = registry
            .get(&node.kind)
            .expect("validated node kinds are registered");
        let params = descriptor.effective_params(&node.params);
        let first_pass = graph.pass_count();
        let node_started = std::time::Instant::now();
        {
            // What the node's passes allocate, now and in every frame, is the node's.
            let _vram_owner = helio_core::vram::node(&node.kind);
            graph.set_origin(Some(&node.id));
            let device = env.device;
            let mut build = NodeBuild {
                graph: &mut graph,
                env: &mut *env,
                params: &params,
                node_id: &node.id,
            };
            // What the GPU rejects while the node builds is the node's error.
            helio_core::shader::checked(device, || descriptor.run(&mut build))
                .and_then(|built| built)
                .map_err(|message| {
                    vec![Diagnostic {
                        severity: Severity::Error,
                        node: Some(node.id.clone()),
                        message: node_failure(registry, &node.id, &node.kind, &message),
                    }]
                })?;
            build.graph.set_origin(None);
            // Performance markers belong to the compiler, not to the graph: a node
            // that ends a phase asks for one, the registry says what it is.
            if descriptor.marker_after {
                if let Some(marker) = registry.marker() {
                    marker(&mut build, &node.kind);
                }
            }
        }
        // A node's passes create their GPU pipelines as they are built: the
        // nodes that take most of a pipeline's build are named in the log.
        let node_ms = node_started.elapsed().as_secs_f64() * 1000.0;
        let cost = helio_core::shader::take_build_cost();
        if node_ms >= SLOW_NODE_MS {
            log::info!(
                target: "helio::pipeline",
                "node `{}` ({}) built {} pass(es) in {:.0} ms: {} shader module(s) {:.0} ms, {} pipeline(s) {:.0} ms ({} without the driver cache)",
                node.id,
                node.kind,
                graph.pass_count() - first_pass,
                node_ms,
                cost.modules,
                cost.module_time.as_secs_f64() * 1000.0,
                cost.pipelines,
                cost.pipeline_time.as_secs_f64() * 1000.0,
                cost.uncached_pipelines
            );
        }
        node_times.push((node.id.clone(), node_ms));
    }
    if counted {
        helio_core::shader::report_build_nodes(scope.build.len(), scope.build.len());
    }
    present(env, &mut graph, scope.build.len())?;
    let nodes_ms = build_started.elapsed().as_secs_f64() * 1000.0;
    for finish in registry.finishers() {
        finish(env, &mut graph).map_err(|message| {
            vec![Diagnostic {
                severity: Severity::Error,
                node: None,
                message,
            }]
        })?;
    }

    graph.set_scene_derivations(registry.scene_derivations().to_vec());
    graph.set_untraced_geometry(registry.untraced_geometry().to_vec());

    let origins = bind(&mut graph, &flat, &plan, &scope, registry);

    let lock_started = std::time::Instant::now();
    if purpose == Purpose::Pipeline {
        graph.lock_sized(env.frame.render_size());
        if !graph.bind_errors().is_empty() {
            return Err(graph
                .bind_errors()
                .iter()
                .map(|e| {
                    Diagnostic::error(
                        origins.get(&e.node).map(String::as_str),
                        format!("pass `{}`, port `{}`: {:?}", e.node, e.port, e.kind),
                    )
                })
                .collect());
        }
        // Where a build's time goes, in the log: the nodes (most of it their
        // pipelines' compile, queued or not), locking the graph, and the
        // slowest nodes.
        node_times.sort_by(|a, b| b.1.total_cmp(&a.1));
        let slowest: Vec<String> = node_times
            .iter()
            .take(6)
            .map(|(id, ms)| format!("{id} {ms:.0} ms"))
            .collect();
        log::info!(
            target: "helio::pipeline",
            "graph `{}`: {} node(s) built in {:.0} ms (to here), locked in {:.0} ms; slowest: {}",
            asset.name,
            node_times.len(),
            nodes_ms,
            lock_started.elapsed().as_secs_f64() * 1000.0,
            slowest.join(", ")
        );
    }
    Ok(graph)
}

/// Gives the built graph the file's wiring: every pass of a node is bound as
/// the node's records say, hidden passes included, and the nodes that run
/// nowhere are bypassed. Returns the node each pass came from.
fn bind(
    graph: &mut RenderGraph,
    flat: &GraphAsset,
    plan: &Plan,
    scope: &Scope,
    registry: &NodeRegistry,
) -> HashMap<String, String> {
    let by_id: HashMap<&str, usize> = plan
        .all
        .iter()
        .enumerate()
        .map(|(at, &i)| (flat.nodes[i].id.as_str(), at))
        .collect();
    let passes = graph.nodes();
    let origins: Vec<Option<std::sync::Arc<str>>> =
        graph.pass_states().into_iter().map(|p| p.origin).collect();
    let built: HashSet<&str> = origins.iter().filter_map(|o| o.as_deref()).collect();
    // A node that runs nowhere still declares its ports, so what reads it can
    // be bypassed to what it read.
    let mut absent: Vec<(usize, usize)> = scope
        .skipped
        .iter()
        .copied()
        .chain(
            scope
                .build
                .iter()
                .copied()
                .filter(|&i| !built.contains(flat.nodes[i].id.as_str())),
        )
        .map(|i| (by_id[flat.nodes[i].id.as_str()], i))
        .collect();
    absent.sort_unstable();

    let mut ids = Vec::new();
    let mut ports = Vec::new();
    let mut runs = Vec::new();
    let mut records = BTreeMap::new();
    let mut origin_of = HashMap::new();
    let mut absent = absent.into_iter().peekable();
    let push_absent = |index: usize,
                       ids: &mut Vec<String>,
                       ports: &mut Vec<_>,
                       runs: &mut Vec<bool>,
                       records: &mut BTreeMap<String, _>| {
        let node = &flat.nodes[index];
        let Some(descriptor) = registry.get(&node.kind) else {
            return;
        };
        let id = format!("${}", node.id);
        records.insert(id.clone(), saved(node));
        ids.push(id);
        ports.push(descriptor.ports(&node.params));
        runs.push(false);
    };
    for ((pass, decls), origin) in passes.into_iter().zip(&origins) {
        let at = origin.as_deref().and_then(|o| by_id.get(o).copied());
        if let Some(at) = at {
            while let Some((_, index)) = absent.next_if(|(a, _)| *a < at) {
                push_absent(index, &mut ids, &mut ports, &mut runs, &mut records);
            }
            let node = &flat.nodes[plan.all[at]];
            records.insert(pass.clone(), saved(node));
            origin_of.insert(pass.clone(), node.id.clone());
        }
        ids.push(pass);
        ports.push(decls);
        runs.push(true);
    }
    for (_, index) in absent {
        push_absent(index, &mut ids, &mut ports, &mut runs, &mut records);
    }

    let mut wiring = wire(ids, ports, &records, &flat.columns, &scope.supplied);
    for problem in &wiring.problems {
        log::warn!("render graph `{}`: {problem}", flat.name);
    }
    let nodes: Vec<Node<'_>> = wiring
        .ids
        .iter()
        .zip(&wiring.ports)
        .map(|(id, ports)| Node { id, ports })
        .collect();
    apply_bypass(&mut wiring.table, &nodes, &runs);
    drop(nodes);
    // The graph's table has a row per pass only.
    let mut table = wiring.table;
    let row: HashMap<usize, usize> = runs
        .iter()
        .enumerate()
        .filter(|(_, runs)| **runs)
        .enumerate()
        .map(|(new, (old, _))| (old, new))
        .collect();
    table.ports = std::mem::take(&mut table.ports)
        .into_iter()
        .zip(&runs)
        .filter_map(|(ports, runs)| runs.then_some(ports))
        .collect();
    table.lists = std::mem::take(&mut table.lists)
        .into_iter()
        .filter_map(|((n, p), entries)| Some(((*row.get(&n)?, p), entries)))
        .collect();
    table.unwired = std::mem::take(&mut table.unwired)
        .into_iter()
        .filter_map(|(n, p)| Some((*row.get(&n)?, p)))
        .collect();
    graph.set_bindings(table);
    origin_of
}

/// Makes the asset a pipeline builds, from the build's environment (its
/// renderer config is the [`helio::RendererConfig`] setting). It may add
/// settings the asset's nodes read.
pub type MakeAsset = Arc<dyn Fn(&NodeRegistry, &mut BuildEnv<'_>) -> GraphAsset + Send + Sync>;

/// Where a pipeline's asset comes from.
#[derive(Clone)]
enum AssetSource {
    /// An authored asset, built as it is.
    Fixed(Arc<GraphAsset>),
    /// An asset made for each build (a shipped preset follows the config).
    Made(MakeAsset),
}

/// A graph asset as a pipeline for [`helio::RendererBuilder::with_graph`].
///
/// An asset that fails to build is the pipeline's failure
/// ([`PipelineFailure`]: the reason, every diagnostic, and a rebuilder so it can
/// be tried again), which the renderer shows on its output and logs. No other
/// graph is built in its place; the editor reports the same diagnostics where
/// they can be fixed.
///
/// The built graph reports the registry's [`helio_core::SwapPolicy`] to shader
/// hot reload: each feature declares which of its pass types may be swapped
/// alone or must be swapped together (`FeatureRegistrar::swappable`,
/// `swap_group`, `swap_shares`). Independence is a property of a pass's node
/// constructor, not of the graph it is in, so every graph of those nodes gets
/// it; a pass no feature vouches for rebuilds the graph whole.
pub struct GraphAssetPipeline {
    source: AssetSource,
    registry: Arc<NodeRegistry>,
}

impl GraphAssetPipeline {
    pub fn new(asset: Arc<GraphAsset>, registry: Arc<NodeRegistry>) -> Self {
        Self {
            source: AssetSource::Fixed(asset),
            registry,
        }
    }

    /// A pipeline whose asset `make` makes on every build, resizes and
    /// shader reloads included, so it follows the renderer config.
    pub fn made(make: MakeAsset, registry: Arc<NodeRegistry>) -> Self {
        Self {
            source: AssetSource::Made(make),
            registry,
        }
    }
}

/// The graphs of a pipeline's secondary views: its registry and settings, the
/// view's description and size (`helio_core::ViewGraphSource`).
struct AssetViews {
    registry: Arc<NodeRegistry>,
    /// The asset the pipeline itself was built from.
    asset: Arc<GraphAsset>,
    config: helio::RendererConfig,
    debug_state: Arc<std::sync::Mutex<helio::DebugDrawState>>,
    debug_camera_buffer: wgpu::Buffer,
    scene_db: helio::SceneDbHandle,
}

impl helio_core::ViewGraphSource for AssetViews {
    fn build(&self, build: &helio_core::ViewBuild<'_>) -> Result<RenderGraph, String> {
        let mut env = BuildEnv::new(
            build.device,
            build.queue,
            helio_feature_api::FrameDesc {
                width: build.width,
                height: build.height,
                internal_width: build.width,
                internal_height: build.height,
                surface_format: self.config.surface_format,
                xr: false,
            },
            build.camera_buffer,
            &self.debug_camera_buffer,
            build.stats,
            false,
        )
        .with_feature_settings(&self.config.features)
        .with_setting(self.config.clone())
        .with_setting(self.debug_state.clone())
        .with_setting(self.scene_db.clone())
        .with_setting(build.description);
        let mut graph =
            compile_view(&self.asset, &self.registry, &mut env).map_err(|diagnostics| {
                diagnostics
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("; ")
            })?;
        graph.set_swap_policy(self.registry.swap_policy().clone());
        Ok(graph)
    }
}

impl IntoGraph for GraphAssetPipeline {
    fn into_graph(
        self: Box<Self>,
        ctx: PassBuildContext<'_>,
    ) -> Result<RenderGraph, PipelineFailure> {
        build(Arc::new(*self), ctx)
    }

    fn duplicate(&self) -> Option<Box<dyn IntoGraph>> {
        Some(Box::new(Self {
            source: self.source.clone(),
            registry: Arc::clone(&self.registry),
        }))
    }
}

/// The [`BuildEnv`] for a renderer build context: its frame, plus the
/// renderer's config, debug-draw state and scene handle as settings (the
/// default passes' nodes read them; a feature reads its own settings type).
pub fn build_env<'e>(ctx: &PassBuildContext<'e>) -> BuildEnv<'e> {
    let config = &ctx.config;
    BuildEnv::new(
        ctx.device,
        ctx.queue,
        helio_feature_api::FrameDesc {
            width: config.width,
            height: config.height,
            internal_width: config.internal_width(),
            internal_height: config.internal_height(),
            surface_format: config.surface_format,
            xr: config.enable_xr,
        },
        ctx.camera_buffer,
        ctx.debug_camera_buffer,
        ctx.stats,
        ctx.owns_device,
    )
    .with_feature_settings(&ctx.config.features)
    .with_setting(ctx.config.clone())
    .with_setting(ctx.debug_state.clone())
    .with_setting(ctx.scene_db.clone())
}

/// What a pipeline's failure says about the diagnostics `asset` did not build
/// with: the errors first, then the warnings (routing findings among them).
/// A diagnostic prints as `error: ...` or `warning: ...`, the severity marker
/// the status screen reads from a detail line
/// (`helio_pass_status_screen::Severity`).
fn failure(name: &str, diagnostics: &[Diagnostic], rebuilder: GraphRebuilder) -> PipelineFailure {
    let errors = diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .count();
    let warnings = diagnostics.len() - errors;
    let ordered = diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .chain(
            diagnostics
                .iter()
                .filter(|d| d.severity == Severity::Warning),
        );
    PipelineFailure::new(format!(
        "render graph `{name}` does not build ({errors} error(s), {warnings} warning(s))"
    ))
    .with_details(ordered.map(ToString::to_string))
    .with_rebuilder(rebuilder)
}

fn build(
    pipeline: Arc<GraphAssetPipeline>,
    ctx: PassBuildContext<'_>,
) -> Result<RenderGraph, PipelineFailure> {
    // What the build allocates outside a node (preparers, finishers) is the renderer's.
    let _vram_owner = helio_core::vram::helio();
    let mut env = build_env(&ctx);
    let asset = match &pipeline.source {
        AssetSource::Fixed(asset) => Arc::clone(asset),
        AssetSource::Made(make) => Arc::new(make(&pipeline.registry, &mut env)),
    };
    // Resize, shader reload and a retry after a failure rebuild the same way.
    let owns_device = ctx.owns_device;
    let scene_db = ctx.scene_db.clone();
    let rebuilder: GraphRebuilder = {
        let pipeline = Arc::clone(&pipeline);
        Arc::new(
            move |device, queue, config, debug_state, camera, debug_camera, stats| {
                build(
                    Arc::clone(&pipeline),
                    PassBuildContext {
                        device,
                        queue,
                        config,
                        debug_state,
                        camera_buffer: camera,
                        debug_camera_buffer: debug_camera,
                        stats,
                        owns_device,
                        scene_db: scene_db.clone(),
                    },
                )
            },
        )
    };
    match compile(&asset, &pipeline.registry, &mut env) {
        Ok(mut graph) => {
            // What the features declared of their passes.
            graph.set_swap_policy(pipeline.registry.swap_policy().clone());
            graph.set_view_budget(ctx.config.views);
            graph.set_view_source(Arc::new(AssetViews {
                registry: Arc::clone(&pipeline.registry),
                asset: Arc::clone(&asset),
                config: ctx.config.clone(),
                debug_state: ctx.debug_state.clone(),
                debug_camera_buffer: ctx.debug_camera_buffer.clone(),
                scene_db: ctx.scene_db.clone(),
            }));
            graph.set_graph_data(rebuilder);
            Ok(graph)
        }
        Err(diagnostics) => Err(failure(&asset.name, &diagnostics, rebuilder)),
    }
}

#[cfg(test)]
mod presenter_tests {
    use super::*;

    #[test]
    fn only_a_chain_with_nothing_drawing_the_target_is_presented() {
        use Direction::{Input, Modify, Output};
        let target = host::TARGET.name;
        let chain = vec![("color", Output)];
        let overlay = vec![(target, Modify)];
        let tone_map = vec![("color", Input), (target, Output)];
        let at = |nodes: &[Vec<(&str, Direction)>]| presenter_position(nodes, &["color"]);

        assert_eq!(at(&[chain.clone()]), Some(1));
        assert_eq!(at(&[chain.clone(), overlay.clone()]), Some(1));
        assert_eq!(at(&[chain, tone_map]), None);
        // Nothing on the chain: what the host cleared the target to stays.
        assert_eq!(at(&[overlay]), None);
        assert_eq!(at(&[]), None);
    }
}
