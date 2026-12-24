//! Shader hot reload: the renderer side (feature `shader-hot-reload`).
//!
//! `helio_core::shader::hot` watches the `.wgsl` files the built shaders have in
//! them, validates edits on the CPU and records accepted
//! ones. A pass bakes its shader into pipelines in `new()`, so a new shader
//! text only matters once the pass is built again. This module has a
//! replacement graph built from the stored [`GraphRebuilder`](super::GraphRebuilder),
//! off the frame thread as any pipeline is (`pipeline_control`), while the
//! frames keep drawing the graph with the old shaders. The first frame that
//! finds it done either
//!
//! * swaps in only the passes whose shaders changed, leaving every other pass
//!   (and the history, residency and caches it owns) exactly as it was
//!   ([`ReloadMode::Selective`]), or
//! * installs the whole replacement ([`ReloadMode::Full`]) when the change
//!   cannot be attributed to passes, the graph's builder does not vouch for
//!   swapping them, or the replacement is not the same pass sequence.
//!
//! Attribution is framework-level: the changed files map to the crates that
//! embedded them (`hot::attribute_changes`) and a pass belongs to a crate when
//! its type path starts with the crate's name. No pass carries reload logic.
//! Which passes may be swapped together is the graph builder's
//! [`SwapPolicy`](helio_core::SwapPolicy); see its docs for the audit.
//!
//! What a pass compiles when a frame first asks for it (a material's pipeline)
//! is not in the build: the replacement is held back until its passes have the
//! pipelines the ones on the screen draw with (`RenderGraph::prewarm`).
//!
//! An edit accepted while a replacement builds starts the build again with
//! both; one accepted while the pipeline is being changed for another reason
//! waits for that change. A host whose builds block
//! ([`Renderer::set_blocking_builds`]) gets the edit in the frame that finds it.
//!
//! The rebuild runs inside a validation error scope and a panic guard, so a
//! shader that passes the CPU check but fails pipeline creation (or a pass
//! whose `new()` panics on a changed interface) leaves the current graph
//! running, rolls the rejected text back out of the override table and reports
//! the error instead of tearing the frame down.
//!
//! The replacement graph is always built in full (a pass can only be built by
//! its constructor), but it takes over the modules and pipelines of the graph
//! it replaces that the edit leaves as they are (`shader::reuse`), so what is
//! compiled is the edited shaders; what a selective swap saves is state.

use std::sync::Arc;
use std::time::Instant;

use helio_core::graph::{plan_selective_swap, SwapPlan};
use helio_core::shader::hot;
use helio_core::shader::reuse::{BuiltPipelines, Reused};
use helio_core::RenderGraph;

use super::pipeline_control::BuildKind;
use super::pipeline_status::PipelineFailure;
use super::renderer_impl::Renderer;

/// How the most recent shader reload was applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReloadMode {
    /// Only these passes were replaced (by [`RenderPass::name`](helio_core::RenderPass::name),
    /// without repeats); every other pass kept its state.
    Selective { passes: Vec<&'static str> },
    /// The whole graph was rebuilt, and the state of passes that do not opt
    /// into `inherit_persistent_state` was reset. `reason` says why a
    /// selective swap was not possible.
    Full { reason: String },
}

/// What the editor shows about shader hot reload.
#[derive(Clone, Debug, Default)]
pub struct ShaderReloadStatus {
    /// Generation of the shader sources the running graph was built from.
    pub generation: u64,
    /// Why the most recent edit or rebuild was rejected, if it was: a
    /// rebuild failure, otherwise the watcher's naga diagnostics (with lines
    /// mapped back to the edited file). A file whose rebuild was rejected is
    /// rolled back to its previous accepted text and keeps its entry until a
    /// later edit to it is accepted and applied.
    pub last_error: Option<String>,
    /// When the running graph was last rebuilt for a shader change.
    pub last_reload: Option<Instant>,
    /// How the last applied reload was done; `None` before the first.
    pub last_mode: Option<ReloadMode>,
    /// The pipelines the last applied reload took over from the graph it
    /// replaced, and those it compiled.
    pub pipelines: Reused,
    /// Edited files of the last applied reload that no shader has been built
    /// from yet: what draws them is built when it is first needed, or belongs
    /// to the scene and not to the pipeline, and is built with the next
    /// renderer.
    pub not_reached: Vec<std::path::PathBuf>,
}

/// Frames after which a shader that is built when it is first needed has been.
const FRAMES_TO_NEED_A_SHADER: u32 = 120;

/// Renderer-owned hot-reload bookkeeping.
pub(crate) struct ShaderReloadState {
    watcher_started: bool,
    warned_no_rebuilder: bool,
    /// The edits looked at so far, taken or refused.
    seen: u64,
    /// The edits the graph draws with.
    generation: u64,
    rebuild_error: Option<String>,
    last_reload: Option<Instant>,
    last_mode: Option<ReloadMode>,
    pipelines: Reused,
    /// The last applied edits, and the frames left before the log names those
    /// no shader was built from.
    applied: Option<(hot::ReloadBatch, u32)>,
    /// The edits the build in flight is for, and their generation.
    building: Option<(hot::ReloadBatch, u64)>,
}

impl Default for ShaderReloadState {
    /// For a renderer about to build its first graph, which reads every edit
    /// accepted so far.
    fn default() -> Self {
        let generation = hot::generation();
        Self {
            watcher_started: false,
            warned_no_rebuilder: false,
            seen: generation,
            generation,
            rebuild_error: None,
            last_reload: None,
            last_mode: None,
            pipelines: Reused::default(),
            applied: None,
            building: None,
        }
    }
}

impl ShaderReloadState {
    /// Whether an edit waits for a frame to take it: a host that only draws
    /// when something changed asks.
    pub(crate) fn has_edits(&self) -> bool {
        self.watcher_started && hot::enabled() && hot::generation() > self.seen
    }

    /// The running graph has the edits of `generation`, `batch` the last.
    fn applied(&mut self, batch: hot::ReloadBatch, generation: u64, mode: ReloadMode) {
        hot::commit_reload(&batch);
        self.generation = generation;
        self.rebuild_error = None;
        self.last_reload = Some(Instant::now());
        self.last_mode = Some(mode);
        self.applied = Some((batch, FRAMES_TO_NEED_A_SHADER));
    }

    /// Says, once, which edits nothing drawn since they were applied uses.
    fn report_not_reached(&mut self) {
        let Some((batch, frames)) = self.applied.as_mut().filter(|(_, frames)| *frames > 0) else {
            return;
        };
        *frames -= 1;
        if *frames > 0 {
            return;
        }
        for path in hot::not_reached(batch) {
            log::warn!(
                "[helio-shader] {} was accepted, but nothing drawn since uses it: the edit \
                 shows once what does is built again (open the view again)",
                path.display()
            );
        }
    }
}

impl Renderer {
    /// Takes accepted shader edits and starts building the graph with them.
    /// Call once per frame at a frame boundary; `render` already does. Cheap
    /// when nothing changed (one atomic swap).
    ///
    /// The first call starts the file watcher.
    pub fn poll_shader_reload(&mut self) {
        if !self.shader_reload.watcher_started {
            // Nothing to watch until a pass registers a shader it can locate
            // on disk; a build with no source tree never spawns the thread.
            if !hot::enabled() {
                self.shader_reload.watcher_started = true;
                return;
            }
            if !hot::has_registered() {
                return;
            }
            self.shader_reload.watcher_started = true;
            hot::start_watcher(Vec::new());
        }
        self.shader_reload.report_not_reached();
        let reloading = self
            .pipeline_build
            .as_ref()
            .map(|build| build.kind() == BuildKind::ShaderReload);
        if reloading != Some(true) {
            if let Some((batch, generation)) = self.shader_reload.building.take() {
                // A pipeline change took the build's place: it reads the
                // latest sources, these edits among them.
                self.shader_reload.applied(
                    batch,
                    generation,
                    ReloadMode::Full {
                        reason: "the pipeline was changed meanwhile".to_owned(),
                    },
                );
            }
        }
        if reloading == Some(false) || hot::generation() <= self.shader_reload.seen {
            return;
        }
        helio_core::cpu_scope!("Helio: shader hot reload");
        let generation = hot::generation();
        self.shader_reload.seen = generation;
        // Everything accepted since what is drawn; a build in flight with
        // some of it started from older text, and is abandoned below.
        let batch = hot::begin_reload(self.shader_reload.generation);

        // A status screen is a graph of its own, built from its own shader:
        // build it again so it draws with the edit, whatever becomes of the
        // pipeline below.
        let showing_status = !self.pipeline_status.is_ready();
        self.redraw_status_screen();

        if self.pending_rebuild {
            // The pending rebuild builds the graph from the latest sources
            // anyway (the override table is global); don't build twice.
            self.shader_reload.applied(
                batch,
                generation,
                ReloadMode::Full {
                    reason: "a graph rebuild was already pending".to_owned(),
                },
            );
            return;
        }
        if self.graph_rebuilder.is_none() {
            if showing_status {
                // No pipeline to rebuild: the screen is all there is.
                self.shader_reload.applied(
                    batch,
                    generation,
                    ReloadMode::Full {
                        reason: "the status screen was built again".to_owned(),
                    },
                );
                return;
            }
            if !self.shader_reload.warned_no_rebuilder {
                self.shader_reload.warned_no_rebuilder = true;
                log::warn!(
                    "[helio-shader] a shader changed but this renderer has no graph rebuilder; \
                     hot reload needs a graph built with a rebuilder (set_graph_with_builder / \
                     set_rebuilder)"
                );
            }
            return;
        }
        if batch.paths.is_empty() {
            // Another renderer refused the edits, and they were taken back.
            self.shader_reload.generation = generation;
            return;
        }

        if self.shader_reload.building.is_some() {
            self.pipeline_build = None;
        }
        self.shader_reload.building = Some((batch, generation));
        self.begin_build_again(BuildKind::ShaderReload);
        if self.blocking_builds {
            self.finish_pipeline_build(true);
        }
    }

    /// What the build of an edited shader takes over from the graph that
    /// draws, and the crates it does not; nothing when the edit cannot be
    /// attributed.
    pub(crate) fn pipelines_to_keep(&self) -> (Option<Arc<BuiltPipelines>>, Vec<String>) {
        let Some((batch, _)) = &self.shader_reload.building else {
            return (None, Vec::new());
        };
        let attribution = hot::attribute_changes(&batch.paths);
        if !attribution.is_complete() {
            return (None, Vec::new());
        }
        (self.graph.built_pipelines(), attribution.crates())
    }

    /// The build with the edited shaders ended: its passes, or all of it, go
    /// into service, or the edits are taken back.
    pub(crate) fn finish_shader_reload(
        &mut self,
        built: Result<RenderGraph, PipelineFailure>,
        started: Instant,
        built_for: (u32, u32, f32),
    ) {
        let Some((batch, generation)) = self.shader_reload.building.take() else {
            return;
        };
        let mut replacement = match built {
            Ok(replacement) => replacement,
            Err(failure) if !self.pipeline_status.is_ready() => {
                // Still not building: the screen says why, and the edit that
                // was applied to it stays.
                self.fail_current_pipeline(failure);
                self.shader_reload.generation = generation;
                self.shader_reload.last_reload = Some(Instant::now());
                return;
            }
            // The replacement is dropped; the old graph (and its persistent
            // state, which nothing has touched yet) keeps running.
            Err(failure) => {
                self.reject_reload(&batch, format!("the pipeline does not build: {failure}"));
                return;
            }
        };
        if let Some(size) = self.size_since(built_for) {
            replacement.resize(size);
        }

        let pipelines = replacement
            .built_pipelines()
            .map_or_else(Reused::default, |built| built.count());
        let mode = self.apply_replacement(replacement, &batch.paths);
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        match &mode {
            ReloadMode::Selective { passes } => log::info!(
                "[helio-shader] selective reload for shader generation {generation}: swapped {} \
                 ({} pass type(s)), every other pass kept its state ({elapsed_ms:.1}ms)",
                passes.join(", "),
                passes.len()
            ),
            ReloadMode::Full { reason } => log::info!(
                "[helio-shader] full graph rebuild for shader generation {generation} \
                 ({reason}) in {elapsed_ms:.1}ms"
            ),
        }
        log::info!(
            "[helio-shader] {} pipeline(s) compiled for it, {} taken over",
            pipelines.compiled,
            pipelines.reused
        );
        self.shader_reload.applied(batch, generation, mode);
        self.shader_reload.pipelines = pipelines;
    }

    /// Puts `replacement` into service for the shader edits in `changed`:
    /// selectively if the change can be attributed to swappable passes,
    /// otherwise by replacing the whole graph.
    fn apply_replacement(
        &mut self,
        mut replacement: RenderGraph,
        changed: &[std::path::PathBuf],
    ) -> ReloadMode {
        match self.try_selective_swap(&mut replacement, changed) {
            Ok(passes) => ReloadMode::Selective { passes },
            Err(reason) => {
                // A fresh `PipelineFormatCache` comes with the new graph, so
                // there is no stale pipeline to clear here.
                self.install_replacement_graph(replacement);
                // Phase 1 behaviour: the rebuilt graph may not clear the target.
                self.clear_target_next_frame = true;
                ReloadMode::Full { reason }
            }
        }
    }

    /// The passes of `replacement` that carry the shader edits in `changed`,
    /// or why it has to be used whole.
    fn plan_swap(
        &self,
        replacement: &RenderGraph,
        changed: &[std::path::PathBuf],
    ) -> Result<SwapPlan, String> {
        if !self.pipeline_status.is_ready() {
            // A status screen has no passes of the pipeline to swap.
            return Err("the pipeline is not rendering".to_owned());
        }
        let attribution = hot::attribute_changes(changed);
        if !attribution.is_complete() {
            let reason = if attribution.unattributed.is_empty() {
                "the change affects no registered shader".to_owned()
            } else {
                attribution.unattributed.join("; ")
            };
            return Err(format!("change not attributable to passes: {reason}"));
        }

        let live = self.graph.pass_identities();
        let fresh = replacement.pass_identities();
        plan_selective_swap(
            &live,
            &fresh,
            &attribution.crates(),
            replacement.swap_policy(),
        )
    }

    /// Has the passes of `replacement` that are about to draw compile what
    /// drawing takes before they do.
    pub(crate) fn prewarm_shader_reload(&self, replacement: &mut RenderGraph) {
        let Some((batch, _)) = &self.shader_reload.building else {
            return;
        };
        let plan = self.plan_swap(replacement, &batch.paths).ok();
        replacement.prewarm(&self.graph, plan.as_ref().map(|plan| &plan.picks[..]));
    }

    /// Moves the passes the change affects from `replacement` into the live
    /// graph. On `Err` nothing was changed and `replacement` is intact.
    fn try_selective_swap(
        &mut self,
        replacement: &mut RenderGraph,
        changed: &[std::path::PathBuf],
    ) -> Result<Vec<&'static str>, String> {
        let plan = self.plan_swap(replacement, changed)?;
        self.graph.check_swap(replacement, &plan.picks)?;

        // New passes get the settings the host applies to every rebuilt graph
        // before they are moved, so they match the passes around them.
        self.apply_post_build_settings(replacement);
        self.graph.swap_passes_from(replacement, &plan.picks)?;
        self.graph
            .set_built_pipelines(replacement.built_pipelines());
        self.graph_revision += 1;
        Ok(plan.pass_names)
    }

    /// What `install_replacement_graph` and `replace_graph` apply to a freshly
    /// built graph, for a graph whose passes are about to be moved instead.
    fn apply_post_build_settings(&self, graph: &mut RenderGraph) {
        if let Some(hook) = &self.graph_rebuild_hook {
            hook(graph, &self.device);
        }
    }

    /// Keeps the previous graph and puts the files of `batch` back to the text
    /// they had before it, so the rejected text does not fail later reloads.
    fn reject_reload(&mut self, batch: &hot::ReloadBatch, reason: String) {
        hot::reject_reload(batch, &reason);
        log::error!(
            "[helio-shader] hot reload failed, keeping the previous graph and restoring the \
             previous text of {} file(s): {reason}",
            batch.paths.len()
        );
        self.shader_reload.rebuild_error = Some(reason);
    }

    /// Current hot-reload state, for the editor to display.
    pub fn shader_reload_status(&self) -> ShaderReloadStatus {
        let last_error = self.shader_reload.rebuild_error.clone().or_else(|| {
            let errors = hot::last_errors();
            if errors.is_empty() {
                None
            } else {
                Some(
                    errors
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join("\n"),
                )
            }
        });
        ShaderReloadStatus {
            generation: self.shader_reload.generation,
            last_error,
            last_reload: self.shader_reload.last_reload,
            last_mode: self.shader_reload.last_mode.clone(),
            pipelines: self.shader_reload.pipelines,
            not_reached: self
                .shader_reload
                .applied
                .as_ref()
                .map_or_else(Vec::new, |(batch, _)| hot::not_reached(batch)),
        }
    }
}
