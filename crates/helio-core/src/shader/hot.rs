//! Shader hot reload (feature `shader-hot-reload`, native targets only).
//!
//! Editing a `.wgsl` file while the app runs recompiles it and lets the host
//! rebuild its render graph with the new source. No pass carries hot-reload
//! logic: a pass only builds its shader through [`module`](super::module)/
//! [`module_with`](super::module_with). A file handed over whole
//! ([`include_wgsl!`](crate::include_wgsl)) says which file it is; a text put
//! together in Rust is searched for the files in it ([`composed`]).
//!
//! # Shape
//!
//! * A global registry records every registered shader file (and every
//!   snippet/prelude file they expand against), every composed shader with
//!   the files found in it, and holds the *override table*: path -> latest
//!   accepted source text.
//! * [`module_with`](super::module_with) consults the override table, so any
//!   shader created after an accepted change compiles the new text.
//! * [`start_watcher`] spawns a thread that watches the registered files'
//!   directories. A change is read, expanded exactly as the runtime would
//!   (`resolve_with`) and validated on the CPU with naga. If it fails, the
//!   diagnostic is stored (line mapped back to the original file), logged, and
//!   the old source is kept. If it passes, the override is stored and the
//!   [`generation`] is bumped.
//! * Every renderer of the process reloads by itself: it compares
//!   [`generation`] with the one it last saw at a frame boundary, and builds
//!   what owns pipelines again, off the frame. [`begin_reload`] gives it the
//!   files accepted since the text it draws with; [`attribute_changes`]
//!   maps those paths to the crates (and so the passes) that own the shaders
//!   they affect, so the host can replace only those. Helio's
//!   `Renderer::poll_shader_reload` does, falling back to rebuilding the
//!   whole graph for anything it cannot attribute. [`commit_reload`] says the
//!   edits are drawn.
//! * If the host instead rejects the rebuild (the GPU refused the shader),
//!   [`reject_reload`] puts the files no renderer has drawn yet back the way
//!   they were, so the rejected text does not keep failing later reloads.
//! * After the rebuild, [`not_reached`] names the edited files no shader was
//!   built from, so an edit the running pipeline cannot show says so.
//!
//! # Locating files
//!
//! `include_str!` embeds the text but forgets where it came from.
//! [`include_wgsl!`](crate::include_wgsl) also records the crate's manifest
//! dir, `file!()` and the relative path; [`resolve_in`] joins them against a
//! list of candidate roots (`HELIO_SHADER_ROOT` first, then the manifest dir,
//! then the ancestors of the current dir and executable) until a file exists.
//! A shader that cannot be located is skipped (not hot reloadable) and
//! logged once. With `HELIO_SHADER_FROM_DISK=1` every located file starts
//! from its text on disk rather than the text built in, so a binary runs
//! against edited shaders without a rebuild.
//!
//! The files a composed shader is searched for are those of the *source
//! tree*: the workspace the binary was built in, found from the path of a
//! source file that builds a shader ([`tree_root`]) and read once, on the
//! watcher's thread. A file edited since the binary was built is not in any
//! text built in, so an edit of it only shows after the next build; the log
//! says so when it is saved.
//!
//! # Limits
//!
//! * Shaders with no entry point (fragments concatenated by Rust code) cannot
//!   be validated alone, so they are accepted unvalidated; the host's GPU
//!   error scope is the safety net for those.
//! * An edit of lines Rust rewrites before the shader is built (a hook's
//!   marker, a constant it fills in) has no place in the text that comes out,
//!   and needs a build. WGSL written in a Rust string has no file and is not
//!   reloadable.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::panic::Location;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::{ShaderSnippet, ShaderSource, TextSource, PRELUDE, PRELUDE_FILE};

mod composed;

use composed::{Composed, ComposedShader, SourceTree};

/// Quiet period after the last file event before a change is processed.
/// Editors emit several events per save (truncate, write, rename).
const DEBOUNCE: Duration = Duration::from_millis(150);

/// A `.wgsl` file embedded into the binary, with enough identity to find it on
/// disk at runtime. Built by [`include_wgsl!`](crate::include_wgsl).
#[derive(Clone, Copy, Debug)]
pub struct ShaderFile {
    /// The text embedded at compile time (`include_str!`).
    pub embedded: &'static str,
    /// `CARGO_MANIFEST_DIR` of the crate that embedded the file.
    pub manifest_dir: &'static str,
    /// `module_path!()` of the embedding module, which starts with the name
    /// of its crate.
    pub module: &'static str,
    /// `file!()` of the embedding source file.
    pub file: &'static str,
    /// The path given to `include_str!`, relative to `file`.
    pub rel: &'static str,
}

/// A shader edit that failed validation.
#[derive(Clone, Debug)]
pub struct ShaderDiagnostic {
    /// The file that was edited and rejected.
    pub path: PathBuf,
    /// 1-based line in the original file, when it could be determined.
    pub line: Option<u32>,
    /// What naga reported.
    pub message: String,
}

impl fmt::Display for ShaderDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.line {
            Some(line) => write!(f, "{}:{}: {}", self.path.display(), line, self.message),
            None => write!(f, "{}: {}", self.path.display(), self.message),
        }
    }
}

/// Why [`validate_wgsl`] rejected a source.
#[derive(Clone, Debug)]
pub struct ShaderError {
    /// 1-based line in the original file; `None` when unknown or inside the
    /// prepended prelude/snippet text.
    pub line: Option<u32>,
    pub message: String,
}

struct ShaderEntry {
    label: String,
    embedded: &'static str,
    snippets: Vec<ShaderSnippet>,
    /// Whether the file is valid WGSL on its own once expanded. `false` for
    /// sources a pass rewrites in Rust before compiling (see
    /// [`source_text`](super::source_text)), which only the GPU can judge.
    validate: bool,
    /// The crate that embedded the file, as written in a type path.
    crate_name: String,
}

/// The crate a module path is in (`helio_pass_fxaa::shaders` ->
/// `helio_pass_fxaa`): what the type path of its passes starts with.
fn crate_name_of(module: &str) -> &str {
    module.split("::").next().unwrap_or(module)
}

/// A shader the changed files affect, and the crate whose pass builds it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ShaderOwner {
    /// Owning crate, as written in a type path (`helio_pass_fxaa`).
    pub crate_name: String,
    /// The label the shader was registered under.
    pub label: String,
}

/// Which shaders a set of changed files affects.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Attribution {
    /// Every affected shader with a known owner, sorted, without repeats.
    pub owners: Vec<ShaderOwner>,
    /// Reasons some change could not be attributed. Non-empty means the host
    /// must not assume `owners` is the full set of affected passes.
    pub unattributed: Vec<String>,
}

impl Attribution {
    /// Whether `owners` is known to cover every pass the change affects.
    pub fn is_complete(&self) -> bool {
        self.unattributed.is_empty() && !self.owners.is_empty()
    }

    /// The distinct owning crates, sorted.
    pub fn crates(&self) -> Vec<String> {
        let mut crates: Vec<String> = self.owners.iter().map(|o| o.crate_name.clone()).collect();
        crates.dedup(); // `owners` is sorted by crate first
        crates
    }
}

/// The files accepted since the text a renderer draws with, from
/// [`begin_reload`].
#[derive(Debug, Default)]
pub struct ReloadBatch {
    /// The changed files, sorted.
    pub paths: Vec<PathBuf>,
    /// What was accepted for each when the batch was taken.
    taken: Vec<Accepted>,
}

/// An accepted text and the generation it was accepted at.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Accepted {
    text: String,
    generation: u64,
}

type PathKey = (&'static str, &'static str, &'static str);

fn path_key(file: &ShaderFile) -> PathKey {
    (file.manifest_dir, file.file, file.rel)
}

#[derive(Default)]
struct State {
    /// Located path per file identity; `None` caches a failed lookup so it is
    /// only logged once.
    paths: HashMap<PathKey, Option<PathBuf>>,
    /// Latest accepted text per file (shaders, snippets and the prelude).
    overrides: HashMap<PathBuf, String>,
    /// Registered shader files.
    shaders: HashMap<PathBuf, Vec<ShaderEntry>>,
    /// Snippet and prelude files, with their embedded text.
    snippet_files: HashMap<PathBuf, &'static str>,
    /// Last rejected edit per file, cleared when a later edit is accepted.
    diagnostics: HashMap<PathBuf, ShaderDiagnostic>,
    /// Lookups that found a file / failed to. A binary running away from its
    /// source tree fails every lookup, each one a walk over every base
    /// directory; after `GIVE_UP_AFTER` failures with no success the rest are
    /// skipped so startup does not pay for that walk per shader.
    located: u32,
    failed: u32,
    /// Number of edits accepted so far.
    generation: u64,
    /// Which of them was each file's last.
    changed: HashMap<PathBuf, u64>,
    /// For each file edited since a renderer last drew it, what it was then
    /// (`None`: no edit yet).
    baseline: HashMap<PathBuf, Option<Accepted>>,
    /// Whether some shader that opts into the prelude was compiled without
    /// being registered (a plain `&str` source, or a file that could not be
    /// located), so a prelude change cannot be traced to all its users.
    untracked_prelude: bool,
    /// Likewise for each snippet file.
    untracked_snippets: HashSet<PathBuf>,
    /// Shaders put together in Rust, with the files found in them.
    composed: Composed,
    /// The workspace the binary was built in; `Some(None)` when this machine
    /// does not have it.
    root: Option<Option<PathBuf>>,
    /// Its `.wgsl` files, once read.
    tree: Option<Arc<SourceTree>>,
    /// The crate of each source file that builds a composed shader.
    crates: HashMap<&'static str, Option<String>>,
    /// Edited files a shader was built from since they were edited.
    reached: HashSet<PathBuf>,
}

/// Failed lookups, with none succeeding, before assuming there is no source tree.
const GIVE_UP_AFTER: u32 = 4;

/// The registry and its flags: one per process, in the shared state
/// ([`crate::runtime::Shared`]), so a plugin library's shaders register with
/// the host's registry and watcher and not a copy of their own.
#[derive(Default)]
pub(crate) struct HotShared {
    state: Mutex<State>,
    /// [`State::generation`], to read without the lock.
    generation: AtomicU64,
    /// Bumped whenever a new file is registered, so the watcher knows to
    /// extend its watch set.
    registry_epoch: AtomicU64,
    watcher_started: AtomicBool,
}

fn hot() -> &'static HotShared {
    &crate::runtime::shared().hot
}

fn state() -> MutexGuard<'static, State> {
    hot()
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl State {
    /// On-disk path of `file`, located once and cached.
    // Reads the engine's own shader sources on this machine (std-fs-allowed.txt).
    #[allow(clippy::disallowed_methods)]
    fn path_of(&mut self, file: &ShaderFile) -> Option<PathBuf> {
        if let Some(found) = self.paths.get(&path_key(file)) {
            return found.clone();
        }
        if self.located == 0 && self.failed >= GIVE_UP_AFTER {
            self.paths.insert(path_key(file), None);
            return None;
        }
        let found = locate(file);
        if found.is_some() {
            self.located += 1;
        } else {
            self.failed += 1;
            if self.located == 0 && self.failed >= GIVE_UP_AFTER {
                log::info!(
                    "[helio-shader] no shader source tree found next to this binary; shader hot \
                     reload is inactive. Set HELIO_SHADER_ROOT to the directory the source tree \
                     is under to enable it."
                );
            } else {
                log::warn!(
                    "[helio-shader] cannot locate `{}` (from {}); it will not be hot reloaded. \
                     Set HELIO_SHADER_ROOT to the directory the source tree is under.",
                    file.rel,
                    file.file,
                );
            }
        }
        self.paths.insert(path_key(file), found.clone());
        // `HELIO_SHADER_FROM_DISK=1`: the file as it is on disk now, not as
        // it was built (a binary run against edited shaders, no rebuild).
        if let Some(path) = &found {
            if from_disk() && !self.overrides.contains_key(path) {
                match std::fs::read_to_string(path) {
                    Ok(text) if text != file.embedded => {
                        log::info!("[helio-shader] {} read from disk", path.display());
                        self.overrides.insert(path.clone(), text);
                    }
                    _ => {}
                }
            }
        }
        found
    }

    fn register_shader(
        &mut self,
        path: PathBuf,
        file: &ShaderFile,
        label: &str,
        snippets: &[ShaderSnippet],
        validate: bool,
    ) {
        let entries = self.shaders.entry(path).or_default();
        let is_new_path = entries.is_empty();
        if !entries.iter().any(|entry| entry.label == label) {
            entries.push(ShaderEntry {
                label: label.to_owned(),
                embedded: file.embedded,
                snippets: snippets.to_vec(),
                validate,
                crate_name: crate_name_of(file.module).to_owned(),
            });
        }
        if self.watch_expansions(snippets) || is_new_path {
            hot().registry_epoch.fetch_add(1, Ordering::Release);
        }
    }

    /// The prelude and the snippets a shader may expand against are watched
    /// too: a change to any of them rebuilds it. Returns whether one is new.
    fn watch_expansions(&mut self, snippets: &[ShaderSnippet]) -> bool {
        let mut changed = false;
        if let Some(path) = self.path_of(&PRELUDE_FILE) {
            changed |= self.snippet_files.insert(path, PRELUDE).is_none();
        }
        for snippet in snippets {
            let Some(snippet_file) = snippet.file else {
                continue;
            };
            if let Some(path) = self.path_of(&snippet_file) {
                changed |= self
                    .snippet_files
                    .insert(path, snippet_file.embedded)
                    .is_none();
            }
        }
        changed
    }

    /// The text `path` currently expands to: the override if one was accepted,
    /// otherwise the embedded text.
    fn current_text(&self, path: &Path) -> Option<&str> {
        if let Some(text) = self.overrides.get(path) {
            return Some(text.as_str());
        }
        if let Some(entries) = self.shaders.get(path) {
            return entries.first().map(|entry| entry.embedded);
        }
        if let Some(text) = self.snippet_files.get(path) {
            return Some(text);
        }
        self.tree.as_ref()?.file(path).map(|file| &*file.text)
    }

    /// Remembers a shader put together in Rust, to look for files in it later
    /// (on the watcher's thread), or, with no source tree on this machine,
    /// what it is known to include. Returns whether files will be looked for.
    fn note_composed(
        &mut self,
        text: &str,
        label: &str,
        snippets: &[ShaderSnippet],
        caller: &'static Location<'static>,
    ) -> bool {
        let root = self
            .root
            .get_or_insert_with(|| tree_root(caller.file()))
            .clone();
        let Some(root) = root else {
            self.note_untracked(text, snippets);
            return false;
        };
        let crate_name = self
            .crates
            .entry(caller.file())
            .or_insert_with(|| crate_of_source(&root, caller.file()))
            .clone();
        if self
            .composed
            .note(label, crate_name.as_deref(), text, snippets)
        {
            self.watch_expansions(snippets);
            hot().registry_epoch.fetch_add(1, Ordering::Release);
        }
        true
    }

    /// `text` with every file edited since the binary was built reading its
    /// edit, wherever the file is in it.
    fn with_edits<'a>(&mut self, text: Cow<'a, str>) -> Cow<'a, str> {
        let Some(tree) = &self.tree else {
            return text;
        };
        let (text, taken) = tree.with_edits(text, &self.overrides);
        self.reached.extend(taken);
        text
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            overrides: self.overrides.clone(),
            paths: self.paths.clone(),
        }
    }

    /// Records a shader/snippet used without being registered, so changes to
    /// the prelude or snippet files it opts into are known to reach passes
    /// this registry cannot name.
    fn note_untracked(&mut self, text: &str, snippets: &[ShaderSnippet]) {
        if super::uses_prelude(text) {
            self.untracked_prelude = true;
        }
        for snippet in snippets {
            if !snippet.used_by(text) {
                continue;
            }
            if let Some(file) = snippet.file {
                if let Some(path) = self.path_of(&file) {
                    self.untracked_snippets.insert(path);
                }
            }
        }
    }

    /// What was last accepted for `path`.
    fn accepted(&self, path: &Path) -> Option<Accepted> {
        Some(Accepted {
            generation: *self.changed.get(path)?,
            text: self.overrides.get(path)?.clone(),
        })
    }

    /// Installs `text` as the accepted source of `path`. The first change of
    /// a file since it was last drawn remembers what it replaces.
    fn accept(&mut self, path: PathBuf, text: String) {
        let previous = self.accepted(&path);
        self.baseline.entry(path.clone()).or_insert(previous);
        self.generation += 1;
        self.overrides.insert(path.clone(), text);
        self.reached.remove(&path);
        self.changed.insert(path, self.generation);
    }

    /// Every file accepted after `since`.
    fn batch(&self, since: u64) -> ReloadBatch {
        let mut files: Vec<(PathBuf, Accepted)> = self
            .changed
            .iter()
            .filter(|(_, generation)| **generation > since)
            .filter_map(|(path, _)| Some((path.clone(), self.accepted(path)?)))
            .collect();
        files.sort_by(|a, b| a.0.cmp(&b.0));
        let (paths, taken) = files.into_iter().unzip();
        ReloadBatch { paths, taken }
    }

    /// A renderer draws with `batch`: it is what later edits of its files go
    /// back to when they fail.
    fn commit(&mut self, batch: &ReloadBatch) {
        for (path, taken) in batch.paths.iter().zip(&batch.taken) {
            match self.changed.get(path) {
                Some(last) if *last == taken.generation => {
                    self.baseline.remove(path);
                }
                Some(last) if *last > taken.generation => {
                    if let Some(baseline) = self.baseline.get_mut(path) {
                        *baseline = Some(taken.clone());
                    }
                }
                _ => {}
            }
        }
    }

    /// Undoes `batch` after a renderer could not apply it, and records
    /// `message` against its files. A file goes back to what it was when it
    /// was last drawn; one another renderer draws with, or that was edited
    /// again since the batch was taken (which is then judged on its own),
    /// stays.
    fn reject(&mut self, batch: &ReloadBatch, message: &str) {
        for (path, taken) in batch.paths.iter().zip(&batch.taken) {
            if self.changed.get(path) == Some(&taken.generation) {
                match self.baseline.remove(path) {
                    Some(Some(before)) => {
                        self.overrides.insert(path.clone(), before.text);
                        self.changed.insert(path.clone(), before.generation);
                    }
                    Some(None) => {
                        self.overrides.remove(path);
                        self.changed.remove(path);
                    }
                    None => {}
                }
            }
            self.diagnostics.insert(
                path.clone(),
                ShaderDiagnostic {
                    path: path.clone(),
                    line: None,
                    message: message.to_owned(),
                },
            );
        }
    }

    /// The shaders affected by changes to `changed`.
    ///
    /// A shader file maps to the shaders registered from it. The prelude and
    /// snippet files map to every registered shader that opts into them (by its
    /// current text), and are reported unattributed when no registered shader
    /// does or when an unregistered one is known to.
    fn attribute(&self, changed: &[PathBuf]) -> Attribution {
        let mut out = Attribution::default();
        if changed.is_empty() {
            out.unattributed
                .push("no changed file was recorded".to_owned());
            return out;
        }
        let prelude_path = self
            .paths
            .get(&path_key(&PRELUDE_FILE))
            .and_then(|path| path.as_ref());

        for path in changed {
            let mut known = false;
            if let Some(entries) = self.shaders.get(path) {
                known = true;
                for entry in entries {
                    out.owners.push(entry.owner());
                }
            }
            for shader in self.composed.iter() {
                if shader.parts.contains(path) {
                    known = true;
                    out.add_composed(shader);
                }
            }
            if self.snippet_files.contains_key(path) {
                known = true;
                let is_prelude = prelude_path == Some(path);
                if is_prelude && self.untracked_prelude {
                    out.unattributed.push(format!(
                        "{} (prelude) is also used by shaders that are not hot-reloadable",
                        path.display()
                    ));
                }
                if self.untracked_snippets.contains(path) {
                    out.unattributed.push(format!(
                        "{} is also used by shaders that are not hot-reloadable",
                        path.display()
                    ));
                }
                let mut dependents = 0;
                for (shader_path, entries) in &self.shaders {
                    let source = self.current_text(shader_path).unwrap_or("");
                    for entry in entries {
                        if (is_prelude && super::uses_prelude(source))
                            || self.pulls_in(entry, source, path)
                        {
                            dependents += 1;
                            out.owners.push(entry.owner());
                        }
                    }
                }
                for shader in self.composed.iter() {
                    if self.expands(shader, path, is_prelude) {
                        dependents += 1;
                        out.add_composed(shader);
                    } else if shader.parts.contains(path) {
                        dependents += 1;
                    }
                }
                if dependents == 0 {
                    out.unattributed.push(format!(
                        "{} is not used by any registered shader",
                        path.display()
                    ));
                }
            }
            if !known {
                out.unattributed
                    .push(format!("{} is not a registered shader", path.display()));
            }
        }
        out.owners.sort();
        out.owners.dedup();
        out
    }

    /// Whether `source`, the text of the registered shader `entry`, pulls in
    /// the snippet file `path` by its marker.
    fn pulls_in(&self, entry: &ShaderEntry, source: &str, path: &Path) -> bool {
        entry.snippets.iter().any(|snippet| {
            snippet.used_by(source)
                && snippet
                    .file
                    .as_ref()
                    .and_then(|file| self.paths.get(&path_key(file)))
                    .and_then(|found| found.as_deref())
                    == Some(path)
        })
    }

    /// [`files_in_use`]. A snippet file is watched as soon as a shader lists
    /// it, so that an edit adding its marker is picked up, but it is in use
    /// only once a shader opts into it: a list shared by several shaders
    /// names files none of those built so far has.
    fn files_in_use(&self) -> Vec<PathBuf> {
        let prelude = self
            .paths
            .get(&path_key(&PRELUDE_FILE))
            .and_then(|path| path.as_deref());
        let opted_into = |path: &PathBuf| {
            prelude == Some(path.as_path())
                || self.shaders.iter().any(|(shader_path, entries)| {
                    let source = self.current_text(shader_path).unwrap_or("");
                    entries
                        .iter()
                        .any(|entry| self.pulls_in(entry, source, path))
                })
                || self
                    .composed
                    .iter()
                    .any(|shader| self.expands(shader, path, false))
        };
        let mut files: Vec<PathBuf> = self
            .shaders
            .keys()
            .chain(self.snippet_files.keys().filter(|path| opted_into(path)))
            .chain(self.composed.iter().flat_map(|shader| &shader.parts))
            .cloned()
            .collect();
        files.sort();
        files.dedup();
        files
    }

    /// Whether `shader` pulls in the prelude or snippet file `path` by its
    /// marker.
    fn expands(&self, shader: &ComposedShader, path: &Path, is_prelude: bool) -> bool {
        (is_prelude && shader.uses(super::MARKER))
            || shader.snippets.iter().any(|snippet| {
                shader.uses(snippet.marker)
                    && snippet
                        .file
                        .as_ref()
                        .and_then(|file| self.paths.get(&path_key(file)))
                        .and_then(|found| found.as_deref())
                        == Some(path)
            })
    }
}

impl ShaderEntry {
    fn owner(&self) -> ShaderOwner {
        ShaderOwner {
            crate_name: self.crate_name.clone(),
            label: self.label.clone(),
        }
    }
}

impl Attribution {
    fn add_composed(&mut self, shader: &ComposedShader) {
        match &shader.crate_name {
            Some(crate_name) => self.owners.push(ShaderOwner {
                crate_name: crate_name.clone(),
                label: shader.label.clone(),
            }),
            None => self
                .unattributed
                .push(format!("shader `{}` has no known crate", shader.label)),
        }
    }
}

/// A frozen copy of the override table, used to expand and validate a
/// candidate change without holding the registry lock (and without the render
/// thread seeing the candidate before it is accepted).
struct Snapshot {
    overrides: HashMap<PathBuf, String>,
    paths: HashMap<PathKey, Option<PathBuf>>,
}

impl Snapshot {
    fn path_of(&self, file: &ShaderFile) -> Option<&PathBuf> {
        self.paths.get(&path_key(file))?.as_ref()
    }

    fn text_for(&self, file: &ShaderFile) -> Option<&String> {
        self.overrides.get(self.path_of(file)?)
    }
}

impl TextSource for Snapshot {
    fn prelude(&self) -> Cow<'_, str> {
        match self.text_for(&PRELUDE_FILE) {
            Some(text) => Cow::Borrowed(text.as_str()),
            None => Cow::Borrowed(PRELUDE),
        }
    }

    fn snippet<'s>(&'s self, snippet: &'s ShaderSnippet) -> Cow<'s, str> {
        match snippet.file.as_ref().and_then(|file| self.text_for(file)) {
            Some(text) => Cow::Borrowed(text.as_str()),
            None => Cow::Borrowed(snippet.source),
        }
    }
}

/// The text source `resolve_with` uses: embedded text unless an override was
/// accepted.
pub(super) struct Live;

impl TextSource for Live {
    fn prelude(&self) -> Cow<'_, str> {
        live_text(&PRELUDE_FILE)
    }

    fn snippet<'s>(&'s self, snippet: &'s ShaderSnippet) -> Cow<'s, str> {
        match snippet.file {
            Some(file) => live_text(&file),
            None => Cow::Borrowed(snippet.source),
        }
    }
}

fn live_text(file: &ShaderFile) -> Cow<'static, str> {
    if !enabled() {
        return Cow::Borrowed(file.embedded);
    }
    let mut state = state();
    let override_text = state
        .path_of(file)
        .and_then(|path| Some((state.overrides.get(&path).cloned()?, path)));
    match override_text {
        Some((text, path)) => {
            state.reached.insert(path);
            Cow::Owned(text)
        }
        None => Cow::Borrowed(file.embedded),
    }
}

/// Registers `source` and returns the text to compile. A file handed over
/// whole (`include_wgsl!`) reads its latest accepted edit, otherwise the text
/// built in; a text put together in Rust reads the edits of the files in it.
///
/// `validate` is `false` for text a pass rewrites before compiling, which is
/// not valid WGSL until rewritten (so the watcher cannot judge it on the CPU).
pub(super) fn current_source<'a>(
    source: &ShaderSource<'a>,
    label: &str,
    snippets: &[ShaderSnippet],
    validate: bool,
    caller: &'static Location<'static>,
) -> Cow<'a, str> {
    if !enabled() {
        return Cow::Borrowed(source.text);
    }
    let mut state = state();
    let Some(file) = source.file else {
        // What `source_text` returns comes back as a module's text.
        if validate && !state.note_composed(source.text, label, snippets, caller) {
            return Cow::Borrowed(source.text);
        }
        return state.with_edits(Cow::Borrowed(source.text));
    };
    let Some(path) = state.path_of(&file) else {
        state.note_untracked(source.text, snippets);
        return Cow::Borrowed(source.text);
    };
    state.register_shader(path.clone(), &file, label, snippets, validate);
    match state.overrides.get(&path).cloned() {
        Some(text) => {
            state.reached.insert(path);
            Cow::Owned(text)
        }
        None => Cow::Borrowed(source.text),
    }
}

/// Where a source tree may be, best first.
fn bases(manifest_dir: &str) -> Vec<PathBuf> {
    let mut bases = Vec::new();
    if let Some(root) = std::env::var_os("HELIO_SHADER_ROOT") {
        bases.push(PathBuf::from(root));
    }
    // Empty in a build that names no folder of its machine ([`crate::source_dir`]).
    if !manifest_dir.is_empty() {
        bases.push(PathBuf::from(manifest_dir));
    }
    if let Ok(cwd) = std::env::current_dir() {
        bases.extend(cwd.ancestors().map(Path::to_path_buf));
    }
    if let Ok(exe) = std::env::current_exe() {
        bases.extend(exe.ancestors().skip(1).map(Path::to_path_buf));
    }
    bases
}

/// The workspace this binary was built in: the directory `source_file` (a
/// `file!()`, which the compiler gives relative to it) is under. A checkout
/// inside another one finds itself, not the outer one: the nearest wins.
// Looks for the engine's own sources on this machine (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
fn tree_root(source_file: &str) -> Option<PathBuf> {
    if Path::new(source_file).is_absolute() {
        return None;
    }
    let manifest = Path::new(crate::source_dir!());
    std::env::var_os("HELIO_SHADER_ROOT")
        .map(PathBuf::from)
        .into_iter()
        .chain(
            manifest
                .ancestors()
                .filter(|dir| !dir.as_os_str().is_empty())
                .map(Path::to_path_buf),
        )
        .chain(bases(crate::source_dir!()))
        .find(|base| base.join(source_file).is_file())?
        .canonicalize()
        .ok()
}

/// The name of the crate `source_file` belongs to, as written in a type path:
/// the package of the nearest `Cargo.toml` above it.
// Reads the engine's own manifests on this machine (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
fn crate_of_source(root: &Path, source_file: &str) -> Option<String> {
    root.join(source_file)
        .ancestors()
        .skip(1)
        .take_while(|dir| dir.starts_with(root))
        .find_map(|dir| std::fs::read_to_string(dir.join("Cargo.toml")).ok())
        .and_then(|manifest| library_name(&manifest))
}

/// Whether the engine's sources are on this machine, so a shader can be
/// edited at all. Looked up once.
pub fn has_sources() -> bool {
    static FOUND: OnceLock<bool> = OnceLock::new();
    enabled() && *FOUND.get_or_init(|| tree_root(file!()).is_some())
}

/// The crate that builds a shader at `caller`, when it is known.
pub(super) fn crate_of(caller: &'static Location<'static>) -> Option<String> {
    let mut state = state();
    let root = state
        .root
        .get_or_insert_with(|| tree_root(caller.file()))
        .clone()?;
    state
        .crates
        .entry(caller.file())
        .or_insert_with(|| crate_of_source(&root, caller.file()))
        .clone()
}

/// The library name a `Cargo.toml` gives: `[lib] name`, else the package's.
fn library_name(manifest: &str) -> Option<String> {
    let mut section = "";
    let mut package = None;
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            section = line;
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() != "name" {
            continue;
        }
        let name = value.trim().trim_matches('"').replace('-', "_");
        match section {
            "[lib]" => return Some(name),
            "[package]" => package = Some(name),
            _ => {}
        }
    }
    package
}

/// Every `.wgsl` file under `root`, without build output, hidden directories
/// and other checkouts that happen to be inside.
// Reads the engine's own shader sources on this machine (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
fn read_tree(root: &Path) -> Vec<(PathBuf, String)> {
    let mut files = Vec::new();
    let mut dirs = vec![root.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let (path, name) = (entry.path(), entry.file_name());
            let name = name.to_string_lossy();
            match entry.file_type() {
                Ok(kind) if kind.is_dir() => {
                    let skipped = name.starts_with('.')
                        || matches!(&*name, "target" | "node_modules")
                        || is_worktree(&path);
                    if !skipped {
                        dirs.push(path);
                    }
                }
                Ok(kind) if kind.is_file() && name.ends_with(".wgsl") => {
                    if let Ok(text) = std::fs::read_to_string(&path) {
                        files.push((path, text));
                    }
                }
                _ => {}
            }
        }
    }
    files
}

/// Whether `dir` is a git worktree (`.git` is a file naming
/// `.../worktrees/<name>`; a submodule's names `.../modules/<name>`).
// Looks at the engine's own checkout on this machine (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
fn is_worktree(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join(".git")).is_ok_and(|link| {
        Path::new(link.trim())
            .parent()
            .is_some_and(|parent| parent.ends_with("worktrees"))
    })
}

/// Reads the source tree if it has not been, and finds the files in every
/// composed shader built since the last call. The watcher does this on its
/// own thread; tools and tests that install edits themselves
/// ([`set_override`]) call it first.
pub fn index_composed() {
    let (tree, waiting) = {
        let mut state = state();
        if !state.composed.has_waiting() {
            return;
        }
        let root = state.root.clone().flatten();
        (state.tree.clone(), (root, state.composed.take_waiting()))
    };
    let (root, waiting) = waiting;
    let tree = tree.unwrap_or_else(|| {
        let started = Instant::now();
        let tree = Arc::new(SourceTree::new(
            root.map_or_else(Vec::new, |root| read_tree(&root)),
        ));
        log::info!(
            "[helio-shader] {} shader files in the source tree, read in {:.0} ms",
            tree.len(),
            started.elapsed().as_secs_f64() * 1000.0
        );
        tree
    });
    let found: Vec<_> = waiting
        .into_iter()
        .map(|(key, text)| (key, tree.parts_of(&text)))
        .collect();
    let mut state = state();
    state.tree.get_or_insert(tree);
    for (key, parts) in found {
        state.composed.found(&key, parts);
    }
}

/// Finds the on-disk file for an `include_wgsl!` identity.
fn locate(file: &ShaderFile) -> Option<PathBuf> {
    resolve_in(&bases(file.manifest_dir), file.file, file.rel)
}

/// Resolves `rel` (relative to the directory of `file`, as `include_str!`
/// reads it) to a canonical on-disk path.
///
/// `file!()` is relative to wherever the compiler was invoked, which is not
/// necessarily a directory the running app can see, so each base is tried
/// with progressively fewer leading components of `file`'s directory
/// (`crates/passes/x/src`, then `passes/x/src`, ... down to `src`). With the
/// crate's manifest dir as a base the shortest suffix is enough.
// Reads the engine's own shader sources on this machine (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
pub fn resolve_in(bases: &[PathBuf], file: &str, rel: &str) -> Option<PathBuf> {
    let dir = Path::new(file).parent()?;
    if dir.is_absolute() {
        if let Ok(found) = dir.join(rel).canonicalize() {
            return Some(found);
        }
    }
    let components: Vec<_> = dir
        .components()
        .filter(|component| matches!(component, Component::Normal(_)))
        .collect();
    for base in bases {
        for skip in 0..components.len().max(1) {
            let mut candidate = base.clone();
            for component in &components[skip.min(components.len())..] {
                candidate.push(component.as_os_str());
            }
            candidate.push(rel);
            if let Ok(found) = candidate.canonicalize() {
                return Some(found);
            }
        }
    }
    None
}

/// Whether `source` has an entry point and so can be validated standalone.
/// A file with none is a fragment concatenated into a host shader by Rust
/// code, and refers to bindings it does not declare.
fn has_entry_point(source: &str) -> bool {
    source.contains("@vertex") || source.contains("@fragment") || source.contains("@compute")
}

/// Parses and validates `resolved` (what the GPU would be given) with naga.
///
/// `line_offset` is the number of lines expansion prepended ahead of the
/// original file; reported lines are mapped back by subtracting it, so they
/// point into the file the author edited.
pub fn validate_wgsl(resolved: &str, line_offset: usize) -> Result<(), ShaderError> {
    let to_original = |line: u32| -> Option<u32> {
        (line as usize)
            .checked_sub(line_offset)
            .filter(|line| *line > 0)
            .map(|line| line as u32)
    };
    // Naga's rendered report quotes expanded-source line numbers, which are
    // only meaningful to the author when nothing was prepended.
    let describe = |short: String, rendered: String, line: Option<u32>| -> ShaderError {
        let original = line.and_then(to_original);
        let message = if line_offset == 0 {
            rendered
        } else if line.is_some() && original.is_none() {
            format!("{short} (inside the prepended prelude/snippet text)")
        } else {
            short
        };
        ShaderError {
            line: original,
            message,
        }
    };

    let module = naga::front::wgsl::parse_str(resolved).map_err(|error| {
        let line = error
            .location(resolved)
            .map(|location| location.line_number);
        describe(error.to_string(), error.emit_to_string(resolved), line)
    })?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| {
        let line = error
            .spans()
            .find(|context| context.0.is_defined())
            .map(|context| context.0.location(resolved).line_number);
        describe(
            error.as_inner().to_string(),
            error.emit_to_string(resolved),
            line,
        )
    })?;
    Ok(())
}

/// A shader that should be expanded again for a candidate change.
struct Affected {
    /// The file its errors are reported against.
    path: PathBuf,
    label: String,
    text: String,
    snippets: Vec<ShaderSnippet>,
    validate: bool,
    composed: Option<InComposed>,
}

/// What is needed to judge a changed file in a composed shader.
struct InComposed {
    /// The file with the change, to name the line of an error in it.
    file: String,
    /// The shader without the change. A text the CPU check refuses as it
    /// stands says nothing about the change.
    before: String,
}

impl Affected {
    /// Judges the shader with the change in it on the CPU. Only the GPU can
    /// judge a fragment, or a text the check cannot read to begin with.
    fn check(&self, snapshot: &Snapshot) -> Result<(), ShaderError> {
        if !self.validate || !has_entry_point(&self.text) {
            return Ok(());
        }
        let resolved = super::resolve_from(&self.text, &self.snippets, snapshot);
        let offset = resolved
            .lines()
            .count()
            .saturating_sub(self.text.lines().count());
        let Some(composed) = &self.composed else {
            return validate_wgsl(&resolved, offset);
        };
        let Err(error) = validate_wgsl(&resolved, offset) else {
            return Ok(());
        };
        let before = super::resolve_with(&composed.before, &self.snippets);
        if validate_wgsl(&before, 0).is_err() {
            return Ok(());
        }
        Err(ShaderError {
            line: error
                .line
                .and_then(|line| {
                    let line = line as usize + offset;
                    composed::line_in_file(&composed.file, &resolved, line)
                })
                .map(|line| line as u32),
            message: error.message,
        })
    }
}

impl State {
    /// Every shader a change of `path` to `text` builds again; `snapshot`
    /// has the change in it.
    fn affected_by(&self, path: &Path, text: &str, snapshot: &Snapshot) -> Vec<Affected> {
        let is_snippet = self.snippet_files.contains_key(path);
        let mut affected = Vec::new();
        for (shader_path, entries) in &self.shaders {
            let source = if shader_path == path {
                text
            } else {
                self.current_text(shader_path).unwrap_or("")
            };
            for entry in entries {
                let depends = shader_path == path
                    || (is_snippet && depends_on(snapshot, source, &entry.snippets, path));
                if depends {
                    affected.push(Affected {
                        path: shader_path.clone(),
                        label: entry.label.clone(),
                        text: source.to_owned(),
                        snippets: entry.snippets.clone(),
                        validate: entry.validate,
                        composed: None,
                    });
                }
            }
        }
        let Some(tree) = &self.tree else {
            return affected;
        };
        let is_prelude = snapshot.path_of(&PRELUDE_FILE).map(PathBuf::as_path) == Some(path);
        for shader in self.composed.iter() {
            let part = shader.parts.contains(path);
            if !part && !(is_snippet && self.expands(shader, path, is_prelude)) {
                continue;
            }
            let kept = shader.text.as_deref().unwrap_or("");
            let (candidate, _) = tree.with_edits(Cow::Borrowed(kept), &snapshot.overrides);
            let (before, _) = tree.with_edits(Cow::Borrowed(kept), &self.overrides);
            affected.push(Affected {
                path: path.to_path_buf(),
                label: shader.label.clone(),
                snippets: shader.snippets.clone(),
                validate: true,
                composed: Some(InComposed {
                    file: text.to_owned(),
                    before: before.into_owned(),
                }),
                text: candidate.into_owned(),
            });
        }
        affected
    }
}

/// Processes a change to `path` (already canonical): reads it, validates every
/// shader it affects against the candidate text, and accepts or rejects it.
// Reads the engine's own shader sources on this machine (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
fn handle_change(path: &Path) {
    if state().current_text(path).is_none() {
        return;
    }
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) => {
            // Atomic-save editors briefly remove the file; the following
            // event delivers the real change.
            log::debug!("[helio-shader] cannot read {}: {error}", path.display());
            return;
        }
    };

    let (snapshot, affected) = {
        let state = state();
        if state.current_text(path) == Some(text.as_str()) {
            return; // touched but unchanged
        }
        let mut snapshot = state.snapshot();
        snapshot.overrides.insert(path.to_path_buf(), text.clone());
        let affected = state.affected_by(path, &text, &snapshot);
        (snapshot, affected)
    };
    if affected.is_empty() && !state().snippet_files.contains_key(path) {
        // Kept, for a shader built later that has the file in it.
        state().overrides.insert(path.to_path_buf(), text);
        log::info!(
            "[helio-shader] {} was saved, but no shader running now has it in as it was when \
             this app was built: nothing to reload",
            path.display()
        );
        return;
    }

    for item in &affected {
        if let Err(error) = item.check(&snapshot) {
            let diagnostic = ShaderDiagnostic {
                path: item.path.clone(),
                line: error.line,
                message: error.message,
            };
            log::error!(
                "[helio-shader] rejected edit to `{}` (keeping the previous version): {diagnostic}",
                item.label
            );
            state().diagnostics.insert(item.path.clone(), diagnostic);
            return;
        }
    }

    let generation = {
        let mut state = state();
        state.accept(path.to_path_buf(), text);
        state.diagnostics.remove(path);
        for item in &affected {
            state.diagnostics.remove(&item.path);
        }
        publish(&state)
    };
    log::info!(
        "[helio-shader] accepted {} (generation {generation}, {} shader(s) affected)",
        path.display(),
        affected.len()
    );
}

/// Whether a shader with `source` expands against the prelude/snippet at
/// `path`.
fn depends_on(snapshot: &Snapshot, source: &str, snippets: &[ShaderSnippet], path: &Path) -> bool {
    if super::uses_prelude(source)
        && snapshot.path_of(&PRELUDE_FILE).map(PathBuf::as_path) == Some(path)
    {
        return true;
    }
    snippets.iter().any(|snippet| {
        snippet.used_by(source)
            && snippet
                .file
                .as_ref()
                .and_then(|file| snapshot.path_of(file))
                .map(PathBuf::as_path)
                == Some(path)
    })
}

/// Whether hot reload is active. On unless `HELIO_SHADER_HOT_RELOAD` is `0`,
/// `false` or `off`; read once.
pub fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("HELIO_SHADER_HOT_RELOAD").is_ok_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off"
            )
        })
    })
}

/// Whether shaders start from their files on disk (`HELIO_SHADER_FROM_DISK`
/// set, not `0`); read once.
fn from_disk() -> bool {
    static FROM_DISK: OnceLock<bool> = OnceLock::new();
    *FROM_DISK.get_or_init(|| {
        std::env::var("HELIO_SHADER_FROM_DISK").is_ok_and(|value| value.trim() != "0")
    })
}

/// A WGSL file a crate assembles itself (`include_str!`, not
/// `include_wgsl!`): its text on disk at `manifest_dir`/`rel` while shaders
/// start from disk (`HELIO_SHADER_FROM_DISK`), else `embedded`.
// Reads the engine's own shader sources on this machine (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
pub fn source_text(
    manifest_dir: &str,
    rel: &str,
    embedded: &'static str,
) -> std::borrow::Cow<'static, str> {
    if from_disk() {
        if let Ok(text) = std::fs::read_to_string(Path::new(manifest_dir).join(rel)) {
            return std::borrow::Cow::Owned(text);
        }
    }
    std::borrow::Cow::Borrowed(embedded)
}

/// Whether any shader has registered as hot-reloadable. One relaxed load, so
/// the renderer can ask every frame without touching the registry lock.
pub fn has_registered() -> bool {
    hot().registry_epoch.load(Ordering::Relaxed) > 0
}

/// Monotonic count of accepted shader changes.
pub fn generation() -> u64 {
    hot().generation.load(Ordering::Acquire)
}

/// Shows the registry's generation to those who only compare it.
fn publish(state: &State) -> u64 {
    hot().generation.store(state.generation, Ordering::Release);
    state.generation
}

/// The most recent rejected edit per file, for display in an editor UI.
/// An entry disappears when a later edit to that file is accepted.
pub fn last_errors() -> Vec<ShaderDiagnostic> {
    let mut errors: Vec<_> = state().diagnostics.values().cloned().collect();
    errors.sort_by(|a, b| a.path.cmp(&b.path));
    errors
}

/// Number of shader files registered so far (hot-reloadable ones only).
pub fn registered_shader_count() -> usize {
    state().shaders.len()
}

/// Installs `text` as the accepted source of `path` without going through the
/// watcher or validation, bumping the generation. For tools and tests that
/// drive reloads themselves.
pub fn set_override(path: impl Into<PathBuf>, text: impl Into<String>) {
    let mut state = state();
    state.accept(path.into(), text.into());
    publish(&state);
}

/// The changes accepted after generation `since` (the one a renderer draws
/// with), as the batch it is about to apply: the next edits are not in it.
/// [`commit_reload`] or [`reject_reload`] ends it; a renderer still building
/// one when another edit comes drops it and takes a new one from the same
/// `since`.
pub fn begin_reload(since: u64) -> ReloadBatch {
    state().batch(since)
}

/// A renderer draws with `batch`.
pub fn commit_reload(batch: &ReloadBatch) {
    state().commit(batch);
}

/// Rolls the override table back for `batch` because a renderer could not
/// apply it (the GPU rejected a pipeline, a constructor panicked): each file
/// no renderer draws yet returns to the text it had before, so one rejected
/// edit does not keep failing every later reload, and `message` is recorded
/// against the files in [`last_errors`]. Does not bump the generation, so
/// nothing is rebuilt again.
pub fn reject_reload(batch: &ReloadBatch, message: &str) {
    state().reject(batch, message);
}

/// The files of `batch` no shader was built from since they were edited: the
/// edit is accepted, but what draws its shaders was not built again with the
/// pipeline (or builds them only when they are first needed). Ask after the
/// rebuild.
pub fn not_reached(batch: &ReloadBatch) -> Vec<PathBuf> {
    let state = state();
    batch
        .paths
        .iter()
        .filter(|path| !state.reached.contains(*path))
        .cloned()
        .collect()
}

/// Every file of the source tree a shader built so far has in it, sorted.
/// For tools and tests that edit them all; call [`index_composed`] first.
pub fn files_in_use() -> Vec<PathBuf> {
    state().files_in_use()
}

/// Which shaders (and so which crates' passes) the `changed` files affect.
/// See [`Attribution`].
pub fn attribute_changes(changed: &[PathBuf]) -> Attribution {
    state().attribute(changed)
}

/// Starts the file watcher thread. Idempotent; returns `true` if this call
/// started it.
///
/// It watches the directory of every registered shader/snippet (extended as
/// more are registered) and, recursively, each of `extra_roots`. Only `*.wgsl`
/// events matter.
pub fn start_watcher(extra_roots: Vec<PathBuf>) -> bool {
    if !enabled() || hot().watcher_started.swap(true, Ordering::AcqRel) {
        return false;
    }
    // It waits on the file system for as long as the process runs.
    let spawned = helio_tasks::spawn_service(
        helio_tasks::ServiceSpec::new("Helio shader watcher", "helio-shader-watch")
            .owner("helio")
            .role(helio_tasks::Role::Io)
            .no_heartbeat(),
        move |_| watch_loop(extra_roots),
    );
    match spawned {
        Ok(_) => true,
        Err(error) => {
            log::error!("[helio-shader] could not start watcher thread: {error}");
            false
        }
    }
}

// Reads the engine's own shader sources on this machine (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
fn watch_loop(extra_roots: Vec<PathBuf>) {
    use notify::{RecursiveMode, Watcher};

    let (tx, rx) = std::sync::mpsc::channel::<notify::Result<notify::Event>>();
    let mut watcher = match notify::recommended_watcher(tx) {
        Ok(watcher) => watcher,
        Err(error) => {
            log::error!("[helio-shader] file watcher unavailable: {error}");
            return;
        }
    };
    for root in &extra_roots {
        if let Err(error) = watcher.watch(root, RecursiveMode::Recursive) {
            log::warn!("[helio-shader] cannot watch {}: {error}", root.display());
        }
    }

    let mut watched: HashSet<PathBuf> = HashSet::new();
    let mut synced_epoch = u64::MAX;
    let mut pending: HashSet<PathBuf> = HashSet::new();
    let mut last_event: Option<Instant> = None;
    log::info!("[helio-shader] hot reload watcher started");

    loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(Ok(event)) => {
                if event.kind.is_modify() || event.kind.is_create() {
                    for path in event.paths {
                        if path.extension().is_some_and(|ext| ext == "wgsl") {
                            if let Ok(canonical) = path.canonicalize() {
                                pending.insert(canonical);
                                last_event = Some(Instant::now());
                            }
                        }
                    }
                }
            }
            Ok(Err(error)) => log::warn!("[helio-shader] watch error: {error}"),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }

        // Passes register shaders as the graph is built (and rebuilt), so the
        // set of directories to watch grows over time.
        let epoch = hot().registry_epoch.load(Ordering::Acquire);
        if epoch != synced_epoch {
            synced_epoch = epoch;
            index_composed();
            let dirs: HashSet<PathBuf> = {
                let state = state();
                // Every directory of the tree, not only those of the files in
                // use: an edit that cannot show is answered too.
                let tree = state.tree.iter().flat_map(|tree| tree.directories());
                state
                    .shaders
                    .keys()
                    .chain(state.snippet_files.keys())
                    .filter_map(|path| path.parent().map(Path::to_path_buf))
                    .chain(tree)
                    .collect()
            };
            for dir in dirs {
                if watched.contains(&dir) {
                    continue;
                }
                match watcher.watch(&dir, RecursiveMode::NonRecursive) {
                    Ok(()) => {
                        watched.insert(dir);
                    }
                    Err(error) => {
                        log::warn!("[helio-shader] cannot watch {}: {error}", dir.display());
                    }
                }
            }
        }

        if let Some(at) = last_event {
            if at.elapsed() >= DEBOUNCE {
                last_event = None;
                for path in pending.drain() {
                    handle_change(&path);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::{expanded_lines_with, resolve_with};

    /// This very file, used as a stand-in shader: it exists on disk, so path
    /// resolution succeeds without shipping a fixture.
    const SELF_FILE: ShaderFile = ShaderFile {
        embedded: "EMBEDDED TEXT",
        manifest_dir: env!("CARGO_MANIFEST_DIR"),
        module: module_path!(),
        file: file!(),
        rel: "hot.rs",
    };

    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("helio_hot_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn override_beats_embedded_text() {
        let source = ShaderSource::from(SELF_FILE);
        let before = current_source(&source, "test", &[], true, Location::caller());
        assert_eq!(before, "EMBEDDED TEXT");

        let path = state()
            .path_of(&SELF_FILE)
            .expect("hot.rs should be locatable");
        set_override(path.clone(), "OVERRIDDEN TEXT");
        let after = current_source(&source, "test", &[], true, Location::caller());
        assert_eq!(after, "OVERRIDDEN TEXT");

        state().overrides.remove(&path);
        assert_eq!(
            current_source(&source, "test", &[], true, Location::caller()),
            "EMBEDDED TEXT"
        );
    }

    #[test]
    fn a_text_with_no_file_in_it_is_left_alone() {
        let source = ShaderSource::from("fn plain() {}");
        assert_eq!(
            current_source(&source, "plain", &[], true, Location::caller()),
            "fn plain() {}"
        );
    }

    #[test]
    fn a_snippet_listed_but_not_opted_into_is_not_in_use() {
        const SHADER: ShaderFile = ShaderFile {
            embedded: "//!use hot_test_opted_into",
            ..SELF_FILE
        };
        const OPTED_INTO: ShaderFile = ShaderFile {
            rel: "directives.rs",
            ..SELF_FILE
        };
        const LISTED_ONLY: ShaderFile = ShaderFile {
            rel: "mod.rs",
            ..SELF_FILE
        };
        // Its own registry: the process's is shared with the other tests.
        let mut state = State::default();
        let path = state.path_of(&SHADER).expect("hot.rs should be locatable");
        state.register_shader(
            path,
            &SHADER,
            "test",
            &[
                ShaderSnippet::from_file("//!use hot_test_opted_into", OPTED_INTO),
                ShaderSnippet::from_file("//!use hot_test_listed_only", LISTED_ONLY),
            ],
            true,
        );
        let opted_into = state.path_of(&OPTED_INTO).unwrap();
        let listed_only = state.path_of(&LISTED_ONLY).unwrap();
        let files = state.files_in_use();
        assert!(files.contains(&opted_into));
        assert!(!files.contains(&listed_only), "{files:?}");
        // Still watched.
        assert!(state.snippet_files.contains_key(&listed_only));
    }

    #[test]
    fn snippet_override_changes_expansion() {
        const SNIPPET_FILE: ShaderFile = ShaderFile {
            embedded: "// embedded snippet",
            manifest_dir: env!("CARGO_MANIFEST_DIR"),
            module: module_path!(),
            file: file!(),
            rel: "directives.rs",
        };
        let snippet = ShaderSnippet::from_file("//!use hot_test_snippet", SNIPPET_FILE);
        let src = "//!use hot_test_snippet\nbody";
        assert!(resolve_with(src, &[snippet]).contains("// embedded snippet"));

        let path = state()
            .path_of(&SNIPPET_FILE)
            .expect("directives.rs should be locatable");
        set_override(path.clone(), "// overridden snippet");
        let resolved = resolve_with(src, &[snippet]);
        state().overrides.remove(&path);
        assert!(resolved.contains("// overridden snippet"));
        assert!(!resolved.contains("// embedded snippet"));
    }

    #[test]
    fn path_resolution_finds_the_file_from_a_crate_relative_suffix() {
        let root = scratch_dir("resolve");
        let crate_dir = root.join("some-pass");
        std::fs::create_dir_all(crate_dir.join("src")).unwrap();
        std::fs::create_dir_all(crate_dir.join("shaders")).unwrap();
        std::fs::write(crate_dir.join("shaders").join("a.wgsl"), "// a").unwrap();

        // `file!()` as the compiler reports it, relative to a workspace root
        // that is not the base: only the `src` suffix exists under the
        // manifest dir.
        let found = resolve_in(
            &[crate_dir.clone()],
            "crates/passes/3d/some-pass/src/lib.rs",
            "../shaders/a.wgsl",
        )
        .expect("suffix match should resolve");
        assert_eq!(
            found,
            crate_dir
                .join("shaders")
                .join("a.wgsl")
                .canonicalize()
                .unwrap()
        );

        assert!(resolve_in(&[crate_dir], "src/lib.rs", "../shaders/missing.wgsl").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn validation_accepts_a_good_shader() {
        let src = "@compute @workgroup_size(1) fn main() {}";
        assert!(validate_wgsl(src, 0).is_ok());
    }

    #[test]
    fn validation_reports_the_original_file_line() {
        // Prelude-using shader with the mistake on line 4 of the file the
        // author edits; naga sees it after the prelude's lines.
        let original =
            "//!use helio_prelude\n\n@compute @workgroup_size(1)\nfn main() { let x: u32 = ; }\n";
        let resolved = resolve_with(original, &[]);
        let offset = resolved.lines().count() - original.lines().count();
        assert_eq!(offset, expanded_lines_with(original, &[]));
        assert!(offset > 0, "the prelude must have been prepended");

        let error = validate_wgsl(&resolved, offset).expect_err("broken WGSL must be rejected");
        assert_eq!(error.line, Some(4), "message: {}", error.message);
    }

    #[test]
    fn validation_rejects_semantic_errors() {
        // Parses, but negating a u32 does not validate.
        let src =
            "@compute @workgroup_size(1)\nfn main() {\n    let a: u32 = 1u;\n    let b = -a;\n}\n";
        let error = validate_wgsl(src, 0).expect_err("semantic error must be rejected");
        assert_eq!(error.line, Some(4), "message: {}", error.message);
    }

    #[test]
    fn fragments_without_entry_points_are_not_validated_standalone() {
        assert!(!has_entry_point(
            "fn helper() -> f32 { return unknown_binding; }"
        ));
        assert!(has_entry_point("@fragment fn fs() {}"));
    }

    // ── Phase 2: attribution, pending changes, rejection ────────────────

    const PRELUDE_ON_DISK: &str = "/core/prelude.wgsl";
    const SNIPPET_FILE: ShaderFile = ShaderFile {
        embedded: "// snippet",
        manifest_dir: "/w/helio-pass-hiz",
        module: "helio_pass_hiz",
        file: "src/lib.rs",
        rel: "hiz.wgsl",
    };
    const SNIPPET_ON_DISK: &str = "/w/helio-pass-hiz/shaders/hiz.wgsl";

    fn snippet() -> ShaderSnippet {
        ShaderSnippet::from_file("//!use hiz", SNIPPET_FILE)
    }

    /// A registry that knows the prelude and the Hi-Z style snippet file.
    fn registry() -> State {
        let mut state = State::default();
        state.paths.insert(
            path_key(&PRELUDE_FILE),
            Some(PathBuf::from(PRELUDE_ON_DISK)),
        );
        state
            .snippet_files
            .insert(PathBuf::from(PRELUDE_ON_DISK), PRELUDE);
        state.paths.insert(
            path_key(&SNIPPET_FILE),
            Some(PathBuf::from(SNIPPET_ON_DISK)),
        );
        state
            .snippet_files
            .insert(PathBuf::from(SNIPPET_ON_DISK), "// snippet");
        state
    }

    fn add_shader(
        state: &mut State,
        path: &str,
        crate_name: &str,
        label: &str,
        embedded: &'static str,
        snippets: &[ShaderSnippet],
    ) {
        state
            .shaders
            .entry(PathBuf::from(path))
            .or_default()
            .push(ShaderEntry {
                label: label.to_owned(),
                embedded,
                snippets: snippets.to_vec(),
                validate: true,
                crate_name: crate_name.to_owned(),
            });
    }

    fn owner(crate_name: &str, label: &str) -> ShaderOwner {
        ShaderOwner {
            crate_name: crate_name.to_owned(),
            label: label.to_owned(),
        }
    }

    #[test]
    fn the_owning_crate_is_named_as_in_a_type_path() {
        assert_eq!(crate_name_of("helio_pass_fxaa::shaders"), "helio_pass_fxaa");
        assert_eq!(crate_name_of("helio_core"), "helio_core");
        let manifest = "[package]\nname = \"helio-pass-gbuffer\"\n[dependencies]\nname = \"x\"";
        assert_eq!(
            library_name(manifest).as_deref(),
            Some("helio_pass_gbuffer")
        );
        let named = format!("{manifest}\n[lib]\nname = \"gbuffer\"");
        assert_eq!(library_name(&named).as_deref(), Some("gbuffer"));
    }

    /// A registry of a source tree with the shader `label` of `crate_name`
    /// composed from `text`.
    fn composed_registry(files: &[(&str, &str)], text: &str) -> State {
        let mut state = registry();
        let files = files
            .iter()
            .map(|(path, text)| (PathBuf::from(path), (*text).to_owned()));
        let tree = Arc::new(SourceTree::new(files));
        state
            .composed
            .note("Drawer", Some("helio_pass_gbuffer"), text, &[]);
        for (key, text) in state.composed.take_waiting() {
            state.composed.found(&key, tree.parts_of(&text));
        }
        state.tree = Some(tree);
        state
    }

    const LIB: (&str, &str) = (
        "/w/lib.wgsl",
        "// lib.wgsl, shared\nfn lit() -> f32 {\n    return 1.0;\n}\n",
    );
    const DRAWER: &str = "const N: u32 = 2u;\n// lib.wgsl, shared\nfn lit() -> f32 {\n    return 1.0;\n}\n@compute @workgroup_size(1) fn main() { _ = lit(); }\n";

    #[test]
    fn an_edit_of_a_file_in_a_composed_shader_is_attributed_and_drawn() {
        let mut state = composed_registry(&[LIB], DRAWER);
        let path = PathBuf::from(LIB.0);
        let attribution = state.attribute(std::slice::from_ref(&path));
        assert_eq!(
            attribution.owners,
            vec![owner("helio_pass_gbuffer", "Drawer")]
        );
        assert!(attribution.is_complete());

        state.accept(path.clone(), LIB.1.replace("1.0", "0.25"));
        assert!(!state.reached.contains(&path));
        assert!(state.with_edits(Cow::Borrowed(DRAWER)).contains("0.25"));
        assert!(state.reached.contains(&path));
        assert_eq!(state.with_edits(Cow::Borrowed("fn x() {}")), "fn x() {}");
    }

    #[test]
    fn a_broken_edit_of_a_composed_shader_is_reported_in_the_files_lines() {
        let state = composed_registry(&[LIB], DRAWER);
        let path = Path::new(LIB.0);
        let check = |text: &str, state: &State| {
            let mut snapshot = state.snapshot();
            snapshot.overrides.insert(path.to_path_buf(), text.into());
            let affected = state.affected_by(path, text, &snapshot);
            assert_eq!(affected.len(), 1);
            affected[0].check(&snapshot)
        };
        assert!(check(&LIB.1.replace("1.0", "2.0"), &state).is_ok());
        let error = check(&LIB.1.replace("1.0", "2.0 +"), &state).unwrap_err();
        assert_eq!(error.line, Some(3), "{}", error.message);

        // The check cannot read this shader even unedited: the GPU judges.
        let odd = format!("{DRAWER}\nnot wgsl\n");
        let state = composed_registry(&[LIB], &odd);
        assert!(check(&LIB.1.replace("1.0", "2.0 +"), &state).is_ok());
    }

    #[test]
    fn a_checkout_inside_the_tree_is_not_read() {
        let root = scratch_dir("tree");
        for (dir, git) in [
            ("sub", Some("gitdir: ../.git/modules/sub")),
            ("other", Some("gitdir: /r/.git/worktrees/other\n")),
            ("target", None),
            (".hidden", None),
        ] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
            std::fs::write(root.join(dir).join("a.wgsl"), dir).unwrap();
            if let Some(git) = git {
                std::fs::write(root.join(dir).join(".git"), git).unwrap();
            }
        }
        let read = read_tree(&root);
        assert_eq!(read, vec![(root.join("sub/a.wgsl"), "sub".to_owned())]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn this_binary_finds_the_workspace_it_was_built_in() {
        let root = tree_root(file!()).expect("the tests run from their source tree");
        assert!(root.join(file!()).is_file());
        assert_eq!(
            crate_of_source(&root, file!()).as_deref(),
            Some("helio_core")
        );
    }

    #[test]
    fn a_shader_edit_is_attributed_to_the_crate_that_embedded_it() {
        let mut state = registry();
        add_shader(
            &mut state,
            "/w/fxaa/a.wgsl",
            "helio_pass_fxaa",
            "FXAA",
            "// a",
            &[],
        );
        add_shader(
            &mut state,
            "/w/ssr/b.wgsl",
            "helio_pass_ssr",
            "SSR",
            "// b",
            &[],
        );

        let attribution = state.attribute(&[PathBuf::from("/w/fxaa/a.wgsl")]);
        assert_eq!(attribution.owners, vec![owner("helio_pass_fxaa", "FXAA")]);
        assert!(attribution.is_complete());
        assert_eq!(attribution.crates(), vec!["helio_pass_fxaa".to_owned()]);
    }

    #[test]
    fn two_labels_in_one_file_are_both_attributed() {
        let mut state = registry();
        add_shader(
            &mut state,
            "/w/x/a.wgsl",
            "helio_pass_x",
            "X vertex",
            "// a",
            &[],
        );
        add_shader(
            &mut state,
            "/w/x/a.wgsl",
            "helio_pass_x",
            "X pipeline",
            "// a",
            &[],
        );
        let attribution = state.attribute(&[PathBuf::from("/w/x/a.wgsl")]);
        assert_eq!(attribution.owners.len(), 2);
        assert_eq!(attribution.crates().len(), 1);
    }

    #[test]
    fn a_prelude_edit_fans_out_to_every_shader_that_opts_in() {
        let mut state = registry();
        add_shader(
            &mut state,
            "/w/a.wgsl",
            "helio_pass_a",
            "A",
            "//!use helio_prelude\n// a",
            &[],
        );
        add_shader(
            &mut state,
            "/w/b.wgsl",
            "helio_pass_b",
            "B",
            "//!use helio_prelude\n// b",
            &[],
        );
        add_shader(
            &mut state,
            "/w/c.wgsl",
            "helio_pass_c",
            "C",
            "// c, no prelude",
            &[],
        );

        let attribution = state.attribute(&[PathBuf::from(PRELUDE_ON_DISK)]);
        assert_eq!(
            attribution.owners,
            vec![owner("helio_pass_a", "A"), owner("helio_pass_b", "B")]
        );
        assert!(attribution.is_complete());
    }

    #[test]
    fn a_prelude_edit_is_unattributed_when_unregistered_shaders_use_it() {
        let mut state = registry();
        add_shader(
            &mut state,
            "/w/a.wgsl",
            "helio_pass_a",
            "A",
            "//!use helio_prelude",
            &[],
        );
        // A pass compiled prelude-using text from a plain `&str`.
        state.note_untracked("//!use helio_prelude\nfn f() {}", &[]);

        let attribution = state.attribute(&[PathBuf::from(PRELUDE_ON_DISK)]);
        assert!(!attribution.is_complete());
        assert!(!attribution.unattributed.is_empty());
    }

    #[test]
    fn a_snippet_edit_fans_out_to_the_shaders_that_use_its_marker() {
        let mut state = registry();
        add_shader(
            &mut state,
            "/w/occ.wgsl",
            "helio_pass_occ",
            "Occlusion",
            "//!use hiz\n// x",
            &[snippet()],
        );
        add_shader(
            &mut state,
            "/w/ssr.wgsl",
            "helio_pass_ssr",
            "SSR",
            "//!use hiz\n// y",
            &[snippet()],
        );
        // Declares the snippet but does not opt into it.
        add_shader(
            &mut state,
            "/w/sky.wgsl",
            "helio_pass_other",
            "Sky",
            "// z",
            &[snippet()],
        );

        let attribution = state.attribute(&[PathBuf::from(SNIPPET_ON_DISK)]);
        assert_eq!(
            attribution.owners,
            vec![
                owner("helio_pass_occ", "Occlusion"),
                owner("helio_pass_ssr", "SSR")
            ]
        );
        assert!(attribution.is_complete());
    }

    #[test]
    fn unattributable_changes_are_reported_not_dropped() {
        let mut state = registry();
        add_shader(&mut state, "/w/a.wgsl", "helio_pass_a", "A", "// a", &[]);

        // Nothing recorded.
        assert!(!state.attribute(&[]).is_complete());
        // A file the registry has never heard of.
        assert!(!state
            .attribute(&[PathBuf::from("/w/unknown.wgsl")])
            .is_complete());
        // A snippet nothing registered uses.
        let none = state.attribute(&[PathBuf::from(SNIPPET_ON_DISK)]);
        assert!(!none.is_complete() && none.owners.is_empty());
        // One unattributable file taints an otherwise attributable batch.
        let mixed =
            state.attribute(&[PathBuf::from("/w/a.wgsl"), PathBuf::from("/w/unknown.wgsl")]);
        assert_eq!(mixed.owners, vec![owner("helio_pass_a", "A")]);
        assert!(!mixed.is_complete());
    }

    #[test]
    fn a_batch_has_what_was_accepted_since_in_order() {
        let mut state = State::default();
        state.accept(PathBuf::from("/w/b.wgsl"), "b1".into());
        state.accept(PathBuf::from("/w/a.wgsl"), "a1".into());
        state.accept(PathBuf::from("/w/a.wgsl"), "a2".into());

        let batch = state.batch(0);
        assert_eq!(
            batch.paths,
            vec![PathBuf::from("/w/a.wgsl"), PathBuf::from("/w/b.wgsl")]
        );
        assert_eq!(batch.taken[0].text, "a2");
        assert_eq!(state.batch(1).paths, vec![PathBuf::from("/w/a.wgsl")]);
        assert!(state.batch(state.generation).paths.is_empty());
    }

    #[test]
    fn each_renderer_gets_every_edit() {
        let mut state = State::default();
        state.accept(PathBuf::from("/w/a.wgsl"), "a1".into());
        let first = state.batch(0);
        state.commit(&first);
        let second = state.batch(0);
        assert_eq!(second.paths, first.paths);

        // The second cannot apply what the first already draws: it stays.
        state.reject(&second, "nope");
        assert_eq!(state.overrides[&first.paths[0]], "a1");
        assert!(state.diagnostics.contains_key(&first.paths[0]));
    }

    #[test]
    fn rejecting_a_batch_removes_overrides_that_did_not_exist_before() {
        let mut state = State::default();
        let path = PathBuf::from("/w/a.wgsl");
        state.accept(path.clone(), "bad".into());
        let batch = state.batch(0);

        state.reject(&batch, "GPU rejected it");
        assert!(!state.overrides.contains_key(&path));
        assert!(
            state.batch(0).paths.is_empty(),
            "a restore must not be another reload"
        );
        assert!(state.diagnostics[&path].message.contains("GPU rejected"));
    }

    #[test]
    fn rejecting_a_batch_restores_the_text_drawn_before() {
        let mut state = State::default();
        let path = PathBuf::from("/w/a.wgsl");
        state.accept(path.clone(), "good".into());
        let applied = state.batch(0);
        state.commit(&applied);
        let drawn = state.generation;

        // Two edits before the next reload: the oldest baseline wins.
        state.accept(path.clone(), "bad 1".into());
        state.accept(path.clone(), "bad 2".into());
        let batch = state.batch(drawn);
        state.reject(&batch, "nope");
        assert_eq!(state.overrides[&path], "good");
        assert!(state.batch(drawn).paths.is_empty());
    }

    #[test]
    fn rejection_restores_only_the_files_of_that_batch() {
        let mut state = State::default();
        let a = PathBuf::from("/w/a.wgsl");
        let b = PathBuf::from("/w/b.wgsl");
        state.accept(a.clone(), "a good".into());
        let taken = state.batch(0);
        state.commit(&taken);
        let drawn = state.generation;

        state.accept(a.clone(), "a bad".into());
        let batch = state.batch(drawn);
        // `b` is accepted after the batch was taken, so it is not part of it.
        state.accept(b.clone(), "b new".into());
        state.reject(&batch, "nope");

        assert_eq!(state.overrides[&a], "a good");
        assert_eq!(state.overrides[&b], "b new");
        assert_eq!(state.batch(drawn).paths, vec![b]);
    }

    #[test]
    fn an_edit_made_during_a_reload_survives_and_falls_back_correctly() {
        let mut state = State::default();
        let path = PathBuf::from("/w/a.wgsl");
        state.accept(path.clone(), "good".into());
        let taken = state.batch(0);
        state.commit(&taken);
        let drawn = state.generation;

        state.accept(path.clone(), "bad".into());
        let batch = state.batch(drawn);
        // The author fixes the file while the host is still rejecting the bad one.
        state.accept(path.clone(), "newer".into());
        state.reject(&batch, "nope");
        assert_eq!(state.overrides[&path], "newer");

        // If that newer edit is rejected too, it falls back to the last drawn
        // text, not to the rejected one.
        let taken = state.batch(drawn);
        state.reject(&taken, "nope again");
        assert_eq!(state.overrides[&path], "good");

        // Had the first been drawn, the newer one would fall back to it.
        state.accept(path.clone(), "drawn".into());
        let batch = state.batch(drawn);
        state.accept(path.clone(), "newest".into());
        state.commit(&batch);
        let taken = state.batch(drawn);
        state.reject(&taken, "nope");
        assert_eq!(state.overrides[&path], "drawn");
    }
}
