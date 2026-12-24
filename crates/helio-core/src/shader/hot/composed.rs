//! Shaders put together in Rust: which files are in them, and what they read
//! after an edit.
//!
//! Most of the engine's WGSL is not handed over as one file. A mesh drawer's
//! module is a template, a material's graph, the lowering and a dozen shared
//! libraries joined into one string; a kernel is its file after the constants
//! Rust wrote. Such a text says nothing about where it came from, and asking
//! every site that joins one to say so would be a rule each new pass can
//! forget. The text itself says it: a file that is in a shader is in it
//! *whole*. So this module knows the source tree's `.wgsl` files
//! ([`SourceTree`]), finds which of them a composed text holds
//! ([`SourceTree::parts_of`]), and after an edit puts the new text of a file
//! where its old text was ([`TreeFile::replace_in`]).
//!
//! A file Rust rewrites *inside* (a token replaced in the middle) is not in
//! the result whole, so it is not found: such a site reads its file through
//! [`source_text`](crate::shader::source_text) before rewriting it, and an
//! edit nothing can take is reported instead of dropped in silence.
//!
//! Nothing here touches the disk or the registry's lock; `hot` does both.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::super::ShaderSnippet;

/// A file shorter than this says too little to be recognised in a text.
const SHORTEST: usize = 24;

/// Most composed text kept to validate edits against, over all shaders. A
/// shader past it still reloads; its edits are judged by the GPU alone.
const KEPT_BYTES: usize = 64 << 20;

/// A `.wgsl` file of the source tree, as it was when the tree was read.
pub(super) struct TreeFile {
    pub path: PathBuf,
    pub text: Arc<str>,
}

/// `text` without blank lines before it or white space after it: what stays
/// the same wherever the file is joined into something.
fn body(text: &str) -> &str {
    text.trim_end().trim_start_matches(['\n', '\r'])
}

/// `text` as expansion leaves it once its includes are in
/// (`shader::resolve_with` turns `//!use x` into `//!used x`).
fn expanded(text: &str) -> Option<String> {
    text.contains("//!use ")
        .then(|| text.replace("//!use ", "//!used "))
}

impl TreeFile {
    /// `text` with this file's part in it reading `new`; borrowed when the
    /// file is not in it.
    pub fn replace_in<'a>(&self, text: Cow<'a, str>, new: &str) -> Cow<'a, str> {
        let old = body(&self.text);
        if old.len() < SHORTEST {
            return text;
        }
        if text.contains(old) {
            return Cow::Owned(text.replace(old, body(new)));
        }
        match expanded(old) {
            Some(old) if text.contains(&old) => {
                let new = body(new);
                Cow::Owned(text.replace(&old, expanded(new).as_deref().unwrap_or(new)))
            }
            _ => text,
        }
    }
}

/// The `.wgsl` files the binary may have been built from.
#[derive(Default)]
pub(super) struct SourceTree {
    files: Vec<TreeFile>,
    by_path: HashMap<PathBuf, usize>,
    /// Each file by a hash of its first line, in both forms of [`expanded`]:
    /// one pass over a text's lines finds every file that may start there.
    by_first_line: HashMap<u64, Vec<(usize, Arc<str>)>>,
}

fn line_key(line: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    line.trim_end().hash(&mut hasher);
    hasher.finish()
}

impl SourceTree {
    pub fn new(files: impl IntoIterator<Item = (PathBuf, String)>) -> Self {
        let mut tree = Self::default();
        for (path, text) in files {
            let index = tree.files.len();
            let part = body(&text);
            if part.len() >= SHORTEST {
                for form in [Some(part.to_owned()), expanded(part)]
                    .into_iter()
                    .flatten()
                {
                    let key = line_key(form.lines().next().unwrap_or(""));
                    let found = tree.by_first_line.entry(key).or_default();
                    found.push((index, form.into()));
                }
            }
            tree.by_path.insert(path.clone(), index);
            tree.files.push(TreeFile {
                path,
                text: text.into(),
            });
        }
        tree
    }

    pub fn len(&self) -> usize {
        self.files.len()
    }

    pub fn file(&self, path: &Path) -> Option<&TreeFile> {
        self.files.get(*self.by_path.get(path)?)
    }

    /// Every directory that holds a file of the tree.
    pub fn directories(&self) -> HashSet<PathBuf> {
        self.files
            .iter()
            .filter_map(|file| file.path.parent().map(Path::to_path_buf))
            .collect()
    }

    /// The files `text` holds whole, each starting on a line of its own. Two
    /// files with the same text are both named: either may be the one.
    pub fn parts_of(&self, text: &str) -> BTreeSet<PathBuf> {
        let mut parts = BTreeSet::new();
        let mut at = 0;
        for line in text.split_inclusive('\n') {
            if let Some(candidates) = self.by_first_line.get(&line_key(line)) {
                for (index, form) in candidates {
                    if text[at..].starts_with(&**form) {
                        parts.insert(self.files[*index].path.clone());
                    }
                }
            }
            at += line.len();
        }
        parts
    }
}

/// A module some crate composed, by the name it gave it.
pub(super) struct ComposedShader {
    pub label: String,
    /// The crate that built the module, as written in a type path.
    pub crate_name: Option<String>,
    pub snippets: Vec<ShaderSnippet>,
    /// The first text built under this name, to judge an edit against before
    /// the GPU sees it. `None` once the kept texts reach [`KEPT_BYTES`].
    pub text: Option<Arc<str>>,
    /// The files found in any text built under this name.
    pub parts: BTreeSet<PathBuf>,
    /// Whether any of those texts opts into the prelude or a snippet by its
    /// marker, so an edit of either is an edit of this shader.
    markers: BTreeSet<&'static str>,
    /// Hashes of the texts already looked at: a pipeline built again hands
    /// the same ones over.
    seen: HashSet<u64>,
}

impl ComposedShader {
    pub fn uses(&self, marker: &str) -> bool {
        self.markers.contains(marker)
    }
}

/// Every composed shader built so far.
#[derive(Default)]
pub(super) struct Composed {
    shaders: HashMap<(String, Option<String>), ComposedShader>,
    kept_bytes: usize,
    /// Texts no one has looked for files in yet: done off the thread that
    /// builds the pipeline.
    waiting: Vec<((String, Option<String>), Arc<str>)>,
}

impl Composed {
    /// Remembers that `text` was built as `label` by `crate_name`; `true`
    /// when it is new.
    pub fn note(
        &mut self,
        label: &str,
        crate_name: Option<&str>,
        text: &str,
        snippets: &[ShaderSnippet],
    ) -> bool {
        let key = (label.to_owned(), crate_name.map(str::to_owned));
        let shader = self
            .shaders
            .entry(key.clone())
            .or_insert_with(|| ComposedShader {
                label: label.to_owned(),
                crate_name: key.1.clone(),
                snippets: snippets.to_vec(),
                text: None,
                parts: BTreeSet::new(),
                markers: BTreeSet::new(),
                seen: HashSet::new(),
            });
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        text.hash(&mut hasher);
        if !shader.seen.insert(hasher.finish()) {
            return false;
        }
        if super::super::uses_prelude(text) {
            shader.markers.insert(super::super::MARKER);
        }
        for snippet in snippets.iter().filter(|snippet| snippet.used_by(text)) {
            shader.markers.insert(snippet.marker);
        }
        let text: Arc<str> = text.into();
        if shader.text.is_none() && self.kept_bytes + text.len() <= KEPT_BYTES {
            self.kept_bytes += text.len();
            shader.text = Some(text.clone());
        }
        self.waiting.push((key, text));
        true
    }

    pub fn has_waiting(&self) -> bool {
        !self.waiting.is_empty()
    }

    /// The texts to look for files in; hand what was found to [`found`](Self::found).
    pub fn take_waiting(&mut self) -> Vec<((String, Option<String>), Arc<str>)> {
        std::mem::take(&mut self.waiting)
    }

    pub fn found(&mut self, key: &(String, Option<String>), parts: BTreeSet<PathBuf>) {
        if let Some(shader) = self.shaders.get_mut(key) {
            shader.parts.extend(parts);
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &ComposedShader> {
        self.shaders.values()
    }
}

/// The first line of `part` in `text`, 1-based: where a file starts in the
/// shader it was joined into, to say an error in the file's own lines.
pub(super) fn line_of(text: &str, part: &str) -> Option<usize> {
    let at = text.find(body(part)).or_else(|| {
        let part = expanded(body(part))?;
        text.find(&part)
    })?;
    Some(text[..at].matches('\n').count() + 1)
}

/// Blank lines [`body`] left out before the text of a file.
pub(super) fn leading_lines(text: &str) -> usize {
    let start = text.len() - text.trim_start_matches(['\n', '\r']).len();
    text[..start].matches('\n').count()
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMMON: &str = "\n// common.wgsl\nfn common() -> f32 {\n    return 1.0;\n}\n\n";
    const LIGHT: &str = "//!use helio_prelude\nfn light() -> f32 { return common(); }\n";

    fn tree() -> SourceTree {
        SourceTree::new([
            (PathBuf::from("/t/common.wgsl"), COMMON.to_owned()),
            (PathBuf::from("/t/light.wgsl"), LIGHT.to_owned()),
            (PathBuf::from("/t/tiny.wgsl"), "// x\n".to_owned()),
        ])
    }

    fn parts(text: &str) -> Vec<String> {
        tree()
            .parts_of(text)
            .iter()
            .map(|path| path.to_str().unwrap().to_owned())
            .collect()
    }

    #[test]
    fn the_files_in_a_joined_text_are_found() {
        let text = format!("const N: u32 = 4u;\n{COMMON}\n{LIGHT}\nfn main() {{}}");
        assert_eq!(parts(&text), ["/t/common.wgsl", "/t/light.wgsl"]);
        // White space around a file is not part of it.
        assert_eq!(parts(&format!("{}\nfn x() {{}}", COMMON.trim())).len(), 1);
        assert!(parts("fn nothing() {}\n// x\n").is_empty());
    }

    #[test]
    fn a_file_rust_rewrote_inside_is_not_claimed() {
        let text = COMMON.replace("1.0", "2.0");
        assert!(parts(&text).is_empty());
    }

    #[test]
    fn a_file_whose_includes_are_already_in_is_still_found_and_replaced() {
        let text = format!(
            "fn prelude() {{}}\n{}",
            LIGHT.replace("//!use ", "//!used ")
        );
        assert_eq!(parts(&text), ["/t/light.wgsl"]);
        let tree = tree();
        let file = tree.file(Path::new("/t/light.wgsl")).unwrap();
        let edited = file.replace_in(
            Cow::Borrowed(&text),
            "//!use helio_prelude\nfn light() -> f32 { return 7.0; }\n",
        );
        assert_eq!(
            edited,
            "fn prelude() {}\n//!used helio_prelude\nfn light() -> f32 { return 7.0; }\n"
        );
    }

    #[test]
    fn an_edit_replaces_the_file_everywhere_and_nothing_else() {
        let text = format!("// before\n{COMMON}// after\n");
        let tree = tree();
        let file = tree.file(Path::new("/t/common.wgsl")).unwrap();
        let edited = file.replace_in(
            Cow::Borrowed(&text),
            "\n// common.wgsl\nfn common() -> f32 { return 3.0; }\n",
        );
        assert_eq!(
            edited,
            "// before\n\n// common.wgsl\nfn common() -> f32 { return 3.0; }\n\n// after\n"
        );
        assert!(matches!(
            file.replace_in(Cow::Borrowed("fn other() {}"), "x"),
            Cow::Borrowed("fn other() {}")
        ));
    }

    #[test]
    fn a_text_is_looked_at_once() {
        let mut composed = Composed::default();
        assert!(composed.note("A", Some("a"), COMMON, &[]));
        assert!(!composed.note("A", Some("a"), COMMON, &[]));
        assert!(composed.note("A", Some("a"), LIGHT, &[]));
        assert_eq!(composed.take_waiting().len(), 2);
        assert!(!composed.has_waiting());
        let shader = composed.iter().next().unwrap();
        assert!(shader.uses(crate::shader::MARKER));
        assert_eq!(shader.text.as_deref(), Some(COMMON));
    }

    #[test]
    fn lines_are_counted_in_the_file_that_was_edited() {
        let text = format!("// one\n// two\n{COMMON}");
        assert_eq!(line_of(&text, COMMON), Some(4));
        assert_eq!(leading_lines(COMMON), 1);
    }
}
