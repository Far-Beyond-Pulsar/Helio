//! Shaders put together in Rust: which files are in them, and what they read
//! after an edit.
//!
//! Most of the engine's WGSL is not handed over as one file. A mesh drawer's
//! module is a template with its hooks filled in, a material's graph, the
//! lowering and a dozen shared libraries joined into one string; a kernel is
//! its file after the constants Rust wrote. Such a text says nothing about
//! where it came from, and asking every site that joins one to say so would
//! be a rule each new pass can forget. The text itself says it. So this
//! module knows the source tree's `.wgsl` files ([`SourceTree`]) and works on
//! their lines:
//!
//! * a file is *in* a text when most of the lines only that file has are
//!   ([`SourceTree::parts_of`]), so filling in a hook or taking out a section
//!   does not hide it;
//! * an edit is what changed between the file as it was built in and as it is
//!   saved, and goes into the text where the lines around it are, like a
//!   patch ([`SourceTree::with_edits`]). All of it goes in or none: an edit of the very
//!   lines Rust rewrote has no place there, and is reported instead of drawn
//!   wrong.
//!
//! Nothing here touches the disk or the registry's lock; `hot` does both.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::super::ShaderSnippet;

/// Lines of a file only it has that say it is in a text, out of ten.
const TELLING: usize = 6;

/// Lines around a change that place it, most first: fewer when Rust rewrote
/// one of them.
const CONTEXT: [usize; 4] = [3, 2, 1, 0];

/// Most composed text kept to validate edits against, over all shaders. A
/// shader past it still reloads; its edits are judged by the GPU alone.
const KEPT_BYTES: usize = 64 << 20;

/// A line as it is compared: without the white space around it, and with an
/// include's marker as it was before expansion marked it done
/// (`shader::resolve_with` turns `//!use x` into `//!used x`).
fn line_key(line: &str) -> &str {
    let line = line.trim();
    line.strip_prefix("//!used ")
        .or_else(|| line.strip_prefix("//!use "))
        .unwrap_or(line)
}

fn hash_of(line: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    line.hash(&mut hasher);
    hasher.finish()
}

/// A `.wgsl` file of the source tree, as it was when the tree was read.
pub(super) struct TreeFile {
    pub path: PathBuf,
    pub text: Arc<str>,
    /// How many of its lines no other text of the tree has.
    own_lines: usize,
    /// The first file of the tree with the same text, this one if none.
    same_as: usize,
}

/// The `.wgsl` files the binary may have been built from.
#[derive(Default)]
pub(super) struct SourceTree {
    files: Vec<TreeFile>,
    by_path: HashMap<PathBuf, usize>,
    /// Which file has a line, for the lines only one has ([`hash_of`]).
    owners: HashMap<u64, Option<usize>>,
}

impl SourceTree {
    pub fn new(files: impl IntoIterator<Item = (PathBuf, String)>) -> Self {
        let mut tree = Self::default();
        let mut texts: HashMap<Arc<str>, usize> = HashMap::new();
        for (path, text) in files {
            let index = tree.files.len();
            let text: Arc<str> = text.into();
            let same_as = *texts.entry(text.clone()).or_insert(index);
            if same_as == index {
                for line in text.lines().map(line_key).filter(|line| !line.is_empty()) {
                    tree.owners
                        .entry(hash_of(line))
                        .and_modify(|owner| {
                            if *owner != Some(index) {
                                *owner = None;
                            }
                        })
                        .or_insert(Some(index));
                }
            }
            tree.by_path.insert(path.clone(), index);
            tree.files.push(TreeFile {
                path,
                text,
                own_lines: 0,
                same_as,
            });
        }
        for owner in tree.owners.values().flatten() {
            tree.files[*owner].own_lines += 1;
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

    /// The files in `text`. Two files with the same text are both named:
    /// either may be the one.
    pub fn parts_of(&self, text: &str) -> BTreeSet<PathBuf> {
        let mut found: HashMap<usize, HashSet<u64>> = HashMap::new();
        for line in text.lines() {
            let line = hash_of(line_key(line));
            if let Some(Some(owner)) = self.owners.get(&line) {
                found.entry(*owner).or_default().insert(line);
            }
        }
        self.files
            .iter()
            .filter(|file| {
                let own = self.files[file.same_as].own_lines;
                found
                    .get(&file.same_as)
                    .is_some_and(|lines| lines.len() * 10 >= own * TELLING)
            })
            .map(|file| file.path.clone())
            .collect()
    }

    /// `text` with what `edits` changed in its files changed in it too, and
    /// the files that were.
    pub fn with_edits<'a>(
        &self,
        text: Cow<'a, str>,
        edits: &HashMap<PathBuf, String>,
    ) -> (Cow<'a, str>, Vec<PathBuf>) {
        if edits.keys().all(|path| !self.by_path.contains_key(path)) {
            return (text, Vec::new());
        }
        let mut taken = Vec::new();
        let mut out = text;
        for path in self.parts_of(&out) {
            let (Some(new), Some(file)) = (edits.get(&path), self.file(&path)) else {
                continue;
            };
            if let Some(edited) = patched(&out, &file.text, new) {
                out = Cow::Owned(edited);
                taken.push(path);
            }
        }
        (out, taken)
    }
}

/// Lines of the old text that read as lines of the new one.
struct Change {
    old: Range<usize>,
    new: Range<usize>,
}

/// What changed between `old` and `new`: between the lines both have once,
/// in the same order, whatever differs.
fn changes(old: &[&str], new: &[&str]) -> Vec<Change> {
    let mut found = Vec::new();
    collect_changes(old, new, 0, 0, &mut found);
    found
}

fn collect_changes(
    old: &[&str],
    new: &[&str],
    old_at: usize,
    new_at: usize,
    found: &mut Vec<Change>,
) {
    let same = |(a, b): &(&&str, &&str)| line_key(a) == line_key(b);
    let head = old.iter().zip(new).take_while(same).count();
    let (old, new) = (&old[head..], &new[head..]);
    let tail = old
        .iter()
        .rev()
        .zip(new.iter().rev())
        .take_while(same)
        .count();
    let (old, new) = (&old[..old.len() - tail], &new[..new.len() - tail]);
    let (old_at, new_at) = (old_at + head, new_at + head);
    if old.is_empty() && new.is_empty() {
        return;
    }
    let mut anchors = common_once(old, new);
    if anchors.is_empty() {
        found.push(Change {
            old: old_at..old_at + old.len(),
            new: new_at..new_at + new.len(),
        });
        return;
    }
    anchors.push((old.len(), new.len()));
    let (mut o, mut n) = (0, 0);
    for (next_o, next_n) in anchors {
        collect_changes(
            &old[o..next_o],
            &new[n..next_n],
            old_at + o,
            new_at + n,
            found,
        );
        (o, n) = (next_o + 1, next_n + 1);
    }
}

/// The longest run of lines that are once in each of `old` and `new` and in
/// the same order in both, as their indices.
fn common_once(old: &[&str], new: &[&str]) -> Vec<(usize, usize)> {
    let once = |lines: &[&str]| {
        let mut at: HashMap<String, Option<usize>> = HashMap::new();
        for (index, line) in lines.iter().enumerate() {
            at.entry(line_key(line).to_owned())
                .and_modify(|at| *at = None)
                .or_insert(Some(index));
        }
        at
    };
    let (in_old, in_new) = (once(old), once(new));
    let mut pairs: Vec<(usize, usize)> = in_old
        .iter()
        .filter_map(|(line, at)| Some(((*at)?, (*in_new.get(line)?)?)))
        .collect();
    pairs.sort_unstable();
    // Longest increasing run of the second index: `ends[k]` is the pair a run
    // of `k + 1` ends in soonest.
    let mut ends: Vec<usize> = Vec::new();
    let mut before = vec![usize::MAX; pairs.len()];
    for (index, pair) in pairs.iter().enumerate() {
        let k = ends.partition_point(|&end| pairs[end].1 < pair.1);
        if k > 0 {
            before[index] = ends[k - 1];
        }
        if k == ends.len() {
            ends.push(index);
        } else {
            ends[k] = index;
        }
    }
    let mut run = Vec::new();
    let mut at = ends.last().copied().unwrap_or(usize::MAX);
    while at != usize::MAX {
        run.push(pairs[at]);
        at = before[at];
    }
    run.reverse();
    run
}

/// `text` with the changes from `old` to `new` in it; `None` when one of them
/// has no place there. A change `text` already has is left alone.
fn patched(text: &str, old: &str, new: &str) -> Option<String> {
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let old: Vec<&str> = old.lines().collect();
    let new: Vec<&str> = new.lines().collect();
    let mut out = String::with_capacity(text.len());
    let mut done = 0;
    let mut changed = false;
    for change in changes(&old, &new) {
        let Some((at, replaced)) = place(&lines, done, &old, &new, &change) else {
            continue;
        };
        let at = at?;
        out.extend(lines[done..at].iter().copied());
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        for line in &new[change.new.clone()] {
            out.push_str(line);
            out.push('\n');
        }
        done = at + replaced;
        changed = true;
    }
    out.extend(lines[done..].iter().copied());
    changed.then_some(out)
}

/// Where in `lines` (from `from` on) `change` goes and how many lines it
/// takes the place of; `Some((None, _))` when nowhere, `None` when it is
/// already made.
#[allow(clippy::type_complexity)]
fn place(
    lines: &[&str],
    from: usize,
    old: &[&str],
    new: &[&str],
    change: &Change,
) -> Option<(Option<usize>, usize)> {
    let find = |parts: [&[&str]; 3]| {
        let wanted: Vec<&str> = parts.concat().iter().map(|line| line_key(line)).collect();
        if wanted.iter().all(|line| line.is_empty()) {
            return None;
        }
        (from..(lines.len() + 1).saturating_sub(wanted.len())).find(|&at| {
            wanted
                .iter()
                .zip(&lines[at..])
                .all(|(wanted, line)| *wanted == line_key(line))
        })
    };
    let replaced = change.old.len();
    for context in CONTEXT {
        let before = &old[change.old.start.saturating_sub(context)..change.old.start];
        let after = &old[change.old.end..(change.old.end + context).min(old.len())];
        let as_new = || find([before, &new[change.new.clone()], after]);
        // Lines only added leave the old text findable around them.
        if replaced == 0 && as_new().is_some() {
            return None;
        }
        if let Some(at) = find([before, &old[change.old.clone()], after]) {
            return Some((Some(at + before.len()), replaced));
        }
        if replaced > 0 && as_new().is_some() {
            return None;
        }
    }
    Some((None, 0))
}

/// The line of `file` that line `line` of `text` is, both 1-based: to say an
/// error in a composed shader in the lines of the file that was edited.
pub(super) fn line_in_file(file: &str, text: &str, line: usize) -> Option<usize> {
    const AROUND: usize = 6;
    let file: Vec<&str> = file.lines().map(line_key).collect();
    let text: Vec<&str> = text.lines().map(line_key).collect();
    let at = line.checked_sub(1).filter(|at| *at < text.len())?;
    let alike = |index: usize| {
        (1..=AROUND)
            .flat_map(|by| {
                [
                    (index.checked_sub(by), at.checked_sub(by)),
                    (Some(index + by), Some(at + by)),
                ]
            })
            .filter(|(a, b)| match (a, b) {
                (Some(a), Some(b)) => file.get(*a).is_some() && file.get(*a) == text.get(*b),
                _ => false,
            })
            .count()
    };
    (0..file.len())
        .filter(|&index| file[index] == text[at])
        .max_by_key(|&index| alike(index))
        .filter(|&index| alike(index) >= AROUND.min(file.len().saturating_sub(1)))
        .map(|index| index + 1)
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

/// A composed shader's label and the crate that builds it.
pub(super) type Key = (String, Option<String>);

/// Every composed shader built so far.
#[derive(Default)]
pub(super) struct Composed {
    shaders: HashMap<Key, ComposedShader>,
    kept_bytes: usize,
    /// Texts no one has looked for files in yet: done off the thread that
    /// builds the pipeline.
    waiting: Vec<(Key, Arc<str>)>,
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
    pub fn take_waiting(&mut self) -> Vec<(Key, Arc<str>)> {
        std::mem::take(&mut self.waiting)
    }

    pub fn found(&mut self, key: &Key, parts: BTreeSet<PathBuf>) {
        if let Some(shader) = self.shaders.get_mut(key) {
            shader.parts.extend(parts);
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &ComposedShader> {
        self.shaders.values()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMMON: &str = "\n// common.wgsl\nfn common() -> f32 {\n    return 1.0;\n}\n\n";
    const LIGHT: &str = "//!use helio_prelude\nfn light() -> f32 {\n    let a = common();\n    // HOOK\n    let b = a * 2.0;\n    return b;\n}\n";

    fn tree() -> SourceTree {
        SourceTree::new([
            (PathBuf::from("/t/common.wgsl"), COMMON.to_owned()),
            (PathBuf::from("/t/light.wgsl"), LIGHT.to_owned()),
            (PathBuf::from("/t/copy.wgsl"), LIGHT.to_owned()),
            (
                PathBuf::from("/t/other.wgsl"),
                "fn other() {\n}\n".to_owned(),
            ),
        ])
    }

    fn parts(text: &str) -> Vec<String> {
        tree()
            .parts_of(text)
            .iter()
            .map(|path| path.to_str().unwrap().to_owned())
            .collect()
    }

    /// `text` after `/t/<file>` was edited to `new`; `None` if it was not taken.
    fn edited(text: &str, file: &str, new: &str) -> Option<String> {
        let path = PathBuf::from(format!("/t/{file}"));
        let edits = HashMap::from([(path.clone(), new.to_owned())]);
        let (out, taken) = tree().with_edits(Cow::Borrowed(text), &edits);
        assert_eq!(taken.is_empty(), matches!(out, Cow::Borrowed(_)));
        (taken == [path]).then(|| out.into_owned())
    }

    #[test]
    fn the_files_in_a_joined_text_are_found() {
        let text = format!("const N: u32 = 4u;\n{COMMON}\n{LIGHT}\nfn main() {{}}");
        assert_eq!(
            parts(&text),
            ["/t/common.wgsl", "/t/copy.wgsl", "/t/light.wgsl"]
        );
        assert!(parts("fn nothing() {}\n}\n").is_empty());
        // One line of a file is not the file.
        assert!(parts("fn light() -> f32 {\n}").is_empty());
    }

    #[test]
    fn an_edit_goes_where_the_file_is_and_nowhere_else() {
        let text = format!("// before\n{COMMON}{LIGHT}// after\n");
        assert_eq!(
            edited(&text, "common.wgsl", &COMMON.replace("1.0", "3.0")).unwrap(),
            text.replace("1.0", "3.0")
        );
        assert_eq!(edited("fn main() {}", "common.wgsl", "fn x() {}"), None);
    }

    #[test]
    fn an_edit_goes_into_a_file_rust_rewrote_elsewhere() {
        let filled = LIGHT
            .replace("//!use helio_prelude", "//!used helio_prelude")
            .replace(
                "    // HOOK\n",
                "    let hook = 1.0;\n    let more = 2.0;\n",
            );
        let new = LIGHT
            .replace("return b;", "let c = b + 1.0;\n    return c;")
            .replace("fn light()", "fn helper() {}\nfn light()");
        assert_eq!(
            edited(&filled, "light.wgsl", &new).unwrap(),
            filled
                .replace("return b;", "let c = b + 1.0;\n    return c;")
                .replace("fn light()", "fn helper() {}\nfn light()")
        );
    }

    #[test]
    fn an_edit_of_what_rust_rewrote_is_not_taken_in_part() {
        let filled = LIGHT.replace("// HOOK", "let hook = 1.0;");
        let new = LIGHT
            .replace("// HOOK", "// HOOK here")
            .replace("return b;", "return b + 1.0;");
        assert_eq!(edited(&filled, "light.wgsl", &new), None);
    }

    #[test]
    fn a_text_that_has_the_edit_already_stays() {
        let end = format!("{LIGHT}fn added() {{}}\n");
        assert_eq!(edited(&end, "light.wgsl", &end), None);
        let inside = LIGHT.replace("2.0", "4.0");
        assert_eq!(edited(&inside, "light.wgsl", &inside), None);
        // Taken once, at the end and in the middle.
        assert_eq!(edited(LIGHT, "light.wgsl", &end).unwrap(), end);
        assert_eq!(edited(LIGHT, "light.wgsl", &inside).unwrap(), inside);
        // A file joined without a line end keeps its last line its own.
        let joined = edited(LIGHT.trim_end(), "light.wgsl", &end).unwrap();
        assert_eq!(joined, end);
    }

    #[test]
    fn changes_are_found_between_the_lines_that_stayed() {
        let old = ["a", "b", "c", "d", "e", "f"];
        let new = ["a", "x", "c", "d", "y", "z", "f"];
        let found: Vec<_> = changes(&old, &new)
            .into_iter()
            .map(|change| (change.old, change.new))
            .collect();
        assert_eq!(found, [(1..2, 1..2), (4..5, 4..6)]);
        assert!(changes(&old, &old).is_empty());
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
    fn a_line_is_named_in_the_file_that_was_edited() {
        let text = format!("// one\n// two\n{COMMON}{LIGHT}");
        // `return 1.0;`
        assert_eq!(line_in_file(COMMON, &text, 6), Some(4));
        assert_eq!(line_in_file(LIGHT, &text, 6), None);
        assert_eq!(line_in_file(COMMON, &text, 1), None);
    }
}
