#!/usr/bin/env python3
"""File access gate: who may touch the real disk (Pulsar-Native#1684).

Clippy's `disallowed_methods` holds the rule (the root clippy.toml lists the
methods); CI denies it for every library and binary. Clippy cannot see that
somebody switched it off, so this script reads the source and fails when:
- the root clippy.toml does not ban one of DISK_METHODS;
- another clippy.toml, which clippy reads instead of the root one, stands
  outside the trees with their own rules ([fs] in architecture/layers.toml);
- an attribute lifts the ban (`allow`, `expect` or `warn` of the lint, of a
  group that holds it, or of all warnings) in a file that
  architecture/std-fs-allowed.txt does not list with a reason;
- a listed file no longer lifts it: the list only shrinks.

Not findings: tests, benches and examples, which may use the disk (`tests/`,
`benches/`, `examples/`, `#[cfg(test)]` items); an attribute on one item that
calls `create_shader_module`, the other method Helio bans, and nothing of the
disk; and a group allowed on an item that denies the ban again
(`#[allow(clippy::all)] #[deny(clippy::disallowed_methods)]`, generated code).

Helio's gate, and Pulsar-Native's: Pulsar runs this script from its Helio
submodule with `--root .`, as it does check_layers.py.

Usage: python scripts/architecture/check_fs.py [--root DIR] [--self-test]
"""

import os
import re
import sys
import tomllib
from pathlib import Path

ALLOWED = "architecture/std-fs-allowed.txt"

STD_FS = [
    "read", "read_to_string", "write", "copy", "rename", "remove_file", "remove_dir",
    "remove_dir_all", "create_dir", "create_dir_all", "read_dir", "metadata",
    "symlink_metadata", "canonicalize", "hard_link", "read_link", "set_permissions",
    "File::open", "File::create", "File::create_new", "File::options",
    "OpenOptions::open", "DirBuilder::create",
]
PATH_METHODS = [
    "exists", "try_exists", "is_file", "is_dir", "metadata", "symlink_metadata",
    "read_dir", "canonicalize", "read_link",
]
MMAP = [
    "Mmap::map", "MmapMut::map_mut", "MmapRaw::map_raw", "MmapOptions::map",
    "MmapOptions::map_exec", "MmapOptions::map_mut", "MmapOptions::map_copy",
    "MmapOptions::map_copy_read_only", "MmapOptions::map_raw",
    "MmapOptions::map_raw_read_only",
]
DISK_METHODS = (
    [f"std::fs::{f}" for f in [*STD_FS, "exists"]]
    + [f"tokio::fs::{f}" for f in [*STD_FS, "try_exists"]]
    + [f"std::path::Path::{f}" for f in PATH_METHODS]
    + [f"memmap2::{f}" for f in MMAP]
)

# The lint, its old name, and what else switches it off.
LINT = re.compile(r"clippy\s*::\s*(?:disallowed_methods?|all|style)\b|\bwarnings\b")
LIFTS = re.compile(r"\b(?:allow|expect|warn)\s*\(([^()]*)\)")
RESTORES = re.compile(r"\b(?:deny|forbid)\s*\([^()]*clippy\s*::\s*disallowed_methods\b")
CFG_TEST = re.compile(r"cfg\s*\(\s*(?:test\b|all\s*\(\s*test\b)")
# What reaches the disk in an item's text (RustEmbed's derive does in a debug build).
DISK_TEXT = re.compile(
    r"\bfs\s*::|\bfs\b\s*[,;}]|\bFile\s*::|\bOpenOptions\b|\bDirBuilder\b|\bMmap\w*|\bRustEmbed\b"
    r"|\.\s*(?:" + "|".join(PATH_METHODS) + r")\s*\(|\bPath\s*::\s*(?:" + "|".join(PATH_METHODS) + r")\b"
)
TOKEN = re.compile(
    r"""//[^\n]*
      | b?c?r(?P<hash>\#*)"(?:.|\n)*?"(?P=hash)
      | [bc]?"(?:[^"\\]|\\(?:.|\n))*"
      | b?'(?:[^'\\\n]|\\(?:x[0-9a-fA-F]{2}|u\{[^}]*\}|.))'
    """,
    re.X,
)
ATTRIBUTE = re.compile(r"#\s*(!?)\s*\[")
CLOSING = {"(": ")", "[": "]", "{": "}"}


def blank(match_text):
    return re.sub(r"[^\n]", " ", match_text)


def code_of(text):
    """The text with comments, strings and character literals blanked; every
    other character keeps its place."""
    out, i, n = [], 0, len(text)
    interesting = re.compile(r"/[/*]|[\"']|\b(?:b?c?r#*\"|[bc][\"'])")
    while i < n:
        found = interesting.search(text, i)
        if not found:
            out.append(text[i:])
            break
        at = found.start()
        out.append(text[i:at])
        if text.startswith("/*", at):
            depth, j = 1, at + 2
            while j < n and depth:
                if text.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
        else:
            token = TOKEN.match(text, at)
            # A lifetime, or an unfinished literal: one character of code.
            j = token.end() if token else at + 1
        out.append(blank(text[at:j]) if j > at + 1 else text[at:j])
        i = j
    return "".join(out)


def group_end(code, at):
    """The position after the bracket that closes the one at `at`."""
    stack = []
    for i in range(at, len(code)):
        c = code[i]
        if c in CLOSING:
            stack.append(CLOSING[c])
        elif stack and c == stack[-1]:
            stack.pop()
            if not stack:
                return i + 1
    return len(code)


def item_end(code, at):
    """The end of the item, statement, field or argument starting at `at`: its
    `;` or `,`, its closing brace, or the end of the block it is in."""
    i = at
    while i < len(code):
        c = code[i]
        if c in CLOSING:
            i = group_end(code, i)
            if c == "{":
                # `let x = match y { .. }.z();` goes on; an item does not.
                rest = re.compile(r"\s*([.?;]|else\b)").match(code, i)
                if not rest:
                    return i
            continue
        if c in ";,)]}":
            return i
        i += 1
    return i


def lifted(text):
    """The lines where a file's attributes lift the ban on the disk."""
    code = code_of(text)
    lines, i = [], 0
    while True:
        first = ATTRIBUTE.search(code, i)
        if not first:
            return lines
        # The run of attributes on one item (or one inner attribute).
        attributes, at, inner = [], first.start(), first.group(1) == "!"
        while True:
            head = ATTRIBUTE.match(code, at)
            if not head or (head.group(1) == "!") != inner:
                break
            end = group_end(code, head.end() - 1)
            attributes.append((at, code[at:end]))
            at = end + len(code[end:]) - len(code[end:].lstrip())
            if inner:
                break
        i = at
        end = len(code) if inner else item_end(code, at)
        if any(CFG_TEST.search(a) for _, a in attributes):
            i = end
            continue
        item = code[at:end]
        if not inner and "create_shader_module" in item and not DISK_TEXT.search(item):
            continue
        for k, (where, attribute) in enumerate(attributes):
            lifts = any(LINT.search(m.group(1)) for m in LIFTS.finditer(attribute))
            if lifts and not any(RESTORES.search(later) for _, later in attributes[k + 1:]):
                lines.append(code.count("\n", 0, where) + 1)


def listed(root):
    entries, errors = {}, []
    for n, line in enumerate((root / ALLOWED).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        path, _, reason = (part.strip() for part in line.partition("|"))
        if not reason:
            errors.append(f"{ALLOWED}:{n}: `path | reason` with a reason")
        if path in entries:
            errors.append(f"{ALLOWED}:{n}: {path} is listed twice")
        entries[path] = reason
    return entries, errors


def banned(path):
    methods = tomllib.loads(path.read_text(encoding="utf-8")).get("disallowed-methods", [])
    return {m if isinstance(m, str) else m["path"] for m in methods}


def check(root):
    config = tomllib.loads((root / "architecture/layers.toml").read_text(encoding="utf-8"))["fs"]
    own_rules = set(config.get("own_rules", []))
    allowed, errors = listed(root)

    missing = [m for m in DISK_METHODS if m not in banned(root / "clippy.toml")]
    if missing:
        errors.append(f"clippy.toml does not ban {', '.join(missing)}")

    lifting, count = set(), 0
    for top in config["dirs"]:
        for directory, subdirs, files in os.walk(root / top):
            here = Path(directory).relative_to(root).as_posix()
            if here in own_rules:
                subdirs.clear()
                continue
            subdirs[:] = sorted(
                d for d in subdirs
                if d not in ("target", "node_modules", "tests", "benches", "examples")
                and not d.startswith(".")
            )
            for name in sorted(files):
                path = f"{here}/{name}"
                if name in ("clippy.toml", ".clippy.toml"):
                    errors.append(f"{path} replaces the root clippy.toml, and its ban, for the crates under it")
                elif name.endswith(".rs"):
                    count += 1
                    text = (root / path).read_text(encoding="utf-8", errors="replace")
                    lines = lifted(text) if "#" in text else []
                    if lines:
                        lifting.add(path)
                    if path not in allowed:
                        errors += [f"{path}:{n} lifts the ban on direct file access and is not in {ALLOWED}"
                                   for n in lines]
    errors += [f"{path} no longer lifts the ban (or is gone): remove it from {ALLOWED}"
               for path in sorted(set(allowed) - lifting)]
    print(f"file access: {count} files read, {len(lifting)} may touch the disk, {len(errors)} errors")
    for error in errors:
        print(f"error: {error}")
    return not errors


SELF_TEST = [
    # (what it is, lines found, source)
    ("a plain allow", [1], "#[allow(clippy::disallowed_methods)]\nfn a() { std::fs::read(p); }"),
    ("no disk call needed", [1], "#[allow(clippy::disallowed_methods)]\nfn a() { helper(p); }"),
    ("a whole file", [2], "//! docs\n#![allow(clippy::disallowed_methods)]\nfn a() { d.create_shader_module(x); }"),
    ("one of several lints, over lines", [1], "#[allow(\n    dead_code,\n    clippy::disallowed_methods,\n)]\nfn a() {}"),
    ("a reason with brackets", [1], '#[allow(clippy::disallowed_methods, reason = "a (b) c")]\nfn a() {}'),
    ("expect and warn", [1, 3], "#[expect(clippy::disallowed_methods)]\nfn a() {}\n#[warn(clippy::all)]\nfn b() {}"),
    ("groups and all warnings", [1, 2, 3], "#[allow(clippy::all)] fn a() {}\n#[allow(clippy::style)] fn b() {}\n#[allow(warnings)] fn c() {}"),
    ("the old name", [1], "#[allow(clippy::disallowed_method)] fn a() {}"),
    ("behind cfg_attr", [1], "#[cfg_attr(windows, allow(clippy::disallowed_methods))] fn a() {}"),
    ("a statement", [2], "fn a() {\n    #[allow(clippy::disallowed_methods)]\n    let x = p.exists();\n}"),
    ("after other attributes", [2], "#[inline]\n#[allow(clippy::disallowed_methods)]\nfn a() {}"),
    ("cfg(not(test))", [1], "#[cfg(not(test))] #[allow(clippy::disallowed_methods)] fn a() {}"),
    ("after a char literal and a lifetime", [2], "fn a<'x>(q: &'x str) { q.split('\"'); }\n#[allow(clippy::disallowed_methods)] fn b() {}"),
    ("a shader module and the disk", [1], "#[allow(clippy::disallowed_methods)]\nfn a() { let s = fs::read(p); d.create_shader_module(s); }"),
    ("a shader module", [], "fn a() {\n    #[allow(clippy::disallowed_methods)]\n    let m = d.create_shader_module(D { s });\n    p.exists();\n}"),
    ("another lint", [], "#[allow(dead_code, clippy::type_complexity)] fn a() {}"),
    ("tests", [], "#[cfg(test)]\nmod tests {\n    #[allow(clippy::disallowed_methods)]\n    fn a() {}\n}"),
    ("the ban put back", [], "#[allow(clippy::all)]\n#[deny(clippy::disallowed_methods)]\nmod a {}"),
    ("comments and strings", [], '// #[allow(clippy::all)]\n/* /* */ #[allow(clippy::all)] */\nconst A: &str = r#"\n#[allow(clippy::all)]"#;'),
]


def self_test():
    failed = [f"{what}: found {lifted(source)}, expected {lines}"
              for what, lines, source in SELF_TEST if lifted(source) != lines]
    print(f"self-test: {len(SELF_TEST) - len(failed)} of {len(SELF_TEST)} pass")
    for line in failed:
        print(f"error: {line}")
    return not failed


def main():
    args = sys.argv[1:]
    if "--self-test" in args:
        sys.exit(0 if self_test() else 1)
    root = Path(args[args.index("--root") + 1]) if "--root" in args else Path(__file__).resolve().parents[2]
    sys.exit(0 if check(root.resolve()) else 1)


if __name__ == "__main__":
    main()
