---
name: helio-architecture
description: Mandatory for any work that touches Helio (the renderer) or Pulsar's rendering side: Helio crates, Pulsar plugins under plugins/vendor/*, SceneDB components that publish GPU rows, render features and passes, WGSL, render graphs and presets, scene derivations, or editor tools for an object kind. Use it before reading, designing, editing, reviewing or briefing a session or subagent about such work, including bug fixes, perf work, tests and small changes. It makes the agent read the code first, keep the layered plugin architecture, avoid duplicating any concept, and hold the design to AAA quality, with no naive solutions or cheap tricks.
---

# Helio architecture discipline

Helio is meant to be an AAA renderer, and Pulsar its engine and editor. Every
change has to leave the architecture cleaner than it found it. A fix that
works but is naive, duplicated, special-cased or put in the wrong layer is a
regression, even when the tests pass.

Follow the steps in order. Don't write code before step 3.

## 1. Read before you design

The architecture is written down. Read it, then read the code it describes.
Never design from memory, from a summary, or from what the code "probably" does.

- **Plan docs (Helio, `docs/architecture/`):**
  - `layered-rewrite.md`: layers, rules, buffer contracts, extension points, why this shape.
  - `plugin-migration.md`: every object kind is a plugin, what Helio is, the plugin table, and the "As built" sections for what actually landed.
  - `typed-bindings.md`: ports and columns, how a pass gets what it reads. The guide with a whole pass is `docs/custom-render-pass.md`.
  - `rendering.md`: how the frame is lit. Start with "The frame today", then the section of what you touch.
- **Layer gate:** `architecture/layers.toml`, plus `architecture/layer-violations.txt` (this list only shrinks).
- **Pulsar docs:** `AGENTS.md` and the relevant pages of the docs repository, which Pulsar-Native mounts at `docs/public/docs/engine-dev/` (SceneDB, ECS, render graph, plugin system, frames, lens, LOD, memory, and so on).
- **The code itself:**
  - The owning plugin's crates.
  - The api crate of each concept you will touch.
  - The frame and spine contracts.
  - Every current caller of what you change.
  - Read whole functions and files, not grep hits.
  - Follow the data: where a value is produced, published (key, row ABI), consumed, and shown.
- **Existing tests for the area:** they tell you the intended behaviour, and what is already broken.

Write down, for yourself, what owns the thing you are changing and how data flows through it. If you can't, you haven't read enough.

## 2. Find the owner, and check nothing already does it

**Every concept has exactly one owner.**

| Concept | Owner |
|---|---|
| Object kinds: mesh (with virtual geometry), light, 2D light, material, sky, fog, water, fluids, voxel, foliage, decal, portal, lens, post, GI, bake, particles, sprites, splines, cables | Their plugin in Pulsar `plugins/vendor/<kind>/`: `api`, `component`, `feature`, `editor`, `examples` |
| The pipelines the engine ships | Pulsar's `pulsar.default_pipelines` plugin, made from Helio's presets |
| Kind-agnostic pieces: views and their budget, cameras, jitter, motion vectors, coordinate spaces, draw phases, G-buffer layout, scene colour chain, lighting-input contracts, uploads, the graph | The frame and spine in Helio core |
| Host settings: every setting a host can change | `helio-settings`; Pulsar's schema, editor UI and game config are generated from it |
| Threads and pipeline compiles in Helio-layer code | `helio-tasks` (run by the host's task system) and `helio_core::compile` |
| Small networks that stand in for a costly function in a shader: training, scoring, the WGSL they ship as | `helio-network-fit`; the function's owner has the inputs, the examples and the generated file |
| CPU profiling scopes | The `profiling` crate in the public Pulsar-Profiling repository |
| Creating, drawing and presenting renderers in Pulsar | Pulsar's engine-owned `render_runtimes` service; plugins get handles and outputs and never build Helio themselves |

Before adding anything (a struct, WGSL function, constant, key, buffer, pass, setting, registry, trait or helper), search for an existing one:

- `rg` the concept's names and synonyms across Helio and Pulsar, including WGSL snippets, `*-api` crates, `helio-frame-api`, the prelude, and `crates/core`.
- Look for an existing seam before inventing one. Seams that exist include:
  - feature registrar methods, and what `helio-frame-api` adds to them (a tracer, a light sampler, a denoiser, an upscaler, a lighting model, an air light source);
  - scene derivations;
  - frame seams & contracts (`Phase::GBuffer` drawers, `LightSampler` + frame light tree & inline `frame_light_evaluate`, direct-light pass -> denoiser signals -> deferred composite, `RayClass::Nearest` / `RayClass::Occlusion` ray streams answered by every registered `Tracer` — with `Phase::ShadowCasters` drawn only where the shadow atlas is built — `helio_frame_api::rays::SCENE_RAYS` TLAS, `helio_frame_api::media` participating media, `helio_frame_api::color` post chain, `helio_frame_api::upscale` upscaler contract, kind-to-kind surface queries, and frame pixel history/reprojection). The list with a line on each is at the top of `helio-frame-api/src/lib.rs`: look there for colliders, sampling, reservoirs, the radiance cache, selection and editor markers too;
  - draw phases;
  - views: `ViewContext::render_view`, `NodeDescriptor::once_per_frame` for nodes that must not repeat per view, and `main_only` for those a view goes without;
  - coordinate spaces (`helio_core::frame_values::COORDINATE_SPACES`) for content drawn through a rigid transform, such as portals, which add draws to the main view instead of a second view;
  - typed ports (`helio_core::graph::ports`): a `Contract` in the owner's api crate and an `Io` call in the pass, with `Io::optional` or `Io::maybe` for an input whose producer may be absent;
  - `helio_core::upload::FrameUploads` for buffer writes, `helio-tasks` for threads, `helio_core::compile::Compiling` for pipeline compiles off the frame;
  - `helio-settings` for every setting a host can change;
  - the editor's `ui_level_editor::extend` registrations;
  - the asset loader and reload registrations;
  - another kind's component, used every frame: the `component_api!` of its api crate (`pulsar_world_registry::class_access`), resolved once a frame;
  - by-name component methods and properties, for scripts, placing and loading only.
- If it exists, use it: include the owner's WGSL snippet and depend on the owner's api crate.
- If it exists in the wrong place, move it to its owner in the same change, and delete the old one.

Never:
- copy a struct, constant, WGSL function or row layout;
- keep a private fallback copy for when the owner is absent (absent owner = a stand-in through the contract);
- name another owner's key by string literal (use its `BufferContract`/`PoolContract`/key const);
- add a second path that does what an existing path does.

Pulsar's `crates/core/one_owner` test catches WGSL and key copies. Its `exceptions.txt` only shrinks. Never add a line to get a change through.

## 3. Hold the design to AAA, at scale

Before writing code, write a short design note answering four questions:

1. **How do the best engines solve this?** Name concrete techniques and where they come from (e.g. UE5 Lumen/VSM/RDG, Frostbite FrameGraph, Unity SRP/HDRP, Decima, id Tech, Bevy, published GDC/SIGGRAPH work). Use real knowledge, not vague references. Say what each costs and where each breaks.
2. **Why is ours at least as good for our constraints?** The engine is generic: it serves any game, any world type and any mix of plugins, and no single setup is its target. Engine-wide constraints are:
   - tens of thousands of objects, many lights, volumes and views;
   - large worlds (f64 world positions rebased to the frame origin);
   - any plugin may be absent;
   - hardware ranges from modest to high-end. A design must scale up to use more cores, VRAM and GPU throughput, and down through quality settings. It is never capped at, or tuned to, the machine it was developed on.

   Each kind adds its own constraints. For voxels, that means Earth- and Moon-scale planets (6371 km), 10 cm voxels and full destruction. Judge a design against the engine-wide constraints plus those of the kinds it touches, and never shape engine code around one kind's or one example's needs.

   If a better known design exists, use it instead of the weaker one, even when it is more work.
3. **What scales with what?** CPU, GPU and memory cost versus objects, lights, views, screen size, world size and edits. Per-frame work must scale with what changed or what is visible, never with everything that exists.
4. **Where does it live?** The layer and crate (step 2), and why it can't live lower or more generically.

### Red flags

Each of these means the design is wrong; redesign instead of shipping it:

**Special-casing**
- Magic constants or thresholds tuned until one scene or one test looks right.
- A fix that only works in one example (voxel_craft, one level) instead of the engine path all setups share.
- Kind names, `if kind == ...`, or downcasts to a concrete pass in core, the spine, presets or a host.
- Renderer setters or mailboxes for one kind. Component methods are the only API, and the editor and scripts call the same ones.

**Coordinate spaces**

- World-space producers must carry the object's authored space identity with
  its position, direction, or bounds. A rigid transform places data. Equal
  coordinates or equal matrices can describe distinct spaces.
- When shading a remapped surface, resolve its destination and transform
  point and directional inputs through the frame's remap contracts. Match
  local contributors by space before testing spatial influence. Material graph
  world-space inputs use the content-space eye and surface. Geometry and final
  G-buffer vectors use the drawn space.
- World-space overlays and effects must honor the aperture and its depth.
  Composite camera-side participating media along the ray segment up to the
  opening. Destination media need their own segment and matching sources.
  Screen-space bloom and exposure consume the resulting visible radiance.
- Verify a direct view, a view through an aperture, and overlapping XYZ
  placements with different space identities. Use optional frame or owner API
  contracts so consumers work when the producer is absent.

**Per-frame cost and stalls**
- Per-frame O(all objects) CPU scans, per-frame GPU buffer or bind-group re-creation, or per-frame allocation in hot paths.
- Blocking readbacks, `device.poll(Wait)` in the frame, sleeps, or "wait N frames" instead of a real readiness signal.
- Picking "the first directional light" or "the first anything" instead of an explicit contract.
- A second view (camera, targets, per-view lighting, composite) for content that is a rigid transform of what the main view already draws. Transform it into the main view instead. Portals are coordinate spaces, not views; a view is only for what really needs its own image, such as a planar reflection.
- Raw threads, or pipeline compiles on the frame, in Helio-layer code.

**Reaching another plugin**
- A plugin that uses another past a contract its descriptor requires: a crate that is no `api` member, a class it names without the `class` contract, a copy of the other's shapes, defaults or parsing.
- Another plugin's component read or written by name or through JSON in a frame (`get_component_property`, `call_component_method`, `to_json`). It costs a search, a lock and allocations for each object. The owner offers a `component_api!`; if it lacks the property, add it there.
- An api that is slow at scale: it allocates for each call, returns a new list for each object, takes a lock inside a loop, or gives everything again instead of what changed. Design it for ten thousand callers: plain values, buffers the caller keeps, regions and cursors.
- Two plugins that know each other where a neutral contract would do (what is solid, what is liquid: `pulsar_solids`, `pulsar_liquids`).

**Hiding problems**
- Hiding an artefact (bias, blur, clamp, fade, extra samples) without fixing its cause.
- Loosening a test threshold, disabling or ignoring a test, or catching and dropping an error so a change passes.
- Env-var knobs or feature flags as a substitute for explicit config.
- Silencing warnings. Delete dead code; a narrow `#[allow]` needs a one-line reason, and no crate-wide or global allow is added.

**Leftovers and private copies**
- `v2`/compat paths or old code kept "just in case".
- Copying code "for now" with a TODO to dedupe.
- A private graph, private G-buffer drawer or private resource that duplicates what the frame provides.
- A git dependency on Pulsar-Native from Helio or a plugin. Shared crates have their own repositories.

## 4. Architecture invariants

The full rules are in the plan docs; a change must keep all of these:

1. **Dependencies point down only:** core → scene → feature-api → kinds' `*-api` → spine → features, and the renderer facade beside the features (it knows none), then presets, then hosts (`architecture/layers.toml`). A feature impl crate depends only on core and other kinds' `*-api` crates, never on another feature's impl crate.
2. **Helio knows no object kind and defines no SceneDB components.** Helio core declares contracts (key, row ABI, version), and features consume what components publish under them.
3. **A plugin owns everything about its kind:** its component (data plus scriptable methods), its feature (passes, nodes, settings, debug views, scene derivation), its contracts (api crate: keys, row ABIs, WGSL snippets), its file formats, importers and migrations, and its editor UI through extension registrations.
4. **The consumer's api crate owns a row ABI.** The component asserts that its layout matches, and Rust/WGSL layout tests guard it.
5. **`*-api` and `feature-api` crates have no `static`, `thread_local!` or `inventory::collect!`.**
6. **Graphs are data.** Code registers nodes; presets name no kind.
7. **A disabled plugin is absent.** A plugin registers only from its root crate (the package at its directory, `<kind>_plugin`; editor registrations behind its `editor` feature). Every registration carries `origin: pulsar_plugins::origin!()`, implements `pulsar_plugins::Contribution` (declared with `pulsar_plugins::registration!`) and is iterated through `pulsar_plugins::registered::<T>()`. No host links a plugin crate by name: hosts reach a plugin through its root (`plugins/installed` is generated).
8. **Kinds meet only at frame contracts, extension points, draw phases, neutral contract crates, and each other's api crates,** each one a contract the user's descriptor requires. Using another plugin that way costs the frame about what it costs its owner. Pulsar's plugin gate and `plugin_api_costs` test hold both.

## 5. Implement

- Make the smallest change that puts the logic in the right place with the right design. A big change is fine when the right place needs it.
- **Delete what you replace in the same change:** old paths, dead code, stale tests, env switches, and docs that describe the old way. Keep a copied baseline exe for A/B instead of old code.
- **Fix what you find in your scope** (stale tests you touch, copies, wrong owners). Don't leave "follow-up" lists for things you could fix now. Hand off only another phase's design decision, with the reason.
- **Update the docs that describe what you changed:** the plan doc's "As built" sections, and the relevant pages of the docs repository (`Far-Beyond-Pulsar/docs`, shown on the website). Do it in the same change. A page there is its own pull request, merged with the change it describes.

## 6. Verify before you claim it works

- **Gates:**
  - `just arch` (Helio layer gate);
  - `cargo test -p one_owner` (Pulsar);
  - `cargo repo-check plugins` (Pulsar): how plugins use each other; its allow list only shrinks;
  - `cargo test --release -p installed_plugins --test plugin_api_costs` (Pulsar) when an api crate changed: a new `api` contract needs a case there or a reason;
  - the contract layout tests;
  - clippy on the crates you touched, and no new rustc warnings in first-party crates;
  - the crates' own tests;
  - in Pulsar: `scripts/submodule-pins.sh check --strict` and `just check-pulsar-native-git-deps`.
- **Rendering changes:**
  - Compare the preset pass lists before and after (Pulsar `installed_plugins`: `plugin_pass_lists`, `render_acceptance`).
  - Check real frames, not only synthetic tests. On voxel_craft, A/B against a baseline exe, plus the flicker burst for anything temporal.
  - Check every setup the change affects, not just one example. Include a large-world setup when the code depends on scale. For voxel work, that means an Earth- or Moon-scale planet (voxel_flight presets, the voxel_planet level).
  - Check that an example actually wires the system you changed before trusting its result.
- **Perf changes:** measure GPU timings with pipelined frames and an interleaved A/B, not one synced run.
- **Your machine's rules:** follow your environment's build and GPU rules (shared locks, disk limits, target dirs). They live in your agent's user-level instructions, not in this skill.
- Never chain commit/push after a filtered test pipeline. Read the results, then commit.

## 7. Report

End every piece of work, and every session or subagent brief, with:

- **Design:** what you built, where it lives, and why there (owner, layer).
- **AAA comparison:** how others solve it, why ours is at least as good, and what it scales with.
- **Deleted:** the old paths, copies and exceptions this change removed.
- **Verified:** which gates, tests, frames and A/Bs ran, with results. Name what was not verified.

When briefing another session, subagent or agent on Helio work, tell it to load this skill first, and include the report section above in what you ask it to return.

This skill follows the open Agent Skills format, so any agent can use it: Claude Code, Codex/GPT, or others. It must stay agent-neutral, with no tool names or machine paths. When the architecture changes, update this file. It is the single source; agent entry files (`AGENTS.md`, `CLAUDE.md`) only point to it.
