# Helio layered rewrite: Pulsar plugin → (components + Helio features) → passes

Status: proposal, 2026-10-31. Measured against Helio `main` (3ea02d06),
Pulsar-Native `main` (edfbcf35a) and `plugin-api-v2-phase1` (9363348e2,
not merged), SceneDB `main` (30ab68d; Helio and Pulsar pin 017252c).
Built in phases 0 to 5 (the "As built" notes below); phase 6 and the
per-kind work are `plugin-migration.md`. Section 1 is the measurement that
motivated the rewrite, not today's tree: the repository README describes
Helio as it is.

Goal: every change touches one feature and the contracts it uses, never the
whole tree. A voxel change builds and tests voxel, not the renderer, the
editor and every pass crate.

---

## 1. Where we are (measured)

### Helio

| Fact | Number |
|---|---|
| Workspace crates | 70 (54 pass crates) |
| Pass code | 177k Rust + 47k WGSL, one flat layer |
| `helio-pass-voxel-planet` | 43k Rust + 10k WGSL: a world system shipped as "a pass" |
| SceneDB components defined in Helio | 31 `#[derive(SceneStore)]` structs in 14 pass crates (gbuffer, forward-lit, deferred-light, sky, fog, water, lens, foliage, portals, decal, corona, billboard, postprocess, sprites) |
| `RenderPass` hooks | ~25 (graph, scene, lifecycle, editor, debug, jitter, ray tracing, bundles, transparent chaining) |
| `Renderer` fields | 77 (13 XR, bake, cull readback, frame timing, shader reload, templates…) |
| `build_*_graph*` functions in `helio-default-passes` | 27 (one per combination) |
| Pass crates acting as shared libraries | gbuffer (Mesh/Material/StaticObject/RenderGroup components, DrawSlots, ObjectBatchFrameData: ~20 users), shadow-matrix, sky, gi, postprocess |
| `helio` → specific passes | 13 (TsrQuality, HdrOutputMode, ShadowQuality, FoliageQuality, LightComponent…) |
| Dead crates | underwater, water-caustics, water-surface (23-line stubs); debug, depth-prepass, smaa, ssao (no users) |

Co-change since 2026-10-01: **161 of 408 voxel commits (40%) also changed
other crates**, 36 changed four or more. Most frequent companions: default
graphs (87), examples (48), helio-component (28), helio-core (24),
helio-default-passes (19), helio (19), shadow-matrix, foliage, deferred-light,
TSR, GI, fog, sky (10-14 each). That is the "everything touches everything".

### Pulsar ↔ Helio

- **Repo cycle.** `helio-component` (32k lines) lives in the Helio repo but
  declares `workspace = "../../../../.."`, i.e. Pulsar's root, and
  `include_bytes!`s Pulsar's `assets/`. It depends upward on Pulsar editor
  crates (gpui-ce, ui, ui_common, plugin_editor_api, engine_state…). It cannot
  build from a Helio clone.
- **Helio arrives as a submodule** (`crates/renderer/helio`, pinned one
  commit behind Helio main today) with every crate path-depended. Both repos
  now patch wgpu to the same fork branch (`helio/v31.0.1`).
- **engine_backend depends on 14 pass crates** and downcasts into passes:
  `TsrPass` (history reset), `VolumetricFogPass::set_active`,
  `PostProcessVolumeBlendPass::set_defaults`, `WaterSimPass::sim_texture`,
  `ChunkPass::set_appearance/diagnostics`. `voxel_backend.rs` (2.1k lines)
  names voxel-planet internals 30 times.
- **Path coupling outside Cargo.** `scene_inventory` scans
  `crates/renderer/helio/crates` on disk; a test `#[path]`s into Helio
  examples; `core_project_builder.rs` string-matches a Helio path.
- **Rebuild blast radius.** A helio-core change reaches 87 local packages,
  32 Pulsar workspace members (engine, game, every `ui_*` crate via
  `ui_common → helio-snapshot`, five plugins).
- **SceneDB identity leaks into Helio.** Because Helio defines components,
  every Helio crate must resolve to Pulsar's exact SceneDB/reflection copy
  (Pulsar's `[patch]` `//`-URL trick); helio-wasm already hit a `BufferKey`
  mismatch from a second copy.

### Plugin API v2 (#1532)

- Built on `plugin-api-v2-phase1` (7 commits, not on main): manifests,
  `requires`/`optional`, dependency-ordered loading, `Plugin`/`PluginBuilder`
  registrar as a source layer over the v1 vtable.
- Not built: `p.gpu()`, `p.render()`. No plugin registers a Helio pass or
  node today; `register_graph_node` has zero callers.
- Plugins are linked statically in practice (`builtin`); the DLL path has no
  stable ABI (Rust trait objects, rustc hash must match).
- Planned shape: **Pulsar plugin → render pass** (`p.render().pass_node(..)`),
  with `helio-pass-api` split from helio-core (#1538) and Tier A/B pass moves
  (#1541, #1544), passes moving "with their components".

### SceneDB

Already the right foundation: archetype `World`, `#[derive(SceneStore)]`
schemas, `SceneGpuStore` owns every buffer, published by `BufferKey`, with
`epoch`/`content_generation`/`FlushedRows` for change detection. Helio reads
it only through `SceneBufferProjection` (key → handle, `from_handles`).

---

## 2. Diagnosis

1. **The only unit is a pass; the real units are systems.** GI, shadows, VG,
   water, foliage, voxel are each several passes + glue in
   `helio-default-passes` + settings in `helio` + downcasts in hosts + a
   component in `helio-component`. A feature change spans four layers and
   two repos.
2. **Dependency direction is not enforced.** Passes import passes for types,
   the renderer imports features, presets import the renderer, the bridge
   imports both repos. Nothing stops feature A from knowing feature B.
3. **Components live in the renderer.** SceneDB schemas sit in pass crates
   (base ones in the gbuffer pass), so every culler, shadow and water crate
   imports `helio_pass_gbuffer`, and Helio inherits SceneDB's registry
   identity constraints. Components are SceneDB's data, authored by the
   engine; the renderer only needs the buffers they produce.
4. **Graphs are code.** 27 builders because each combination is a function.
5. **Plugin → pass is one level too low.** A plugin that adds water needs
   several passes, persistent GPU state, settings, debug views and a way to
   talk to terrain. A pass node can express none of that except the pass
   itself; the rest falls back into central crates.

---

## 3. Target architecture

A **Pulsar plugin** registers, side by side: file types, editors, **SceneDB
components**, and **Helio features**. Components produce GPU buffers in
SceneDB. Features (and the passes inside them) consume those buffers by key.
Helio never sees a component.

```
PULSAR PLUGIN  (pulsar.water, pulsar.voxel, pulsar.mesh, pulsar.character …)
  ├─ file types, importers
  ├─ editors, panels
  ├─ components ──────────────► SceneDB  (World, #[derive(SceneStore)], GPU mirror)
  │                                 │ publishes buffers by key: "water.volumes", "mesh.static_objects"
  └─ Helio features ◄───────────────┘ consume buffers by key + row ABI
        └─ passes

HELIO (no components, no SceneStore, no inventory)
  presets         .rendergraph assets + feature lists (data, no code)
  helio           Renderer facade: device, graph, views, FeatureSet (≈15 fields)
  features        sky · gi · fog · water · foliage · vg · lens · decals · portals ·
                  sprites2d · debug · voxel-render      (impl crates, never imported by peers)
  feature APIs    sky-api · water-api · voxel-api …     (buffer contracts, row ABIs, handle traits; no statics)
  spine           visibility · gbuffer · lighting · shadows · TSR/output + extension points
  feature-api     Feature trait, registrar, extension-point traits, settings, debug views
  scene-input     buffer contracts: key + row ABI + version; SceneBuffers projection;
                  materials ABI; ray proxies         (no SceneDB derive, ideally no SceneDB dep)
  graph           render graph, slim RenderPass, views, typed frame blackboard
  gpu             device ctx, FrameUploads, caches, pipelines, shaders, profiling, readback
```

World systems that are not rendering (the voxel generator, edits,
WorldQueries, residency planner, planet maps) are their own crates beside the
renderer. The voxel plugin registers the voxel component, the world system,
and the voxel-render feature.

### Rules (enforced in CI, §6)

1. Dependencies point down only.
2. Helio defines no SceneDB components. It declares **buffer contracts**
   (key, row ABI, version) and reads whatever SceneDB publishes under them.
3. A feature impl crate depends on `gpu`, `graph`, `scene-input`,
   `feature-api`, `spine` extension points, and other features' **`*-api`
   crates only**. Never on another feature's impl.
4. `*-api` and `feature-api` crates contain no `static`, `thread_local!` or
   `inventory::collect!` (same rule as #1536), so they are safe across
   statically linked copies and a future DLL.
5. Hosts never downcast to a pass. They hold a feature handle.
6. Graphs are data. Code registers nodes; it does not assemble pipelines.

### Buffer contracts: the seam between components and features

The consumer defines the format, because the shader reads it. So a
feature's `*-api` crate owns the row ABI; the plugin's component produces
rows in it.

```rust
// water-api (Helio): what the water feature reads
pub const WATER_VOLUMES: BufferContract<WaterVolumeRow> =
    BufferContract::new("water.volumes", /*version*/ 3);

#[repr(C)] #[derive(Pod, Zeroable, Clone, Copy)]
pub struct WaterVolumeRow { pub bounds_min: [f32; 4], pub bounds_max: [f32; 4], /* … */ }
// + the matching WGSL struct, generated or checked by a layout test

// pulsar.water plugin (Pulsar): the authored component, SceneDB's business
#[derive(SceneStore)]
#[gpu(layout = packed, buffer = "water.volumes")]
pub struct WaterVolumeComponent { /* fields laid out as WaterVolumeRow */ }
const _: () = water_api::WATER_VOLUMES.assert_layout::<WaterVolumeComponent>();
```

- The component can match the row directly (as above), map into it through
  SceneDB's upload mapper, or be joined into it by a derivation the plugin
  registers (what `environment_join`/`scene_join` do today with
  helio-component's `*SourceRow`s).
- At bind time the feature checks `BufferHandle.row_bytes` and the contract
  version and reports a named error instead of reading garbage.
- Helio's `scene-input` only needs `(key → wgpu::Buffer, epoch,
  content_generation, flushed rows)`. That is what `SceneBufferProjection`
  already is. If Helio owns that small type and Pulsar fills it from
  `SceneGpuStore`, **Helio stops depending on `pulsar_scenedb` at all**:
  no inventory identity, no shared-resolution `[patch]` tricks, standalone
  Helio builds and tests without Pulsar.
- Base contracts (mesh vertex/index pools, materials, static objects, render
  groups, lights, reflection captures) belong to the spine's API. Their
  components move to Pulsar (a core `pulsar.mesh`/`pulsar.lighting` plugin or
  engine core), together with helio-component's source rows.
- Helio's own examples and tests produce rows without Pulsar components: the
  test host writes contract rows by key (or registers test-only SceneStore
  structs in the example crate, which is allowed: examples are hosts).

### The units

**Pass** (graph layer): one GPU step. `RenderPass` keeps only what the graph
needs: `name`, `declare_resources`/`reads`/`writes`, `declare_pipelines`,
`prepare`, `execute`, `on_resize`. Everything else moves to `Feature`.

**Feature** (Helio): a rendering system that owns its persistent GPU state,
passes, settings and debug views, and declares the buffer contracts it
consumes.

```rust
// helio-feature-api
pub trait Feature: Send + Sync + 'static {
    fn id(&self) -> FeatureId;                       // "helio.water"
    fn requires(&self) -> &[FeatureDep] { &[] }      // other feature ids, by version
    fn register(&self, r: &mut FeatureRegistrar);    // one-time, before the pin probe
    fn instantiate(&self, ctx: &FeatureContext) -> Box<dyn FeatureInstance>;
}

pub trait FeatureInstance: Send + Sync {
    fn prepare(&mut self, frame: &FrameContext) {}           // per frame, before graph prepare
    fn is_member(&mut self, scene: &SceneContent) -> bool;   // present when its buffers have rows
    fn handle(&self) -> Option<&dyn FeatureHandle> { None }  // typed control surface for hosts
}

impl FeatureRegistrar {
    fn consumes<R: Pod>(&mut self, c: BufferContract<R>, need: Need); // Required | Optional
    fn graph_node(&mut self, d: NodeDescriptor);             // nodes for .rendergraph assets
    fn settings(&mut self, s: SettingsSchema);               // helio-settings, per feature
    fn debug_view(&mut self, v: DebugViewDescriptor);
    fn contribute<E: ExtensionPoint>(&mut self, c: E::Contribution);
    fn publish<R: FrameResource>(&mut self, key: FrameKey<R>); // e.g. voxel.surface_height
}
```

**Plugin** (Pulsar): file types + editors + components + features (+ world
systems). `p.components().class(..)` and `p.gpu()` register the SceneDB side
(#1534, #1535); `p.render().feature(WaterFeature)` registers the Helio side and
replaces `p.render().pass_node(..)`; the feature registers its own nodes. The
plugin manifest's `requires` covers both: `pulsar.water` requires
`pulsar.voxel` only if its component or editor needs voxel; its Helio feature
reads terrain through the spine's `SurfaceQuery`, not through the voxel
plugin.

### Extension points (the spine's public surface)

The spine is where features meet. Instead of water importing deferred-light
and voxel-planet, both sides talk to a spine trait:

| Extension point | Contributors today |
|---|---|
| `GBufferContributor` (draws into the G-buffer, shares depth/MV/material ABI) | voxel chunks, VG, foliage, water surface, portals, decals |
| `ShadowCaster` (draws into cascades / sun occlusion pages) | meshes, voxel, foliage, VG |
| `RayProxySource` (TLAS instances, GI/ray-query geometry) | meshes, VG proxies, voxel |
| Ray-stream `Tracer` (answers any consumer's rays: `rays::stream`, `rendering.md` r1) | meshes (the TLAS), voxel (the chunk walk) |
| `LightingContributor` (adds radiance / visibility terms) | GI, reflection captures, sky ambient |
| `ParticipatingMedia` (fog, clouds, underwater) | fog, sky/clouds, water |
| `PostEffect` (ordered post stack slots) | lens, flare, exposure, fog composite |
| `SurfaceQuery` (heights, materials, hits for other features) | voxel → water shore, foliage placement |
| `HistoryInvalidation` (TSR/denoiser reset) | anything that teleports or cuts |

Each existing downcast becomes one of these, a handle method or SceneDB data:
TSR reset → `HistoryInvalidation`; fog `set_active` / post-process defaults →
component rows the plugin writes; `ChunkPass::set_appearance/diagnostics` →
`VoxelHandle`; `WaterSimPass::sim_texture` → a debug view.

As built (phases A to p25b): none of these became a trait. They are the
frame's slots, draw phases and contracts (`helio_frame_api`: `Slot`,
`Phase` drawers, lighting inputs, media, the colour chain, `SCENE_RAYS`),
and surface queries are the reading kind's api; the README's
extension-point table maps each row.

### Frame stats and the frame budget (as built)

Two kind-agnostic frame facts every pass can use, owned by `helio-core`:

- **Named frame stats** (`helio_core::stats::FrameStats`). A stat is a name;
  the first contribution creates it and every contribution to the same name
  is summed per frame, so kinds pool shared totals (`draw_calls`,
  `vertices`, `instances`) and publish their own (`meshes.draws`,
  `foliage.blades_drawn`) with no registry change. GPU-driven passes add on
  the GPU with `atomicAdd(&stats[STAT_X], n)` into `FrameStats::buffer()`,
  their slots compiled in as pipeline-override constants
  (`FrameStats::slot_constants`, taken at build time from `BuildEnv::stats`);
  `RenderCmds` counts direct draws on the CPU, once per pass; indirect draws
  are counted by the pass that wrote their arguments, never twice. The
  counters are copied out and cleared in the frame's first submission and
  read back without waiting (`FrameStats::latest`, a frame or two behind);
  secondary graphs count into the parent's. This replaced the anonymous
  eight-slot `cull_stats_buffer`, which only the meshes wrote and which a
  host sharing its device never read back.
- **The frame budget** (`PassContext::frame_budget_ms`): how long the host
  wants a frame to take (its output's refresh), set by
  `Renderer::set_frame_budget`. Passes that stream work in (voxel generation)
  size it against this and the measured `last_frame_gpu_ms` /
  `last_frame_cpu_ms`, never an assumed 60 Hz.

### Views (as built, p25)

A frame renders its primary view and the captures features ask for
(`helio_core::view`): a capture renders into the requester's target (a
planar reflection). A pass that renders views (`RenderPass::renders_views`)
asks for them at a pass boundary; each runs a view graph the preset composes
from the frame's members (`Preset::view_nodes`), so no feature names
another's pass. Nodes marked `once_per_frame` (object batches, shadow views,
GI's probe update) are the frame's and views read their outputs; everything
else runs per view. Drawers read the view's facts from the build environment
(`helio_frame_api::view`: winding, clip) and the view's camera (clip plane).
`ViewBudget` (the host's `capture_depth`, `max_captures`) bounds depth and
count. A portal is not a view: it is a map between coordinate spaces, and
every drawer draws its content through the frame's portal chains in the
frame's own G-buffer, tagging those pixels with the chain's remap
(`lighting::VIEW_REMAPS`) so lighting and decals take them back to their
content's world. Details: plugin-migration.md, "As built, p25" and "As
built, p25b".

### The selection outline (as built)

The editor's selection outline is a draw phase, so the frame names no kind
(`helio_frame_api::selection`):

- **Selection rows.** The host publishes `object_selected` (`OBJECT_SELECTED`,
  one `u32` per object entity).
- **The phase.** `Phase::SelectionMask` has one attachment, `selection_depth`
  (Depth32Float, reversed Z, unjittered), and runs after the post-process,
  before the Display slot. `helio-pass-selection-outline` opens it (a clear).
  Each kind that can be selected draws its selected geometry into it.
- **The outline.** Drawn at Display, order 5: a 2-pixel line around the mask,
  dimmed where the scene's depth hides the selected surface.
- **The meshes' drawer.** It joins a culled draw's instance to its object
  through `helio_mesh_api::STATIC_OBJECT_OWNERS`, written by the scene join
  with the rows' structure. A selection change touches one row per object and
  no join or batch work.
- **Editor only.** Every pass of it is gated on `RenderPass::set_editor_mode`, and its
  nodes are `NodeDescriptor::editor_only` (every node of an editor-only phase,
  `Phase::editor_only`, is), so a graph shipped in a game leaves them out
  (`helio_graph_asset::without_editor_only`). So do other editor overlays: the editor
  grid, the portal openings and a host's own (Pulsar's VR overlay).

This is another engine's custom-depth outline. The difference is that the mask is
filled through a phase rather than by a per-primitive flag the renderer reads.

### Why this shape

- **Other engines** layers RHI → RenderCore (RDG) → Renderer; game-side components
  hand the renderer *scene proxies*, plugins hook in through
  `SceneViewExtension`. Its weakness is the monolithic deferred renderer
  every feature edits; that is our `helio-default-passes` today.
- **Frostbite** (FrameGraph) and **Unity SRP** (`ScriptableRendererFeature`)
  make a *feature* the plugin unit: it owns its passes and injects them at
  named points.
- **Bevy**: components in the ECS, an extract step into render-world data,
  render plugins with graph nodes. Right split of components vs rendering,
  but no layer rules, so render plugins import each other's internals.

Ours takes the other engines/Bevy split (components are the engine's, the renderer
consumes derived data) with the Frostbite/SRP unit (features own passes),
and drops the extract step: SceneDB already mirrors rows to the GPU, so the
contract is a buffer key and a row ABI. Cost scales with the number of
features, not feature *pairs*, because features meet only at spine
extension points and `*-api` crates, and a renderer that has no components
can't be dragged into gameplay or editor changes.

---

## 4. Repositories

Splitting repos before the contracts exist turns every change into a
multi-repo PR with pin bumps. Split along contracts, after they are stable.

| Repo | Contents | Depends on |
|---|---|---|
| **SceneDB** | as today | wgpu |
| **Helio** | gpu, graph, scene-input, feature-api, spine, helio facade, core features (sky, post, TSR, fog, GI, decals, portals, sprites, debug) + their `*-api` crates, presets, test host. No components. | wgpu fork (SceneDB only if `scene-input` keeps its types) |
| **Helio-Voxel** | voxel-api, voxel-world, voxel-render feature, voxel test suite | Helio API crates |
| **Helio-VG** (later) | vg-format/build/stream + VG feature | Helio API crates |
| **Pulsar-Native** | engine, editor, plugins. **All components** (helio-component's 23 classes and source rows, plus the 31 schemas now in Helio pass crates) live here, split per plugin (#1543) | Helio, Helio-Voxel by git rev/tag, SceneDB |

Mechanics:
- Until phase 6, Pulsar keeps Helio as a submodule, with every Helio crate
  reached through `[workspace.dependencies]` (no crate-level relative paths).
  The submodule gives each session worktree its own Helio checkout, which
  parallel sessions need; a git dependency would make them share one local
  `[patch]` target (Pulsar's `.cargo/config.toml` is tracked, so a per-clone
  patch file has no clean home). Drift is handled by the branch rules: a
  phase lands with Pulsar's pin on the merged Helio `main`.
- At phase 6, with versioned `*-api` crates, Pulsar takes Helio and the split
  repos as **git dependencies on tags**, and co-development uses a `[patch]`
  passed with `cargo --config <file>`.
- One wgpu fork branch, declared once (already unified on main); CI checks
  the two manifests match.
- No crate reaches into another repo by relative path, `#[path]`,
  `include_bytes!` or a directory scan. Engine primitives are Pulsar assets.
- Version the `*-api` crates. A change to an impl crate is a patch release
  nobody downstream rebuilds against; a change to an API crate (a row ABI,
  a handle trait) is the only thing that forces a coordinated bump.

---

## 5. Migration (strangler; every step green, deletes as it goes)

Each phase keeps voxel_craft, voxel_flight and the Pulsar editor rendering
identically (bursts and frames checked before commit).

### Branches

The old landing branches (`voxel-game-example`, `voxel-quick-setup`) are
merged and retired. The rewrite runs on new branches, one per phase:

| Phase | Branch (same name in every repo it touches) | Repos |
|---|---|---|
| 0 | `rewrite/p0-guard-rails` | Helio, Pulsar-Native |
| 1 | `rewrite/p1-buffer-contracts` | Helio, Pulsar-Native (SceneDB only if the projection type changes) |
| 2 | `rewrite/p2-feature-api` | Helio, Pulsar-Native |
| 3 | `rewrite/p3-spine` | Helio, Pulsar-Native (lands with plugin-api-v2's render section) |
| 4 | `rewrite/p4-voxel` | Helio, Pulsar-Native |
| 5 | `rewrite/p5-<feature>` (one per feature group: `p5-vg`, `p5-water`, `p5-sky`…) | Helio, Pulsar-Native |
| 6 | `rewrite/p6-repo-split` | new Helio-Voxel / Helio-VG repos, Helio, Pulsar-Native |

Rules:
- Phases are **stacked**: phase N+1 is cut from phase N's branch, and its PR
  targets phase N's branch, so work continues while phase N waits for
  review. Phase 5 groups stack on phase 4 side by side.
- PRs merge bottom-up. When phase N merges into `main`, phase N+1's PR is
  retargeted to `main` (GitHub does it when N's branch is deleted) and phase
  N+1 merges `main` in, so the next phase always sits on what landed.
- One PR per repo per phase. Session work for a phase goes onto that
  phase's branch, not into side PRs.
- While a phase is open, Pulsar's branch points its Helio submodule at the
  Helio phase branch. When landing: Helio's PR merges first, then Pulsar's
  branch moves its Helio pin to the merged Helio `main` and merges.
- A phase lands only when its "done when" holds, the layer check's
  allow-list shrank, and the preset frames/bursts match.
- `plugin-api-v2-phase1` is merged into Pulsar `main` before
  `rewrite/p3-spine` is cut, so `p.render().feature(..)` builds on it.

### Phase 0: hygiene and guard rails (small, do first)
- Layer manifest `architecture/layers.toml`: every crate → layer (features
  also → group). `scripts/architecture/check_layers.py` (`just arch`, CI)
  fails on new violations; today's 19 are in
  `architecture/layer-violations.txt`, which may only shrink. A budget on
  `#[derive(SceneStore)]` in Helio (31) may only go down. Since p18 the same
  script fails when a crate outside the test host names an object kind
  (`[kinds]` in the manifest; what remains is in
  `architecture/kind-names.txt`, with its reason, and may only shrink; see
  plugin-migration.md, "As built, p18").
- Delete the dead crates (3 stubs, 4 unused passes).
- Move `helio-component` into Pulsar-Native (`crates/core/helio_component`);
  drop the 5-level workspace path and the 5-level asset paths.
- Every Pulsar → Helio dependency goes through `[workspace.dependencies]`
  (engine_backend's VG/inspector paths, ui_common's helio-snapshot path).
- `scripts/architecture/co_change.py` (`just co-change`, CI on PRs).
- Deferred: the submodule stays until phase 6 (§4). Pulsar's remaining
  reads of Helio files (scene_inventory's pass/buffer scan, the
  voxel_example_levels test `#[path]` into voxel_flight's worlds,
  core_project_builder's path test) go with the phases that replace what they
  check: the scan's buffer facts become Helio buffer contracts (phase 1), the
  voxel presets become a voxel-api export (phase 4).

### Phase 1: buffer contracts; components leave Helio
What Helio's 31 `SceneStore` structs are today (measured 2026-11-01):
- Helio's runtime code (passes, joins) uses them only as **row layouts**:
  struct values and buffer keys. Component behaviour (World inserts,
  `register_gpu_columns*`, var-len handles) sits in examples, tests, the wasm
  runner, `helio::bake_scene_from_world` (only Helio examples call it) and
  one runtime site, HLFS's `ray_tracing.rs`, which re-reads mesh pools from
  the World.
- Pulsar uses them as row values too: authoring components build them
  (`to_row()`), pack them into its own `*SourceRow` components, and Helio's
  joins write the pass buffers. Pulsar inserts a few directly
  (`SubLevelActorComponent`, portal rows).

So:
1. **Rows and contracts in Helio.** Each struct becomes a plain
   `#[repr(C)] Pod` row named `*Row` (`AtmosphereComponent` →
   `AtmosphereRow`), with no `SceneStore`/`#[gpu]`, plus
   `pub const ATMOSPHERES: BufferContract<AtmosphereRow>` in its crate.
   `BufferContract<R>` (helio-core `scene_input`, moving with it in phase 2)
   is the key and the row size; `resolve()` checks a buffer's `row_bytes`
   against the row and names the contract on mismatch. Var-len data (mesh
   vertices/indices, portal chains) gets `PoolContract<T>`. Rows keep a
   one-line `unsafe impl pulsar_scenedb::Pod` so a component can embed them.
2. **Components where the data is produced.**
   - Pulsar: newtype components over the rows it inserts directly, in
     `helio_component` (`#[repr(transparent)]`, `Deref` to the row, layout
     equal by construction).
   - Helio's standalone hosts (examples, demos, wasm, snapshot, tests): a
     host-layer crate `helio-components` with the same newtypes, plus the
     mesh/portal-chain components and `bake_scene_from_world`. Nothing below
     the host layer may depend on it (the layer gate enforces this).
3. **Runtime code reads contracts only.** HLFS ray tracing builds from the
   static-object rows' own index/vertex ranges instead of re-reading mesh
   components from the World.
4. Unused rows are deleted (`FogComponent`, and any other with no reader).

Done when `scene_store_derives` is 0, no Helio crate below the host layer
depends on `pulsar_scenedb_derive`, and voxel_craft/voxel_flight frames
match. Stretch (may slip to phase 2): Helio owns the projection type and
drops `pulsar_scenedb` below the host layer.

As built (2026-11-02):
- 27 rows + contracts (`ATMOSPHERES`, `SCENE_LIGHTS`, `MATERIALS`, …), mesh
  pools `MESH_VERTICES`/`MESH_INDICES`, `PortalChain` + its pool keys.
  `SectionedObjectComponent` and `FogComponent` deleted (no reader).
  `SubLevelActorRow` is not a contract (no pass reads it): it is the portal
  resolver's CPU input, and hosts store it as a plain component.
- `helio-components` (host layer): one component per contract, the contract
  row's exact fields; `same_layout!` asserts size, alignment, every field
  offset and the key at compile time, and adds `From` both ways, `Deref` to
  the row, the row's `From` conversions and its builders returning the
  component. Also `bake_scene_from_world`, `publish_portal_projection`,
  `upload_scene_materials`, and the HLFS/GI ray-tracing adapter
  (`ray_tracing`, `ray_proxies`), which read host components.
- Pitfall: SceneDB accepts any `Send + Sync` value as a component, so
  inserting a bare row compiles and is never mirrored. Use
  `WorldRows::insert_row`; builders on components return components for the
  same reason. Three examples inserted meadow rows bare, caught by audit.
- Deleted: the hand-written removal tombstones (fog, lens, post-process).
  `#[derive(SceneStore)]` already zeroes a component's row on removal; the
  duplicates cost frame time.
- Verified: every Helio target builds, layer gate clean (0 derives),
  touched crates' tests pass except failures identical on the phase-0
  baseline (8 fog device-limit, clouds cost, foliage on voxels, voxel graph
  settle), voxel_craft A/B frames and run time match the baseline.

### Phase 2: `helio-feature-api` (reordered, 2026-11-02)
The core split (old phase 2) is deferred: it would re-path 1,929
`helio_core::` uses in 276 files, and its payoff (a statics-free crate a
DLL plugin links) only matters once plugins stop being linked statically.
The coupling we feel lives one level up, in how features get into the
graph, so the feature API comes first.

As built:
- `helio-feature-api` (new layer `feature_api`, depends on helio-core only):
  the node types moved from helio-graph-asset (`NodeDescriptor`,
  `NodeRegistry`, pins, params) and `Feature` / `FeatureRegistrar` /
  `FeatureSet`. A feature registers node types and the buffer contracts its
  passes read (`consumes`).
- `BuildEnv` knows no renderer: frame facts (`FrameDesc`: sizes, surface
  format, XR) plus typed **settings** the graph's builder supplies
  (`insert_setting` / `require::<T>()`). The renderer's config, debug-draw
  state and scene handle are settings now (`helio_graph_asset::build_env`);
  a feature reads its own settings type.
- helio-default-passes registers through `default_features()`: one feature
  per stage (scene prep, geometry, lighting, overlays, post, output, host
  inputs, perf markers). `graphs::registry_for(&FeatureSet)` is what an
  engine extends; `base_registry()` is the default set.
- Still to do in later phases: per-feature settings replacing
  `RendererConfig` fields, extension points, feature handles replacing
  `find_pass` downcasts, node registration moving into each feature's crate
  (voxel first, phase 4).

### Phase 3: spine, extension points, thin renderer (#1539 reshaped)
- Feature trait, registrar, extension-point traits, settings per feature
  (helio-settings stays the schema source).
- Spine = today's core deferred set (gbuffer, deferred-light, forward-lit,
  object-batch, light-cull, shadow*, hiz, occlusion-cull, TSR, postprocess
  output) behind extension points.
- `Renderer` keeps device, graph, views, FeatureSet. XR becomes views; bake,
  cull-stats readback and timing become features or graph services.
- Presets become `.rendergraph` assets + feature lists. Delete the 27
  `build_*_graph*` functions and `pipelines.rs` builders (#1539).
- Pulsar: `p.render().feature(..)`; render_bps lists nodes from the registry
  *after* features registered (drop its `OnceLock` snapshot).

As built (2026-11-02): the renderer depends on no feature crate (layer
violations 19 → 9; the 9 left are feature/spine edges for the API crates).
- `FeatureSettings` (feature API): one value per feature's settings type;
  `RendererConfig::features` carries it (the config is `Clone`, no longer
  `Copy`) and `build_env` hands it to nodes. Foliage's five config fields
  are `helio_pass_foliage_place::FoliageSettings` (host settings mapping
  included); VG's runtime id is `helio_vg_stream::VgSettings`
  (`helio_default_passes::with_virtual_geometry`). Engines build their
  config with `helio_default_passes::config_with_host_settings`.
- `Renderer::install_persistent_pass`: a pass the host keeps in every graph
  (made fresh after each rebuild). Baking is a host operation
  (`helio_components::bake`) that installs its inject pass that way; the
  renderer lost `helio-bake` and its `bake` feature.
- Portal host API (`set_projection_frame`, debug texts and geometry) moved
  to `helio_default_passes::portals`; billboard, sky, portal re-exports and
  the unused corona/fog dependencies left the renderer.
- Not done here (next phases): extension points and the sky/GI `*-api`
  crates for the remaining spine/feature edges, presets as assets replacing
  the `build_*_graph` functions, XR as views.


### Phase 4: voxel pilot (the pain we feel)
- Split `helio-pass-voxel-planet` into `voxel-api` (handle trait, buffer
  contracts, published keys like `voxel.surface`), `voxel-world`
  (generator, edits, edit store, WorldQueries, residency, planet maps,
  streams, flora/features data) and `voxel-render` (chunk passes, drawn,
  sun pages; contributes GBuffer/Shadow/RayProxy/SurfaceQuery).
- Water, foliage, sky, GI read voxel through `SurfaceQuery` / published
  keys, never voxel-planet internals.
- The `pulsar.voxel` plugin owns the voxel components (today in
  helio-component), `voxel_backend.rs` and `scene/voxel_*` (#1544), and
  registers voxel-world + voxel-render.
- Test host (§6) with a voxel suite that needs only spine + voxel.
- **Exit metric: voxel commits touching anything outside voxel crates and
  their API < 10%** (from 36% in October by `just co-change --since
  2026-10-01 --unit voxel`, hosts excluded; 40% with examples). If not met, the extension points are wrong;
  fix them before converting more features.

As built (2026-11-02): layer violations 9 → 0.
- Feature contracts are `crates/api/*` crates (layer `api`: keys, row
  ABIs, WGSL snippets, stand-ins; no state): `helio-sky-api` (atmosphere
  frame and sky table, cloud shadow, sun/directional visibility),
  `helio-gi-api` (probe clipmap, rays/hits/irradiance keys, `gi_common` /
  `gi_sample`; since r1 the probes and irradiance only: GI's rays are the
  frame's ray streams, `rendering.md`), `helio-foliage-api` (the old `contract` module: GPU records,
  packing, placement reference, ground protocol, SceneDB rows, shared WGSL;
  still no wgpu). Deferred lighting, HLFS, fog, water and voxel read these,
  never `helio-pass-sky` / `-gi` / `-foliage-place`. The pass crates
  re-export their api, so existing paths keep working.
- Water names no terrain: `WaterShoreMap::from_terrain` bakes from a closure
  of heights, and the voxel terrain answers with `ground_height`.
- Voxel split into `helio-voxel-world` (grid, terrain, edits, queries,
  maps, features and their WGSL mirrors; no GPU) and
  `helio-pass-voxel-planet` (chunk passes, residency, sun pages, meadow),
  which re-exports the world so a host names one crate. The `engine`
  cargo feature is gone (the world crate is the GPU-free build).
  `helio-voxel-data` (the scene's journal and shared names) is voxel's
  public face to hosts; no separate `voxel-api` crate yet, because no other
  feature reads voxel: voxel implements the others' APIs (GI tracer,
  since r1 a ray-stream tracer; foliage ground, water's provider), it does
  not publish one.
- The voxel scene-material reader moved into the voxel crate
  (`chunks::scene`; since 2026-12-23 each volume brings its own faces,
  `VolumeFrame::textures`).
- `voxel_flight` and `water_world` moved to `crates/examples` (hosts):
  `cargo run -p examples --release --bin voxel_flight`. They were 36 of the
  106 preset partners in the October co-change.
- Not done: the GI tracer and foliage-ground wiring stay in the preset's
  code builders (composing features is the preset's job); a voxel node for
  node graphs waits for presets-as-assets (phase 3 leftover), since nothing
  builds voxel from a node graph today. The `pulsar.voxel` plugin crate
  (voxel components, `voxel_backend.rs`, `scene/voxel_*`) is phase 5's
  first Pulsar step. Measure the exit metric from this phase on:
  `co_change.py --since <p4 merge> --unit voxel`.

### Phase 5: remaining features (#1541, #1544 reshaped)
- Group Tier A/B passes into features: VG (5 crates), GI, sky+clouds, fog,
  water, foliage (place+gbuffer), lens+flare, portals, decals, sprites2d,
  debug/perf overlays, SSR/planar reflections, FXAA/SMAA/HLFS post variants.
- Each conversion: Helio feature + api crate, and in Pulsar the plugin that
  registers its components and the feature, in one change per repo, deleting
  the central registration.
- `helio-default-passes` disappears.

As built, step 1 (2026-11-02): features place their own nodes.
- Feature API: `Slot` (extension points of preset graphs: `Geometry`,
  after the spine's G-buffer; `LightingInputs`, before deferred lighting)
  with `NodeDescriptor::in_slot(slot, order)`, and **finishers**
  (`FeatureRegistrar::finish`): steps run once every node is built, where
  features that meet are joined.
- The deferred preset is passes by name plus slots; `deferred_graph_asset`
  expands each slot to what the registry holds there.
- `GiFeature` (helio-pass-gi): the probes' update at `Geometry`, its rays
  traced through the frame's ray streams (`rendering.md`, r1: GI, each
  kind's tracer passes, GILight, the tracers again, GIIntegrate), the
  resolve at `LightingInputs`; `GiSettings` (probe spacing) replaces
  `RendererConfig::gi_probe_spacing`. (Built here as update and mesh rays
  at `Geometry` with `GiSettings::terrain_traced`; both went in r1.)
- `SkyFeature` (helio-pass-sky): the atmosphere tables, and the clouds'
  trace at `LightingInputs`, which the node graph lacked.
- `VoxelFeature` (helio-pass-voxel-planet): the chunk terrain at `Geometry`
  from a host's `VoxelTerrain` setting (its pass makers). It offers its
  ground through `helio_foliage_api::OfferedGrounds`, and a foliage
  finisher grows placement on it. The meshes offer one too (the
  `mesh_ground` node of `helio-pass-mesh-rays`: meshes marked
  `foliage_ground`, answered by ray query against their rows alone);
  placement grows on the first offered ground that is present. `helio_default_passes::with_voxel_terrain`
  set the terrain and GI's `terrain_traced` together (gone: step 5, then
  r1, where the terrain is a tracer of the frame's ray streams).
- `graph_parity` compares the whole pass list now (GI and clouds were
  filtered out), and with voxel terrain: same passes and declarations as
  the legacy factory, foliage on the terrain's ground.
- Next: hosts build from node graphs (voxel_craft, voxel_flight, Pulsar's
  scene renderer through `with_voxel_terrain`); forward, HLFS, FXAA and
  simple presets as graphs; then the `build_*_graph*` functions and
  `VoxelPassFactory` go.

As built, step 2 (2026-11-02): every shipped pipeline is a node graph.
- `helio_default_passes::presets::Preset` (`Deferred`, `DeferredFxaa`,
  `Hlfs`, `HlfsFxaa`, `Forward`, `Simple`) makes its graph asset from the
  renderer config on each build (resize and shader reload included): the
  config picks TSR or FXAA, SSR, planar reflections, portals, foliage and
  the TSR node's params. Slots gained `Lighting` (after the lit colour) and
  `Output` (after the final image).
- `GraphAssetPipeline::made` builds such an asset (no fallback: a preset
  that does not build is a bug and panics with its diagnostics); fixed
  assets keep their fallback, now `presets::deferred`. The compiler keeps
  graphs single-layer under XR, as the code builders did.
- New nodes: `hlfs`, `ssr_composite`, `virtual_geometry` (carries the
  geometry phase's perf marker), `simple_cube`; `transparent` and `tsr`
  gained the HLFS reactive-mask params. The scene-linear format is a
  setting (`SceneColorFormat`, default `FOGGED_HDR_FORMAT`); a lighting model
  sets its preferred format in its preparer.
- Host WGSL is a setting: `helio_pass_postprocess::UserEffects`,
  `helio_pass_lens::LensUser`.
- Every host moved: ~70 examples to `presets::*`, voxel_craft,
  voxel_flight, water_world and the voxel tests to `with_voxel_terrain` +
  `Preset::Deferred`, Pulsar's scene renderer puts its voxel backends'
  `VoxelTerrain` in the config, so terrain joins whichever pipeline a level
  runs (HLFS and FXAA presets included; Forward has no G-buffer).
- Deleted: the 27 `build_*_graph*` functions, `GraphPassFactory`,
  `VoxelPassFactory` and their helpers (lib.rs 2319 → ~260 lines).
- Checked before deleting: every preset against its builder for default,
  TSR, voxel+TSR, reflections, and portals/foliage-off configs: pass lists,
  reads, writes and write formats. Deferred and Forward and Simple were
  identical. Intended differences: HLFS clears `pre_aa` in its lighting
  format (the builder cleared it in the display format, then HLFS wrote
  another), and the clouds' trace now runs before HLFS lighting (its
  slot); `DeferredFxaa` now runs FXAA and draws transparency (the builder
  had neither unless TSR was on). `DeclaredResource` records write formats
  so tests see format differences.
- `graph_parity` now tests the presets: the template builds the deferred
  preset's graph, presets follow the config, HLFS keeps one format, voxel
  terrain joins every G-buffer preset.

As built, steps 3 and 4 (2026-11-02): every pass node lives with its pass;
`helio-default-passes` is gone.
- `helio-spine` (layer spine) is the spine as a feature: scene prep,
  shadows, culling, light binning, G-buffer, forward and deferred lighting,
  transparency, TSR, the tone map, the host-input nodes and the background
  pass. Its nodes read `SpineSettings` (shadow budget and quality,
  background colour, debug mode, environment reflections), never
  `RendererConfig`.
- Every feature crate has a `feature.rs` registering its nodes: decals,
  SSR (+ composite), planar reflections, HLFS, foliage (both nodes and the
  ground finisher), VG (new crate `helio-pass-vg`: the chain's glue moved
  out of the presets), portal cull, portal draws, billboards, corona, water,
  volumetric fog, FXAA, lens, flare, sprites, buffer view, perf overlay
  (with the phase markers), simple cube; the sky adds its composite.
- Feature API: preparers (`FeatureRegistrar::prepare`, run before any node
  builds), `SceneColorFormat` + `BuildEnv::scene_format`, the `pass_node`
  and `missing` helpers.
- `helio-presets` (layer preset) is what remains of the presets: `Preset`,
  `features::default_features` (the feature list), the renderer's own
  nodes (debug draw) and the config bridge (a preparer mapping
  `RendererConfig` into `SpineSettings` and the perf overlay's mode),
  `graphs`, `pipelines`, the swap policy, `with_voxel_terrain`,
  `with_virtual_geometry`, `config_with_host_settings`, `water_shore`.
- `helio-scene-derivations` (layer preset) holds the scene derivations:
  scene join, hierarchy resolve, environment join, portal projection,
  texture means, and their shaders. The environment join still knows many
  features' rows; splitting it per feature is a follow-up.
- Every preset's pass list for five configs is identical before and after
  both steps (but for the background pass's type path). Hosts and Pulsar
  name `helio_presets` / `helio_scene_derivations`.

**Rule (user, 2026-11-02): components are the API, plugins own object
kinds.**
- Every object kind is a plugin that owns its SceneDB component (data and
  methods), the Helio feature that renders it (its passes), its file format
  and its editor UI.
- Component methods are the only way to act on a component. They are
  exposed to scripting, and the editor goes through the same methods as
  scripts: no editor-only side channels.
- The feature's passes consume only the rows and payloads the component
  publishes.
- No object-specific knowledge in Helio, the presets, `engine_backend`'s
  renderer or other surrounding crates; no bespoke registries, traits,
  mailboxes or renderer methods for one kind of object.
- This holds for every kind, not just voxel. Meshes and virtual geometry
  become a meshes plugin (mesh component + mesh/VG passes); Helio knows
  no mesh or VG and has no API for them. Same for water, foliage, decals,
  lights, sky, portals, sprites.
- What stays in Helio is what no object kind owns: the graph, the
  feature API, scene-input contracts, the renderer facade, and the spine's
  frame structure (G-buffer, lighting, post) with its extension points.

As built, step 5 (2026-11-02): the presets name no feature pair.
- Features declare what they need of the others in their own preparers:
  the voxel feature, while it had terrain, inserted
  `helio_pass_tsr::StochasticSamples` (TSR read a mask of the sun samples
  the terrain rotated over pixels; deleted once the direct pass sampled and
  denoised the sun, since nothing wrote the mask any more) and
  `helio_gi_api::TerrainTracer` (GI updated without a TLAS),
  which r1 deleted: the terrain registers a ray-stream tracer, and GI
  builds wherever `stream::traced` > 0 (`rendering.md`). `GiSettings::terrain_traced`,
  `with_voxel_terrain` and the presets' voxel check are gone; a host adds a
  feature setting with the generic `RendererConfig::with_feature`.
- Water has no terrain interface: a host bakes with
  `WaterShoreMap::from_terrain` and a closure of heights
  (`helio_pass_voxel_planet::ground_height` for the voxel terrain).
  `helio_presets::water_shore` is gone.

Next, step 6: voxel through its component (replaces the earlier
"`pulsar.voxel` plugin crate" item, which would have moved today's bespoke
renderer API into a plugin unchanged). Today, per a survey of Pulsar:
two CPU worlds per terrain (the component's `WORLDS` cache and the render
backend's `CachedPlanet`); sculpting writes the journal from the renderer
(`apply_voxel_brush_commit`), bypassing the component's `append_edits`, so
no block events fire and the component's world goes stale; ground, lift,
clip-range, pick and kept-chunk queries go through `VoxelRenderBackend`,
`HelioRenderer` mailboxes and Arc channels; Helio's pass gets its world
from host-made `VoxelTerrain` closures. Target and order:
1. **Edits through the component.** A brush is a component method
   (`VoxelTerrainComponent::apply_brush`, through `append_edits`): events
   fire, the component's world stays current. The renderer only finds the
   hit.
2. **One world per terrain, owned by the component's runtime.** The
   component builds and caches its `Arc<Planet>` (async, as the backend
   does now, kept chunks included); the backend's copy and `WORLDS` go.
3. **Queries are component methods.** Ground (up, altitude), lift out of
   ground, clip range, focus, CPU ray hits: `VoxelTerrainComponent`
   methods over its world. `VoxelGround`, `voxel_ground`,
   `voxel_altitude`, `lift_out_of_ground` leave the renderer; the game's
   free camera calls the component.
4. **Rendering reads what the component publishes.** The component
   publishes a volume row (entity, transform, voxel size, revision,
   appearance, smoothing) and its world as a SceneDB asset payload keyed by
   the entity; the voxel feature's pass reads rows and payloads from
   SceneDB. `VoxelTerrain`/`ChunkPassMaker`, `SharedPlanetFrame`,
   `VoxelRenderBackend`, `VoxelBackendRegistry` and the `find_pass_mut`
   appearance calls go.
5. **GPU answers come back as rows.** Drawn-surface picks and kept-chunk
   exports are published by the pass into SceneDB rows the component reads
   (`VoxelTerrainComponent::kept_chunks`, a pick method); the
   `VoxelChunkSaves` condvar mailbox and `SharedPicks` go.
6. The `pulsar.voxel` plugin (still required; steps 1-5 only make its
   boundary right): it owns the voxel components and their runtime, the
   voxel feature and its passes (`helio-pass-voxel-planet`,
   `helio-voxel-world`, `helio-voxel-data` move with it), the voxel file
   formats (journal, kept chunks, presets) and the editor's sculpt tool and
   terrain panel, which act only through component methods. It registers
   the components and `VoxelFeature`; Helio, `helio_component` and
   `engine_backend` keep no voxel code.

As built, steps 6.2 to 6.5 (2026-11-02): the voxel terrain reaches the
renderer, the cameras and the editor only through its component.
- **One world per terrain** (Pulsar `voxel_runtime`): each enabled terrain
  instance has a `VoxelTerrainRuntime`, a SceneDB component beside it that
  is never saved (a copy of the scene, play in editor, builds its own). Its
  world builds on the runtime's own worker thread: a journal that only grew
  extends a copy of the world shown (each new edit's yield counted, so block
  events fire for every edit, the editor's strokes included, from the
  build), an undo undoes in a copy, anything else rebuilds with the save's
  kept chunks. Readers see the last world built; a description that does
  not build keeps it and says why. The backend's world, its `WorldBuilder`
  and the process-global `WORLDS` cache are gone.
- **Scene subsystems are SceneDB's**: `VoxelWorlds` is a SceneDB
  `Subsystem` (it keeps journals on their ground, skies on their terrain,
  drives the runtimes and stamps sculpt samples). Plugins register scene
  subsystems (`pulsar_world_registry::SceneSubsystemRegistration`); hosts
  install them into every scene they step (`install_scene_subsystems`) and
  `SceneDb::step` runs them. `VoxelWorldSync` left engine_backend.
- **Edits**: `append_edits` checks edits against the grid (no world needed),
  appends them and shows them to the brick queries at once; the runtime's
  build applies them. `record_strokes` is gone: the sculpt tool, scripts and
  gameplay make the same call. Queries read the world shown (a terrain just
  added answers once its first world lands; `is_world_ready`).
- **Queries are component methods**: `ground_altitude`, `ground_up_x/_y/_z`,
  `ground_lift`, `clip_near`, `clip_far` (world methods, script-callable).
  A camera asks `eye_altitude`: near enough for its distance, and never
  waiting for ground to be made.
  Hosts know no terrain: `engine_backend::camera_ground::GroundQueries`
  calls these methods by name on any component that has them, the way
  scripts call them (`pulsar_world_registry::components_with_method`); the
  editor camera, the game's free camera and the clip planes use it.
  `VoxelGround`, `voxel_ground`, `voxel_altitude`, `lift_out_of_ground` and
  the backend's camera hooks are gone.
- **Rendering reads what the component publishes**: Helio's scene input
  gained CPU payloads, `PayloadContract<T>` (key and type; the CPU half of a
  buffer contract) and `ScenePayloads`, read by passes from
  `ctx.scene_buffers.payload(..)` and handed over by hosts
  (`Renderer::set_scene_payloads`). Plugins register publishers
  (`pulsar_world_registry::ScenePayloadRegistration`: key, a function of the
  scene, problems to show, whether the content wants temporal resolve, and
  whether it is still settling); engine_backend forwards them by key. The
  voxel runtime publishes `VOXEL_FRAME` (`PlanetFrame`: its volumes with
  their world, kept chunks, appearance, smoothing and requests, and the
  scene's sun). `ChunkPass::new(ResidencyConfig)` reads it; the feature is
  enabled by the feature setting `VoxelSettings`. Deleted: `VoxelTerrain`,
  `ChunkPassMaker`, `SharedPlanetFrame`, `VoxelRenderBackend`,
  `VoxelBackendRegistry`, `PlanetVoxelBackend`, `voxel_frame.rs` and the
  `find_pass_mut` appearance calls (a look change keeps the pass asking for
  frames until temporal history settles). Two generic pass hooks replace
  the hosts' downcasts: `RenderPass::needs_frame` and
  `RenderPass::diagnostics` (`Renderer::needs_frame`/`diagnostics`).
- **GPU answers come back to the component**: a volume's requests are
  data in its payload (`VolumeRequests`: picks as world-space rays from a
  camera's eye, a save's keep request id) and the pass answers into the
  runtime's inbox (`VolumeAnswers`). A pick is answered by the pass whose
  camera is at the ray's origin (it projects the ray to its pixel), so split
  viewports never answer each other's picks. Saves ask the terrain's runtime
  (`TerrainWorld::kept_chunks`) off the render thread. Deleted:
  `SharedPicks`, `Picks`, `KeptExport`, `SharedKeptExport`,
  `VoxelChunkSaves`, the mailbox field, and the renderer's
  `VoxelBrushRequest`/`VoxelBrushTool`/`VoxelBrushCommit`/brush handling.
- **Sculpting is a component method**: `voxel_sculpt::sculpt` (script:
  `sculpt_stroke`) takes a stroke sample (ray, brush, start); near the last
  stamp it stamps at once over the brick queries, else it asks the drawn
  world for a pick and the scene step stamps when it is answered (or walks
  the exact terrain after 150 ms). The editor's sculpt tool hands the
  renderer a generic `ToolRay` (a closure the render thread calls with the
  frame camera's pointer ray and the scene), which calls `sculpt`.

As built, step 6.6 (2026-11-02): voxel is the `pulsar.voxel` plugin; Helio,
its presets, `helio_component` and `engine_backend` keep no voxel code, and
the Helio repo keeps no voxel crate.
- **The plugin's crates** are Pulsar's `plugins/vendor/voxel/`, one per role
  (plugin-migration.md section 3):
  - `api` (`helio-voxel-data`): the contracts the others share: the edit
    journal, brushes, kept chunks, shared names.
  - `world` (`helio-voxel-world`): the GPU-free world system (grid,
    generators, edits, queries, planet maps, features) and its WGSL mirror.
  - `feature` (`helio-pass-voxel-planet`): the Helio feature
    (`VoxelFeature`: chunk passes, residency, sun pages, drawers, ray-stream tracer,
    foliage ground, water terrain), its shaders and GPU tests
    (`tests/presets.rs` is graph_parity's voxel case; `tests/wgsl.rs`
    validates its shaders).
  - `component` (`voxel_component`): the components and their methods,
    runtime, sync, sculpting, world queries, ready-made worlds, the
    registrations below, the voxel tests and the editor harness.
  - `editor` (`voxel_plugin`): the plugin's metadata and the generator and
    layer-stack inspector editors.
  - `examples` (`helio-voxel-examples`): voxel_craft, voxel_flight and
    water_world, with the scene helpers voxel_craft used in `common.rs`.
  They build in Pulsar's workspace and reach Helio through its workspace
  dependencies into the Helio submodule. Why there: the plugin owns its
  kind's code (plugin-migration.md), so the world, the feature and their
  hosts live with the component, not in a Helio-Voxel folder or repo; GPU
  tests and hosts that need no editor are crates of the plugin like any
  other. Helio's crates cannot depend on them (they are outside Helio's
  workspace).
- **Engines add features**: `default_features` has no voxel;
  `Preset::with_features(&FeatureSet)` / `with_registry(Arc<NodeRegistry>)`
  make a `PresetGraph` and `graphs::registry_with(extra)` the node registry
  (`FeatureSet::extended`). Since p23 Helio registers no pipeline: the
  engine's shipped pipelines are Pulsar's `pulsar.default_pipelines` plugin's
  `.rendergraph` files, made with `graphs::graph_asset` over that registry. The voxel settings
  group is `helio_pass_voxel_planet::settings::VOXELS`;
  `helio_settings::GROUPS` is the renderer's alone.
- **Layer gate**: Helio's workspace has no voxel crate, so the gate has no
  voxel entry and no sealed groups (a kind's crates leave the repository
  instead).
- **Pulsar** (`plugins/vendor/voxel/component` and `plugins/vendor/voxel/editor`, id
  `pulsar.voxel`): the components, runtime, sync, sculpting, world queries,
  generator and stack editors, and ready-made worlds (`presets`) moved in
  from `helio_component` and `engine_backend`; the sky and haze a
  world's air derives are the plugin's (`sync::sky_for_air`,
  `haze_for_air`). Generic seams it registers with: `engine_backend`'s
  `RenderFeatureRegistration` (features + config; the scene renderer, the
  pipeline registry and the render-graph node registry build over them),
  `pulsar_settings`' `SettingsGroupRegistration` (project settings and the
  graph-settings cache cover every registered group),
  `helio_component::GroundMaterialNames` (foliage's `grows_on` is a
  `GroundMaterialList`; the plugin names the terrain's materials). The
  editor (`ui_core`) links `voxel_plugin`; the game (`pulsar_game`) and
  `scene_inventory` link `voxel_component`.
- Not moved: the sculpt tool and terrain panel stay in `ui_level_editor`
  and act through the plugin's methods; moving them needs generic tool
  state, undo entries and commands in the level editor first.

Later steps apply the same pattern to every other kind (meshes + VG,
water, foliage, decals, lights, sky, portals, sprites), one plugin per
kind, each removing that kind from Helio, the presets, the scene
derivations and `engine_backend`.

### Phase 6: repo split
- Superseded for voxel (2026-11-02): its crates already left the Helio
  repo for the `pulsar.voxel` plugin (`plugins/vendor/voxel/` in Pulsar, step
  6.6); every kind follows it (`plugin-migration.md`). What remains is
  Pulsar pinning Helio core by tag.

### Mapping to Pulsar #1532

| Issue | Change |
|---|---|
| #1533 Phase 1 leftovers | unchanged; add helio-component move-in |
| #1534 component class API | components are plugin-owned; unchanged in spirit |
| #1535 per-plugin GPU schemas | plugin registers the schema; the key/row ABI it writes is a Helio buffer contract |
| #1536 typed cross-plugin access | same rules apply to Helio `*-api` crates |
| #1538 helio-pass-api | becomes `helio-graph` + `helio-feature-api` (+ `helio-scene-input`) |
| #1539 render registration | `p.render().feature(..)`; features register nodes |
| #1541 Tier A moves | grouped as features, not per pass |
| #1543 split helio_component | components go to their plugins; Helio's 31 pass-crate schemas join them |
| #1544 Tier B moves | "passes move with their component" becomes: the plugin owns the component, the feature owns the passes; voxel first as the Phase 4 pilot |

---

## 6. Keeping it from rotting

- **Layer check in CI** (Phase 0): `cargo metadata` against `layers.toml`;
  the allow-list only shrinks.
- **API purity test**: `*-api` crates have no statics (#1536 style).
- **Contract layout tests**: each row ABI has a Rust/WGSL layout test in its
  `*-api` crate; each Pulsar component asserts it matches.
- **No per-invocation table copies**: shared WGSL reads a per-frame table
  (the atmosphere frame's directional lights, the sky table) through its
  binding by name, never through a by-value argument: an array indexed at
  run time through a value is copied whole into per-invocation memory (with
  an `AtmosphereFrame` passed by value, deferred lighting wrote 3 KiB a pixel
  and took 15 ms at 1080p for one sun). `helio_core::shader::value_array_copies` finds such indexes; the
  WGSL validation walk and the hot passes' shader tests assert there are none.
- **Test host** (`helio-test-host`): headless device + spine + chosen
  features + contract rows written by key; golden frames and GPU timings per
  feature. A feature PR runs its own suite + a spine smoke test; the preset
  matrix (default, voxel_craft, voxel_flight, minimal) runs on merge.
- **Co-change report** per PR: crates touched outside the feature and its
  APIs. A PR that touches two impl crates is a review flag.
- **Rebuild budget**: changing a feature impl rebuilds that crate, the preset
  and the final binaries, nothing else. Checked with `cargo build --timings`
  on a sample change per phase.

---

## 7. Open decisions

1. **Voxel world home**: decided (2026-11-02): Pulsar's `plugins/vendor/voxel/`,
   as every kind's crates (`plugin-migration.md`).
2. **Which features stay in the Helio repo** vs their own repos. Recommended:
   split only voxel and VG at first; the rest stay in Helio under
   `features/`, with the same layer rules.
3. **Helio's SceneDB dependency**: own the small projection type and drop
   `pulsar_scenedb` (recommended), or keep re-exporting SceneDB's handle
   types.
4. **Dylib plugins**: keep statically linked (today's real mode); the
   statics-free API crates keep dylibs possible later.
5. **Replacing core nodes from a plugin**: explicit `replaces =` in the
   manifest, as #1532's doc proposes.
