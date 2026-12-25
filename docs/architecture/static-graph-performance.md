# Static-graph performance

Status: **plan**. Nothing in Helio is changed by it; one fork change is written on a local branch (section 6).
Written 2026-12-24 by reading the `feat/typed-bindings` working tree while the pass conversion
([typed-bindings.md](typed-bindings.md), section 12) was still in progress. Nothing was built, run or measured, so
**every effect below is a guess** unless it quotes a measurement, and line positions are given by function name.

Since passes are bound by handles once per built graph, what runs, what each port reads and which parameters can
only change by a rebuild are all known at lock. Four uses of that:

1. Decide once at build, check nothing again per frame.
2. Produce nothing that nothing reads.
3. Bake static parameters into shaders.
4. Record steady draw work once.

**Accepted (user, 2026-12-24)**, in this order:

1. The per-frame cleanups (1.2) and store ops (2.2).
2. Bind once (1.3).
3. Removal of unread passes, **only for passes that declare themselves pure** (2.1).
4. Shader constants (3), dead attachment removal (2.3) and bundles (4), each **only where a measurement shows a
   gain**.

Section 7 lists what else a static graph and a modern renderer need, and section 8 puts it in order with these.

Paths are under `crates/helio-core/src` unless they start with `plugins/` (Pulsar-Native) or name a crate.

## 0. What the code does today

| Item | Already there | Missing |
|---|---|---|
| 1 | Column table, bindings, order, lifetimes and aliasing built at lock; run set re-decided only when presence or members change; first-writer flag behind `load_op` | Membership asked of every pass each frame; bind groups looked up or made in passes each frame; descriptors rebuilt each frame; store ops never decided |
| 2 | A pass with a missing required input is off; `demand` lets a producer skip an optional output; `main_only` views and disabled nodes are cut; dormant passes by scene content | Nothing removes a pass or a write because **no one reads it** |
| 3 | A few `override` constants; `compile::Variants` builds pipelines off the frame; settings say whether they rebuild | No common path from a static parameter to a constant; large shaders branch on uniforms |
| 4 | `RenderPass::build_gpu_render_bundle` and an executor branch for it; encoder finishing on worker threads | **No pass implements it**; the branch has gaps; wgpu 31 bundles have no multi-draw |

### Prior evidence on recording (read before item 4)

A cache of recorded **command buffers** with a fork patch to resubmit them was built, measured and deleted
(commit `bb65d62d`, 2026-10-28). On an RTX 3060 it "never won clearly": voxel flight record p50 moved by
1 to 3 ms in either direction between setups, GPU time was unchanged, and it held 0.3 to 1 GB of extra shared
memory because every cached recording kept a command pool alive. It missed exactly on the expensive passes.
Do not rebuild it. Bundles (section 4) are a different and much smaller thing, and get a measured gate first.

## 1. Decide everything at graph build

### 1.1 Built already

`RenderGraph::bind_columns` (`graph/binding.rs`) builds the table, blanks, scene columns and offered values once.
`schedule_reporting` (`graph/execution.rs`) does lifetimes, alias groups, chains and allocation once per member set.
`decide_run_set` returns early while external presence is unchanged, then keeps `first_writer` and `clears`.
`begin_columns` caches each scene column's index (`SceneBufferProjection::get_at`).

### 1.2 Still done every frame

| Work | Where | Fix |
|---|---|---|
| `is_member` asked of every member and dormant pass (49 implementations) | `update_membership` | Ask again only when the scene's row or gate generation changed |
| Host columns matched by the strings `"target"` / `"depth"`; payload columns searched by string key | `begin_columns` | Resolve to a slot enum and a payload index in `bind_columns` |
| A `Vec` of colour attachments allocated per unchained raster pass, and a `chain_patch` clone per chain | `execute` | Fixed array (`SmallVec`, as `chain_patch` is) |
| `render_pass_descriptor` called for every raster pass (97 implementations) | `execute` | Keep: the views are cheap and the target changes each frame |
| Bind groups made or looked up inside passes: by text match 73 `create_bind_group` calls inside `execute` and 2 inside `prepare`, plus `GpuCache` and hand-made key lookups (for example `plugins/vendor/meshes/feature/gbuffer`, `groups_1.get`) | passes | 1.3 |
| Store ops: `CachedPass::store_ops` is always `vec![None; n]`, so the executor's patching code never changes anything; `chain_local` only steers aliasing | `schedule_reporting` | Item 2 |

### 1.3 Bind once: resource generations

The graph already owns every slot, so it can tell a pass when what it binds has changed, instead of each pass
comparing resources each frame.

- `Slot` (`graph/slots.rs`) gets `generation: u64`, bumped only when the stored texture view or buffer differs
  from the one there (wgpu objects compare by identity). Values do not count.
- `RenderPass::bind(&mut self, ctx: &BindContext)` is called before `execute` only when the highest generation
  among the pass's bound ports rose since its last call (`PortMap` keeps the number). Passes create bind groups
  there and nowhere else.
- A pass's own resources (pool growth) go through the same path: the pass publishes them, or asks for a rebind
  (`ctx.invalidate()`), so there is one rule.
- History ping-pong and the swapchain target change identity every frame. Such a site keeps one group per
  resource (`gpu_cache::BindGroupSlot` or two fixed groups), which `bind` fills as each appears.

### 1.4 Barriers

wgpu-core derives barriers from its own usage tracking while encoding each pass
(`command/render.rs`, `insert_barriers_from_scope`) and again where command buffers meet at submit. No public or
internal switch hands it a precomputed list. Replacing that means an untracked submission path in the fork: large,
unsafe, and it would fight every upstream merge. **Not proposed.** What the graph can do is give the tracker less
to do: fewer encoder segments where finishing does not need them, chains that stay whole, and no
render pass whose only job is a clear (`clear_columns`; fold it into the first writer's load op).

**What a barrier costs the GPU** (measured 2026-12-25, RTX Spark, a benchmark of 100 compute passes that share a
read-write buffer or do not, one run per API): the wait itself is about 1 us, on DirectX 12 and on Vulkan alike, so
the frame's hundred or so passes lose about 0.1 ms to it. What waiting passes lose is overlap: 100 one-workgroup
passes that each take 130 us in turn took 0.15 ms side by side and 13 ms one after another. It is worth having only
for passes that leave the GPU mostly empty. A pass that fills it gains little from a neighbour (`rendering.md`: joining
the denoiser's stages measured slower), and every pass that counts into the frame statistics waits for the last one that
did, because they share one read-write buffer. **Not planned** until a GPU trace shows idle time inside a frame.

Note that tracking cost follows the number of resources in a bind group, so passes that bind the material texture
arrays pay for every texture in them. Whether that matters is a question for the finish breakdown, not a guess.

### 1.5 Expected effect and measurement

CPU: allocations and string work are microseconds (guess: under 0.1 ms together). Bind-once removes hashing and
occasional object creation (guess: 0.1 to 0.5 ms on a heavy graph; the earlier `GpuCache` work already removed the
worst creations). GPU: none.
Measured since: `GpuCache::bind_group` finds a group by hash without copying what it binds. 200 lookups of 12
resources take 0.05 ms (a release build in a container). With the copies they took 0.14 ms, and 0.44 ms while two
other threads counted references to the same resources. What is left for bind-once is those 0.05 ms.

Measure: a new per-frame counter of bind groups created and `bind` calls (`stats.rs`, must be zero on a still
frame); CPU time of `RenderGraph::execute` and per pass `execute` from a profiler recording; images identical.

## 2. Produce nothing that nothing reads

### 2.1 Unread pure passes

`run_set` (`graph/ports/bind.rs`) only propagates absence forwards. Add a second walk in the same function, from
the end: a pass that declares itself **pure** (`io.pure()`: its only effect is what it writes to its ports) is off
when no running pass needs any column it writes. A pass that does not say so always runs, so a missing declaration
costs time and never stops streaming, simulation, readbacks, texture-demand feedback or statistics.

A column is needed when a running pass reads it, or when it is the target, retained (`previous`), a requester
column of a view graph, demanded this frame (debug views, buffer view, captures), or kept by a host. `graph.value`
/ `view_of` / `texture_of` take `&self` and the graph cannot see them coming, so a host must say so
(`graph.keep(h)`) when it resolves the handle. A demand changes per frame, so demanded bits join the run set's
cache key.

### 2.2 Store ops

For each attachment: `Discard` when no later running pass reads the column this frame and it is not retained,
forwarded, kept by a host, demanded or external; else `Store`. Computed in `decide_run_set`, written into
`CachedPass::store_ops`, which the executor already applies (both the chain and standalone paths; the bundle path
does not, see 4.1). A chain takes the decision for its last member.

wgpu clears a discarded texture before it is next read, so a wrong discard shows as a black input, not garbage.

### 2.3 Unread attachments and writes

A colour attachment with no reader still costs blend output and bandwidth. Removing it needs the attachment slot
`None` **and** a pipeline whose target is `None`, because the two must match; the shader's extra output is then
dropped by the API. So:

- `bind` tells a pass which outputs are dead (`ctx.dead(h)`); a pass that draws builds the variant through
  `compile::Variants` (item 3 shares the mechanism);
- every member of a chain (the G-buffer drawers) must drop the same slots, so the decision is the graph's and a
  chain whose members cannot all comply keeps them;
- storage writes are dropped by a constant in the shader (item 3).

Do the store ops first; drop attachments only for a column a measurement shows is worth it (trade-off 2).

### 2.4 Expected effect and measurement

GPU: a dead pass saves its whole cost, which is large when it happens and zero in a shipped pipeline where every
pass is wired (guess: matters mostly for user-edited graphs, game builds without editor readers and captures).
`Discard` saves little on desktop GPUs and a lot of bandwidth on tiled mobile and headset GPUs (guess). CPU: a
removed pass saves its record time.

Measure: pass list and off list (`graph.stand_ins`, extended with the reason "unread"), GPU time per pass from a
recording, bytes of attachments stored per frame (new counter, computed at build), `plugin_pass_lists`,
`render_acceptance`, `just render-regress`, and the debug and buffer views by eye.

## 3. Bake static parameters into shaders

### 3.1 What is static

| Static (constant) | Dynamic (stays a uniform) |
|---|---|
| Node parameters (`Io::toggle` / `int` / `choice`), known at lock | Camera, time, frame number, counts |
| Settings whose `Applies` is `Rebuild` | `Applies::Live` sliders and toggles |
| Adapter features and limits | Values blended per frame (post-process volumes, environment) |
| Output formats; whether an optional input is wired | Presence of scene, payload or host columns: rare but changes without a rebuild |
| Renderer debug view on or off (already a variant) | Which debug view, unless a view is expensive to keep in |

A toggle that is both (a `LiveThenRebuild` or a live slider whose 0 means off) stays a uniform unless a
measurement says otherwise. Floats that are only multiplied in are never constants.

### 3.2 What exists

`override` constants: post-process (`DEBUG_VIEW`, `MOTION_BLUR_MAX_SAMPLES`, the model to follow, in
`helio-pass-postprocess` `uber_pipelines`), denoise, reference, LUT size, bake, cables, foliage, GI statistic
slots, cloud, impostor, mesh raster. Candidates seen: `plugins/vendor/lights/feature/deferred`
`deferred_lighting.wgsl` tests `globals.debug_mode` about thirty times and `enable_reflections` and
`leaf_transmission_lobe` at run time (check who writes each before moving it); post-process `*_enabled` flags
come from volumes and stay dynamic.

### 3.3 Design

- One type in `helio-core`, next to `compile`: an ordered set of `(name, value)` built from a pass's parameters,
  used both as the `Variants` key and as `PipelineCompilationOptions::constants`. No pass keeps its own key.
- Variants are built off the frame (`compile::Variants`, `SideBySide`); while a new one compiles the pass keeps
  drawing with the old one. A first build blocks as today.
- A constant is added only where it removes a binding's use, a loop or a whole branch of real cost. Budget:
  at most a handful of boolean constants per pipeline, and only the values actually requested are built.
- Limit: overrides change code, not interface. wgpu-core validates a pipeline layout against the module before
  constants are applied, so a binding used only by a removed branch must still be bound (verify per case). Removing
  bindings needs a second layout and is not part of this.
- Compile cost: naga re-specialises and the backend compiles once per distinct set (`wgpu-hal`
  `vulkan/device.rs`, `dx12/device.rs`, `process_overrides`). The driver pipeline cache helps both: the fork has one
  on D3D12 since `85551d91` (the bytecode DXC compiles; the driver still builds its state objects).

### 3.4 Expected effect and measurement

GPU: a uniform branch is cheap; the gain is from smaller register use and code the compiler can then drop
(guess: nothing on most passes, a few percent on the deferred resolve and other large shaders, more on mobile
GPUs). CPU per frame: none. Build time: up, by the number of variants.

Measure: GPU time of the pass, alternating old and new executables several times; `shader::take_build_cost`
(pipelines and time) on a cold and a warm driver cache, on Vulkan and D3D12; images identical.

## 4. Pre-record steady draw work

### 4.1 State of the bundle path

`build_gpu_render_bundle` has no implementation outside its default. The executor branch that would run one
(`execute`, `if let Some(bundle)`):

- skips `prepare`, `render_views` and the chain, and continues;
- does not apply `store_ops` or the XR multiview mask;
- builds only at lock, resize, reschedule and pass replacement, so a grown scene buffer or a new texture table
  leaves a bundle drawing the old one;
- calls `execute` instead when the pass has no descriptor.

### 4.2 What wgpu bundles save

`RenderBundle::execute` (`wgpu-core` `command/bundle.rs`) replays each command into the pass's own command
encoder. It is **not** a Vulkan secondary command buffer or a D3D12 bundle. It saves wgpu-core's per-command
validation and state tracking, not the driver's recording, and resources are still merged into the pass's usage
scope. A GPU-driven pass with tens of segments records on the order of a hundred commands, so its saving is
microseconds (guess). Passes that record hundreds of commands (shadow faces times materials, per-slot and
per-row loops in impostors, water, cables, foliage) are the only candidates. Finishing also already runs off the
render thread, so a saving there is not all frame time.

**Gate:** before writing any of 4.3, take a recording with `HELIO_FINISH_BREAKDOWN=1` of a heavy scene and list
each pass's record and finish time. Proceed only for passes above 0.2 ms CPU that record the same commands frame
to frame.

### 4.3 Design, if the gate passes

- Replace `build_gpu_render_bundle` with two methods: `draw_key(&self) -> Option<u64>` (what the recorded
  commands depend on: segment table, pipeline set) and `record(&mut self, &mut RenderBundleEncoder, ..)`.
- The graph records when the key or the port generation (1.3) changes, and otherwise executes the bundle inside
  the render pass it opens in the ordinary path, so `prepare`, chains, store ops and multiview all still apply.
  The separate branch is deleted.
- Viewport and scissor are set on the pass before `execute_bundles` (bundles cannot set them, and executing one
  does not reset them). Timestamps and stats scopes stay outside.
- A pass whose commands change often returns `None`.

### 4.4 Native recording

Real secondary command buffers and D3D12 bundles would skip driver recording. D3D12 allows `ExecuteIndirect`,
pipeline and binding changes in bundles, and forbids barriers, viewports and render-target changes (Microsoft,
"Creating and recording command lists and bundles"). Doing it in the fork means a hal interface on each backend
plus the lifetime rules that sank the command-buffer cache. Only consider it if the gate shows driver recording,
not wgpu-core, is what costs, and price it with its memory.

### 4.5 Expected effect and measurement

CPU: per converted pass, part of its record and finish time (guess: 0.1 to 1 ms per frame in total on heavy
scenes, possibly nothing). GPU: none. Memory: one command list per bundle.

Measure: the same recording before and after; bundle rebuild counter (zero on a steady frame); images identical
with wgpu validation on.

## 5. Order and dependencies of the accepted items

Everything that edits Helio waits for the conversion: it needs every pass to declare truthful ports (access,
`modify` against `draw`, `previous`), and it edits the same files the conversion is editing.

| Step | Work | Needs |
|---|---|---|
| 0 | Keep the pre-conversion baseline executable; record CPU and per-pass GPU times on a forest scene and a voxel flight; add the counters (bind groups created, passes off, bytes stored, pipelines built on the frame, bundle rebuilds) | the counters need the converted build |
| 1 | Store ops (2.2) and the per-frame cleanups of 1.2 | converted build |
| 2 | Slot generations and `bind` (1.3), one pass family at a time, deleting each pass's own key check | 1 |
| 3 | `io.pure()` and unread-pass removal (2.1) | the passes that may declare it, audited |
| 4a | Constants and variants (3.3), deferred resolve first, where a measurement shows a gain | 2 (the `bind` hook also picks variants) |
| 4b | Dead attachment removal (2.3), where measured | 3, 4a |
| 4c | Gate measurement (4.2), then bundles (4.3) | 2; section 6 |

Independent of the conversion: the fork branch and its tests, and the baseline of step 0 on the old executable.

## 6. wgpu fork

Pinned: `Far-Beyond-Pulsar/wgpu`, branch `helio/v31.0.1`, commit `d84b82b5`. What it supports for bundles:
draw, indexed draw, single indirect draws, immediates, multiview; **no** multi-draw, no count draw (core has
`unimplemented!` for it), no viewport, scissor, stencil, blend constant or queries.

| Change | Needed for | State |
|---|---|---|
| Multi-draw and multi-draw count in bundles | item 4 (every GPU-driven mesh draw is a multi-draw, `plugins/vendor/meshes/api/src/indirect_draw.rs`) | **Written, not built, not tested, not committed** |
| D3D12 pipeline cache | variant compile time on D3D12 (item 3) | **Merged** (`85551d91`); one cache file per API (`driver_cache_file`) |
| Native secondary command buffers | 4.4 | Not proposed |
| Precomputed barriers | 1.4 | Not proposed |

Items 1 and 2 need no fork change.

The written change is in the worktree `D:\GitHub\wgpu-pulsar-bundle-multi-draw`, local branch
`helio/v31.0.1-bundle-multi-draw` off `d84b82b5`; no manifest points at it. It adds
`multi_draw_indirect`, `multi_draw_indexed_indirect` and their `_count` forms to `RenderBundleEncoder`
(`wgpu-core` `command/bundle.rs`: encoding, finish validation, execution; `wgpu`: public API, dispatch trait,
both backends). With indirect validation on, plain multi-draw records are validated one by one, as in a render
pass; count draws are not validated, also as in a render pass. Before use it needs: a build of the workspace and
the web target, a test comparing bundle and pass output with validation on and off, error tests (overrun, missing
feature), and a changelog line.

### 6.1 Which devices run indirect-draw validation

Read from the source (2026-12-24); not confirmed on a running program. The flag is
`InstanceFlags::VALIDATION_INDIRECT_CALL`; wgpu's default sets it even in release
(`wgpu-types` `instance.rs`, `from_build_config`).

| Device | Instance | Release | Debug |
|---|---|---|---|
| Editor window, shared with the engine (`offer_device`) and Play-In-Editor | `crates/ui/wgpui/src/platform/cross/render_context.rs`, `WgpuContext::new` | **off** | on |
| Packaged game window | `pulsar_game/src/windowed_app.rs`, `GpuContext::new`, `InstanceFlags::empty()` | **off** | off (no validation at all, and `WGPU_*` variables are not read) |
| Editor or game **in a headset** (OpenXR) | `helio-xr/src/context.rs`, `create_wgpu_instance` | **on** | on |
| Engine fallback with no window (tools, thumbnails) | `render_runtimes/device.rs`, `helio_core::wgpu_instance_descriptor()` | on | on |

The headset case is a fork matter: the hal instance is made with empty flags, but `wgpu::Instance::from_hal` takes
none, and `wgpu-core` `Instance::from_hal_instance` stores `InstanceFlags::default()`, which is what device creation
reads. No host setting or `WGPU_*` variable reaches it. Fix: a `from_hal` that takes flags (small, fork), then pass
`recommended_instance_flags()`. The other `InstanceFlags::default()` instances in the engine (`startup.rs`,
`gpu_policy.rs`, settings, log viewer) only list adapters.

## 7. Beyond the four items

What a static graph and a current real-time renderer should also do. "Today" was read from Helio, the plugins and
the pinned fork (`d84b82b5`) by search and by reading the named files; nothing was run. **Value is a guess** on
every row: 4090 and 3060 are desktop, Quest is a tile-based headset GPU. Listed by value.

### G1. No pipeline compile on the frame

- **Today:** `compile::{Compiling, Variants, SideBySide}`, `shader::batched` and `RenderPass::prewarm` build off the
  frame. `PipelineFormatCache` still builds on the frame the first time a format set is seen. The driver cache works
  on Vulkan and D3D12, and wgpu has no asynchronous pipeline creation. The editor sets `PULSAR_PIPELINE_CACHE` (`crates/core/engine/src/main.rs`); **nothing in `pulsar_game`
  or `pulsar_package` does**, so a packaged game keeps no cache of its own.
- **Takes:** no fork: give the game a cache file (declared to `disk_budget`); record the pipeline keys a level uses
  at cook or play time and build them while loading. Fork: precompiled shader passthrough
  (`PASSTHROUGH_SHADERS` exists) only skips translation, not the driver compile.
- **Value:** all three, high (hitches, not average frame time); first launch on Quest most.
- **Measure:** pipelines built on the render thread after the first frame (must be zero), worst frame times on a
  fly-through, `shader::take_build_cost` cold and warm.

### G2. Single-pass stereo

- **Today:** the fork has `MULTIVIEW` and `SELECTIVE_MULTIVIEW`, the executor applies a multiview mask when
  `xr_active`, and `RendererConfig` has an experimental multiview switch. Both headset paths still draw each eye by
  itself (`Renderer::render_xr_inner`; `pulsar_game/src/headset/mod.rs`), and graphs built from assets call
  `with_xr_mode(false)` (`helio-graph-asset/src/compile.rs`): culling, recording and geometry happen twice.
- **Takes:** columns whose layer count follows the view count, `view_index` in geometry and screen shaders, compute
  passes that loop layers. No fork expected.
- **Value:** Quest very high; desktop VR medium; flat screens none.
- **Measure:** CPU record time and per-pass GPU time on the headset, one eye pass against multiview; images per eye.

### G3. Keeping attachments on the chip (tiled GPUs)

- **Today:** adjacent passes on the same attachments are chained into one render pass. The fork maps
  `TRANSIENT_ATTACHMENT` to Metal memoryless and Vulkan lazily allocated memory, and **no Helio texture asks for
  it**. The Vulkan backend makes single-subpass passes; there are no input attachments, local read or framebuffer
  fetch, so lighting that samples the G-buffer forces it out to memory and back.
- **Takes:** first (no fork, after store ops): textures that live inside one chain and end in `Discard` become
  transient. Second (fork and naga): local read in shaders, so the resolve joins the G-buffer chain; or measure a
  forward path (`RenderMode::ForwardOpaque`) on the headset instead.
- **Value:** Quest very high (bandwidth is frame time and heat); 3060 and 4090 about none.
- **Measure:** bytes loaded and stored per frame (computed at build), GPU time and the tiler's bandwidth counters on
  the device.

### G4. Dynamic resolution

- **Today:** `Renderer::set_render_scale` sets `pending_rebuild`: every change of scale rebuilds the graph. Temporal
  super resolution runs at fixed preset scales.
- **Takes:** allocate at the largest scale, draw with a viewport, pass the live scale to screen shaders and the
  temporal resolve, drive it from GPU frame time. No fork. The graph owns the sizes, so it is one rule for all
  passes.
- **Value:** 3060 and Quest high; 4090 medium.
- **Measure:** frame time spread and missed frames on a fly-through; image against a fixed scale.

### G5. Variable rate shading and foveation

- **Today:** none: no shading rate or fragment density anywhere in the fork or Helio.
- **Takes:** fork: Vulkan fragment shading rate and fragment density map, D3D12 shading rate (per draw and image),
  naga built-ins. Helio: a rate-image column a pass can bind, produced from motion, contrast or gaze; compute passes
  need their own coarse dispatch.
- **Value:** Quest high (fixed foveation); 3060 medium; 4090 low.
- **Measure:** GPU time of the raster and lighting passes, image difference in the periphery and on edges.

### G6. Recording commands on several threads

- **Today:** passes are recorded in order on the render thread; `CommandEncoder::finish` of the segments already
  runs on worker threads, and one of them frees what the GPU is done with while the next frame records
  (`EncoderFinishPool::retire`; it was 23% of the render thread on a voxel view, most of it resetting command pools).
  `compute_parallel_layers` only feeds debug data.
- **Takes:** one encoder per segment recorded as a job, submitted in graph order. Values published during `execute`
  and shared pass context need an ordering rule, which the port declarations give. No fork.
- **Value:** matters only when the render thread's recording is the limit: Quest and 3060 machines medium, 4090
  medium on scenes of many draws and views.
- **Measure:** total `execute` time on the render thread against the frame budget, before writing anything.

### G7. Subgroup operations and 16-bit maths

- **Today:** the fork has `SUBGROUP` and `SHADER_F16`; `required_wgpu_features` asks for neither and no renderer
  shader uses them.
- **Takes:** request them, variants through `compile::Variants` with a fallback: light and object culling, sorting
  and reductions for subgroups; shading arithmetic for 16-bit. No fork.
- **Value:** Quest medium (16-bit); desktop small to medium on compute-heavy passes.
- **Measure:** GPU time per converted pass, images against the 32-bit path.

### G8. Aliasing of transient memory

- **Today:** textures are reused only between identical format, size, layers and mips with a covering usage;
  buffers are leased best-fit (`TransientBufferPool`). No two different resources share memory.
- **Takes:** first compute peak live bytes against allocated bytes at build. Without a fork: give an alias group the
  union of its usages. With one: placed resources and aliasing barriers, which wgpu does not expose.
- **Value:** memory, not time: Quest and 3060 medium; 4090 low.
- **Measure:** the two numbers above and the VRAM Map.

### G9. Async compute and a copy queue

- **Today:** one queue per device (one Vulkan queue family and queue; one D3D12 direct queue). The graph's compute
  command buffer goes to the same queue. The fork's `ComputePass::begin_overlap` already lets independent
  dispatches overlap, used by the material kernel.
- **Takes:** fork, large: several queues in the API, semaphores, resource ownership in the tracker, every backend.
  The graph side is small, since dependencies are declared. It would be the hardest patch to carry.
- **Value:** 4090 and 3060 possibly a few to 20 percent on frames with shadow or depth raster beside long compute;
  Quest low; streaming uploads off the graphics queue would reduce spikes.
- **Measure:** first a GPU capture showing unit occupancy per pass. Do not start without idle units to fill.

### G10. Not graph work, listed so they are not forgotten

- **Barriers:** wgpu derives them; no split barriers (1.4). Not proposed.
- **Mesh shaders:** in the fork (experimental), unused. A geometry decision for virtual geometry and foliage, with
  poor headset support.
- **Ray tracing:** ray queries only; the fork has no opacity micromaps and Helio uses no ray pipelines. Matters for
  ray-traced foliage shadows.
- **Already there:** GPU-driven multi-draw with counts, Hi-Z occlusion culling, buffer leasing, history handling,
  per-pass GPU timing, off-frame pipeline builds.

## 8. Recommended order

| Order | Work | Fork | Why here |
|---|---|---|---|
| 1 | Baseline and counters (step 0); indirect validation off on headset devices (6.1); a pipeline cache for packaged games (G1) | one small patch | cheap, and every later number depends on them |
| 2 | **Store ops and per-frame cleanups** (accepted 1) | no | |
| 3 | **Bind once** (accepted 2) | no | |
| 4 | Pipelines built while loading, zero on the frame (G1) | no | the largest thing a player notices |
| 5 | **Pure-pass removal** (accepted 3) | no | |
| 6 | Single-pass stereo (G2); transient attachments (G3, first half) | no | the headset's two largest costs |
| 7 | Dynamic resolution (G4) | no | |
| 8 | **Constants, dead attachments, bundles, where measured** (accepted 4) | bundles: written | |
| 9 | Subgroups and 16-bit (G7); parallel recording if measured (G6) | no | |
| 10 | Variable rate and foveation (G5); local read (G3, second half); memory aliasing if the numbers ask (G8) | yes | |
| 11 | Async compute (G9) | large | only with a capture that shows the room |

## 9. Design note

- **Technique:** a declared frame graph, resolved once: cull from outputs backwards, derive load and store from
  lifetimes, rebind on resource change, specialise on static switches, record stable draw lists. These are the
  published practice for high-end real-time renderers; the difference here is that the graph is user data, so
  every decision comes from port declarations and none from code that knows a pass.
- **Scaling:** build is O(nodes x ports); per frame O(columns written) plus passes that run; nothing with scene
  size. Variants are bounded by requested combinations.
- **Layer:** all of it is `helio-core` graph, compile and upload machinery; passes only declare. No kind is named.

## 10. Trade-offs

Decided by the accepted order above:

1. Only passes that declare themselves pure are removed. It removes less, and a missing declaration cannot stop
   work.
2. Attachment removal (more pipeline variants on every drawer of a chain) only where a measurement shows a gain.
3. Specialisation likewise; where used, a setting change is a compile, with the old picture until it is ready.
4. Bundles likewise: a second way commands reach the GPU, with a staleness risk.

Nothing in section 7 is approved yet. G3 (second half), G5, G8 and G9 need fork patches to be carried across
upstream merges; each is its own decision.

## 11. Not verified

- Nothing was built, run or timed; counts are text matches and miss helper functions.
- Whether every `deferred_lighting.wgsl` switch named in 3.2 is static.
- That a binding used only in a constant-removed branch is still required (3.3).
- The flags in 6.1 on a running program, and which backend each machine picks.
- Section 7's "Today" lines come from search and partial reading; its values are guesses.
- The fork change compiles.
