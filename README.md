<div align="center">

<img src="./branding/Helio.svg" alt="Helio Renderer" width="400"/>

A kind-agnostic, GPU-driven renderer in Rust on wgpu

[![Rust](https://img.shields.io/badge/rust-stable-orange?logo=rust)](https://www.rust-lang.org/)
[![wgpu](https://img.shields.io/badge/wgpu-31-blue)](https://wgpu.rs/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

Helio is the renderer of the [Pulsar](https://github.com/Far-Beyond-Pulsar/Pulsar-Native) engine.
It owns the frame, the render graph, GPU uploads, shaders, profiling and settings.
It knows no object kind. Meshes, lights, materials, sky, fog, water, voxels, foliage and every other kind are Pulsar plugins that bring their own components, features, passes and contracts.

This README covers what Helio is, its layers, the seams a plugin plugs into, and how to build and test it.
The design and its history are in [`docs/architecture/`](docs/architecture/).
[How Pulsar fits together](https://github.com/Far-Beyond-Pulsar/Pulsar-Native/blob/main/ARCHITECTURE.md) explains the engine, the renderer and the plugins on one page.

## 1. What Helio is

- The frame: views, draw phases, the G-buffer layout, the scene colour chain and the lighting-input contracts (`helio-frame-api`), and the spine passes no kind owns (`helio-spine`).
- The render graph: passes, resources, scheduling, render-pass fusion and scene membership (`helio-core`), graphs as data (`helio-graph-asset`) and the presets built from them (`helio-presets`).
- GPU uploads: a frame's buffer writes staged through one ring and copied in one flush (`helio_core::upload::FrameUploads`), pipeline compiles off the frame (`helio_core::compile::Compiling`) and the threads Helio-layer code starts (`helio-tasks`, run by the host's task system).
- Shaders: `include_wgsl!`, the shared prelude and the WGSL snippet system (`helio_core::shader`), and editing them while the app runs ([`docs/shader-hot-reload.md`](docs/shader-hot-reload.md)).
- Profiling: CPU scopes through the `profiling` crate of the public [Pulsar-Profiling](https://github.com/Far-Beyond-Pulsar/Pulsar-Profiling) repository, and GPU timestamps per pass (`RenderTimingSnapshot`).
- Settings: every setting a host can change, described once (`helio-settings`).

What Helio is not:

- It has no object kind and no API for one: no mesh, light, material or sky types, setters or passes. The layer gate fails when a crate outside the test host names a kind (`[kinds]` in [`architecture/layers.toml`](architecture/layers.toml)); the names left are in [`architecture/kind-names.txt`](architecture/kind-names.txt), a list that only shrinks.
- It defines no SceneDB components (`scene_store_derives = 0` in the layer manifest). It declares contracts and reads what components publish under them.
- It ships no default pipeline. A host chooses what it renders with. Pulsar's `pulsar.default_pipelines` plugin makes its `.rendergraph` assets from Helio's presets.

## 2. Layers

Every workspace crate has a layer in [`architecture/layers.toml`](architecture/layers.toml), and a crate depends only on the layers its layer's `may_use` lists: those below it, and for some layers its own. `just arch` checks this. Feature crates of one group may use each other, never another group's crates.

| Layer | Crates | What it holds |
|---|---|---|
| leaf | `helio-settings`, `helio-tasks`, `scenedb-inspector-agent` | No workspace dependency. Setting descriptions, the task seam, a SceneDB inspector agent. |
| core | `helio-core` | gpu and graph: `RenderGraph`, `RenderPass`, resources, views, uploads, compiles, shaders, profiling, frame stats, `BufferContract`/`PayloadContract`, `SceneDerivation`. |
| scene | `helio-scene-join`, `helio-scene-derivations` | Scene input building blocks no kind owns: the generic GPU row join (`RowJoin`) and the hierarchy resolve. |
| feature_api | `helio-feature-api`, `helio-frame-api` | What a feature registers (`Feature`, `FeatureRegistrar`, `NodeDescriptor`, `BuildEnv`) and the frame it registers into (slots, phases, G-buffer, colour chain, lighting inputs, views, rays). |
| api | (none in Helio) | A kind's contracts. Each lives in its plugin (`helio-light-api`, `helio-mesh-api`, ...). |
| spine | `helio-spine`, `helio-pass-hiz`, `helio-pass-history`, `helio-pass-tsr`, `helio-pass-postprocess`, `helio-pass-debug-overlay`, `helio-pass-status-screen` | The passes every pipeline is built around: background, depth pyramid, the pixels' history, unlit stand-in, TSR, tone map, on-screen text, the status screen. |
| feature | `helio-pass-` + `denoise`, `light-tree`, `gtao`, `ssr`, `planar-reflection`, `media-composite`, `air-light`, `fxaa`, `reference`, `perf-overlay`, `buffer-view`, `selection-outline`, `editor-markers` | Kind-agnostic features: the denoiser, the light tree, ambient occlusion, screen-space and planar reflections, the composite of every participating medium, the light in the air, FXAA, the reference path tracer, the performance overlay, buffer views, the editor's selection outline and markers. |
| renderer | `helio`, `helio-xr` | The facade: `Renderer`, `RendererBuilder`, `RendererConfig`, cameras, the frame loop, surfaces, the coordinate-space table, debug draw, OpenXR. It knows no feature. |
| preset | `helio-presets`, `helio-graph-asset` | Graphs as data, node registries, the shipped presets (`Preset::Deferred`, `DeferredFxaa`, `Forward`) and the feature list they build from. |
| host | `examples`, `helio-components`, `helio-controls`, `helio-wasm`, `helio-capture`, `helio-sampling-gen`, `helio-bsdf-fit`, `helio-network-fit` | Helio's own hosts: examples, row components tied to their contract rows (`same_layout!`, for Helio's tests and the plugins' host rows), camera controllers, the wasm runner, frame capture for the regression suite, and the generators of the sampling masks and the specular fit. `helio-network-fit` is the one home of small networks in shaders: it trains one on its owner's examples and writes it as a WGSL function. |

The crates are in [`crates/`](crates/), the pass crates in [`crates/passes/3d/`](crates/passes/3d/).

## 3. How a plugin plugs in

A plugin is a Pulsar repository, `Far-Beyond-Pulsar/Plugin_<Kind>`, vendored at `plugins/vendor/<kind>/` in Pulsar-Native. It has an `api` crate (its contracts), a `component` crate (its SceneDB component and the methods scripts and the editor call), a `feature` crate (its Helio feature and passes), an `editor` crate and a root crate that registers everything. The plugins are listed in the [plugins registry](https://github.com/Far-Beyond-Pulsar/Plugins) and in the table of [`docs/architecture/plugin-migration.md`](docs/architecture/plugin-migration.md), section 3.

A plugin meets Helio and other plugins only at the seams below.

### Feature registration

A feature implements `helio_feature_api::Feature`. Its `register` adds node types (each builds passes into a graph), declares the buffer contracts its passes read, and may add preparers (`prepare`), finishers (`finish`), scene derivations (`scene_derivation`), records a frame contract asks for (`provide`) and shader hot-reload policy (`swappable`, `swap_group`). A preset places each node at the slot or phase it names, so no preset names a feature.

```rust
use helio_core::BufferContract;
use helio_feature_api::{pass_kind, pass_node, Feature, FeatureRegistrar, FeatureSet};
use helio_frame_api::{FrameNode, Phase};

/// The row a glow kind publishes. Its api crate owns this layout.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GlowRow {
    pub position_radius: [f32; 4],
    pub color: [f32; 4],
}

pub const GLOWS: BufferContract<GlowRow> = BufferContract::new("glows");

pub struct GlowFeature;

impl Feature for GlowFeature {
    fn id(&self) -> &'static str {
        "example.glow"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(GLOWS);
        registrar.node(
            pass_node("glow", "Glow", "Passes: Example", "Glows over the lit scene.", |_build| {
                // build.graph.add_pass(Box::new(GlowPass::new(build.env.device, ..)));
                Ok(())
            })
            .drawer(Phase::Overlay, 10),
        );
    }
}

// An engine adds its plugins' features to Helio's own.
let registry = helio_presets::graphs::registry_with(&FeatureSet::new().with(GlowFeature));
assert_eq!(registry.feature_of(&pass_kind("glow")), Some("example.glow"));
```

In Pulsar, the plugin's root crate hands its features to the engine through `RenderFeatureRegistration` (engine_backend), and the engine builds every pipeline over the features of the plugins a project enables.

### Buffer and pool contracts

A contract is the seam between a component and the passes that read its data. The consumer's api crate owns the row ABI, because its shaders read it.

- `BufferContract<R>` (`helio_core::scene_input`) is a key and a row type. The graph checks a published buffer's stride against `R` and names the contract on a mismatch. A producer asserts its layout at compile time with `assert_producer`.
- `PoolContract<T>` is the same type, for variable-length pools (vertices, indices).
- `PayloadContract<T>` is a key and a CPU type for payloads a host hands the renderer (`Renderer::set_scene_payloads`).
- The version lives in the plugin's `pulsar-plugin.toml`: each `provides` entry has an `id`, a `kind` (`buffer`, `api`, `class`, `trait`), its `members` (buffer keys or crate names) and an integer `version`. A `requires` entry names a contract id, and one that pins a version needs exactly that one.
- Row ABIs carry layout tests in their api crates (the meshes api checks each row against its WGSL struct). Pulsar's `one_owner` test fails a WGSL copy of another owner's snippet and a key named by string literal.

### Typed ports

A pass says what it reads and writes with **ports**, one for each contract it uses: a texture, a buffer or a Rust value (`helio_core::graph::ports`). The graph wires them, allocates the textures, orders the passes and hands each pass handles, so no name is looked up in a frame. An input with no producer reads as an empty stand-in, or turns its pass off when the type has none. That is how a pipeline keeps working with a plugin disabled.

[`docs/custom-render-pass.md`](docs/custom-render-pass.md) has a whole pass with its node.

### Extension points

Each seam is a place in the frame or a contract in `helio-frame-api`:

| Seam | What it is |
|---|---|
| G-buffer surfaces | A drawer of `Phase::GBuffer`, writing the layout in `helio_frame_api::gbuffer` |
| Light kinds & direct light | A `LightSampler` (`helio_frame_api::rays::light_samples`) publishing records into the frame's two-level light tree and inline `frame_light_evaluate` snippet; the direct-light pass writes diffuse/specular/visibility signals through `helio_frame_api::denoise`, read by the deferred composite (and lighting inputs at `Slot::LightingInputs`: `INDIRECT_DIFFUSE`, `INDIRECT_SPECULAR_LAYERS`, `DIRECTIONAL_VISIBILITY`, `SUN_VISIBILITY`, `TRANSMISSION`, `indirect_occlusion::TEXTURE`) |
| Shadows & ray tracing | Every kind registers a `Tracer` (`helio_frame_api::rays::stream`: `RayClass::Nearest` and `RayClass::Occlusion`, plus `helio_frame_api::rays::SCENE_RAYS` for the TLAS); `Phase::ShadowCasters` is opened by `lights` (`ShadowViewsFeature`) and drawn by casters only where the shadow atlas is built (no-ray-query tier, `Analytic`, captures, or explicit `ShadowAtlasDemand`) |
| Participating media | A publisher of `helio_frame_api::media` at `Slot::Media` |
| Post effects | A node on the scene colour chain at `Slot::Resolved`: it reads one link and writes the next (`helio_frame_api::color::SCENE_COLOR`, or `SCENE_COLOR_OUTPUT` after the upscaler) |
| Denoisers and upscalers | `helio_frame_api::denoise` and `helio_frame_api::upscale`: a feature registers one, and consumers name none. Helio's (`helio_pass_denoise::DenoiseFeature`) is not in the presets' feature list: the owner of a signal adds it |
| The reference path tracer | `helio_pass_reference::ReferenceFeature` (debug views 62 and 63) is not in the presets' feature list either: a host that shows those views adds it |
| Surface queries | No frame seam: a kind that offers its surface implements the reader's api (foliage's ground, `helio-foliage-api`, which voxel terrain and meshes implement) |
| History & reprojection | Frame pixel history (`helio_frame_api::history`: `HistoryReprojection`, `HistoryPixels`) plus the upscaler's own (`helio_frame_api::upscale`, `UpscaleControl::reset_history`) and the reactive mask (`color::REACTIVE_MASK`). A camera cut is one signal, the camera's cut count (`GpuCameraUniforms::cut_count`, raised by `Renderer::cut` or a change of `Camera::identity`): a temporal pass keeps its history under `history_key()` |

Slots (`helio_frame_api::Slot`): `Prepare`, `Visibility`, `Geometry`, `Feedback`, `LightingInputs`, `Lighting`, `Media`, `Resolved`, `Canvas` (2D presets only), `Display`, `Output`. A node joins one with `FrameNode::in_slot(slot, order)`. What a host supplies every frame is a port too, declared by the pass that reads it (`Io::host`, `Io::host_maybe`).

### Draw phases

A phase (`helio_frame_api::Phase`) is a place in the frame where every kind with something to draw there draws into attachments the frame owns: `ShadowCasters`, `DepthPrepass`, `GBuffer`, `Forward`, `Transparent`, `Overlay`, `SelectionMask`. A phase has three stages: compute before it (`before_phase`), one opener that clears its attachments (`opens`), and drawers that load them (`drawer`). Adjacent drawers with the same attachments fuse into one render pass. A drawer's declared attachments are checked against the phase's formats when it builds. The lighting model a preset uses decides which phases run (`Preset::phases`).

### The scene-driven graph

A graph holds every pass its pipeline can use. Each frame it schedules only its members: before a frame it asks every pass `RenderPass::is_member(&mut SceneContent)`. A pass with content-dependent work answers from the scene, usually `SceneContent::holds_rows(key)`, whether a buffer has a live row (read back without waiting). A dormant pass is not prepared or executed and holds no graph textures. It frees its content resources in `on_leave`. A resize keeps the graph and reallocates its textures in place.

### Views

A frame renders its primary view and the captures features ask for (`helio_core::view`). A pass that renders views returns `true` from `RenderPass::renders_views`. At that pass boundary the graph calls its `render_views` with a `ViewContext`, and `ViewContext::render_view` runs a view graph: the running graph's own nodes, parameters and wires, less what a view must not run. Nodes marked `once_per_frame` run once for the frame, and views read their outputs. Nodes marked `main_only` (screen stages: media, anti-aliasing, overlays) are left out. `ViewBudget` bounds view depth and count. A drawer reads the view's facts (winding, clip) from `helio_frame_api::view` when it builds. A planar reflection is a capture.

### Coordinate spaces and portals

A portal is not a view. It is a rigid map between coordinate spaces, drawn in the frame's own G-buffer.

- The renderer owns the frame's coordinate-space table (slot 0 the frame's own space, then the host's spaces, current and previous frame, both relative to this frame's origin), published as `helio_core::frame_values::COORDINATE_SPACES` and `COORDINATE_SPACES_PREV`. Every kind's culling and drawers place an instance through its space.
- World positions are f64 (`Camera::eye`). Each frame renders about an origin the renderer picks near the camera (`Renderer::origin_for`), and pass rows are relative to it.
- A portals plugin publishes its chains through its own api crate. Each drawer draws its content through them. The pixels a chain draws carry its remap (`helio_frame_api::lighting::VIEW_REMAPS`), so lighting and decals take them back to their own world.

## 4. Building a renderer

A host makes a `RendererConfig`, hands `RendererBuilder` the SceneDB GPU mirror and a pipeline, builds the renderer and calls `Renderer::render(&camera, &target)` once a frame.

```rust,no_run
use helio::{HelioGraphicsContext, Renderer, RendererBuilder, RendererConfig, SceneDbHandle};
use helio_feature_api::FeatureSet;
use helio_presets::Preset;

fn renderer(
    graphics: &mut HelioGraphicsContext<'_>,
    scene_db: SceneDbHandle,
    plugin_features: &FeatureSet,
    width: u32,
    height: u32,
) -> helio::Result<Renderer> {
    let config = RendererConfig::new(width, height, graphics.surface_config.format);
    RendererBuilder::new(config, scene_db)
        .with_graph(Preset::Deferred.with_features(plugin_features))
        .build_with_graphics_context(graphics)
}
```

Without the plugins' features nothing draws into the preset's phases, and its lighting model resolves to the spine's unlit stand-in (with one warning naming the missing model). Scenes of meshes, lights and materials are the plugins' examples in Pulsar-Native.

## 5. Build and test

The recipes are in the [`justfile`](justfile):

```sh
just ci      # fmt-check, layer gate, check, clippy, nextest
just arch    # the layer gate and the file access gate (Python 3.11+)
just co-change   # how often a change to one unit also changed others
```

Helio's own examples need no plugin:

```sh
cargo run -p examples --bin simple_graph   # a custom one-pass graph: a spinning test cube
cargo run -p examples --bin debug_shapes   # the facade's debug draw
```

`simple_graph` builds its graph with `RendererBuilder::with_pass_build_context` and draws with no scene content. `debug_shapes` draws lines, spheres, boxes, cones, cylinders, tori and frustums through the renderer's debug draw.

The wasm runner is `helio-wasm`. The web and Android demos are scenes of meshes, so they live in Plugin_Meshes (`plugins/vendor/meshes/web-demos` and `android-demos` in Pulsar-Native).

## 6. Further reading

- [`AGENTS.md`](AGENTS.md): the rules every change follows, and the key commands.
- The [`helio-architecture` skill](.agents/skills/helio-architecture/SKILL.md): the steps for any change to Helio or a plugin's rendering (read, find the owner, design note, invariants, verify).
- [`docs/custom-render-pass.md`](docs/custom-render-pass.md): writing a pass and putting it in a pipeline.
- [`docs/architecture/rendering.md`](docs/architecture/rendering.md): how the frame is lit, from ray streams to upscaling. Start with "The frame today".
- [`docs/architecture/typed-bindings.md`](docs/architecture/typed-bindings.md): ports, columns and what the graph does with them.
- [`docs/architecture/layered-rewrite.md`](docs/architecture/layered-rewrite.md): layers, rules, buffer contracts and why this shape.
- [`docs/architecture/plugin-migration.md`](docs/architecture/plugin-migration.md): every object kind is a plugin, what Helio is, the plugin table and the "As built" notes per phase.
- [`docs/local-exposure.md`](docs/local-exposure.md): exposure, film settings and the tone curve.
- [`docs/shader-hot-reload.md`](docs/shader-hot-reload.md): editing shaders while the app runs.
- [`docs/xr_application_integration.md`](docs/xr_application_integration.md): OpenXR.
- [`docs/architecture/static-graph-performance.md`](docs/architecture/static-graph-performance.md): a plan, not built.
- [Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native): the engine and editor, and the plugins at `plugins/vendor/`.
- [Far-Beyond-Pulsar/Plugins](https://github.com/Far-Beyond-Pulsar/Plugins): the plugins registry.

## License

Helio is MIT licensed. Copyright 2026 Tristan Poland. See [LICENSE](LICENSE) for the full text.
