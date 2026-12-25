# Typed pass bindings

Status: **core built** (section 12): `helio-core` binds by handle only. Nothing that depends on it is converted.
Written against Helio `2b404b18` and the Pulsar-Native checkout that pins it. Per the user's decision (2026-12-24)
the rework is designed at the size the renderer needs, and no upstream is pulled into Pulsar-Native or any
submodule while it is built.

## 0. Decisions (user, 2026-12-24)

These override anything below that says otherwise.

1. Types match on format and size, plus meaning tags only for **depth, velocity, surface IDs and history**
   (`Tag`). Buffers and values stay nominal (4.1).
2. A required input whose producer is inactive or off that frame gets a **blank stand-in**; the pass is **not
   skipped**. A warning is filed in the Problems panel (`pulsar_findings`, `.agents/PROBLEMS.md`), deduplicated:
   published only when the set of missing inputs changes. Replaces 5.4's third rule and trade-off 3.
3. Open drafts by others that overlap: build on local branches, push nothing.
4. Old `.rendergraph` files are converted **and rewritten on load**. The original is kept in
   `.pulsar/trash/rendergraph-v1/` under a declared limit (`.agents/DISK_USAGE.md`). Graphs served from plugin
   folders are read-only and never rewritten. Replaces 9.3's "written on the next save" and trade-off 9.
5. Wiring by name happens only when bindings are **written** (adding a node, presets, code-built graphs,
   migration). Build and execute never match by name.
6. Secondary views and captures **follow the user's wiring**, in this change. Replaces 6.3's preset-made view
   graphs and trade-off 7.

Later the same day, replacing earlier text and the provisional choices:

7. A required input with **no producer and no obvious blank** turns the pass **off** with a warning. An input with
   an obvious blank (a texture, a buffer, a value whose contract says so) still gets the blank and a warning.
8. Drawing into or modifying a column nothing wrote is normal: it starts cleared, no warning, no error.
9. Row buffers match on layout id and size.
10. A pass the user's graph removes is removed from captures too.
11. **No pass is found by its Rust type**, by hosts and tests either: everything goes through graph ports or
    settings (section 12, "Hosts and tests").
12. The unused reflected by-name shader binding path is deleted.
13. Reflection captures use the user's actual graph at no real extra cost: the same nodes, parameters and wires,
    less what a view must not run, decided by what each node declares (section 12, "View graphs").

Column identity is **(name, type)**.

## 1. Goal

- A pass declares typed input and output **ports**, saying which inputs are optional.
- A render graph has **columns**: named, typed buffers. A column's identity is **(name, type)**.
- The `.rendergraph` says which column each port is bound to. The user may bind an input to any column whose type
  the port accepts, or unbind an optional one.
- At build, Helio type-checks every binding and hands each pass **handles**. `execute` uses only handles.
- Nothing is found by name after the graph is built. The by-name path is deleted, not kept beside the new one.

## 2. What exists today

| Mechanism | Where | How it finds things |
|---|---|---|
| `reads()` / `writes()` / `declare_resources` | `helio-core` `traits.rs`, `graph/resource.rs` | by name; reads carry no type |
| `ResourceRegistry` (per frame) | `helio-core` `registry.rs` | `HashMap<&str, Box<slot>>` plus a `HashMap<String, BindingResource>` projection; value type checked by `type_name` string at each access |
| `publish`, `publish_group`, `publish_frame_inputs`, `FrameInputPublisher` | passes, materials | writes into the registry by name |
| `GraphTexturePool::get_view(name)`, `AttachmentSlot::Named` | passes, attachments | by name |
| `lease_buffer(name, ..)` | stream consumers | lifetime from the declared name |
| `SceneBufferProjection::get(BufferKey)`, `holds_rows`, `BufferContract::resolve` | about every plugin | linear search by key, inside passes |
| `PayloadContract` (scene and view payloads) | `scene_rays`, `editor_markers`, portals, counts | by key, inside passes |
| `FrameDemands` | `frame_demands.rs` | producer asks "did anyone demand this name" |
| `graph.find_pass::<T>()` during node builds | occlusion cull (Hi-Z sampler), foliage finisher, impostor/trace nodes | by type: one pass reaching into another |
| `BuildEnv::shared::<T>()` | about 140 sites | by type: both build-time negotiation and runtime `Arc` hand-offs between passes |
| Name chains at build | `color::current/advance`, `publish_glare`, `claim_specular_layer`, `media::publish*`, `REACTIVE_MASK` | a `&'static str` passed from node to node |
| Reflected bind groups | `declare_bindings`, `reflected_shader` | shader variable name to resource name. No pass outside `helio-core` implements it |
| Probe and pin records | `helio-graph-asset` `probe.rs`, `GraphAsset::pins` | builds every pass on a device to discover pins, then records them in files |
| View graphs | `graph/execution.rs` | `registry.inherit()`, `remove(name)` for view-local ones, `seeds: &[(&str, view)]` |

Two facts matter for migration:

1. At runtime, data wires only order the graph. **Binding is by name regardless of wires**, so an input that looks
   unwired in a file is still bound.
2. Lifetime analysis takes a name's format from its **first** write (`resources.entry(..).or_insert`). One name is
   one allocation.

## 3. How others do it (AAA note)

| Technique | How it works | Cost / where it breaks | Ours |
|---|---|---|---|
| Pass parameter struct of resource handles | one struct per pass gives lifetime, barriers and shader binding | handles are wired in code; not user-editable | same handle model, plus the wiring is data |
| Virtual handles with a blackboard | setup returns handles, execute resolves them; a type-keyed board carries them between passes | the board is a hidden global lookup | no board: the file is the wiring |
| Handles with a separate usage builder | a pass declares each use on a builder and keeps the handles itself | declaration and execution data are two lists | one declaration yields both |
| Resources found by type | no named slots at all | two buffers of one type cannot be told apart | type plus a user-named column |
| Shader/material graphs | typed pins, a wire is legal by type | types too coarse ("texture") let shaders fail later | the port type is what the pipeline layout is built from |

Scaling: build is O(ports x columns), frame work is O(columns written), a lookup is an array index. Nothing scales
with scene size.

Owner and layer: the column and port model is `helio-core` (graph layer); registration in `helio-feature-api`;
frame columns in `helio-frame-api`; each kind's columns in its api crate; files, binding and migration in
`helio-graph-asset`; editor UI in `render_bps`. It cannot live higher than core because `execute` consumes it.

## 4. Types

### 4.1 Column type (concrete; part of identity)

```rust
pub enum ColumnType {
    Texture { format: Format, dim: Dim, layers: Layers, extent: Extent, samples: u32, mips: Mips, life: Life },
    Buffer  { element: Layout, life: Life },        // size is a runtime fact, not identity
    Value   { id: &'static str, size: u32, align: u32 }, // a Rust value: bindings table, TLAS, shared state
}
```

- `format`: an exact `wgpu::TextureFormat`, or a symbolic one set by a renderer setting (`SceneColor`). Depth
  formats are their own class.
- `extent`: `Internal`, `Output`, `Internal/N`, `Output/N`, `Absolute(w,h)`, or `Owned` (the producer sizes it,
  e.g. a shadow atlas).
- `layers`: `One`, `Fixed(n)`, or `Setting` (cascade counts), so a setting change does not change identity.
- `life`: `Frame` (recycled, aliasable) or `Retained` (survives frames).
- `Layout { id, stride }`: a **nominal** row layout declared by the contract's api crate
  (`helio.decals.row`, 112 B). Two rows of equal size are different types. Built from today's
  `BufferContract<R>`, which already owns key and stride.
- Ids are plain strings and sizes, never `TypeId`, and there are no statics: the model must survive plugins built
  as separate DLLs (`.agents/BUILD_LESSONS.md`).

Usage flags are **not** identity: an allocation's usage is the union of what its bound ports need.

### 4.2 Port type (a requirement; what a column must satisfy)

```rust
pub struct PortType {
    access: Access,          // Sampled | StorageRead | StorageWrite | StorageReadWrite
                             // | ColorAttachment | DepthAttachment | Uniform | CopySrc | CopyDst | Cpu
    sample: SampleClass,     // FloatFilterable | FloatUnfilterable | Depth | Uint | Sint
    format: FormatRule,      // Exact(f) | AnyOfClass       (storage and attachments are always Exact)
    dim: Dim, multisampled: bool,
    extent: ExtentRule,      // Exact | SameAsAttachments | Any
    element: Option<Layout>, // buffers
    encoding: Option<&'static str>, // see trade-off 1
}
```

A binding is legal when the column satisfies the port:

- sample class, dimension and multisampling match (what a wgpu bind group layout would reject);
- storage and attachment ports need the exact format (what a pipeline would reject);
- `textureLoad` at screen pixels is declared as `ExtentRule::Exact`, so a half-resolution column is refused;
  samplers by UV declare `Any`;
- buffers need the same nominal layout; values the same id, size and alignment.

Graph-level checks that a per-port test cannot see (today nothing checks them, and a free rewiring makes them
reachable):

- one pass may not bind one column to two ports with conflicting usage (sampled and storage or attachment),
  except through an `modify` port that declares it;
- all attachments of a render pass have one extent and sample count;
- a column read as previous-frame and written by the same pass is double-buffered;
- an exact-format writer and reader of one column agree.

**The declaration is what the shader sees.** `PortType` generates the pass's `BindGroupLayoutEntry` and colour
target (`ports.layout_entry(h, binding, stages)`), so a port cannot claim more than the pipeline accepts. A test
reflects every pass's WGSL with naga and compares it with the ports for passes that write layouts by hand.

This is **structural** for textures: any column of matching type connects, as the user asked, even when the
meaning differs (emissive into a normal input, both `rgba16float`). See trade-off 1.

### 4.3 Columns

```rust
pub struct ColumnDecl { name: String, ty: ColumnType, source: Source }
pub enum Source {
    Passes,                  // written by graph passes
    Host,                    // the renderer: target, depth, camera, environment, guides, coordinate spaces
    Publisher,               // a FrameInputPublisher (material table)
    Scene(BufferKey),        // a SceneDB GPU buffer
    Payload(&'static str),   // a scene or view payload (TLAS, editor markers, portal views)
    Requester,               // a view graph: the parent's column, or a seed of the view request
}
```

**Same name, different type means two unrelated resources**: separate slots, allocations, histories and demand
bits. A write to one is never seen by a reader of the other. Names are labels for the user, for defaults and for
debugging (GPU labels carry `name : type`).

A column may have several writers (the G-buffer drawers, the scene colour). A reader gets the value left by the
last writer before it in execution order; a **previous** binding gets last frame's final value and makes the
column `Retained`. This is exactly today's Get/Set rule, made the only rule.

Groups (`write_group`, `ViewGroup<4>`, `publish_group`) are deleted: the G-buffer is eight columns. A port
**bundle** (a Rust struct of ports) declares them together and the editor may draw it as one collapsible row.

## 5. The pass author API

### 5.1 What is fine today and stays

- `RenderPass`'s lifecycle: `prepare`, `execute`, `render_pass_descriptor*`, `is_member`, `on_leave`,
  `on_resize`, `needs_frame`, `settling_frames`, debug views, hooks.
- `Feature` / `FeatureRegistrar`, placement (`in_slot`, `drawer`, order), `once_per_frame`, `editor_only`,
  `swappable`/`swap_group`, unsupported reasons, markers.
- `BuildEnv::setting::<T>()` for feature settings.
- `BufferContract` / `PayloadContract` as the owners of row and payload ABIs.
- `ParamDesc` as data (only how it is declared changes).

### 5.2 What changes

The duplicated lists today: resource names in `declare_resources`, again in `reads()`/`writes()`, again as
`ResourceKey` reads in `execute` (with a `match .. None => return` each), SceneDB keys again in `scene_buffers`,
again in `is_member`, `prepare` and `execute`, bind-group layout types written by hand, and pins discovered by a
GPU probe.

One function declares and returns the handles. It is run at registration (to get the pins and parameters) and at
build (to get the handles). No macro, no second list:

```rust
pub trait Ports: Sized {
    fn declare(io: &mut Io<'_>) -> Self;   // no device; may read parameters
}

registrar.pass("decal", "Geometry: Decals", "Projects decals into the G-buffer.")
    .drawer(Phase::GBuffer, 100)
    .with_ports::<DecalPorts>() // its pins and parameters; the node's build still adds the pass
```

`Io` has one method per intent: `read`, `optional`, `maybe`, `previous`, `write`, `modify` (read and write one
column), `draw` (attachment), `contribute` (several writers, the graph clears for the first member), `forward`
(an output that may be its input's view; `may_forward` for one the pass makes itself), `scene`, `host`, `payload`, `value`, and `toggle`/`int`/`float`/
`choice`, which return the parameter's value. `bypass(input, output)` says what a disabled node leaves behind.

Handles are `Copy` indices: `Tex`, `Depth`, `Buf<R>`, `Val<T>`, wrapped by `Opt<_>` for optional inputs with no
stand-in. A pipeline layout entry comes from the handle, so the type is written once.

The editor derives everything from the same declaration: pins (label, type, optional, previous), the default
column name of each port (from the contract), parameters and their widgets. Nothing needs a device, so the
**probe and pin records are deleted**. Rule: ports may depend on parameters only, never on the device or settings
(a port a device cannot use is declared and left unbound).

### 5.3 Decals, before and after

Before (`plugins/vendor/decals/feature/src/lib.rs`, abridged):

```rust
fn scene_buffers(&self) -> &'static [&'static str] { &["decals"] }
fn is_member(&mut self, scene: &mut SceneContent<'_>) -> bool { scene.holds_rows("decals") }
fn declare_resources(&self, b: &mut ResourceBuilder) {
    b.read(gbuffer::GROUP); b.read(gbuffer::SURFACE); b.read(gbuffer::EXTRA);
    b.read(depth::DEPTH);   b.read(helio_mats::MATERIAL_TEXTURES);
}
fn writes(&self) -> &'static [&'static str] { &[gbuffer::GROUP] }
fn prepare(&mut self, ctx: &PrepareContext) -> Result<()> {
    self.decal_count = ctx.scene_buffers.get(BufferKey::of("decals")).map_or(0, |d| /* rows */);
}
fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
    let gb = match ctx.registry.read::<ViewGroup<'_, 4>>(ResourceKey::new(gbuffer::GROUP), self.name()) {
        Some(g) => g, None => return Ok(()) };
    let surface = match ctx.registry.read::<&wgpu::TextureView>(ResourceKey::new(gbuffer::SURFACE), self.name()) {
        Some(v) => v, None => return Ok(()) };
    /* the same again for `extra` and the material table */
    let remaps = ctx.registry.get::<&wgpu::Buffer>(ResourceKey::new(lighting::VIEW_REMAPS))
        .unwrap_or(&self.no_remaps);        // never declared: invisible to the graph and the editor
    let decals = ctx.scene_buffers.get(BufferKey::of("decals"))
        .map(|h| &h.buffer).unwrap_or(&self.fallback_decals);
}
```

After:

```rust
#[derive(Clone, Copy)]
struct DecalPorts {
    surface: GBufferModify,          // frame-api bundle: albedo, normal, orm, emissive
    tags: Tex, extra: Tex, depth: Depth,
    materials: Val<MaterialTable>,
    remaps: Buf<ViewRemap>,          // optional: the graph's empty buffer when unbound
    decals: Buf<DecalRow>,
}

impl Ports for DecalPorts {
    fn declare(io: &mut Io<'_>) -> Self {
        Self {
            surface:   GBufferModify::declare(io),
            tags:      io.read(gbuffer::SURFACE),
            extra:     io.read(gbuffer::EXTRA),
            depth:     io.read(depth::DEPTH),
            materials: io.read(helio_mats::MATERIAL_TABLE),
            remaps:    io.optional(lighting::VIEW_REMAPS, StandIn::Empty),
            decals:    io.scene(DECALS),
        }
    }
}

fn is_member(&mut self, scene: &mut SceneContent<'_>) -> bool { scene.holds_rows(self.io.decals) }
fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
    let [albedo, normal, orm, emissive] = ctx.views(self.io.surface);
    let decals = ctx.buffer(self.io.decals);
    let remaps = ctx.buffer(self.io.remaps);
    /* bind and dispatch: no Option matching, no private fallback buffers */
}
```

`fallback_decals`, `no_remaps`, `scene_buffers`, `declare_resources`, `writes`, the empty `publish` and the four
early returns go.

### 5.4 Absent values

- **Optional, unbound or unwritten this frame:** the port's stand-in (the graph owns one per type), or `None` for
  `Opt<_>`. Kind-specific stand-ins (sky tables) stay in their contract's api crate and are registered as the
  contract's stand-in.
- **Required, no producer this frame** (unbound, or its writers are off): the pass reads a blank of the port's type
  (zero texels, so reversed-Z depth is "nothing there"; an empty buffer; the contract's default value) and a
  warning is filed; a value whose contract has no blank turns the pass off instead (decision 7).
- **Required, read as current before the only pass that writes it:** a build error naming node and port.

### 5.5 Runtime hand-offs between passes

`env.shared` `Arc`s and `find_pass` that carry runtime state (shadow dirty buffers, impostor state, stored wind,
row budgets, the Hi-Z sampler, VG run offers) become **value ports** with graph lifetime: the producer offers,
the consumer reads, the editor shows the pin, and a missing producer is an unbound port instead of a silent
`Default`. `shared` stays only for build-time negotiation (which passes a node adds).

### 5.6 Build-time services that add hidden passes

History reprojection, the denoiser, air light and sampling are added by their first reader
(`history::request`, `denoise::filter`). They keep that shape and return **handles** to internal columns, which
the requesting pass stores. Internal columns are not user-bindable and are shown read-only.

Build-time name chains become declared port roles:

| Today | After |
|---|---|
| `color::current/advance` | ports `color: modify/forward` of the `scene_color` chain role |
| `publish_glare` | the tone map's optional `glare` input |
| `claim_specular_layer` (`layer0..N`), `media::publish*`, air light readers, direct visibility | **variadic** ports: a list of columns of one contract, bound in the file |
| `publish_alias` + view aliasing | `io.forward(out, input)`; `ctx.forward()` sets the slot, lifetime follows |
| `REACTIVE_MASK` + `on_schedule` | `io.contribute(..)`; `ctx.load_op(h)` is clear for the first member writer |
| `FrameDemands` names | `ctx.demand(input)` before the frame, `ctx.demanded(output)` in the producer: a bit per column |
| depth draw signature fold | a `contribute` value column |

## 6. Build and frame

### 6.1 Resolution

1. Load the asset (migrating v1, section 9), expand sections.
2. Run each node's `declare` with its parameters.
3. Resolve every binding to a column; check types (4.2), single definition per `(name, type)`, required inputs,
   usage conflicts, extents, order (no reader before the only writer unless `previous`), and routing to the frame.
4. Apply `bypass` for disabled nodes (and, for a game, editor-only nodes).
5. Run node builds with a `Bindings` that yields handles. Code graphs, hidden passes and view graphs use the same
   type and the same checks.
6. Allocate columns: lifetime and aliasing analysis as today, keyed by column index; usage from bound ports.

A binding error is a `Diagnostic` with node and port; the renderer shows the status screen as for any graph that
does not build.

### 6.2 What a frame costs

The graph keeps `slots: Vec<Slot>`, one per column:

- reset written bits: O(columns);
- write graph textures, host values and publisher values into their slots by index;
- scene and payload columns: the graph caches each column's index in the projection and searches by key again only
  when the projection's structure changes (buffers can be recreated or appear late). No pass searches;
- `ctx.view(h)`: bounds-checked index and an enum tag;
- a producer that owns its resource calls `ctx.publish(h, &view)`: one slot write;
- a view graph copies the requester's slots through a table made at its build.

No hashing, no string compare, no `type_name` compare, no `Box` per slot per frame (today's registry has all
four; not measured, so no speed claim).

### 6.3 Secondary views and hosts

- Columns of `once_per_frame` nodes are frame scope: a view graph binds them to `Requester`. Everything else is
  its own. This replaces `inherit` plus `remove(view_local)`.
- View seeds are typed: `ViewRequest::seeds: &[(Seed, &TextureView)]`, a seed being a contract
  (`color::SCENE_COLOR`), resolved to a slot when the view graph is built.
- Hosts get handles once per built graph (`graph.host(lighting::ENVIRONMENT)`) and write them each frame.
- View graphs are cut from the graph the renderer runs (`view_bindings`): the view's nodes keep their bindings
  and a column none of them writes comes from the requester. A node the preset's view has and the user's graph
  does not is not in the view (decision 6).
- Shader hot reload compares port declarations and bindings; a swapped pass gets the same handles.

## 7. Every lookup, and where it goes

| Lookup | Becomes |
|---|---|
| `builder.read/write_*`, `reads()`, `writes()`, `scene_buffers()` | port declarations |
| `registry.get/read`, `texture_view`, `buffer`, `sampler`, `view_group`, `contains` | `ctx.view/buffer/value(h)` |
| `registry.write*`, `publish`, `publish_frame_inputs` | `ctx.publish(h, ..)` |
| `publish_group`, `write_group` | port bundles |
| `resource_pool.get_view(_2d)/get_texture` | handles (`ctx.view_2d`, `ctx.texture`) |
| `AttachmentSlot::Named` | `AttachmentSlot::Port(h)` |
| `lease_buffer(name)` | `lease_buffer(h)` |
| `SceneBufferProjection::get`, `holds_rows`, `resolve` | scene columns (the graph resolves) |
| scene and view payloads | payload columns |
| `FrameInputPublisher` writes, `declare_external_input`, `import_resource` | `Publisher`, `Host`, `Requester` sources |
| `host.<name>`, `scenedb.<key>`, `core.external` nodes | host/scene columns listed in the editor; the nodes go |
| `core.texture`, `core.depth`, `core.persistent_*` | stay: nodes whose output port declares a column from parameters |
| `find_pass` (nodes, hosts, tests), `shared` runtime state | value ports, offered handles |
| `declare_bindings`, `reflected_shader`, registry binding projection | deleted (no user) |
| frame demands | per-column bits |

### Not made by a graph pass

Target, depth and camera (host columns; `ctx.target`/`ctx.camera` fields stay, `ctx.depth` becomes a port),
environment, coordinate spaces and guides (host), the material table (publisher), SceneDB buffers, TLAS and other
payloads, view seeds and requester columns, persistent resource nodes, pass-owned resources (published by
handle). All map.

### Stays name- or type-keyed, outside passes

- SceneDB and payload keys are the identity of data produced outside Helio; the graph resolves each once.
- Persistent-state inheritance across rebuilds matches columns by `(name, type)` inside the graph.
- Tools (VRAM map, inspector, debug capture, tests) may enumerate `graph.columns()` and pick by name.
- Hosts and tests reach a pass only through the handles it offers (decision 11).

## 8. Absent producers and disabled plugins

- A **disabled plugin's** nodes are unregistered and marked absent, as today. A file naming one still fails with
  `missing node (plugin disabled)`; shipped pipelines are generated for the enabled plugins and never name one.
- Ports of other nodes that took that plugin's columns are unbound there: optional ones use stand-ins, required
  ones are build errors. Contracts live in api crates, which are linked whether or not the plugin is enabled.
- A column with no writer is legal only if every reader is optional.
- A node with `enabled: false` applies its `bypass`, so chains (scene colour) stay whole without rewriting the
  file. `without_editor_only` reduces to the same mechanism.

## 9. Files

### 9.1 Format 2

```json
{
  "format_version": 2,
  "columns": [
    { "id": "c1", "name": "pre_aa", "type": "tex2d<scene_color, internal>" },
    { "id": "c2", "name": "gbuffer_albedo", "type": "tex2d<rgba8unorm, internal>" },
    { "id": "c3", "name": "decals", "type": "buf<helio.decals.row:112>" }
  ],
  "nodes": [
    { "id": "decal", "kind": "helio.pass.decal", "params": {},
      "inputs":  { "decals": "c3", "history": { "column": "c1", "previous": true } },
      "outputs": { "albedo": "c2" } }
  ],
  "connections": [ "flow wires only" ]
}
```

- `(name, type)` is unique. A `modify` port has one binding, listed under `outputs`. A port the file leaves out
  is wired by default when the graph is built (9.2), so hidden passes of a node and publisher columns (the
  material table) need no record; the column id `""` keeps a port disconnected. A list input saves an array of
  column ids. Where a column comes from (host, scene, payload, publisher) is the ports' declaration, not the file's.
- A node's records bind every pass it adds, hidden ones included, by port label. A node that builds nothing
  (disabled, unsupported) is bypassed: what read its output reads the input it names.
- A node that builds one of several passes (the project's anti-aliasing: TSR or FXAA) has every choice's pins, so
  the file holds a column for each. What is bound to a column no built pass makes takes the column of its name that
  one does make, port by port, where the port accepts it; the others are wired by default.
- The stored type is a record, like today's pin record: the producer's live declaration wins. If a plugin changes
  a format, the column takes the new type when its name is unambiguous, and consumers are checked again.
- Removed: data wires, Get/Set nodes, host/SceneDB source nodes, `pins`, section ports other than flow.
  Sections remain as grouping.
- The build key includes bindings and column types.

### 9.2 Default binding

One function, `bind_defaults(asset, registry)`: for each unbound port, take the column its contract names, of an
accepted type, from the latest earlier writer; else host or scene; else (previous ports) any writer; else leave it.
Chain-role ports take the chain's current head. It **writes a binding table**; the compiler reads only the table.
It is used when the editor adds a node, when presets generate shipped and view graphs, by code-built graphs
(explicit call), and by migration. It is the one place matching by contract happens (trade-off 4).

### 9.3 Migration of v1

Runs on load in `helio-graph-asset` (editor, engine registration, packager, game), before anything else. There is
no v1 build path.

1. Expand sections and compute the v1 plan order with v1's rules.
2. Write that order as the flow chain, so dropping data wires cannot reorder.
3. For each node in order and each port, map the v1 resource name (kept on the port as `was("..")` where it
   differs) and bind by **v1 runtime semantics**: the latest earlier writer of that name; otherwise a later writer
   (previous); otherwise host or scene; otherwise unbound. Unwired inputs are bound too, because they are today.
4. Get/Set nodes (`tex:pre_aa`) and `scenedb.<key>` / `host.<name>` nodes become column references and go away.
5. **A name reused across types:** one column per `(name, type)`, and each reader binds to the latest earlier
   writer of that name whose type it accepts. v1 gave one allocation with the first writer's format, so where the
   difference was only extent or layers, the split can change what renders: migration reports a finding naming the
   column, both types and every reader.
6. Sections keep their nodes; their data ports disappear.

Shipped pipelines are regenerated, not migrated. Project copies are rewritten as v2 when loaded (decision 4),
keeping the original; the packager writes v2; a read-only mount is only converted in memory. A file naming a disabled plugin's node cannot be migrated until the plugin is
enabled (its ports are unknown) and is left untouched.

**Fixtures before any code changes:** dump, from the current build, `(pass, resource) -> producer pass` for every
shipped pipeline and for chain, wired, Get/Set, sectioned and name-reuse fixtures. Migration and `bind_defaults`
are tested against those dumps.

## 10. Editor

- **Columns panel** (replaces Buffers): every column as `name` with its type, searchable; rename in one place;
  writers and readers listed.
- An input pin has a picker of the columns its type accepts that are available at that point, plus **None** when
  optional. Dragging a wire from an output to an input does the same thing; wires are a drawing of bindings.
- An output pin has a column name. Typing the name of an existing column of the same type writes into it. The same
  name with a different type **makes a new column**, shown with its type so the two are not confused.
- Pin shapes follow the column type; the tooltip shows the full signature and why a column is refused.
- Get/Set nodes become chips on the pins. Auto layout, sections, collaboration (`editor/sharing.rs`) and compile
  diagnostics move to the column model.

## 11. Gates

1. **Deletion is the first gate:** `ResourceRegistry`, `ResourceKey`, `reads`/`writes`/`scene_buffers`/
   `publish*` and `get_view(&str)` do not exist and node builds cannot reach `find_pass`, so code using them does
   not compile.
2. A source scan in `just arch` (Helio) and beside `one_owner` (Pulsar, all plugins): fails on those identifiers,
   on `BufferKey::of` in a `feature` crate outside a contract, and on a public `&str` parameter in `PassContext`,
   `PrepareContext` or the graph's view getters. No exception list.
3. **Scrambled names:** rename every column of each shipped graph to random strings. The pass list, binding
   table, allocations and rendered frames are identical. Any hidden lookup fails this.
4. Type tests: every pass's ports against naga reflection of its WGSL; a generated mutation test binds every port
   to every column, and each binding the checker accepts must create its bind group and pipeline without a wgpu
   validation error.
5. Migration goldens (9.3), `graph_parity`, `plugin_pass_lists`, `render_acceptance`, `just render-regress`.

## 12. Conversion

### As built: core (`feat/typed-bindings`)

`helio-core` binds by handle only; the by-name path is deleted, so **no crate that depends on it builds** until
converted.

| Built | Where (`helio-core/src`) |
|---|---|
| Column and port types, `PortType::accepts` | `graph/ports/ty.rs` |
| `Ports`, `Io` (every port kind, parameters), `Contract<K>`, `Port<K>`, `Opt<K>` | `graph/ports/io.rs` |
| `Bindings`, `bind_defaults`, `check`, `run_set`, `needs_clear`, `apply_bypass`, `view_bindings` + `ViewPolicy` | `graph/ports/bind.rs` |
| Slots, `PassRead`, `PassIo`, `PortReads`, `Demands` | `graph/slots.rs` |
| `set_bindings`, `from_requester`, `nodes`, `columns`, `stand_ins`, host access, blanks, the run set | `graph/binding.rs` |
| Lifetime, aliasing, allocation and leases by `ColumnId` | `graph/resource_lifetime.rs`, `resource.rs`, `transient_pool.rs` |
| `RenderPass::{ports, offer, publish, declare_frame_demands, on_schedule(port)}` | `traits.rs` |
| `DescriptorContext`, ports on every pass context | `context.rs` |
| `EditorGuides`, `DEPTH_DRAW_SIGNATURE`, `ENVIRONMENT` contracts | `frame_values.rs`, `render_environment.rs` |

Deleted: `registry.rs`, `resource_keys.rs`, `frame_demands.rs`, `graph/routing.rs`, `ResourceBuilder`,
`reads`/`writes`/`scene_buffers`/`publish_group`/`publish_frame_inputs`, `AttachmentSlot::Named`,
`find_pass*`/`pass_index_of`, `declare_external_input`, `import_resource`, `set_frame_work`,
`execute_with_registry`, `pass_declaration`/`pass_resources`, the reflected by-name binding path
(`declare_bindings`, `reflected_shader`, `BindingOverrideBuilder`, `create_reflected_*`), and the write-group and
external-input tests.

`helio-core/tests/wgsl_validation.rs` moved to `helio/tests/`: it needs pass crates, which do not build until
converted. It runs again after batch A.

**Baseline** (release, before any of this): `plugin_pass_lists` passed (with `PRESET_SNAPSHOT_OUT`, about 13 min),
`render_acceptance` 45 passed, 3 ignored. The render regression suite was not run.

### What the graph does each frame

A pass is **off** when a required input has no producer and its column has no blank (decision 7); the graph logs a
warning and reports it in `RenderGraph::stand_ins()`. A pass with a missing input that has a blank runs and reads
it. A `modify`/`draw` column whose producers are all off is cleared before the first writer, with no warning (graph
textures that can be render attachments). The run set is decided again only when the presence of a host, scene,
payload or publisher column changes, or the members do.

A pass that is not a member of the frame (nothing for it to do) is bypassed like an absent one: later members take
each link it would have replaced as it was before it (`apply_bypass` over the table whenever the members change).

The frame's depth is the renderer's: a `depth` column some pass takes from the host is never allocated by the
graph, whoever draws into it. Every other column a pass writes through a graph port is the graph's.

A node's pins are unique by label on each side: an input and an output may share one (a service's published value
and its own reader).

### Hosts and tests (no `find_pass`)

| Need | Use |
|---|---|
| Control or watch a pass (stats, toggles, a debug handle) | the pass declares `io.offer("stats", STATS)` and publishes it in `offer`; the host calls `graph.offered(STATS) -> Option<Arc<T>>` once per built graph |
| A setting that changes what a pass does | a node parameter (`io.toggle`/`int`/`float`/`choice`) or `BuildEnv::setting` |
| Feed a frame value | `let h = graph.host(ENVIRONMENT)`; `graph.set_value(h, v)` (also `set_view`, `set_texture`, `set_buffer`) |
| Read what a pass made | `graph.value(h)`, `view_of`, `texture_of`, `buffer_of` |
| "Is pass X in this graph" | `graph.nodes()` (ids and ports), or `graph.host(CONTRACT).is_some()` |
| All columns (VRAM map, inspector, capture) | `graph.columns()` |

Handles and offered values belong to one column table. A change of the pass list (`add_pass_live`,
`replace_pass_at`, a layer setting, the scene colour format) builds it again: resolve and set them again.

### View graphs from the user's asset (decision 13)

A view graph is the running graph's own nodes, parameters and wires, less what a view must not run. Each node says
which where it is registered:

| `ViewPolicy` | For | In a view |
|---|---|---|
| `PerView` (default) | geometry, lighting, anything seen from the camera | its own instance |
| `Shared` | `once_per_frame` work (streaming, simulation, shadow maps) | not run; its columns come from the requester |
| `MainOnly` | screen, temporal, overlay and media stages | not run; consumers read the input it bypasses to |

```rust
let nodes: Vec<Node> = named.iter().map(|(id, ports)| Node { id, ports }).collect(); // graph.nodes()
let view = view_bindings(&table, &nodes, &policies);
// Build the passes of `view.nodes`, in order, then:
graph.set_bindings(view.bindings);
```

A code-built view graph says it column by column: `graph.from_requester(FRAME_TABLE)` before `lock`. A view takes
from its requester only columns marked so (and host columns, `target` and `depth` excepted, which the request
gives); publisher values reach it through the view graph's own publishers. A `MainOnly` node with a required output
must declare `io.bypass(input, output)`, or its consumers see no producer. A capture stays a separate instance per
`ViewRequest::key`. Seeds are typed: `seeds: &[(color::SCENE_COLOR, &texture, &view)]`.

For shipped graphs a capture should run the same passes as `view_graphs_for` composes today; batch A checks that
against `plugin_pass_lists`.

### Recipe for one crate

A compiling, running version of this is `helio-core/tests/pass_recipe.rs`.

```rust
// api crate: one const per column.
pub const DECALS: BufferContract<DecalRow> = BufferContract::new("decals");
pub const ALBEDO: Contract<Texture> =
    Contract::texture("gbuffer_albedo", TextureType::internal(wgpu::TextureFormat::Rgba8Unorm));
pub const REMAPS: Contract<Value<Vec<u32>>> =
    Contract::<Value<Vec<u32>>>::value("view_remaps", "helio.view_remaps").with_blank();
pub const STATS: Contract<Value<DecalStats>> =
    Contract::<Value<DecalStats>>::value("decal_stats", "helio.decal_stats");

// feature crate.
#[derive(Clone, Copy)]
struct DecalPorts {
    albedo: Port<Texture>,
    decals: Port<Buffer>,
    remaps: Opt<Value<Vec<u32>>>,
    stats: Port<Value<DecalStats>>,
}

impl Ports for DecalPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            albedo: io.draw("albedo", ALBEDO),
            decals: io.scene(DECALS),
            remaps: io.maybe("remaps", REMAPS),
            stats: io.offer("stats", STATS),
        }
    }
}

// In `new`: let (decls, io) = DecalPorts::declared(params);   // params: saved values, or Vec::new()

impl RenderPass for DecalPass {
    fn ports(&self) -> &[PortDecl] { &self.decls }

    fn offer(&self, ports: &mut PassIo<'_>) {                   // once per built graph
        ports.publish(self.io.stats, DecalStats::default());
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<()> {
        self.rows = ctx.rows(self.io.decals).map_or(0, |r| (r.buffer.size() / r.row_bytes.max(1)) as u32);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let decals: wgpu::Buffer = ctx.buffer(self.io.decals);
        let remaps: Option<Arc<Vec<u32>>> = ctx.try_value(self.io.remaps);
        let load = ctx.load_op(self.io.albedo, wgpu::Color::BLACK);
        let view = ctx.view(self.io.albedo);
        // bind and record
        Ok(())
    }
}
```

`PortReads` (import it) gives `view`, `view_2d`, `texture`, `try_view`, `buffer`, `try_buffer`, `rows`, `value`,
`try_value`, `written`, `demanded`, `load_op` on `PrepareContext`, `PassContext`, `DescriptorContext`,
`ViewContext`, `PassRead` and `PassIo`. These return owned clones; `ctx.ports.read()` (execute) or `ctx.ports`
(prepare, descriptor) gives borrowing access and the list readers `views`, `buffers`, `values`.

Other pieces:

```rust
io.write("out", OUT, Access::StorageWrite)        // graph-allocated texture
io.publish("atlas", ATLAS)                         // the pass's own resource; in `publish` or `execute`:
ports.publish_view(h, &view); ports.publish_buffer(h, &buf); ports.publish(h, value)   // PassIo
ctx.publish_view(h, &view); ctx.publish_buffer(h, &buf); ctx.publish_value(h, value)   // PassContext
let out = io.forward("out", OUT, input, Access::ColorAttachment); ctx.forward(out, input);
io.entry("layer", LAYER) / io.list("layers", LAYER)     // variadic: ctx.ports.read().views(h)
io.host("env", ENVIRONMENT) / io.host_target("depth", host::DEPTH) / io.host_write("target", host::TARGET)
io.payload(SCENE_TLAS)                                  // Opt<Value<T>>
let rows = ctx.lease_buffer(h, "rows", size); ctx.publish_buffer(h, &rows);
ColorAttachmentIntent::new(AttachmentSlot::Port(h), load, store).resolve(ctx)          // in the descriptor
fn declare_frame_demands(&mut self, _: &PrepareContext, d: &mut Demands<'_>) { d.demand(self.io.velocity) }
fn on_schedule(&mut self, written_before: &dyn Fn(usize) -> bool) { .. written_before(self.io.mask.index()) }
fn build_gpu_render_bundle(&mut self, device: &wgpu::Device, ports: PassRead<'_>) -> Option<wgpu::RenderBundle>
fn render_pass_descriptor<'a>(&'a self, ctx: &DescriptorContext<'a>, storage: &'a mut RenderFrameStorage) -> ..
```

Steps:

1. For each pass write the ports struct: one `io` call per name in the old `declare_resources`, `reads`, `writes`,
   `scene_buffers` and per `registry` lookup in `execute` or `prepare`, including ones never declared. The label is
   the old resource name unless two ports would share it. Labels are unique per pass.
2. Required or optional: an `execute` path that returned early on `None` is `read` (the graph blanks it or turns
   the pass off); one with a fallback is `optional` (silent blank) or `maybe` (the pass branches). Delete the
   fallback buffer or texture and the early return. A `Value` contract gets `with_blank()` only when its default is
   a correct "nothing" (an empty table); otherwise requiring it turns the pass off.
3. A name both read and written is `modify` (or `draw` for an attachment, `contribute` for one of several
   writers). A read of last frame's value is `previous`. A pass that only reads a name a later pass writes must say
   `previous`, or the graph reports `NoWriter`.
4. Access and type come from the WGSL and the bind group layout, not from the old declaration. The graph allocates
   only 2D and 2D array textures; publish anything else. An input sampled by UV calls `io.any_extent()` after it.
5. A new column used by more than this crate gets its `Contract` const in the owning api crate. Two instances of
   one pass that offer handles need two contracts (one column holds one value).
6. Registration (after step R): the builder takes the ports, declares the `ViewPolicy`, and replaces runtime
   `env.shared` hand-offs and `find_pass` with value ports. A rebuild that reused GPU state found through
   `find_pass` uses `inherit_persistent_state`.
7. Hosts, tests and examples of the crate: the table under "Hosts and tests". A test that reached a pass to read a
   counter makes the pass `offer` it. A `feature.rs` that asked "is X already added" uses the builder's own
   knowledge (step R), not the graph's passes.
8. A node that can be disabled or left out of a view and has consumers declares `io.bypass`.
9. Do not touch another crate. Report a missing contract instead of adding a local copy.

### Batches

Agents edit without building; one integrator builds. Core (step 1) is done.

**Done** (built and tested with `-p`):

| Step | State |
|---|---|
| Passes | `hiz`, `media-composite`, `ssr`, `fxaa`, `gtao`, `planar-reflection`, `air-light`, `light-tree`, `selection-outline`, `buffer-view`, `debug-overlay`, `editor-markers`, `status-screen`, `perf-overlay`, `reference`. `denoise` and its tests, `history`, `tsr`, `postprocess` |
| A (part): `helio-spine`, `helio` | See "Hosts as built" below. `helio-presets` is not converted |
| R: `helio-feature-api` | `NodeDescriptor::with_ports::<P>()` gives pins (`ports(params)`) and parameters; the pin type system (`pins.rs`, `NodePins`, probes, data-only and alternative inputs) is deleted; `once_per_frame` / `main_only` set a `ViewPolicy` |
| F: `helio-frame-api` | key consts are `Contract`s; G-buffer is eight columns with `GBufferTargets` / `GBufferReads` bundles; streams and light batches declare port bundles (`declare_owner`, `declare_tracer` / `declare_answerer`, `declare_reader`); samplers declare through `SamplerBinder::declare` and `LightEvaluation::declare`; `host_input` is deleted (`Io::host`) |

**F as built.**

| Piece | Now |
|---|---|
| Media | `GRID` (chain value: grid and parameters), `LAYER` (a list value, one a node), `FRONT`, `SURFACE` and `OPENING` textures. `join_soft`, `join_layer`, `join_surface` and `composite` keep only who is in the composite, by scene rows |
| Screen stages | `FrameNode` marks the `Media`, `Resolved`, `Canvas`, `Display` and `Output` slots and the `Transparent`, `Overlay` and `SelectionMask` phases `main_only`; `once_per_frame` wins. Unslotted screen nodes (FXAA, debug overlay) say so themselves |
| Pins checked | `NodeDescriptor::run` refuses a pass port the node did not declare. Passes added inside `NodeBuild::hidden` (build-time services; a node's private stages) are exempt. Declared pins depend on params only |
| Ray transmission | `rays::RAY_TRANSMISSION` is a buffer contract the renderer sets; `SceneRays::buffers` is keyed by contract |
| Tile counts | `diagnostics::TILE_COUNTS`; `TileCounter` is the tile size only |

Core additions since the first pass: `Io::host_maybe` (a host input a pass branches on, no warning), `Io::read_as`
(an input with another usage, e.g. copy source), `Bindings::unwired` (an input the user disconnected, which
default wiring leaves alone), a chain input with no earlier link is not wired to a later writer, the frame depth
is a host column when no pass writes it, a graph texture with a mip chain has `COPY_DST`, and
`RenderGraph::set_origin` / `pass_states` (per pass: the node that added it, its timing name, and whether it ran,
is off and why, or is not a member).

**Hosts as built** (`helio`, `helio-spine`).

| Was | Now |
|---|---|
| `Renderer::find_pass` / `find_pass_mut` / `replace_graph_pass` | Deleted. An upscaler's settings go through `graph.offered(helio_frame_api::upscale::CONTROL)`; post-process custom params through `helio_pass_postprocess::CONTROL`; post settings are the `POST_SETTINGS` column |
| Frame values written to a registry | `set_frame_columns`: `ENVIRONMENT`, `EDITOR_GUIDES`, `COORDINATE_SPACES` / `_PREV`, `FULL_RES_DEPTH`, and each `SceneRays` buffer under its contract (cleared with `RenderGraph::clear_host` when a frame has none). Depth is the `depth` host column `execute` takes |
| `RenderGraph::routing_issues` | Deleted with the by-name routing check. A new graph logs `validate_dependencies` errors and "no pass writes the output" (`helio::wiring`) |
| `DebugDrawPass` reading names | `DebugScenePorts` (editor overlay in the lit image, against scene depth) or `DebugOutputPorts` |
| Multiview depth array (never selected: XR draws each eye mono) | Deleted |

**Shared pieces the plugin conversions asked for.** `Renderer::{offered, view_of, buffer_of}` (in place of
`find_pass`); `NodeDescriptor::with_declare(Fn(&mut Io))`; `Contract<Buffer>::with_blank_size(bytes)` for a reader
whose binding is a fixed-size array (`VIEW_REMAPS`); `rays::radiance_cache::{FRAME, SLOTS, ENTRIES}` are buffer
contracts. A port that reads a column only its own pass writes is left unbound unless it asks for `previous`.

### As built: chain contracts

`Contract::chain()` marks an image each pass replaces (`color::SCENE_COLOR`, name `pre_aa`). An input or modify
port takes the latest link written before its node; every output after the first writes a new column
`name#node`. It replaces `color::current` / `advance` / `alias`.

`DIRECTIONAL_VISIBILITY` and `DIRECTIONAL_VISIBILITY_LIGHTS` are chains too: each kind of occluder reads the term
before it and publishes its own. A published chain output has no bypass, so a gated-off later publisher leaves its
link unwritten.

**Wait for R and F** (every remaining crate depends on one of them):

| Batch | Crates | Also waits for |
|---|---|---|
| A presets | `helio-presets` (view graphs from `view_bindings`; host inputs gone; the material table's `Slot::Prepare`; `find_pass` in `tests/graph_parity.rs` and `scene_driven_graph.rs`), then `helio_dylib`, `examples`, `helio-wasm` | G0 (presets builds on graph assets) |
| G0 graph files | `helio-graph-asset` v2 (serialize `Bindings.lists` and `unwired` too), validate, compile (a node's saved bindings apply to every pass the node adds, hidden ones included), v1 migration; delete `probe.rs`, `buffers.rs`, `routing.rs`, pin records | |
| D lights and materials | `plugins/vendor/lights/{api,feature/*}`, `materials/{.,api,feature}`; first of the plugins | A |
| E meshes raster | `meshes/{api,feature/gbuffer,forward,shadow,shadow-dirty,object-batch,indirect-dispatch,occlusion-cull,instance-sets,transparent}` | D |
| F2 meshes VG and rays | `meshes/feature/{vg,vg-bvh,vg-cull,vg-raster,vg-shade,rays,impostor}`, `meshes/web-demos` | D, E |
| G gi, sky, fog, water | | D |
| H foliage, voxel, particles | | D, E |
| I small plugins | `cables`, `portals`, `sprites`, `lens`, `post`, `view_icons`, `neural_fluids`, `light2d`, `bake`, `ui_editor`, `decals` | D |
| J hosts | `engine_backend` (`find_pass` in `frame_steps.rs` and `renderer.rs`, rewrite-on-load, stand-in findings), `default_pipelines`, `render_bps`, `one_owner`, the gates of section 11 | G0 |

`find_pass` callers to convert (core and `helio` are done): `engine_backend`
`frame_steps.rs`, `renderer.rs`; feature builds in `meshes/impostor`, `meshes/occlusion-cull`,
`foliage/gbuffer`, `helio-pass-debug-overlay`; and tests and examples, mostly `voxel`, `gi`, `meshes`, `water`,
`sprites`, `fog`, `denoise`.

### Size

A text scan before core was converted: about 2,250 lookup or declaration sites in 233 source files and about 670
in 142 test and example files (matches, so approximate). About 23 plugin repositories need a change and a pin.

## 13. Open work by others that overlaps

Listed 2026-12-24 with `gh`; none of these branches was touched. 82 of the files this conversion edits are
changed by open PRs.

| PR | Author | Overlapping files | Main ones |
|---|---|---|---|
| Helio 474 (draft) | Tuafo | 23 | frame-api history/lighting/rays, TSR, history, denoise |
| Helio 481 (draft) | Tuafo | 6 | sun transmittance, media composite |
| Helio 477 (draft) | Tuafo | 4 | frame-api lighting, media composite |
| Helio 480 (draft) | Tuafo | 1 | `graph/pipeline_cache.rs` |
| Voxel 40, 39 (draft), 24 (tristanpoland), 21 (CatzPop) | | 10, 2, 1, 0 | chunk pass, feature.rs |
| Lights 46, 49 (draft) | Tuafo | 8, 2 | deferred, direct, shadows |
| Meshes 139 (draft) | Tuafo | 5 | rays, transparent |
| Water 46 (draft) | Tuafo | 5 | feature lib, transmission |
| GI 25, 26 (draft) | Tuafo | 4, 3 | gather, reflections, cache |
| Sky 40, 38, 39 (draft) | Tuafo | 3, 3, 1 | atmosphere, clouds |
| RenderGraph 5 | Tuafo | 3 | render_bps tests, sharing |
| Foliage 44, Lens 17, Post 20 (draft), NeuralFluids 16 | Tuafo | 1, 1, 1, 2 | |
| Pulsar-Native 2632, 2627, 2634 (draft) | Tuafo | 4, 2, 1 | `helio_renderer/renderer.rs`, `frame_steps.rs` |

Also local and not in a PR: `plugins/vendor/render_bps` in this checkout (branch `feat/table-editor`) has
uncommitted work: `buffers_panel.rs`, `collapse.rs`, `profile.rs`, `sections_panel.rs` and `theme.rs` staged as
deleted and `document.rs` modified. These are the files the editor step rewrites; settle that work first.

## 14. Trade-offs

Decided: section 0.

Made while building core, open to change:

1. **An unbound required port is not a build error**: it is a missing producer (decision 7). Only a read before the
   only writer, a type the port refuses, a sample-and-write conflict and unequal attachments fail the build.
2. **The graph clears only its own textures** that can be render attachments. A `modify` of a storage-only texture or
   of a pass-owned buffer whose producer is off reads a blank and what it writes is not kept.
3. **The graph allocates only 2D and 2D array textures**; cube and 3D columns are published by their pass.
4. **One column, one offered handle:** two instances of a pass need two contracts.
5. **A change of the pass list rebuilds the column table**, so hosts resolve handles again.
6. **Publisher values are not copied into views**: a view graph registers its own publishers, as it builds its own
   passes.

## 15. Not verified

- All plugins under `plugins/vendor` are reported converted by their authors but have never been compiled. Open
  shared items from them: `helio_light_api::SHADOW_ATLAS_WORK` (a value contract the shadow atlas pass offers),
  probe handles the GI passes offer for the voxel tests, the `helio.pass.voxel_capture` node in the shipped
  pipelines and `plugins/installed/tests/default_pipelines.rs`, and the installed tests' and examples' calls to
  removed APIs (`find_pass`, `build_order_declarations`, `LensFlarePass::new_hdr`, `OUTPUT_KEY`).
- The crates listed as done build and pass their tests (release). No whole frame of a real pipeline has been
  rendered with the new graph, nothing was measured, and neither the render acceptance tests nor the regression
  suite ran: they need `helio-presets`, `helio-graph-asset`, the plugins and the engine.
- `helio-graph-asset`, `helio-presets`, `engine_backend` and every plugin do not build.
- Debug-profile GPU tests that create a `SceneGpuStore` crash with an access violation in this checkout; the same
  tests pass in release. Cause not found.
- `runtime_statics` fails on `shader/hot.rs`, `shader/reuse.rs` and `helio-settings`, which this branch does not
  change. `agx_lut_matches_catmull_rom_and_stays_monotone` fails on an unchanged file.
- The layer gate reports one new kind name: `GBufferMaterial` in `helio-frame-api` (rename with its users in the
  lights plugin).
- `compile.rs` calls `set_origin` but has not been built.
- `helio-graph-asset/src/v2.rs` was written before core changed and does not serialize list bindings.
- Counts are text matches, not a compile-driven inventory.
- Whether any current previous-frame read hits an aliased transient; the baseline dump should check it.
- Whether any project outside this repository has a `.rendergraph` that reuses a name across types.
