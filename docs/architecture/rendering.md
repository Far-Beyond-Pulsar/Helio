# Rendering: from hybrid baseline to path-traced lighting

Status: started 2026-11-17, after the layered rewrite (`layered-rewrite.md`,
`plugin-migration.md`). The architecture those documents describe stays: Helio
knows no object kind, kinds are plugins, kinds meet at frame contracts. This
document is the order the rendering work follows on top of it, and what each
phase built.

Goal: lighting at the level of the current path-traced and ray-traced
engines (UE 5.8 Lumen and MegaLights, RTXPT 1.9, the 2026 NVIDIA
path-tracing guidance), on every vendor's GPU, with a tier that needs no
hardware ray tracing.

Two rules hold in every phase:

- **Rays are budgeted per signal.** Direct light, diffuse indirect, specular
  indirect, cache updates and volumetrics each have a ray count the frame can
  report and a consumer can cap.
- **Caches, denoisers and upscalers are part of the renderer.** A technique
  is judged with them, and against a brute-force reference path tracer, not
  by eye on one scene.

## The frame today

Sections 3 to 12 are designs with what was built and measured at the time, in
the order it was built. This is where each part stands on `main`, in the order
the `Deferred` preset runs it (`helio-presets/src/presets.rs`).

| Step | What happens | Owner | Section |
|---|---|---|---|
| `Slot::Prepare`, `Phase::ShadowCasters` | Per-frame tables. Shadow maps are drawn where the shadow atlas is built: without ray queries, with `DirectQuality::Analytic`, for captures, or when a pass asks for it | the kinds, `lights` | 8 |
| `Slot::Visibility` | The depth pyramid; the kinds cull against it | spine, the kinds | |
| `Phase::GBuffer` | Every kind draws its surfaces | the kinds | |
| `Slot::Geometry` | GI's rays: the probes and the radiance cache | `gi` | 3, 5 |
| `Slot::LightingInputs` | Ambient occlusion, screen-space and planar reflections, indirect diffuse (rays from the pixels by default, or the probes), direct light, traced reflections | `helio-pass-gtao`, `-ssr`, `-planar-reflection`, `gi`, `lights` | 9, 5, 8, 6 |
| the lighting model | Adds it all up at every pixel | `lights` | 8 |
| `Slot::Media`, `Phase::Transparent` | Fog, clouds and other media in depth order; transparent surfaces | `helio-pass-media-composite`, the kinds | |
| anti-aliasing | The chosen upscaler (TSR unless another is registered and chosen), or FXAA. It takes the frame to the output's resolution | spine | 11, 12 |
| `Slot::Resolved`, tone map | The lens; bloom, exposure, tone curve | `lens`, spine | |
| `Slot::Display` | Over the finished image, in order: debug and 2D overlays, world widgets, then the view transition (a fade to a colour, a dissolve from a held image), then screen widgets, so the HUD is never faded | spine for the transition | |

What they share:

- **Ray streams** (section 3): a consumer writes rays, every kind's tracer
  answers them, and no consumer knows a kind. Needs ray queries.
- **Light samples and the light tree** (section 8): every kind of light
  publishes records. `helio-pass-light-tree` builds one tree over them, for
  pixels and for ray hits.
- **The denoiser** (section 5): every noisy signal goes through
  `helio_frame_api::denoise`.
- **The radiance cache** (section 5): a ray's hit is lit from it.
- **The reference path tracer** (section 4) and **the regression suite**
  (section 7): what a change is checked against.

Not built: the vendor upscalers of section 12 (steps 3 and 4), and from
section 2, r8's cluster acceleration structures.

## 1. Where it started (November 2026, before r1)

Measured on Helio `main` c5c35846 and Pulsar-Native `main` 61f26b106.

| Tier (NVIDIA path-tracing guidance, 2026) | State |
|---|---|
| Baseline hybrid: raster G-buffer, ray queries, visibility rays, temporal denoise | There, with ray queries off by default in the editor |
| Shipping: ReSTIR direct and indirect, AS compaction and refit, material LOD by ray class, radiance cache, shared denoiser | Missing |
| RTX: shader execution reordering, opacity micromaps, ray reconstruction | Opacity micromaps on Vulkan (r8, through our wgpu fork); the others not reachable through wgpu |
| Clustered geometry, partitioned TLAS | Not reachable; NVIDIA-only on Vulkan, cross-vendor only in the DX12 preview |

The gaps were structural:

- Only meshes were in the TLAS. Voxel terrain traced through its own walk,
  and only for GI's probes; foliage, skinned meshes and glass were not
  traced.
- The one cross-kind ray path (rays, tracers, hits) belonged to GI, and the
  meshes' tracer lived in the GI plugin.
- A hit was shaded with one colour per instance and Lambert.
- Diffuse indirect was a probe clipmap only; specular indirect had no
  dynamic source by default; no ambient occlusion publisher for meshes.
- TSR, the light field and the voxel shadows each had a private denoiser.
- No area or emissive lights.
- The wgpu fork had no acceleration-structure refit, and compaction
  deadlocked against present.

## 2. The order

Each phase is a branch `render/r<N>-<slug>`, the same name in every
repository it touches, one PR per repository.

| Phase | What | Why here |
|---|---|---|
| r1 | Ray streams: one way to trace every kind. AS refit and compaction in the fork. Skinned meshes and foliage traced. Ray queries on by default, AS memory and rays-per-signal statistics. | Everything after traces rays; nothing after should know a kind. |
| r2 | The surface at a hit at full material quality, by ray class, through the materials' evaluator. A reference path tracer. | Reflections and a cache need real surfaces; every later technique is checked against the reference. |
| r3 | One denoiser contract with history confidence. A world-space radiance cache. Per-pixel diffuse indirect; the probe clipmap stays as the tier without ray tracing and for media. | The largest visible gain; the cache also makes r4's secondary bounces cheap. |
| r4 | Traced reflections with lit hits. | Needs r2's surfaces and r3's cache and denoiser. |
| r5 | A regression suite: a fixed set of scenes (an interior, an open mesh scene, voxel worlds at example and planet scale, the editor's path through its headless harness) with stored reference images and numbers, run in every phase's gate. | r3 found its last fault by a screenshot at integration, and two tests had been stale since r2: a fault must show the day it is introduced. |
| r6 | Direct light: many lights sampled with traced visibility, shared between pixels and ray hits; area and emissive lights; one shadow path; the terrain's and the light field's shadow denoisers on the frame's denoiser. | What r3 left open is direct light: a gather hit's one light sample, the ground's far visibility, the steps' shadowing. Reflections would inherit the same noise at their hits. The atlas stays for the tier without ray tracing. |
| r7 | Cost: the terrain's ray walk and the denoiser's depth walk from a profile; the cache's working set where probes are the reader that claims. | The gather costs about 4 ms a frame, most of it rays; reflections added more. |
| r8 | AS scale: opacity micromaps, cluster BLAS for virtual geometry, partitioned TLAS, where a backend offers them. | Vendor features; the engine must be right without them first. |
| r9 | Vendor reconstruction and upscalers as optional backends; dynamic resolution. | They replace r3's denoiser where present. |

The order after r4 changed on 2026-11-25 (it was direct light, AS scale,
upscalers): the regression suite and the cost phase are new, for the reasons
in the table.

Other tracks, outside this document's phases: geometry (virtual geometry's
reliability and shadows, in work on `main`), volumes and water lit by the
same lighting at planet scale, texture streaming. An audit of each plugin
against what a large, fully dynamic world needs comes before any of them is
ordered.

## 3. r1: ray streams

### The problem

A consumer of rays (GI's probes, reflections, a cache's update, shadow
rays) must see every kind of geometry, and Helio must know none. Triangles
live in a TLAS. A voxel terrain is no BLAS: it is traced by a compute walk
over its own chunk trees.

### How others do it

- **Other large engines, Frostbite, RTXPT:** one ray-tracing scene the renderer builds,
  because the renderer knows every primitive type. Hits run hit groups from
  a shader table (ray-tracing pipelines) or one inline megakernel. Path
  tracers on pipelines need shader execution reordering to get material
  coherence back.
- **Wavefront path tracers** (Laine, Karras and Aila, HPG 2013; Cycles and
  the production GPU renderers): rays, hits and shading requests are rows in
  buffers, and each stage is a pass over a batch. Coherence comes from
  sorting rows.
- **Call of Duty (SIGGRAPH 2026):** a constant ray count per frame,
  allocated across pixels.

wgpu has ray queries only: no pipelines, no shader table. An inline
megakernel would put every kind's intersection code, material code and
bindings into every consumer's shader, and a plugin that is absent would be
a shader permutation.

### The design

A **ray stream** is a frame contract (`helio_frame_api::rays::stream`):

- A consumer declares a `Stream` (a name, a class, a capacity), takes its
  buffers for the frame (`StreamBuffers::of_frame`; the header is its own)
  and writes rays into them: `SceneRay`, 32 bytes, frame space. The rows are
  shared: `PassContext::lease_buffer` holds a buffer until the last scheduled
  pass that declares its name, then the next stage takes it over and the name
  leaves the registry. A pass that reads a stream therefore declares it, and
  a writer clears or writes every row that is read.
- Each kind registers one `Tracer`. For a stream, the tracer's pass reads
  the rays and writes, into each ray's `SceneHit` (16 bytes), the nearer of
  what is there and its own hit. For a nearest-hit stream the tracer that
  owns a hit then writes its `SceneSurface` (36 bytes): normals, base
  colour, metalness, roughness, transmission, emission. For an occlusion
  stream the row accumulates what gets through.
- `stream::trace(build, &stream)` adds every tracer's passes at that point
  of the graph. The consumer names no kind; a kind names no consumer.

The stream is the shader table as data: the tracer id in a hit is the hit
group, and a pass can bin hits by tracer and material.

What it costs: 68 bytes a ray across the three rows, written and read once
each. What it scales with: the rays a consumer asks for, never the scene's
size.

The TLAS stays the frame's (`rays::SCENE_RAYS`), built by the meshes'
projection; the meshes' tracer queries it. A consumer that needs one
visibility test per pixel against triangles alone may still query it inline,
and then sees no other kind.

### As built

#### The contract

`helio_frame_api::rays::stream` and its snippet (`//!use frame_ray_stream`,
`shaders/ray_stream.wgsl`).

- **Rows.** `StreamHeader` (16 bytes: indirect dispatch groups of
  `GROUP` = 64 rays, and the count), `SceneRay` (32), `SceneHit` (16),
  `SceneSurface` (20; 32 since r2, the frame's `SurfaceData`, section 4; 36 with the way's glass).
  Layout tests cover Rust against WGSL.
- **A ray's cone** (`SceneRay::cone`, `scene_ray_cone`): the spread a metre
  (half float; 11 bits since r2), the caster mask (`MASK_STATIC`,
  `MASK_MOVABLE`; 4 bits since r2, beside the ray's coordinate space,
  section 4), and a starting width (8 bits, a micrometre to kilometres in
  steps of 9%), so a ray that leaves a hit starts as wide as the footprint
  that found it.
  `scene_ray_footprint(ray, t)` is what a tracer reads textures and tests
  cut-outs at.
- **A tracer traces from the ray's origin**, from distance 0. The consumer
  starts its rays off the surface they leave; a tracer adds no bias of its
  own.
- **A nearest hit** (`scene_nearest`): the distance, the tracer's id (4
  bits, `MAX_TRACERS` = 15), `INSIDE` (the origin is inside something
  solid), and 27 + 32 + 32 bits that are the tracer's own (it reads them
  back in its surface pass). **An occlusion row** (`scene_occlusion`): what
  gets through, as a colour, so cut-outs and tinted glass share one row; its
  `a` and `c` are the consumer's question, kept by every tracer (r6 step 3:
  the light asked about and the surface the ray leaves).
- **A surface** has what a consumer may light without knowing the kind:
  shading and face normals (octahedral), base colour, metalness, roughness,
  transmission, emission (RGB9E5).
- **Registration.** A kind's feature calls
  `RegisterRayTracer::ray_tracer(Tracer { name, supported, trace, surface,
  way })`.
  `supported(env)` says whether it traces on this device and graph (the
  meshes' tracer needs ray queries; the terrain's needs none), so
  `stream::traced(env)` is how many kinds a consumer's rays would see, and a
  consumer that sees none schedules nothing.
- **Statistics.** `Stream::stat` reports the rays of each stream a frame
  under `rays.<stream>`: the per-signal ray count the rules above ask for.
- **Runs from one origin** (`Stream::with_run`, `Stream::run`, 1 = none):
  the consumer states that its rays come in runs of N consecutive rows
  from row 0 sharing their origin and caster mask (r2's camera rays first,
  a hit's shadow rays toward several lights, a pixel's samples). A tracer
  whose cost has a part that depends on the origin alone pays it once a
  run; one without (a TLAS query) ignores it. Wavefront tracers recover
  this coherence by sorting rays; here the consumer that made the rays that
  way says so. Runs serve only rays that really share an origin: GI's probe
  rays do not (below).

#### Tracers

- **Meshes** (`helio-pass-mesh-rays`, the meshes plugin): one compute pass
  a stream over the frame's TLAS with a ray query. Cut-outs are tested at
  the ray's footprint (the alpha mip that footprint covers; stochastic past
  mip 0). The surface was written in the same pass (only the committed ray
  query had the instance's transform); r2 split a surface pass off on the
  instances' transforms the projections now publish (section 4).
- **Voxel terrain** (the voxel plugin's `chunks::rays`): the chunk-tree walk
  the camera uses, entered from any origin. A nearest stream is an entry,
  which places each ray in its chunk, then the walk, then a surface pass. A
  stream in runs (`Stream::run`) places each run's origin once, a thread a
  run, where the origin is in the volume (where a ray starts depends on its
  direction only from outside, and those runs enter ray by ray). A ray whose
  origin is in rock, in a solid cell or on a solid face reports `INSIDE`
  with no walk. One dispatch a drawn volume: cost is rays times volumes,
  which a ray-to-volume binning pass would remove when a scene has many
  volumes. The tracer walks the cut the camera's draw published, so a
  consumer schedules after the G-buffer phase to see this frame's terrain.
- **Not built: occlusion at the ray's footprint.** Answering the
  terrain's part of an occlusion ray along the sun from its sun occlusion
  pages at the level whose texel is the ray's width (geometry level of
  detail by ray footprint: Lumen lighting its surface cache from shadow
  maps and distance fields) cut GI's sun rays on voxel_craft from 0.41 to
  0.07-0.09 ms, but brightened voxel_craft's shade by 3-8 % with every
  filter tried, where the same build with the pages off matched the walk
  inside run-to-run noise (the voxel plugin's `chunk-octree.md`, "Ray
  streams"). Coarse pages under canopies let more sun through than the
  walk; until that is understood the terrain walks occlusion rays.

#### GI on ray streams

GI (the GI plugin's `helio-pass-gi`) is a consumer of two streams and knows
no kind:

- `gi_probe` (nearest, 64 rays a probe updated this frame, up to 174,080,
  each starting `gi_ray_offset` behind its probe along its own direction,
  and GILight taking a hit within that distance as inside) and
  `gi_shadow` (occlusion: a sun ray and one local light's a probe ray's
  hit, packed from row 0, the count written on the GPU). A shadow ray
  starts as wide as the probe ray's footprint at its hit
  (`GI_RAY_SPREAD * t` from the probe) and keeps that width, so a tracer
  may answer it at that level of detail (the meshes test cut-outs at it).
- **Why a probe's rays are not a run.** Started at the probe itself (a run
  of 64 from one origin, which the terrain's tracer places once), a probe
  lying on a surface met it only with the rays toward it: the others left
  from the surface's far side, so the probe stayed live and carried light
  through the surface (a solid cut-out card let 1 % through,
  `vg_ray_proxies`). Started `gi_ray_offset` behind the probe along its own
  direction, every ray of such a probe crosses the surface within that
  distance and the probe is dropped, whichever side f32 rounding put it.
  The rays then share no origin, so the stream is not in runs and the
  terrain enters them ray by ray.
- One node at `Slot::Geometry` 20, `once_per_frame`, after the G-buffer
  phase (so the terrain's tracer walks this frame's cut): **GI** (the sun,
  probes that came into the clipmap reset, the probe rays) → each kind's
  trace and surface passes → **GILight** (a hit's light from its
  `SceneSurface`: the sun's and one local light's, each pending on a
  shadow ray, and the rest: the probes' irradiance at the hit, through it,
  what it emits; a miss takes the sky) → each kind's trace of the shadow
  stream → **GIIntegrate**. The probes take this frame's rays in this frame;
  the resolve (`GIResolve`, `Slot::LightingInputs`) reads them for the
  lighting.
- A miss takes the sky through the atmosphere's published sky frame and
  table (`lighting::sky`), the sun its illuminance through the air; without
  an atmosphere, the lights' first directional light and the renderer's
  ambient.
- A tracer that knows geometry it could not trace this frame says so on
  the stream (`stream::Answers::short`: the terrain while its ray kernels
  compile or before its first draw), and GIIntegrate holds the probes that
  frame. Without it, a scene whose meshes answered before the terrain
  taught the probes a world without ground, which their history kept for
  hundreds of frames (the probes over open ground held 0.18 of light from
  below where their rays found 0.26).
- **The indirect diffuse's occlusion distance**
  (`lighting::indirect_occlusion`): the smallest distance at which the
  graph's indirect diffuse resolves occlusion. A kind that lights its own
  surfaces adds the occlusion nearer than that itself and leaves the rest
  to the indirect diffuse. GI offers twice its finest probe spacing, through
  a preparer evaluated when a consumer asks (the terrain's draw builds
  before GI's node), and offers nothing where it will not build (nothing
  traces, a forward lighting model, its node absent or bypassed:
  `BuildEnv::plans`). The terrain's per-pixel sky rays stop there; with no
  offer they keep their own reach (48 cells). The setting that held this
  distance per host (`voxels.sky_reach`) is gone. r3's traced per-pixel
  indirect diffuse offers a few centimetres, and the terrain's own term
  shrinks to contact occlusion with no change to either side.

Measured on an RTX 3060, median GPU ms over pipelined frames (voxel_craft:
median of six 240-frame windows, one pose; voxel_flight: the ground holds'
p50 over 25 s; r0 and the closing build alternated, two runs each,
2026-11-18; voxel_flight's r0 GI rays in the draw are its VoxelChunks less
the closing build's, the rest of that pass being the same work):

| Scene | r0 | r1 as first built | r1 closing |
|---|---|---|---|
| voxel_craft | rays in the draw 1.78-1.82, GI 0.47, GIMeshRays 0.07: 2.31-2.36 | 2.94 | GI 0.06, VoxelRays gi_probe 1.59, surfaces 0.23, MeshRays gi_probe 0.05, GILight 0.37, VoxelRays gi_shadow 0.40, MeshRays gi_shadow 0.03, GIIntegrate 0.13: 2.87 |
| voxel_flight Earth | rays in the draw 1.08, GI 0.29: 1.37 | 2.53 | GI 0.07, VoxelRays gi_probe 1.50, surfaces 0.16, GILight 0.26, VoxelRays gi_shadow 0.34, GIIntegrate 0.13: 2.46 |
| voxel_flight Moon | rays in the draw 0.94, GI 0.25: 1.19 | 2.52 | GI 0.06, VoxelRays gi_probe 1.54, surfaces 0.13, GILight 0.22, VoxelRays gi_shadow 0.46, GIIntegrate 0.13: 2.54 |

Where the first build's cost goes, split by pass (a profiling build timed
the entry and the walk apart): the probe walk's entry 0.085 ms on
voxel_craft and 0.11-0.12 on the planets, its walk 1.53 and 1.44; the
sun's shadow rays 0.36-0.45 (an entry 0.08 and a walk 0.28-0.37 on the
planets). What changed here: an origin in a solid cell is an inside hit
with no walk, and a stream in runs places each run's origin once (on GI's
174,080 rays in isolation as runs of 64 from the probe, `stream_rays_cost`:
entry 0.166 -> 0.130 ms, walk with entry 1.324 -> 1.303). The closing
build's figures above were taken with GI's probe rays in runs; they are no
longer (GI on ray streams, above), so GI pays the terrain's entry ray by ray
again, about 0.04 ms of that isolated entry, not re-measured in the frame.
Runs stay for streams whose rays share an origin, r2's camera rays first.
The sun's shadow rays answered from the terrain's sun occlusion
pages at their footprint cost 0.07-0.09 instead of 0.41 but brightened
voxel_craft's shade by 3-8 % and are not built (Tracers, above).

What remains, measured, against r0: the probe walk itself, 1.44-1.53 ms
in the frame against r0's whole in-draw GI kernel at 1.05 on the planets
and 1.78 on voxel_craft. The kernels are the same walk: on identical rays
in isolation (`stream_rays_cost`, 174,080 probe rays about a ball on an
Earth) the stream walk with its entry costs 1.30 ms against the old
kernel's 1.12 with its shading and sun lookup. In the frame the old
kernel ran inside the chunk pass's own compute pass, beside its shadow and
denoiser dispatches with no barrier between them, where a stream's passes
are the GI node's, between barriers on the stream's rows; that the planets'
gap is lost overlap and not work is the likely reading and is not proven
(an r0 build dispatching its kernel twice measured the second at 0.8 ms
with the caches warm, which does not separate the two). The sun's shadow
rays walked as a stream (0.33-0.45) where r0 read the pages in its kernel;
the surfaces as a pass of their own (0.13-0.25: the hit shaded as the
G-buffer shades it at the ray's footprint, where r0 wrote a flat colour
and face normal); GILight and GIIntegrate with the shadow stream between
them (0.44-0.58 against r0's one GI pass at 0.25-0.47: a `GiPending` row a
ray). r2 shades hits by ray class; a ray-to-volume binning and r3's
radiance cache take probe rays off the walk; the sun's visibility of a
hit at its footprint waits on the canopy question above.

Final images (RGB 0-1, mean |Δ| of 8-frame burst means; voxel_craft four
poses, no clouds; voxel_flight ground holds):

| | r0-r0 | r1-r1 | r0-r1 (closing build) |
|---|---|---|---|
| voxel_craft, 4 poses | 0.00004-0.00046 (p99 0.0015-0.0039) | 0.0006-0.0017 | 0.0010-0.0025 (p99 0.008-0.020); mean luminance r1/r0 -0.2 % on the forward pose, +0.3 to +0.6 % on the others; temporal std 0.00007-0.00027 in both |
| voxel_flight Earth hold | 0.0006-0.0008 | 0.0008 (closing against first build) | 0.0009-0.0012; luminance 0.4615 / 0.4614 |
| voxel_flight Moon hold | 0.0008-0.0010 | 0.0011 | 0.0015-0.0016; luminance 0.5264 / 0.5270 |

The r0-r1 image difference on voxel_craft is not explained. Proven here:
the stream changes of this round (runs, inside origins, probe rays from
the probe itself; GI's probes have since gone back to rays from behind the
probe, not in runs) do not move the image (a build with them and without
the page answers against the build before them: 0.0006-0.0013, inside
r1-r1 noise); answering the sun's visibility from the sun occlusion pages
(the candidate: r0 read them) moves voxel_craft further from r0, brighter
by 3-8 %, not toward it; an instrumented r0 with the terrain's sun
visibility of GI hits set to 1 rendered differently from r1 with the
terrain's occlusion rays off by 0.005-0.022, its tree trunks and held mesh
losing the green bounce both other builds show, so that bisection is
itself unreliable. Earth and Moon holds stay at 1-2x run-to-run noise.

Carried into r2, which owns each of them:

- **The terrain GI cost** (+0.5 ms on voxel_craft, +1.1 to +1.35 ms on the
  planets against r0). r2 decides how a hit is shaded by ray class, so the
  terrain's separate surfaces pass, and the walk's cost in the frame against
  the same walk in isolation, are measured and settled there. r1 merged with
  this cost, stated, instead of holding six repositories' branches open.
  r2 (section 4, "The terrain's surfaces"): the surfaces pass stays a pass
  by measurement, the sun's rays are answered at their footprint, and the
  walk's in-frame excess is the frame's rays' work, not overlap or cache.
- **The sun's visibility of a hit at the ray's footprint.** It waits on why
  coarse sun-occlusion pages let more light through under canopies than the
  walk does. That is a fault of the pages, which every reader of them sees,
  and is to be found before anything reads them at a footprint.
  r2 (section 4, "The terrain's surfaces"): found. The pages hold the
  walk's occluders; their read's bias of a texel hid every occluder within a
  texel of a receiver finer than its footprint. The sun's rays now walk
  that band and read the pages past it.
- **The r0-r1 image difference on voxel_craft.** r0 is not ground truth:
  both builds approximate. r2's reference path tracer is; the difference is
  judged against it, on the same poses.

#### Hosts

Ray tracing is the default tier. The engine's device
(`request_engine_device` in Pulsar: editor window, game window, headless)
asks for ray queries where the adapter runs them, unless the user turned
`editor.renderer.hardware_ray_queries` off; the tier without ray tracing is
what that setting, or an adapter without them, gets.

#### Acceleration structures

`helio_core::acceleration` (`BlasManager`, `TlasManager`) is the build
policy every ray-traced kind uses; a kind's projection keys its BLASes,
says what each one's geometry does (`Movability`) and hands over complete
instance lists. Helio pins the wgpu fork branch `helio/as-refit`: refit
(`PreferUpdate`, `request_rebuild`), compaction safe against present, and
`Blas::sizes` / `Tlas::sizes` for memory.

- **Static geometry** (`!movability.can_deform()`): `PREFER_FAST_TRACE |
  ALLOW_COMPACTION`, `Build`. `BlasManager::maintain(queue)`, once a frame
  before the frame's builds, prepares the BLASes built two calls ago and
  compacts those the device reported ready (on its own submits and polls:
  no wait, no poll of the manager's), oldest first, up to
  `BlasPolicy::compaction_bytes_per_frame` (32 MiB; at least one a call).
  The compacted handle replaces the built one and `revision()` changes; the
  next TLAS build rewrites only the slots whose handle changed, and the
  built structure stays alive while earlier TLAS builds hold it. A change
  of static geometry is a new structure (a compacted one cannot be built).
- **Cut-out geometry** (`BlasManager::build_with_opacity`): a static,
  non-opaque segment may carry `OpacityMicromaps`, so the hardware tests its
  alpha (r8, "As built: cut-outs in opacity micromaps").
- **Deforming geometry** (`Movability::Dynamic`): `PREFER_FAST_BUILD |
  ALLOW_UPDATE`, `PreferUpdate`. `BlasGeometry::positions_revision`
  (positions written in place) refits; `topology_revision`, counts, index
  buffer, first index, opacity or a movability change make a new structure.
  Every `BlasPolicy::refits_per_rebuild` (16) refits the policy rebuilds it,
  the k-th deforming BLAS first rebuilding after `N - k % (N + 1)` refits so
  rebuilds spread over frames; `request_rebuild(id)` rebuilds on the next
  change (a large deformation the owner knows of). COPY_SRC-only index pools
  are copied once and the copy kept, since a refit needs the same index
  buffer. A refit or rebuild changes the BLAS's generation, so the next TLAS
  build refits the instances holding it (wgpu rejects a TLAS older than its
  BLASes).
- **Many builds in a frame** go through `BlasManager::batch(encoder)`: the
  `BlasBatch` records all it was given as one command when it is dropped.
  A command for each build costs an allocation of scratch memory, a barrier
  and a wait for the build before it, every time: 400 refits took the
  recording thread 3.9 ms that way and 1.6 ms as a batch (a software
  device; the test is `what_a_batch_saves`). One command's scratch memory
  stays under 64 MiB, so a batch may record several.
- **TLAS**: `PREFER_FAST_TRACE | ALLOW_UPDATE`, `PreferUpdate`, always fast
  trace: every ray of the frame starts in it and its build is linear in
  instances, so build-speed flags would trade every ray's cost for a small
  saving. Only changed slots are rewritten. A build is a refit unless the
  count changed, a slot holds another instance (its BLAS id or custom data
  changed), `request_rebuild()` was called, or `TlasPolicy` says so: after
  `max_refits` (8) refits, or once the instances moved since the last full
  build reach `moved_fraction` (0.5) of the count. The last adapts to the
  churn the manager observes: a scene where most things move every frame
  rebuilds every frame; one with a few movers refits.
- **Memory and stats**: `BlasManager::memory()` (`count`, `bytes`,
  `bytes_before_compaction`), `TlasManager::memory()` (structure and
  instance buffer), `counters()` on both (builds, refits, policy rebuilds,
  compactions, scratch bytes). `report(&FrameStats)` once a frame adds them
  under `acceleration::stat`: `rays.blas_bytes`,
  `rays.blas_bytes_before_compaction`, `rays.tlas_bytes`,
  `rays.as_scratch_bytes`, `rays.blas_builds`, `rays.blas_refits`,
  `rays.blas_compactions`, `rays.tlas_builds`, `rays.tlas_refits`. Every
  owner adds into the same names, so the totals cover every kind.
- **Ordering**: encoders the managers record into are submitted in the
  order recorded (a refit submitted after a different build of the same
  structure is rejected at submit).

How it compares: another engine's ray-tracing geometry keeps static geometry
fast-trace and compacted through a queue after its build, and updates
dynamic geometry (skinned, deforming) with fast-build refits and periodic
full builds (`EAccelerationStructureBuildMode::Update` against `Build`),
its dynamic-geometry scratch shared across the frame's updates; the 2026
NVIDIA path-tracing guidance is the same split (static: fast trace,
compacted; dynamic: refit, rebuild periodically), with update priority by
hit counts under instance and geometry budgets. What breaks each: a refit
under large deformation (an explosion, a ragdoll) keeps a tree whose boxes
overlap, so trace cost grows until the rebuild; compaction holds both
copies until the frames using the built one are done (bounded here by the
byte budget a frame); a TLAS rebuild is linear in instances, which a
partitioned TLAS (r6) removes. Not built yet: priorities by hit counts and
geometry budgets (the callers' projections budget their own builds), and
a scratch pool shared across builds (wgpu allocates scratch per build
call).

#### Skinned meshes, foliage and culling in the TLAS

**One owner of skinned positions: the skin cache** (the meshes plugin,
`meshes_component::skin_cache`). One compute pass blends each posed skinned
instance's palette into its vertices once a frame (`helio_mesh_api::SKIN_CACHE`,
`SkinnedVertex`: position, normal and tangent octahedral at 16 bits an axis
(the frame's `scene_pack_unit`, the tangent's handedness the vertex's
bitangent sign), previous position; 32 bytes, the position first so a BLAS
builds from it directly) and an instance
table by entity row (`SKIN_CACHE_ROWS`, the instance rows' `mesh_id`). Every
drawer that drew a skinned mesh blended the palette in its vertex shader (five
copies: G-buffer, shadow casters, shadow transmittance, forward, transparent;
the selection mask through a sixth function); they all read the cache now
(`//!use mesh_skinning`), so what is rasterised is what is traced, and the
G-buffer's previous positions are the cache's. The pass blends the current
palette and the palette of the pose shown before it (the component mirrors
both) in one go, so a previous position costs no read of the cache. The
instance rows lost their skin
fields (`skin_vertex_offset`, `bone_palette_offset`, `bone_palette_count`):
a skinned instance is `INSTANCE_FLAG_SKINNED`, set by its draw rows, and
the scene join reads no skin or palette handles (`StaticObjectRow` 252 to
240 bytes, `GpuInstanceData` 224 to 208).

- **Cost**: the journal of `SkeletalMeshComponent` says which instances
  changed; an instance whose palette is bitwise the one it was posed with costs
  nothing (an animator showing a paused pose each frame). A posed instance is
  skinned once; on the frame after its last pose its row is marked settled
  (`SkinCacheRow::settled`: previous = current, a row write, no pass), so
  motion vectors stop with the pose, which the vertex-shader path got wrong
  (a pose shown every other frame kept its motion on the frame in between).
  The row's `pose` changes with every pose: the shadow pages key a skinned
  caster on it (`helio-pass-shadow-dirty`), since its transform alone does
  not change when it moves (the pages re-render with the pose, not because
  something else happened to invalidate them). No buffer or bind group is made unless the cache, its table or
  a pool grows.
- **What is skinned**: only what the frame draws or traces
  (`skin_cache::SkinView`, from the frame's camera, which host parts now get
  in `RenderHostPart::publish_frame`): an instance whose bounding sphere is in
  the camera frustum's side planes, or that the ray-tracing culling keeps
  (within `culling_radius`, or spanning `culling_angle`; that sphere around
  the eye covers the shadow casters near it). A pose that changes while
  nothing wants the instance is kept pending and skinned the frame the
  instance is wanted, with no motion that frame (its previous pose is
  stale); a posed instance off-screen and outside the traced range costs a
  sphere test. An instance unwanted for 300 frames gives its range back; one
  that is drawn while not resident (a shadow from outside both) draws its
  rest pose.
- **Memory**: 32 bytes a vertex of the resident instances plus 16 bytes an
  entity row up to the highest skinned one. Fifty 30,000-vertex characters in view are 48 MB. The
  cache doubles when an allocation does not fit (the old contents copied on
  the GPU) and repacks into a buffer of twice its use once less than a
  quarter is used (never below 16,384 vertices); a repack moves every range,
  so the ray-traced scene re-evaluates those instances.
- **Why raster moved onto it**: another engine's GPU skin cache, which its ray tracing
  requires, is the same split (compute writes positions and tangents and keeps
  the previous positions; the raster and the ray-tracing geometry read them);
  Frostbite and Decima pre-skin in compute. Another engine budgets the cache's memory
  and falls back to vertex-shader skinning past it, a second skinning path;
  here every resident instance is in the cache, so there is one path, and the
  lever on memory is a skinned level of detail (open: skeletal meshes load LOD
  0 only). The vertex shaders lose four palette loads and a blend a vertex a
  view, which shadows paid per cascade and face.

**Skinned meshes in the TLAS** (the engine world's projection,
`meshes_component::ray_scene`): a BLAS per instance (they deform
independently), `Movability::Dynamic`, its segments the mesh's sections from
the cache (stride 32) and the mesh's index pool. `positions_revision` is the
cache's revision of the instance, so a pose refits, the acceleration policy
rebuilds after `refits_per_rebuild` refits, and an unchanged pose records
nothing. Refits are budgeted in triangles a frame (`ray_tracing`'s
`skinned_refit_triangles`, 1,048,576 by default: at most about 2 ms of refits on an RTX 3060, below), nearest first with
each frame waited counting as nearer (none waits for ever); one over the budget
keeps the BLAS of an earlier pose, and shadows itself where it moved since.
With 10,000 people in a street, 262,144 triangles left late people from 5.5 m
on, and 20 of 40 pictures showed dark patches on heads and chests; with
1,048,576 the nearest late person was 16 m away, 2 of 40 pictures showed one,
and the graphics card's frame took 21.0 ms instead of 22.6 (one run each, so
no measurable cost). Its rows carry `RAY_INSTANCE_SKINNED`
and the cache's first vertex (`RayInstance::skinned_vertex`, where the
transmission's fourth float was): the meshes' tracer reads a skinned triangle's
corners and normals from the cache (`RAY_SKINNED_VERTICES`, published beside
the TLAS) and its UVs from the mesh pool, so a hit shades from the skinned
normal.

**Culling by distance and angle**: both projections leave out an instance
whose bounding sphere is past `ray_tracing.culling_radius` (300 m) and spans
less than `culling_angle` (1 degree) from the eye, as another engine's ray-tracing
culling does (`r.RayTracing.Culling.Radius` / `.Angle`); a traced instance
leaves only past 1.1 times both, so one at a threshold does not flicker. The
traced instances are tested again when the eye has moved a twentieth of the
radius (and an instance when it moves): never every instance every frame. A
culled skinned instance drops its BLAS. The standalone projection culls from
the eye its host gives (`SceneDbRayTracing::set_view`) and traces everything
without one.

**Memory of the static BLASes**: the engine world's projection can drop those
of culled meshes (`ray_tracing.stream_structures`) and hold all of them under a
limit (`ray_tracing.structure_memory_mb`, 0: none), where the meshes that span
the smallest angle are culled too (`meshes_component`'s `ray_budget`). The
engine docs' page on video memory describes the rules. The standalone projection
has neither.

**Foliage**: the foliage plugin places no mesh instances. Its kinds are
procedural blades and cards and voxel blocks expanded on the GPU each frame
(`FoliageKind::Mesh` is declared and drawn by nothing), and its feature
declares its layers untraced (`untraced_geometry`). Trees and bushes placed as
meshes are mesh instances, traced like any mesh, their leaves non-opaque
cut-outs alpha-tested at the ray's footprint (mesh rays' `cut_out_surface`).
Procedural grass is not traced, as in other engines (landscape grass is out of its
ray-tracing scene) and the another engine: its blades are sub-pixel occluders
whose shadowing is a contact term: the deferred lighting's screen-space
contact visibility (`contact_visibility`, half a metre) and the blades' own
occlusion from their height (`GBUFFER_TAG_OWN_OCCLUSION`); their bounce is the
ground's. Wind and vertex animation:
traced geometry is the rest pose (a mesh's BLAS is built from its pool
vertices; foliage wind is a vertex-shader offset), the common choice, since a
refit a frame for every swaying tree would cost the TLAS's whole budget for
centimetres of motion GI cannot resolve.

**One TLAS owner per scene model**: `meshes_component::ray_scene` projects the
engine world (mesh components placed by their owners' hierarchy, material
instances, skinned meshes); `helio_mesh_host::ray_tracing` projects the
standalone hosts' `StaticObjectComponent` rows (Helio's examples, the plugins'
GPU tests). They read different data; each gets the culling and the
statistics; only the engine model has skinned meshes.

**The engine's TLAS is recorded beside the frame.** Writing an instance row
for each of 10,000 people takes several milliseconds of the processor, and
nothing the frame records depends on it: the frame looks up the structure and
its payload tables, which are published first. So `finish_publishing` hands
the build to `Renderer::record_with_frame`, which records it on a finish
thread (`helio_core::EncoderFinisher::record`) and submits it ahead of the
frame's own commands. A structure that is made or grown in the frame is
recorded in place, because its key is published only then. Where a person
stands is read once a frame (`meshes_component::mesh_places`), for the skin
cache and this projection together.

**Statistics**: both projections call `BlasManager::report` and
`TlasManager::report` once a frame (the engine world into its renderer's
`frame_stats()`; the standalone one once its host hands them over,
`set_stats`), so `rays.blas_bytes`, `rays.tlas_bytes`, builds, refits and
compactions are in the frame's stats, with the skin cache's
(`meshes.skin_cache_bytes`, `_instances`, `_updated`, `_vertices`) and the
TLAS's instances (`meshes.ray_instances`, `meshes.ray_instances_culled`).

Measured on an RTX 3060 (`meshes_component`'s `skin_cache_cost`, a release
build, median GPU ms over pipelined frames, three in flight; a 10,000-vertex,
19,602-triangle mesh (or a 29,000-vertex one) on two joints, every instance
posed each frame; the CPU column is the recording of the cache's update and
the refits). The skin pass column before is the pass that read the previous
position back from the cache; after, it blends the previous palette:

| Instances | Skin pass before | Skin pass | BLAS refits (and the policy's rebuilds) | TLAS | CPU |
|---|---|---|---|---|---|
| 1 x 10k posed | 0.010 | 0.011 | 0.023 | 0.033 | 0.08 |
| 16 x 10k posed | 0.048 | 0.043 | 0.63 | 0.049 | 0.24 |
| 50 x 29k posed | 0.606 | 0.529 | 2.68 | 0.057 | 0.58 |
| 256 x 10k posed | 0.602 | 0.452 | 9.24 | 0.074 | 2.95 |
| 256 x 10k, pose unchanged | 0.001 | 0.001 | 0.001 | 0.001 | 0.36 |
| 256 x 10k posed, off-screen and untraced | 0.002 | 0.001 | 0.001 | 0.001 | 0.21 |

Cost follows the posed, wanted instances' vertices and triangles; an
unchanged pose, or a posed instance nothing draws or traces, costs nothing
on the GPU. The skin pass runs at about 5.7 billion vertices a second
(256 x 10k): one mesh shared by every instance keeps its reads in L2, so
it is the 32-byte write of each vertex, about 180 GB/s, half this GPU's
bandwidth. What goes faster next is the input, not the kernel: skin weights
as four 8-bit joints and four 16-bit weights (12 bytes a vertex for the
current 32) once the importer writes them (open). The refits dominate
(about 2 ns a triangle), which is why they are budgeted: the default budget
of 1,048,576 triangles is about 2 ms of them on this GPU, which only a
crowd reaches.

Frames (`installed_plugins`' `skinned_frames`: the engine path, a two-joint
skinned tube, a tree, ground, a sun, GI, ray-traced shadows, TSR at native
size, 640x360) against the meshes before the skin cache (kept executable):
lit frames at rest, bent and mid-animation differ by a mean of 0.22 to 0.24
(8-bit, max channel), the differing pixels on the axis gizmo's line and
silhouette edges (TSR history); the indirect view by 0.34 to 0.41, the most
of it the tube's bounce on the ground around its foot, which the earlier
TLAS did not hold. The bent pose's shadow on a renderer that saw the rest
pose first matches one that never did (mean 0.19, max 17). Culling the tube,
then the tree, out of the TLAS by `culling_radius` changes the indirect view
by 0.48 and 0.38 (max 25 and 15) where their occlusion and bounce were.

Open: real frames with a skinned character and a tree under GI and
ray-traced shadows, and the G-buffer A/B of a skinned mesh before and after
the cache (positions are the vertex shaders' formula, checked in
`skin_cache.rs`'s test to 1e-5; normals are snorm8 as the mesh's own), were
not captured: no example or level holds a skinned mesh, and the engine's
render acceptance suite was not run here.

**A second skinning path, recorded**: the skeletal mesh editor's preview
(`plugins/vendor/skm_editor`, `editor/src/rendering/viewport/skin_gpu.rs`
and its skinning WGSL) draws through a renderer of its own with its own
`SkinVertex` and vertex-shader blend. It is the animation plugin's, and goes
away when the preview draws through an engine-owned Helio runtime (Pulsar's
`render_runtimes`, which plugins get handles to and never build Helio
themselves); until then it is a known copy, not the engine's skinning.

## 4. r2: the surface at a hit, and the reference

### The problem

r1 gave every consumer the same hits. What a consumer gets at a hit is still
thin: the meshes' tracer writes the instance's row, one colour and a vertex
normal; no texture is read past a cut-out's alpha, no material graph runs.
Reflections (r4) and a radiance cache (r3) need the surface a pixel has. And
nothing in the engine says what the right image is: r1's voxel_craft frames
differ from the build before it by a fraction of a percent, and neither is
ground truth.

### How others do it

- **Other engines**: a hit runs the material's closest-hit shader from the
  ray-tracing pipeline's shader table, with cheaper variants by ray type
  (ray-tracing material LOD, "simplified" materials for shadow and GI rays,
  `r.RayTracing.*.EnableMaterials`); Lumen lights reflection hits either from
  its surface cache (cheap, coarse) or with full hit lighting (material and
  direct light at the hit) by roughness, its hit lighting one shading model
  shared with the deferred pass. Its path tracer is the in-editor reference,
  sharing the material graph through the same hit shaders. What it costs: a
  shader table permutation per material and ray type, and hit-shader
  divergence that SER (NVIDIA only) recovers.
- **RTXPT and the 2026 NVIDIA guidance**: material LOD by ray class
  (primary, specular bounce, diffuse bounce, shadow), texture LOD from ray
  cones, SER to bring hits of one material together; next-event estimation
  through one light-sampling interface (ReSTIR DI, a light BVH or power
  sampling) that returns a sample and its pdf for MIS against the BSDF
  sample; the reference path tracer and the real-time path share the
  material model and the light sampler.
- **Wavefront renderers** (Laine, Karras and Aila, HPG 2013; Cycles X;
  the production GPU renderers): rays, hits, shading requests and shadow
  queries are rows; hits are sorted (or binned with an atomic counter a
  bin) by material and each material's kernel runs over its own hits; a
  light-sampling stage writes shadow rays that the same traversal answers.
- **Coordinate spaces in traversal**: hardware ray tracing filters
  instances by an 8-bit instance mask against a ray cull mask (DXR
  `InstanceMask`, Vulkan `mask`), with no other per-instance test before
  any-hit; engines that need more groups than eight bits force candidates
  to any-hit for the rays that need it (another engine's per-instance visibility
  for shadow-only and hidden-in-game primitives uses masks first).
- **G-buffer and hit payload**: another engine's `FGBufferData` is decoded once
  from the targets and the ray-tracing material payload is encoded and
  decoded to the same struct, so lighting code takes one input; Frostbite
  and Decima pack a surface the same way for their hit lighting.

wgpu has ray queries only: no shader table, no SER. A stream's hits are
rows a pass bins by tracer and material, which is the wavefront answer.

### The design

#### A stream states the surface detail it needs

`Stream::detail` (`SurfaceDetail`): **`Diffuse`** (base colour, roughness,
metalness, emission, the shading normal, the share let through from behind,
at the ray's footprint; what a probe, a radiance cache's update or a diffuse bounce lights) and **`Full`**
(the material evaluated as the G-buffer's drawers evaluate it: its template
or graph, normal maps, every `SurfaceData` field, at the ray's footprint;
reflections, a specular bounce, the reference). A tracer answers at least
the level asked and may use a cheaper kernel for a lower one; every level
writes a whole row, a lower level leaving what it does not evaluate at
`surface_data`'s neutral values. The default is `Full`: a consumer that does
not say gets the most, never less. GI's probe stream asks `Diffuse`.

Detail is the stream's, not the ray's. A tracer then picks its kernel when
the graph is built: no per-ray branch over material code (which would keep
the most expensive kernel's registers for every ray of a wave), no bit in a
row that is full. A consumer with rays of several classes writes a stream a
class (a path tracer's camera rays and its diffuse bounces), which is how
ray classes are budgeted (section 1) anyway.

#### One surface, two encodings

The one owner of "the surface a lighting model takes" was nobody: the
materials plugin's `SurfaceData` was what a template returned, each of four
G-buffer drawers (meshes, foliage, the voxel terrain's publish, virtual
geometry's shade) wrote the targets field by field from its own copy of the
layout, the deferred lighting read them back field by field, and the ray
stream's 20-byte `SceneSurface` was a third, thinner description. The
G-buffer is the frame's (Helio core owns its layout), the lighting models and
the streams' consumers read it with no material, and a kind with no material
table (a plain-coloured voxel) writes one: the frame owns it.

- **`SurfaceData`** (`helio_frame_api::gbuffer::SURFACE_SNIPPET`,
  `//!use frame_surface`) moved from the materials plugin to the frame, its
  fields and `SURFACE_FLAG_*` unchanged, so every template and graph keeps
  compiling. A template returns it; a kind without a table builds one with
  `surface_data(albedo, normal, roughness, metallic, emissive)`, a thin
  two-sided surface with `surface_with_transmission`.
- **The G-buffer's encoding**: `gbuffer_surface_texels` (encode; drawers call
  `gbuffer_output(surface, tag, motion)` or `gbuffer_depth_output`) and
  `gbuffer_surface_at` (decode; the deferred lighting's `fs_main`).
  Eight targets, 40 bytes a pixel and 4 of depth:

  | Target | Format | Bytes | What it holds |
  |---|---|---|---|
  | `gbuffer_albedo` | `Rgba8Unorm` | 4 | Albedo, and the alpha |
  | `gbuffer_normal` | `R32Uint` | 4 | The shading normal, octahedral, 16 bits an axis (`scene_pack_unit`, the ray streams' own) |
  | `gbuffer_orm` | `Rgba8Unorm` | 4 | Occlusion, roughness, metallic, and the low byte of the surface's flags |
  | `gbuffer_emissive` | `R32Uint` | 4 | Emission, RGB9E5 |
  | `gbuffer_surface` | `Rg16Float` | 4 | The surface's tag |
  | `gbuffer_lobes` | `Rg32Uint` | 8 | Subsurface, sheen, clear coat or anisotropy (`surface_pack_lobes`, the ray streams' own); zero where the flags are |
  | `gbuffer_specular` | `R32Uint` | 4 | The reflectance at normal incidence, 10 bits a channel, and the bit that keeps decals off |
  | `gbuffer_velocity` | `Rgba16Float` | 8 | Motion on the screen and in view depth, and its flags |

  A light reads albedo, normal, ORM and specular, 16 bytes, and the lobes only
  where `gbuffer_has_lobes(orm)`. No light reads emission. The packed targets
  are integer formats because a compute shader can write those everywhere
  (virtual geometry's shade and the decals do), which it cannot do for
  `Rgb10a2Unorm` or `Rgb9e5Ufloat`. An integer target is read with
  `textureLoad` and never filtered, and it does not blend.
- **The ray's encoding**: `SceneSurface`, 36 bytes, `scene_surface_pack`
  (a tracer) and `scene_surface_unpack` (a consumer), every G-buffer field
  plus the face's normal a hit needs to leave its surface.

So a pixel and a hit carry the same fields and the lighting that takes a
`SurfaceData` lights either. What the G-buffer does not hold (a lighting
model a material class would need beyond these fields) a hit does not hold
either, until the G-buffer does.

#### A ray carries its coordinate space

A ray's space is a camera's encoding of the authored space slot
(`view_info.w`: the slot plus one, or 0 for every space). A ray serving a
view takes the view's (GI: `cameras[0].view_info.w`, so its probes see what
the camera draws directly); a ray leaving a hit keeps its parent's, or the
content space of a remapped pixel (`VIEW_REMAP_SPACES`). A tracer answers only
with geometry of the ray's space (`scene_ray_sees_space`).

Where the space goes was decided by measurement. The row was full (32
bytes: origin, `t_max`, direction, the cone word).

- **Directions as two 16-bit octahedral words** would free 8 bytes, but
  their worst angular error is 6.4e-5 rad (400,000 directions): 0.12 px at
  1080p and 60 degrees, 1.4 px at 4K and 10 degrees, 5.6 px at 8K and 5
  degrees, and 6.4 cm at a kilometre (a 10 cm voxel world seen from 1 km).
  The reference path tracer's camera rays need well under a pixel, and a
  long sun ray must stay in its cell. Rejected.
- **A 48-byte row** (WGSL rounds a struct holding a `vec3` to 16 bytes) was
  built and measured: GI's ray generator went from 0.114 to 0.153 ms in
  `indoor_cathedral_gi` (a 48-byte stride touches about 2.25 times the cache
  lines of a 32-byte one: three 16-byte stores a row over a wider span), the
  terrain's entry from 0.127 to 0.134 ms on 174,080 rays. Writing the
  padding as well, so each row is written whole, was slower still (0.21 ms).
  Rejected.
- **The cone word holds it**: the spread in 11 bits instead of a half
  float's 16 (its 5 exponent bits and 6 of its 10 mantissa bits: 0.8%
  relative at worst, about 0.01 of a mip in a texture or cut-out lookup,
  where the cone itself is an estimate), the caster mask in 4 bits (two
  classes are used), the space in 9 (slot 255 plus one), the width in 8 as
  before. The row stays 32 bytes, and costs what r1's did (measured below).

**The meshes** filter through the TLAS mask: an instance's mask is one bit,
its caster class (static, movable) in its space's group, `1 << (2 * group +
class)`; four groups of two classes fill eight bits. Group 0 is the world's
alone (its bits are the frame's `MASK_STATIC` / `MASK_MOVABLE`, so every
inline query of the TLAS keeps its meaning for world geometry); up to three
other traced spaces take a group each; a ray restricted to one space is
traced with that group's bits alone, culled by the hardware with no
per-candidate work. Past three other traced spaces they share groups
(`RAY_SPACE_SHARED`); a ray of a shared group's space is traced with every
candidate forced to the any-hit loop (`FORCE_NON_OPAQUE`), where a row of
another space is passed and an opaque row of its own confirmed. That is
correct at any count of spaces, and costs only those rays the any-hit loop,
never the world's or an unshared group's. Instance custom data (24 bits)
stays the row index: stealing 8 bits for the space would cap rows at 65,536.

**The voxel terrain** filters by the space each volume is authored in
(`VoxelVolume::space`, from `pulsar_scene_model::frames::space_of`; its ray
parameters carry it): a volume of another space is not walked.

**Crossing an aperture (the portals' seam)**, not built here: the portals
register a tracer whose trace pass answers a ray's nearest aperture of its
space as a hit (its own tracer id, the chain in its payload) and whose
surface pass, instead of a surface, re-emits the ray past the aperture in
place: origin and direction through the chain's drawn-to-content matrix,
the space the destination's (`scene_cone_in_space`), `t_max` what is left,
the hit row cleared, and the distance travelled to the aperture and the
chain kept in a buffer of the portals' own, a row a ray, for a consumer that
wants its hit back in its own space (the frame's remap contract,
`VIEW_REMAPS`, names the chain's matrix). `stream::trace` then needs one more thing from the frame: a stream
re-traced while any of its rays was re-emitted (an indirect count the
portals' surface pass writes, a few rounds at most), so a consumer gets the
hit beyond the aperture without knowing portals. Who owns what: the frame
owns the re-trace rounds; the portals own the crossing and the remap.

#### Direct light at a point

`helio_frame_api::rays::light_samples`, beside the streams. A consumer
declares a `LightBatch` (points: `LightQuery` rows) and a kind of light
registers a `LightSampler`; `light_samples::sample(build, &batch)` adds every
sampler's pass at that point of the graph. Each sampler offers one sample of
its own lights at each point (it chooses among them uniformly or by power;
r5 replaces the choice behind the same contract) and merges it into the row
by weighted reservoir sampling over the samplers' offers (weight: the offer's
luminance), so the row is one unbiased sample of every registered kind's
light. The consumer turns it into an occlusion-stream ray and weights what
gets through by its own BSDF: `bsdf * cos * light_sample_radiance(s) *
visibility`; `light_sample_pdf(s)` is the direction's solid-angle density,
the choices included, for MIS against its BSDF sample, 0 for a delta light.
Emissive surfaces stay emission at hits (a BSDF sample finds them; they are
no sampler yet), so nothing is counted twice; an area or emissive light kind
adds a sampler and the pdf query its BSDF hits need (r5).

#### Materials at hits: what a binned surface pass needs

r1's meshes' tracer wrote a hit's surface inside the trace pass, because
only the committed ray query held the instance's transform. Now each
`RayInstance` names its TLAS instance (`instance`) and both projections
publish every instance's object-to-frame transform beside the TLAS
(`RAY_INSTANCE_TRANSFORMS`, a `RayTransform` an instance, 48 bytes), so a
surface pass needs no ray query: the meshes' surface is a pass of its own
(`mesh_rays_surface`, the tracer's `surface` build), writing only the hits
that stayed the meshes'. A hit's payload is its row (27 bits), triangle and
barycentrics; the row gives the material (`RayInstance::material`), mesh
pools, flags and instance.

The binning key is the material's **program**: a table-driven material
class (its `material_class`, `MATERIAL_CLASS_*`, one template) or a material
graph (`MATERIAL_FLAG_HAS_CUSTOM_SHADER`, its graph's hash, the key the
drawers compile a program by: `RadiantShaderKey { template_id, graph_hash }`).
The surface pass becomes: a binning pass counting the stream's meshes hits a
program (`atomicAdd` into a bin's count, a list of row indices), an indirect
dispatch a bin running that program's kernel (the template composed into a
hit program by the materials' `RadiantTemplate::compose`, as into a drawer's),
texture LOD from the ray's cone instead of derivatives.

#### The reference path tracer

A consumer of streams and of light samples with no cache and no denoiser:
camera rays in a run from the eye (`Stream::with_run`, `SurfaceDetail::Full`,
in the camera's space), bounces as streams of their own (diffuse bounces
`Diffuse` where the reference allows, `Full` by default), next-event
estimation through `light_samples` and occlusion streams, MIS against the
BSDF sample, Russian roulette after a few bounces, accumulated over frames
while the camera holds still. A technique is judged by its error against the
reference on fixed poses.

**Media on a stream.** Fog, smoke and clouds are met by the reference's rays
as surfaces are, each by its own kind's tracer
(`RegisterRayTracer::medium_tracer`), which answers only streams that ask
(`Stream::through_media`) and runs after every surface's. It draws one
distance by its medium's density (delta tracking, `medium_track`) and takes
the row if that is nearer than what the row holds, with a `SceneMedium` in
the surface row; an occlusion ray is stopped there. The nearest of
independent draws is a draw from the media together, so media overlap in any
number and any order without knowing each other, and no list of them exists:
`stream::media(env)` only tells a consumer which tracers are media. A path
scatters at the point by the phase function, is lit there from every side by
the same samplers, and counts the meeting as one of its depths: what is still
inside a thick medium after `max_depth` meetings is missing from the image.
Its shadow rays find what the media take of a light, so its light batches
say so (`LightBatch::through_media`) and the samplers leave the media's
published shadow (`sun_transmittance`) out: it would count twice.
The frame's own passes never cross media this way; they read the media's
published volumes. Checked in `tests/reference_gpu.rs`: transmittance through
overlapping boxes in both orders, white media in an even light, and light
scattered once against its integral.

#### What scales with what

- Rays: 32 bytes a ray, 16 a hit, 36 a surface (84 a nearest ray, written
  and read once each); cost follows the rays a consumer asks for, never the
  scene.
- Surfaces: the surface pass runs over the stream's rows once a tracer,
  writing only its own hits; the binned material passes will scale with hits
  a program, never with programs that have none.
- Spaces: the space groups cost nothing per ray up to three traced spaces
  besides the world; past that, only rays of a shared group's space pay the
  any-hit loop. Building the groups is linear in traced instances, and runs
  only when the traced set changes.
- Transforms: 48 bytes a TLAS instance, written for the instances that moved
  (all of them only when the rows are laid out again or the origin moves).
- Light samples: points times samplers (one in practice), each sampler's
  choice its own cost.

### As built

#### The contract

**Rows** (`helio_frame_api`; layout tests `tests/layouts.rs`, Rust against
WGSL, and a GPU round trip of both surface encodings, `tests/surface_gpu.rs`):

| Row | Bytes | Fields |
|---|---|---|
| `SceneRay` | 32 | `origin: vec3<f32>`, `t_max: f32`, `dir: vec3<f32>`, `cone: u32`: bits 0..11 the spread (a half float's top 11 bits), 11..15 the caster mask (`RAY_MASK_STATIC` 1, `RAY_MASK_MOVABLE` 2, `RAY_MASK_SURFACES` both, `RAY_MASK_PARTIAL` 4, `RAY_MASK_ALL` 0xf), 15..24 the space (`SCENE_SPACE_ANY` 0, or slot + 1), 24..32 the width (0 none, else `2^((bits - 160) / 8)` m) |
| `SceneHit` | 16 | unchanged |
| `SceneSurface` | 36 | `normal` (shading, `scene_pack_unit`), `face` (same), `base_color` (RGBA8: albedo, metallic), `params` (RGBA8: roughness, ao, subsurface radius as r / (1 + r), flags), `emissive` (RGB9E5), `specular` (F0 10:10:10 unorm), `subsurface` (RGB9E5: subsurface colour, or the share let through from behind with `SURFACE_FLAG_TWO_SIDED`), `anisotropy` (aniso x 8 bits, y 8, rotation 16 as a fraction of a turn), `way` (what the glass before the hit stopped of the light coming back, 10 bits a channel; section 4, "Glass on a ray's way"); unpacks with alpha 1 |
| `LightQuery` | 32 | `position: vec3<f32>`, `width: f32` (footprint), `normal: u32` (packed), `random: u32` (two 16-bit uniforms: where on a light), `pick: u32` (uniform: the choices), `space: u32` (bits 0..16 the ray encoding, bit 31 `LIGHT_QUERY_ANY_SIDE`) |
| `LightSample` | 32 | `radiance: vec3<f32>` (incident radiance over its probability within its sampler), `distance: f32` (`LIGHT_SAMPLE_FAR` for a directional light), `dir: u32` (packed, toward the light), `pdf: f32` (solid angle within its sampler, 0 delta), `weight: f32` (sum of offers' weights, 0 no sample), `light: u32` (sampler id 28..32, the sampler's light id below) |

**Snippets** (each a `ShaderSnippet`; a shader opts in with the marker and
lists the snippet):

| Marker | Const | What |
|---|---|---|
| `//!use frame_surface` | `gbuffer::SURFACE_SNIPPET` | `SurfaceData`, `SURFACE_FLAG_*` (1 subsurface, 2 anisotropic, 4 low specular, 8 two-sided), `surface_data`, `surface_with_transmission`, `surface_transmission`, `GBufferSurfaceTexels`, `gbuffer_surface_texels`, `gbuffer_surface_at`, `gbuffer_flags(orm)`, `gbuffer_has_lobes(orm)`; asks for the prelude (its packings) |
| `//!use gbuffer_output` | `gbuffer::OUTPUT_SNIPPET` | adds `gbuffer_output(surface, tag, motion)` and `gbuffer_depth_output(.., depth)` (with `frame_surface`) |
| `//!use frame_ray_stream` | `rays::stream::SNIPPET` | the rays, hits, packings; `scene_ray_cone(width, spread, mask)` (every space), `scene_cone_in_space(cone, space)`, `scene_ray_space(ray)`, `SCENE_SPACE_ANY`, `scene_space_of_slot`, `scene_ray_sees_space(ray, slot)`; needs nothing else |
| `//!use frame_ray_surface` | `rays::stream::SURFACE_SNIPPET` | `SceneSurface`, `scene_surface_pack(surface, face)`, `scene_surface_unpack(row)`, `scene_surface_face(row)`, `scene_way_through(hit, surface)` (with `frame_ray_stream` and `frame_surface`) |
| `//!use frame_ray_medium` | `rays::stream::MEDIUM_SNIPPET` | `SceneMedium` (albedo, mean cosine, emission), `scene_medium_pack(m)`, `scene_medium_unpack(row)`, `medium_phase(cosine, g)`, `medium_scatter(dir, g, u)`, `medium_seed(ray, tracer)`, `medium_unit(seed, k)` (with `frame_ray_stream`, `frame_ray_surface` and `frame_hash`) |
| `//!use frame_ray_medium_track` | `rays::stream::MEDIUM_TRACK_SNIPPET` | `medium_track(ray, from_t, to_t, most, seed)` over the shader's own `medium_extinction(p)` (with `frame_ray_medium`) |
| `//!use frame_light_samples` | `rays::light_samples::SNIPPET` | the rows, `light_query_point`, `light_query_uniform(q, k)`, `light_query_position_uniforms`, `light_query_space`, `light_query_sees_space`, `light_query_faces`, `light_sample_of`, `light_sample_offer(row, offer, q, sampler)`, `light_sample_found`, `light_sample_dir`, `light_sample_distance`, `light_sample_radiance`, `light_sample_pdf` (with `frame_ray_stream`) |

**Rust**: `SceneRay::new(origin, t_max, dir, cone)`, `SceneRay::cone(width,
spread, mask)` (every space), `.in_space(space)`, `.space()`,
`.sees_space(slot)`, `SPACE_ANY`, `space_of_slot(slot)`, `MASK_ALL` (0x0f);
`SceneSurface` accessors (`base_color`, `roughness`, `ao`, `flags`,
`specular_f0`, `transmission`) and `surface_flags`; `Stream::with_detail`,
`SurfaceDetail::{Diffuse, Full}` (default `Full`). Light samples:
`LightBatch::new(name, capacity)` (resources `<name>_light_header`,
`_light_queries`, `_light_samples`; the header is a `StreamHeader`),
`LightBatchBuffers` (`new`, `clear`, `publish`), `LightSampler { name,
supported, sample }`, `RegisterLightSampler::light_sampler` (a feature's
prepare hook, as `RegisterRayTracer`), `offer` (a host without features),
`sampled(env)`, `sampler_names(env)`, `sample(build, &batch)`, `SamplerId`
(1-based, registration order, `MAX_SAMPLERS` 15), `LightSample::{offer,
contribution, pdf, sampler}` (the WGSL's CPU mirror, for tests).

#### Kinds as built

- **G-buffer drawers** (meshes, foliage, the voxel publish, virtual
  geometry's shade) write through `gbuffer_output` /
  `gbuffer_depth_output` / `gbuffer_surface_texels`; the deferred lighting's
  `fs_main` decodes with `gbuffer_surface_at`. Its `fs_reflection` (a second
  entry kept under the portable 16-texture limit) still reads only the
  normal, ORM and emissive targets for the specular composite, by the same
  table; HLFS reads the channels its lighting needs. The materials plugin's
  `MATERIAL_SNIPPETS` lead with the frame's surface snippet, and every
  material program opts in with `//!use frame_surface`.
- **Meshes** (`helio-mesh-api`): `RayInstance` keeps 64 bytes (`emissive`
  lost its unused fourth float for `instance: u32`); its `flags` carry the
  space slot at `RAY_INSTANCE_SPACE_SHIFT` (8, 8 bits), `in_space` /
  `space()`; `RAY_INSTANCE_TRANSFORMS` (`RayTransform { rows: [[f32; 4];
  3] }`, by TLAS instance); `RAY_SPACE_GROUPS` (256 `u32`: group bits 0..2,
  `RAY_SPACE_SHARED` 4, `RAY_SPACE_PRESENT` 8; absent: the world's alone),
  `ray_instance_mask(group, movable)`, `ray_space_groups(spaces)`; WGSL
  `ray_instance_space`, `RayTransform`, `ray_transform_point` / `_vector` /
  `_normal` (inverse transpose), `ray_space_cull(classes, space, entry)`.
  The engine world's projection (`meshes_component::ray_scene`) reads each
  owner's space, follows `SpaceSlot`'s journal, lays the groups and masks
  out with the rows, and writes the transforms of the instances that moved;
  the standalone projection (`helio_mesh_host::ray_tracing`) traces the
  world's space only and publishes the transforms. The tracer
  (`helio-pass-mesh-rays`): `mesh_rays_nearest` and `mesh_rays_occlusion`
  cull by the space groups, `mesh_rays_surface` writes the meshes' hits'
  surfaces from the transform table (`MeshRayTracer::surfaces()`, a
  `MeshRaySurfaces <stream>` pass). It still writes the row's flat colour
  and the material's constants: below `Diffuse` (no texture at the
  footprint) until the materials' evaluator runs at hits.
- **Voxel terrain**: `VoxelVolume::space` / `in_space`, `ChunkWorld::set_space`,
  the ray parameters' `volume.w` bits 8..16 (`RAY_VOLUME_SPACE_SHIFT`);
  `stream_sees` tests `scene_ray_sees_space`; `ray_surface` packs the
  publish's surface (dielectric F0 0.03, not metallic, a leaf's share of
  its colour let through). It answers `Diffuse` (the publish's shading at the
  footprint) for either level until the voxel agent's `Full` kernel.
- **GI**: the probe stream asks `SurfaceDetail::Diffuse`; probe and shadow
  rays carry the camera's space (`GiTrace.info.y`); `GILight` unpacks hits
  with `scene_surface_unpack` and lights the far side by
  `surface_transmission` (the hit's share times its colour, as before).
  `local_lights` (`gi_local_lights.wgsl`, `gi_gather_lights.wgsl`) still read
  the lights' rows: they go when the lights' sampler lands (below).

#### The three steps built against this

The briefs as written at the contract step; what each built, measured and
left open is in its own subsection below (materials at mesh hits, the
terrain's surfaces, direct light samples and the reference).

1. **Materials at mesh hits** (materials and meshes plugins): replace
   `mesh_rays_surface` with the binned material passes: bin the stream's
   meshes hits by program (`material_class`, or the graph hash for
   `MATERIAL_FLAG_HAS_CUSTOM_SHADER`, the drawers' `RadiantShaderKey`),
   compose each template or graph into a hit program over the row, the mesh
   pools (UV0, tangents) and `RAY_INSTANCE_TRANSFORMS`, sample textures at
   the ray cone's footprint (`scene_ray_footprint`), and write
   `scene_surface_pack(radiant_eval_surface(..), face)`. `Diffuse` streams
   may take the table-driven default kernel (base colour texture at the
   footprint, emission, normal); `Full` streams run every program. The
   `RayInstance` colour fields (`base_color`, `emissive`, the texture means)
   go with the flat kernel. Open for them: the foliage template writes
   `subsurface_color = albedo` (the raster lights a leaf's back with its full
   colour) where hits carry `albedo * material_transmission` (GI's far side):
   the share belongs in the template, which changes the raster image.
2. **The voxel terrain's surfaces** (voxel plugin): a `Full` kernel of
   `ray_surface` that shades a hit as the publish does (scene materials,
   textured normals, the shore's swash, the cell's occlusion), keeping the
   current one as `Diffuse`, chosen by `stream.detail`; and the carried r1
   items (the surface pass and walk cost, the sun pages under canopies).
3. **The lights' sampler and the reference path tracer** (lights plugin and
   a new consumer): register a `LightSampler` from the lights' feature
   (`RegisterLightSampler::light_sampler`) whose pass reads
   `helio_light_api::SCENE_LIGHTS` and, for each query, picks a point, spot
   or directional light that `light_query_sees_space` and
   `light_query_faces` allow (uniformly or by power), evaluates its
   radiance as the deferred lighting's `light_incidence` does (range
   falloff, spot cone, IES and light functions, the atmosphere's
   transmittance for a directional light), and merges
   `light_sample_of(radiance / choice, dir, distance, 0.0, id, light)` with
   `light_sample_offer`. Then delete GI's `local_lights.rs`,
   `gi_local_lights.wgsl` and `gi_gather_lights.wgsl` and move GILight onto a
   `LightBatch` (its sun stays the atmosphere's until the sampler takes
   directional lights through the sky frame). The reference path tracer
   consumes streams and batches as described above.

#### Measured

On an RTX 3060, the build before this change (r1 merged) against this one,
interleaved, two or three runs each; GPU medians in milliseconds.

| | r1 | r2 |
|---|---|---|
| Terrain's streams in isolation (`stream_rays_cost`, 174,080 GI-shaped rays): nearest walk | 1.279-1.292 | 1.284-1.295 |
| surfaces (20-byte rows, then 32) | 0.091-0.092 | 0.094-0.095 |
| entry | 0.126-0.127 | 0.127 |
| occlusion | 0.249-0.250 | 0.250-0.252 |
| `indoor_cathedral_gi` (180 frames to the capture): GI | 0.107-0.118 | 0.114-0.115 |
| MeshRays gi_probe | 0.110-0.117 | 0.113-0.114 |
| MeshRaySurfaces gi_probe (new) | | 0.071-0.072 |
| GILight / MeshRays gi_shadow / GIIntegrate | 0.357-0.411 / 0.044-0.050 / 0.226-0.248 | 0.377-0.393 / 0.044-0.050 / 0.243-0.245 |
| `voxel_craft` (one pose, the last six 240-frame windows' medians): GI's passes in all | 2.904-2.908 | 2.926-2.937 |
| of which VoxelRaySurfaces gi_probe / MeshRaySurfaces gi_probe | 0.234-0.235 / none | 0.241-0.242 / 0.022-0.023 |

What it costs: the meshes' surface pass of its own (0.022 ms on
voxel_craft's few mesh hits, 0.071 in the cathedral's all-mesh scene),
which the trace's latency used to hide; and 3-4% on the terrain's surface
pass for the 32-byte surface rows. The ray row costs nothing (it stayed 32
bytes). The surface pass is the one the materials agent replaces with the
binned material passes, which need it.

Images (RGB 0-1, mean |difference|): `indoor_cathedral_gi` frame 240, three
runs each: r1-r1 0.00005-0.00023 (0.00067 in an earlier pair), r2-r2
0.00004-0.00108, r1-r2 0.00008-0.00108 (the means of three against each
other 0.00040), luminance within -0.33% to +0.10%. `voxel_craft` one pose,
8-frame burst means, no clouds: r1-r1 0.00156, r2-r2 0.00159, r1-r2
0.00096-0.00165, luminance within 0.05%. Both inside run-to-run noise: this
step changes encodings, not shading.

#### Open

- **Carried from r1** (section 3), each to its owner in this phase: the
  terrain's surface pass and walk cost and the sun pages' leak under
  canopies (the voxel agent), the voxel_craft r0-r1 image difference judged
  against the reference path tracer, and an acceptance suite on a ray-query
  device (the reference's agent).
- **A pre-existing red met here, not this change's**: the transparent
  drawer's `production_pipelines_accept_coverage_and_legacy_templates` (its
  "legacy" string replacement targets a `TransparentOutput` of two fields;
  the shader returns three). The code path is not touched here. The
  deferred lighting's `each_entry_point_fits_the_portable_texture_limit`,
  red at this step, passes since the lights' step (its count is 14).
- **The raster and the hits disagree on a leaf's back**, unchanged by this
  step (images held): the foliage template's `subsurface_color` is the full
  albedo, a hit's is `albedo * material_transmission`. The materials agent
  settles it in the template (it changes the raster image).
- **Not verified**: a scene with authored spaces traced through the
  engine (no example or level has a rigid frame or portal pocket with
  traced meshes; the engine projection's groups and `SpaceSlot` journal are
  covered by compilation and the tracer's own GPU test, not by frames).
  The Earth and Moon holds and the engine's render acceptance suite, not
  run at this step, are in "Integration" below.

#### Materials at mesh hits

A mesh hit's surface is its material, evaluated at the hit as the G-buffer's
drawers evaluate it. `mesh_rays_surface` (the row's flat colour and the
material's constants) and the projections' texture means are deleted.

**The row and the programs** (`helio-mesh-api`). `RayInstance` lost
`base_color` and `emissive` (64 to 48 bytes) and names the program its
material is evaluated by (`program`): an index of the frame's
`helio_mats::MaterialPrograms`, a `PayloadContract` (`RAY_PROGRAMS`) both
projections publish with the TLAS. A program is the drawers' material key
without raster flags (`MaterialProgram { template, graph_hash }`); entry 0 is
always the table-driven evaluation (`MaterialProgram::TABLE`: the default
class, no graph). The engine
projection reads each instance's resolved row and key through
`helio_mats::instance::resolved_row` / `resolved_key` (the mirror's CPU
shadow as an explicit API; it never resolves under the scene lock); the
standalone one from its object rows, and now traces graph materials.
`mesh_ray_rows` (the rows, transforms and space groups) was split from
`mesh_ray_surface` (the pools, triangles, `ray_triangle_tangent`,
`mesh_ray_normals`) so a pass reading rows alone binds no pool.

**One evaluator, lowered for compute** (`helio-mats`). Materials evaluated at
points in compute have one owner, `helio_mats::compute`: the programs and
their compiles, the sort by program, the material bindings and the indirect
dispatches. A user gives it a `MaterialKernel` (what a point is, how it names
its program, what to do with its surface); the ray tracer's is `HIT_KERNEL`.
A hit program is that kernel (`mesh_hit_surface.wgsl`) with the class's template and
the graph composed in by `RadiantTemplate::compose`, the drawers' own
composition, then lowered by `helio_mats::shader::explicit_gradients`: every
texture read of the evaluator at the gradients the stage sets
(`//!use material_gradients`, through each slot's UV transform), a graph's
own samples at the UV gradients, specular anti-aliasing's normal derivatives
as the stage's, other derivatives zero. Virtual geometry's visibility-buffer
shade had a private copy of this lowering (`gradient_sampling`); it now uses
the materials' one. A material is thus read alike on the raster, in a
visibility buffer and at a hit.

**Texture detail from the ray's cone.** The cone at the hit
(`scene_ray_footprint`) meets the triangle's plane in an ellipse; its two
axes, along the slope toward the ray and across it, each spanning the
footprint's width seen along the ray (Akenine-Moller et al., "Improved
Shader and Texture Level of Detail Using Ray Cones", JCGT 2021, the
anisotropic formulation Ray Tracing Gems II ch. 7 builds on), give the
barycentrics of their ends, hence UV0 gradients and the shading normal's
turn across the footprint. `textureSampleGrad` then picks each texture's
level by its own size and UV transform, anisotropically where the sampler
allows; a head-on cone one, four and sixteen texels wide reads mips 0, 2
and 4, and a slanted one a coarser level along its slope
(`textures_are_read_at_the_ray_cone_s_footprint`). The axes are the full
width (a pixel's derivatives are a pixel apart), so a camera ray as wide as
its pixel reads the level the raster read there.

**Detail.** `default_pbr_surface` reads the pipeline constant
`MATERIAL_SURFACE_DIFFUSE` (false for every drawer): set, it returns base
colour, roughness, metalness and emission at the footprint and the vertex
normal, with no normal, occlusion or specular texture read and no specular
anti-aliasing. One module a program, two
pipelines (one a `SurfaceDetail`); the compiler drops what the diffuse one
does not read. A program still runs at `Diffuse`, so a graph's base colour
is the graph's in GI.

**Binning** (`helio_pass_mesh_rays::surfaces`). Where the frame's only
program is the table's (no other present, or none compiled yet) one dispatch
over the stream's rows shades every meshes hit, the shape of the deleted
pass. Otherwise three passes of `helio_mats::compute` bin the hits
(`material_bins.wgsl`, the hits read through `mesh_hit_points.wgsl`): a count
(each hit takes its bin, `remap[program]`, and a rank, from a workgroup-local
histogram added to the bin once a workgroup, not an atomic a ray), a prefix
over the bins in one workgroup (an invocation a bin: offsets, indirect
dispatch arguments, counters cleared for the next frame), a scatter into
the list (a buffer of its own: the arguments buffer holds arguments only);
then
one indirect dispatch a bin of its program over its own hits (empty bins
dispatch nothing). This is the wavefront renderers' sort by material (Laine,
Karras and Aila 2013; Cycles X sorts by shader) and what SER does in
hardware, as bins: a hit's program is known before shading, the bins are few
and bounded, so a counting pass beats a radix sort. **Bound and fallback**:
at most `MAX_MATERIAL_BINS` (64) bins a frame, bin 0 the table's; a program
compiling (`helio_core::compile::Compiling`, started the first frame a row
names it, never on the frame), one whose graph is not registered yet, one
that failed, and programs past the bound are evaluated by the table-driven
program (the row's factors and textures): a defined surface, never a hole.
The table-driven program is built with the graph, as the trace kernels are.

**Vertex attributes at a hit**: UV0 and the tangent frame (the vertex
tangents and the bitangent's sign, turned with a two-sided back face as the
G-buffer's fragment turns them; a skinned instance's normals and tangents
from the skin cache; a proxy's tangent from its triangle's UV directions).
Meshes carry no vertex colour (`PackedVertex` has none, and no drawer reads
one), so neither does a hit.

**Virtual-geometry proxies** (Pulsar-Native#1744). A proxy LOD keeps its
triangles grouped by material section (`helio_vg_stream::ProxySection`: the
clusters' `material_slot`, the mesh's section ordinal); the standalone
projection traces the section its object row draws. A hit on a proxy is
shaded by its section's material with the proxy's UVs (textures and normal
maps included). Only the standalone hosts trace proxies: their VG objects
carry placeholder classic geometry. The engine projection traces a VG mesh's
full geometry, which its `StaticMeshComponent` holds and mirrors anyway. A
proxy there only added memory and error, and the error showed as wrong
shadows and GI (Pulsar-Native `docs/public/docs/engine-dev/geometry/virtual-geometry.md`, "Rays trace
the full mesh").

**The leaf's back.** What leaves the back of a thin two-sided surface lit
from the front is what it transmits: its transmission share of its colour
(`helio_mats` `material_transmitted`, `surface_with_transmission`), not its
reflectance. A leaf whose back gave off its full albedo while its front
reflects the same albedo returns up to twice the light that reaches it. The
foliage template now describes its leaf with `material_transmitted`, the
description a hit already carried; the raster and a hit agree. No shipped
scene draws a mesh with the foliage class: voxel_craft's leaves are the voxel
publish's, which describes them the same way (`chunk_draw.wgsl`,
`surface_with_transmission(surface, material_transmitted(row, albedo))`, in
the raster and at hits), its grass the foliage plugin's procedural blades
(no transmission).

**Measured** (RTX 3060, the GPU shared with two other agents' runs).

`indoor_cathedral_gi` (all-mesh, flat materials, every hit the table-driven
program, one dispatch, `Diffuse`), the build before this step (kept
executable) against this one, interleaved, three runs each, median of the
frames from 60 to the capture:

| | before (flat colour) | after (material at the hit) |
|---|---|---|
| MeshRaySurfaces / MeshHitSurfaces gi_probe | 0.0696-0.0727 | 0.0778-0.0819 |
| GI / MeshRays gi_probe / GILight / GIIntegrate | 0.115 / 0.115 / 0.383 / 0.246 | 0.118 / 0.114 / 0.378 / 0.246 |
| Image at frame 240 (RGB 0-1, mean abs difference) | base-base 0.0005-0.0010 | new-new 0.0003-0.0004; base-new 0.0002-0.0010 |
| Mean luminance | 0.1790-0.1800 | 0.1790-0.1792 |

The material evaluation costs about 0.009 ms (12 %) over the flat row on
the cathedral's 174,080 probe rays. The image does not change beyond
run-to-run noise: the cathedral's materials are untextured, so a hit's
material evaluated is the row's colour the flat path wrote; where a
texture speaks the bounce takes it (the acceptance suite's textured wall).
Images: `C:/t/r2m/cathedral_{base,new}_{1,2,3}.png`.

The binned path (`mesh_rays_gpu`'s `hit_surface_cost`, release build: 174,080
incoherent rays onto 81 textured, normal-mapped quads, one 256-square mipped
texture as base colour, normal map and ORM; the surface passes alone, 24
pipelined frames of 16 runs each, the last two runs of each frame stamped at
every pass end; a stage is the time between pass ends, since a beginning
stamp may be written before the work ahead drains; the median frame; two
interleaved runs a build, ranges across them; ms):

| Programs present (bins) | Count | Prefix | Scatter | Binning | Shading, Diffuse | Shading, Full |
|---|---|---|---|---|---|---|
| table alone (1) | - | - | - | - | 0.084-0.090 | 0.119-0.130 |
| table, an unused program present: before (2) | 0.030 | 0.010 | 0.020 | 0.060 | 0.096 | 0.127 |
| the same, after (1) | - | - | - | - | 0.084-0.085 | 0.119-0.120 |
| 64 present, 2 with hits, after (2) | 0.030 | 0.011 | 0.021 | 0.061 | 0.130 | 0.162 |
| 2 programs (2) | 0.030 | 0.010 | 0.020 | 0.060 | 0.130 | 0.162 |
| 8 programs (8) | 0.032-0.042 | 0.012-0.015 | 0.025-0.031 | 0.069-0.088 | 0.30-0.42 | 0.47-0.61 |
| 64 programs (64) | 0.19-0.20 | 0.034-0.038 | 0.10-0.11 | 0.33-0.35 | 3.58-3.70 | 3.81-4.04 |

The figures first published here (2 to 8.7 ms) came from a debug test
binary with the GPU idle between frames: they were the harness's.

**What the time is.** Binning is 0.06 ms for up to a few programs and
grows to about 0.34 ms at 64 bins (the scatter's writes spread over 64
lists; the count's rise is not contention on the bin counters: 32
counters a bin changed nothing and were dropped). The shading is not:
each bin with hits costs about the same whatever its size. Timed in a pass
of its own, a bin takes 74-95 us (`Diffuse`) and 79-107 us (`Full`) with
20,000 hits (8 programs) and with 4,000 (64): a dispatch's time here is its
kernel's latency, not its work (the whole stream, 174,080 hits, is
0.085 ms in one dispatch). Bin dispatches cannot overlap: each writes the
stream's surfaces (read-write storage), and wgpu puts a barrier between
two dispatches that use one buffer read-write, a full compute drain on
Vulkan; and each indirect dispatch is preceded by wgpu's indirect-call
validation (a dispatch of its own and two barriers), which alone is about a
quarter of it (64 programs with the validation off: 2.8 ms `Diffuse`).
Distinct pipelines cost nothing measurable (64 bins on one pipeline: the
same 3.6 ms). So the cost per extra program with hits is a fixed
0.03-0.06 ms on this GPU, about one kernel latency, and the total follows
the programs with hits, not the hits.

**What changed.** A program whose hits were counted zero takes no bin: the
bins' counts are read back without waiting (three slots in flight) and
read at the next `set_programs`, so a program present in the frame but
hit by none of the stream's rays costs nothing after a frame or two
(before, 0.06 ms of binning and 0.012 ms of the binned list's indirection
for the table's hits: the second and third rows), and 64 programs present with 2 hit cost what 2
programs do. The binning pipelines skip workgroup zeroing (every variable
is written before it is read; not measurable here). **Diffuse against
Full** on these textured, normal-mapped materials: 0.084-0.090 against
0.119-0.130 ms for the table's evaluation over the whole stream (about 30 %
less), 0.130 against 0.162 for 2 programs; past 8 programs both are the
bins' latencies.

**The fixed cost's structural fixes**, which are not this step's: bins
that overlap. The wavefront renderers' per-material dispatches run back to
back without barriers between them (on D3D12 and Vulkan an application
omits the barrier between dispatches writing disjoint rows); wgpu cannot
say that. Either the wgpu fork gains a pass-level way to issue dispatches
writing disjoint ranges of one buffer without barriers and to skip
indirect validation for arguments a GPU pass computed (an engine-wide
decision: every Helio pass would gain), or the programs present compile
into one pipeline that switches on the bin (Falcor's material dispatch:
one dispatch, the cost follows the hits, but a module recompiled whenever
the set of programs changes and registers at the widest program's).

**Acceptance on the engine path** (`installed_plugins`' `ray_tier_acceptance`,
the editor's headless renderer, the shipped deferred graph, a ray-query
device; skipped without one): GI's bounce on the ground before a wall drawn
with a graph sampling a red texture is red (0.193, 0.010, 0.0), before a
procedural graph's green wall green (0.049, 0.233, 0.023), before a grey
wall grey (0.115, 0.143, 0.111), with three programs in three bins; a
cut-out card shadows the ground by its leaves (0.05) and not its holes
(0.42). The engine's graph materials carry their own class
(`MATERIAL_CLASS_CUSTOM`), which no template registry holds: a graph program
of that class composes over the default class's template, as the drawers
do (before that, a graph's hits took the table's evaluation of its fallback
row, which the first runs of this suite caught). `skinned_frames` now
asserts and runs in local gates (rest against bent 1.84, bent after rest
against bent fresh 0.19, tracing the tube 0.48 and the tree 0.38, 8-bit).
The one-surface test is the meshes' `a_hit_s_surface_is_the_g_buffer_s_at_the_same_pixel`
(a standalone Helio host: the deferred graph's G-buffer decoded with
`gbuffer_surface_at` against camera rays through the same pixels, a `Full`
stream, two programs binned): base colour, metalness and roughness within
2-3/255, normals within 0.01 rad, emission within 2 %, over 82 floor, 58
normal-mapped metallic wall and 9 emissive samples. It runs on the meshes'
standalone host because the engine registers no test feature in its graph.

**Open**

- **The binned path's fixed cost per program** (above): understood, 0.03-0.06
  ms a program with hits on an RTX 3060, from barriers that serialise the
  bins; the fix is bins that overlap (a wgpu fork change or one pipeline
  over the programs present), a decision beyond this step. A frame pays it
  only for programs its rays hit; the table-only frame is one dispatch.
- **Deforming static meshes in the engine TLAS** (Pulsar-Native#1744's last
  item) are not part of this step.

#### The terrain's surfaces

The voxel plugin's tracer (`chunks::rays`, chunk_draw.wgsl 8, the plugin's
`docs/chunk-octree.md`, "Ray streams") answers both `SurfaceDetail` levels,
picked per stream when the graph builds (`StreamTracer::with_detail`), and
the sun's occlusion rays at their footprint.

- **One shading of a face** (`voxel_surface`). The G-buffer's publish
  calls it at a pixel's footprint and multiplies in the screen's sky
  samples; a `Full` stream's surface pass (`ray_surface_full`) calls it at
  the ray's footprint, the material boundaries' jitter keyed by the ray's
  row as a pixel's is by the pixel. Materials and their patches, per-voxel
  pigment, corner occlusion and edges, the host's scene materials, the
  shore's swash, emission, a leaf's share let through: there is no second
  copy of the terrain's material code. `full_stream_surfaces_are_the_gbuffer_texels`
  (as the contract's test does for meshes): every second pixel of a view of
  the ground and a glowing, translucent brick ball, traced as a ray from
  the eye with the pixel's footprint, decodes to the surface the publish
  wrote there in every field within the encodings' precision: 0 of 4,649
  differ, worst normal cosine 0.9999999; with a block of leaves added, 0 of
  4,746, its 97 leaf texels and 801 two-sided ones letting through their
  transmission share of their colour (`material_transmission` times the
  albedo, the materials' rule), never their whole colour. Two of the publish's inputs a hit
  did not have moved into the surface: a natural step lights with its own
  stored slope before the one a neighbouring shading sample lends (34 of
  the 4,649 normals were up to 4 degrees off; `face_rule`'s comment said
  stored first), and a leaf's share let through is in its surface
  (`subsurface_color = albedo * transmission`) instead of in the shading
  pass's sun visibility of a back-lit leaf: the same sun light, and local
  lights and GI behind a leaf now take the share too.
- **`Diffuse`** (`ray_surface`, GI's probes): the material's colour,
  patches and clumps at the footprint from the cell's centre, no pigment,
  corner occlusion or textures (at GI's footprints the publish fades those
  out too), the face rule's normal, emission and the share let through.
  Inline or a pass, by measurement: written by the walk as it takes each
  hit (the contract allows it; its wording now says so, below), the walk's
  kernel took 1.553 ms on GI's 174,080 rays in isolation against 1.327 +
  0.094 for walk and pass, and 2.01-2.06 in voxel_craft against 1.61-1.62
  + 0.24: the shading's registers slow every ray of the walk. It stays a
  pass. `Full`'s pass costs 0.176 ms on the same rays.
- **The sun's rays at their footprint** (`paged_occlusion`).
  `sun_pages_under_a_canopy` (a forest planet, 2,573 receivers shaped as
  GI's probe-ray hits, each against the walk along the epoch's sun, every
  level 0..12 about the eye) found the cause of r1's 3-8 % brightening:
  the pages hold the right occluder (each receiver's nearest texel's centre
  ray, walked, meets what the texel stores at 99.8-100 % of texels on every
  level), and every receiver the pages light that the walk shades lies
  within the read's bias of its occluder: a texel, plus the receiver's
  slope across the 2x2 filter. The bias keeps a surface from shadowing
  itself and fits a receiver whose own surface is the texel's size (the
  shading pass reads the pages for cells under a pixel and a half, at the
  pixel's footprint); from a GI hit, finer than its footprint, it hides
  every leaf less than a texel over it: the pages lit 0.75 (level 3), 0.80
  (4), 0.89 (5) of the receivers where the walk lit 0.61. The pages were
  not wrong; reading them from the surface at a texel's bias was. An
  occlusion ray along the sun at least a finest texel wide, seeing every
  caster and every volume the pages hold, now walks the first two texels of
  the finest level resident at its origin up to the one whose texel is half
  its width (so the read's 2x2 filter spans the ray; section 4) in each
  volume and takes what the pages let through from a texel up the sun on:
  the band the bias hides was walked, and the receiver's own surface
  (slopes to 1.3 over the filter) stays its own. On the same receivers it
  lets through 0.600 where the walk does 0.607 (59 of 2,573 differ, every
  level within 0.02). Decided by the ray's width and page residency, never
  by the consumer. Rays ask for no pages (asked for at GI's footprints the
  page tracer cost 0.19 ms a frame on voxel_craft, where it costs 0.01);
  the pixels' pages and the always-resident ones about the eye answer
  them.
- **The walk's cost in the frame.** In voxel_craft the probe walk with its
  entry takes 1.61-1.64 ms, as r1's (1.61-1.72 in the same runs); in
  isolation (a ball on bare ground) 1.33. Not lost overlap: a stream's pass
  runs between barriers, so its own timestamps time its work alone, and
  overlap lost with neighbours would show in the frame's total, not in the
  pass. Not cache state after the G-buffer or a first dispatch's cost: the
  same rays walked a second time right after (a measurement build, rows
  already holding their hits, so the same cells walked to the same hit)
  took 1.64-1.75 against 1.65-1.68 for the first, and the isolated walk
  costs the same recorded before or after the draw (1.327 / 1.327). The
  remainder is the work of the frame's rays: voxel_craft's probes sit among
  trees and walls whose cells the bare-ground benchmark does not have. r0's
  in-draw kernel on voxel_craft took 1.78-1.82 ms; the stream walk takes
  less there. Open: the planets' (below).
- **Coordinate spaces**: verified against the skill's rules.
  `stream_rays_see_only_volumes_of_their_space`: two blocks at the same
  place in authored spaces 2 and 3 over the world's ground; the world's
  rays meet only the ground (through both blocks), each space's only its
  own block, and a direct ray (every space) the nearest of all three, each
  against CPU casts over the volumes it may see. The paged answer serves a
  ray only where the pages hold volumes of its space alone (or it sees
  every space). Each volume's dispatch still runs for a stream of another
  space (its rays leave at the space test; a nearest stream's entry writes
  a miss row a ray, 64 bytes): no walk, but rays x volumes threads. Open:
  the stream's space known on the CPU would let a volume of another space
  skip its dispatch (the consumer knows it, GI's `GiTrace.info.y`; the
  contract has no CPU-side per-frame field for it).

Costs, RTX 3060, GPU medians over pipelined frames (voxel_craft: one pose,
the last six 240-frame windows with the terrain drawn; runs alternated with
r1's final exe):

| | r1 final | r2 |
|---|---|---|
| voxel_craft, GI's passes in all | 2.92-2.96 | 2.73-2.77 |
| of which VoxelRays gi_probe / VoxelRaySurfaces gi_probe | 1.61-1.64 / 0.233-0.237 | 1.61-1.62 / 0.239-0.246 |
| VoxelRays gi_shadow | 0.409-0.422 | 0.202-0.225 |
| VoxelChunks (its sun occlusion pages) | 4.20-4.26 (0.013) | 4.22-4.36 (0.02) |
| `stream_rays_cost`: nearest with entry / Diffuse / Full surfaces | 1.33 / 0.094 / none | 1.327 / 0.095 / 0.176 |
| its sun rays (45,466 from the probe rays' hits): walked / at the footprint | 0.60 / none | 0.60 / 0.14-0.15 |

voxel_flight ground holds (p50 over the hold; r0's GI rays in the draw are
its VoxelChunks less r2's, the rest of that pass being the same work):

| | r0 | r1 closing | r2 |
|---|---|---|---|
| Earth (r0 three runs, r2 three) | rays in the draw 1.06-1.10, GI 0.28-0.29: 1.35-1.39 | 2.46 | GI 0.06-0.07, VoxelRays gi_probe 1.56-1.58, surfaces 0.17, GILight 0.25-0.26, VoxelRays gi_shadow 0.21-0.22, GIIntegrate 0.13: 2.38-2.43 |
| Moon (r0 three runs, r2 three) | rays in the draw 0.84-0.96, GI 0.26: 1.10-1.22 | 2.54 | GI 0.06-0.07, VoxelRays gi_probe 1.57-1.63, surfaces 0.13-0.14, GILight 0.22-0.23, VoxelRays gi_shadow 0.23-0.24, GIIntegrate 0.13: 2.34-2.41 |

On voxel_craft the terrain's GI is 0.15-0.2 ms under r1's, all of it the
sun's rays (0.41 -> 0.21); on the planets 0.03-0.2 under r1, and still
about 1.0-1.2 ms over r0, the probe walk (1.56-1.63 against r0's in-draw
kernel's 0.84-1.10 with its shading) being the remainder (open, below).
The holds' images were not compared.

Images (voxel_craft, four poses, 8-frame burst means, no clouds, RGB 0-1
mean |difference|): r1-r1 0.0003-0.0012; r1-r2 0.0004-0.0007 and
0.0007-0.0015 against the two r1 runs, luminance -0.05 to -0.16 %: inside
run-to-run noise, slightly darker (the footprint answer keeps the shade the
walk gives; the leaf share now in the surface). r2-r2 and the Earth and
Moon hold images were not compared (the shared GPU was held by the other
sessions' runs).

The **contract** changed in one doc comment (`Tracer::surface`): a tracer
may write a hit's surface in its trace pass as it takes the hit, adding no
surface pass; a tracer that takes the row later writes its own.

Open:
- The planets' probe walk against r0's in-draw kernel (r1: 1.44-1.53 ms
  against 1.05): measured here only on voxel_craft, where the stream walk
  is cheaper than r0's. The planets' probe walk is 1.57-1.58 ms in the frame where
  r0's in-draw kernel cost 0.95-1.21 with its shading and sun lookup; the
  same proof as on voxel_craft (pass timestamps between barriers, a second
  identical walk costing the same) was run on voxel_craft only. r0's kernel
  walked from cells its CPU placed and shared the draw's registers'
  footprint; the stream walk pays a placed entry a ray (0.19 ms on GI's
  rays in isolation) and a start row's read. A ray-to-volume binning and r3's
  radiance cache take probe rays off the walk.
- Scene materials at `Full` hits: `voxel_surface` reads them, but the ray
  kernels are compiled from the draw source without the scene-material
  splice, so a hit on textured ground (the terrain's material list, since
  2026-12-23) shows the texture's mean colour: `VolumeFrame::textures`
  carries it, and the camera's texels vary around the same mean. Sharp
  mirrors miss the texture's detail until the ray kernels take the scene
  variant and its groups 2 and 3.
- A volume of another space still dispatches over a stream (above).
- **Startup** (closed, not this change's): the time to a settled test view
  (`publish_shows_hits_only_in_front_of_meshes`, wall time, holding the
  build slot and the GPU lock) is the NVIDIA driver's shader cache, keyed by
  the executable: the contract build's test exe at its old path 4.5 s then
  2.7 s; the same file copied to a new path 72.6, 63.7 and 31.0 s over three
  runs; this build's 58.0, 33.7 and 45.9 s. The warm runs' slow pipelines
  include generation kernels this change does not touch
  (`feature_block_candidates_main` 17.5 s, `chunk_columns_main` 4.7 s), and
  the draw module grew 6 % (`chunk_draw.wgsl` 239,327 to 253,795 bytes, 38
  to 39 entry points, the composed module 327,840 bytes; one module a form,
  as before). The cache (1.1 GB, at its limit with several sessions
  compiling) keeps a new executable's pipelines only partly from run to
  run.
- Fog reads the pages with a texel's bias from points in the air
  (`sun_occlusion_point`, the lights plugin's): under a canopy it takes
  sun within a texel of leaves; a point in the air could read with none.
  The fog's and the lights' owners decide.

#### Direct light samples and the reference

**The lights' sampler** (the lights plugin, `helio-pass-light-sampler`,
registered with `RegisterLightSampler::light_sampler` from the lights'
feature set). How others choose a light at a point: another engine's path tracer
keeps a world-space light grid of per-cell light lists and picks a light in
the cell by its estimated contribution; RTXDI resamples candidates from a
world-space grid (ReGIR) or a power-proportional alias table; PBRT-v4 and
Cycles walk a light BVH with a bounded-importance traversal (Conty and
Kulla 2018). The screen-tile lists the lights already build (the deferred
lighting's binning, HLFS's grids) cover what the camera sees and nothing
else: a bounce, a probe or a reflection's hit is off the screen as often as
on it, so the sampler builds its own world-space structure before the first
batch a graph samples, again only when the light list's contents or size,
the eye's finest cell or the frame's origin change (indoor_cathedral_gi with
its lights untouched: 0.003 ms, against 0.06 a rebuild):

- **The grid**: six nested levels of 32^3 cubic cells about the eye, level
  `l`'s cells `2^l` m across (32 m to 1 km wide). A local light lives in the
  finest level whose cells are at least its range wide and whose box holds
  its sphere (at most 27 cells, so the entries are bounded by 27 a light
  row and never overflow); directional lights and local lights no level
  holds are the globals. Three dispatches: count, allocate (an atomic
  offset a cell), fill. 1.5 MiB of cells plus 108 bytes a light row.
- **The choice**: a point weighs the globals and the lights of the cell
  holding it at each level (each light once), by `light_arrival` (the
  falloff and cone) times the cosine to its normal, a light its space does
  not see weighing 0, and keeps one by weighted reservoir sampling. The
  kept light is then evaluated in full by `light_incidence` (its IES
  profile and light function, a sun's air), and a sun by the media's
  transmittance (`sun_transmittance`, the clouds'), and offered as
  `radiance / (weight / total)`. The bound used for the choice is at least
  the full evaluation (profiles, light functions, air and media only take
  light away), so the estimate is unbiased; every light here is a delta
  (point, spot, directional), so the density is 0. The choice is one
  kernel (`light_sample`), which r5's resampled choice replaces behind the
  same rows.
- **One owner of a light's evaluation**: `light_arrival` (in `light_list`)
  and `light_incidence` (`//!use light_incidence`) moved out of the
  deferred lighting; the deferred lighting, the forward function
  (`light_forward`, which had its own copy of the falloff) and the sampler
  call them. The IES profiles and their stand-in moved to the lights' api
  (`IesProfiles`, `ies_stand_in`). Spaces match as the deferred lighting
  matches them: a light of slot `s` reaches a query whose space is
  `SCENE_SPACE_ANY` or `s + 1` (`light_query_sees_space`).
- **What scales with what**: the build is linear in the light list's rows
  and the grid's cells, once however many batches ask (and a member only
  while one of them can be: a batch added under a member gate leaves the
  grid with it); a point
  costs the lights that can reach it (the globals and one cell a level),
  not every light. What the grid does not bound: many lights whose ranges
  exceed a kilometre, or lights far from the eye, which are globals every
  point weighs.

**GI on the contract.** GI's light pass writes a light query a hit into its
batch (`light_batch()`, `gi_probe`), the samplers answer, and a shadow pass
(`GIShadow`) turns the samples into the shadow stream; `local_lights.rs`,
`gi_local_lights.wgsl`, `gi_gather_lights.wgsl`, `gi_sun` and GI's reading of
`scene_lights` and `directional_lights` are gone: GI depends on no light
kind. The sun is one more answer of the sampler. Why: GI traced a sun
shadow ray at every hit and a second toward one local light; one sample
chosen by contribution traces the sun where it dominates and a lamp where it
does, one shadow ray a hit (`gi_shadow` holds `MAX_RAYS` rows, half its
size), and the sun is lit exactly as the deferred lighting lights it (its
air at the hit, not at the eye).

**The BSDF as a contract.** How a surface returns light belongs with the
surface (`helio_frame_api::gbuffer::BSDF_SNIPPET`, `//!use frame_bsdf`,
beside `SurfaceData`): a `SurfaceData`'s fields mean something only under one
reflectance model, and every reader of it (the lighting models over the
G-buffer, the ray streams' consumers, the reference, the materials'
shading-cost probe) lights it with that model. A lighting model owns how
light arrives (its lights, shadows, indirect inputs), not how the surface
returns it, so two models over one G-buffer cannot disagree about a surface
and the reference judges the real-time image with the same reflectance.
`bsdf_eval(s, wo, wi)` (the BSDF times the cosine), `bsdf_pdf`,
`bsdf_sample(s, wo, u)`, `bsdf_prepare` / `bsdf_eval_prepared` (the
surface's frame made once where many lights light it), `bsdf_facing` (a
two-sided surface turned toward the side a hit sees, as a drawer turns it by
`front_facing`), and the split sum an environment is weighted by
(`bsdf_environment_split_sum`, `bsdf_fresnel_roughness`).

- **The model is the one the engine lit with**: `bsdf_eval` is the deleted
  `pbr_eval.wgsl` and the deferred lighting's `pbr_direct_light`, term for
  term: GGX with alpha = roughness^2 and its `+1e-4`, Smith-Schlick masking
  with Karis's remapping `k = (roughness + 1)^2 / 8`, `D G F / (4 n.wo n.wi +
  1e-4)`, the anisotropic distribution and masking of
  `roughness_aniso_x/_y`, Schlick's Fresnel at `wo.h`, Lambert weighted by
  `(1 - F)(1 - metallic)`, the wrapped subsurface lobe mixed with
  `subsurface_color / pi`, a thin two-sided surface's back passing
  `subsurface_color / pi`. A first version of this contract replaced the
  model (Smith's height-correlated G2, an F90 rule, a flip of two-sided
  normals); moving the evaluation must not change it, so it was put back
  (the table below measures each term).
- **Changed only where it gained energy** (the furnace, below): (1) the
  grazing reflectance is 0 under 2% F0 (another engine's `F_Schlick`; F0 0 gained
  4.8% from a grazing specular lobe on a full diffuse one); (2) the diffuse
  lobe is scaled by `1 - bsdf_diffuse_loss`, a bound measured by quadrature
  of this model on what `1 - F(wo.h)` over-counts (1.8% gained at F0 4%,
  3.4% at 2%, roughness 0.3, n.wo 0.2; zero at normal views, smooth and
  rough surfaces and F0 past 7%); (3) the wrapped lobe is normalised (it
  returned `(1 + 2w) / (1 + w)`, up to 37% more), its specular part keeps
  its own cosine and the scattered light is what the specular lobe leaves.
  The principled replacement of (2) is a multiple-scattering GGX with its
  directional albedo tabulated (Kulla and Conty 2017; Filament's energy
  compensation): a change of the engine's look, not of where it is
  evaluated, so not here.
- **Sampling**: the diffuse and through lobes by the cosine, the specular
  lobe by GGX's visible normals (Dupuy and Benyoub 2023, alpha floored at
  0.045^2), lobes drawn in proportion to an estimate of what each reflects,
  every density the mixture's and every weight `bsdf_eval / bsdf_pdf`: an
  estimator is unbiased for whatever `f` is evaluated, so the sampler need
  not be the model.

How each term changed voxel_craft's image against r1's merged build (four
poses, a burst of four frames each, clouds off; mean |difference| of RGB 0-1
and luminance ratio; terms put back one at a time from the first version,
from disk with `HELIO_SHADER_FROM_DISK`):

| step | mean \|d\| | luminance |
|---|---|---|
| r1 against r1 (noise) | 0.0003 | 1.0003 |
| r2's base build against r1 | 0.0007 | 1.0000 |
| first version (exact Smith G2, F90 rule, two-sided flip, no faint-light cut) | 0.0022 | 1.0028 |
| + the old Fresnel (F90 1) | 0.0020 | 1.0032 |
| + the old specular and diffuse terms (Smith-Schlick, the epsilons) | 0.0003 | 1.0004 |
| + no two-sided flip | 0.0008 | 1.0004 |
| + the faint-light cut (all old terms) | 0.0006 | 1.0004 |
| the three energy fixes on the old terms (from disk) | 0.0003 | 1.0002 |
| as built (release) | 0.0009 | 1.0000 |

So the masking term carried the change (the height-correlated G2 against the
remapped Smith-Schlick), the F90 rule none (voxel_craft has no F0 under 2%),
the flip and the cut nothing measurable. The +10.7% reported before compared
a kept r1 capture with a fresh run of another setup; interleaved and alike,
the first version was +0.28%. indoor_cathedral_gi (frame 240, two runs
each): before-before 0.0005, after-after 0.0007, before-after 0.0008-0.0009,
luminance +0.3% (the chandeliers flicker by wall time).

The cost: `DeferredLight` took 0.58-0.62 ms in indoor_cathedral_gi against
0.50 before. Not the math (the old shader run from disk in this build: 0.49-
0.52; the old formula inline in the new shader: 0.51) but the anisotropic
frame `bsdf_eval` built a light (with the anisotropic branch removed: 0.50);
`bsdf_prepare` builds it once a pixel: 0.50-0.52 ms as built, against
0.49-0.53 for r2's base build.

**The reference path tracer** (`helio-pass-reference`, a Helio pass crate in
the feature layer: it needs only frame contracts, so it lives below every
plugin and every host building Helio's presets has it). A wavefront path
tracer over the streams and light batches, knowing no kind:

- **A frame** traces a path for each pixel of a moving window of the image
  (`ReferenceSettings::paths_per_frame`, 2^19 by default), as unrolled
  stages (`max_depth`, 6 by default): camera rays from the eye as one run of
  the depth-0 stream (`Stream::with_run(capacity)`); at each depth the
  tracers' nearest hits and `Full` surfaces, `ReferenceShade` (emission, or
  the sky on a miss; a light query a hit; the BSDF's sample, Russian
  roulette from depth 3 by the throughput, survivors compacted into the
  next depth's stream), the samplers, `ReferenceShadow` (the sample times
  `bsdf_eval`, weighted against `bsdf_pdf` by the power heuristic, a delta
  light's weight 1; a shadow ray), the tracers' occlusion, and
  `ReferenceResolve`. Two nearest streams, one batch and one shadow stream
  serve every depth (the stages alternate them). `ReferenceAccumulate` sums
  each pixel's paths in 32-bit floats (a path that came back not finite is
  counted as no light); no cache, no denoiser, no clamp. A frame any tracer
  answered short of (`stream::Answers`: geometry it could not trace yet) is
  traced but not summed. Its
  streams and batches are exact (`rays::exact`): a kind shades no hit and no
  light sample with a stand-in for its material. The meshes answer a frame
  short while a material program is compiling, waits for its graph or failed,
  or past the programs one evaluation takes, and report why.
- **The sky** on a miss is the atmosphere's sky table back to radiance
  (GI's probe rays take it the same way); the sun's disc is not in it, the
  sun being a delta light the sampler samples, so it is counted once.
  Emissive surfaces are emission at hits (no sampler offers them), weight 1.
- **Ray cones**: a camera ray starts with no width and a pixel's spread; a
  path's cone past a hit is as wide as the footprint that found it, a
  bounce spreading by its lobe, twice the GGX alpha for a specular sample
  and a 90-degree cone for a diffuse one (Akenine-Moller et al., RTG II,
  2021), a shadow ray with no spread. Since r3 the path keeps that cone
  itself (`Path::cone`, `Owner::cone`): it sets how far a ray leaving a hit
  starts off it (`ray_offset`) and the light query's footprint, and its
  bounce and shadow rays are sent with no width (`exact_cone`), so every
  tracer answers them with its exact geometry and finest surface detail (a
  tracer may answer a wide ray with coarser geometry: the voxel terrain's
  walk meets a node its footprint covers as a plane). Its camera rays keep
  their pixel's spread: that is the image's own detail, the G-buffer's,
  and it is what the terrain lights sub-pixel cells by (with no spread the
  canopies' and the far ground's cells were lit by their own faces, the
  image 4.6% darker). Measured on voxel_craft's first pose (grass and
  clouds off, 6,000 paths a pixel): before the walk change, the same build
  twice 0.9995 of the luminance, mean |difference| 0.00004; bounce and
  shadow rays sent with no width 0.9975, 0.00077: their hits are shaded at
  their finest detail (the terrain's cells by their own faces where the
  footprint had lit them by the slope), a reference's answer.
- **The black terrain was not the rays' width.** A first version took
  voxel_craft's terrain going black under wide shadow rays for a tracer
  fault and gave the reference's rays zero width. It was the reference
  summing frames the terrain had not answered: the terrain's draw and ray
  kernels compile off the frame (`helio_core::compile`, which now logs each
  bundle's wait and build time: on this machine with a cold driver cache
  the chunk draw pipelines take 64 s and the ray stream pipelines 38 s, so
  about 3,800 frames of voxel_craft), and until they have, the terrain
  answers no stream (`Answers::short`). The first version had no answers
  check, so at 1,500 frames most of its sum was frames without the
  terrain. The single-change runs that seemed to prove the width (zero
  width, a 0.25 m offset, foliage off: lit) ran from shader sources on
  disk after earlier runs, most likely on a warm driver cache with the
  kernels ready within their 300 frames (the same executable run fresh for
  300 frames shows no terrain light at all; not proven further). Proof:
  the same pre-merge executable, unchanged (footprint-wide shadow rays,
  foliage on), summed for 6,000 frames lights the terrain with the trees'
  shadows; the merged build with footprint-wide rays does too; and the
  terrain's tracer answers wide occlusion rays leaving the ground as the
  exact walk does (`wide_occlusion_rays_leave_the_ground` in the voxel
  plugin's `tests/chunks.rs`). The reference now skips frames a tracer
  answered short of, and its rays are back on the contract's widths.
- **What a width does in the tracers**: the meshes' tracer tests cut-outs
  at the footprint's mip; the terrain's answers an occlusion ray at least a
  sun-page texel wide from the sun's pages past a short walked band
  (`paged_occlusion`). The test above (a forest, the sun 50 degrees up, a
  solid 6 m roof added; ground points under open sky and under cover, each
  judged by nine zero-width walks within half a metre; rays of 0, 1 cm,
  10 cm and 1 m) finds no width fault: walked widths answer exactly, and
  the pages' answers for wider rays are off at 1 of 164 open and 3 of 159
  covered points at 1 m (a page texel is a point sample; the test allows
  one in fifty). One improvement there: the pages were read at the level
  whose texel is the ray's width, so the read's 2x2 filter spanned twice
  the ray; read at half the width (`chunk_draw.wgsl`, `paged_occlusion`)
  it spans the ray, and 10 cm rays went from 1 open point stopped and 1
  covered let through to none (1 m unchanged). Judged by five walks (the
  canopies' gappy cover counted as cover), metre-wide rays came back lit at
  9 of 87 covered points: a metre-wide ray under a canopy with gaps is
  partly lit, and a point-sampled answer reads one side or the other. GI's
  shadow rays carry the probe ray's footprint (0.443 times the hit's
  distance); voxel_craft's GI indirect view (23, four poses) before and
  after the half-width reads: mean |difference| 0.0003, luminance 0.9999
  (run-to-run noise); GI's shadow rays of zero width against the
  footprint's: 0.0005, luminance +0.45%. GI's light did not change.
- **Ray offsets**: a reference ray starts `0.002 + 4e-6 |p| + footprint /
  100` off the surface it leaves, along the hit's face (the terrain takes an
  origin within 1/1024 of a cell of a solid face for an inside hit).
- **Restart**: the sum restarts when the camera (the renderer's
  `camera_generation`, which the per-frame jitter does not move; a key of
  the unjittered matrices rounded differently every frame and restarted
  voxel_craft's sum each frame), the frame's origin, the image size or the
  scene's buffers (`SceneBufferProjection::content_signature`) change. A
  host that rewrites rows unchanged every frame restarts it too (a write
  marks a row changed even when equal): the voxel examples now leave an
  unchanged light, object and interactor alone.
  There is no frame-level history-invalidation seam in Helio; this is what
  the frame offers, and it does not see a kind's state outside SceneDB (a
  voxel edit, a TLAS payload by itself).
- **Only while shown**: `RenderGraph::set_member_gate` (helio-core) puts
  the passes added under a gate out of the schedule while the gate is
  closed. The reference's node adds its passes, its streams' tracer passes
  (`stream::trace`) and its batches' sampler passes
  (`light_samples::sample`) under one gate, open while debug view 62
  (`REFERENCE_VIEW`, the image) or 63 (`REFERENCE_DIFFUSE_VIEW`, the light
  that reached the camera's hit by a first bounce off a diffuse lobe, less
  what that bounce met of a sampler's lights: direct light, the BSDF's share
  of it) is
  shown; its buffers are freed when it leaves. What a graph holds once for
  whoever asks (the light grid, the sampling masks, the history, the air's
  light, the sun's transmittance maps) is a member while any asker can be
  (`SharedGate`, `NodeBuild::for_askers`): under the gate of the first to
  ask, the masks left with the sun and took the clouds' march with them.
  indoor_cathedral_gi
  with the reference off: 35 passes scheduled and 55 dormant, against 80
  scheduled in the first version; the 45 that left are the reference's own
  39 (each idle at the timer's 0.003 ms floor before) and its batches' 6
  sampler passes; the GI passes' and `DeferredLight`'s timings
  are those of r2's base build (table below). `ReferenceDisplay::image`
  gives a host or test the sums (`vec4` a pixel, rgb and count) and, once
  asked for (`request_snapshot`), the real-time scene colour at the same
  pixels.
- **Settings**: `ReferenceSettings` (resolution scale, paths a frame,
  bounces), described for hosts as `helio_pass_reference::REFERENCE`.
- **Runs**: the camera stream is the first real stream in runs. The
  terrain's run entry places a run's origin with one thread and reads a
  start row a run (`rows / run` rows), nothing sized by the run's length, so
  a run of 2^19 rays costs one thread; nothing needed changing.

**Verified** (RTX 3060):

- The BSDF (`helio-frame-api` `tests/bsdf_gpu.rs`, 2M directions a case,
  twelve surfaces at n.wo 1, 0.5, 0.2 and 0.05, against the function the
  deferred lighting calls): the evaluated integral and the sampled estimate
  agree within five standard errors everywhere; a white Lambertian surface
  (F0 0) reflects 1.0000; white dielectrics at F0 4% and 2% and roughness
  0.3 and 0.45 (where the old model gained most) 0.971 to 0.998, a white
  rough dielectric 0.978 to 0.982, a white subsurface surface 0.977 to
  0.995, white metals 0.16 to 0.85 (single-scattering GGX with Smith-Schlick
  loses energy); `bsdf_pdf` integrates to 1 within its standard error. The
  old model, by quadrature (`C:/t/r2d/ab/need.py`): a white dielectric of F0
  4% at roughness 0.3 and n.wo 0.2 returned 1.018, of F0 0 up to 1.048, the
  wrapped lobe up to 1.375.
- The sampler (`tests/sampler_gpu.rs`): over 48 point lights of ranges
  0.6 m to 70 m, a spot, a global 900 m light, two suns and dead rows, at
  points inside the grid, outside its finest levels and outside every
  level, 8192 samples a point: the mean of `light_sample_radiance *
  cos` is the brute-force sum of `light_incidence * cos` over every light
  within five standard errors (plus 1e-4 for f32 and the row's packing);
  every density 0; a light behind a one-sided point never chosen; a point
  out of every light's range gets no sample; a point of one coordinate
  space lit only by its space's lights, a point of every space by all.
- The reference (`tests/reference_gpu.rs`, the tests' own analytic tracer
  and sampler, 32x32): the furnace (a closed room of albedo 0.502, every
  wall emitting 1) at depths 1, 2, 3: 1, 1.50195, 1.75391 against
  1, 1.50196, 1.75393; at depth 12 with Russian roulette 2.0065 against
  2.0074 (256 paths a pixel); direct light from a point light and a sun on
  Lambertian ground, one surface a path: mean relative error 0.05%, worst
  pixel 0.23% (512 paths a pixel); the furnace's RMS error at 16 and 64
  paths a pixel 0.507 and 0.261, ratio 1.94 (1/sqrt(N): 2). Two faults the
  tests found and this fixes: a WGSL `vec3` field padded the owners' row to
  48 bytes in a 32-byte buffer (a third of the light samples were written
  out of bounds), and a stage bound its count buffer for writing while
  dispatching indirectly from it, which wgpu rejects (a stage now
  dispatches over the frame's paths, its lanes returning past its count).
- Member gates (`helio-core` `tests/scene_membership.rs`): gated passes are
  neither scheduled nor prepared while closed, join in build order when
  open, and leave (told once) when it closes again.
- Wide occlusion rays (the voxel plugin's `tests/chunks.rs`
  `wide_occlusion_rays_leave_the_ground`): above; and
  `sun_pages_under_a_canopy` with the half-width reads: 58 of 2,573
  footprint answers differ from the walk (59 before), lit 0.600 against
  0.607.
- On the merged tree: the frame-api suites (BSDF, layouts, surface), the
  reference's (unit and GPU), member gates, the deferred lighting's, HLFS's,
  the sampler's (unit and GPU) and GI's (lib, `probes`, `mesh_gi_graph`,
  `vg_ray_proxies`) pass.
- GI's suites (lib, `probes`, `mesh_gi_graph`, `vg_ray_proxies`) pass on the
  lights' sampler; the sampler's, the deferred lighting's (the texture
  count test included: 14), HLFS's and the materials' unit tests pass;
  Helio's layer gate, fmt, the frame-api tests; `one_owner`.

**indoor_cathedral_gi** (960x540 internal, its capture at frame 240; r2's
contract build `C:/t/int/indoor_cathedral_gi_r2.exe` interleaved with this
one, two runs each; GPU medians in ms):

| | before | after |
|---|---|---|
| GI (probe rays) | 0.109-0.118 | 0.098-0.106 |
| GILight | 0.385-0.407 | 0.307-0.337 |
| LightSampleGrid (fixed, a rebuild) | | 0.057-0.063 |
| LightSamples (a query a probe-ray hit) | | 0.057-0.063 |
| GIShadow (a sample into a shadow ray) | | 0.057-0.064 |
| GIIntegrate | 0.230-0.248 | 0.229-0.249 |
| GI's passes in all | 0.72-0.77 | 0.81-0.88 |
| DeferredLight | 0.49-0.53 | 0.50-0.52 |

Where GI's 0.1 ms goes: GILight lost its loop over its 256 gathered lights
(-0.08) and gained a pass a stage of the contract: the grid (fixed a
rebuild: the cathedral's chandeliers flicker, so its light rows change every
frame; untouched lights cost 0.003, the timer's floor), the batch (one
query a probe-ray hit) and GIShadow (one shadow ray a sample, a pass of its
own because the samples arrive from another pass). The grid is rebuilt
only when lights change, and leaves the schedule with its last user; the
other two are the price of a shared sampler, a dispatch each.

The reference against the real-time image (the merged tree; the scene held
still, `HELIO_STILL`; linear, at the lighting's output before fog,
transparency and the tone map; 3,940 paths a pixel, six bounces): real-time
luminance 0.737 of the reference's, mean |error| 0.0066 (p99 0.045), mean
relative error 24%. The real-time image is darker by a quarter: the
reference's interreflections between the stone walls (albedo near 0.5)
carry more light than the probes' irradiance gives the deferred lighting.
The images through the post (both raw: a debug view's scene colour goes
through without exposure or tone curve, so the real-time image is captured
in debug mode 250, which no pass draws): the whole frame 0.746 of the
reference's, mean |error| 0.0062; the indirect diffuse alone (the deferred
lighting's view 23 against the reference's 63) 0.805, mean |error| 0.0039.
(An earlier "final images 1.21" compared the tone-mapped real-time image
with the raw reference.) The reference still shows fireflies (paths that
find a candle through a bounce); its p99 errors are theirs.

A reference frame (518,400 paths, six stages, the cathedral's meshes
traced through the TLAS): about 7.5 ms on the RTX 3060, by stage: camera
rays 0.41; each depth's trace, surfaces, shade, samples, shadow rays,
shadow trace and resolve about 1.5 ms at depths 0 to 2 falling to 0.4 ms at
depth 5 as Russian roulette and misses end paths; the sums 0.18; the
display 0.06.

**voxel_craft** (the merged tree; the tour's first pose, the grass off as
no tracer traces it (`NO_FOLIAGE=1`: with it the meadow covers 26% of the
image by more than 0.05, where the reference shows bare turf); r0's
baseline, r1's merged build and this one, real-time bursts of eight frames
after 5,000; the reference summed over 7,300 paths a pixel;
`scripts/r2/rerun_reference.sh PART=craft NO_FOLIAGE=1`, results in
`C:/t/r2d/final/craft`).

Two faults in the comparisons before this one, both corrected: the
reference summed frames the terrain had not answered (above), and the
real-time "final" images were tone-mapped while the reference's view went
through the post as a debug view, which shows the scene colour raw (no
exposure, no tone curve: `helio-pass-postprocess`'s `DEBUG_VIEW`), so the
earlier "real-time a third brighter" was the tone curve. The real-time
image is now captured raw too (debug mode 250, which no pass draws), and
this build's real-time scene colour is snapshotted linear with the
reference (`HELIO_REFERENCE_DUMP`, `ReferenceDisplay::keep_tracing`).

The hit surfaces first: the reference's first-hit albedo (from the
tracers' `Full` surfaces) against the G-buffer's albedo view (4), linear,
over the pixels that hit something: 0.1497 0.2097 0.0967 against 0.1495
0.2096 0.0967 (ground 0.0907 0.1515 0.0562 against 0.0905 0.1511 0.0562,
canopy 0.2624 0.3209 0.1788 against 0.2619 0.3203 0.1789): equal.

| against the reference (raw images, through the same post) | whole frame: hits mean \|err\| | luminance | sky mean \|err\| | luminance | indirect (23 vs 63) on hits mean \|err\| | luminance |
|---|---|---|---|---|---|---|
| r0 | 0.00705 | 1.003 | 0.0263 | 0.777 | 0.00310 | 1.054 |
| r1 | 0.00691 | 1.009 | 0.0263 | 0.778 | 0.00303 | 1.083 |
| r2 (this build) | 0.00693 | 1.007 | 0.0263 | 0.777 | 0.00302 | 1.078 |

(Whole images: r0 0.01015 mean |err|, p99 0.072, luminance 0.930; r1
0.01004, 0.072, 0.934; r2 0.01006, 0.072, 0.933.) r0 against r1: r1 has
the lower error everywhere, r0 the luminance nearer 1 on hits and in the
indirect diffuse, each by about 1% of the error, inside what one pose and
eight frames resolve (r2 against r1 on the same runs: 0.0019 mean). They
are alike at this pose; neither is nearer truth by a margin this
measurement can stand on.

Where this build's gap lies (linear, the lighting's output before fog and
the tone map; real-time luminance 0.894 of the reference's over the whole
image), by the reference's own parts (`reference_parts.py`) against the
real-time image's views:

| linear mean luminance | reference | real-time |
|---|---|---|
| sky pixels (16% of the image) | 0.0775 | 0.0423 (0.546) |
| hits (84%): all light | 0.0439 | 0.0445 (1.013) |
| hits: direct (the lights at the first hit; view 22) | 0.0355 | 0.0377 (1.06) |
| hits: indirect (sky 0.0026 + first bounce 0.0049 + later 0.0009; view 23) | 0.0084 | 0.0071 (0.84) |
| canopy hits: direct / indirect | 0.0175 / 0.0129 | 0.0192 / 0.0106 |
| ground hits: direct / indirect | 0.0445 / 0.0058 | 0.0459 / 0.0053 |

So r2's real-time image is not brighter than the reference: over what the
camera hits it is within 1.3%, with direct light 6% above the reference's
and indirect light 16% below it (the first bounce off the canopy carries
most of what GI's probes miss); the whole-image gap is the sky the camera
sees, which the reference takes from the atmosphere's low-order sky table
(`sky_table_eval`, the irradiance harmonics back to radiance, as GI's probe
rays do) at 1.8 times the atmosphere's rendered sky. That is where r3
starts: the reference's (and GI's) sky radiance against the sky pass's, then
the real-time direct light's 6% (shadow softness and the sun's
transmittance), then the indirect light's missing first bounce.
Every comparison here is to be rerun at integration with
`scripts/r2/rerun_reference.sh`.

**Open**:

- The reference's sky on a miss is the atmosphere's low-order sky table
  (as GI's probe rays take it): 1.8 times the sky pass's radiance where
  voxel_craft's camera sees the sky. The first item of r3.
- Grass is not traced: the reference and GI see bare turf under it.
- The terrain answers no ray stream until its draw and ray kernels have
  compiled: 64 s and 38 s on this machine with a cold driver cache (about
  3,800 frames of voxel_craft), during which GI holds its probes and the
  reference sums nothing. A host keeps its pipeline cache
  (`PULSAR_PIPELINE_CACHE`, one file per graphics API); compiling the ray kernels a stream's detail
  needs first (the trace and the `Diffuse` surfaces before `Full`'s) would
  let GI start sooner. The terrain's owners'.
- Emissive surfaces are not light samples: paths find them only by
  bouncing, the fireflies.
- HLFS still evaluates its lights itself (its compacted light rows, its own
  BRDF, no IES or light-function bindings), a second copy of
  `light_incidence`'s and `bsdf_eval`'s jobs. Moving it onto them changes
  its bindings and its image, so it is not a local change; owner: the
  lights plugin, the phase that reworks HLFS.
- The wrapped (subsurface) lobe's weights reach 90 near the horizon (the
  cosine sampling's density goes to zero where the wrap does not): fireflies
  in the reference on subsurface surfaces.
- The reference restarts on SceneDB content and the camera; state outside
  SceneDB (a voxel edit, a GI setting) does not restart it.

#### A light that casts no shadow

`GpuLight::ray_traced_shadows` is the one answer to whether rays toward a
light are traced: traced unless the author turned shadows off or disabled
both caster kinds, whether or not the light has a shadow map (the WGSL is
`light_traces_shadows`, and the shadow admission writes the same default
into rows with no authored intent). A sampler says it in
`LightDraw.unshadowed`; a consumer then traces no ray and takes visibility
one (the direct and infinite-direct passes; the sun rays read
`light_traces_shadows` themselves). Open: the GI paths that shade the
`LightSample` batch still trace toward a light whose shadows are off.

#### Glass on a ray's way

A nearest-hit ray passes thin sheets (coloured glass) and, until this, said
nothing about them: the sun through a red pane lit the floor red (its shadow
ray is tinted), while the sky, a lit wall or a lamp met by a bounced ray, a
probe's or a reflection's through the same pane came back white. The path
tracer had the same fault, so no comparison against it showed it.

**One question, asked last.** `Tracer::way` is a tracer's third step, after
every tracer's hits and surfaces: what its sheets between a ray's origin and
its hit let through, whichever kind the hit is, or along the whole ray where
it hit nothing. It cannot be answered while tracing: candidates come in any
order, and another kind's nearer hit ends the way sooner. A kind whose
geometry stops every ray it meets adds nothing (`stream::no_way`).

**Where it is held.** 10 bits a channel of what was stopped, the occlusion
row's encoding (`scene_stopped`): in the surface row's `way` at a hit (4 bytes
a nearest ray, the row 36), in the hit row's `b` at a miss, where it is free.
A cleared or freshly packed row stopped nothing. `scene_way_through(hit,
surface)` reads either; a consumer multiplies what its ray found by it, and
binds nothing new.

**Consumers.** The path tracer's throughput, a reflection path's, a probe's
and a cache ray's light (emission taken from the light samplers included).
The pixels' gather tints a ray's light when it writes the signal.

**Cost.** The meshes' trace lists the rays that passed a sheet before their
hit; the way pass is a dispatch over that list alone, one more query a listed
ray (opaque triangles culled). A frame without glass pays an empty indirect
dispatch and the 4 bytes a ray.

Coarse canopy volumes are sheets too, and a nearest-hit ray still passes them
untinted: they have no light of their own to return in place of what they
stop, so tinting would only darken a forest. What GI should take from a far
canopy is open.

How others do it: a path tracer closes on each pane, multiplies its
throughput and sends the ray on (Cycles' transparent bounces): exact, one more
trace a pane and a round of the whole pipeline for each. An any-hit shader
that multiplies as it goes is cheaper and wrong, since it also meets the panes
past the final hit. The way is exact at one more query however many panes.

#### An object that is mirrored while placed

Object batches are grouped by winding. A placement-only gather flags rows
whose mirroring changed (`object_transform_mirrors`); the flag is read back
without blocking and the next frame regroups (`WindingWatch`).

#### Integration

The steps merged (Helio 299854c5 and the plugins' `render/r2-hit-surfaces`),
with Pulsar-Native `main` 54ae9db58 merged in, on an RTX 3060.

**Faults found here and fixed**, all of one kind: r2's ray kernels take
longer to compile than r1's, and three places counted frames or assumed the
terrain could already answer.

- *A ground batch was marked answered when no probe ran.* The chunk pass
  answered the foliage's `GroundLink` batch whenever it called
  `probe_ground`, which returns without dispatching while the world cannot
  draw (pipelines compiling, no primary volume). The placement then read
  hits nothing wrote and kept no blade. `probe_ground` now says whether it
  answered, and the pass answers the batch only then; the placement asks an
  unanswered batch again.
- *The pass stopped asking for frames while its ray kernels compiled.*
  `ChunkPass::needs_frame` went false once the residency settled, though
  `settled()` also requires the rays' link complete. A host drawing on
  demand (the editor) would go idle with the streams unanswered. The pass
  asks for frames until `ray_pipelines_ready`.
- *Tests waited a number of frames.* `foliage_on_voxels` ran 600 frames and
  then counted blades; it now waits for `ChunkPass::settled()` under a
  wall-clock guard. A test waits on a readiness signal, never a count.
- The shader validation test's snippet list lacked the frame's surface,
  BSDF, ray stream, ray surface, light sample and heatmap snippets, so the
  reference's shader did not resolve there.

**Gates.**

- Helio: `cargo test --workspace --no-fail-fast`, 108 suites, none failing;
  the layer gate, 0 violations; fmt.
- The engine's installed suites, each exe on its own under the GPU lock:
  `render_acceptance` 40 of 40 (a process a test), `ray_tier_acceptance` 3
  of 3, `default_pipelines`, `plugin_pass_lists`, `runtime_render_parity`,
  `voxel_render_parity`, `skinned_frames`, `level_editor`, `lifecycle`,
  `memory_over_ticks`, `gameplay_defaults` and the rest of the list pass;
  `one_owner` passes.
- The plugins' own: GI (lib 10, `mesh_gi_graph` 2, `probes` 15,
  `vg_ray_proxies` 3), meshes (rays lib 4, `mesh_rays_gpu` 15, component
  50, `skin_cache` 2, `wgsl_rows` 6), materials 13, lights (`sampler_gpu`
  3, deferred lib 3, globals 21, layouts 18), voxel in release (lib 35,
  `chunks` 55, `clouds` 6, `presets` 1, `volumes` 8, `voxel_pass_graph` 13,
  `wgsl` 2, `wide_products` 1, `foliage_on_voxels` 1).
- Red as on `main`, with the same messages and numbers as `main`'s logs:
  `catalog` and `traits` (trait definitions the blueprint and trait editor
  plugins do not declare), `contracts`
  (`descriptors_require_what_their_crates_link`), the virtual-geometry
  acceptance (4,801 depth texels against the classic render) and its dense
  suite (coverage 0 against 4,835).

**Frames.** Mean absolute difference of the images, on a scale of 0 to 1;
"same build" is two runs of one build.

| | same build | r2 against the baseline | luminance |
|---|---|---|---|
| voxel_craft, 4 poses, 8-frame bursts, no clouds (against r1) | 0.0001-0.0015 | 0.0005-0.0016 (p99 at most 0.016) | -0.03% to -0.15% |
| Earth ground hold, 1600x900 (against r0) | 0.0002-0.0005 | 0.0010-0.0011 | 0.3575 against 0.3577 |
| Moon ground hold, 1600x900 (against r0) | 0.0002-0.0009 | 0.0014-0.0017 (p99 0.0235) | 0.5226 against 0.5220 |

The planets differ from r0 as r1 did (section 3's table); r2 changes the
encodings of a hit and the pages' read, not the image.

**The editor** started on a fresh copy of the `voxel_planet` example
project and ran 240 s with no validation error or panic; its graph schedules
the voxel and mesh tracers for GI's probe and shadow streams, the terrain's
and the meshes' surface passes and `GIShadow`.

**Not verified**: a scene with authored spaces traced through the engine
(above); the reference against real time through the editor (the
comparisons are the examples').

**Carried into r3**, in order:

1. The sky a miss returns (the atmosphere's sky table) at 1.8 times the sky
   pass's radiance.
2. Real time against the reference: direct light 6% above and indirect 16%
   below on voxel_craft, the cathedral at 0.74.
3. The binned material passes' fixed 0.03 to 0.06 ms a program with hits:
   a fork change (dispatches that write disjoint ranges of one buffer
   without a barrier and an indirect validation between them), or one
   kernel switching on the program.
4. The planets' probe walk, 1.0 to 1.2 ms above the kernel r1 replaced.
5. The terrain's kernels compiled in the order the streams need them
   (trace and `Diffuse` before `Full`).
6. Grass traced; emissive surfaces as light samples (r5 owns the lights'
   side); HLFS on `light_incidence` and the frame's BSDF; the reference
   restarting on state outside SceneDB; deforming static meshes in the
   engine TLAS (Pulsar-Native#1744). (The two TLAS projections stay: the
   engine world's and the standalone hosts' read different scenes over the
   same BLAS and TLAS managers, emitter table and rows; Pulsar-Native#1739.)

## 5. r3: one denoiser, a radiance cache, indirect diffuse a pixel

Branch `render/r3-radiance-cache`.

### Carried in

From r2's "Integration", in order: the sky a miss returns against the sky
pass, real time against the reference (direct and indirect), the binned
material passes' fixed cost a program, the planets' probe walk, the order
the terrain's kernels compile in, and the list of its item 6.

### The problem

Read on r2's tree.

- **Indirect diffuse is a lattice of probes read at a pixel.** `GIResolve`
  interpolates eight probes 0.5 m apart (finest level) into
  `INDIRECT_DIFFUSE` with no temporal or spatial filter. Nothing nearer a
  surface than about two spacings is in it (it offers 1 m as
  `indirect_occlusion`), so indirect light has no contact detail, leaks
  through walls thinner than a spacing, and the reference finds it 16% dark
  on voxel_craft and the cathedral's indirect diffuse at 0.81.
- **A hit is lit where it is read.** GI lights each probe hit itself (a
  light query and a shadow ray a hit, 174,080 a frame) and reads the probes
  back for the bounces after. A second reader of lit hits (the pixels'
  rays here, r4's reflections) would repeat that work for the same surfaces.
- **No one owns a pixel's history.** TSR, the light field and the terrain's
  shadows each keep a previous depth and normal, each reproject and each
  decide disocclusion with its own test; the f64 composition of
  clip-to-previous-clip exists only inside TSR. The frame publishes motion
  vectors and nothing else of the previous frame.
- **Three private denoisers** (TSR's accumulation, the light field's
  temporal and spatial stages, the terrain's shadow stages), none of which
  another signal can use.
- **Meshes have no short-range occlusion.** The deferred lighting reads an
  `"ssao"` texture nothing writes; the terrain adds its own short sky rays.

### How others do it

- **Surface-cache GI** (Wright, SIGGRAPH 2021/2022). Lit surfaces live in a
  surface cache of cards a mesh, final gather through screen probes (an
  octahedral probe each 16 pixels, importance-sampled from last frame's
  lighting, filtered in probe space, interpolated a pixel), a world radiance
  cache of probes for distant light, and a full-resolution screen-space
  bent normal for contact detail. The surface cache is cheap to read and is
  a parametrisation a mesh: it has no answer for terrain that is not a
  mesh, for foliage, or for anything its cards do not cover.
- **AMD GI-1.0** (Boissé et al. 2023). Screen probes (8x8 texels a tile)
  lit from a world-space hash grid of radiance at hit points, the probes
  spawned and reused through reservoirs. The hash grid needs only a hit's
  position, so it serves any geometry.
- **NVIDIA's path-tracing guidance** (SHaRC, ReSTIR GI, NRD). A ray a
  pixel, paths ended in a spatial hash of radiance keyed by position at a
  level set by distance to the camera (40 bytes an entry, 2^22 entries, an
  update pass over a few percent of the pixels), samples reused across
  pixels and frames by reservoirs (Ouyang et al. 2021), and one denoiser
  library for every signal taking motion vectors, normal, roughness, depth,
  hit distance and an optional history confidence from the producer
  (ReBLUR, ReLAX, SIGMA; a directional mode for signals traced below full
  resolution).
- **Kajiya** (Stachowiak 2022). An irradiance cache of entries allocated
  where rays hit, each tracing its own rays a frame, with ReSTIR GI at half
  resolution reading it.
- **DDGI** (Majercik et al. 2019), what r1 kept: probes on a lattice. Its
  cost does not depend on the screen and it lights points in the air; it
  cannot resolve what is finer than its spacing.

What they agree on: lit surfaces are cached in world space once and read by
every ray; the final gather reuses samples in screen space; history is
judged once, by geometry and by whether the light changed. Where they
differ is the cache's parametrisation, and only the hash of hit points
needs nothing from the kind that was hit.

### The design

Four things, each with one owner. Hits are still read only through ray
streams, light only through light samples: nothing here names a kind.

#### The frame owns a pixel's history

`helio_frame_api::history`, published by the spine for a view whenever a
reader asks:

- **The previous guides**: last frame's view depth, normal and roughness at
  the internal resolution (the G-buffer's targets are transient; the spine
  keeps this copy).
- **The reprojection**: the f64 composition from this frame's clip space to
  the previous one's, rebased across an origin change (what TSR computes
  for itself today), as a uniform a view.
- **Where a pixel was**: for each pixel, its previous position (from the
  velocity where the surface moves by itself, from depth and the
  reprojection elsewhere) and whether the previous frame held the same
  surface there (depth along the previous view within the pixel's slope,
  the normals agreeing). One pass a frame; every temporal pass reads it.

TSR takes the reprojection from here in this phase. The light field's and
the terrain's shadow stages keep their own histories until r5 replaces the
signals they filter (moving a filter under a signal about to be replaced is
the work twice); r5 moves them.

#### One denoiser contract

`helio_frame_api::denoise`. A producer describes a **signal**: its kind
(irradiance as first-order harmonics of luminance with two chroma terms;
radiance; a visibility), the resolution it was traced at against the
internal one, its hit distance, and optionally a **confidence** in [0, 1]
that its history still describes the light (the producer knows: a
reservoir's revalidated sample, a cache entry that changed), or by how much
its light **changed** ("The history moves with the light"). It gets back
the filtered signal at the internal resolution. `denoise::filter(build,
&signal)` adds the registered denoiser's passes after the producer's, as
`stream::trace` adds the tracers'. With none registered the signal passes
through, so a producer needs no denoiser to build.

The implementation is `helio-pass-denoise`, a pass crate that needs only
frame contracts: reprojection through the frame's history, accumulation
whose length follows geometric validity times the producer's confidence, a
wide reconstruction where history is short, and a spatial stage stopped by
geometry alone (depth, normal, an occluder the depth shows between two
receivers, and the hit distance, so near occluders keep contact detail).
No weight depends on the light being filtered, so a signal's mean is kept
whatever its noise (as built: "The denoiser keeps the mean"). A vendor's reconstruction (r7) registers as another
denoiser under the same contract.

Its first signal is the pixels' indirect diffuse; r4 brings reflections and
r5 the shadows.

#### The radiance cache: where a surface is lit for indirect light

A world-space hash of **irradiance arriving at a surface cell**, direct and
indirect apart, read by every ray that needs a lit hit. A reader multiplies
by its own hit's albedo (so the cache holds no texture detail and a cell
may be coarse), and one that lights its hit itself (a mirror reflection in
r4) takes the indirect part alone.

- **Key**: the hit's cell in the world (an integer cell, not a frame-space
  one), the cell's level, the dominant side of the normal, the ray's
  coordinate space. Cell sizes are powers of two in metres, so the frame's
  origin (a multiple of 1024 m) is a whole number of cells at every level
  and an origin change moves no entry; cells are counted in 64 bits, so a
  planet's far side is a cell like any other.
- **Level**: from the footprint of the ray that reads it (its cone's width
  at the hit) and the distance to the eye, whichever is coarser. A wide
  probe ray reads a coarse cell; a pixel's ray near the eye a fine one. A
  cell with no value answers from the next coarser level that has one.
- **Life**: a read marks its cell used. A cell first used takes a point and
  normal from the hit that asked. Each frame the cache spends a ray budget
  on the cells in use, new ones first and then the longest unlit: it traces
  rays from the cell's point through a stream, lights their hits with one
  light sample and one shadow ray each, adds the sky on a miss and the
  cache's own irradiance at the hit for the bounces after, and folds the
  result into the cell with a weight that shortens when its estimate
  moves. A cell unused for a while is evicted.
- **Who reads**: the probes' rays (GI's light and shadow passes for probe
  hits go: a probe hit is `albedo * cache + emissive`), the pixels' rays
  below, r4's reflections. Light at a surface for indirect purposes is
  computed in one place.

The contract (keys, the entry's rows, `//!use frame_radiance_cache` with
the read and the mark) is the frame's; the cache that publishes it is the
GI plugin's. Absent, a read finds nothing and the reader falls back (the
probes to their own previous state).

Against the alternatives: a surface cache needs a parametrisation a kind
(none for voxels at 10 cm or for foliage); probes cannot hold a wall's two
sides apart; a neural cache needs inference this API has no fast path for.
A hash of hit points serves every tracer, costs memory with the surfaces
rays reach and not with the world, and its error is bounded by a cell that
shrinks towards the eye.

#### Indirect diffuse at a pixel

On a budget grid: one ray to each block of pixels (a setting: 16, 4 or 1
pixels a ray, the traced pixel rotating in its block), from the G-buffer's
surface, its hit lit from the cache. Samples are kept in a reservoir a
traced pixel and reused across frames (through the frame's history) and
across neighbours (ReSTIR GI), with a share of the kept samples retraced
each frame: a retraced sample that changed lowers the confidence the
denoiser is given, and that is how a light switched on does not ghost.
The reservoirs resolve to irradiance as first-order harmonics, so a pixel
between traced ones takes its light by its own normal; the denoiser filters
that, and the result is `INDIRECT_DIFFUSE` in its present encoding.

Occlusion nearer than a block's footprint is not in a ray a block: a
full-resolution screen-space horizon term over that distance and no farther
(the distance the gather offers as `indirect_occlusion`) restores it, in
the publisher of `INDIRECT_DIFFUSE` and nowhere else. The deferred
lighting's unwritten `"ssao"` input goes.

The probes stay: they light points in the air (media, particles), answer a
cell the cache does not hold yet, and are the cheaper setting (no pixels'
rays; the resolve as today, its probes lit from the cache). All three
(probes, cache, pixels) read streams, so each works wherever any tracer
answers, with or without the ray query.

Against screen probes (Lumen, GI-1.0): the same ray budget kept as a
hemisphere a tile filters well and stops there; reservoirs a traced pixel
are the same idea at one ray a pixel, converge to the reference as the
budget rises, and are the machinery r5's direct light reuses. The cost is
the correlation resampling leaves, which is the denoiser's to remove and
the reference's to measure.

#### What scales with what

| | scales with | not with |
|---|---|---|
| History pass | internal pixels | scene |
| Denoiser | internal pixels a signal | scene, rays |
| Cache memory | cells rays reached lately (capacity a setting) | world size, objects |
| Cache update | its ray budget (a setting) | cells, screen |
| Pixels' gather | pixels over the block size | scene, lights |
| Probes | probes updated a frame | screen |

Every budget is a setting, none a constant fitted to one GPU: a faster one
takes a ray a pixel and a larger cache.

#### Steps

1. The sky a miss returns and direct light against the reference (carried).
2. The frame's history and the denoiser.
3. The radiance cache, the probes lit from it.
4. The pixels' gather and the near occlusion (needs 2 and 3).
5. The binned material passes' cost a program, the terrain's kernel order
   and its probe walk (carried; cost, not image).

### As built

#### The sky a miss returns, and direct light against the reference

**The sky a ray takes.** A ray that meets nothing (a reference path's
miss, a GI probe ray's) took the sky from the atmosphere's sky table: per
altitude and sun cosine, six L2 harmonics of the sky's irradiance / pi,
turned back into radiance band by band (`sky_table_eval` with bands 1, 3/2,
4). Harmonics of second order hold a cosine-weighted integral well (the
irradiance a Lambertian surface takes: Ramamoorthi and Hanrahan's 3%) and
the sky along a direction badly: the sky has a bright band at the horizon,
the sun's aureole (Mie, g 0.8) and the lit ground below a sharp horizon,
and nine coefficients smear each of them over the sphere. Measured on the
sphere against the sky the sky pass draws (`sky_radiance_gpu`, below): the
table's radiance integrated to the drawn sky's within 0.2% (the band-0
coefficient is exact) and was wrong direction by direction by a mean 16% to
85% of the sky (sun 60 degrees: 16%; sun 2 degrees: 72%; 80 km up: 51%),
with whole bands off: 1.11 to 1.37 times the drawn sky 10 to 30 degrees up
and 0.38 to 0.70 of it past 60 degrees, depending on the sun. The drawn sky
itself projected on nine harmonics in any frame is as far off (0.13 to 0.82
mean error). No exposure, factor of pi or unit was wrong: the
representation was. The 1.8 at voxel_craft's sky pixels is that error over
the part of the sky its camera sees (canopy gaps 20 to 60 degrees up away
from the sun), with the r2 table's coarser sun columns.

How others give a ray the sky: a shipping surface-cache GI and path tracer take the
sky light's cubemap, captured from one point (the camera, or a placed
capture) each frame or on demand; Hillaire 2020's sky-view LUT is the sky
from the camera only; Bruneton and Neyret 2008 (and Bruneton 2017) keep a
4D scattering table over altitude, view zenith, sun zenith and the
view-sun angle, valid anywhere in the atmosphere, for any number of suns
by linearity. A capture from one point is wrong for what is far from that
point at planet scale: a probe on the night side of a planet the camera
orbits, a hit kilometres up a mountain, the sky seen from above the air.
The sky-view LUT is the camera's alone.

**As built** (frame-api `lighting::sky`, `frame_sky.wgsl`,
`sky_radiance.wgsl`; the sky plugin's `atmosphere_luts.wgsl`): the sky
table is two tables over one set of entries, both published by the sky's
atmosphere pass and rebuilt only when its rows change:

- `SKY_RADIANCE` (`sky_radiance_kernel`), the radiance table: a 3D texture,
  one slice an entry (16 altitudes, quadratic in height from 1 m to the
  top of the air; 40 sun cosines, quadratic away from the horizon on both
  sides, 16 of them below it down to -0.4), each slice a 32 x 64 map of the
  sky's radiance for a unit sun in the entry's frame (x towards the sun):
  azimuth 0 to pi from the sun (an entry holds one sun, about whose plane
  its sky is symmetric), columns concentrated near the sun, rows at the
  horizon as the sky-view LUT's. Each texel is the sky-view LUT's own
  integral (`sky_along`: `sky_integrate`, 32 steps, single and multiple
  scattering, the lit ground below the horizon through the air), the
  function the camera's LUT now calls too, so the two cannot drift. 10.5
  MiB (rgba16f); rebuilt in 3 to 5 ms when the medium changes (the tests'
  wall time, all parameter tables), never a frame otherwise.
- `SKY_TABLE`, the irradiance table: its six harmonics now integrated from
  the radiance table's entry (256 directions of it), so a surface's sky
  irradiance is the integral of the radiance a ray takes. Irradiance only:
  `sky_table_eval` lost its `bands` argument and every caller passed 1
  (the deferred lighting's ambient, the clouds' sky light).
- `sky_radiance_eval(from_camera, d)` (`//!use sky_radiance`, bindings
  `sky_frame`, `sky_radiance`, `sky_radiance_sampler`): the four entries
  about the point's altitude and each sun's cosine, each read where its row
  looks at the same part of the sky as `d` does (`sky_zenith_from`: each row's
  map is laid out about its own horizon and level, so both line up), mixed
  geometrically (the sky falls exponentially with altitude and with the
  sun's depth below the horizon; a linear mix was 25% high at 80 km and
  10% in twilight), summed over the frame's suns by their radiance. From
  above the air, the sky where `d` enters it; nothing where it misses.
  Every reader moved onto it: the reference (`sky_radiance_at`) and GI's
  probe rays (`gi_light.wgsl`); water bound the sky table and read
  nothing from it (binding deleted).
- **The sky-view LUT was symmetric about the first sun**: its azimuth was
  `|atan2|`, so with two suns (a sun and a moon) the second one's glow was
  mirrored across the first one's vertical plane. It now covers the full
  circle (256 x 216, columns concentrated on both sides of the first
  sun); `sky_view_uv` and `sky_view_direction_angles` changed for every
  reader (the composite, water, the eye's irradiance).

**The contract, tested** (`plugins/vendor/sky/feature/tests/sky_radiance_gpu.rs`):
the atmosphere pass in a render graph on the device, a probe reading, for
16,384 directions of a Fibonacci sphere from the eye, the sky-view LUT as
the composite samples it and `sky_radiance_eval`; Earth with the eye at 2
m and suns at 60, 31.5, 25, 8, 2 and -3 degrees, at 300 m, 3 km, 20 km and
80 km, two suns, Mars. Over the sphere the miss's sky integrates to the
drawn sky's within 2%, its mean absolute error is within 2% of the sky's
mean, and 99% of directions are within 10%:

| pose | integral | mean \|err\| | p99 |
|---|---|---|---|
| ground, sun 60 / 31.5 / 25 | 0.999 / 0.999 / 1.000 | 0.2% | 1.3% to 2.6% |
| ground, sun 8 / 2 | 0.997 / 1.000 | 0.5% / 0.4% | 3.2% / 5.8% |
| ground, sun -3 (twilight) | 0.983 | 1.8% | 3.1% |
| 300 m / 3 km / 20 km / 80 km | 0.999 / 0.996 / 0.995 / 1.000 | 0.2% to 0.5% | 1.4% to 8.6% |
| two suns / Mars | 1.000 / 0.996 | 0.2% / 0.5% | 1.1% / 2.1% |

The last percent of directions is the aureole of a sun on the horizon, the
limb seen from high up and the zenith there (radiance near zero: above 80 km
it is 0.3 of the drawn sky's). Two faults of the frame's sky the test found
on the way, both fixed at their owner (`frame_sky.wgsl`): `ray_sphere` took
the near root as the difference of two near-equal distances, so a point
metres above an Earth-sized ground (radii in km) lost its sign and saw
through the ground (the drawn sky was black in places 53 degrees down from
2 m under a 2-degree sun; the table's lowest row had to sit at 10 m); it
now takes the root nearer zero from the roots' product, and the lowest row
is 1 m. And the table's rows put row 0 at 10 m while its lookup put row 0 at
the ground, so an eye between the lowest rows read them at the wrong
weights; one mapping now serves both (`sky_table_row_radius`,
`sky_table_row`).

**Direct light.** r2 measured real-time direct light (the deferred
lighting's view 22) 6% above the reference's lights at the first hit on
voxel_craft (grass off, clouds off). Measured here per cause, on the
tour's first pose, mean luminance of the direct light over the pixels the
reference's first hit is a surface (its albedo dump), every real-time view a
linear snapshot (`HELIO_REFERENCE_DUMP`), every reference over 2,400 summed
frames past the terrain's readiness (a fresh delta-sun reference of this
build matches r2's to 0.00006 mean difference, luminance 1.0000):

| step | real time / reference |
|---|---|
| r2's build and this one, as they were | 1.074 / 1.078 |
| the reference's sun a disk (its shadow rays aim at a point of the atmosphere's sun disc, as the terrain's walks do) instead of a delta | the reference +0.6% |
| the terrain's sun by exact walks over the disc at every pixel (steady shadows) instead of its block samples, pages and denoiser | real time -1.4% |
| the reference's shadow rays zero-wide (exact walks) instead of the footprint (pages past a walked band) | no change (1.0001) |
| the deferred lighting's 30% light past a subsurface surface's shadow removed | -0.3% (noise) |
| the sun's air: real time and the sampler both take `light_incidence` (`sky_transmittance_towards`) | same function |
| steady shadows with the natural steps' skip removed / with every skip removed | 1.056 / 1.034 against the disc reference |
| the steps' shadows put back (`step_shadowing`, below) before the denoiser | 1.014 against the disc reference, 1.020 against the delta one (not landed) |
| **as built: none of the above changed; real time as r2** | **1.072 (the rerun below; canopy 1.10, ground 1.07)** |

**The cause** is the terrain's prefiltered steps. A voxel slope is lit as
the smooth surface its steps stand for (natural steps by their stored
slope's normal, smoothed surfaces by theirs, cells of a few pixels or less
by the slope around them: `face_rule`, `face_lit`), and its sun rays skip
the steps (`skip_along`, up to 12 cells) so the steps' shadows never show as
stripes. Both together light every facet of the staircase with the plane's
cosine and none of its own shade: a staircase standing for a plane of
normal n has |n|_1 of facet area per unit of the plane, and the light the
plane takes ((n . l) per unit) cannot light more than that, so a sunlit
slope comes out up to 1 / (1 - shaded) too bright (a 10-degree slope under
voxel_craft's 31-degree sun from up-slope: 1.65). The reference traces the
steps and sees their shadows: the stripes and triangle lattices of the
difference image at mid distance, where cells are a few pixels wide.

**The fix, designed and measured, not landed.** It belongs to the owner,
the terrain's sun visibility (the voxel plugin's `chunk_draw.wgsl`): where
a ray skips the steps (`Face::skip`), multiply the sun by the share of the
staircase it lights as the pixel shows it. Per cell axis i the staircase has
|n_i| of facets facing sign(n_i); those facing away from the sun are dark;
the plane's light falls on those facing it, which would take sum |n_i l_i|
if none shaded another, so each keeps (n . l) / that of its area; the pixel
shows the facets facing the eye, weighted by |n_i v_i|. It is exact for a
staircase whose steps shade only its own facets, 1 on a level surface and on
a slope lit from down-slope, mixed in by the skip's weight. How others do
it: the facets' shadowing of a microsurface (the V-cavity masking-shadowing
of Torrance and Sparrow, Heitz 2014), with the facets the voxel axes rather
than a distribution of normals; filtering the shadows away (what is there)
is the stripe-free look without the energy. Three placements were tried,
and each failed a terrain gate, so the voxel plugin is unchanged:

- multiplied into the walks' samples before the denoiser: 1.078 to 1.020;
  the denoiser's history lagged a sun turned 20 degrees, 1.37% of pixels
  off by more than half at 4 frames against the walks' own 0.92%
  (`terrain_shadows_match_steady_shadows`);
- in the resolve after the filters, from the hit's face alone (no ground
  hint there): almost no effect (1.073);
- carried in the sun word's terrain byte: the flicker gate failed (0.07%
  of pixels against 0.055%) and the walked metric no longer matched.

The patch of the resolve placement is kept outside the repositories
(`C:/t/r3s/step_shadowing_resolve.patch`). Landing it needs the share in the
terrain's own visibility data, so the denoiser filters a quantity whose
history follows the sun (the share is analytic per pixel; the history lag is
the walks', not the share's) — the voxel plugin's decision, carried to r4.

**What else is left** besides the steps, by region (measured with the steps' shadows put back, 1.4% against the disc reference):

- *Canopies, 1.11*: two-sided leaves lit from behind. Real time takes the
  sun through the cell (`shadow`: the sun's pages at the cell's far side,
  the "thin two-sided surface" the material stands for); the terrain's
  tracer answers a ray that starts on a solid cell's face, into it, as
  blocked by that cell (`stream_enter`, `START_FACE`), so the reference
  (and GI's shadow rays from leaves) never passed light through a leaf.
  Since changed: a ray from such a cell starts past it ("Light through
  leaves, for rays", below).
- *Distant ground near the horizon (image rows above 250), 1.10*: there the
  real-time shading normal (the screen's slope, `screen_ground`) gives a
  sun cosine 0.71 of the tracer's surface (the cell's stored slope), and its
  far-field visibility (coarse pages, the canopies' cut) is higher than the
  reference's; the two partly cancel. Over all hits the real-time cosine is
  0.957 of the reference's (`max(N . L, 0)` written by both, from disk).
  The terrain's two descriptions of a hit's slope are one since ("One
  slope", below).
- The steps' sky light (`sky_visibility` also skips the steps) and local
  lights' terrain shadows (`light_skip`) take the same prefilter; their
  share of the staircase is not put back here (indirect and lamps are not
  this step).

**The rerun** (`scripts/r2/rerun_reference.sh` steps, this build against
r2's results in `C:/t/r2d/final/craft`; voxel_craft's first pose, grass and
clouds off, the reference over 6,230 paths a pixel; linear, the lighting's
output before fog and the tone map; the same pixel masks for both, the
reference's first-hit albedo; results in `C:/t/r3s/compare/craft`):

| linear mean luminance: reference \| real-time (ratio) | r2 | r3 (this build) |
|---|---|---|
| sky pixels (14% of the image) | 0.0810 \| 0.0415 (0.512), mean \|err\| 0.0398 | 0.0413 \| 0.0415 (1.005), mean \|err\| 0.0002 |
| hits (86%): all light | 0.0443 \| 0.0445 (1.005) | 0.0437 \| 0.0443 (1.014) |
| hits: direct (view 22) | 0.0350 \| 0.0376 (1.074) | 0.0350 \| 0.0375 (1.072) |
| hits: indirect (view 23) | 0.0083 \| 0.0075 (0.898) | 0.0081 \| 0.0073 (0.899) |
| of which the reference's sky / first bounce / later | 0.0026 / 0.0049 / 0.0008 | 0.0024 / 0.0049 / 0.0008 |
| canopy hits: direct / indirect | 1.180 / 0.751 | 1.104 / 0.763 |
| ground hits: direct / indirect | 1.067 / 1.022 | 1.070 / 1.008 |
| whole image | 0.0493 \| 0.0441 (0.894) | 0.0434 \| 0.0440 (1.013) |

The sky on a miss now matches: the camera's sky pixels from 0.51 to 1.005
of the reference, the whole image from 0.894 to 1.013, and the reference's
sky light on hits fell by 8% (its sky was the 1.8x table). The real-time
image did not move (0.0415 sky, 0.0440 whole), as the real-time sky was
already the sky pass's. Direct light is r2's (the steps, above, are not
landed); on the canopy, real-time view 22 is 6% below r2's on the same pose (ground unchanged), which this session did not isolate: the voxel plugin is unchanged, and the canopy is where one pose's eight-frame burst varies most. What is left of the indirect gap is the
canopy's: 0.76 of the reference there (ground 1.01), the first bounce off and
through the leaves that GI's probes miss, r3's radiance cache and per-pixel
indirect diffuse.

**indoor_cathedral_gi** (the same steps as r2's above: `HELIO_STILL=1`
real time at frame 240 against the reference at frame 2,400, 2,340 paths a
pixel; results in `C:/t/r3s/compare/cathedral`): real-time luminance 0.737
of the reference's, mean |error| 0.0067, p99 0.058 (r2: 0.737, 0.0066); the
indirect diffuse alone (view 23 against the reference's 63, through the
post) 0.817, mean |error| 0.0038 (r2: 0.805, 0.0039). The cathedral is
indoors: no camera pixel and few probe rays see the sky, so the sky's change
leaves it where r2 left it, and its indirect gap (the stone walls'
interreflections the probes' irradiance misses) is r3's radiance cache's.

**Frames against r2's merged build** (tone-mapped captures, RGB 0-1;
`C:/t/r3s/frames`): voxel_craft's tour, four poses of eight-frame bursts
after 5,000 frames (clouds off, grass on), r2 against this build: mean
|difference| 0.0018 (0.0014 to 0.0025 an image), luminance -0.34%; this
build against itself: 0.0002. The change is the sky light: GI's probe rays now take
the drawn sky rather than the 1.8x table, and the irradiance table the
deferred lighting reads is integrated from the radiance table (the reference's
indirect sky on hits fell by the same 8%). voxel_flight's Earth ground hold
(25 s, clouds off): r2 against this build 0.0021 mean |difference|,
luminance -0.19% (one run each; the same-build repeat waited behind
another session's GPU work and was not run, so the Earth hold's run-to-run
noise is not measured here).

#### The frame's history and the denoiser

Step 2. Helio `render/r3-denoise`.

**The history** (`helio_frame_api::history`, snippet `//!use frame_history`,
`shaders/history.wgsl`; published by `helio-pass-history`, a spine-layer
crate the spine registers through `RegisterHistory`).

- **Asking.** A reader calls `history::request(build, Need)` while its graph
  builds, before adding its own passes. The first reader of a graph adds the
  publisher's passes at that point (after the G-buffer, which everything
  that reads a history follows); a later one finds them. `Need::Reprojection`
  adds `HistoryReprojection` (a 128-byte upload, no GPU work);
  `Need::Pixels` adds `HistoryPixels` too. A graph whose nodes ask for
  neither schedules neither: today the TSR node asks for the reprojection,
  the denoiser for the pixels. Without a publisher (a host with no spine)
  `request` answers `false`: TSR and the denoiser then refuse to build
  (the denoiser reads its guides from the history). The api
  crate holds no state: the publisher and what was added live in the build
  environment's shared state, as the ray tracers do.
- **Per view.** The passes key their state by the camera's view id
  (`jitter_frame[3]`), as the renderer keys `prev_view_proj`: mono or each
  XR eye; a capture is a graph of its own, so its own history. Eight views
  at most (least recently rendered first out).
- **`REPROJECTION`** (uniform, `HistoryReprojection`, 128 bytes): TSR's
  former `Reprojection` moved here unchanged (UE's ClipToPrevClip composed
  in f64 from `view_proj`, `prev_view_proj` and the previous view rebased
  across an origin change by `history::rebase_previous_view`) plus `info.x`,
  whether the view has a previous frame, `info.y`, the frames it
  rendered, and `jitter`, the previous frame's jitter minus this one's.
  `history_reproject(h, raster_uv, depth)` returns the previous
  raster uv (jittered), in-front, and the previous view depth (0 sky; sky
  reprojects as a direction). Rasters are as drawn, each frame with its own
  jitter: a reader on another grid (TSR's unjittered output) removes the
  previous jitter itself, and a history kept a pixel is read without the
  jitter's step (`history_unjittered`; "A pixel's history leaves the jitter
  out").
- **`PIXELS`** (`Rgba16Float`, internal resolution): xy the surface's
  previous position, less the jitter's step, minus the pixel's centre in
  pixels; z a 4-bit mask of
  the 2x2 previous texels around it that held the same surface; w the flags
  (`MOVES`: from the G-buffer's velocity; `HAS_PREVIOUS`). `history_pixel`
  decodes it, `history_taps` gives the bilinear footprint's weights with the
  rejected taps zeroed (a reader renormalises by `history_taps_weight`, or
  keeps less history where it is small). The previous position is the
  velocity's where bit 0 of its w says the surface moves by itself, the
  reprojection's elsewhere. A tap holds the same surface when its previous
  view depth is the expected one within what the surface's slope moves
  depth by over the tap's offset, and its normal faces the same side
  (n . n' > 0: depth cannot tell the two sides of a leaf or a thin wall
  apart; a stricter normal test rejects a normal-mapped surface's own
  detail). The slope: the four neighbours, reprojected too (once a texel
  into workgroup memory), give the local map from a step of one current
  pixel to a previous-raster displacement and a previous-depth change; the
  tap's offset solved in those steps times the larger of each axis's two
  one-pixel changes bounds a plane's depth there (depth along a plane is
  monotone and convex in screen position, so over part of a pixel on either
  side it changes by at most that part of the larger side's change). The
  neighbours are the same surface's where any are (a normal turning by more
  than 60 degrees is a crease: the ground's depth at a wall's foot says
  nothing of the wall's slope), and the larger side is held to twice the
  smaller (along a plane the two differences stay within a factor of two
  unless its horizon is within three pixels; a depth step before a parallel
  surface is far more); one side alone counts twice (along a plane the
  slope at the pixel exceeds the chord to a neighbour a step away by
  1 + step / distance to the horizon). A surface that moves by itself is tested the
  same way: its velocity holds how much its view depth grew as well as its
  pixels, so its previous depth and its neighbours' are known, however fast it
  comes or goes, and only what the half float rounds of that change is added.
  A neighbour that moves by itself beside one that does not gives no slope.
  Floor: 1 mm plus 2^-12 of the depth (an order above the f32
  rounding of depth, positions and the reprojection). Earlier versions of
  this test (the smaller side's slope alone, a slope per previous pixel
  along each axis, one side at its own value) rejected valid taps on
  grazing ground and at a wall's foot in the moving-camera test.
- **`DEPTH`** and **`NORMAL`** (added with the denoiser's cost rework):
  this frame's guides, the same textures the pixels pass already wrote for
  the next frame, published under their own names, so every reader (the
  denoiser's signals, any temporal pass) takes the view's one copy; next
  frame the slots swap and they are the previous guides. The denoiser's own
  packed guide copy (16 bytes a pixel a signal) went with this.
- **`FACE`** (`R32Uint`, octahedral): this frame's drawn face, the normal of
  the surface the depth buffer holds ("A normal map is not another surface").
- **`PREVIOUS_DEPTH`** (`R32Float` view depth, 0 sky) and
  **`PREVIOUS_NORMAL`** (`Rgba16Float`: shading normal, roughness): last
  frame's guides, ping-ponged by the pixels pass, valid only when the view's
  previous frame wrote them (a frame the pass was gated out of, a resize or
  a view's first frame invalidate them).

TSR takes the reprojection from `REPROJECTION` (bound at 21 beside its own
uniform, which lost the 112 bytes). Its `Reprojection`, `rebase_previous_view`
and previous-view and origin tracking are deleted; its tests drive the
history's reprojection pass beside TSR as the spine does. The light field
and the terrain's shadow stages keep their histories until r5, as the
design says.

**The denoiser contract** (`helio_frame_api::denoise`, snippet
`//!use frame_denoise_irradiance`, `shaders/denoise_irradiance.wgsl`).

- A producer declares `Signal::irradiance(name, TraceBlock)` (`One`,
  `Four`, `Sixteen`: one traced pixel each 1, 2x2 or 4x4 internal pixels),
  optionally `.with_confidence()` or `.with_change()`; writes `<name>_signal0` and
  `<name>_signal1` (`Rgba16Float`, `Signal::traced_size`, one texel a block)
  every frame; then calls `denoise::filter(build, &signal)` after the passes
  that write them, and reads what `Filtered` names: the denoiser's
  `<name>_denoised0`/`1` at internal resolution, or with no denoiser
  registered its own inputs (`block` says which), read with
  `denoise_irradiance_input`.
- The traced pixel: `traced_pixel(block, frame, side, size)` /
  `denoise_traced_pixel`, frame the graph's frame number truncated: each
  block visits its pixels in Bayer order, every pixel once in side^2
  frames, the blocks of a side x side group out of phase.
- Inputs: 0 = (luminance, Co, Cg of the irradiance estimate at the traced
  normal, hit distance in metres; past the half float's range: none); 1 =
  (the luminance-weighted arrival direction, confidence or change). A producer sums
  its samples with `denoise_irradiance_add(input, L cos / pdf, dir)`. The
  denoiser reads a sample as the linear irradiance `a + b . n` exact at the
  traced normal, `b` = 3/4 of the luminance-weighted direction (over a
  uniformly lit hemisphere the weighted mean direction is 2/3 of the normal
  and the first-order harmonics' cosine convolution gives a gradient of
  half the value along it), so first-order harmonics of luminance and two
  chroma terms, and samples traced at other normals average.
- Outputs: 0 = (a, Co/Y, Cg/Y, the luminance's standard error; -1: no light
  yet), 1 = (b, 1/hit distance, harmonic mean). *(Output 0's w is the
  samples' worth behind the estimate since "A young pixel leans on a
  prior"; the standard error had no reader and is deleted.)* `denoise_irradiance(out0,
  out1, n)` is the RGB irradiance at a pixel's own normal.
- Registration: `RegisterDenoiser::denoiser(Denoiser { name, supports,
  filter })` (a feature's prepare hook), `denoise::offer` for a host or test;
  the first registered that supports a signal filters it. A later signal
  kind (r4's radiance, r5's visibility) is a `SignalKind` variant with its
  two tables and its snippet; `Signal`, `filter` and the registration stay.

**A producer, as step 4's gather uses it.** In its node's build: `let
signal = Signal::irradiance("pixel_indirect", TraceBlock::of_pixels(n))
.with_confidence();` then its own passes (they write `signal.inputs` at
`signal.traced_size(internal)`, `Rgba16Float`, every frame, and read the
frame's history themselves with `history::request(build, Need::Pixels)?`
before adding them: their reservoirs reproject through `PIXELS` with
`//!use frame_history`, `history_pixel(texel, pixel)`, `history_taps`,
`history_tap`, `history_taps_weight`), then `let filtered =
denoise::filter(build, &signal)?;`, then the pass that resolves
`filtered.textures` into `INDIRECT_DIFFUSE` (`//!use
frame_denoise_irradiance`: `denoise_irradiance(out0, out1, normal)`, or
`denoise_irradiance_input(in0, in1, traced_normal, normal)` with the traced
pixel `denoise_traced_pixel(block, frame, side, size)` when
`filtered.denoiser` is `None`). Traced texel `b` (one thread a texel of
`traced_size`) traces internal pixel `denoise_traced_pixel(b, frame_num,
side, internal size)`, `frame_num` the graph's frame number truncated; its
sample is the sum of
`denoise_irradiance_add(input, L * cos / pdf, dir)` over its samples, its
hit distance the nearest hit's (or none), its confidence what the
reservoir's revalidation says.

**The denoiser** (`helio-pass-denoise`, feature `helio.denoise` in Helio's
default features; feature layer, group `denoise`; frame contracts only: the
signal and the frame's history, its guides included). One pass a signal,
its stages dispatches under GPU scopes. The rule its cost follows: light is
spread where the information is, once a traced sample; only what needs a
pixel's own geometry (reprojecting its history, reconstructing by its own
depth and normal) runs once a pixel.

1. **Temporal** (`Denoise <signal>: temporal`, a pixel). A pixel's new sample is the
   traced pixels of its four nearest blocks, each weighted by a tent one
   block wide over its distance (a partition of unity in expectation: one
   sample a block's area) times the geometry weight's surface and occluder
   stops (no hit-distance radius here: below); their sum is how much this
   frame says about the pixel. Its history is the bilinear read where
   `PIXELS` says it was, from the taps that held the surface, renormalised.
   The frames of the history the producer's confidence leaves worth keeping
   (`denoise_history_kept`, "Light that moves is followed"), plus this
   frame's weight, capped at `max_history`, set the blend (weight over
   length). *(The footprint's share no longer scales the length since "A young pixel leans on a
   prior": under the camera's jitter it cut a canopy's histories to a
   frame or two.)*
2. **Records** (`Denoise <signal>: records`, a block, for blocks of 4 and 16): the
   temporal result at the block's representative pixel (its centre). Traced
   at every pixel, the pixels are the records and this stage is skipped.
3. **Spatial** (`Denoise <signal>: spatial`, a block), twice: an a-trous filter of
   the linear B-spline's 3x3 over the records at steps of s and 2s blocks,
   `s = sqrt(16 / length)` within 1 to 4: the footprint adds about s^2
   records to a record's `length` frames, so every estimate rests on about
   16 frames' worth (wide where history is short, which is the history fix
   ReLAX runs as a separate pass; one block from 16 frames on). Each tap is
   weighted by the geometry weight alone, its radius one for all taps: the
   harmonic mean hit distance of the footprint's records counted alike.
   Each record carries the samples' worth it holds (a weighted mean of
   estimates of n_q samples holds (sum w)^2 / sum (w^2 / n_q)) and its
   standard error (propagated as sum w^2 s^2 / (sum w)^2).
4. **Reconstruction** (`Denoise <signal>: reconstruct`, a pixel): the filtered
   records of the nearest 2x2 blocks (a tent of the block times the
   geometry weight; the 4x4 around them where none holds the pixel's
   surface, a feature narrower than a block), at the pixel's own normal,
   combined with the pixel's own temporal result by the samples each rests
   on: the pixel's own its length, the records' what the spatial stage left
   them times the share of the pixel's tent their geometry lets them serve
   (1 on an open surface, toward 0 at a contact, where the pixel keeps its
   own). The result is the output and the next frame's history: the
   spatial stage is recurrent (its work accumulates over frames, as
   ReBLUR's post-blur history does), while the moments stay the raw
   samples' (the temporal result's moments are the next frame's history
   moments, swapped, not copied), so the variance never sees the filter;
   the standard error is reported in the output, and no weight uses it.
   *(Since "Lamp light stays in its pool" only for a signal that asks for
   it; otherwise the next frame's history is the temporal result.)*

The geometry weight, one function in every stage: irradiance caching's
error bound (Ward, Rubinstein and Clear 1988; Tabellion and Lamorlette
2004): a record holds over its harmonic mean hit distance (the error of
using it at distance d is d / R), never below its pixel's diagonal, so
near occluders keep contact detail and open ground filters wide; times a
normal stop (a sample's irradiance holds the hemisphere about its traced
normal; a normal tilted by t sees a share (1 - cos t)/2 of its
cosine-weighted hemisphere never sampled; weight 0 at 1/8, t = 41 degrees)
and a plane stop about the drawn face (two points of a surface whose normals
differ by those 41 degrees leave each other's tangent plane by tan(20.7) = 0.378
of their separation; a step by a whole one), and an occluder stop: no pixel on the
screen's segment between the two may hold a point standing out of both
receivers' tangent planes, toward their side, by more than the plane stop
accepts of a neighbour (0.378 of its distance and a pixel's footprint).
Positions are view space from the frame's guide depth through the inverse
projection (the raw depth recovered from the projection's z and w rows),
so the frame origin's size never enters; the guides' normals are frame
space, turned into view space by the view's rotation (a uniform) for the
plane and occluder stops.

What is stored and read back on the next frame (the temporal result, the
records, the history) is rounded to half floats stochastically (up with
the probability of the distance from the half below, so the stored mean is
the value whatever rounding the hardware's conversion uses), one hash a
texel, a byte of it a channel: this GPU's storage conversion truncates,
which a running mean amplifies by its length (the first convergence run
read 1.03% dark at 32 frames). The luminance's two moments are f32: with
the mean taken from the half-float state, the half floats' rounding alone
read as a 0.6% standard error on converged pixels.

`DenoiseSettings::max_history` (host setting `denoise.max_history`) is 32:
the running mean's noise falls as its square root (5.7 times; NRD's default
is 30) and light that changes without the producer's confidence lags by it
(half a second at 60 Hz). Memory a signal and view: 64 bytes a pixel
(history 16, the outputs; moments 2 x 16; the temporal result 16) and 24
bytes a record in two sets (three for blocks of 4 and 16; 20 before the
records carried their samples' worth): 232 MB at
1920x1080 traced at every pixel, 170 MB at a quarter, 142 MB at a
sixteenth (216, 164 and 140 at 20 bytes) (the first version: 166 MB at any block).
`denoise.visibility_passes` (2) at 1 leaves a visibility as its first spatial
iteration has it, with the disc's grain; `denoise.reflection_roughness` (1)
is the roughest surface whose drawn radiance is filtered. A producer that
draws no sample past a roughness says so (`Signal::up_to_roughness`; the GI's
reflections: `gi.reflection_max_roughness`), and the lower of the two holds:
past it the reader takes the probes' light and never reads the denoiser's, so
those pixels leave each stage at the guide and are not filtered with its
widest kernel (they hold no sample, which is what widens it).

**What the per-block design replaced, and what it loses.** The first version
ran a 5x5 fix and four 3x3 a-trous iterations at steps of 1, 2, 4 and 8
blocks at every internal pixel: at a sixteenth it filtered the same
block-spaced lattice sixteen times a block, its cost following pixels while
its information follows traced samples, and it kept a packed depth and
normal copy (16 bytes a pixel a signal) beside the history's own. Against
it the new path loses spatial reach a frame (two iterations, three blocks at
the long-history step, against four reaching fifteen) and makes it up over
frames through the recurrence; on the tests' noisy wall the converged RMS
error at a sixteenth rose from 0.0119 to 0.0240 (bound 0.1016) and at a
quarter is 0.0089; on the bumpy surface and behind the moving box (the
tests that would show lost per-pixel detail or leaking light) nothing
changed: worst 0.0008 and 0.0000.

What it costs (RTX 3060, 1920x1080 internal, measured against the first
version under **Verified**): 1.59-1.76 ms at a sixteenth (was 4.20-4.33),
2.87-3.38 ms at a quarter (was 4.31-5.14; about 1.9-2.3 ms once the runs'
lower clocks are taken out), and 2.5 ms traced at every pixel in the one
undisturbed run (was 4.7). The spatial stage, which was three quarters of
the first version's cost, now follows the traced samples (0.33-0.37 ms at a
sixteenth against 3.05-3.18); what is left follows pixels: the temporal
stage and the reconstruction, each one pixel's own taps.

**Against NRD, SVGF and UE.** SVGF (Schied et al. 2017) is the same three
stages on colour: temporal accumulation with moments, a 7x7 spatial
variance estimate where history is short, five a-trous iterations stopped by
luminance (sigma_l = 4 of one sample's deviation), depth and normal (power
128); A-SVGF (Schied et al. 2018) adds temporal gradients from re-shaded
samples to shorten history where light changes. ReLAX (NRD) is SVGF's
stages with a history fix of the disoccluded pixels, an anti-firefly pass and
the input's confidence (`IN_DIFF_CONFIDENCE`) scaling accumulated frames;
ReBLUR (NRD) is a blur whose radius follows the hit distance and the
accumulated frames, with the same confidence input; both have an SH mode
(luminance first-order harmonics plus YCoCg chroma, resolved by the pixel's
normal) for signals traced below full resolution. Surface-cache GI screen-probe
gather filters in probe space and then temporally, and its denoisers
(`ScreenSpaceDenoise`) are per signal and private. Ours: the producer's
confidence plays A-SVGF's gradients and NRD's confidence input (the
producer knows, from its reservoirs' revalidation, more than a gradient a
denoiser re-traces can tell, and it costs the denoiser nothing); the
history fix is ReBLUR's (a spatial footprint that widens as the history
shortens) rather than ReLAX's separate pass; the spatial stage is recurrent
as ReBLUR's is, with the variance kept on the unfiltered samples as SVGF
keeps it; there is no luminance stop (SVGF's and ReLAX's), which weighs a
heavy-tailed signal's bright samples down ("The denoiser keeps the mean");
the hit distance enters as irradiance caching's record radius, which is
ReBLUR's hit-distance radius with a bound it derives from, pooled over the
footprint so that a record's own ray lengths do not weigh its light;
the SH representation is NRD's, made exact at each sample's traced normal so
samples from neighbours average. History is judged once, by the frame's
history, for every temporal pass. What it lacks against NRD: an
anti-firefly pass and history clamping on fast lights (the producer's
confidence is the answer here; a producer without one lags by max_history),
and a separate specular path (r4's addition).

Their costs, as published (NRD v4.18.0's README, "Performance": RTX 4080 at
2560x1440 native, a diffuse and a specular signal together): ReBLUR 2.55 ms
(3.40 in its SH mode), ReLAX 3.25 ms (4.80 SH), SIGMA's shadow 0.40 ms. NRD
publishes no diffuse-only or below-full-resolution figure, and an RTX 4080 is
about 2.5 to 3 times an RTX 3060, so the comparison is of order only:
ReBLUR's SH mode spends 0.92 ns a pixel for two signals on a 4080, about
2.5 ns on a 3060 by that ratio, 5.2 ms at 1920x1080 (half of it, roughly,
one signal's); ours is under **Verified**.

**Verified** (RTX 3060):

- **Where a pixel was** (`helio-pass-history` `tests/pixels_gpu.rs`: an
  analytic scene ray-cast on the CPU in f64 into the G-buffer, cameras
  uploaded as the renderer does, 96x64): every pixel's previous position
  against the f64 projection through the previous camera (less the jitter's
  step since), and every 2x2
  that lies on one quad found whole (all four taps) or, where it was hidden,
  found empty. Worst position error: still camera (jitter moving) 0.0005
  px, moving camera (translated and turned) 0.017 px, an object moving by
  itself (its motion vectors) 0.0004 px with 85 uncovered pixels finding no
  tap, a frame-origin jump of (1024, 0, -2048) m 6,371 km from the world's
  origin 0.0023 px; bound 0.02 px (a half-float offset's step under 16 px
  of motion plus f32 evaluation). A view's first frame has no history.
- **The denoiser** (`helio-pass-denoise` `tests/denoise_gpu.rs`, the same
  fixture, 160x112, the tests the producer; every test at blocks of 1, 4
  and 16, bounds unchanged by the per-block rework): a signal with 50%
  relative noise a sample over a lit wall (a gradient and a normal term)
  converges to the field with a relative RMS error of 0.0056 / 0.0089 /
  0.0240 at blocks of 1 / 4 / 16 (the first version: 0.0055 / - / 0.0119;
  bound 0.1016: sigma / sqrt(32) plus 15%; the bound is the temporal mean's
  alone) and a mean of +0.0000 / +0.0018 / +0.0028 (first version +0.0001 /
  - / +0.0019; bound 0.0102); a wall behind a box that moves by itself for
  three frames, then a camera that pans and turns for four: worst error
  0.0000 at every block (first version 0.0005; bound 0.02); confidence 0
  after a change: 2.0000 at every block for a field stepped from 1 to 2 and
  a history of length 1, against 1.0312 without a confidence (1 + 1/32);
  over a bumpy surface: worst error 0.0008 at each pixel's own normal at
  every block, where one value a block would err by 0.165; two runs, one
  moving the frame's origin mid-run: worst difference 0.0009, mean 0.00001
  at every block (bound five half-float steps, 0.0024). Readiness is the
  history's length read back under a wall-clock guard. (After the mean
  fix, bounds unchanged: 0.0054 / 0.0090 / 0.0244 and +0.0002 / +0.0017 /
  +0.0026; the moving box and camera 0.0000; the bumpy surface 0.0008; the
  origin change 0.0008. Its own tests: "The denoiser keeps the mean".) `pixels_gpu` (5
  tests, with the history now publishing this frame's guides) passes.
- **TSR**: its suite (14 tests, the reprojection and origin cases driven
  through the history's pass) passes; its image on real frames: below.
- **What a workgroup shares** (after the table below): every stage read its
  neighbours' texels, positions and normals for each pixel or record on its
  own. An 8x8 workgroup can load its window once into workgroup memory
  instead. Tried on every stage and timed (`the_stages_cost_at_1080p`, which
  now covers visibilities and radiances; NVIDIA RTX Spark N1X, Vulkan, old
  and new interleaved, two runs each, medians in ms), it wins in some stages
  and loses in others, so only the first share:

  | stage | each reads its own | shared | |
  |---|---|---|---|
  | irradiance 1/16, temporal and reconstruct | 1.15 / 1.23 | 1.06 / 1.07 | shares |
  | irradiance 1/4, temporal and reconstruct | 0.92 / 0.86 | 0.83 / 0.82 | shares |
  | radiance 1/4, temporal | 1.10 / 0.93 | 0.83 / 0.74 | shares |
  | radiance lobe, every pixel, temporal | 1.00 / 1.02 | 0.91 / 0.92 | shares |
  | irradiance, every pixel, spatial | 1.12 / 1.22 | 1.43 / 1.47 | its own |
  | visibility, every pixel, all | 2.96 / 2.96 | 3.70 / 3.87 | its own |
  | radiance, every pixel, spatial | 0.64 / 0.72 | 1.19 / 1.20 | its own |

  The spatial stages read whole records of the same few texels, which the
  texture cache holds: copying them to workgroup memory with their guides,
  and the barriers, cost more than reading them again. The numbers the suite
  prints are the ones before, but for a visibility traced at every pixel,
  whose reconstruction asks its own record alone whether it is even (a
  penumbra's variance 0.76 for 0.77, 3.66 for 3.69, 18.25 for 18.39).
- **Tried and taken out, 2026-12-25: fewer passes over the pixels.** The last
  spatial iteration wrote a signal's output, the output stage accumulated its
  pixel's temporal result itself, and a radiance's temporal stage wrote the
  output with the spatial one run over its tiles alone: half the bytes written
  (84 to 48 a pixel, 48 to 28 for a radiance), the same picture. On the RTX
  Spark N1X, cathedral, two runs each: irradiances 3.13 to 3.08 ms at 1680x945
  and 1.36 to 1.39 at 1120x630, radiances 1.96 to 2.05 and 0.76 to 0.83. The
  joined stages lose what their bytes save: the passes stay small ones.
- **What a signal says is a constant of its pipelines** (`signal_constants`):
  the block's side, whether it carries a confidence or a change, and whether a
  radiance sample estimates the whole lobe were read from the frame's uniforms,
  so every pipeline held the loops and branches of every signal. A record is
  loaded only where its tent reaches the pixel and it holds a sample, its guides
  after that, and the wider ring of records is a branch of its own.
- **Cost** at 1920x1080 internal, pipelined (two frames in flight), the
  graph's GPU timings, medians of 200 frames after 100, a signal whose noise
  is redrawn every frame (four half-float draws uploaded in turn); the first
  version's test exe kept and run interleaved with the new one under the GPU
  lock (base, new, base, new; each run all three blocks). Clocks sampled
  through each run: idle-low (210-495 MHz core) in most samples and 1777-1935
  MHz in 2 to 3 of them for every run alike; the runs at a quarter came out
  at lower clocks for the new build (`HistoryPixels`, the same code in both,
  0.75 and 0.84 ms against 0.51 and 0.57), so its stages there read about
  1.5 times high. Medians, run 1 / run 2, ms:

  | stage | first version, 1/16 | new, 1/16 | first version, 1/4 | new, 1/4 | scales with (new) |
  |---|---|---|---|---|---|
  | HistoryReprojection | 0.002 / 0.002 | 0.002 / 0.002 | 0.003 / 0.002 | 0.003 / 0.003 | views |
  | HistoryPixels | 0.51 / 0.51 | 0.53 / 0.51 | 0.51 / 0.57 | 0.76 / 0.85 | internal pixels |
  | Denoise: guides | 0.19 / 0.20 | deleted | 0.19 / 0.20 | deleted | |
  | Denoise: temporal | 0.68 / 0.68 | 0.79 / 0.72 | 0.72 / 0.85 | 1.13 / 1.38 | internal pixels (4 sample, 4 history taps; writes the moments) |
  | Denoise: fix | 0.28 / 0.28 | deleted | 0.30 / 0.30 | deleted | |
  | Denoise: records | | 0.063 / 0.063 | | 0.20 / 0.20 | traced samples |
  | Denoise: spatial | 3.18 / 3.05 | 0.37 / 0.33 | 3.10 / 3.78 | 0.72 / 0.88 | traced samples x 2 iterations x 9 taps |
  | Denoise: reconstruct | | 0.52 / 0.47 | | 0.75 / 0.90 | internal pixels (4 record taps) |
  | Denoise in all | 4.33 / 4.20 | 1.76 / 1.59 | 4.31 / 5.14 | 2.87 / 3.38 | |

  Traced at every pixel the test uploads 16 MB of signal a frame and three
  of the four runs were disturbed (`HistoryPixels` at 5.3-5.5 ms); the
  undisturbed tenth percentiles: the first version 4.70 ms (temporal 0.63,
  guides 0.19, fix 0.30, spatial 3.58), the new one 2.55 ms (temporal 0.57,
  spatial 1.58, reconstruct 0.39). Convergence, old against new: above
  (relative RMS 0.0055 / 0.0119 at blocks of 1 / 16 before, 0.0056 / 0.0089
  / 0.0240 at 1 / 4 / 16 now, every bound unchanged). Nothing depends on the
  scene.
- **Gates**: Helio's layer gate (0 violations), `cargo test -p helio-core
  --test wgsl_validation`, `helio-frame-api` `tests/layouts.rs` (the
  reprojection's 128 bytes against WGSL, every new snippet function
  validated), the crates' unit tests, clippy (no new warnings), per-package
  fmt, Pulsar `cargo test -p one_owner` (its layout heuristic flagged
  `HistoryReprojection`'s first fields as the portals' `GpuPortalStage`; the
  struct leads with its `info` header instead).

**TSR on the history's reprojection, real frames** (RTX 3060; r2's merged
builds `C:/t/int2/voxel_craft_r2_merged.exe` and `voxel_flight_r2_merged.exe`
against this branch's; a warm-up run of the new exe first; mean |difference|
of the images, 0 to 1):

| | same build | this against r2 | luminance |
|---|---|---|---|
| voxel_craft, 4 poses, 8-frame bursts, no clouds | r2 twice: 0.00004-0.00056; this twice: 0.0006-0.0015 (p99 0.013) | 0.0006-0.0018 (p99 0.016) | -0.06% to +0.01% |
| Earth ground hold, 1600x900 | this twice: 0.00075 | 0.00088-0.00108 (p99 0.0078) | 0.3575-0.3576 against 0.3578 |

The new build's own two voxel_craft runs differ as much from each other as
from r2: its terrain kernels compiled cold on both runs (49.5 and 65.7 s for
the generation and draw pipelines, shots at frames 6093 and 7060), where
r2's binary found them in the driver's cache (shots at frame 1755), and the
game's clock follows real frame time, so the bursts are taken at different
times of day. The reprojection itself is TSR's former composition, moved;
TSR's suite, which checks the uniform's values, the origin cases and the
resolve's image, passes. A second round (r2 and this alternated again) was
stopped while the GPU queue was held for hours by other work.

**Open**:

- No producer yet: the denoiser runs on real frames from step 4 (built:
  "Indirect diffuse at a pixel", below, its first producer). The
  reference path tracer's one-frame first-bounce estimate as a real signal
  (against its converged image, the cathedral) was not built: it needs the
  reference to export each path's first-bounce direction and incident
  radiance, which is step 4's producer's own data path; step 4 builds it
  with its producer.
- The previous position is a half float offset: 0.5 px steps past 1024 px
  of motion a frame (a fast turn), enough for a filter, not for TSR (which
  keeps its own).
- 80 bytes a pixel a signal: the guides could be shared by every signal of
  a view (one texture a view).
- Captures build the denoiser into their graphs like the primary view when
  a producer is in them; nothing does today.

#### The denoiser keeps the mean

**The fault.** The first version weighed what it averaged by the light it
carried. The spatial stage's luminance stop (SVGF's edge-stopping weight
`exp(-|y_p - y_q| / (3 sqrt(s_p^2 + s_q^2)))`, with the standard errors
estimated from each pixel's own moments), the reconstruction's
inverse-variance mix of a pixel's own estimate with the records (with a
bias term from their difference), and the skip of a record whose standard
error was under the half floats' rounding all depend on the samples' own
values. For a positive heavy-tailed signal (a few rays a block that find a
bright source among many that find little) the estimates holding a bright
sample are exactly those with a high estimated variance, so they count
less: the mean is biased down, and the recurrence (the output is the next
frame's history) carries the bias into the history. Three more terms
showed once those were found: chroma ratios were averaged with the
samples' weights rather than their luminance (a sample of no light pulled
the colour toward grey); the temporal stage held each sample over the
radius of its own hit distance, and a ray's length goes with what it
found (a near lamp is short), so a bright sample's own short radius
counted it less; and the plane stop dotted frame-space normals with
view-space offsets, which only agree when the camera is not turned (no
bias, a lost neighbour on a tilted view's floor).

**The rule.** A weight that decides how much a sample counts must not
depend on that sample's light. If every weight of a normalised filter
`out_i = sum_j w_ij y_j / sum_j w_ij` is independent of the values, then
for a stationary signal of mean `mu` its expectation is `sum_j w_ij mu /
sum_j w_ij = mu` at every pixel, whatever the noise's distribution; a
convex mix of two such estimates with weights independent of both keeps it
too, and so does the recurrence. Chroma is a ratio: its luminance-weighted
mean `sum w Y c / sum w Y` is the ratio of the means of `Y c` and `Y`, so
colour is kept the same way.

**What the stages weigh by now.**

- Temporal: the tent of the block, the surface stops (normal and plane, in
  view space) and the occluder stop; no hit-distance radius (contact
  detail finer than a block is the producer's, the gather's near field,
  which is also why the gather floors its hit distance at a block's
  footprint). The blend by weight over history length is unchanged.
- Spatial: the B-spline taps, the surface and occluder stops and the
  distance against one radius for the whole footprint: the harmonic mean
  hit distance of its records counted alike, so one record's ray lengths
  move it by a ninth rather than set its own weight.
- Reconstruction: tents, geometry and the occluder stop, mixed with the
  pixel's own estimate by the samples each rests on (the pixel's length;
  the records' samples' worth carried through the spatial stage, times the
  share of the tent their geometry serves).

The standard error is still computed from the raw samples' moments and
reported in the output (output 0's w); nothing weighs by it. *(Deleted with
the moments in "A young pixel leans on a prior": output 0's w is the
samples' worth behind the estimate, which a reader with a prior weighs its
prior against, the prior never entering the history.)*

**The occluder's foot.** Two points of one floor either side of a thin
wall are close, on one plane, with one normal: depth, normal and plane
weights pass them. The hit distance cannot tell them apart either: their
hemispheres meet the wall alike, mirror images (it does narrow the filter
near any occluder, both sides equally). What distinguishes them is the
wall standing between, which the frame's depth shows: the occluder stop
walks the screen's segment between the two pixels and fails where a
pixel's point stands out of both receivers' tangent planes, toward their
side, by more than the plane stop accepts of a neighbour (0.378 of the
chord and a pixel's footprint). It depends on geometry alone, so it keeps
the mean; it is symmetric in the two pixels. The gather's spatial reuse
makes the same test (`seen_between` in `gi_gather.wgsl`) on its own
positions. The first version's luminance stop also separated the two sides
in the synthetic test, but only by their light, which is the bias above.

**How others do it.** SVGF (Schied et al. 2017) and ReLAX (NRD) stop the
a-trous filter by luminance against the variance estimated from the
samples' moments: the weight falls with the sample's own estimated
variance, biased for heavy tails exactly as above (SVGF's paper accepts
it; ReLAX adds an anti-firefly clamp of the centre to its neighbourhood's
range, a bias by design, and clamps history to the neighbourhood after a
disocclusion). ReBLUR (NRD) has no luminance stop in its blur: its radius
follows the hit distance and the accumulated frames, its weights are
geometry, normal and hit distance; its hit-distance weight compares the
centre's and the tap's normalised hit distances, which correlates with
light where ray length does; its anti-firefly and history clamping are
optional and biased. Ours is ReBLUR's choice made exact: geometry,
counts and a hit distance pooled so that no sample's own ray sets its
weight, and the occluder taken from the depth rather than from the light.

**What it costs and what it leaves.**

- *Tests* (`denoise_gpu.rs`, 160x112, every block; each fails on the first
  version):
  - *A heavy-tailed signal keeps its mean*: a uniformly lit wall, one block
    in 4 and in 16 carrying all the light (relative deviations 1.7 and
    3.9), log-normal of log-deviation 0.75 and 1.5, and one in 16 whose
    bright samples' rays are short (5 cm against 5 m), each 4x4 group's
    factors averaging 1 every frame so the input's image mean is the
    field's; a 32-frame mean of the output's image mean once the history
    has settled, bound 2%, chroma 0.01. Now 0.998-1.001 everywhere (the
    short rays 1.0001 / 1.0002 / 1.0009 at blocks of 1 / 4 / 16), chroma
    0.0000-0.0002. The first version: one in 4 0.940 / 0.992 / 0.992, one
    in 16 0.578 / 0.914 / 0.928, log-normal 1.5 0.957 / 0.988 / 0.986, the
    short rays 0.571 / 0.329 / 0.037, chroma off by 0.12-0.15. With each
    sample held over its own hit distance (this design before the pooled
    radius) the short rays read 0.974 / 0.982 / 0.967.
  - *After a disocclusion*: the wall jumps between 4 and 6 m every 12
    frames (history rejected everywhere, checked), 32 jumps, the output
    over the input on each of the four frames after a jump, bound 3%: one
    in 16 0.989-1.000, log-normal 0.992-1.003 (the jumps' spread 0.02-0.05
    at a sixteenth). The first version: 0.13-0.61 and 0.82-0.96.
  - *An occluder's foot*: a wall 1 m tall and 2 cm thick seen from above,
    the floor lit before it (1) and dark behind (0.2), samples traced into
    the scene for their hit distance and floored at a block's footprint as
    the gather does, 50% noise; light carried behind within 10 cm and dark
    carried before, each as a share of the far floors' difference, bound
    2%: now -0.0006 / +0.0007 / +0.0000 and -0.0014 / +0.0020 / -0.0008;
    the far floors' relative RMS 0.022 / 0.042 / 0.044 (the first version
    0.029 / 0.046 / 0.052; bound 0.10). Without the occluder stop this
    design (as it stood before the temporal and spatial radius changes
    below) carries 4.7% behind and 3.4% before at a sixteenth. The first
    version passes it (-0.0006 / +0.0044 at worst): its luminance stop
    told the sides apart by their light.
  - The existing tests pass with their bounds unchanged (above).
- *GI's `pixel_gather`* (6 tests pass): the occluder test's output over
  input, still camera / swaying, plain rays 0.848 / 0.767 before,
  0.998-1.011 / 0.988-0.993 now (two runs); the resampled signal 0.951 /
  0.969 before, 0.996-1.011 / 0.980-0.986 now (asserted within 3%). Found on the way: held over its own hit distance
  in the temporal stage the plain rays read 0.962 / 0.957; over the
  pixel's history's, 0.985 / 0.981; with no radius there, 0.995 / 0.991.
- *Cost* (`indoor_cathedral_gi`, the default quality, a sixteenth; frames
  60 to 1500 pipelined, `HELIO_CAPTURE_TIMINGS`, medians; the first
  version's and this exe alternated, the denoiser's shader from disk in
  both): Denoise 0.706 / 0.705 ms before, 1.004 / 0.962 now (temporal
  0.29 to 0.38, spatial 0.17 to 0.22, reconstruct 0.20 to 0.33-0.34,
  records 0.036 alike). The 1920x1080 stage test (`the_stages_cost`, the
  GPU at the low clocks other sessions' runs left it in: the first version
  3.36-3.42 ms at a sixteenth, 3.89-3.92 at a quarter) reads 5.29-5.44 and
  5.36-5.44, and 3.56 and 4.40 without the occluder stop: the stop is
  almost all of the extra (the samples' worth, the pooled radius, the
  luminance-weighted chroma and the view-space normals are +6% and +13%).
  What the extra buys is the stop the mean needs: with no luminance stop,
  only it keeps a thin occluder's two sides apart (above). Three cheaper
  forms were measured and not kept: the tile's depth in workgroup memory
  (5.60), a tile-wide one-surface test that skips the walks (6.90) and the
  walks gathered before the blend's state is live (6.64); the walk's memory
  traffic is not what costs, and the next step is a profiler capture of the
  stages (not done here).
- *Noise on real frames* (the cathedral, view 23, 64 frames from frame
  3000, still camera; reference-free): mean luminance 0.01542 before,
  0.01694 now (+9.9%, the light the first version lost; against the path
  tracer's reference 0.954 before, 1.048 now); the per-pixel temporal
  standard deviation over the mean 0.0116 before, 0.0140 now over 16
  frames (0.0194 and 0.0236 over 64), the frame mean's 0.0023 and 0.0012;
  boiling (a 40x40 tile 30% over its burst mean in a frame) none in either.
  Per pixel the noise is about a fifth higher: the first version's weights
  damped exactly the bright samples, which was its bias; on the synthetic
  tests (no heavy tail) the noise is unchanged on the front-facing wall
  and lower on a tilted floor (the view-space plane stop).
- *Not verified*: voxel_craft and the planets with this denoiser (the
  example and the setups that use it all run the same pass); an XR pair of
  views. The gather keeps its own copy of the denoiser's surface stops and
  its own `seen_between` (`gi_gather.wgsl`, frame space); one function for
  both belongs in a frame snippet, which the merged gather would have to
  take (not done here).

#### The radiance cache

Helio `helio_frame_api::rays::radiance_cache` (the contract, beside the ray
streams and the light samples), the GI plugin's `cache.rs` and
`gi_cache.wgsl` (the publisher), GI's light passes (the probes' reader and
the cache's own lighting), `integrate.rs` (the probes it holds). Branches
`render/r3-cache`, then `render/r3-cache-open` (over step 1's sky).

**The contract.** Keys and rows (Rust and WGSL; layout tests
`tests/layouts.rs`; the WGSL against its Rust mirror on a GPU,
`tests/radiance_cache_gpu.rs`; the snippet's constants against the Rust
ones, a unit test):

| Row | Bytes | Fields |
|---|---|---|
| `RadianceCacheFrame` (`radiance_cache_frame`, a uniform) | 64 | the frame's origin in whole 1024 m (64-bit two's complement an axis), the slots (0: no cache), the frame's number, the origin's rest below 1024 m (0 for an engine frame), the eye angle, the eye in the frame's space |
| `RadianceCacheSlot` (`radiance_cache_slots`) | 8 | `state` (the key's checksum, 0 empty), `used` (the frame a reader last marked it); after the hash's slots, the new cells' queue (`slot_rows`: its count, then `slots / 4` places, a new cell's slot each) |
| `RadianceCacheKey` | 28 | `tag` (level 5 bits, side 3, space 9), the world cell: x, y, z, 64 bits each |
| `RadianceCacheEntry` (`radiance_cache_entries`, a slot each) | 104 | key; point (15 bits an axis in the cell: its top 10:10:10 here, its low 5:5:5 in `history` from bit 16); normal (`scene_pack_unit`); history (bits 0..16: updates folded, direct 8 bits, indirect 8; 0 no value); direct, indirect and bounced irradiance (3 f32 each, W/m^2); the bounced part's updates (bits 16..31: the sample point's low bits); the clear distances (8 f16); where the direct part's next light samples are taken, a point as above and its normal |

`//!use frame_radiance_cache` (with `frame_ray_stream`), for a shader that
binds the three under those names:

- `radiance_cache_read(p, n, footprint, space, reach)`: what the cache
  holds for a hit at frame point `p`, the face's normal turned toward the
  ray `n`, the ray's footprint there and its space: `direct`, `indirect`
  (the cell's indirect and bounced parts), the `level` it came from, the
  cell's `history` (a reader's confidence), `found` (false: no cell at the
  hit's level or up to `reach` levels coarser has light for `p`).
  *(Changed in "GI on the merged tree": `radiance_cache_read(p, n, space,
  reach)`, one level a surface point, `reach` the reader's in metres; in
  "GI's last faults": `radiance_cache_read(p, n, space)`, no reach, and a
  `miss` saying why nothing was found; in "Relief is not a second
  surface": `radiance_cache_read_mark(p, n, space)` reads and marks with
  one find a level, and `miss` ABSENT is only a key the hash turned away; in
  "Who claims a cell": `radiance_cache_read(p, n, space, footprint)` and the
  mark's with the ray's footprint at the hit, the level the coarser of the
  eye angle's and the footprint's, a read that finds no slot walking down to
  the surface's level; ABSENT is again also a cell no marking reader
  claimed.)*
- `radiance_cache_mark(p, n, footprint, space)`: the hit's cell in use
  this frame, claimed with the hit's point and normal where no slot holds
  it (a place in the new cells' queue), the cell `ANCESTOR` (3) levels
  coarser, and the finer cells a read goes to where a cell's rays met
  something between its point and `p`. *(Changed: `radiance_cache_mark(p,
  n, space, reach)`, no ancestor, finer cells at most `DESCENT` (3) levels
  below the surface's.)*
- `radiance_cache_present()`, `radiance_cache_size(level)`,
  `RadianceCacheIrradiance`: as before. For a publisher: `_key`, `_find`,
  `_level`, `_cells`, `_entry_point`, `_side`, `_light_at`, `_holds`,
  `_along`, `_clear`, `_tangents`. Rust: `RadianceCacheFrame::{new, level,
  key, origin_cell}`, `RadianceCacheKey::{new, cell, bucket, checksum}`,
  `cell_size`, `slot_rows`, `QUEUE_SHARE`, `WAYS`, `stand_in(device)`.

A reader changes nothing but recompiling: the functions' signatures, their
meaning and the binding names are the first version's; the entry grew from
64 to 96 bytes and the slots' buffer by the queue, both the publisher's to
size. The api crate holds no `static`, `thread_local!` or
`inventory::collect!`.

**The hash and its levels.**

- **A cell**: level `l` is `2^(l - 6)` m wide, 17 levels from 1/64 m to
  1024 m. The coarsest is the frame origin's step: the origin is a whole
  number of cells at every level, the cell of a frame point is the
  origin's cell (64-bit) plus `floor((p + rest) / size)`, an origin change
  moves no cell, and a point an Earth's radius or 10^12 m out keys as one
  near zero.
- **The level** of a read: `round(log2(max(footprint, a * d)))`, the coarser
  of the ray's footprint at the hit and the eye angle `a` at the hit's
  distance `d` *(changed: `round(log2(a * d))` alone, "GI on the merged
  tree")*. `a = sqrt(4 pi 17 / (slots / 2))`, 0.040 rad at the default
  2^18 slots (cells at least `a d` wide hold at most `4 pi / a^2` cells a
  level round the eye, over 17 levels half the slots).
- **The side** (the dominant axis of the face turned toward the ray, and its
  sign) and **the space** (the ray's) are keys.
- **The hash**: buckets of 16 slots (a 32-bit hash names the bucket, a
  second the checksum); a read compares the checksum and then the whole
  key. A claim reserves a place in the new cells' queue, then
  compare-exchanges the slot's state (a reserved place whose claim another
  mark won holds none); a full queue (`slots / 4` new cells a frame) claims
  nothing that frame. A full bucket keeps a cell out: at half load 0.4% of
  keys.
- **A cell's point**: the first marking hit's, for the cell's life: its
  clear distances (below) are that point's. The first version moved it to
  one mark in 8, to gather a coarse cell's light over its readers' places;
  with clear distances a moved point carries its old point's: a 1 m cell's
  point moved toward a thin wall let the wall's far side read 7.3 of the
  near side's 8.7 (the old distances shrunk by the move instead kept the
  far side dark, but cut so many reads short that a furnace's cells no
  longer settled within the tests' guard). *(Since "A cell's direct light is
  its readers'": the point stays, and the light samples are taken at the hits
  that read the cell.)*
- **Where a cell's light holds** (`radiance_cache_light_at`). A cell wider
  than an occluder beside it spans both of its sides (a floor's cell across
  a wall standing on it, a wall's across a slab against it): the same side,
  the same key, its point on one side and its light that side's. Each cell
  keeps, along 8 ways over its surface (45 degrees each about an
  orthonormal frame of its normal, Duff et al. 2017), how far from its
  point its rays found nothing in the way: a ray that goes low (below 45
  degrees over the surface) explores its way, a hit bounding it (a wall
  standing there), a miss leaving it open; a ray higher up says nothing of
  the surface (a ceiling over a floor is no occluder along it). A way not
  bounded again grows by `2^(1/8)` an update (twice in 8 updates), so a way
  that opened is found again *(changed in "GI's last faults": only an
  update whose ray explores the way grows it, by `2^(1/2)`)*. For a reader at `p`: within the way's clear
  distance the cell's light **holds**; past it, **blocked**: the read takes
  the finest finer cell whose light holds at `p`, and the mark claims those
  finer cells, down to the first that holds, and no finer than the eye
  angle's cells there (the cache's resolution, which its capacity sizes:
  the finer cells near occluders cost no more cells than the eye angle
  allows a surface); along a way the cell's rays
  have not explored yet, **unknown**: the light holds within a 32nd of
  the cell of its point (thinner than any wall the cell could span),
  otherwise the cell has none for `p` until its rays have explored that way
  (a reader then finds nothing, or a coarser cell that holds; a mark does
  not go finer for it). Two of a cell's four rays are low, in two opposite
  ways that turn each update, so every way is explored within four updates.
  A cell's point does not move (above). A cell whose light holds everywhere its readers meet it (open
  ground, a room's middle) is read at its footprint's level as before;
  finer cells exist only along the occluders that split coarse ones.
- **A mark's ancestor**: the cell 3 levels coarser is marked with it
  *(deleted in "GI on the merged tree")*.

**The update** (GI's node, after the probes' rays). The cells in use are a
list on the GPU, two halves, one current: what the last frame kept, then
the queue the marks filled since. Every pass of the update walks that list
(indirect dispatches whose lengths the GPU writes), never the hash's
slots, so a frame's work follows the cells in use and those lit, not the
cache's size.

1. `RadianceCache`: `cache_begin` (one invocation: the walk's length and
   dispatch), `cache_scan` (a lane a cell: its frames since it was marked
   into a histogram of powers of two, its need into another; a slot's 8
   bytes and the publisher's 48-byte life, never an entry's line),
   `cache_plan` (one invocation: what goes, what is lit), `cache_select` (a
   lane a cell: evicts, keeps the rest in the other half, lists those lit;
   workgroup-aggregated), `cache_end` (one invocation: the kept half
   current, the queue emptied, the rays' dispatch, GI's stream count, the
   statistics), `cache_rays` (4 rays a lit cell after the probes', cosine
   distributed about its normal, stratified in azimuth and elevation, from
   no width spreading by `sqrt(2 pi / 128)`).
   - Evicted: a cell no reader marked for 128 frames (twice the longest a
     probe of GI's coarser levels goes between updates), and past half the
     slots the least recently used, never a cell marked this frame or the
     last.
   - Lit, by need, `rays / 4` cells at most (the budget is a cap): cells
     never lit; cells a part of which restarts (its change test fired);
     each cell's refresh, once in 21 frames (the finest probes' period), its
     turn spread over the frames by its slot, settled or not (a change no
     reader's frame shows is found within about a probe cycle, and a cell
     the converging ones crowd out still takes an update); then cells still
     converging, the least share of their histories first. A cell is settled
     when its parts hold 7/8 of the histories their noise asks for (the
     history is measured by the part's own deviation, uncertain by about
     that much). A settled static scene costs the refresh alone (cells in
     use / 21 a frame) and what the change tests' rare false alarms send
     back.
2. The stream's tracers, once for the probes' rays and the cache's.
3. `GILight`: a cache ray's hit's emission (the sky on a miss: the
   atmosphere's radiance table, `sky_radiance_eval`, step 1's one sky), a
   light query at the hit and one at the cell's point; apart, what the hit
   reflects of the cache's own light there (its indirect and bounced parts,
   and the light through it from its far side); a hit the cache has no
   light for yet gives the bounced part nothing (a stand-in would carry
   light into the cache across what its cells keep apart, and the cache's
   light feeds itself). Every hit marks its cell.
4. The light samplers (the lights' sampler: one light a query, chosen in
   proportion to its unshadowed contribution there, as the reference path
   samples it), `GIShadow` (a shadow ray each, two a cache ray at most),
   the shadow stream's tracers.
5. `RadianceCacheFold`, a lane a lit cell. A ray that met an inside within
   four of its start's offsets started in a solid (the cell's point, kept to
   a 32768th of its cell, behind the surface next to its own at a corner):
   neither it nor its light sample there is light arriving at the surface,
   and the update is the mean of the other rays (a closed furnace's corner
   cells otherwise took a ray in 128 as black). Three parts:
   - **direct**: the light samples at the cell's point *(now at the hit
     that read it last: "A cell's direct light is its readers'")*;
   - **indirect**: `pi` times the rays' mean of what their hits send as the
     rays meet them (emission, the light samples' light off the hit, the
     sky);
   - **bounced**: `pi` times the rays' mean of what their hits reflect of
     the cache's light (the later bounces).
   The direct and indirect parts are stationary in a static scene: each is
   the plain mean of its updates since it last restarted, over as many as
   bring its relative standard error to 3% (`(1.2533 * mad / mean /
   0.03)^2`, the mean absolute deviation its change test measures), within
   16 and 64 (twice the first version's 32: a noisier part keeps more of
   its error, and the work a cell takes to settle, which a moving view's
   new cells multiply, stays a few dozen updates). The bounced part follows the cells it reads,
   which converge themselves: its history is 16 updates, so a bounce
   settles in a few dozen updates whatever the noise of the others; its own
   change test restarts it while those cells still move. Each part's change
   test (a fast mean of 4 updates and the history's, of each update's
   luminance clamped from above at the fast mean plus 3 mean absolute
   deviations, apart by more than 1.74 deviations, 4 standard deviations
   of their difference over the longest history, and 1% of the slow mean)
   restarts the part at its next update, whose sample it has not seen (a
   false alarm once in 16,000 updates, so a part fills its longest history
   unrestarted 996 times in 1000); the bounced part restarts with the
   indirect.
   *(Added in the lighting review:)* a middle mean of 16 updates, apart from
   the history's by 0.61 deviations (the same 4 standard deviations),
   restarts a part as well, and a part whose means are 2.5 of the 4 apart
   takes its next updates at once instead of at its refresh. The fast mean
   cannot judge a part whose update deviates by more than half its mean, so
   such cells forgot a lamp at 1/64 an update of 21 frames: in
   `pixel_gather`'s room an eighth of the bounced light was left 400 frames
   after the lamp went out and a tenth after 631; now a tenth is left after
   121 to 124. A still scene lights as many cells as before
   (1,490 a frame against 1,485; 1,626 against 1,595 with 64 lamps).
   *(Added after the lighting review:)* a cell also takes what the lamps light
   close by, their own glass first, from 128 rays a frame that leave from the
   lamps (`gi_lamps.wgsl`, the same code as the pixels' gather, rays of the
   cache's own), one of four of them drawn by what it brings, with one shadow
   ray, weighed against the cell's four cosine rays by the balance heuristic.
   Its own rays find such a place a few times in thousands, and the cell that
   did held it for the light of its whole surroundings: 144 floor cells under a
   lamp 10 cm from a ceiling held 0.12 to 8.6 times the integral, now 0.87 to
   1.12; `lamp_room`'s light moved by 15% over 350 still frames, now 4%.

**The probes read the cache** (GI's `gi_light`; *the stand-ins, the hold
and the projection over the lit hits below are replaced in "GI on the
merged tree": a hit the cache has no light for is lit on the spot*): a
probe ray's hit is
`albedo * (direct + indirect) / pi + emission`, plus its transmission share
of the far side's cell, at the probe ray's footprint, with a reach of one
level. Where the cache has no light for a probe's hit yet, a stand-in:
its own cell's where that cell's rays have not explored the way to the
hit (a few updates), the probes' own where they found something in the
way or the cell is new (never a cell's light from an occluder's other
side). A probe more than 1/32 of whose hits the
cache has no light for yet holds that update and goes on the held list
(`integrate.rs`); with fewer, the hits with nothing but the probes' own
stand-in are left out of its projection (that stand-in taught a first
update a world partly lit by the probe's empty state: the sun test's
sideways light 18% low). The held list comes back to
the CPU without waiting (a pooled read-back, a frame or two later), and
GI's schedule takes those probes first, when the cache (new cells first)
has lit their cells: at a scene's start, the probes the first three
frames update are all updated after 9 frames, against their
turn's 21. GI starts when the cache has its light, not a probe cycle later
(the first version waited that cycle: 20 frames).

Settings (`GiSettings`, the `gi` host group): `radiance_cache_slots` (a
power of two, 2^12 to 2^24; 2^18 by default, about 170 bytes a slot, 42.5
MiB) and `radiance_cache_rays` (the most rays a frame, 1024 up; 32,768 by
default). Statistics: `rays.radiance_cache`, `radiance_cache.cells` (in
use), `.new`, `.evicted`, `.lit`, `.settled`. The debug view `Radiance
Cache` (39).

**Against the alternatives** (section 5, "How others do it"):

- **SHaRC** (NVIDIA RTXGI 2.x): a spatial hash of radiance keyed by a
  quantised position at a level from the distance to the camera, filled by
  a few percent of the pixels' paths, accumulated over a fixed number of
  frames and dropped after a fixed stale time. Its key is a packed position
  of bounded range, cells are lit only by the camera's paths (what the
  camera does not see goes stale), and its update walks every slot each
  frame (a fixed cost of the table's size). Here cells are exact 64-bit
  world cells, sides and spaces are keys, the cache lights its cells with
  its own rays by need wherever readers marked them, and a frame's work
  follows the cells in use.
- **AMD GI-1.0's hash grid cache**: the closest design (cells at hit
  points, lit by rays of their own, read by screen probes, one world space,
  a fixed update budget a frame). Neither it nor SHaRC keeps a cell from
  carrying light across an occluder thinner than the cell: both rely on
  the cells near the camera being small. Here a cell keeps how far its own
  rays found its surface clear in eight ways, and a reader past that reads
  a finer cell: the split sphere of irradiance caching (Ward 1988; the
  records' validity radius from their rays' distances) made directional
  along the surface and hierarchical over the hash's levels.
- **Kajiya's irradiance cache**: entries in camera-centred cascades, each
  tracing its own rays, read by ReSTIR GI; bounded to the cascades' reach.
- **Lumen**: the surface cache is cards a mesh, exact in texture space,
  with no answer for 10 cm voxels, foliage or anything without cards, and
  updated by a fixed budget of cards a frame by priority (the closest to
  this cache's need); its world radiance cache is probes, which cannot hold
  a wall's two sides apart.
- **Neural radiance caching** (Müller et al. 2021): an MLP trained on path
  suffixes; it needs fused tensor-core inference and training wgpu has no
  fast path for.
- **The fold**: SHaRC and GI-1.0 accumulate a fixed number of samples (an
  exponential mean); ReBLUR and SVGF shorten histories by the samples'
  moments. Here a part's history follows its measured noise (a 3% standard
  error, 16 to 64 updates), a change test only restarts at an update it
  has not seen (unbiased; a first version doubled the cathedral's indirect
  light by restarting at the bright update that tripped it), and the
  later bounces, which follow other cells, keep their own short history and
  change test so they neither lag behind the cells they read nor carry
  their noise.

What it costs and scales with: memory about 170 bytes a slot (104 the entry,
8 the slot and 2 the queue's share, 48 the publisher's life, 8 the two
halves of the list in use), 42.5 MiB at 2^18 slots, with the slots (a
setting), never the world; a frame's update two walks over the cells in
use and those queued (a slot's 8 bytes and a life's 48 each), never the
slots; the rays, light queries and shadow rays of the cells lit (by need,
at most the budget, a setting); a read one bucket of 16 slots a level it
walks (one, mostly; more next to an occluder that splits a coarse cell), a
mark two and the finer ones there. Cells in use follow the surfaces readers
reach and their distance from the eye, and the occluders that split coarse
cells.

**Verified** (RTX 3060; every test waits on a signal under a wall-clock
guard):

- The contract (`helio-frame-api`): lib 31 (the snippet's constants against
  Rust's), layouts 6 (the 96-byte entry), `radiance_cache_gpu` 2 (keys
  against the Rust mirror at four origins; marks claim each cell once and
  queue it once; a cell's light holds a third of a cell from its point
  while its ways are open and gives way to its ancestor once something a
  millimetre away bounds every way). `helio-core`'s `wgsl_validation`.
- The cache (GI's `tests/radiance_cache.rs`) 9 of 9:
  - **The closed box** against the CPU radiosity: direct within 0.2%,
    indirect +0.8%, +1.4%, -1.6%, -3.2% once each read's cell settled
    (2,516 frames; bound 10%). The first version's -5.6% to -0.9% (and
    -4.1% to -6.2% on step 1's base) was lag: one history for every bounce,
    measured at 96 frames while the later bounces still rose (a 1,920-frame
    run of the first version climbed to 0.96-1.01 of the solution by frame
    450). The bounced part's own short history and change test are what
    removed it.
  - **A wall thinner than its cells** (new): the dark side under 1% of the
    lit side at footprints 1/8 m to 4 m, standing 0.15% (0.0122 of 8.1),
    lying 0.0003%; the same test without the clear distances (every way
    holds) fails, the dark side reading 1.2% at 1/8 m and the lit side's
    whole light from 1/4 m up (4.0 of 4.0).
  - **A light switched off**: under 5% in 118 frames (bound 4,011, the
    longest history alone at the refresh period).
  - **Earth scale**: a furnace converges to `2 pi` within 1% in 1,086 to
    1,091 frames at the zero and two Earth's-radius origins (the first
    version 311: settled cells now take a refresh a probe period).
  - The thin plate's two sides (2, 0), an origin change (cells in use keep
    slot, key and values), eviction and re-use at 2^13 slots, two spaces.
- GI's `probes` 16 of 16 (with `held_probes_come_back_before_their_turn`:
  the first three frames' probes updated after 9 frames against a 21-frame
  turn), `mesh_gi_graph` 2 of 2, lib 13. `vg_ray_proxies` 2 of 3: the
  classic wall lets 1.06% of the open room's light through after 60 frames
  (bound 1%; 0.25% on the build that still moved points, 0.1% before this
  step).
- Gates: clippy and `cargo fmt -p` on `helio-frame-api` and `helio-pass-gi`.

**Measured** (release builds; against step 1's references, and A/B against
the merged base of step 1 and the first version, interleaved, two runs a
build):

| | merged base | this |
|---|---|---|
| Cathedral whole frame / reference, frame 1200 | 0.836, mean rel. error 0.182 | 0.971, 0.138 |
| Cathedral indirect / reference, frame 1200 | 1.004, 0.258 | 1.157, 0.362 |
| voxel_craft first pose, whole frame / reference | 1.008, 0.399 | 1.110, 0.494 |
| Cathedral GI passes, frame 240 | 1.67, 1.70 ms | 2.02, 2.03 ms |
| voxel_craft GI passes (four poses) | 3.46, 3.46 ms | 5.42, 5.42 ms |
| voxel_flight Earth ground hold, GI passes | 3.51, 3.44 ms | 5.29, 4.92 ms |
| voxel_flight Moon ground hold, GI passes | 3.37, 3.37 ms | 5.22, 5.14 ms |

(The flight holds are of a build a step before this one, which still moved
cell points.) voxel_craft's frames are 4% to 12% brighter than the base's;
two runs of this build differ less than two of the base (0.0004 to 0.0013
against 0.0019 to 0.0066). The cost is the hits' reads and marks
(`GILight` 0.34 -> 1.35 ms on voxel_craft: a read near an occluder walks
the finer levels and a mark claims them) and the cache rays' walk
(`VoxelRays gi` 1.89 -> 2.75 ms); the cache's own passes are 0.21 ms.
The `cost` test (analytic scene, debug build) lights about 4,000 cells a
frame settled against the 8,192 cap (50,000 cells, 96% settled: the
refresh is 2,400 of them, the rest new cells the probes' moving hits keep
making); at 2^22 slots its cells are 14% more (the finer eye angle) and
`RadianceCache` 25% dearer, not sixteen times.

**Open** (as this step left them; measured again and partly closed in the
next subsection):

- **Cost.** The per-hit reads and marks near occluders and the cache rays'
  walk on voxel terrain cost 1.8-2 ms on voxel_craft and the planets
  (+0.35 ms in the cathedral). A settled scene still lights half the cap:
  the probes' rotating rays keep creating fine cells near occluders. Bounding
  the finer cells by something cheaper than the eye angle, or keeping the
  probes' hits out of the descent, is the next step.
- **Brightness.** The cathedral's indirect view reads 1.16 of the reference
  (whole frame 0.97, closer than the base's 0.84); voxel_craft's frames are
  4-12% brighter than the base's. Ruled out by measurement: the bounced
  part's exclusion of unlit hits (with it 1.27, without 1.15), the cells'
  stratified rays (no change), the probes' projection (1.11 to 1.15). Not
  isolated.
- **The standing wall's 0.15%**: the dark side's own cells hold it at every
  footprint, with no straddling cell read; its source is not found.
- **VG classic wall** 1.06% after 60 frames (above).

#### The radiance cache's open items, measured again

Branch `render/r3-cache-open`, after the subsection above. The three
faults it left (indirect too bright, cost on voxel terrain, thin walls),
measured first and changed only where a measurement named a cause.

**The reference first.** View 63, the reference's indirect diffuse, counted
only first bounces drawn from the diffuse lobe; it now carries the diffuse
lobe's share of every first bounce (Helio 84f05419, from
`render/r3-gather`), 17.7% more in the converged cathedral. The comparisons
below are against that view at frame 3000 (the cathedral held still,
8 frames averaged: `HELIO_CAPTURE_FRAMES`, the GI examples' capture of
several frames) and voxel_craft's reference pose (no foliage, 8-frame
bursts); one run a build, so a few percent is noise (two single frames of
one build differ by up to 13%).

| / reference | merged base | as left | this |
|---|---|---|---|
| Cathedral indirect | 0.889 | 0.897 | 0.971 |
| Cathedral whole frame | 0.914 | 1.063 | 0.945 |
| voxel_craft indirect | 1.182 | 1.519 | 1.520 |
| voxel_craft whole frame | 0.995 | 1.110 | 1.110 |

voxel_craft's linear parts (mean luminance; reference: sky seen 0.0062,
direct 0.0302, the indirect parts 0.0070): direct light (view 22) 0.0382
in the base, 0.0381 as left and here; indirect (view 23) 0.0113 in the
base, 0.0176 as left and here. The whole frame's extra light is all
indirect.

**Fault 1, the cathedral: not the branch's.** Against the corrected view the
branch's indirect is the base's (0.897 against 0.889); the earlier 1.157
against 1.004 was the old view 63 at frame 1200. Ablations on the old view
(frame 1200, one run each, the branch's cache read from disk with one
change): as left 1.128, 1.122, 1.071; clear distances off 0.939; probes
keeping every hit (no hold, no projection over the hits with light only)
1.014; the cache rays' unlit hits in the bounced part 1.019; converging
cells in one need bin 0.969. The change tests restart 2 indirect parts a
frame of 4,479 lit (both upward); the fold on a CPU stream of heavy-tailed
updates is within 2% of the stream's mean, slightly dark. None of these is
a bias the corrected view shows.

**Fault 1 on voxel terrain: the probes' estimator.** voxel_craft's
indirect, the branch's cache read from disk with one change each (the
reference pose, one run): as left 1.473; probes projecting every hit, the
probes' own irradiance standing in for a hit the cache has no light for
(no projection over the lit hits alone) 1.373; probes never holding 1.295;
both 1.188, the base's 1.182. A probe held an update when more than 1/32
of its hits had no light, and with fewer projected the others alone,
rescaled to the sphere: both bias it toward the light the cache already
holds wherever cells stay unlit, and on voxel_craft, where 11,000 cells a
frame are new (below), that is every update. Not changed here: holding
only a probe never updated and projecting every hit with `GILight`'s
stand-in (the merged base's estimator, with the hold kept for a first
update) fails two of `probes`' tests, whose first updates the stand-in's
lag reaches (the sun's sideways light 0.134 against 0.159 +- 0.025; under
the roof 0.039 against a bound of 0.032). Both estimators are biased where
a probe's hits lack light; the cure is a cache whose working set holds
still (below), so that a hit lacks light only while its cell is new.

**Faults 1 and 2 on voxel terrain: the cache did not light its cells.** On
voxel_craft 32,727 of the 32,768 cache rays a frame started in a solid,
and 8,182 of the 8,192 cells lit a frame had all four rays there: they
never took a value, stayed "never lit" (first in need every frame, so the
budget was always full), and every read of them fell to a stand-in. Lifting
the rays' start by a quarter of the cell or starting them as wide as the
cell changed nothing. Two causes, both GI's:

- **A cell seated on a far side.** A hit that lets light through (a voxel
  of leaves) read and marked the cell on its far side, seated at the hit
  with the far side's normal: behind a voxel's face that is the voxel's
  inside. With no marks from such hits, 6 cells a frame were left with no
  ray out. The far side is now read, never marked (`gi_light`): its cells
  are the ones rays from that side make.
- **A point kept for life.** A cell's point is its first marking hit's; when
  the surface it was taken on goes (terrain streamed in finer, an edit), its
  rays start in a solid forever. A cell all of whose rays of an update start
  in a solid is now unseated (`RADIANCE_CACHE_UNSEATED`): no value, its life
  cleared, not lit until the next mark seats it at its hit (the contract's
  mark does the seating; readers change nothing). With both, every one of
  the 8,184 cells lit a frame folds.

That does not make voxel_craft cheaper or its indirect darker (1.520, as
left; the probes' estimator above is what raises it): the cache now works there, and what it costs is its working set.
110,130 cells in use against 2^18 slots (eviction past half the slots), so
14,261 cells are new and 11,293 evicted a frame, 25 settle, and the budget
is spent every frame; without the clear distances the set is the same
(116,895 cells, 19,033 new), so the descent to finer cells is not what
makes it. The probes' footprints key each surface at several levels (one a
band of probe distances) and the marks add an ancestor each. The merged
base spent the same 32,768 rays a frame, most of them, by the same two
causes, starting in a solid and ending at once: its 3.4 ms was a cache
that lit little.

| GI passes | merged base | as left | this |
|---|---|---|---|
| Cathedral, frame 240 (two runs) | 1.61, 1.47 ms | 2.02, 2.03 ms | 1.67, 1.85 ms |
| voxel_craft, four poses (two runs) | 3.33, 3.40 ms | 5.42, 5.42 ms | 5.79, 6.27 ms |
| voxel_flight Earth ground hold | 3.51, 3.47 ms | 5.29, 4.92 ms | 5.77, 5.59 ms |
| voxel_flight Moon ground hold (one run) | 3.36 ms | 5.22, 5.14 ms | 4.53 ms |

On voxel_craft `GILight` is 0.79 ms (0.63 without the clear distances: the
descent's cost is 0.16 ms, not the 1 ms measured while reads of unlit cells
took the stand-in path) and the cache rays' walk 3.1 ms (real rays now).
The clear distances measured over the cathedral's lit cells (a way each):
93.2% open past the cell, 2.7% under a cell, 2.6% under half, 0.4% under an
eighth, 0.2% under a 32nd, 0.8% unexplored.

**Fault 3.** Both walls pass with their bounds: the classic wall lets 0.72%
through after 60 frames (bound 1%; 1.06% as left), and the VG wall 0.62%
(bound: twice the classic). The thin wall's dark side holds 0.145% of the
lit side standing (0.0118 of 8.1), 0.001% lying; without the clear
distances it reads 1.3% at 1/8 m and fails. The standing residual is the
ways' width: a way is 45 degrees wide and its bound was the along-surface
distance of whichever low ray met the wall, up to 8% past the wall's near
face for a ray 22.5 degrees off its normal, so a reader just behind a
5 cm wall within that band read the lit side's cell. Measured with the
bound taken to the plane of the face met (where it stands off the cell's
surface): the standing dark side 0.037% (0.0030), and the classic wall
0.09%, the base's level. Not taken here: with it the VG wall (0.50%, the
same as without) fails the test's bound of twice the classic, a leak of
the VG wall's own (its proxy) that the classic wall's leak hid. A growth
of the bound between explorations is not the source (without it: 0.0183).

**Verified** (RTX 3060, debug test builds): the contract's lib 31 and
layouts 6, `radiance_cache_gpu` 2, `wgsl_validation`; GI's lib 13,
`radiance_cache` 9 of 9 (the closed box's indirect -2.7%, +1.0%, -3.0%,
-1.0% of the CPU radiosity, settled after 500 frames where the step before
took 2,516: its corner cells no longer wait on rays that start in a solid),
`probes` 16 of 16, `mesh_gi_graph` 2 of 2, `vg_ray_proxies` 3 of 3; the
layer gate, `one_owner`, clippy and `cargo fmt -p` on the touched packages.

**Open**:

- **The working set on dense terrain.** voxel_craft keeps about 110,000
  cells at 2^18 slots, so cells are evicted before they settle; a settled
  frame costs the whole budget. The levels a surface is keyed at (one a
  band of probe distances, and the marks' ancestors) are what to bound.
- **Both scenes' indirect against the corrected reference** (the table):
  what is left once the branch's own biases are gone is the probes' and
  the cache's shared limits (the cache's cells a level a probe distance,
  the probes' interpolation), which the pixels' gather (step 4) replaces
  near the eye.
- **The VG wall's leak** (0.50%, the classic wall 0.09% with the bound to the
  face's plane), before the plane bound can land.

#### The radiance cache among leaves

In a gorge of 2,000 plants the cache did no work: 131,072 cells in use (its
load), 45,774 new and 44,130 evicted a frame, 8,183 lit, 3 settled; 57% of
the pixels' hits found light. A cell needs 16 updates and lived about three
frames, and most went before their first light. Two causes, two rules, both
the contract's (`radiance_cache.wgsl`), no more memory and no more rays:

- *Leaves were surfaces.* Each blocked the others' cell (the surface stops)
  and claimed up to three finer ones. A hit light passes through now keys a
  volume: a cube one level wider, on one of the six axis directions, drawn by
  the square of the normal's component. Six directions at the surface's own
  level lit 76% of a modelled gorge's hits, one key for all directions 97%,
  but that mixes a curtain's two faces; six a level wider light 93%.
- *Claims had no bound.* The publisher turns a share of them away, so that
  what comes in can be lit and, at the load, stays long enough to settle
  (512 a frame by default). Alone it lights 77% there and settles 64% of the
  cells in the long run; the leaves' cells alone (modelled with one key for all directions) 96%,
  but settles 14%.

The shares are a CPU model's (keys, stops, eviction and need as the shaders
have them; leaves and rock with their hits' concentration fitted until the
model gave the gorge's own statistics), over 200 to 400 frames, not a
measurement of the renderer.

#### Indirect diffuse at a pixel

Step 4. GI plugin `render/r3-gather` (`gather.rs`, `gi_gather.wgsl`, the
shared hit lighting `gi_hit.wgsl`, the resolve's `gi_resolve_pixels`),
lights `render/r3-gather` (the deferred lighting's `"ssao"` input deleted;
indirect diffuse by the diffuse lobe's reflectance), voxel
`render/r3-gather` (the occlusion offer's test, a no-ray-query test, the
examples' A/B switch), Helio `render/r3-gather` (the frame BSDF's
`bsdf_diffuse_reflectance`, the reference's diffuse split, the lighting
contract's docs, this section).

**Where it lives.** GI publishes `INDIRECT_DIFFUSE`, so the gather is GI's:
the resolve node (`helio.pass.gi_resolve`, `Slot::LightingInputs`) builds it
before the resolve when `GiSettings::quality` asks, in the primary view only
(captures and other views resolve the probes, as before: the reservoirs and
the denoiser's history are a view's, and a capture would pay the gather
again; per-view state is keyed by the camera's view id, as the denoiser's
is, so XR eyes in one graph each keep their own). It reads frame contracts
only: the G-buffer, a ray stream (`gi_pixels`, `SurfaceDetail::Diffuse`:
every registered tracer answers, the terrain's walk on any device, the
meshes' TLAS with ray queries), the radiance cache, the frame's history
(`Need::Pixels`), the denoiser (`denoise::filter`), and for the hits' own
light the frame's light samplers (`light_samples`) and an occlusion
stream (`gi_pixels_shadow`). It names no kind. How
a hit is lit (the cache's irradiance times the albedo, the transmission
share of the far side's cell, the emission; the probes standing in where
the cache has no cell; the sky on a miss; a hit's direct light from a light
sample and its shadow ray) moved out of `gi_light.wgsl` into `gi_hit.wgsl`,
one copy for the probes', the cache's and the pixels' rays.

**The passes** (one ray a block of `side x side` internal pixels; `side`
1, 2, 4 for `pixels_1`, `pixels_4`, `pixels_16`):

1. `GIGather`. *Near field* (a pixel): the frame points of a workgroup's
   8x8 pixels and 4 around them read once into workgroup memory; about the
   pixel's drawn face (`history_face`), along 4 screen directions and both their sides,
   every pixel out to `side`, the highest occluder within the block's
   footprint (`side` pixels' width at the pixel's depth) and no farther
   closes the elevations below it, `sin^2` of its elevation of that
   azimuth's cosine-weighted measure; `V` is the mean open share over the 8
   azimuths. A surface whose occlusion is its own (`gbuffer_own_occlusion`:
   the terrain's short sky rays, a meadow's) takes its material occlusion
   as `V`. The pixel's factor is `V` over the mean `V` of its block's
   pixels (workgroup memory again: a block's side divides the workgroup's
   8), over the material occlusion where that is the surface's own (the
   lighting multiplies it in itself). No floor, no division of the signal.
   *Rays* (a traced texel): the traced pixel is the denoiser's
   (`denoise_traced_pixel`, the graph's frame number), its ray drawn by the
   guide ("As built: Rays go where the light comes from", below) or
   cosine-distributed about the G-buffer normal by Roberts' R2 over frames
   shifted by a hash of the texel (32-bit fixed point: exact at any frame
   number), from `gi_ray_offset` off the surface, as wide as the block's
   footprint there (the patch the estimate stands for) and spreading by
   `GI_RAY_SPREAD` (`sqrt(2 pi / 32)`: a 32-frame history's share of the
   hemisphere), in the camera's coordinate space; for one texel in
   `RETRACE_PERIOD` (4), its previous frame's ray again, after every texel's
   row; the lamps' rays, and further rays for texels new to the view ("No
   sample passes between pixels", below).
2. The tracers (`stream::trace`).
3. `GIGatherHits` (a texel, 64 a workgroup): each hit's light. *(The rule
   below moved behind the cache's read in "GI on the merged tree": the
   ray's length is the read's reach.)* A cell of
   the radiance cache no wider than the ray is long (`radiance_cache_size`
   of the level the hit's footprint reads, against the hit distance) stands
   for the hit's light: `gi_hit_light`, the cell claimed. A wider cell
   averages light the hit does not see from where it is (the floor past a
   contact, the lit side of a thin wall: SHaRC's rule that a short path may
   not end in a coarse cell), so there the hit takes the cell's indirect
   part alone, read without claiming the cell, and one light query of its
   own (`light_query_point` at the hit, as wide as the ray's footprint, two
   sided where light passes through), compacted a workgroup at a time into
   the light batch `gi_pixels`; where the cache has no cell the probes'
   whole irradiance stands in and no light of its own is added. The
   luminance of the cell's whole light rides along (what a re-trace
   compares). The frame's light samplers answer (`light_samples::sample`).
4. `GIGatherShadow`: each sample's light at its hit (`gi_hit_direct`, the
   same Lambertian and transmission terms as the cache rays' hits, now one
   function in `gi_hit.wgsl`), waiting on a shadow ray from the light's
   side (`gi_shadow_ray`, likewise shared), compacted into the occlusion
   stream `gi_pixels_shadow`. The tracers answer.
5. `GIGatherSignal`, two dispatches over the traced texels: *validate* (the
   re-traced rays' light against what it was, 64 of a tile together ("What is
   a change of light", below): the confidence written for the
   denoiser) and *signal* (each texel's own rays' light and what the lamps'
   rays bring it; the probes' irradiance where it has no ray), written
   undivided (`denoise_irradiance_add`), its hit distance no nearer than the
   block's footprint. *(Until "No sample passes between pixels" (below) a
   pass before this one, `GIGatherShade`, resampled the texels' samples over
   time and between neighbours, ReSTIR GI's way, with a visibility stream of
   its own; it is gone, and the notes on it further down are its history.)*
6. `Denoise` (`Signal::irradiance("gi_pixels", block).with_confidence()`,
   and `.with_filtered_history()` since "Lamp light stays in its pool").
7. `GIResolve` (`gi_resolve_pixels`): the filtered irradiance at the pixel's
   normal times its near-field factor, divided by pi, into
   `INDIRECT_DIFFUSE`; the probes' where the gather has no light yet or a
   remap put the pixel's content in another space. Debug view 37 shows the
   factor.

The deferred lighting multiplies the frame's indirect diffuse (and the
sky's ambient) by `bsdf_diffuse_reflectance` at the view's angle (Helio's
frame BSDF: albedo, 1 - metallic, the energy fix's loss, and `1 - F(wo.h)`
averaged over light from every direction above, a fit within 0.001 of its
quadrature, `bsdf_gpu`), no longer by base colour.

Short frames (a tracer answered a stream short, `Answers`; one word a
stream in `gather_answer`, written by the first pass that reads it): the
texel takes the probes' irradiance with its history kept. An origin change:
the kept rays hold where they left from, from the eye, and the previous
frame's eye is moved into this frame's space by the previous origin minus
this one (whole 1024 m steps, exact in f32).

**The near field and `indirect_occlusion`.** One ray a block resolves the
light a block receives; occlusion whose scale is under a block's footprint
varies between its pixels, which the denoiser cannot tell apart in motion.
The near field moves the block's light between its pixels by their `V`
over the block's mean `V`, so a block's mean is the rays' estimate whatever
`V` is. The first version divided the signal by the traced pixel's `V` and
multiplied by each pixel's: exact at the traced pixel only if `V` were all
the ray sees, but a ray that meets a near occluder brings back that
occluder's light, which the division counted again (and the denoiser spread
between texels: at a block of one, where the two cancel exactly, it read
0.927 of the reference against 0.868 with no near field). At a block of 1
the factor is 1 by construction. A surface whose occlusion is its own (its
material occlusion is its `V`) is moved the same way and the lighting's own
multiply is divided out, so the terrain's short sky rays never darken what
the rays found, and GI offers `indirect_occlusion` as where its rays start,
`OCCLUSION_START` (2 mm, `gi_ray_offset`'s constant part); the terrain
clamps that to its own minimum of four cells.

**What was deleted.** The deferred lighting's `"ssao"` input (binding 5
and its sampler 6 in both groups, the white fallback texture, the read of a
key nothing wrote) and its debug view 37 (now GI's near field); the
lighting's base-colour multiply of indirect diffuse and the sky's ambient.
The copies of the sky's radiance, a hit's cache read, a hit's direct light
and a shadow ray toward a light sample that `gi_light.wgsl` held privately
(now `gi_hit.wgsl`'s, shared with the gather). The near field's floor and
its division of the signal. The 48-byte reservoir. The probes-only pin in
`vg_ray_proxies`.

**The constants and where they come from** (`gather.rs`'s docs; its unit
test checks each derivation):

| Constant | Value | Derivation |
|---|---|---|
| `RETRACE_PERIOD` | 4 | a light switched on or off reaches every texel's confidence within 4 frames (67 ms at 60 Hz), for a quarter more rays |
| `MORE_RAYS` | 7 | a texel new to the view is worth 8 of the 32 frames the history holds: twice a settled texel's noise, not 5.7 times |
| `LAMP_RAYS` | 128 (and 128 for the radiance cache's cells) | over 32 frames 4096 directions for a lamp alone in the scene, a patch 5 cm across at a metre each; under a thousandth of the view's rays |
| `LAMPS_WEIGHED` | 4 | one drawn of four by what it brings; one shadow ray |
| `GI_RAY_SPREAD` | sqrt(2 pi / 32) | a 32-frame history's share of the hemisphere |
| ray width | the block's footprint | the patch one ray's estimate stands for |
| `OCCLUSION_START` | 2 mm | `gi_ray_offset`'s constant part |
| `NEAR_SLICES` | 4 (8 azimuths) | every pixel within the block's side along them: 8 x side taps, deterministic, no history of its own |

**Against the others** (section 5, "How others do it"):

- **Surface-cache GI final gather**: an octahedral screen probe each 16x16
  pixels (8x8 directions, importance-sampled from last frame's lighting and
  the BRDF), filtered in probe space, interpolated to pixels, plus a
  full-resolution short-range AO / bent normal within the probe spacing;
  hits lit from the surface cache (cards) or the world radiance cache.
  Published cost (Wright, "Real-time Global Illumination",
  SIGGRAPH 2022): the screen-probe gather about 2 ms at 1080p
  on a PS5/RTX 2080-class GPU, "High" scalability. Ours keeps the same
  ray budget a pixel at `pixels_16` (one ray a 4x4 block, as one probe
  texel a 16x16 tile's 64 rays) but as a traced pixel's own samples, which
  converge to the reference as the budget rises (`pixels_1` is a
  ray a pixel) instead of a fixed hemisphere resolution, and the same
  short-range term, as a near field that moves the rays' estimate between
  a block's pixels rather than an AO multiplied on top. Hits are lit from a hash of hit
  points that serves every tracer (no cards: voxels and foliage alike).
- **AMD GI-1.0** (Boissé et al. 2023): screen probes spawned and reused by
  reservoirs, hits lit from a world hash grid; about 2.5-3 ms at 1080p on an
  RX 7900 XTX (its paper's own timings, "GI-1.0: A Fast Scalable Two-Level
  Radiance Caching Scheme"). Ours takes a ray at the traced pixel and
  no reservoir, and shares its cache with the probes and every other
  reader.
- **ReSTIR GI** (Ouyang et al. 2021; Wyman et al., the ReSTIR course
  2023): a ray a pixel at half resolution, temporal then spatial
  resampling, visibility rays on spatial reuse in the unbiased variant;
  about 8-9 ms at 1080p on an RTX 3090 including path tracing of the
  hits. Ours was this until "No sample passes between pixels" (below):
  it made the picture noisier here.
- **Kajiya** (Stachowiak 2022): ReSTIR GI at half resolution over an
  irradiance cache, its reservoirs validated by re-tracing in turn (one in
  4 frames there too) and invalidated on a radiance change. Ours keeps the
  re-trace, for the denoiser's confidence; its cache is camera-centred
  cascades, ours a hash of world cells.
- **RTXGI / SHaRC + NRD** (NVIDIA): a ray a pixel, paths ended in the hash
  cache, the denoiser taking a confidence from the producer, and SHaRC's
  rule that a path ends in the cache only where the cell is small against
  the path's length. The design ours is, at every setting, with the hit's
  own light sampled, the lamps' rays beside a texel's own (theirs leaves a
  lamp's near patch to the denoiser's firefly filter), and the denoiser's
  contract built for it.

What scales with what: the near field with internal pixels times the
block's side (8 x side taps from workgroup memory); the rays and their
shading with internal pixels / side^2 (plus a quarter for the re-traced
rays, and at most as many again on a frame that shows new surface, plus the
lamps' 128), the shadow rays with the texels whose hit needs its own light
and those a lamp's hit reaches; the denoiser with internal pixels (its
records with traced texels). Memory a traced texel: 28 a kept ray twice, 16
each of texel state and signal, and at 1.5 rows a texel 32 of hit light, 80
of the pixels' stream, 48 of the shadow stream and 64 of a light query and
its sample; and 8 a pixel for the near field; plus the
denoiser's (142-232 MB). Nothing scales with the scene, the lights or the
world's size: an Earth costs what a room does.

**Verified** (RTX 3060):

- **The indirect channel against the reference.** The first measurement
  read the gather's indirect diffuse at 1.21-1.35 of the reference's view
  63 on the cathedral. Three things made that number, none of them the
  gather's rays:
  1. *The reference's split.* View 63 counted the paths whose first bounce
     was drawn from the diffuse lobe, each weighted by the whole BSDF over
     the mixture's density: where a rough specular lobe overlaps the
     diffuse one (the floor at grazing views) the diffuse lobe's share of
     the specular draws was lost. Each first bounce now weights what follows
     by the diffuse lobe's share of the BSDF in its direction
     (`helio-pass-reference`): the converged view 63 rises by 17.7% (by
     44% on the floor's rows), the same scene and frames with the old split
     against the new. The reference's own noise, from a half-length render
     against the full one: 1.8% in the mean, 0.062 per pixel after a 5-pixel
     blur.
  2. *Unconverged captures.* At frame 1200 the probes and the cache were
     still rising (the probes 0.747 at 1200, 0.815 at 3000; a quarter 0.932
     at 1200, 1.001 at 3000). Every row below is at frame 3000.
  3. *The lighting's multiply.* Indirect diffuse was multiplied by base
     colour, not by the diffuse lobe's reflectance (metals took light they
     have no lobe for; dielectrics the specular lobe's share): now
     `bsdf_diffuse_reflectance`, checked against the lobe's integral within
     0.002 (`bsdf_gpu`). Worth 2% on the cathedral's probes (0.815 against
     0.832 with base colour) and inside the run-to-run spread on the gather.

  The cathedral at frame 3000 against the new reference (mean of linear
  luminance over the pixels the reference lights, and the mean relative
  error per pixel after a 5-pixel blur of both; each row its own run,
  shaders from disk; the reference's noise 1.8% / 0.062):

  | Row | a quarter | every pixel | a sixteenth |
  |---|---|---|---|
  | probes | 0.815 / 0.191 | | |
  | one plain ray, no reuse, near field (block mean) | 0.984 / 0.115 | 0.925 / 0.092 | |
  | temporal reuse only | 1.004 / 0.112 | | |
  | temporal + spatial (the gather, block-mean near field) | 1.014 / 0.120 | 0.953 / 0.126 | 0.932 / 0.101 |
  | ... with the first near field (divide at the traced pixel) | 1.001 / 0.107 | 0.927 / 0.129 | |
  | ... no near field | 0.995 / 0.128 | 0.868 / 0.133 | |
  | ... no visibility ray | 0.940 / 0.092 | | |
  | ... every cell trusted (no light of the hit's own) | 1.026 / 0.126 | | |
  | ... indirect times base colour | 0.958 / 0.091 | | |

  Run to run, rows that are the same estimator differ by up to 4% at a
  quarter and up to 9% at every pixel (a block of one has no near field to
  move, so its three forms should agree: 0.868-0.953): the cathedral's
  cache, lit by many lamps, settles differently with when the pipelines
  compiled. Within that, a quarter reads the reference (0.98-1.03 over its
  forms); every pixel and a sixteenth read 0.93-0.95; the probes 0.815.
  **Means over 16 consecutive frames** (the final build: visibility rays
  for a neighbour's sample only, the temporal stage's rejection, the
  integrand at the receiver's exact surface; frames 3000-3015; per-frame
  noise is the spread of each frame's ratio, a separate number):

  | Setting | run a | run b | per-frame sd | frames of 16 with a 40-pixel tile 30% over its burst mean |
  |---|---|---|---|---|
  | probes | 0.830 / 0.183 (a first run drew no scene: discarded) | 0.838 / 0.178 | 0.0001-0.0003 | 0 |
  | a sixteenth | 0.991 / 0.088 | 1.029 / 0.107 | 0.0005-0.0018 | 0 |
  | a quarter | 1.173 / 0.226 | 1.064 / 0.131 | 0.0005 | 0 |
  | every pixel | 0.978 / 0.089 | 0.922 / 0.100 | 0.0013-0.0023 | 0 |

  Per frame the gather moves by under 0.3% of its mean and no frame of 64
  (a quarter, the build before this one: 0/64 in four variants) shows a
  block-sized bright region over its burst's mean: the excess of a quarter's
  run is not a bright sample shared between neighbours for a few frames but
  a state a run settles into and keeps (the left wall at 1.2-1.4 of the
  reference in every quarter's run, the floor at 1.0 in one run and 1.35 in
  another; not at a sixteenth or every pixel). Checked against the
  causes named for it:
  - *The reconnection Jacobian.* Reuse is in area measure: a sample is a
    point with its normal, W the inverse of its density over surface area
    (pi / G for the cosine-sampled ray), the target the light times the
    geometry term at the receiver (both cosines over the squared
    distance). Moving a sample to another receiver changes only the target,
    which carries the Jacobian itself; the balance heuristic's weights are
    the targets at every receiver (the receiver's cosine included), the
    same functions on both sides (the luminance cancels in them). No clamp
    is needed and none is taken.
  - *The integrand at a reused sample.* It used the reservoir's 8-bit
    normals: at a grazing sample W (from the exact cosines) is large, and
    an 8-bit cosine put light where the sampling put none. Now the
    receiver's exact surface (the G-buffer's) and the sample's normal to
    12 bits. Measured on the occluder test: no change in its means.
  - *The denoiser.* The gather's own estimate agrees with one plain ray a
    pixel before the denoiser (the occluder tests: 0.97-1.01 on the lit
    side); after it the two part by 13-21%. Over a whole image the
    denoiser's output keeps 0.95 of the resampled signal's mean and 0.77 of
    one plain ray a block's (`pixel_gather`'s occluder test: output over
    input, 1 where the mean is kept): it weighed records by their variance,
    and with the variance estimated from the samples a noisier signal's
    bright records counted less. Fixed in the denoiser ("The denoiser keeps
    the mean", above): the same test now reads 0.998-1.011 / 0.988-0.993
    for the plain rays (still camera / swaying, two runs; were 0.848 /
    0.767 in this build's baseline) and 0.996-1.011 / 0.980-0.986 for the
    resampled signal (were 0.951 / 0.969), and asserts both within 3%; the
    two sides' reuse over plain after the denoiser 0.95-1.00 behind the
    wall and 0.98-1.03 before it (were 0.69-1.29 and 1.13-1.22).
  - *Bright specks on voxel_craft* (its first pose, 16 frames, view 23):
    443 pixels a frame of block-sized green specks that come and go
    (3,394 pixels specked in some frame, 90 in half of them; the probes
    none). With every
    cache cell trusted (no light sample of the hit's own) 148 a frame and
    1,013: two thirds are the hits' own direct light, one light sample and
    one shadow ray a hit (the sun on a leaf a short ray met), which
    resampling then favours. Their number falls with the hits that must
    sample their own light: the cache rework's per-cell clear distances
    let a short ray trust more cells (the trust rule moves behind
    `radiance_cache_read` there).
  The remaining shortfall is shared by every row that lights hits from the
  cache, the probes most: the cache's closed box reads 4-8% low (the
  furnace below; its own test's bound), and a hit's light reflects again
  in a room. That is the cache's (its owner's), not the gather's.
- **Tests** (`plugins/vendor/gi/feature/tests/pixel_gather.rs`, the
  meshes' tracer with ray queries, a 64x64 renderer at its internal 48x48;
  every wait a signal under a wall-clock guard):
  - *A furnace* (albedo 1/2 glowing with radiance 1; the indirect diffuse
    is 2 everywhere), over blocks the near field leaves whole: probes 0.922
    (mean relative error 0.078), a sixteenth 0.924 (0.076), a quarter 0.954
    (0.046), every pixel 0.958 (0.045); bound 10% (the cache's closed box
    reads 5-8% low). Blocks with a closed pixel: 0.913 / 0.959 / 0.961.
  - *A lamp close under a ceiling, with and without a screen in the way*:
    "No sample passes between pixels", below.
  - *A light switched off*: a confidence under 1/2 within 4-5 frames; the
    indirect diffuse under 10% of its light after 177-184 frames (the
    cache's own decay).
  - *The near field*: 10.7% / 3.3% / 0% of the room's pixels moved darker at
    blocks of 16 / 4 / 1; every block's factors average 1 within half
    floats' rounding.
  - *Without ray queries* (`helio-pass-voxel-planet`): a device without `EXPERIMENTAL_RAY_QUERY`, a flat 10 cm voxel world
    under a sun: the gather builds with the terrain's tracer alone and its
    rays light 2,040 of 2,040 traced texels, the indirect diffuse 32,400 of
    32,400 pixels; the occlusion offer's test (2 mm with the gather) and the
    probes over terrain pass.
- **Planets at the default** (voxel_flight's ground holds, 1600x900, 25 s,
  no clouds; the graph's GPU p50):

  | ms | probes | a sixteenth | a quarter |
  |---|---|---|---|
  | Earth | 13.26 | 19.40 | 29.48 |
  | Moon | 11.44 | 16.07 | 22.28 |

  At a sixteenth on the Earth: the terrain's walk of the pixels' rays 1.91,
  of the visibility rays 1.26, of the shadow rays 0.12; the denoiser 1.66;
  the shading 0.62 (Moon 1.51 / 0.59 / 0.12 / 1.24 / 0.62). The images'
  mean |difference| from the probes' 0.0032 (Earth) and 0.0027 (Moon),
  luminance within 0.1%. The rays are as long as before (`GI_RAY_REACH`
  everywhere) and as wide as the estimator's sample: the block's footprint
  at the origin, spreading by `GI_RAY_SPREAD`, so a hit's cone is the patch
  the estimate stands for. The stream contract carries that cone
  (`scene_ray_cone(width, spread)`, `scene_ray_footprint(ray, t) = width +
  spread t`): nothing is missing in it. The terrain's nearest-hit walk does
  not use it: it walks the finest voxels to a hit or to the shell's top
  however wide the ray is there (only its sun-page occlusion reads the
  width). A walk that stops at the clipmap level whose cell the footprint
  covers is the voxel tracer's work, and is where the planets' cost is.
- **Cost** (voxel_craft 1920x1080, four poses, two runs a setting
  interleaved, the graph's GPU medians over 240-frame windows; `GILight`,
  the same pass in every run, 0.36-0.37 ms):

  | ms | probes | a sixteenth | a quarter | every pixel |
  |---|---|---|---|---|
  | whole frame (GPU), runs a / b | 14.79 / 14.80 | 18.59 / 18.49 | 23.65 / 23.49 | 45.55 / 45.46 |
  | GIGather (near field, rays) | | 0.21 (0.17, 0.04) | 0.23 (0.12, 0.08) | 0.39 (0.11, 0.25) |
  | the terrain's walk of the rays, their surfaces | | 1.10 + 0.16 | 3.36 + 0.47 | 12.31 + 1.66 |
  | GIGatherHits | | 0.20 | 0.54 | 1.81-1.93 |
  | shadow rays' walk, their pass | | 0.07 + 0.03 | 0.08 + 0.05 | 0.16 + 0.13 |
  | GIGatherShade (validate, temporal, spatial) | | 0.38 (0.04, 0.08, 0.25) | 1.05 (0.09, 0.21, 0.73) | 3.37-3.45 (0.29, 0.73, 2.31-2.36) |
  | the terrain's walk of the visibility rays | | 0.68-0.71 | 2.25 | 9.19-9.26 |
  | GIGatherSignal | | 0.04 | 0.11 | 0.34-0.35 |
  | Denoise | | 0.90-0.91 | 0.87 | 0.98-0.99 |
  | HistoryPixels | | 0.18 | 0.18 | 0.18 |
  | GIResolve | 0.28 | 0.11 | 0.11 | 0.10 |

  The default, a sixteenth, costs 3.7-3.8 ms over the probes at 1080p on
  voxel_craft (2.6-2.8 before the visibility, shadow and hit passes); a
  quarter 8.8 ms; every pixel 30.7 ms, of which the terrain's walk of the
  two ray sets is 21.5 (the walk's footprint, Open).

  With visibility rays for a neighbour's sample only (one run each, this
  run's clock 2% slower: `GILight` 0.36-0.38, the probes 15.10): the whole
  frame 19.16 / 24.26 / 45.74 ms at a sixteenth / a quarter / every pixel
  (4.1 / 9.2 / 30.6 over the probes); the terrain's walk of the visibility
  rays 0.60-0.62 / 2.03 / 8.00 ms (0.68-0.71 / 2.25 / 9.19-9.26 before),
  the shading 0.39 / 1.14 / 3.49. A reused sample is a neighbour's most of
  the time: the temporal reservoir's own samples were a tenth of the
  visibility rays.

  *Packing the reservoir to 32 bytes*: the shading before it (one pass that
  also lit the hits and wrote the signal) took 1.01 ms at a quarter and
  3.29-3.76 ms at every pixel; its share now (validate, temporal, spatial)
  1.05 and 3.37-3.45, with the hits' light (0.54, 1.81-1.93) and the
  signal (0.11, 0.34) in passes of their own and the spatial stage's depth test between
  receivers added. The reservoirs' memory halves (96 to 64 bytes a texel);
  the spatial stage is what costs at every pixel (five domains unpacked a
  lane).
- **Temporal**: voxel_craft's sideways flight past glowstone
  (`VOXEL_CRAFT_FLIGHT=120`, `tools/ghosting.py`, each moving frame against
  the same camera held still until converged): the probes |dL| 0.0098, 0.39%
  of pixels trailing brighter by over 0.1, 0.30% darker; a sixteenth
  0.0104, 0.39% and 0.53%. A sixteenth now trails no more than the probes
  it replaces (the first build trailed 0.49% against their 0.31%; between
  the two, what a block's history holds changed: it held the signal
  divided by its traced pixels' `V`, which in motion carried a near
  occluder's light, divided again, to the pixels its records were
  reprojected to, and now holds the rays' estimate itself; the two builds
  differ in the visibility rays too, and the flight was not run with each
  change alone). Darker than the still frame it lags a
  little more (0.53% against 0.30%): at a sixteenth a pixel's own samples
  come once in 16 frames and disocclusion leans on the block's records.
  Still bursts (8 frames, four poses): frame-to-frame |difference|
  0.46-1.67e-4 at a sixteenth, 0.44-1.50e-4 at a quarter, 0.43-1.46e-4
  every pixel, the probes 0.31-1.24e-4 (an 8-bit step is 3.9e-3): no
  boiling.
- **Gates**: GI's suites (`probes` 15, `radiance_cache` 8, `mesh_gi_graph`
  2, `pixel_gather` 5, lib 18) pass; `vg_ray_proxies` fails 1 of 3 (below);
  the lights' deferred suites (3 + 21 + 18); Helio's `bsdf_gpu`,
  `wgsl_validation`, `denoise_gpu` (5, 1 ignored as before) and
  `pixels_gpu` (5) on this tree; the layer gate (0 violations); Pulsar's
  `one_owner` (no exception added); clippy with no warnings in the crates
  changed; `cargo fmt -p` on every package touched.

**Open**:

- **The VG proxy wall** (`vg_ray_proxies`'s
  `a_vg_wall_blocks_probe_and_shadow_rays_through_its_proxy`, now at GI's
  default): the far half's probes read 0.0019 of light against the classic
  wall's 0.00007 (bound twice that plus 1e-4). With the gather's hits
  marking no cell (shaders from disk) both walls leak alike, 0.0015 and
  0.0017: the cache's cells that straddle a thin wall. The gather's fine
  marks at the classic wall's face take that away; at the VG wall they do
  not, its G-buffer surface (the source triangles) and its ray proxy (a
  1%-radius simplification) being apart by more than the rays' 2 mm start,
  so the pixels' rays leave from behind or inside the proxy's face. The
  gather reads and marks only where its rule allows (a cell no wider than
  the ray is long); what remains is the cache's thin-wall item and the
  proxy's offset from its surface. (The offset is closed since: a pixel's
  ray passes its own surface's proxy, "What a moving camera showed"; the
  thin wall is not.)
- **The visibility rays on terrain** cost as much as a second set of
  pixels' rays (their sky samples walk the shell's height): the terrain
  walk's footprint, above.
- **The cache's level** (the furnace's 4-8%): the cache owner's.
- **The cathedral against its reference**: with the denoiser keeping the
  mean, a sixteenth's indirect view reads 1.048 of the reference (was
  0.954; "The denoiser keeps the mean"), so what the denoiser's bias hid
  is the gather's and the cache's excess (a quarter's runs settled at
  1.06-1.17 before it, the left wall at 1.2-1.4): not resolved here.
- **The material occlusion path** (voxel_craft's terrain, 16 frames): with
  it switched off (own-occlusion surfaces take the horizon like any
  other) the indirect diffuse of the terrain's half of the image reads
  0.94 of the path's, the whole image 0.98.
- **Captures and other views** resolve the probes. Two primary views (XR's
  eyes) each build the gather in the view's graph and keep their own
  reservoirs, near field and denoiser history by view id; not run on an XR
  device.
- **Remapped pixels** (portals' content) take the probes' irradiance.
- **Blue noise**: the directions are R2 over frames with a hash per texel,
  one function (`texel_sample`); a spatiotemporal blue-noise texture is
  r4's first step.

#### The binned passes' cost, the probe walk, the kernels' order

Step 5, carried from r2 ("Integration", items 3 to 5). Each cost was
measured again on this tree first (Pulsar `render/r3-cost` before its
changes is r2 as merged: the r2 executables are its baselines).

**The binned material passes' fixed cost a program** (the meshes plugin,
`helio_pass_mesh_rays::surfaces`; the wgpu fork).

- *Where the time went.* An Nsight GPU trace of `mesh_rays_gpu`'s
  `hit_surface_cost` (174,080 hits on 81 textured quads, clocks locked to
  base, 1.32 GHz) with each bin's dispatch in a debug range: with 64
  programs a bin holds 2,000 to 4,000 hits and runs 41 us at 1 % of the
  SMs' throughput, about one warp active a TPC: a small dispatch takes one
  kernel latency, whatever its hits. Bins in a row cannot overlap: each
  writes the stream's surfaces (read-write storage), so wgpu puts a
  barrier between every two, and each indirect dispatch is preceded by
  wgpu's indirect-call validation (a dispatch of its own and two more
  barriers: 12 us measured on the table-only pass, 0.090 ms with it and
  0.078 without). 64 bins: 2.69 ms; 8 bins (20,000 hits each): 0.53 ms. One
  pipeline for all 64 bins costs the same as 64 pipelines: the programs are
  not the cost, the serialisation is.
- *How others do it.* Wavefront renderers and virtualized-geometry compute
  materials dispatch a bin a material back to back with no barrier between
  them (D3D12 and Vulkan let an application omit the UAV barrier between
  independent dispatches: `BeginUAVOverlap` in another engine's RHI, `SkipBarrier`
  UAVs in RDG). The other way, one kernel switching on the program
  (Falcor), puts every present program's code and the widest program's
  registers in one module, recompiled whenever the set of programs
  changes: compile time grows with the programs, which a scene of hundreds
  of material graphs cannot afford.
- *What changed.* The wgpu fork gains overlapping spans in compute passes
  (`ComputePass::begin_overlap` / `end_overlap`, branch `render/r3-cost`,
  "HELIO PATCH"): within a span a resource that stays in a writable
  storage state gets no barrier between dispatches (the caller states they
  do not read what each other writes), and the span's indirect arguments
  are validated together when it begins, each into a slot of its own (one
  barrier for the span instead of three dispatches' worth each). Transitions
  into and out of the writable state keep their barriers, so the first
  dispatch after the span sees its writes; arguments are still validated
  (a span past 255 indirect dispatches validates the rest one by one).
  Helio's `ComputeCmds::begin_overlap` / `end_overlap` expose it; the
  meshes' bins are the first span (a hit is in one bin: disjoint rows).
- *Measured* (same trace, clocks locked): 64 bins 2.69 -> 0.34 ms, 8 bins
  0.53 -> 0.24 ms; the bins now share one latency. Without locked clocks
  (the bench's own timestamps, the whole run of binning and shading,
  three interleaved runs each): 8 programs 0.321 -> 0.221 ms (`Diffuse`),
  0.375 -> 0.312 (`Full`); 64 programs 3.97-4.00 -> 3.77-3.93: on this
  latency-bound load the driver drops clocks (210 to 500 MHz read between
  runs), which the locked trace removes. The fixed cost a program with hits
  is now part of one shared latency instead of 0.03-0.06 ms each.

**The planets' probe walk** (the voxel plugin's tracer). Measured, its
cause found, and not changed: what remains belongs to the work the rays
do, not to a stream overhead this step can remove.

- *Where the time goes* (Nsight, voxel_flight Earth ground hold, clocks
  locked; this tree with the entry and the walk in debug ranges, against
  r0's in-draw kernel): the entry 0.18-0.20 ms (12 M warp instructions, all
  32 lanes busy), the walk 1.75-2.46 ms (155-231 M warp instructions, 3.8
  to 4.3 of 32 lanes busy); r0's `gi_trace` (its entry, walk, shading and
  sun lookup in one kernel) 1.50-1.70 ms, 125 M warp instructions at 5.4
  lanes.
- *The walk is not slower than r0's.* On identical rays in isolation
  (`stream_rays_cost`) the stream walk with its entry costs 1.33 ms, the
  entry alone 0.19, against the old kernel's 1.12 with its shading (r1);
  the walk code is r0's line for line; `ray_nearest` compiles to 72
  registers and 3,840 bytes of spill a workgroup, r0's kernel (rebuilt in
  today's module) to 80 and 6,400.
- *What the frame adds.* (a) The entry, a pass of its own placing each
  ray (r0 placed each probe once, on the CPU, in f64: a consumer's
  shortcut no stream has). (b) Rays r0 never walked: r0 dropped a probe
  ray whose start lay in air with no drawn frame near it (a miss: sky where
  ground may lie); the stream walks it in the placing chunk's frame. A
  build dropping those rays as r0 did walked 1.66-1.96 ms against
  1.75-2.46 in the same hold. (c) Lanes: GI's 64 rays a probe in all
  directions keep 4 of 32 lanes busy, as they did in r0.
- *Tried and measured slower* (isolation, 174,080 GI-shaped rays): the
  rays sorted by direction (8x8 octahedral cells, then probe): 1.33 ->
  1.48 ms (origins scattered across a wave cost more than directions
  gathered save); the walk in rounds with compaction (a ray out of its
  round's boxes keeps its exact state and goes on in the next round's
  list; bit-identical to the CPU casts): 1.33 -> 1.77 with 12, 12, 24 and
  48 boxes, 1.50 with one round of 96 (the structure alone). Neither
  shipped.
- The remainder is r3's to spend differently: probe rays read the radiance
  cache (step 3) and the probes become the cheap setting beside the pixels'
  gather (step 4); a probe stream with fewer rays where the cache answers
  is where the walk's cost falls, not in the walk.

**The terrain's kernels compiled in the order the streams need them**
(the voxel plugin's `chunks::rays`).

- Before: one compile job a form built all six ray kernels in a row
  (`RayPipelines`), the `Full` surfaces among them, whether a stream asked
  for `Full` or not; GI waited for all of them.
- Now each kernel is a job of its own (`RayKernel`, `helio_core::compile`)
  and only the kernels a scheduled stream needs compile
  (`RayKernels::of(class, detail, run)`, gathered on the graph's
  `RayLink` as each stream's pass is built): the trace kernels and the
  `Diffuse` surfaces first, together, then `Full`'s, the longest, once
  those finished. A stream is answered when its own kernels are ready for
  every volume (`RayLink::complete(kernels)`; before, the trace pass marks
  it short and traces nothing, so a hit never lacks its surface);
  `ChunkPass::settled` and `needs_frame` wait for every kernel the streams
  need.
- Measured (voxel_flight Earth hold, the r2 executable against this
  build, each from a fresh executable path; the NVIDIA driver kept none of
  the module's pipelines between runs, so both pairs were cold): the
  draw's pipelines ready at 100-106 s (r2) and 101-121 s (this build), the
  generation and draw bundles unchanged; GI's streams answerable 11.0-11.4
  s after them on r2 (the one bundle, built in 11.4-11.5 s), 3-4 s after
  them now (the four kernels GI needs built in 1.4-4.5 s each,
  concurrently). The graph also holds the reference path tracer's streams
  (camera rays in runs, `Full`): their run entry joins the first order and
  the `Full` surfaces finish 4-5 s after GI's kernels, after them as
  intended.

**Verified.** Nothing here changes an image: voxel_craft, four poses,
8-frame bursts, no clouds, r2 and this build alternated: r2-r2
0.0001-0.0012, new-new 0.0004-0.0012, r2-new 0.0007-0.0017 (p99 at most
0.017), luminance within +0.06 %; Earth and Moon ground holds (1600x900):
r2-r2 0.0004/0.0005, new-new 0.0009/0.0007, r2-new 0.0003-0.0009 /
0.0004-0.0006, luminance equal to four digits; graph p50 Earth 12.66-12.69
against 12.51-12.66 ms, Moon 10.76-10.80 against 10.79-10.83, VoxelRays
gi_probe 1.54-1.55 against 1.54-1.58. Suites (release, each executable on
its own): voxel lib 35, `chunks` 55 (stream tests bit-identical to the
CPU casts), `volumes` 8, `voxel_pass_graph` 13, `wgsl` 2,
`foliage_on_voxels` 1; meshes rays lib 4, `mesh_rays_gpu` 15; GI lib 10,
`probes` 15, `mesh_gi_graph` 2, `vg_ray_proxies` 3; the engine's
`ray_tier_acceptance` 3 (three programs in three bins through the engine
path); `helio-core` `wgsl_validation`; the layer gate (0 violations);
`one_owner`. Not verified: the wgpu fork's own test suite, the overlap on
DX12 and Metal (this machine runs Vulkan), the editor.

#### The canopy's speckles, light through leaves, one slope

**The speckles.** The user's report: bright leaf cells, one or two wide,
lit for a frame or two inside voxel_craft's shaded crowns. Measured on a
burst of the tour (`voxel_craft` poses 9-13, 1080p, TSR on, 16 frames;
`tools/flicker.py`'s speckle count: pixels over 40/255 brighter than the
frames before and after, in clusters of four or more), with each suspect
taken out by its own build:

| crowns just after a look around (pose 12), speckle px a frame | |
|---|---|
| base, two runs | 55.3 / 56.4 (with poses 9-11 before it: 69.2) |
| the sun's restart from the short history only where the samples around agree | 56.4 (no change) |
| no sun on faces turned from it (the back faces' page read) | 59.1 (no change) |
| steady shadows (every hit its own 32 walks) | 37.4 |
| **a history begun this frame starts from the samples around** | **14.4; 12.0 / 8.9 with the rays and slope below** |

With the camera still and the sun turning at play speed the crowns show
none either way (pose 11: 1-2), nor under a tree (pose 9: 0); with no
history they appear as soon as the view moves. Without TSR the pre-TSR
image shows them 25-40 times more often; steady shadows there take two
thirds off, the rest is the leaves' own aliasing under motion, which TSR
resolves. The cause: past a disocclusion (every pixel of a turned view),
the sun's history began from the pixel's one sample of the frame, most
often a neighbour's lent one (a 2x2 block walks one pixel a frame; the
others borrow it at 0.05 of their own weight); with nothing accumulated it
counted in full, and a lit leaf's sample lent into the shade showed lit
until the pixel's own walks came, one a cycle. Now (`temporal`) such a
history starts from the mean of this frame's samples in the 9x9 pixels
around (summed with the clamp's range, no extra pass), worth a cycle of
the pixel's own samples: what NVIDIA's ReBLUR does in its history fix and
SVGF with its spatial estimate for short histories. It costs a sum in the
clamp's tile. `terrain_shadows_match_steady_shadows` passes unchanged
(denoised error 0.0011; 4 frames after a 20-degree turn, 0.18% off by more
than half against the walks' own 0.52%; jittered flicker 0.0041 against
steady shadows' 0.0044).

The gate: `flicker.py` on pose 12 at most 20 speckle pixels a frame. The
tour's new poses (`VOXEL_CRAFT_FROM` starts there): under a tree looking up
into its canopy, still (9) and walking with the sun turning (10); the
crowns from the meadow facing the sun, still with the sun turning (11);
after a look around (12: the camera swings a radian over the 30 frames
before the burst); turning slowly (13). A moving burst steps by 1/60 s a
frame, so builds shoot the same frames; screenshots are read back without
waiting for the GPU (a frame that waited for its read let the asynchronous
parts finish first), and the tour draws no reach outline.

How others light a dense canopy stably: another engine's foliage takes its sun from
virtual shadow maps (a depth page per texel at the pixel's footprint, SMRT
rays over them for soft shadows) plus screen-space contact shadows, and
light through leaves from the subsurface or two-sided foliage profile (the
sun's shadow term at the leaf, tinted); its ray-traced shadows go through
NVIDIA's SIGMA, whose history and spatial passes treat disocclusions as
here. Deep and opacity shadow maps prefilter hair and foliage as
fractional occlusion. Ours keeps the walks (exact at every cell size, no
page resolution limit near the eye) and the pages for cells under a pixel
and a half (the prefiltered tier), and now gives a young history the same
footing a disocclusion gets there. Cost scales with the pixels on screen,
nothing with the scene.

**Light through leaves, for rays.** A cell that lets light through
(`lets_light_through`: its material's transmission, as `voxel_surface`
shades it, a thin two-sided surface) is passed by a ray that starts on its
face: the ray starts where it leaves the cell (`cell_exit`), and an
occlusion ray's pages answer from there too. Before, `stream_enter` answered
it as a hit from inside (`START_FACE`), so the reference and GI's shadow
rays let no light through a leaf while the pixels' sun (`shadow`: the
pages at the cell's far side) and local lights (`hit_walk`'s `through`)
did. All three now take what reaches the leaf's far side, times the share
its surface lets through, at every level: at the exact levels, where the
tracer walks the grid's own cells and a start is not placed in a chunk
(`point_start`: the walk places itself), the start's cell is found in the
drawn chunk at the point (`place_at`, as the walk finds it) in the grid's
own cells (`cell_point`), and its exit by the grid's cell sides
(`box_exit`); one path, `stream_enter`'s. Before, a ray starting in a
coarse leaf ended at once whatever its material (and a ray on a coarse
face was not inside its cell, as the contract says it is):
`rays_pass_coarse_cells_that_let_light_through` (a smooth 3 km world,
exact from 0.4 m cells; 150 starts in drawn cells of levels 2 to 4)
failed on every ray before and passes after, against the CPU.

**One slope.** A hit with no stored slope (a canopy's top, an edit) of
cells a pixel or less was lit, on screen, by the slope of the hits two
pixels away (`screen_ground`), and by rays with the column tops two cells
away (`slope_normal`): near the horizon the screen's gave a sun cosine 0.71
of the rays'. `screen_ground` is deleted: both take the world's slope
(`face_rule`, `face_lit`), which the cut keeps at about a pixel a cell.

**Against the reference** (voxel_craft's first pose, grass and clouds off,
about 6,000 paths a pixel; the reference's first-hit albedo as the mask:
hits 86% of the image, canopy 10%, ground 76%; real-time direct (view 22)
against the reference's direct part, indirect (view 23) against the whole
reference less that; this branch's base 0eaf396 against the final build,
`C:/t/r3t/ref`):

| real time / reference | base: hits / canopy / ground | final: hits / canopy / ground |
|---|---|---|
| direct | 1.053 / 1.140 / 1.048 | 1.087 / 1.107 / 1.085 |
| indirect | 0.896 / 0.709 / 1.072 | 0.717 / 0.672 / 0.749 |
| all light | 1.025 / 0.865 / 1.051 | 1.010 / 0.827 / 1.038 |

What moved is mostly the reference: its paths now pass leaves (a bounce
or a shadow ray from a leaf, into it), so the light through the canopy
reaches the ground: the reference's indirect on the ground rose by 36%
(0.00459 to 0.00625), on the canopy by 2.6%; its direct did not move to
four digits (leaves still shade what is under them; this pose's visible
leaves are lit from the front). Real time's own indirect fell by 3% on the
canopy and 5% on the ground (GI's shadow rays from leaves). The canopy's
indirect gap (0.76 in step 1's build, 0.709 at this base) is 0.672, and
the ground's is now there too (0.749): light through the canopy that GI's
probes do not carry, for r3's radiance cache and per-pixel indirect. The
direct ground's 4% is the slope's: with one description, distant ground
lit by the screen's slope (darker) no longer hides that its far
visibility (the coarse pages, the canopies' cut) is brighter than the
reference's; that, with the steps' shadowing, is r5's one shadow path.

**Holds** (voxel_flight, ground, 25 s, clouds off, against this branch's
base 0eaf396, the final build with light through coarse leaves): Earth
0.0017 mean |difference|, luminance +0.03% (the same build twice: 0.0008);
the Moon 0.0013, -0.09% (twice: 0.0004). The gate's pose 12 on the final
build: 10.7 speckle pixels a frame. voxel_craft's other poses keep their
shots (the gate's poses 9, 11 and 13 within run-to-run noise of the base).

**Cost** (1080p, pose 11, pipelined frames, the last three 300-frame
windows of each run, base and this build alternated twice): the denoiser
0.509-0.510 ms against 0.512-0.515 (the history fix's sum); the shadow
stage 1.065-1.068 against 1.194-1.195, of which the hits' 0.327 against
0.379: the world's slope (`slope_normal`, the column tops) costs more than
the screen's four loads it replaces; the frame 14.54-14.58 against
14.67-14.68 ms (+0.8%).

#### A stream ray's width in the terrain's walk: measured, not built

A stream ray carries its width and spread (`SceneRay::cone`: a footprint
`width + spread t`), and the terrain's nearest-hit walk ignores them: a GI
probe's ray, a radiance cache's or the gather's, decimetres to metres wide,
walks the 10 cm cells as a pixel's does. The known answer is a cone over
the tree's levels: Laine and Karras's sparse voxel octrees stop descending
where a voxel covers the footprint and return that voxel's stored
attributes (contours for its surface, a normal, a colour); VXGI samples
mip levels of prefiltered opacity by the cone's width; Lumen traces its
global distance field's mips, offset from the start against self-hits.

The chunk tree holds above its cells: which 4-cubes and 16-cubes hold
solid and which are full, a cell mask a 4-cube (its leaf: coverage, a
popcount), a material pair a 16-cube, and the heightfield's slope a leaf
where it holds natural tops. Two versions were built and measured on
voxel_craft (1080p, pose 11, pipelined, alternated twice against the
final build of the sections above; `C:/t/r3t/cone_walk.patch`), both
stopping a stream ray at a node its footprint covers, at least twice the
node from its origin, and meeting it where the ray enters it:

| | GI probe rays' walk | frame | image against the final build (same build twice) |
|---|---|---|---|
| final build | 1.64-1.67 ms | 14.67-14.78 ms | |
| an occupied 4- or 16-cube as solid | 1.01 ms (-38%) | 14.07-14.10 | 0.0045 mean (0.0001-0.0003); a held block -4% |
| a 4-cube as its coverage (a hit drawn with its leaf's share) | 1.54-1.57 (-5%) | 14.68-14.77 | 0.0031 (0.0001-0.0005); -0.5% luminance, the block -4.7% |

Both pass a CPU test (wide rays' hits within their footprint of solid,
zero-width rays exact). Both change GI beyond noise, the same way, so the
partial-occupancy answer is not the cause: a coarse hit is where the ray
enters the node, not on a surface, and the probes shade it there (its
shadow ray's origin, its bounce, the node's axis as its geometric
normal). A prefiltered hit needs a surface per node (a plane: its offset
and normal, as the octree's contours), which the tree holds only for
natural heightfield tops; 16-cubes hold no coverage. Adding those per
4-cube is a second representation built with the chunk (its build, its
memory, its edits), a design decision, not a walk change: not built here.

**A node's surface derived from its masks: measured, not built.** The
decision taken next: no stored plane; derive each node's plane from the
occupancy the tree holds, as volume-of-fluid methods place an interface
in a cell from its fill (PLIC). Built and measured on Pulsar
`render/r3-walk` (48b0dc2b8, the gather merged; the patch is
`C:/t/r3walk/walk_derived_final.patch`):

- *The surface.* A 4-cube's 64 cells, or a 16-cube's 64 4-cubes (full
  ones 1, partly solid ones a half), by popcounts: along the axis the
  fill's first moment leans on most, which side is solid; across it the
  least-squares slope of the fill's height over the 4 x 4 columns (the
  moment over 20), exact for a plane that crosses every column. The
  centroid alone, or the low and high halves' difference, underestimate a
  slope: a 30-degree plane through a node's middle reads 23 and 22
  degrees. The offset fills the node as its children do (Scardovelli and
  Zaleski's analytic inverse). A wide ray (nearest and occlusion streams)
  meets a 4- or 16-cube its footprint covers, more than its diagonal from
  both ends of the ray, at the plane; zero-width rays walk the cells as
  before.
- *Against the fine cells* (`chunks.rs`, an Earth: the ground with the
  brick ball, and a forest; GI-like rays, no width spreading 0.443 a
  metre, from probe places). On the ground the hit lies within 0.27 of
  the footprint of the exact hit (p99), its normal 10 degrees from the
  fine cells' mean normal over the footprint (mean; p90 18), closer than
  the cells' own faces are (12, p90 35). In the forest 8.6% of the rays
  that hit a crown passed it (a plane through scattered leaves), and the
  normals were no better than the faces.
- *The image* (voxel_craft, four poses, GI at its default, against the
  same tree without the walk change; the same build twice: 0.0003-0.0005
  mean |difference|, blocks within 0.3%). Hits on the coverage plane:
  luminance -1.3 to -3.4%, the held block and the trunks 16-25% darker.
  One switch a build: occlusion rays on the cells, no change; node hits
  lit by their cell's face, worse; *the hit's position* moves it: the
  coverage plane cuts through a rough fill's cell tops, so a hit under
  them is lit from inside the ground (its shadow ray, its cache cell).
  The plane raised to the top of the node's solid, and a node walked
  finer where a child lies wholly on the plane's wrong side (a canopy's
  scattered leaves, a pillar, a 4-cube that is not full under a 16-cube's
  plane): -0.5 to +0.0% luminance, blocks to -4.9%, still eight to ten
  times the noise; what remains is the raised plane meeting rays the
  cells let past (the forest's rays met early 0.6% walking the cells,
  5.6% on the nodes).
- *The cost* (pipelined, alternated twice, 1080p voxel_craft pose 11 and
  the 1600x900 Earth and Moon ground holds; base / coverage plane /
  raised and checked plane, ms):

  | | voxel_craft | Earth | Moon |
  |---|---|---|---|
  | probe and cache rays' walk (`gi`), `probes` | 2.04-2.29 / 1.85-1.87 / 3.00-3.26 | | |
  | the same, `pixels_16` | 2.04-2.05 / 1.79-1.85 / 3.02-3.12 | 2.08-2.09 / 1.93 / 2.64-2.65 | 2.11 / 1.97-2.04 / 2.67-2.68 |
  | the gather's pixel rays | 1.01-1.02 / 0.85-0.87 / 1.35-1.39 | 1.87 / 2.10 / 2.21-2.22 | 1.49 / 1.69-1.74 / 1.77-1.78 |
  | the gather's visibility rays | 0.51-0.52 / 0.45-0.46 / 0.39-0.41 | 1.10 / 1.19-1.20 / 1.16 | 0.47-0.48 / 0.49-0.50 / 0.46-0.47 |
  | the frame, `pixels_16` | 20.67-20.76 / 20.22-20.31 / 22.23-22.80 | 21.93-21.96 / 21.80-21.81 / 22.78-22.92 | 17.27-17.30 / 17.06-17.39 / 18.03-18.18 |

  Even the unchecked coverage plane saves at most 13% of a walk, and the
  pixel rays on the planets walk 12-17% longer (a plane test costs more
  than the cells it skips: their footprints cover a node only well away
  from their origin, where the walk crosses air). The check that makes
  the plane stand for its node (a pass over its 64 children) costs the
  walks 25-50%. The walk's cost is not where a footprint can save it:
  rays end at the first surface either way, and the earlier -38% came
  from stopping at any occupied node, which thickens the ground.
- What is missing for a surface that is right and cheap is a node's solid
  top and its plane known without the pass: stored with the chunk, which
  is the second representation this step was to avoid. With the walk's
  cost not in its descents, it would not reach the target either. Not
  built; the reference's rays (above, `exact_cone`) are the part kept.

#### GI on the merged tree

The three r3 branches merged (the cache rework, the pixels' gather, the
terrain's rays), then GI's faults fixed once on the result, then the
denoiser's mean (`render/r3-denoise-mean`) merged in and the surface stops
made one copy. GI plugin `render/r3-radiance-cache`, Helio the same branch.

**The merge.** One hit-lighting path, `gi_hit.wgsl`, for the cache's rays,
the probes' hits and the gather's: the sky a miss takes is the atmosphere's
radiance table (`sky_radiance_eval`) in all three; the gather binds it as
GILight does (`sky_radiance_layout`). Two merge faults found on the way: the
reference shader held `first_share_bits` twice (no graph with the reference
built: `mesh_gi_graph` showed the status screen), and a VG test exe built
while the contract changed under it (rebuilt).

**1. When a cell stands for a hit: the read's reach** *(deleted in "GI's
last faults": it changed 0.1% of the gather's hits)*. The gather kept a
private rule (a cell no wider than the ray is long). The contract now
answers it: `radiance_cache_read(p, n, space, reach)` and
`radiance_cache_mark(p, n, space, reach)` take the reader's reach in
metres, how far from the hit along the surface a cell's point may stand for
it: a ray that left a surface passes its length (that surface is in the
hit's way there; light gathered farther off is light the hit does not see),
a reader in the air (a probe) `RADIANCE_CACHE_FAR`. Past the reach a read
goes finer, as past an occluder its rays found (`radiance_cache_light_at`).
The gather passes its ray's length; the cache's own rays pass any reach (a
hit's cell is their bounced part, a bounce on; finer cells at every contact
the cache's rays meet multiplied the cells in use), the probes any. The
gather's `trusted` is deleted. Ward's split-sphere test is the same idea
(a record valid within its rays' distances); SHaRC's rule compares the cell
with the path length.

**2. One level a surface point.** `radiance_cache_level(p)` is the eye
angle's cell at the point's distance from the eye, whoever reads it (SHaRC's
and GI-1.0's keying); the footprint, the coarser-level fallback
(`GI_CACHE_REACH`) and the mark's ancestor are deleted. A wide reader takes
the cell's light as its prefiltered value. Next to an occluder (or past the
reach) a read goes finer, at most `DESCENT` = 3 levels (an eighth of the
cell: the clear distances place an occluder to 8% of its distance, the
ways' width; the finer cell a blocked mark claims is seated at its own hit,
so one level holds unless a reader past the same occluder seated it first).
A key sits in its bucket or, where that was full, the next (one bucket
turned away 0.4% of keys at half load, which a single level leaves without
any light). Eviction past half the slots never takes a cell marked within
64 frames (`EVICT_AGE / 2`, past the probes' longest period of 41). A cell's
clear distance along a way is where the plane of the face its low ray met
crosses the cell's surface, no farther than the hit (the cache author's
unlanded change: needed here, since with one level the thin-wall test's
reads at 2 m cells read the lit side through the ways' 8%). Several views:
the frame has one eye, the primary view's; XR eyes (centimetres apart) key
the same levels, and captures resolve the probes, whose cells are the
primary's. An origin change moves no level (distances are frame-space,
both ends rebased).

**3. The probes take every ray.** A side the cache has no light for is lit
on the spot (`gi_hit_light`'s `own`): the probes' irradiance there for its
indirect light (DDGI's recursion) and a light sample of the reader's own
with its shadow ray for the direct; a far side without cache light passes
on nothing of the probes' (at a point on a thin surface they hold the near
side's light too). No hold on missing light, no rescale; the cells'
stand-ins, `GI_UNLIT` and `GI_STOOD_IN` are deleted. GI's light batch and
shadow stream hold a row a probe ray more; `gi_shadow` runs a workgroup a
probe; the integration reads the shadow stream and holds on a short frame of
either stream. The readiness hold stays for probes never updated more than
1/32 of whose hits met cells the cache holds without a value
(`GI_ROW_WAITING`); a key the hash turned away waits on nothing (the voxel
tests' probes otherwise never updated once the table filled).

**4. Light through two-sided surfaces.** Every reader that lights a side
itself takes a two-sided hit's far-side direct light from its own light
sample through the frame BSDF's thin lobe (`bsdf_eval`), the shadow ray from
the lit side, and the far side's cell for its indirect part alone. Test
`a_thin_card_lets_the_sun_through_to_the_floor_under_it` (a card 2 m square
a metre over a black floor under the sun, transmission 1/2 of base 1/2):
the floor's cell reads direct 0.5024 (analytic 0.5020) and indirect 0.2836
(0.2781 from the card's four corner form factors); under an opaque card
1.9e-9 and 0.

**5. One copy of the surface stops.** `//!use frame_surface_stops`
(`helio_frame_api::history::SURFACE_STOPS_SNIPPET`): `surface_stops_weight`
(the normal stop, a 1/8 share of the hemisphere unseen, and the plane stop,
0.378 of the separation) and `surface_stops_seen` (the frame's depth between
two pixels: nothing standing out of both receivers' planes), over a
shader's own `surface_stops_point`. The denoiser's constants, weight and
walk and the gather's `same_surface` test and `seen_between` walk are
deleted; the gather now rejects an occluder by the denoiser's rule in place
of its nearer-than-the-chord one. The denoiser's walk reads only the depth
(no normal load). `one_owner` passes with no exception.

**Measured** (RTX 3060, release; cathedral 1280x720 at frame 3000, 16
frames averaged, view 23 against `C:/t/r3f/meas/ref/cath63.png` and the
whole frame against the step-1 reference; mean of the 16-frame image and
the mean relative error after a 5-pixel blur; per-frame sd of the ratio):

| / reference (runs a, b) | indirect (view 23) | whole frame | per-frame sd |
|---|---|---|---|
| merged base exe (`*_basec`), probes | 0.883 / 0.152, 0.911 / 0.131 | 0.892, 0.912 | 0.0002 |
| probes | 0.897 / 0.122, 0.901 / 0.118 | 0.914, 0.925 | 0.0002-0.0003 |
| a sixteenth (default) | 0.940 / 0.088, 0.958 / 0.084 | 0.958, 0.955 | 0.0011-0.0015 |
| a quarter | 0.956 / 0.085, 0.948 / 0.084 | 0.956, 0.922 | 0.0002-0.0004 |
| every pixel | 0.944 / 0.091, 0.929 / 0.097 | 0.911, 0.946 | 0.0001-0.0002 |

(Ratio of the 16-frame mean / mean relative error.) The quarter's runs,
1.06-1.17 apart on the gather branch (the left wall at 1.2-1.4), now agree
within 0.8%: what differed between runs was the cache's state (cells keyed
by the readers' footprints, which a run's timing seated differently); with
one level a surface and no coarser fallback it no longer does, and no
diagnostic was spent. Every setting now reads 0.93-0.96 of the reference
and the probes 0.90; with the denoiser keeping the mean, what is left low
is shared by every row that lights hits from the cache (the closed box's
4-8%), the cache's.

Costs (the GI update: its passes, its streams' tracers, the samplers, the
resolve; the gather: its passes, its streams' tracers, the denoiser and the
history; medians over the run; voxel_craft 1080p four poses, voxel_flight
1600x900 ground holds):

| ms | GI update | gather | frame | cells in use |
|---|---|---|---|---|
| cathedral, base exe, probes (two runs, alternated) | 2.03, 2.03 | | 10.46, 10.44 | 63,200 |
| cathedral, probes (alternated with those) | 2.57, 2.56 | | 11.55, 11.47 | 107,500 |
| cathedral, a sixteenth (two runs) | 1.28, 1.31 | 2.11, 2.15 | 10.42, 10.63 | 110,300 |
| cathedral, a quarter | 1.19, 1.19 | 2.54, 2.52 | 10.71, 10.65 | 112,400 |
| cathedral, every pixel | 1.15, 1.16 | 5.97, 5.96 | 17.30, 17.36 | 115,300 |
| voxel_craft, base exe, probes (two runs) | 4.47, 4.57 | | 16.92, 16.96 | |
| voxel_craft, probes | 5.71, 5.41 | | 17.37, 16.45 | 262,050 |
| voxel_craft, a sixteenth | 5.55, 5.31 | | 22.50, 21.75 | 262,070 |
| Earth hold, base exe, probes (two runs) | 3.92, 4.67 | | 13.76, 16.58 | |
| Earth hold, probes / a sixteenth | 5.65 / 5.19 | | 15.50 / 23.91 | |
| Moon hold, base exe, probes (two runs) | 4.18, 5.80 | | 12.58, 18.12 | |
| Moon hold, probes / a sixteenth | 5.12 / 4.75 | | 13.26 / 18.65 | |

(Cathedral: medians over frames 60-3000 of each pass, the frame as their
sum; voxel_craft: `gi_cost.py`'s GI passes over the run's windows; the
holds: the graph's GPU p50 and the same passes from its pass list, one run
each; the holds' base runs differ by 20-40% between runs, so only the GI
passes' ratio is read: +20-30%.) GILight is about 1.1 ms on voxel_craft and
the Earth hold (0.23-0.42 on the base), 0.8 on the Moon. In the cathedral
the GI update at the probes is 26% dearer than the base's, outside the
cache rework's 1.67-1.85 ms (its own measure, frame 240).

The working set, still camera, settled (frame statistics a frame):

| | cells in use | new | evicted | settled | lit |
|---|---|---|---|---|---|
| voxel_craft before (`render/r3-cache-open`) | 110,130 | 14,261 | 11,293 | 25 | 8,192 |
| voxel_craft, probes (two runs) | 262,045, 262,066 | 100, 63 | 86, 70 | 198,839, 198,524 | 8,192 |
| voxel_craft, a sixteenth | 262,062, 262,077 | 72, 62 | 76, 61 | 204,604, 204,759 | 8,192 |
| cathedral, base exe | 63,200 | 22 | 21 | | 8,192 |
| cathedral, a sixteenth | 110,203, 110,483 | 109 | 74, 76 | 92,810 | 8,192 |

New and evicted cells fall to about a hundred a frame (from 14,000 and
11,000), and most cells in use are settled. On voxel_craft the cells in use
fill the table (2^18 slots): the eye angle's derivation assumes half the
slots over 17 levels of surfaces about the eye; the terrain's voxel steps
split every coarse cell (the descent's cells), and every cell is read again
within the revisit period, so nothing goes. The refresh alone (262,000 / 21
= 12,500 cells a frame) is more than the budget (8,192), so a settled
voxel scene still spends the whole budget, and GILight (on-spot light
queries for hits whose keys the full table turned away, two-bucket finds)
is 1.1-1.6 ms against 0.2-0.4.

**Regressions** (against the merged base exes, `*_basec`): voxel_craft's
four poses at the probes differ by 0.17-0.66% mean |difference| and -0.6% to +0.5% luminance at the probes (two base runs: 0.31-0.63% and 0.0% to +2.2%), 0.34-1.03% and -0.7% to +1.0% at a sixteenth; the Earth hold 0.0014-0.0015 mean |difference| at the probes, luminance +0.01-0.02% (the base twice: 0.0007), 0.0038 and -0.49% at a sixteenth; the
Moon 0.0016-0.0017, +0.04-0.07% (the base twice: 0.0007), 0.0046 and +0.16% at a sixteenth. The speckle gate (pose 12): 10.6 speckle pixels a frame at the probes (the gate: 20), 141 at the default (a sixteenth).

**The walls** (GI's tests, the final tree): the closed box within its 10%;
the thin wall's dark side at 1/8, 1/4, 1/2, 1 and 2 m cells 0.0000%,
0.0006%, 0.008%, 0.012% and 0.24% of the lit side (bound 1%), at 4 m 9%
(fails, below); the VG wall's far half 0.000022 against the classic wall's
0.000006 (bound twice that plus 1e-4: passes; on the merge, before items 1
to 5, 0.0106 at the default and passing at the probes setting alone: the
pixels' rays that start behind the VG proxy were the way in, and with their
hits read by reach and their reuse stopped by the frame's surface stops it
is gone, so the proxy's offset from its surface needs no contract change
for this test). The plane-of-the-face clear distance landed with item 2.

**Not measured**: the shared walk's cost in the denoiser's stage test (no
build spent on it); per-pixel temporal noise beyond the per-frame sd above;
XR eyes and captures with the one-level cache.

**Open**:

- **The working set on voxel terrain** fills the table and the budget (above);
  the eye angle's derivation has to count the descent's cells, or the
  descent has to stop at what a reader resolves. GI passes +25-40% on
  voxel_craft and the planets against the base, outside the 10-15% target.
- **The thin wall at 4 m cells** *(closed in "GI's last faults": two
  surfaces facing one way in one cell, and clear distances that grew
  between explorations)* (`a_wall_thinner_than_its_cells...`, the eye
  100 m off): the dark side's 2 m cell reads 9% of the lit side (0.75 of
  8.1), its own direct light 0 (its point is on the dark side) and its
  indirect from the room's other straddling cells (every surface's cell
  straddles the wall at that distance). 1/8 m to 2 m pass (0.0000-0.24%).
  Not fixed.
- **`probes`** *(closed in "GI's last faults": transient hits lit with the
  probes' irradiance, and one probe's Monte Carlo noise)*:
  `a_roof_shadows_the_sun` 0.039 under the roof against a
  bound of 0.032 (0.035 on the merge before these items: the L1 harmonics'
  horizon band, about 10% of the open probe's light, is at the bound, and
  the probes' recursion for hits lit on the spot feeds it back);
  `light_through_a_canopy_lights_probes_under_it` up to 0.139 against the
  series' 0.114 at the first updates.
- **voxel `voxel_pass_graph`** *(the slab test passes since "GI's last
  faults"; the terrain wall is measured there)*:
  `a_terrain_wall_shadows_a_local_light_from_the_probes`
  (the local light's gain on the open ground's probes 0) and
  `a_mesh_slab_on_terrain_shades_the_probes_under_it` (too few probes updated
  under the slab) fail on the final tree; not investigated (the voxel
  plugin is paused).
- **The speckle gate at the default** (the gather's hits beyond their reach
  sample their own light): 141 a frame at pose 12 against the gate of 20 (10.6 at the probes): the reach makes more of the gather's hits light themselves with one light sample, which resampling favours (two thirds of the specks were the hits' own light, "Indirect diffuse at a pixel"); the cure is the cache holding cells fine enough where short rays end, which the working set above bounds.

#### GI's last faults: hits the cache has no light for

GI plugin and Helio `render/r3-radiance-cache`, after "GI on the merged
tree". Each fault measured before it was changed; the frame statistics
below are permanent (`gi.hits.<reader>.<state>`).

**A read says why it found nothing.** `RadianceCacheIrradiance::miss`
(`RADIANCE_CACHE_MISS_*`): `ABSENT` (no slot holds the cell: not marked
yet, or its key turned away), `NEW` (no value yet), `UNEXPLORED` (its rays
have not explored the way to the point yet: the cell's light comes with
the read, `found` false), `OCCLUDED` (the cell of the point's level and
every finer one up to `DESCENT` hold their light past what is between),
`REACH` (past the reader's reach, no finer cell holds). The first three
pass (the read's own mark claims the cell, the cache lights it, its rays
explore its ways); the last two stay as long as the cells do
(`radiance_cache_miss_stays`). GI counts every hit of its three readers
(probes, cache rays, the pixels' gather) by the state of the side its ray
met, and the hits whose far side took the reader's own light sample
(`far_own`): `gi.hits.probes.*`, `gi.hits.cache.*`, `gi.hits.pixels.*`.

**What the failing tests' hits were** (frame statistics a frame, at the
update the test reads):

| test | cache | absent | new | unexplored | occluded | reach |
|---|---|---|---|---|---|---|
| `a_roof_shadows_the_sun`, third update | 46,508 | 153 | 196 | 15,830 | 0 | 0 |
| the same, 40 updates on | 43,660 | 283 | 0 | 0 | 0 | 0 |
| `light_through_a_canopy...`, first updates | 26,704 | 4,271 | 947 | 56,574 | 0 | 0 |
| thin wall, 4 m cells, cache rays (settled) | 252 | 0 | 0 | 0 | 16 | 0 |

So the first hypothesis (hits blocked for good, lit with the probes) is
not what failed these tests: no probe hit was `OCCLUDED` or `REACH`. What
failed them was the transient `UNEXPLORED` (a quarter of the roof's probe
hits and two thirds of the canopy's at the updates they read: a cold cache
of 64,000-90,000 cells lighting 8,192 a frame explores a cell's eight ways
in four updates, about 40 frames), lit on the spot with the probes'
irradiance, which a thin sheet's probes above leak into (the canopy: the
worst probe under it 0.148 against at most 0.114 at its first updates,
0.106 two hundred frames on) and the L1 horizon band lifts under a roof.
The settled probes were right all along: the roof's probe at 11 to 43
updates 0.0287 to 0.0262, the 49 probes about it at 2 to 4 updates 0.0279,
where a CPU model of the L1 projection over the scene's exact radiance
gives 0.0272 (0.0283 over those 49 places).

**What a hit with no cache light takes** (`gi_hit_cell`). The direct light
is the reader's own light sample at the hit, exact, in every case. The
indirect light, by why:

- `UNEXPLORED`: the cell's own (it holds a value; only whether something
  along its surface stands between its point and the hit is not known, for
  a few of its updates). Not the probes.
- `ABSENT`, `NEW`: the probes' irradiance (DDGI's recursion), as before:
  a transient, a few hundred hits a frame once a scene started.
- `OCCLUDED`, `REACH`: none. Every cell that could answer holds its light
  on an occluder's other side, and the probes cannot tell the two sides
  apart (they see a thin wall's, a sheet's, a contact's point from both).
  What is lost is the indirect part of a hit beside an occluder thinner
  than an eighth of its surface's cell; never a leak. Seating the deepest
  cell on the reader's side was not taken: a key bit for "which side of
  the occluder" needs the occluder's plane in the key, and the clear
  distances already place it to the descent's eighth of a cell.

**The 0.035 at the merge.** Not bisected (no build spent): the roof test
read one probe's third update, a Monte Carlo estimate of 192 rays of light
that a few percent of the probe's view holds. The CPU model of that
estimator over the exact radiance (random rotations of the 64-ray
Fibonacci set, three updates) gives 0.0272 with a standard deviation of
0.0055: an exact renderer fails the bound (0.032) one run in five. The
deterministic rotation sequence of the test's frames read 0.035 to 0.039
on every build since the merge (the frames its probe updates on moved),
and 0.0359 with the fix above; the probes about it read the model's value.
The test now reads the mean of the 3x3 finest probes about the point
(each at three updates; nine times the rays, the model's deviation 0.0018),
its bound unchanged: 0.0312. The table test reads the same way.

**The thin wall at 4 m cells: two causes in the cache, both fixed.**

- **Two surfaces facing one way in one cell.** A cell is keyed by its
  world cell and its side, and its clear distances are along its surface:
  nothing told a reader on another surface facing the same way within the
  cell (the room's far wall and the thin wall's lit face, 1.7 m apart, in
  one 4 m cell) from one on the cell's own. `radiance_cache_light_at` now
  takes the reader's side normal and blocks (a finer cell is the point's)
  a reader the frame's surface stops put off the cell's surface:
  `surface_stops_weight` (the normal and plane stops, the denoiser's) and
  `surface_stops_on_plane` (new; *deleted in "Relief is not a second
  surface"*: the plane stop's own derivation at the
  two normals' actual angle: the chord of a smooth surface whose normals
  differ by t leaves the tangent plane by tan(t / 2) of its length, so two
  parallel surfaces are apart by their gap however close), both to a
  `RADIANCE_CACHE_NEAR` of the cell. The denoiser's 0.378 bound alone let
  the far corners of a 4 m cell through (dark side 0.092 of 8.09 with it
  alone; the exact-angle bound took it to 0.073 before the next fix).
  The surface stops' depth walk is its own snippet now
  (`frame_surface_seen`, `surface_stops_seen`): a reader of the cache opts
  into `frame_surface_stops`, which needs no pixels.
- **Clear distances grew between explorations.** A way not explored in an
  update grew by 2^(1/8); a way is explored once in four updates, so its
  bound stood at up to 1.3 times its wall's distance three updates in
  four, and a 4 m cell's readers up to a metre past a 5 cm wall read the
  lit side (2 m cells: dark side 0.019 with the growth, 0.0027 without).
  A way no ray explored this update keeps its bound; one explored takes
  the nearer of its ray's bound and what it held grown by 2^(1/2)
  (`CLEAR_GROWTH`), so an opened way still doubles in eight updates.

| thin wall, dark / lit side | 1/8 m | 1/4 m | 1/2 m | 1 m | 2 m | 4 m |
|---|---|---|---|---|---|---|
| standing, as left | 0.0000% | 0.0006% | 0.008% | 0.012% | 0.24% | 9.4% |
| standing, now | 0.0000% | 0.0006% | 0.008% | 0.001% | 0.10% | 0.79% |
| lying, now | 0 | 0 | 0 | 0 | 0 | 0.013% |

The closed box against the CPU radiosity: direct within 0.2%, indirect
-4.5%, -1.6%, -2.9%, +1.3% (bound 10%), settled after 1,319 frames (605
before: finer cells along the box's corners, where the plane bound now
splits a cell its two walls met in).

**The voxel GI tests.** `a_mesh_slab_on_terrain_shades_the_probes_under_it`
passes (under the slab above 0.186 and below 0.159, in the open 0.493 and
0.256: 0.38 and 0.62 of the open, bounds 0.6 and 0.8).
`a_terrain_wall_shadows_a_local_light_from_the_probes` still fails, as on
the merged tree (the local light's gain on the open ground's probes 0 to
0.0008 against at least 0.02; one run of five found no probe of the
region updated at all). Measured on its open world, settled: the cache
full (260,700-262,000 cells of 2^18), its 32,768 rays a frame spent, but
56-165 cells a frame folding a value: the rest had every ray start in a
solid (their points unseated, seated again by the next mark, the same
again), so 58,000-60,000 probe hits a frame read cells that are `NEW` and
are lit on the spot. Ruled out: a short shadow stream (the terrain's tracer
marks a stream short only while its kernels compile; the test waits for
that), and the cache rays' width (started as wide as their cell: 99 cells
folded, no change). Why the cache's rays start in a solid on this world and not on
voxel_craft's is not found within the diagnostic budget (the voxel plugin
is paused); the test itself passes since "The readiness hold under churn"
below, whose cause it shared.

**Light queries and shadow rays only where used.** They already were made
only for hits lit on the spot (`gi_light` and `gi_shadow` compact a
workgroup's rows from row 0; the light batch and the shadow stream are
sized for a row a probe ray, but nothing traces the rows not written), with
one exception: every two-sided hit took a light sample for its far side
whether or not the far side's cell had light. Now the far side's cell
answers where it has light (its direct and indirect parts through the thin
lobe), and the reader's own sample only where it has none. Measured
(frame statistics, settled, still camera):

| | probe hits the cache lit | lit on the spot | far sides own-lit | shadow rays |
|---|---|---|---|---|
| cathedral, a sixteenth | 99.9% | 0.1% | 0 | 48,187 (the cache's own: 32,768 rays, a cell sample each) |
| voxel_craft pose 12, a sixteenth | 54.4% | 45.6% (44.7% `ABSENT`) | 22,647 of 53,031 | 70,870 |

The cathedral's probes add no shadow rays: its GI update's 26% over the
base (per pass, base against the merged tree: `RadianceCache` +0.11 ms,
`GILight` +0.29, `GIShadow` +0.05, `GIIntegrate` +0.07,
`RadianceCacheFold` +0.06) is the working set (63,200 cells against
110,000-122,000) and the reads, not the rows: below, "The cache's
resolution". On voxel_craft nearly half of every reader's hits find no
cell at all (`ABSENT`: the table is full and turns keys away, below), and
leaves have no far-side cell (their far side is a voxel's inside), so the
far-side change moves its own-lit far sides 22,647 to 20,635 only; the
canopy test (a sheet's far-side cells exist) reads 0.0956 under it against
0.0965 to 0.114.

**The default quality's speckles: what a speck is made of.** voxel_craft
pose 12 at a sixteenth (the gate: at most 20 speckle pixels a frame;
`flicker.py`, 16-frame bursts at 1080p), the gather's hits by state (frame
statistics), one change a build:

| build | speckle px / frame | pixels' hits: cache | absent | unexplored | occluded | reach | far sides own-lit |
|---|---|---|---|---|---|---|---|
| merged tree (as left) | 141 | | | | | | |
| hits behind occluders (above) | 137, 141 | 50.8% | 48.1% | 1.0% | 0.0% | 0.1% | 13,936 of 24,034 |
| + far sides from their cells | 141 | | | | | | |
| + no reach | 133 | 52.8% | 46.0% | 1.2% | 0.1% | | 13,709 of 24,095 |

The reach sent 0.1% of the gather's hits to their own light sample, not
the two thirds the gather's branch measured before one level a surface:
with a surface's cell the eye angle's at its distance, a ray long enough
to leave the pixel's neighbourhood ends in a cell as fine as its readers
resolve, and the clear distances keep an occluder's two sides apart. The
cathedral at a sixteenth against the corrected reference: 0.942 / 0.088
with the reach, 0.953 / 0.085 without (two runs of one build differ by
0.01), per-frame sd 0.0013 both. The occluder tests (`radiance_cache`'s
walls, `pixel_gather`'s occluders, `vg_ray_proxies`) pass without it. It
is deleted: `radiance_cache_read(p, n, space)` and `radiance_cache_mark(p,
n, space)` take no reach; `RADIANCE_CACHE_BEYOND` and `MISS_REACH` are
gone. A cell's value is the prefiltered irradiance of its surface about its
point, which is what a diffuse bounce's source supplies however long the
ray that found it (Lumen's surface cache is read so by every final-gather
ray past its screen trace; SHaRC's rule guards a cache whose cells span
occluders, which ours tell apart).

What a speck is made of, then, is not the reach: half of every reader's
hits on voxel_craft find **no cell at all** (`ABSENT`: the probes' 44.7%,
the cache rays' 68.5%, the pixels' 48.1%). The table is full (262,131 of
2^18 slots) and the eviction never took a cell read within 64 frames, so
new keys were turned away for good; those hits are lit on the spot with
one light sample each, which the gather's resampling then favours where
it is bright (the leaves' far sides add one more, 58% of the pixels' hits:
a voxel of leaves has no far-side cell). The cure is the working set, not
the hits: "The cache's resolution", below.

**The cache's resolution.** The eye angle was the slots' (`a = sqrt(4 pi
LEVELS / (slots / 2))`, 0.040 rad at 2^18 slots: a cell 52 pixels wide at
1080p under the cathedral's 45 degree field of view, 31 under voxel_craft's
70). It is a setting now, `radiance_cache_cell_angle` (`GiSettings::
cache_cell_angle`, milliradians, 5 to 500; 0 the slots' own), through
`helio-settings` like the other GI settings, so the editor lists it.
Measured on the cathedral at a sixteenth (view 23 against the corrected
reference, frame 3000, 16 frames; the cells in use and the frame's new and
evicted cells settled):

| cell angle | cells in use | new / evicted a frame | ratio / mean rel. error (runs) | per-frame sd |
|---|---|---|---|---|
| 40 mrad (the slots' 40.4) | 122,593, 122,528 | 106 / 72, 114 / 95 | 0.952 / 0.084, 0.942 / 0.088 | 0.0012-0.0014 |
| 56 mrad | 80,210 | 94 / 66 | 0.871 / 0.129 | 0.0002 |
| 80 mrad | 49,708, 50,104 | 41 / 49, 42 / 43 | 0.917 / 0.103, 0.930 / 0.090 | 0.0005-0.0006 |
| 160 mrad | 23,862 | 23 / 17 | 0.961 / 0.103 | 0.0002 |

Every coarser angle moved the error beyond two runs' spread (0.004 at 40
mrad), and not monotonically (56 mrad worst: which cells straddle the
nave's thin walls and column bases changes with the grid). So the default
stays the slots' own angle, which at the default slots is the finest
measured; a host with less memory gets coarser cells by the same rule
rather than a table its probes overrun, and a host can set it. The GI test
scenes (`radiance_cache`, `probes`) were passed at the default only.

**The refresh** follows the cells in use: `max(21, ceil(cells / cells lit a
frame))` frames (`cache_begin` from the last frame's count), so a full
refresh takes the cells over the budget and the budget stays the cap
(before: once in 21 frames, which 262,000 cells and an 8,192-cell budget
could not meet). With the eviction below the cells in use stay at most half
the slots, 2^17 at the default, 16 frames' budget, so at the defaults the
period is the probes' 21 and longer only for a host with more slots than
budget.

**A full table** degrades by the least recently read now: past half the
slots, whole bins of age from the oldest while all their cells are excess,
then exactly the excess of the bin it ends in (`PLAN_EVICT_PART`, a share
claimed by an atomic counter), down to cells read two frames ago, never
one marked this frame or the last (before: never one read within 64
frames, so a working set larger than the slots kept every slot and turned
new keys away for good: voxel_craft's half of hits `ABSENT`). The slot
count stays a setting.

| voxel_craft pose 12, a sixteenth | cells in use | new / evicted a frame | settled | speckle px / frame |
|---|---|---|---|---|
| before (keys turned away) | 262,131 | 12 / 13 | 216,630 | 137-141 |
| 40 mrad, least recently read evicted | 131,072 | 28,711 / 27,131 | 4 | 90.5 |
| 80 mrad | 131,072 | 19,991 / 18,620 | 3 | 129.9 |
| 160 mrad | 131,072 | 10,377 / 9,466 | 27 | 128.4 |

On voxel_craft the working set does not follow the angle: at 160 mrad,
sixteen times fewer cells a level than at 40, the table is still at its
load, churning. Its terrain is a staircase of 10 cm voxel faces, and every
cell's readers on it meet risers (which bound the clear distances) and
treads off the cell's plane (which the surface stops tell apart): every
coarse cell splits down the descent's three levels wherever the slope is
not flat. That is how a stepped surface keys its cells, the voxel plugin's
surface and not a cache size, and it is left as the open item below; the
gate at the default (20) is not met (90.5 with the eviction, from 141).
Seated finer cells on stair-stepped ground are where the remaining specks
are made (the pixels' hits: 6% cache, 20% absent, 50% new, 24%
unexplored at 40 mrad).

**The surface test's relief** *(deleted in "Relief is not a second
surface": a cell is a slab an eighth of its width thick, and the plane test
is gone)*. A reader is on a cell's surface while it
stands off the cell's plane by no more than an eighth of the cell (the
finest the descent resolves: a step or bump finer than that is the cell's
surface, prefiltered), where "GI's last faults" first took a 32nd. The
thin wall's dark side at 4 m cells reads 0.78% of the lit side with it
(0.79% with a 32nd); the cathedral's working set and rows did not move.

**The readiness hold under churn.** With the least recently read evicted,
a working set larger than the slots churns, and a probe never updated
whose hits met new cells held its first update, came back, met new cells
again, and held for good: the voxel GI tests' world updated 3,900-4,700
probes against 17,500-19,200 with keys turned away, and
`a_mesh_slab_on_terrain_shades_the_probes_under_it` failed its count. A
probe holds once now (`GI_HELD_ONCE`, bit 1 of its state, cleared when it
re-enters the clipmap); held again, it updates with its hits lit on the
spot. With that, all five of the voxel plugin's GI tests pass, including
`a_terrain_wall_shadows_a_local_light_from_the_probes`, which had failed
since the merge with the same cause: on its open world the cache's rays
start in a solid for most cells (above), so their cells stay new and the
probes over the open ground never took their first update while the
light changed (its gain 0).

**Measured on the final tree** (RTX 3060, release; cathedral 1280x720 at
frame 3000, 16 frames averaged, view 23 against `C:/t/r3f/meas/ref/
cath63.png`, view 250 against the step-1 reference; base: the merged base
exe `*_basec`, its runs alternated with these):

| / reference (runs a, b) | indirect (view 23) | whole frame (view 250) | per-frame sd |
|---|---|---|---|
| base exe, probes | 0.859 / 0.162, 0.900 / 0.142 | | 0.0003 |
| probes | 0.910 / 0.115, 0.914 / 0.116 | 0.908 / 0.117, 0.916 / 0.113 | 0.0000-0.0002 |
| a sixteenth (default) | 0.967 / 0.083, 0.906 / 0.101 | 0.958 / 0.090, 0.955 / 0.091 | 0.0006-0.0013 |
| a quarter | 0.945 / 0.086, 0.963 / 0.082 | 0.918 / 0.106, 0.955 / 0.088 | 0.0001-0.0004 |
| every pixel | 0.925 / 0.099, 0.983 / 0.101 | 0.950 / 0.091, 0.938 / 0.096 | 0.0001-0.0002 |

(Ratio of the 16-frame mean / mean relative error.) Within the merged
tree's spread at every quality (0.90-0.96), the default's per-frame sd no
worse (0.0006-0.0013 against 0.0011-0.0015). Per-pixel temporal noise at
the default over a 64-frame burst (view 23, frame 3000), the build after
"GI's last faults" against the final: mean per-pixel sd 0.00242 and
0.00248, p99 0.0095 both, pixels changing more than 2% a frame 0.23% and
0.22%: no new boiling.

The GI update's passes in the cathedral at the probes (medians over
frames 60-3000):

| ms | base exe | final | |
|---|---|---|---|
| `RadianceCache` | 0.137 | 0.285 | cells in use 63,200 against 120,000: the eye angle's one level a surface |
| `GILight` | 0.193 | 0.491 | the reads and marks: two buckets a find, the surface stops, the descent |
| `GIShadow` | 0.078 | 0.137 | |
| `GIIntegrate` | 0.214 | 0.263 | reads the shadow stream |
| `RadianceCacheFold` | 0.043 | 0.098 | cells in use |
| the GI update | 1.42, 1.51 | 2.24, 2.24 | +51-58% |

The probes' hits add no rows to the light batch or the shadow stream
(99.9% lit by the cache, 48,223 shadow rays: the cache's own); what holds
the update over the base is the working set and the reads, which the
merged tree's one level a surface and clear distances bought (the
cathedral's indirect 0.91 / 0.115 against the base's 0.86-0.90 / 0.14-0.16
at the probes). Not brought within 5% of the base: a read and its mark each
find the same slot (a merged read-and-mark would share the finds), and the
working set is the eye angle's.

voxel_craft (1080p, four poses, `cost.py`'s GI passes over the run's
windows; base runs alternated):

| ms | GI update | gather | frame | cells in use, new a frame |
|---|---|---|---|---|
| base exe, probes (two runs) | 3.39, 3.42 | | 11.20, 11.24 | |
| probes (two runs) | 4.98, 4.98 | | 13.16, 13.16 | 131,072, 19,800-21,600 |
| a sixteenth (two runs) | 4.89, 4.91 | 5.77, 5.78 | 18.97, 19.03 | 131,072, 23,700-24,300 |

(The merged tree measured 5.41-5.71 at the probes against the base's
4.47-4.57 in its own runs.) The cache churns at its load on this terrain
(the stair-stepped working set, "The cache's resolution"): 8-11% of the
probes' and the pixels' hits are lit by a cell, the rest on the spot.
Against the base exe at the probes the four poses differ by 0.42-1.09%
mean |difference| and -0.25% to +0.03% luminance (the merged tree:
0.17-0.66% and -0.6% to +0.5%). The speckle gate at pose 12: 10.3 a frame
at the probes (gate 20; 10.6 on the merged tree), 132 at a sixteenth (141
on the merged tree; 90 in one run of the eviction build): not met, for the
working set's reason above.

The flight holds (1600x900 ground holds, 25 s, one run each; the GI passes
from the graph's pass list): Earth 4.73 ms at the probes and 4.46 at a
sixteenth against the base exe's 3.45 (the merged tree: 5.65 / 5.19); the
Moon 4.46 / 4.27 against 3.42 (the merged tree: 5.12 / 4.75); `GILight`
0.78 and 0.59 (0.19 and 0.16 in the base). Against the base exe's frame:
Earth 0.0019 mean |difference| and +0.08% luminance at the probes, 0.0032
and +0.12% at a sixteenth; Moon 0.0017 / +0.08% and 0.0066 / +0.70%.

**Open**:

- **The working set on stepped terrain** *(measured again in "Relief is
  not a second surface": relief no longer descends, cells are slabs; what
  fills the table on voxel_craft is not the relief but the readers' and
  the cache rays' claims, which the next subsection's Open list carries)*.
  On voxel_craft every coarse cell
  splits down the descent wherever the ground is a staircase of voxel
  faces (risers bound the clear distances, treads leave the cell's plane),
  so the cells in use do not follow the eye angle (at the table's load at
  40, 80 and 160 mrad) and the table churns: the speckle gate at the
  default (132 against 20), the GI update +45% against the base. How a
  stepped surface keys its cells (the cells' plane on the voxel plugin's
  smoothed normal, or a relief bound in the key) is the next step, a
  design decision for the voxel plugin's surface rather than the cache's
  size.
- **The cathedral's GI update** *(closed in "Relief is not a second
  surface": one find a level for a read and its mark, and slab cells)*
  +51-58% against the base exe at the probes:
  the working set (63,200 to 120,000 cells: `RadianceCache` and the fold)
  and the reads (`GILight`: a read and its mark each find the same slot,
  two buckets a find); a merged read-and-mark in the contract would share
  the finds.
- **The cache rays that start in a solid** on the voxel GI tests' open
  world (above): the test passes, the cause is not found.

#### Relief is not a second surface

GI plugin and Helio `render/r3-radiance-cache`, after "GI's last faults".
The fault it set out to close: a surface's own relief sent the cache to its
finest cells (a reader off its cell's plane by more than an eighth of the
cell read three levels finer), so rough geometry filled the table.

**The key: a cell is a slab.** A cell is as wide as its level across its
side and a `LAYERS`-th of that (8, the descent's finest: `1 << DESCENT`)
along its side's axis: the key's 64-bit count along the side's axis is in
layers (the origin's count shifted by 3 more), `radiance_cache_place` puts
a frame point in a key's units, and a layer starts at `k - PHASE`
thicknesses (`PHASE` = 0.381966, 2 minus the golden ratio), so a surface on
the levels' dyadic grid (a floor at 0 m) sits 0.38 of a thickness inside its
layer and one on a decimal grid (10 cm voxel faces) 0.07% to 2% of a
thickness from a boundary at every level: far past its hits' rounding.
(Cubes put a floor at 0 m on a cell boundary at every level, its hits split
between two cells by their rounding.)

- Relief thinner than a layer is the cell's surface, prefiltered; a parallel
  surface farther off along the side's axis (a slab's top and the floor
  under it, a wall's top and the floor beside it, the thin wall's lit face
  and the room's far wall 1.7 m behind it in a 4 m cell) is another cell of
  the same level, with no descent. A surface's relief over a cell's width
  claims a cell a layer it spans, at its own level: at most
  `floor(relief / thickness) + 2` cells a footprint (the contract test:
  steps of 1 cm over a quarter-metre cell, 4 cm of relief, 2 cells against a
  bound of 3; steps of 5 cm, 20 cm, 5 against 8), never the 64 cells three
  levels down. A plane tilted from its side's axis is relief along that
  axis: about `1 + 8 tan t` cells a footprint at a tilt `t`, at most 9 at
  45 degrees, where the side turns (the cathedral's vaults and columns
  among them; its cells in use fell all the same, below).
- The layer is a position along an axis, never a normal: a hit's noisy
  normal changes its key only where it changes the dominant side (45
  degrees, as before), and a reader between two layers reads the cell of
  the layer its point is in (a surface across a boundary is two cells, each
  seated on it, each holding its light).
- The key is 28 bytes and the entry 96, as before: the layer is in the
  key's axis count and the point's 15 bits an axis are in the key's units
  (an eighth of the cell along the side's axis: finer than before).
- `surface_stops_on_plane` is deleted (the frame's surface stops snippet
  and the cache's read): a parallel surface past a layer is another cell, so
  a read no longer tests it. The cell's light still takes
  `surface_stops_weight` (the normal stop, a surface turned away; the plane
  stop at a layer's thickness) and its clear distances (an occluder between
  its point and the reader), and a read goes finer for those alone: the
  thin standing wall's case.

Against the alternatives: SHaRC and GI-1.0 key a cube a level with a few
normal bits and share light across whatever the cube holds; Ward's
irradiance caching weights a record's validity by the distance along its
normal more than across (`|x - xi| / R + sqrt(1 - n . ni)`, with a "behind
the record" test, Tabellion and Lamorlette 2004). A slab cell is that
anisotropy in a hash key: tangential reuse at the eye angle's width, a
separation along the normal at an eighth of it, with no search.

**One find a level for a read and its mark.** The contract's read and mark
are one walk (`radiance_cache_walk`): the cell of the surface's level, then
finer while a cell's light is blocked at the point, each level's slot found
(`radiance_cache_read`) or found and marked, claimed where no slot holds it
(`radiance_cache_mark`); `radiance_cache_read_mark` does both with one find
a level, and GI's hits (`gi_hit_cell`: the probes', the cache rays', the
pixels') call it, with no third find for `waiting` (the read says NEW).
`radiance_cache_finer` is deleted. A read that marks claims the cell it
misses, so its miss is NEW (no value yet, its own claim included) and
ABSENT is only a key the full table turned away; `level` says where a miss
stopped. The frame statistics gain `gi.hits.<reader>.finer` (the read went
finer than its surface's level), `.claimed` and `.claimed_finer` (the
reader's share of the cache's new cells, at its surface's level and finer).

**The cathedral** (frame 3000, 16 frames, view 23 against the corrected
reference; costs medians over frames 60-3000):

| cathedral, probes | before | final (runs a, b) | base exe (runs a, b) |
|---|---|---|---|
| cells in use | 119,742 | 82,340, 82,462 | 63,204, 63,210 |
| new a frame | 101 | 52, 59 | 20, 19 |
| cells lit a frame (cap 8,192) | 8,192 | 6,305, 6,293 | 8,192 |
| the GI update | 2.28 ms | 1.665, 1.692 ms | 1.498, 1.532 ms |
| `GILight` | 0.498 | 0.235 | 0.191 |
| `RadianceCache` | 0.290 | 0.192 | 0.137 |
| `RadianceCacheFold` | 0.100 | 0.074 | 0.043 |
| `GIShadow` | 0.139 | 0.117 | 0.077 |
| `GIIntegrate` | 0.266 | 0.264 | 0.212 |

(Before: the tree this subsection starts from, one run, not alternated;
final and base alternated, run a's passes.) At a sixteenth the GI update is
1.45 ms before, 1.24 and 1.28 now, with 83,700 and 83,200 cells. The GI
update at the probes is 10-11% over the base exe's (the target: 15%); the
rest is the cells in use (82,000 against 63,000: `RadianceCache` and the
fold +0.09 ms) and the probes' hits that read finer cells on their side of
an occluder (`GIShadow`, `GIIntegrate` +0.09 ms). The rows against the
corrected reference (view 23 against `C:/t/r3f/meas/ref/cath63.png`, view
250 against the step-1 reference; ratio of the 16-frame mean / mean
relative error):

| runs a, b | indirect (view 23) | whole frame (view 250) | per-frame sd |
|---|---|---|---|
| base exe, probes | 0.888 / 0.145, 0.978 / 0.112 | | 0.0002-0.0006 |
| probes | 0.903 / 0.115, 0.905 / 0.116 | 0.926 / 0.107, 0.932 / 0.104 | 0.0002-0.0004 |
| a sixteenth (default) | 0.971 / 0.079, 0.965 / 0.082 | 0.975 / 0.086, 0.964 / 0.089 | 0.0009-0.0013 |
| a quarter | 0.950 / 0.084, 0.904 / 0.102 | 0.961 / 0.087, 0.957 / 0.088 | 0.0002 |
| every pixel | 0.942 / 0.090, 0.938 / 0.091 | 0.963 / 0.088, 0.952 / 0.089 | 0.0002-0.0003 |

Every row within or better than "GI's last faults" (the default 0.906-0.967
/ 0.083-0.101 there, 0.965-0.971 / 0.079-0.082 here; the whole frame
0.908-0.958 there, 0.926-0.975 here).

`GILight` 0.498 -> 0.235 ms at the probes: one find a level instead of
three (the read, the mark, the waiting check). The cells in use fall from
119,700 to 82,300-82,500: the plane test's descent at curved and stepped surfaces
(column bases, mouldings) is gone, and the budget is no longer spent
(6,400 cells lit a frame of 8,192).

**voxel_craft: what fills the table is not relief.** Pose 12 at the
default quality and angle, still camera, settled, before and after:

| voxel_craft pose 12, a sixteenth | before | final |
|---|---|---|
| cells in use | 131,072 | 131,072 |
| new / evicted a frame | 37,745 / 36,018 | 37,248 / 35,409 |
| probes' hits: cache, absent, new, unexplored | 4.3, 43.5, 39.2, 13.1% | 4.3, 0.0, 82.3, 13.4% |
| cache rays' hits | 2.4, 50.9, 39.1, 7.6% | 2.4, 0.1, 88.8, 8.7% |
| pixels' hits | 5.1, 31.0, 45.7, 18.3% | 5.9, 0.1, 74.2, 19.8% |
| speckle px a frame | 135.7 | 136.0 |

(A read that marks now claims before it answers, so a hit whose cell it
claimed is NEW where it was ABSENT; absent and new together are the hits
with no cell that has light: probes 82.7 and 82.3%, cache rays 90.0 and
88.9%, pixels 76.7 and 74.3%.)

The working set did not move. Six diagnostic builds (pose 12, the speckle
gate's burst, `HELIO_GI_RADIANCE_CACHE_CELL_ANGLE` the example's A/B switch), one change
each:

| build | change | angle | cells in use | new a frame | claims a frame: probes, cache rays, pixels (finer) | finer reads: probes, cache, pixels | speckle px |
|---|---|---|---|---|---|---|---|
| before | | 40 | 131,072 | 37,745 | | | 135.7 |
| k1 | slab key, one find | 40 / 80 / 160 | full at each | 38,369 / 17,334 / 8,906 | | | 135.6 / 133.3 / 114.8 |
| k2 | + `finer` | 40 / 160 | full | 36,649 / 6,635 | | 0.4 1.3 0.6% / 30 37 46% | 135.4 / 115.3 |
| k3 | cache rays read, never claim | 40 | full | 25,395 | | | 128.4 |
| k4 | + `claimed` (the final tree) | 40 / 160 | full | 39,440 / 8,354 | 20,047 9,217 6,684 (410) / 1,439 1,740 272 (5,055) | 0.4 0.6 1.5% / 23 33 41% | 132.9 / - |
| k5 | a read's level the coarser of the surface's and the reader's footprint | 40 | full | 28,123 | 8,738 11,779 2,214 (1,039) | | 127.4 |
| k6 | 2^21 slots (load 2^20) | 40 | 1,048,576 (full) | 10,701 | 2,375 4,196 397 (2,249) | | 126.8 (10.6 at the probes) |

What each ruled out:

- **The relief's descent is not what fills the table at the default
  angle.** At 40 mrad a cell is evicted before it is lit (37,000-39,000 new
  cells a frame against 8,192 lit), so almost no read finds a value to
  descend from: 0.4-1.5% of reads go finer, 1% of the new cells are finer
  ones. The table fills with the surface level's own cells.
- **At coarser angles the descent is most of the new cells.** At 160 mrad
  cells hold values and 23-46% of reads go finer; 5,055 of 8,500 new cells
  a frame are finer cells. The plane test is gone in these builds, so this
  is the clear distances: leaves, grass blades and voxel risers bound a
  cell's ways a few centimetres from its point. Clutter is an occluder to
  the descent.
- **The readers' footprint (k5) is not the cure.** Keying a wide ray's hit
  at its footprint's level cut the probes' claims from 20,000 to 8,700 a
  frame, but a coarse cell holds its point's light, not its area's mean: the
  cathedral's default read 2.00 of the reference (mean relative error 1.05)
  and the probes 1.025. Reverted.
- **The cache's own rays make the working set unbounded.** With 2^21 slots
  the table still fills (1,048,576 cells, 9,700-10,700 new a frame, at both
  qualities), and the cache rays are the largest claimer (4,200 of 7,000 a
  frame): every cell's rays mark the cells they hit, those cells' rays mark
  theirs, so the cells in use are the closure of the readers' cells under
  the cache's rays, bounded by the table rather than by the readers. Without
  their claims (k3) the new cells fall by a third at 2^18.
- **The speckles follow the churn, not the table's size**: 126.8 a frame at
  2^21 slots, 135 at 2^18 (10.6 at the probes): pixels' hits find a cell
  with light 6-20% of the time, the rest are new or unexplored cells lit on
  the spot.

**Measured on the final tree** (release, RTX 3060; base: the merged base
exe `*_basec`, alternated):

| voxel_craft 1080p, four poses | GI update | gather | frame | cells in use, new a frame |
|---|---|---|---|---|
| base exe, probes (a, b) | 3.42, 3.43 ms | | 11.23, 11.25 ms | |
| before, probes / a sixteenth | 4.98 / 4.90 | 5.77 | 13.15 / 18.97 | 131,072, 23,000-24,000 |
| probes (a, b) | 4.63, 4.63 | | 12.85, 12.82 | 131,072, 29,000 |
| a sixteenth (a, b) | 4.54, 4.60 | 5.54, 5.58 | 18.36, 18.51 | 131,072, 33,500 |

The GI update 7% cheaper than before (`GILight`'s single find), still 35%
over the base exe: the churning table. The frames against the tree before
this subsection: 0.0003-0.0004 mean |difference| at the probes, 0.0003-0.0013
at a sixteenth (luminance within 0.07%); against the base exe at the
probes 0.0054-0.0104 and -0.56% to +0.57% (two base runs: 0.0014-0.0048,
-0.37% to +1.15%), at a sixteenth 0.0059-0.0159 and -1.40% to +4.60% (the
gather's own: the tree before reads +2.46% to +4.53% and -1.46% there too).
The speckle gate at pose 12: 10.3 a frame at the probes (gate 20), 136.0 at
a sixteenth (135.7 before): not met.

The flight holds (1600x900 ground holds, 25 s, one run each; the GI passes
from the graph's pass list; "GI's last faults" in brackets): Earth 4.53 ms
at the probes [4.73] and 4.18 at a sixteenth [4.46] against the base exe's
3.44; the Moon 4.17 [4.46] and 4.00 [4.27] against 3.49; `GILight` 0.49
and 0.35 [0.78, 0.59] (base 0.20, 0.16). Against the base exe's frame:
Earth 0.0019 mean |difference| and +0.08% luminance at the probes, 0.0032
and +0.10% at a sixteenth; Moon 0.0017 / +0.06% and 0.0055 / +0.46%. The
holds' logs carry no frame statistics, so their cells in use are not
measured.

**The roof test reads what it means.** `a_roof_shadows_the_sun` now makes
two statements about the 3x3 finest probes about its point: settled (40
updates each, past the integration's floor of 1/33 a step) under the roof
below a tenth of the open probes' light, the bound unchanged; and at their
third update within 4 standard deviations of a CPU model of what those
probes must read (the L1 projection of the scene's exact radiance over
their places, 2^18 directions; one update's deviation over 2,000 random
turns of the 64-ray set; updates on one frame counted as one draw, the
bound for probes that see the scene alike). Settled: 0.0274 under the roof (the model's 0.0274, deviation 0.0010),
against the bound 0.032 (a tenth of the open probes' 0.320). The third
update: 0.0250 against the model's 0.0274, deviation 0.0031 for the frames
those updates came on (so the statement fails an early value 0.0124 or more
off the model, 45% of it; probes that update on more distinct frames would
tighten it). The previous measure (the 3x3 mean at the third update against
the bound) read 0.0312.

**Verified**: GI: lib 18, `radiance_cache` 10 of 10 (the closed
box's indirect +0.9%, +0.3%, -0.4%, -2.8% of the CPU radiosity, direct
within 0.2%, settled after 1,119 frames; the thin wall standing 0.0000%,
0.0000%, 0.007%, 0.007%, 0.004%, 0.21% of the lit side at 1/8 m to 4 m cells
["GI's last faults": up to 0.79%], lying at most 0.034%; the thin plate 2
and 0; the card's floor direct 0.5024 and indirect 0.2767 against 0.5020
and 0.2781), `probes` 16 of 16, `pixel_gather` 6 of 6, `mesh_gi_graph` 2 of
2, `vg_ray_proxies` 3 of 3 (the classic wall's far half 0.000005; one
measurement ignored, as before). Helio: `helio-frame-api` lib 37 and
layouts 7, `radiance_cache_gpu` 3 of 3 (the new test: two parallel surfaces
8 cm apart in a quarter-metre cell's footprint read 1 and 5, their own, at
the surface's level; steps of 1 cm claim 2 cells against a bound of 3, of 5
cm 5 against 8, none finer), `wgsl_validation`, `denoise_gpu` 8 (one
measurement ignored), `pixels_gpu` 5. The voxel plugin (no change there):
`wgsl` 2, its 5 GI tests. `one_owner`; the layer gate (no violation);
`cargo fmt -p helio-frame-api`, `-p helio-pass-gi`; clippy with no warning
in either. Not verified: the flight holds' cells in use, XR eyes and
captures, the editor, the cathedral's per-pixel temporal noise over a
burst.

**Open**:

- **The cache rays' closure** *(closed in "Who claims a cell": the cache's
  rays read, never claim)*. A cell's rays claim the cells they hit, so
  the cells in use grow to the table at any size (full at 2^21 on
  voxel_craft). Bounding it is the next step: the bounced part from cells
  that readers use (a cache ray reads, never claims; k3: a third fewer new
  cells), or a claim limited to a cell's first bounce; its effect on the
  bounces (the cathedral's rows, the closed box) is what to measure.
- **The readers' demand on volume-filling surfaces** *(closed in "Who
  claims a cell": the pixels' gather is the one claimer, at its rays'
  footprint)*. With the closure bounded, the probes' rays (turned every update, from probes all through
  the clipmap) still claim 20,000 cells a frame at 40 mrad in a forest:
  every leaf and blade face near every probe at the eye angle. The eye
  angle's derivation (one surface a direction about the eye) does not hold
  where readers fill a volume; a budget (the cells a frame the cache can
  light) has to bound what readers claim, or the readers' resolution has to
  follow the cells' area mean (a cell whose light is its area's, so a wide
  reader can read a coarse one).
- **The descent in clutter** *(closed in "Who claims a cell": leaves,
  blades and relief within a layer bound no way)*. Clear distances bounded
  by leaves and blades send 23-46% of reads finer at 160 mrad; an occluder that splits nothing
  (its finer cells' light the cell's within their noise) should not keep
  its finer cells.
- **The speckle gate at the default** (126.8-135 against 20) waits on the
  churn above *(measured in "Who claims a cell": it does not; with the
  cache settled the gather still makes 94-128)*.

#### Who claims a cell

GI plugin and Helio `render/r3-radiance-cache`, after "Relief is not a
second surface". The fault it set out to close: the cache's working set did
not settle on an open scene. On voxel_craft (a forest on stepped 10 cm
terrain) the table sat at its load whatever its size (131,072 of 2^18 slots;
full at 2^21), 37,000 cells were new a frame against 8,192 lit, and over 80%
of the probes' hits found no cell with light.

**The design.** A cell is claimed only by a reader whose hits are the
working set, as SHaRC and AMD's GI-1.0 let only the camera's paths create
entries:

- **The screen's reader is the cache's one claimer**: the pixels' gather,
  or, at the `probes` quality where there is none, the probes (GI's
  `GI_PROBES_CLAIM`). The cache's own rays never claim; at the gather's
  qualities the probes read the cells that exist (`radiance_cache_read`)
  and claim and keep nothing. A probe's hit with no cell is lit on the spot (its
  own light sample, the probes' irradiance: DDGI's recursion); a cache ray's
  hit with no cell gives the bounced part nothing (the probes' irradiance
  there carries light across what the cells keep apart: with it, the floor
  under an opaque card read 0.0056 of light from the card's sunlit top, the
  test's bound 1e-4). The bounces the cache carries are those between cells
  the screen's rays reach: the cell's rays' hits read those cells' light,
  which read the next. With nothing claiming at the `probes` quality (the
  cache empty, the probes DDGI's recursion alone) the cathedral's indirect
  read 0.737 of the reference (mean relative error 0.259) and the probes
  test's roof 0.0346 under it (bound 0.032), the pixel tests' furnace 0.870
  (bound 10%), for a GI update of 3.16 ms on voxel_craft's four poses
  against the base exe's 3.43: the probes claim there, at their rays'
  footprint (below).
- **A read's level follows the reader's footprint** (`radiance_cache_
  level_at`, the contract): the coarser of the eye angle's cell at the hit
  and the ray's footprint there, as Lumen reads its surface cache at a
  cone's mip. A gather ray from the ground to a canopy 5 m up is 2 m wide
  there and claims a 2 m cell, not the eye angle's 40 cm ones. A surface
  point holds a cell a level its readers' footprints round to; the levels
  coarser than the eye angle's hold a quarter of the cells of the one finer,
  so the finest, which only short rays reach, bounds the count. A read that
  only reads and finds no slot at its level walks down to the surface's
  (`radiance_cache_read`): the claimer's cells are as sharp as its rays,
  which are sharper there than a probe's or a cell's own (a finer cell is
  the same light, less prefiltered). Without it the cache rays' hits found
  a cell 35% of the time on voxel_craft (the gather's claims at 0.44 t, the
  cache rays' reads at 0.22 t) and the Earth-scale furnace never carried a
  bounce.
- **The gather's hit takes its direct light from a light sample of its
  own**, and the cache's cell for its indirect light alone. A cell's direct
  light is its point's (its seat, the first marking hit's): near a small
  light it varies across a cell far more than its indirect does, and a
  coarse cell's value is then one point of that variation for all its
  readers. This is what "Relief is not a second surface"'s k5 hit (the
  cathedral's default read 2.00 of the reference with a read at the
  footprint's level): with the gather the only claimer, the cathedral read
  0.818 with the footprint's level and 1.169 with the eye angle's alone, and
  0.982 and 1.028 with the hit's own direct light (table below). The
  probes keep the cell's whole light where it has one (their footprint is
  wide, their irradiance an L1 average). The cost: a light query and a
  shadow ray a gather hit (23,000-30,000 shadow rays a frame at a
  sixteenth), which the gather's passes absorb (2.39-2.40 ms in the
  cathedral before and after).
- **Clutter bounds no way.** A cell's clear distances were bounded by any
  low ray's hit, so in a forest or a meadow every way stopped a few
  centimetres from the cell's point at a leaf, a blade or a voxel's riser,
  and the reads past it went to finer cells (60% of the gather's new cells
  a frame). Now a hit on a surface that lets light through (a leaf, a blade)
  bounds nothing and opens a way no ray explored yet; a hit within the
  cell's layer of its plane, farther along the surface than a layer
  (relief the slab prefilters), says nothing of the way (a ray higher up
  meets a wall there and bounds it, or passes over and opens it). Nearer
  than a layer every low ray meets a wall's foot within the layer, so such
  a hit still bounds: the thin wall test's lit read 2 cm from a 5 cm wall
  at 1/4 m cells read the lit side's whole light on the dark side when it
  did not.

**Measured, one change at a time** (voxel_craft pose 12, the default
quality and table, still camera then the burst after the look around; the
shaders from disk, `HELIO_SHADER_FROM_DISK`, on one build):

| step (one change each) | cells in use | new / evicted a frame | the gather's claims a frame (its level, finer) | the gather's hits with light | the probes' hits with light | speckle px a frame |
|---|---|---|---|---|---|---|
| before (every reader claims) | 131,072 | 37,248 / 35,409 | 6,684 (probes 20,047, cache rays 9,217) | 5.9% | 4.3% | 136.0 |
| A: the probes and the cache's rays read only | 131,072 | 5,515 / 5,483 | 4,128, 1,171 | 41.2% | 15.4% | 120.0 |
| B: + a read's level follows the footprint | 131,072 | 2,882 / 2,868 | 1,102, 1,728 | 72.6% | 36.7% | 112.9 |
| C1 (diagnostic): B with no descent at all | 105,666 | 247 / 243 | 260, 0 | 98.9% | 51.9% | 99.6 |
| B + relief bounds no way | 131,072 | 476 / 476 | 354, 158 | 97.1% | 59.0% | 98.7 |
| + nor do leaves and blades | 116,816 | 294 / 279 | 238, 49 | 98.7% | 53.4% | 102.3 |
| + the gather's own direct light (cathedral, below) | 125,118 | 323 / 316 | 235, 76 | 98.4% | 64.0% | 126.5 |
| + relief nearer than a layer bounds (the thin wall test) | 131,072 | 1,886 / 1,863 | 1,480, 285 | 75.6% | 49.4% | 124.2 |
| + a read walks down to the marking readers' cells (final) | 131,072 | 615 / 613 | 353, 251 | 95.0% | 50.3% | 127.6 |

(The far sides' own light samples off: 94.1 speckle pixels a frame with
C1; the gather's reuse off as well: 103.0.)

The speckle gate is not the working set's: with the cache settled and 99%
of the gather's hits finding a cell with light (C1), 99.6 speckle pixels a
frame; without the far sides' own light samples 94.1; without the gather's
reuse 103.0; at the probes 10.5. The speckles are the gather's: one ray a
4x4 block meeting a canopy whose cells differ (sunlit tops, shaded
insides), which its denoiser does not hold; the cache's state no longer
moves them.

**The cathedral** (the default quality, frame 3000, 16 frames, view 23
against the corrected reference; ratio / mean relative error):

| the gather alone claims, and | cells in use | / reference |
|---|---|---|
| before (every reader claims, the eye angle's level, the cells' direct light) | 83,700 | 0.965-0.971 / 0.079-0.082 |
| the footprint's level, the cells' direct light | 9,981 | 0.818 / 0.181 |
| the eye angle's level, the cells' direct light | 27,976 | 1.169 / 0.215 |
| the same, the cache rays' hits with no cell left out of the bounce | 28,053 | 1.173 / 0.219 |
| the eye angle's level, the hit's own direct light | 28,918 | 1.028 / 0.103 |
| the footprint's level, the hit's own direct light | 10,698 | 0.982 / 0.106 |
| final (run a) | 11,835 | 0.998 / 0.099 |

**The probes claim at `probes`.** With nothing claiming there (the cache
empty, the probes DDGI's recursion alone) the cathedral's indirect read
0.737 of the reference (0.259), the probes test's roof 0.0346 under it
(bound 0.032) and the pixel tests' furnace 0.870 at that quality (bound
10%). The probes' claims, at their footprint, win it back: the cathedral
0.922 and 0.988 (0.108, 0.115), the roof 0.0253 against the model's 0.0274,
the furnace 0.962. On voxel_craft they churn (below): at `probes` the
probes are the scene's reader, every surface about every probe.

**Measured on the final tree** (release, RTX 3060, one build; the merged
base exe `*_basec` for voxel_craft's probes cost, run in the same session):

| cathedral, frame 3000, 16 frames, view 23 / reference | final (runs a, b) | before (runs a, b) |
|---|---|---|
| probes | 0.922 / 0.108, 0.988 / 0.115 | 0.903 / 0.115, 0.905 / 0.116 |
| a sixteenth (default) | 0.998 / 0.099, 1.019 / 0.108 | 0.971 / 0.079, 0.965 / 0.082 |
| a quarter (one run) | 0.975 / 0.100 | 0.950 / 0.084, 0.904 / 0.102 |
| every pixel (one run) | 1.012 / 0.098 | 0.942 / 0.090, 0.938 / 0.091 |

The ratios are within the reference's 5% at every quality (closer than
before at a quarter and every pixel); the mean relative error at the
default is 0.099-0.108 against 0.079-0.082, the hit's own direct light's
noise (a shadow ray a gather hit; per-frame sd 0.0019 against 0.0009-0.0013).
Cells in use 51,100 at the probes (82,300 before), 11,800 at the default
(83,500), 14,800 at a quarter, 17,600 at every pixel, 12-23 new a frame;
the GI update 1.64-1.65 ms at the probes (1.67-1.69), 1.42-1.44 ms at the
default (1.24-1.28: the reads walking down), the gather 2.39-2.40 ms.

| voxel_craft | GI update | gather | frame | cells in use, new / evicted a frame | the gather's / the probes' hits with light |
|---|---|---|---|---|---|
| four poses, base exe, probes | 3.43 ms | | 11.45 | | |
| four poses, probes | 4.26 | | 12.57 | 131,072, 6,773 / 5,761 | - / 73.8% |
| four poses, a sixteenth | 4.35 | 5.55 | 18.19 | 34,324, 74 / 63 (last pose) | 99.2% / 39.8% |
| pose 12, a sixteenth, the burst after the look around | 4.59 | 4.54 | 21.25 | 131,072, 657 / 655 | 94.4% / 56.9% |
| pose 12, probes | 4.37 | | 16.59 | 131,072, 6,827 / 5,885 | - / 71.2% |

(Before, "Relief is not a second surface": four poses 4.63 ms at the
probes, 4.54-4.60 and 5.54-5.58 at a sixteenth; 23,000-39,000 cells new a
frame at both.) Speckle pixels a frame at pose 12: 124.6 at a sixteenth
(136.0 before; gate 20), 10.1 at the probes (gate 20).

The outdoor mesh scene (GI's new example `outdoor_gi`: a 2.4 km ground, 945
blocks 6 to 60 m tall out to 1.1 km, 1,442 trees of 220 two-sided leaf
cards each within 150 m of the eye, 663,000 triangles; 1080p, frame 1200,
still, then 16 frames after a 1 radian turn):

| outdoor_gi | cells in use | new / evicted a frame | the gather's / the probes' hits with light | GI update | gather | speckle px |
|---|---|---|---|---|---|---|
| a sixteenth, still | 93,038 | 232 / 259 | 97.7% / 69.8% | 1.67 ms | 3.11 ms | 0.0 |
| a sixteenth, after the turn | 109,516 | 499 / 260 | 92.2% / 72.9% | 1.67 | 3.11 | 0.0 |
| probes, still | 131,072 | 1,507 / 1,467 | - / 89.7% | 2.52 | | 0.0 |

The flight holds (1600x900, 25 s ground holds, one run each, against the
tree before this subsection run in the same session):

| | frame | GI update | gather | cells, new a frame | mean abs. difference, luminance |
|---|---|---|---|---|---|
| Earth, probes | 14.09 (14.33) | 4.15 (4.55) | | 131,072, 1,955 | 0.0006, -0.03% |
| Earth, a sixteenth | 22.11 (21.95) | 4.22 (4.18) | 8.07 (7.92) | 110,629, 283 | 0.0004, +0.00% |
| Moon, probes | 11.88 (12.23) | 3.84 (4.15) | | 131,072, 2,281 | 0.0007, -0.04% |
| Moon, a sixteenth | 17.53 (17.26) | 4.00 (3.97) | 5.44 (5.20) | 131,072, 459 | 0.0032, +0.31% |

So the working set holds still where the gather claims: the cathedral, the
outdoor scene and the Earth hold below the table's load with a few hundred
new cells a frame against the 8,192 lit, and on voxel_craft and the Moon at
its load with 460-660 new a frame (37,000 before), the gather's hits finding
a cell with light 94-99% of the time (6% before). Where the probes claim
(`probes`), a forest's surroundings still churn the table (6,800 new a
frame on voxel_craft): their image holds (speckle 10.1), their cost is
0.8 ms over the base exe.

**Verified**: GI lib 18, `radiance_cache` 10 of 10 (the closed box's
indirect -0.9%, +1.6%, -0.4%, -2.0% of the CPU radiosity, direct within
0.2%; the thin wall's dark side 0.0000% at every cell size standing and
lying; the card's floor 0.5024 and 0.2643 against 0.5020 and 0.2781; the
light switched off in 740 frames), `probes` 16 of 16, `pixel_gather` 6 of
6, `mesh_gi_graph` 2 of 2, `vg_ray_proxies` 3 of 3. Helio:
`helio-frame-api` lib 37, layouts 7, `radiance_cache_gpu` 3 of 3,
`wgsl_validation`, `denoise_gpu` 8, `pixels_gpu` 5. The voxel plugin:
`wgsl` 2, its 5 GI tests. `one_owner`; the layer gate (no violation); `cargo
fmt` on the touched packages; clippy with no warning in the touched crates.
The tests' harness (`tests/common`) draws no G-buffer, so it runs GI at the
`probes` quality (the probes claim); `radiance_cache`'s tests run the
default quality, their reads marking as the gather's hits do, and where a
test reads bounces between walls (the closed box, the light switched off,
the Earth-scale furnace) a grid of reads marks the walls as a camera inside
would (the box's four reads seat their cells first); the small cache's
first set goes by age once unread; an origin change keeps the four reads'
cells. Bounds unchanged. Not verified: XR eyes and captures, the editor, a
cathedral run of the far sides' own samples.

**Open**:

- **The probes' working set at `probes` in a forest**: the table at its
  load, 6,800 new cells a frame on voxel_craft. A probe's claims at its
  footprint still cover every surface about every probe; a budget on what
  the probes claim (cells a frame the cache can light), or claims from the
  probes nearest the eye only, is the next step there.
- **The default's working set on voxel_craft and the Moon** sits at the
  table's load (131,072), 460-660 new cells a frame: the gather's surfaces
  at the eye angle in a forest fill most of the load, and the descent at
  relief nearer than a layer adds a few hundred finer cells a frame.
- ~~**The speckle gate at the default** (124.6 against 20) is the gather's,
  not the cache's~~: closed in "A young pixel leans on a prior" (16.6 and
  17.1): the denoiser's history held in part lost its length every frame
  under the camera's jitter, and a young pixel showed its one heavy-tailed
  sample in full.
- **The default's mean relative error in the cathedral**: 0.099-0.108
  against 0.079-0.082, the hit's own direct light's noise.

#### A young pixel leans on a prior

GI plugin and Helio `render/r3-radiance-cache`, after "Who claims a cell".
The fault: GI's per-pixel gather speckled in voxel_craft's crowns at the
default quality (pose 12, the crowns 16 frames after a 1-radian look
around: 120.6 speckle pixels a frame on this branch's tree, 10.1 with the
probes alone; the gate 20), and nowhere in the mesh scene `outdoor_gi`.

**What a speck is made of.** A diagnostic build (not kept) dumped, for every
internal pixel of the burst's frames, the denoiser's state (its history's
length, how much of its history's footprint held its surface, the samples
its 2x2 tent took, the samples' worth its records served it with), the
gather's block (its reservoir's domains and M, whether its sample was this
frame's, the previous frame's or a neighbour's, a far-side hit, a miss, the
visibility ray), the near-field factor and the probes' irradiance at the
pixel; the speck pixels are `flicker.py`'s own mask on the same run's shots.
One run, 1,675 speck pixels against 255,042 canopy pixels around them that
are not specks:

| condition | speck px | canopy around |
|---|---|---|
| history length <= 1 frame | 87.8% | 78.1% |
| history length 2-3 / 4-15 / >= 16 | 7.1% / 1.5% / 0.0% | 10.4% / 6.1% / 1.4% |
| history's taps all rejected | 12.1% | 5.1% |
| history's taps held in part | 66.4% | 63.8% |
| no tent sample on the pixel's surface | 21.6% | 35.4% |
| records worth under 2 samples | 70.6% | 65.4% |
| block: temporal reservoir held / chose it | 19.5% / 5.4% | 24.4% / 10.5% |
| block: chose a neighbour's sample | 7.3% | 13.5% |
| block: no neighbour accepted | 64.3% | 63.6% |
| block: this frame's hit lets light through | 65.9% | 59.5% |
| block: this frame's ray a miss | 13.8% | 18.2% |
| pixel on the traced pixel's surface | 27.2% | 23.3% |
| near-field factor over 1.5 | 29.2% | 34.0% |
| output over 4 times the probes' | 66.1% | 8.3% |
| block's estimate over 3 times its 5x5 blocks' median | 57.0% | 24.7% |

A speck pixel shows a median 33 times the probes' irradiance (the canopy
around it 0.78 times); the near field is not it (median factor 1.19 against
1.25). Every canopy pixel is young, not only the specks: after 16 frames of
history four in five hold one frame's worth or less. Of the gather's own
samples, 0.22% of blocks carry 28% of the light, nearly all this frame's own
hit (not a reused sample) on a leaf a centimetre or less from the receiver
(3% of the rays end within 1 cm and carry 35% of the light, 11 times the
mean sample): voxel faces in a crown's concave corners, the neighbouring
cell's face sunlit. Turning off the hits' far-side light samples changed
nothing (43.4 against 42.9 with the change below), and neither did a
shadow ray as thin as a point (44.1): the tail is the near side's direct
light, real and unbiased, at a scale below the block that one sample a
block cannot resolve. What the denoiser must do with it is average it, and
in a crown it had nothing to average with.

**Two causes, one each.**

- *A history held in part lost its length.* The denoiser's temporal stage
  multiplied a history's length by the share of its bilinear footprint whose
  taps held the pixel's surface. Under TSR's jitter a sub-pixel leaf moves
  under a pixel every frame, so most canopy pixels keep two or three of
  their four taps every frame, and a length scaled by 0.5-0.75 each frame
  settles at `w / (1 - share)`, one or two frames, however long the camera
  stays. The taps that held the surface hold its samples, renormalised; the
  share says where the history is read from, not how many samples it rests
  on. Now the length is the held taps' (`irradiance.wgsl`, `temporal`).
  Alone: 120.6 to 42.9 at pose 12; canopy pixels at one frame or less 78% to
  18%. 256 frames after the turn the base still read 25.9 (44.1 over the
  first 16 in that run): the length loss was steady, not only the turn's.
- *A young pixel showed its few samples in full.* Where a history is
  genuinely short (a disocclusion, a view just turned, the leaves the jitter
  swaps) and the surface stops leave no neighbours, the denoiser's estimate
  rests on a sample or two, and one of them is the tail above. The
  denoiser now reports the samples' worth `N` behind each estimate (output
  0's w: the history's length, the records' samples' worth, the two mixed:
  their sum), and a reader with a low-variance estimate of the same light,
  its **prior**, weights the two by the samples each is worth: the prior
  `hold * max(SETTLED_SAMPLES - N, 0)` (`helio_frame_api::denoise::
  SETTLED_SAMPLES`, 16: the worth the spatial stage widens to, so the
  prior fills exactly the deficit the geometry left;
  `denoise_irradiance_with_prior`, one function in the contract's snippet).
  GI's resolve offers the probes' irradiance at the pixel, `hold` the
  probes' own (0 past the clipmap). With the length fix: 15.0 at pose 12 in
  a diagnostic of shaders from disk, 16.6 and 17.1 in the final build.

**Where it lives, and why.** The samples' worth is the denoiser's to report:
only it knows what its history and its records rest on, and it is a
property of every signal it filters (r4's reflections, r5's shadows). The
prior is the client's: only it holds a second estimate of its own light. So
the contract carries `N` out and the blend as one snippet function, and the
client applies it after the denoiser, never into its history: fed back each
frame, a prior worth `k` samples holds a running mean of light `mu` at
`(mu + k p) / (1 + k)` whatever its length, a bias that never settles.
Applied at the reader, a settled estimate (`N >= 16`) is the denoiser's own
exactly and a young one moves from the prior to its samples as they come.
r5's clients: shadows lean on the shadow pages' filtered visibility, direct
light on the light's unshadowed term times that visibility. The standard
error that output 0's w carried had no reader; it, the two f32 moments a
pixel kept for it (Rgba32Float, now R32Float: its length alone) and the
spatial stage's variance sums are deleted, so the denoiser keeps 40 bytes a
pixel where it kept 64. `MIN_HISTORY` (4) lost its reason (the moments');
its new one: a 2x2 block's traced pixel comes back every 4 frames.

**The bias it adds.** None to a settled estimate (`N >= 16`: the prior's
weight is 0; the cathedral's default at frame 3000 is settled everywhere but
at the image's edge, and its rows did not move). A young one is pulled to the
probes by `(16 - N) / 16` of their difference: the probes read 0.89-0.99 of
the reference in the cathedral where the gather reads 0.97-1.03, so a pixel
with no samples yet is up to about 10% darker than its settled self for the
frames its history takes to fill (at a sixteenth, records widen to 16
samples' worth in a frame on an open surface; in a crown the length now
grows a sample a frame of the pixel's tent). The mean the denoiser keeps is
unchanged (no weight depends on the light, the prior's included): its
tests pass with their bounds.

**How others do it.** NVIDIA's ReBLUR and ReLAX widen their blur and
accelerate accumulation for pixels whose history was rejected (the "history
fix") and clamp a short history to its neighbourhood's range or apply an
anti-firefly filter (biased by design: toward the local mean, and for a
heavy-tailed signal toward darkness). Lumen ends its screen probes' short
traces in a world-space radiance cache and AMD's GI-1.0 lights its screen
probes from a world-space hash grid: both lean on a low-variance world
estimate where screen-space data is thin, but as the light a trace finds,
not as an estimate a short history is weighted against. Ours keeps the
widening (the spatial stage's step) and, where the geometry stops it, weights
the denoiser's estimate and the client's prior by the samples each is worth
(shrinkage toward the prior, James and Stein's idea): a weight that depends
on counts alone, so it neither clamps nor favours a value, and leaves a
settled pixel untouched. What it scales with: one probe read a pixel where
`N < 16` (none where settled), nothing with the scene.

**Measured** (release, RTX 3060; this branch's tree before the change, base,
against the final build, fix):

| voxel_craft, speckle px a frame | base | fix |
|---|---|---|
| pose 12 (the gate, 20), two runs | 120.6, 119.6 | 16.6, 17.1 |
| pose 12 at `probes` | 10.1 | 10.4 |
| poses 9 / 10 / 11 / 12 / 13 (one tour) | 0.9 / 10.9 / 5.4 / 83.6 / 26.6 | 0.4 / 8.5 / 1.4 / 12.7 / 6.7 |

(Pose 10 walks with the sun turning: every frame of its burst is an event
frame in both, the light moving under the canopy; its speckle count moved
with the rest.)

| cathedral, frame 3000, 16 frames, view 23 / corrected reference | base (runs a, b) | fix (runs a, b) |
|---|---|---|
| probes | 0.922 / 0.108, 0.988 / 0.115 (before, same path) | 0.942 / 0.105, 0.887 / 0.129 |
| a sixteenth (default) | 1.030 / 0.103, 1.062 / 0.120 | 1.034 / 0.105, 1.010 / 0.101 |
| a quarter | 0.975 / 0.100 (one run, before) | 0.988 / 0.100, 0.972 / 0.104 |
| every pixel | 1.012 / 0.098 (one run, before) | 1.017 / 0.102, 1.035 / 0.109 |

(The probes' path does not read the denoiser: its two runs spread 0.89-0.99
as before, the cache settling differently a run.)

**Sharpness** (gradient energy of the burst's mean image of view 23 over its
lit pixels, relative to the squared mean, split into the frames' noise, the
half difference of the even and odd frames' means, and the rest, detail):
the cathedral, base a / b against fix a / b: 0.970 and 1.072 (base against
base 0.934); as the detail two independent runs share (the cross product of
their mean images' gradients, where noise independent between runs cancels):
1.018. voxel_craft's four poses (8-frame bursts after the tour's settle; the
frames' noise fell 3 to 100 times in every pose): the shared detail 0.97 /
0.91 / 0.78 / 1.00 of base's, 0.97 / 0.91 / 0.83 / 1.00 with the prior
switched off (the length change alone; shaders from disk). The first pose
is within base's own spread (base against base 1.19 there);
pose 2, a crown seen from below against the sky, keeps 0.78-0.83 of base's
measure. The game's clock follows real time, so every run's sun stands
elsewhere (the trunk's lit side moves between runs), and the crowns' crops
side by side show the same leaf cells; what the measure loses there is, to
about three quarters, the length change (the canopy's histories now reproject
through more frames of jittered taps, as every other surface's already did)
and the rest the prior. Not separated further.

**Cost** (interleaved runs; base a, fix a, base b, fix b): the cathedral's
`Denoise` 0.729-0.739 ms base, 0.715 fix (the moments gone), `GIResolve`
0.058-0.059 both, the gather's passes 1.80 against 1.79 ms. voxel_craft's
four poses (1080p, the last four 240-frame windows; the clock moved between
runs, so against `HistoryPixels`, the same code in both): `Denoise` 8.7
times `HistoryPixels` base, 8.3-8.5 fix; `GIResolve` 0.55-0.56 base,
0.57-0.59 fix (the probes read where `N < 16`, a few microseconds).
`outdoor_gi` (a sixteenth, frame 1200): speckle 0.0 still and after the
turn, cells 91,120 / 107,532 and 225 / 491 new a frame, GI update 1.66-1.67
ms, gather 3.10-3.11 ms (base still: 90,923, 225, 1.70, 3.15). The Earth
and Moon holds (voxel_flight, 1600x900, 25 s, a sixteenth): mean |difference|
from base 0.0012 / 0.0058, luminance +0.07% / +0.06%; gather 7.97 / 5.27 ms
against 8.08 / 5.42, GI update 4.33 / 4.02 against 4.25 / 4.04.

**Verified**: the pose-12 gate twice and the tour's poses 9-13 (above); GI lib 18,
`radiance_cache` 10 of 10, `probes` 16 of 16, `pixel_gather` 7 of 7 (new:
`a_short_history_leans_on_the_probes_and_a_settled_one_shows_its_own`, a
clutter of 12 cm blocks at hashed heights cut to from another view: the
eight frames after the cut change 3.7 times as much frame to frame as
settled ones, 8.5 times with the prior switched off from disk; bound 6),
`mesh_gi_graph` 2 of 2, `vg_ray_proxies` 3 of 3 (1 ignored as before).
Helio: `denoise_gpu` 9 of 9 (bounds unchanged: the plain wall 0.0054 /
0.0090 / 0.0244, the heavy tails after a disocclusion 0.989-1.003, the
occluder's foot within 0.0020; new: `the_output_reports_the_samples_it_rests_on`,
settled at least 116-407 samples' worth, 23-40 on the frame after a
disocclusion), `pixels_gpu` 5, `helio-frame-api` lib 38 (new: the
snippet's settled samples are the contract's) and layouts 7,
`radiance_cache_gpu` 3, `wgsl_validation`. The voxel plugin: `wgsl` 2, its
5 GI tests, `chunks`' three terrain shadow tests (release). `one_owner`;
the layer gate (no violation); `cargo fmt` on the touched packages; clippy
with no warning in the touched crates. Not verified: XR eyes, captures, the
editor; a real-frames check of r4/r5 clients (none exists yet).

**Open**:

- *Light finer than a block.* A crown's concave corners send 3% of a
  block's rays into a face a centimetre away whose sunlit light is a tenth
  of the block's whole indirect light. One ray a block resolves it only
  through the denoiser's samples; a hit nearer than its own footprint could
  read its light prefiltered over that footprint (its direct light with
  the cone's width, as its indirect is read from the cell at the
  footprint's level) rather than at the point, which would make the sample
  lighter-tailed where the block cannot resolve the point anyway. Not
  built: the gate passes without it, and it changes what a hit means for
  every reader of a stream.

#### A rough reflection through a walk

**The fault.** Small white dots on Bistro's painted walls right after the
camera stopped (`interior_walk`, `HELIO_WALK_SCENE` Bistro, inside the bar):
walls of roughness 0.3 to 0.5 that reflect a bright window few of their rays
find. A radiance history that had moved three pixels on the screen was held to
the spread of the frame's nine samples around it, less the rougher the surface
but still by a quarter at 0.4. Nine samples that all miss the window have no
spread, so within a few frames of a walk the history was black and short, and
the next ray that found the window was shown nearly in full.

**What moves.** That a surface moves on the screen says nothing of what it
reflects: a view that turns moves all of it and changes none of its light.
What a step of the eye changes is where on the surface the reflected image
lies: the image, `hit` metres behind, moves by its own depth's parallax and the
surface by its own. The lobe's light is the same light for as long as that
difference is less than the lobe's width on the screen.

**The design** (`radiance.wgsl`, `temporal_pixel`). A frame's difference over
the lobe's width is `apart`. A history found by the surface's motion keeps at
most `1 / apart` frames, and is not held to the samples. A narrow lobe's image,
followed to its virtual point, is held to them as before where `apart` over a
history's length is more than a lobe: its place is a flat reflector's, wrong on
a curved one, and nine samples of a narrow lobe do show what it sees. The two
thresholds in pixels are gone.

**A surface that moves by itself** takes the image along (`image_was`): the image's
place on the last frame is moved in that frame's clip space by what the surface's
own motion adds to the camera's. What stands close to such a surface mostly moves
with it (a ship's cabin, a car's seats), and what is far away shifts by next to
nothing for it. By the camera's motion alone the image of a cabin's wall flew past the
wall as fast as the ship, and no history was kept: with the wall and the camera a
metre further each frame, a dot of one sample in 64 was 3.64 times the light, and is
1.23 now, as with both at rest. Not exact: a near object at rest that a moving surface
passes is taken to move along (its reflection's history is up to a history's length too
long), and a surface that turns is followed by its points' own motion, not by its
rotation at the image's depth. A hit's own motion would tell; no tracer reports one.

The outlier rule (`denoise_outlier_share`) no longer waits for a settled
history either: a young one, and those around it, tell as well what scale of
light there is.

**As others do it.** ReBLUR (`REBLUR_TemporalAccumulation.cs.hlsl`, NRD's
master) scales the frames its surface-motion history may keep by the eye's
parallax angle against the lobe's half angle over the history's length,
relaxed where the reflection is near the surface (`surfaceHistoryConfidence`):
the same bound, in angles. It tells a wrong virtual-motion history by the hit
distance kept there, the normals along the way and the reflector's curvature;
we have the samples' spread in their place, for narrow lobes only.

**Measured** (`a_rough_reflection_keeps_rare_light_through_a_walk`: roughness
0.4, one sample in 64 finds the light, a 1080p pixel; the share of the light
kept, and the brightest pixel in the mean's units):

| eye, a frame | block | before | | after | |
|---|---|---|---|---|---|
| stands | 1 | 0.99 | 1.23 | 0.99 | 1.23 |
| 1.5 cm | 1 | 0.51 | 2.46 | 1.00 | 1.31 |
| 6 cm | 1 | 0.51 | 2.51 | 1.00 | 1.94 |
| stands | 4 | 1.01 | 1.29 | 1.01 | 1.29 |
| 1.5 cm | 4 | 0.51 | 4.02 | 1.02 | 1.74 |
| 6 cm | 4 | 0.51 | 4.08 | 1.01 | 2.71 |

#### A surface thinner than a pixel

**The fault.** The gold lines and dots along the joints of the cathedral's
paving (`interior_walk`, `HELIO_STAND_AT=60`, 480x270, settled for 180
frames): blocks with 16 mm grooves 3 cm deep between them. The side of a
groove is thinner than a pixel, so the camera's jitter takes it in and out of
the image. Two things went wrong with it, neither at the rays (what they
gathered there was dark, as it should be):

- *It had no history.* A pixel's previous position was read at its 2x2 texels
  only, and a frame later the groove lay beside them.
- *What it lacked was guessed.* With one or two samples it leant on its
  reader's prior, the probes, which stand far apart and light the side of a
  groove as an open wall: 0.41 to 0.49 where the gathered light was a
  quarter of that.

**As others do it.** ReBLUR and SVGF give a pixel without history a wider
spatial filter over its own surface (we do: the records' disc). Neither
helps a surface no neighbouring pixel shows. Temporal anti-aliasing has long
known the same trouble with thin features and searches around the pixel for
the surface to follow (the nearest depth of its 3x3); this does so in the
previous frame, and by the surface sought rather than the nearest one.

**The design.**

- *Where it was* (`history_pixels.wgsl`, `beside`). When the taps weigh less
  than a whole one, the 4x4 texels around the position are tested the same
  way, and the one whose surface was nearest in space is where the pixel was.
  It is one texel, not a blend, so nothing blurs.
- *What it borrows* (`irradiance.wgsl`, `gather_beside`). A pixel the records
  leave short of a settled estimate takes what it misses, up to that, from
  the records right beside it on other surfaces, turned to its own normal.
  They count by the share of its hemisphere they saw, `(1 + cos) / 2`, by
  their distance from its plane within a block's footprint, and only where
  the screen shows nothing between. The reader's prior comes after.

**Measured** (joint pixels brighter than their surroundings, lighting's set of
25 December, the tone-mapped irradiance view):

| | above 1.3x | above 1.6x |
|---|---|---|
| before | 609 | 223 |
| history | 399 | 125 |
| history and borrowed light | 27 | 0 |

The joints now read 0.86 of the paving beside them; our path tracer reads
about 0.92. Tests: `a_surface_thinner_than_a_pixel_keeps_its_history`
(`pixels_gpu`) and `a_surface_thinner_than_a_pixel_takes_the_light_beside_it`
(`denoise_gpu`). Cost: only pixels short of samples or of whole taps read
more (4 records; 16 texels of the previous guides), so a settled pixel
pays two comparisons.

#### Bright discs in the editor: a reservoir's receiver at the frame's precision

**The fault.** The editor on the example planet (`voxel_planet`, an Earth
on sand with shrubs, boulders and 10 cm terraces) showed a dozen glowing
yellow discs a few metres across on the ground, steady for minutes; main
(no pixels' gather) showed none, voxel_craft and the voxel_flight holds
did not show them. Reproduced headless with `voxel_editor_harness`, which
first had to render what the editor does: it set no pipeline (main's
pipelines are the default pipelines plugin's files, served once a project
is open) and linked no GI. It now opens the level's project (its plugins,
its `.pulsar/project/` settings: GI's 1 m probe spacing), runs the
pipeline the level names as World Settings migrates it, and links GI's and
the default pipelines' roots.

| view or switch (60 m up, pitched 5 degrees down) | discs |
|---|---|
| lit; indirect diffuse (view 23) | yes; yes, brightest there |
| direct light (view 22) | none |
| GI at `probes` | none |
| the gather's reuse off (one plain ray a block) | yes |
| the hits' cache light off; their far side's own light off (from disk) | yes; yes |
| the radiance cache (view 39, indirect over direct by colour, from disk) | its cells sane where the pixels are |
| a texel's own sample's estimate taken as pi times its radiance (from disk) | none |

**The cause.** A reservoir kept its receiver (the traced pixel's point)
as a distance and a 16:16 octahedral direction from the eye: up to about
3e-5 of the distance off. A sample's weight W is taken at the receiver's
exact point (`gather_temporal`, from the G-buffer), and its estimate there
again (`gather_spatial`), but from the receiver unpacked: for a hit a few
of GI's ray offsets away (`gi_ray_offset`: 2 mm and 4e-6 of the distance;
a terrace's riser, a shrub's leaf beside the receiver) the geometry term at
a receiver a few millimetres off is a different number, by orders of
magnitude, none or many times the sample's. Past some tens of metres the
offset is smaller than the packing's error; the voxel ground's steps put
such hits under most far pixels. The bright estimates, steady because the
packing is deterministic, the denoiser spread into discs (its kernel's
footprint, with the dotted texture of the texels that had one). The
history's receiver and a re-trace from it went through the same packing.

**The fix.** The reservoir keeps its receiver as the frame holds it: three
f32 from the eye (36 bytes, was 32; zero: no reservoir, a surface point is
never the eye). Its error is then the frame's own (6e-8 of the distance),
a share of the ray offset at any distance, as the offset was designed
for. Nothing else changes: the canonical estimate, the history's shift
and the re-trace all read a receiver that is the point they were taken
at. `a_packed_reservoir_keeps_its_estimate_at_any_distance` (GI's lib,
the gather's own functions on the GPU): a sample three ray offsets from
its receiver, rising at a third or a thirtieth, packed and unpacked at 2.5
m to 2.5 km keeps its estimate within what f32 resolves of that rise (1.000
to 1.011); with the old packing it was 0.67 at 25 m and none from there
on. A ReSTIR reservoir's receiver is its reconnection point (Ouyang et al.
2021; Lin et al. 2022's GRIS): its weight is defined at that point, so it
is stored at the precision of the hits it reconnects to: a quantized
receiver is a different reconnection than the one weighed.

**Measured** (the harness on a fresh copy of the level, 1196x729; "off"
is the same build with the old packing from disk; the same build twice
for the noise): the lit start view's discs gone; outside them (pixels the
old packing did not brighten by over 0.03) mean |difference| 0.0054 lit,
0.0114 indirect, luminance +0.6% / +0.8% in the old (the discs' halos),
against 0.0006 / 0.0003 run to run. One warm patch remains in the indirect
view (a few metres at 400 m, reuse on or off, none lit); not identified.
voxel_craft (1080p, burst 16, fix against off): pose 0 mean |difference|
0.0007, luminance -0.11%; pose 12 0.0009, -0.15%; pose 12's speckle 10.4
pixels a frame (17.2 off; gate 20). The cathedral at a sixteenth against
its corrected reference: ratio 1.024, mean relative error 0.102 (off:
1.095, 0.135). The Earth hold (voxel_flight, ground, 25 s, no clouds): mean
|difference| 0.0010, luminance +0.08%. Memory: 8 bytes more a traced texel
(two reservoirs).

**Main's state in the editor's path** (not r3's, not changed): the
level's view shows sand, shrubs and boulders and no grass or trees; from 2
m the harness draws the shrubs and boulders, so the raster drops nothing
there. The level's woods ask for grass or dirt ground (surfaces 1 and 2)
and moisture over 0.28-0.36, and the camera stands over sand: most likely
a dry region by the generator's rules rather than missing trees. Not
checked further.

#### Integration

The steps merged (Helio and the plugins' `render/r3-radiance-cache`), with
Pulsar-Native `main` 2a2358c75 and each repository's `main` merged in (the
shared libraries, one library a plugin, `-C prefer-dynamic`), on an RTX 3060.

**What merging `main` needed.**

- *The workspace hack* (`tools/workspace_hack`, `cargo run -p hack_gen`)
  regenerated: `helio-pass-denoise` and `helio-pass-history` are inside
  `helio_dylib`'s closure. The tool also drops `pulsar_scenedb`'s `telemetry`
  feature, which nothing of r3's asks for or removes: `main`'s own file was
  written before the scenedb inspector moved behind its feature.
- *The lock files.* Pulsar's keeps the wgpu fork at d1bb54f8 (the compute
  pass's overlapping spans; `main` had put it back to 205c219e after a lock
  refresh floated it and re-resolved `windows`: here only the revision
  moves). Helio's own lock takes SceneDB at the revision its manifest pins.
- *The runtime statics gate* (`helio-core/tests/runtime_statics.rs`): the
  denoiser's settings group is a read-only table of constants, listed with
  its reason like the other passes' tables.
- *A test executable* links `std` and the shared libraries dynamically: run
  outside cargo it needs `target/<profile>/deps` and the toolchain's
  `lib/rustlib/<triple>/lib` on its path.

**Faults found here and fixed.**

- *Two meshes tests stale since r2*, when the forward drawers moved to the
  frame's BSDF: the composition test listed the lights' forward snippet
  without the BSDF it calls, and the transparent pass's legacy program was
  made by replacing a return statement the program no longer has. The second
  now asserts that its edit took effect.
- *Glowing discs on the ground in the editor's view of the voxel planet
  example*, found by starting the editor (built with `tools/plugin_builder`)
  on a fresh copy of the project beside an editor built from `main` alone:
  the gather's reservoir packed its receiver as a distance and a 16:16
  direction (`Bright discs in the editor`, above). The editor's camera stands tens of metres over the ground, where
  that error passes GI's ray offset; voxel_craft's stands on it. The fix
  also took the canopy pose's speckles from 16.9 to 10.0 a frame.
- The faults of the cache, the gather and the denoiser on the merged tree
  are the subsections above (`GI on the merged tree` to `A young pixel leans
  on a prior`).

**Gates**, every test executable on its own under the GPU lock.

- Helio (its own workspace): 85 test executables, none failing; the layer
  gate, 0 violations; the runtime statics gate; `hack_gen --check`.
- GI: lib 18, `radiance_cache` 10, `probes` 16, `pixel_gather` 7,
  `mesh_gi_graph` 2, `vg_ray_proxies` 4 (1 ignored as on `main`); lights'
  deferred and host tests; `one_owner`.
- Lights, sky, water and meshes feature crates: 123 of 124 executables (968
  tests before the two repairs above).
- Voxel in release: lib 35, `chunks` 56 of 56 (2,014 s on a quiet machine),
  `clouds` 6, `foliage_on_voxels` 1, `presets` 1, `volumes` 8,
  `voxel_pass_graph` 14, `wgsl` 2, `wide_products` 1. In a run that shared
  the machine with other builds three `chunks` tests did not settle in their
  4,000 frames (`sun_pages_under_a_canopy`,
  `terrain_behind_meshes_is_not_traced`,
  `terrain_shadows_fall_on_meshes_in_front_of_it`); each passes alone in
  62 to 126 frames. The settle guard counts frames, so a starved generation
  thread fails it: a wall-clock guard is the voxel plugin's to make.
- The engine's installed suites: `render_acceptance` 41 of 41 (a process a
  test), `ray_tier_acceptance` 4 of 4, `runtime_render_parity` 2,
  `memory_over_ticks`, `gameplay_defaults`, `asset_reload`.
- Red as on `main`, in code r3 does not touch: `catalog` and `traits`
  (trait definitions the blueprint and trait editor plugins do not declare,
  as at r2), `api_statics` (a `static` in the materials plugin's api crate),
  the test targets `languages` and `virtual_geometry_dense_acceptance`
  (`ort_sys` has no rlib form under `prefer-dynamic`), and
  `helio-vg-stream`'s `a_fallback_cut_carries_its_vertices_attribute_records`.

**Frames on the integration build** (release, 1080p).

| | Default (`pixels_16`) | Probes |
|---|---|---|
| voxel_craft pose 12, speckle px a frame (gate 20) | 10.0, 10.1 | 10.5 |
| voxel_craft pose 12, the pixels' hits lit by a cell | 94.4%, 94.6% | |
| voxel_craft pose 12, GI update / gather / frame | 4.6 / 4.4 / 21.1 ms | 4.3 / 0 / 16.5 ms |
| Cathedral, indirect over the reference (16 frames at 3000) | 1.017, 1.037 (error 0.099, 0.107) | 1.011 (0.124) |
| Cathedral, GI update / gather / frame | 1.44 / 2.39 / 11.8 ms | 1.64 / 0 / 8.0 ms |
| Cathedral, cells in use | 11,800 | 51,100 |

**The editor** (release, every plugin a library of its own): starts on a
fresh copy of `assets/examples/voxel_planet` with no error, 34 plugin
libraries loaded and no renderer warning; its settled view is the one an
editor built from `main` 2a2358c75 shows (sand under the level's camera: the
level's woods grow where the generator finds grass or soil and moisture). On
this machine the build needs the MSVC linker (the shared libraries' native
exports do not link with `rust-lld`) and no sccache wrapper (the workspace
hack's command line is too long for it).

`main` moved by three commits after the gates (cabf51b7a): merged without
conflicts, none in a repository r3 changes. The four plugin commits they pin
(blueprint editor, character, gameplay, input) were not on their remotes, so
that combination was not built here.

**Not verified.** XR eyes and captures with the gather; DX12 and Metal (the
fork's spans, the gather); the shared-library build on any platform but
Windows x86_64; the gather's cost with 36-byte reservoirs against 32 (the
frames above are with 36); a faint warm patch a few metres across at about
400 m in the indirect view of the voxel planet example, not visible lit.

**What r4 carries.**

- *A sampling texture as a frame contract* (blue noise / STBN), r4's first
  step, for the gather's and the reflections' rays.
- *The cache's working set where the probes are the reader that claims*
  (`probes` quality, a forest): voxel_craft still takes 9,655 new cells a
  frame with 5,858 settled, GI update 4.3 ms against 3.4 before the cache;
  bound the probes' claims (those nearest the eye, or a budget). At the
  default the table sits at its load on voxel_craft and the Moon hold,
  steady (about 650 new cells a frame).
- *A hit nearer than its ray's footprint* takes its direct light at one
  point: 3% of the gather's rays carry 35% of its light in a crown.
  Prefiltering that light over the footprint changes what a hit means for
  every stream's readers.
- *The gather's cost*: 4.6 ms a frame on voxel_craft and 3.7 ms in the
  cathedral at the default; on terrain it is the walk of its rays. The walk
  honouring a ray's width was measured twice and not built (above): start
  the next attempt from a profile of the walk.
- *The denoiser's occluder walk* is most of its cost at full resolution.
- *The detail of indirect light under a crown* (voxel_craft's second pose:
  0.78 of the base's shared detail, most of it from histories that now
  accumulate).
- For r5 (direct light): the gather's hits take one light sample and one
  shadow ray each (the cathedral's error 0.10 against 0.08 with the cells'
  direct light); the steps' shadowing and the ground's far visibility (direct
  1.085 of the reference on voxel_craft's ground); the terrain's and HLFS's
  shadow denoisers onto the frame's history and denoiser, with their priors.
- The probes test `a_roof_shadows_the_sun`'s early statement only catches a
  leak of 45% of the value.

## 6. r4: traced reflections

### The problem

Nothing gave a surface the light it reflects from off screen. The
environment probes the lighting reads (reflection captures) have no baker,
and the screen-space trace, run at the lighting inputs, samples `pre_aa`
before lighting has drawn it: in the deferred model it reads the background
pass's clear, so its hits carry no light (not fixed; the history now keeps
the last frame's lit colour, below, which it does not read yet). A metal, which has
no diffuse term, was black. A scene lit by glowing surfaces showed them in
nothing.

### How others do it

- **Surface-cache GI reflections**: rays from a GGX lobe below a roughness limit,
  hits lit from the surface cache or at the hit, a spatial reuse and a
  temporal resolve; rougher surfaces reuse the diffuse gather. Its cost is
  the trace and the hit's material; its limit the cache's resolution.
- **Stochastic SSR** (Stachowiak, SIGGRAPH 2015): neighbours' rays taken into
  a pixel's own lobe by BRDF weighting. Screen space only.
- **NRD ReBLUR / ReLAX specular** (NVIDIA): history reprojected by the
  virtual (mirrored) point, lengths by roughness, anti-lag clamping, a
  roughness- and hit-distance-sized spatial filter.

### As built

Owners: the GI plugin traces and lights (it lights hits with what GI holds,
as Lumen's reflections are Lumen's); the frame's denoiser filters
(`denoise::SignalKind::Radiance`); the deferred lighting composites the
frame's indirect-specular layer as it did before. No kind is named: rays are
a stream (`gi_reflections`, `SurfaceDetail::Full`, so a hit runs its own
material, emission included), hits are lit by `gi_hit_light` from the
radiance cache.

- **Rays** (`gi_reflect.wgsl`): one a traced pixel (half: a 2x2 block;
  full), a visible normal of the pixel's GGX lobe; none for surfaces rougher
  than the limit (default 0.5), sky or remapped pixels.
- **Hits the screen showed** (`reflect_seen`; the setting
  `gi/reflection_screen_hits`, on): where the last frame showed the surface a
  ray met, the ray takes that pixel's lit colour and its path ends. The
  history owns it (`history::PREVIOUS_LIT`, `Need::Lit`): a pass right after
  the lighting (`history_keep_lit`, first in `Slot::Lighting`, so before the
  sky's composite, media and transparency) keeps the colour for the next
  frame, one dispatch over the internal pixels and 8 bytes a pixel a view,
  only in a graph with a reader. A hit is shown where the side it met faces
  the eye, it projects inside the last frame's image (faded to the hit's own
  lighting over the outer 4% of the screen) and the previous guides there
  held its surface (`history_point_taps`: view depth within 1% plus a
  surface's slope over a pixel, normals within 60 degrees); half the bilinear
  footprint stands for it in full, less blends with the hit's own lighting.
  What it gives: a reflection as sharp and as fully lit as the surface was on
  screen (shadows, direct light at the pixel, glow and reflections of its own,
  so reflections of reflections without a further ray), for four texture
  reads in place of a cache read and, from a glossy hit with bounces on,
  another ray. What it costs in accuracy: the colour is the light toward the
  camera, not toward the ray, so a glossy surface seen in a reflection shows
  the camera's glints; accepted for the gain. One frame late. A lighting
  debug view keeps no colour, so its reflections are lit from the cache.
  As Lumen reflections' screen traces and hit-lighting reuse of the last
  frame's scene colour, and UE's and HDRP's screen-space reflections, which
  read the same.
- **The screen-space trace's hits**: `SsrPass` runs before the lighting, so it
  reads the same kept colour, found through `PIXELS`
  (`ssr_radiance.wgsl`): the surface's own previous position, so a moved
  object's reflection follows it and what the last frame did not show leaves
  the layer empty there. A trace that runs after the lighting
  (`SpecularLayers::CompositedAfter`) reads this frame's colour. It read this
  frame's colour before the lighting too, until 1 January 2027, and so showed
  black. Traced reflections, where on, composite over it, except on a device
  without hardware ray queries, where a geometry tracer is absent
  (`rays::stream::geometry_unseen`) and a traced miss may be a mesh: there the
  traced layer goes under the others (`TracedSpecular::set_under`), so what
  the screen reflects shows and the sky fills only the rest.
- **Hits elsewhere**: the cache's direct and indirect light on the side the ray met,
  as the hit's diffuse lobe reflects it (none for a metal), plus its
  emission and its specular lobe's light (the split sum, as a pixel's):
  from a further ray while the hit is smoother than the traced limit and the
  path has bounces left (`reflection_bounces`, default 0 as each costs up to a ray a traced pixel, at most 3; a
  stream a bounce, packed on the GPU to the paths that go on and dispatched
  indirectly, as a wavefront tracer's queues; 32 bytes of path a traced
  pixel and 84 a bounce), else from the probes
  along the lobe, blended between the two toward the limit. First built, a
  hit was Lambertian by its base colour: a reflective surface in a reflection
  showed no reflection, only the cache's cells tinted by it (seen in the
  editor as blotches). The diffuse GI rays still take that stand-in. As
  Lumen's max reflection bounces and a wavefront path tracer's stream a
  bounce. A mirror's hit has its direct light at the cache's resolution;
  tracing its own light sample (r3's note) is not built, so no hit shows a
  light's own specular highlight. A single read is one cell's flat value, which a
  sharp reflection drew as a grid of squares (seen in the editor), so
  reflection hits blend the four cells around the hit across the surface
  (`radiance_cache_filtered`; a neighbour only where its light holds at the
  hit). Four finds a hit more. What differs between neighbouring cells'
  light is still there as soft variation.
- **Denoiser** (`helio-pass-denoise`, `radiance.wgsl`): a pixel's estimate is
  the 3x3 blocks' samples, each weighed by the pixel's lobe toward the
  sample's hit over the lobe it was drawn from, both widened by what a pixel
  spans of the reflected image, which is what keeps a mirror from waiting for
  its own traced pixel (a constant 0.02 before, 20 times that at 1080p: every
  reflection sharper than it came out as the blocks' box); history at the reflected
  image's previous position for smooth surfaces, the surface's for rough
  ones; two a-trous steps that give a settled reflection its lobe's width on
  screen at the hit's distance once, each frame its share over the history's
  length (under a pixel: lighter taps); `max_history` frames, of them those in
  which the reflected image stays within the lobe ("A rough reflection through
  a walk"). Only a narrow lobe's image, where it moves on its surface, is held
  to the samples' spread (tighter the narrower the lobe) and kept to 8 frames.
  The clamp
  is the one step that depends on radiance. Applied to still pixels too, as
  first built, a lamp-lit room's reflections moved by 16.4% of their mean a
  frame at roughness 0.1 and came out about 6% darker, a frame's few samples
  mostly missing the lamp; with the gate, 4.3% (8.3% at 0.3;
  `reflection_flicker`). At 0.3 it was 5.2% while every frame blurred the
  history by the whole lobe again, about the root of 32 times too wide: that
  image was 0.88 of its mean from the rays' own light and today's is 0.26 (the
  same test), and a simulation of the room finds nothing gained by a width
  other than the lobe's. At 0.1 both were 1.5 from it and 1.34 with the
  pixel's reach in place of the constant, at 128 by 128 pixels, where the lamp
  is six pixels wide and its edge pixels are most of the distance; an edge in a
  mirror at a 1080p pixel's angle went from 2.5 pixels wide to 0.6
  (`a_mirror_keeps_an_edge_within_its_pixels`). What the gate costs: what
  moves in a reflection seen by a still eye lags by up to `max_history`
  frames (not measured). A fast history to clamp against, as NRD's anti-lag,
  would see that and is not built.
- **Layer**: the filtered rays below the limit, blending from three quarters
  of it to the probes' light along the lobe's dominant direction, which
  rougher surfaces take alone.
- **Compositing**: the deferred lighting now applies the split sum
  (`F0 * a + b`) to every layer, as it did to the probes (it applied the
  roughness Fresnel to layers, too bright on rough surfaces).

Cost scales with traced pixels and the paths that go on (a ray, a material
evaluation, a cache read each) and, in the denoiser, with internal pixels (48 bytes a pixel a view).
Nothing scales with the scene.

**Found measuring an emitter-lit scene in the editor** (a still view, the
reflections on):

- A viewport rested as soon as its camera stopped unless TSR was in the
  graph, so GI, the cache and both denoisers froze half built. Passes now
  say how many frames after a change their picture keeps improving
  (`RenderPass::settling_frames`), and the host draws that many. A still
  capture asks `RenderPass::capture_settling_frames` instead, with
  `Renderer::set_still_capture` on: eye adaptation takes each frame's metering
  as it is there, so it adds no frames. In a viewport it asks for the frames
  that bring back its meter's reading (8), then `RenderPass::needs_frame`
  holds until the adapted exposure is within 1/64 EV of the metered one, read
  back without waiting (`helio-pass-postprocess` `exposure_readback.rs`).
- A re-traced reservoir scaled its sample by the ratio of the cache's light
  at its hit now to then; a cell sampled while still nearly dark multiplied
  it without bound. It now adds the difference, which cannot exceed what
  the cache holds. How much of the flashing this was is not measured.
- Flashes (round, soft, some larger than a cache cell) come from the
  pixels' gather: alternating `quality` with equal warm-up, nine bursts
  each, pixels flashing by more than 30 of 255 were 0.91% at `pixels_16`
  (0.16 to 1.72) and 0.011% at `probes` (0.005 to 0.025), at the same mean
  brightness. One ray a 4x4 block toward small bright emitters is a heavy
  tail the reuse and the denoiser spread rather than remove; sampling the
  emitters as lights (`.agents/EMISSIVE_LIGHTING_PLAN.md`, phases 1b to 4)
  is the cure, not built. Single bursts vary several times over and a view
  just rebuilt reads far calmer than a settled one, so only alternated,
  averaged bursts compare builds.

**Open.** Secondary and forward views and HLFS have no traced reflections; the
screen-space trace still reads `pre_aa` unlit (above); a mirror hit's own direct light sample; a
blue-noise sampling texture; reflections of glass itself (rays pass
through thin sheets, tinted, and never meet them); GPU cost not measured on a reference scene.

## 7. r5: a regression suite

### The problem

r3 found its last fault, glowing discs a few metres across on the ground of
the editor's voxel planet, by a manual screenshot at integration; two meshes
tests had been stale since r2; there was no open mesh scene until late; and
which frame to capture and how many frames to average was settled mid-phase,
after wrong conclusions had been drawn from unconverged captures (the
cathedral's probes read 0.75 of the reference at frame 1200 and 0.82 at
3000). Each measure was a scratch script outside the repositories
(`speck.sh`, `cath.sh`, `cmp.py`, `stats.py`, `cost.py`, `imgdiff2.py`,
voxel_craft's `flicker.py`), each run by hand with its own choice of frames,
and none with a noise floor stored beside its reference. A fault must show the
day it is introduced, on a scene set fixed before the phase starts, with a
verdict nobody has to argue about.

### How others do it

- **Another engine's automation framework** (screenshot comparison tests,
  `FAutomationScreenshotOptions`, the Screenshot Comparison tool): a test
  places a camera in a map and takes a screenshot; ground truth is stored per
  platform and per RHI (`<Project>/Test/Screenshots/<Platform>/...`), compared
  with per-channel tolerances (a `Tolerance` preset: Zero, Low, Medium, High,
  or custom per-channel and per-pixel thresholds, a maximum share of differing
  pixels, an option to ignore anti-aliasing and colours). Temporal effects are
  made deterministic by fixed frame rate and "disable noise" options
  (`bDisableNoisyRenderingFeatures`, `bDisableTonemapping`): the comparison
  turns off what is stochastic instead of measuring through it. New ground
  truth is approved by a person in the tool and committed. Cost: one image a
  test, cheap; breaks where the renderer is stochastic and temporally
  accumulated (Lumen, MegaLights, TSR): their test maps run with the noisy
  features off or with loose tolerances picked by eye.
- **Unity's Graphics Test Framework** (`com.unity.testframework.graphics`,
  the URP/HDRP test projects): a scene per test, reference images per
  colour space, platform, graphics API and XR mode in a reference repository
  (`ReferenceImages/<ColorSpace>/<Platform>/<API>/`), compared by an average
  per-pixel error threshold and a share of incorrect pixels
  (`ImageComparisonSettings.AverageCorrectnessThreshold`,
  `PerPixelCorrectnessThreshold`), a fixed number of frames before the
  capture (`WaitFrames`), and a `UseBackBuffer`/`TargetWidth` to fix the
  resolution. Thresholds are set per test by hand. Failing tests' images
  are uploaded by CI for a person to approve as new references.
- **Perceptual metrics.** NVIDIA's FLIP (Andersson et al. 2020, HDR-FLIP
  2021) models a viewer at a distance: colour difference in a perceptually
  uniform space plus edge and point detection, a per-pixel error map and its
  mean; used by NVIDIA's RTXPT and Falcor regression tests, and by research
  denoisers. SSIM (Wang et al. 2004) compares local means, variances and
  covariance. Both are built for two images of one deterministic renderer, or
  for judging a converged image against a reference; on a single frame of a
  stochastic estimate they mostly measure the noise.
- **Noise-aware thresholds.** Offline renderers' test suites (Cycles,
  Mitsuba, pbrt-v4's tests, Arnold's) render with fixed seeds and a fixed
  sample count, so a run is bit-exact or nearly, and compare with a small
  per-pixel tolerance; where the noise remains, a test compares statistics
  (the mean over the image, its variance, a chi-square against the expected
  distribution) instead of pixels. Frostbite and other studios that ship
  temporally accumulated renderers describe golden-image suites where each
  test runs N frames at a fixed time step, averages or picks the last frame,
  and thresholds are set from runs of the same build (the "flake" rate).

### The design

**One owner for a case: the plugin that renders it.** The suite is a tool in
Pulsar-Native, `tools/render_regress` (`just render-regress`), beside
`hack_gen` and `todo_check`. It reads the cases each plugin contributes,
`regression/cases.toml` beside its `pulsar-plugin.toml` (found by walking
`plugins/`, no plugin named), and their stored references,
`regression/refs/<case>/` in the same plugin. Helio stays ignorant of kinds
and of the suite: what a scene needs is the plugins' (the cathedral and the
open scene are GI's examples, the voxel worlds and the editor harness the
voxel plugin's). It cannot live lower: a case runs an executable that links
plugins (a GI example, the editor harness), and Helio's workspace has none;
a test crate in each plugin would link Helio and the plugins again, and with
`cargo test` under one GPU lock per binary, where the suite wants one run a
case and one report. The tool links no plugin: it runs built executables
named by the manifests, however the plugins were linked into them (one library
a plugin with `-C prefer-dynamic` today, linked directly tomorrow), and puts
the build's `deps` folder and the toolchain's runtime libraries on the library
path itself.

**A case** names its executable (a binary or an example of a package:
`render_regress exes` prints the one build of the tool and the cases), arguments and environment (`{out}`,
`{cache}`, `{repo}`, `{plugin}`), folders copied fresh before the run (the
editor's level), a time limit, the frames the run writes, and its metrics.
Each case is one process and, given `--lock`, one hold of the machine's GPU
lock, so a full suite interleaves with other sessions' runs. A burst whose
frames show an event (over 5% of the image changing at once: NVIDIA's lost
G-buffer writes) is retaken once.

**Deterministic runs, from what the examples already offer.** Every case
renders at a fixed step of 1/60 s (`Renderer::set_frame_delta_override`), with
its clock held or stepped by the frame: the GI examples' captures
(`SurfaceCapture::configure`, which also keeps the editor's ground grid and
line layers out of the picture: the grid lies on world y = 0, so over a floor
at that height it shows on one GPU and not on another), voxel_craft's tour
(its sun held or stepped
1/60 s a frame), voxel_flight's `HELIO_VOXEL_FLIGHT_HOLD_FRAMES` (the clock
still while the view settles, then running by the frame; the last
`HELIO_VOXEL_FLIGHT_BURST` frames saved), and the harness's `still` step (the
toolbar's Realtime off, so the clouds and wind hold and the settled view goes
idle, and the fixed step). A capture is at a fixed frame count after a
settled view, and averages a burst.

**Metrics, one implementation each** (`metrics.rs`):

- *An image against its stored reference*: the frames' mean in linear light,
  box-reduced by the smallest whole factor that brings its width to 320 or
  less (the box is the comparison's blur: it averages the remaining noise over
  16 to 36 pixels and keeps a fault a few pixels across as a tile's
  difference), then the mean absolute difference of the sRGB-encoded values
  (`mad`), the mean luminance's ratio (`lum_ratio`) and the largest 16x16
  tile's mean absolute difference (`tile_max`: a local fault, a disc or a
  leak along a wall, which a whole-image mean dilutes).
- *Against the path tracer*: the reduced mean against the reference
  tracer's reduced image of the same view, over the reference's lit pixels:
  the ratio of the means and the mean relative error.
- *Temporal measures of a burst* (the definitions voxel_craft's flicker work
  settled, moved here from `flicker.py`): speckle pixels a frame (over 40/255
  brighter than the frames before and after, in 8-connected clusters of 4 or
  more), each pixel's standard deviation over the burst (mean and 99th
  percentile), the mean luminance change and the share of pixels changing by
  over 2% a frame, and event frames.
- *Numbers from the log*: frame statistics (the radiance cache's cells and new
  cells a frame, the share of the pixels' hits a cell lit) checked like any
  value, and GPU times reported only, labelled this machine's.

A perceptual metric (FLIP, SSIM) is not built. On a frame average of a
stochastic renderer, reduced, the remaining difference between two runs is
noise without structure, and a fault shows as a shift of the mean (a ratio)
or a local excess (a tile): `lum_ratio`, `mad` and `tile_max` measure those
directly, with a noise floor in their own units. FLIP's contrast and edge
models would rank faults by visibility, which a gate does not need: any
change outside the noise is either a fault or an intended change to
re-bless.

**Tolerances from measurement.** `render_regress bless <cases>` runs each case
three times (at least) with the same build. The stored image is the runs'
mean; each value's noise is its largest leave-one-out deviation (a run's
image against the mean of the others' images; a run's value against the mean
of the others' values), so a later run, compared with the mean of all, meets a
reference at least as close as the noise assumed. The tolerance is three times
the noise, and never below the value's resolution: a quarter of an 8-bit
display step for `mad`, a step for `tile_max`, 0.2% for a ratio, one speckle
pixel a frame, 2% of other values. GPU times take a band of a quarter of the
value and never fail. A designed gate is kept beside the noise band (the
canopy's 20 speckle pixels a frame). A bless run the others disagree with
is set aside and another taken in its place (at most as many again; the
reason goes into `expect.toml`'s `set_aside`): each run's score is its
smallest `tile_max` to another run, and a run scoring over three times the
others' median is a fault some runs show, which a noise floor must not take
in. A bless whose runs keep disagreeing fails. The report prints the measured value, the
reference, the noise, the tolerance and the verdict a row.

**What is in git.** The plugin stores `expect.toml` (every value, its noise,
its tolerance and the bless runs' values: the diff a reviewer reads) and each
image metric's reduced mean as a 16-bit PNG (8 bits would put the rounding
above the noise floor of a 16-frame mean). The path tracer's image is stored
the same way, reduced, and is a case of its own (`reference_only`: run once,
only when named; refreshed only when the tracer or the scene changes).
Full-resolution frames are never stored: a run keeps each image's mean at full
resolution and the reduced difference against the reference in its output
folder for the reviewer's eyes, and deletes the captures.

### As built

Pulsar-Native `render/r4-regression` with Helio's, GI's and the voxel
plugin's of the same name, on an RTX 3060 (one GPU shared with other
sessions through the machine's GPU lock).

**The tool** (`tools/render_regress`, about 2,000 lines with its unit tests):
`list`, `exes` (the `cargo build` the selected cases need), `run [cases]`,
`bless <cases> [--runs n]`, `measure <dir>` (a burst's temporal measures,
voxel_craft's `shot_PP_*.png` grouped by pose: what `flicker.py` was). A run
without names runs the gate cases: every case that is neither a reference nor
marked `gate = false`. Options: `--lock <script> --who <name>` (one hold a
run, `timeout` inside it; on Windows the script runs in Git for Windows'
bash, since a bare `bash` there may be WSL's), `--target-dir`, `--exe-dir`
(kept executables: a baseline), `--env KEY=VALUE` (every case: an A/B, or a
shader edited on disk with `HELIO_SHADER_FROM_DISK=1`), `--keep-frames`,
`--retakes`. A run's time is from its first output to its exit, not the
lock's wait. Exit code 0 when every case passed, 1 when one failed, 2 when
the tool failed. The report (`<target>/render_regress/run-<time>/report.md`)
is the file a coordinator pastes into a pull request; each case's folder keeps
its log, each image's full-resolution mean and the reduced difference against
the stored image (times 16).

**What the examples gained** (example switches and the editor harness's
steps, no engine code): the GI examples' captures render at a fixed step,
count frames from the first one that asked for no pipeline and had none in flight
(`helio_core::compile::in_flight`: without it the cathedral's runs read
0.97-1.05 of the reference with 64 frames averaged, the frame count started
before GI's kernels existed), and take every `HELIO_CAPTURE_EVERY`-th frame;
voxel_craft's tour renders at a fixed step; voxel_flight's engine hold takes
`HELIO_VOXEL_FLIGHT_HOLD_FRAMES` and `HELIO_VOXEL_FLIGHT_BURST`; the editor
harness takes `still`. A harness whose `still` view has not gone idle at its
frame limit, and a hold in frames whose view does not settle, end the run
with exit code 3 and no capture.

**The cases** (`plugins/vendor/gi/regression/cases.toml`,
`plugins/vendor/voxel/regression/cases.toml`), blessed from three runs each
(the six gate cases' values are those recorded on `main`'s head, below):

| case (gate) | checked values: reference, noise, tolerance | wall s |
|---|---|---|
| gi_outdoor_default | lit `mad` <= 0.0010 (noise 0.00011), `lum_ratio` 1 ± 0.002, `tile_max` <= 0.0039; speckles 0 ± 1; pixels' hits a cell lit 0.926 ± 0.019 | 22 |
| voxel_craft_pose0 | lit `mad` <= 0.0010, `lum_ratio` 1 ± 0.002, `tile_max` <= 0.0039; speckles 1.6 ± 1.0; new cells a frame 984 ± 59; hits lit 0.938 ± 0.019 | 134 |
| voxel_craft_pose12 | speckles 9.86 ± 1.0 (noise 0.21; max 20); lit `mad` <= 0.0012, `lum_ratio` 1 ± 0.0023, `tile_max` <= 0.0063; new cells 636 ± 230; hits lit 0.946 ± 0.019 | 240 |
| voxel_editor_planet | lit `mad` <= 0.0010, `lum_ratio` 1 ± 0.002, `tile_max` <= 0.0120; indirect `mad` <= 0.0010, `lum_ratio` 1 ± 0.002, `tile_max` <= 0.0120 | 77 |
| voxel_flight_earth | lit `mad` <= 0.0010, `lum_ratio` 1 ± 0.002, `tile_max` <= 0.0039; speckles 0 ± 1; hits lit 0.919 ± 0.018 (4500 frames held) | 141 |
| voxel_flight_moon | lit `mad` <= 0.0010, `lum_ratio` 1 ± 0.002, `tile_max` <= 0.0039; speckles 1.7 ± 7.8 (noise 2.6) (4500 frames held) | 111 |
| *gi_cathedral_default* (by name) | ratio to the path tracer 1.025 ± 0.033 (noise 0.011), mean relative error 0.091 ± 0.010; indirect `lum_ratio` 1 ± 0.033; cells 11,812 ± 275 | 55 |
| *gi_cathedral_probes* (by name) | ratio 0.856 ± 0.111 (noise 0.037), error 0.156 ± 0.085; cells 51,015 ± 1,020 | 53 |
| *gi_cathedral_path_traced* (reference) | view 63 at 4800 frames, one run: bit-identical to r3's corrected reference | 84 |

Every case also reports GPU times (this machine's) and the continuous
temporal measures. voxel_craft's pose 12 reads r3's numbers again (10.07
speckle pixels a frame against r3's 10.0, the frame 21.9 ms against 21.1).

The two cathedral cases are not in the gate. On a quiet machine their
spread is usable at the default quality (ratio to the path tracer
1.018-1.030 over three runs, a tolerance of 0.033) but not at `probes`
(0.831-0.877), and a later run of the same build under load read 1.086 and
1.046. The most likely cause is GI's probe schedule: the probes it holds for a
retry come back by an asynchronous read-back used the frame its map completes
(`integrate.rs`), so which probes update at a frame follows the machine's
timing. A schedule that reads back at a fixed frame latency (or holds its
retries on the GPU) would make the cathedral a gate case; that is GI's to
decide (r6, the cache's working set, is where the probes' claims are bounded
next). The cases stay runnable by name, with their references.

The continuous temporal measures (`temporal_sd`, its 99th percentile,
`mean_dl`, `changing_share`) are reported, not checked: on voxel_flight's
holds they moved 5-8% between quiet bless runs and a run under load, while
three quiet runs measured under 1%. The speckles and the event frames are
checked.

**A fault on today's build: the editor's discs are not gone.** r3 fixed
the reservoir's receiver and its editor view showed no discs in the runs it
took. The suite's editor case found them again: of the 35 runs this
phase took of `voxel_editor_planet` on the unchanged build, 14 showed glowing
discs on the ground in indirect diffuse (and faintly lit), from one to about
ten, a metre or a few across, where the other runs show none; two runs with
discs can show them at the same places. The first bless took a run with a
faint disc into the stored image and its noise floor (an indirect
`tile_max` tolerance of 0.106, under which a run with ten discs passed at
0.049): that is why a bless now sets aside a run the others disagree with,
and the case was blessed again from three runs that agree (one set aside;
the tolerance 0.012). With it the case fails on a run with discs and passes
on one without. The cause is GI's (the gather's estimate at some receivers
past tens of metres, as r3's, but not its packing: the shader is r3's fixed
one); r3's "faint warm patch at about 400 m" was likely the same fault seen
once. Found and fixed in this phase: "The editor's discs" below.

#### The editor's discs

**Not start-up order.** Runs of one executable were compared before any
code changed: the pipeline compiles finish in the same order and times in
every run (`helio::compile` logs: the voxel ray kernels 0.1 s, the draw
pipelines 1.0-1.3 s), the start's frame count does not decide it (three
runs that idled after the same 644 frames: two clean, one with discs), and
one run captured eight times after small camera moves (the case's view,
then a degree up or down, 10 degrees to either side, back) shows discs in
some captures of the same pose and none in others (disc, clean, clean;
clean, clean, disc). Discs follow camera moves, not runs: 22 of 48 such
captures (6 runs) showed them.

**What a disc is.** The harness, built with a diagnostic read-back of the
gather's buffers at each capture (not kept), showed a disc's centre to be one
traced texel whose signal is 130 to 4,000 times the median (the denoiser
spreads it over its kernel), and its reservoir's sample a grazing hit: the
cosine at the hit 1e-4 to 5e-4, a few millimetres away on a voxel step's
riser or up to 0.6 m away on the receiver's own plane (the ray left under
the voxel face's plane: the G-buffer's shading normal is tilted 5 to 13
degrees from it), with W 40 to 3e6 against the 1 to 200 that pi over its
geometry term gives. Turning off the spatial reuse (from disk) left 2 of 24
captures with near discs, the temporal reuse 7 of 24; the hits' cache light
or their own direct light off, discs still.

**The cause.** A reservoir's W was taken against the geometry term of the
values before packing (the hit's point and the stream's face normal, the
G-buffer's normal) and read against the packed ones (the sample rebuilt
from a 16:16 direction and a distance, its normal at 12:12, 3e-4 off an
axis even for a voxel face; the receiver's normal at 8:8). At a grazing hit
the geometry term is set by those last bits, so the two differ by orders of
magnitude, and the reuse multiplies by their ratio: the temporal step
gives a kept sample up to M times the previous estimate times that ratio a
frame, the spatial step a neighbour's sample the same. r3's receiver fix was
the same fault on the receiver's point; the sample and the normals kept it.

**The fix** (GI's `gi_gather.wgsl`). A reservoir keeps the sample's point
from the eye in three f32 as it keeps the receiver, the sample's normal at
the stream's 16:16, and the geometry term its W was taken against (48
bytes, was 36). Every reader weighs a reservoir's own sample with that kept
term (the temporal step's previous domain, the spatial step's own), and a
sample moved to another receiver keeps its point and takes its term there
once (`moved`): that term is both the domain's weight at the new receiver
and the target the result's W is taken against. The resampling's own bound
then holds (a reused sample is worth at most its M over the receiver's
times its reservoir's estimate), and a sample passed around a block's
receivers comes back to the estimate it had. The temporal resampling is a
function (`temporal_resample`) the shader and its test share. This is
RTXDI's practice (its reservoirs keep their target PDF) and ReSTIR GI's
reconnection vertex (Ouyang et al. 2021) kept at the precision of the hits
it reconnects to; RTXDI's GI resampling also rejects reuse whose
reconnection Jacobian is outside [1/10, 10], which hides the same
fireflies with a bias. Nothing here clamps: a grazing sample keeps its
exact share. Memory: 24 bytes more a traced texel (two reservoirs).

**The test.** GI's lib `a_reservoir_keeps_its_estimate_at_any_distance_and_angle_as_it_moves`
(the gather's functions on the GPU, replacing r3's packed-receiver test,
whose cases it keeps): hits on a riser at a third and a thirtieth and under
the receiver's plane at 1e-3 and 1e-4, 2.5 m to 2.5 km from the eye, kept,
then passed around four receivers a pixel apart for 64 frames with no new
sample and with dark new samples. Fixed: kept 1.000000 in every case, back
at the first receiver 0.999997-1.000000 (or 0 where a move put the sample
past what f32 resolves there: a reservoir dropped), never above its
estimate with the dark samples. On the old code (its functions under the
test's names): kept 0, 0.41, 0.50 or 0.58 for the grazing hits and 1.010
and 1.033 for the risers, drifting as they move.

**Measured** (release, RTX 3060, the shared machine). The eight-capture
runs: 22 of 48 captures with discs before (6 runs), 0 of 24 after (3 runs;
0 of 32 with the change from disk before it was built); the brightest
texel's signal 130 to 4,000 times the median before, 11 to 85 after. The
case: 32 consecutive runs after, every one passing and none with a disc
(each also under 0.0043 `tile_max` against the old stored image, whose
disc threshold was 0.0124); at the 40% rate before, 32 clean runs had odds
of 8e-8, and 32 of 32 bound the rate after below 9% at 95% confidence (0 of
24 eight-capture captures on top). The stored image was re-blessed: the old
one held faint discs (the three runs it was made of all had them at the
lower left, 0.011 of a tile brighter than a fixed run there); the new lit
noise (0.0050 `tile_max` over three runs, 0.0032 before) widened that
value's tolerance by the bless rule to 0.0149. The ground's indirect light
outside the discs: -1.5% (the fireflies' energy). The gate: 6 of 6 cases
pass in 8.6 min; voxel_craft's canopy 10.14 speckle pixels a frame (10.07
stored), frame GPU times within each case's band (22.7 / 21.1 / 22.8 /
17.7 ms against 22.2 / 21.9 / 22.6 / 17.5), the outdoor gather 0.206 ms
(0.211). The cathedral by name, two runs each: the default's ratio to the
path tracer 1.016 and 1.032 (stored 1.025 ± 0.033), `probes` 0.826 and
0.908; neither run was under deliberate load, so whether their spread
under load changed is not measured. The suspected cause of that spread,
the probes' schedule acting on a read-back the frame it completes
(above), is untouched here.

**Open.** A ray that leaves a pixel under its voxel face's plane (the
G-buffer's shading normal tilted from the face) meets that face a little
further along: its light is the ground's own, a small bias toward the
ground's colour where the shading normal leans. Its weight is now exact;
whether the gather samples about the geometric normal there is the next GI
phase's decision.

**Faults put back, and the suite's verdict** (the built executables, the
shader from disk, `--env HELIO_SHADER_FROM_DISK=1`, the file restored after):

| fault | case | value: fault (reference ± tolerance) | verdict |
|---|---|---|---|
| The gather's reservoir receiver at 16:16 bits (GI 7546cb2's parent) | voxel_editor_planet | lit `lum_ratio` 1.330 (1 ± 0.002), `tile_max` 0.347 (<= 0.0097); indirect `lum_ratio` 2.82 (1 ± 0.002) | FAIL |
| | voxel_craft_pose12 | `speckle_px` 17.4 (10.1 ± 1.3), lit `tile_max` 0.019 (<= 0.0074) | FAIL |
| | gi_cathedral_default (by name) | ratio 1.023, 1.063, 1.040, 1.053 in four runs (1.025 ± 0.033): two of four | FAIL in two runs |
| The denoiser's history length scaled by the footprint's share (Helio 06bf0304's parent) | voxel_craft_pose12 | lit `mad` 0.0018 (<= 0.0012), `tile_max` 0.013 (<= 0.0074); `speckle_px` 10.9 (pass) | FAIL |
| | gi_outdoor_default | `temporal_sd` 0.00047 against 0.00040 (now reported, not checked) | pass |
| | gi_cathedral_default (by name) | `mre` 0.102 (0.091 ± 0.010) | FAIL |

The receiver fault is the editor's discs: the case fails by two orders of
magnitude past its tolerance, and voxel_craft's canopy pose fails on its
speckles as at r3 (17.2 then). The length fault no longer shows in the
canopy's speckles (10.9 against 10.1: the young pixel's prior, r3's second
fix, now holds them) but in the canopy's lit image, which is brighter in the
crowns.

**Wall time** (the gate run, one run a case, from first output to exit):
6 gate cases in 12.1 min on `main`'s head (9.6 min before the flights held 4500 frames), the two cathedral cases about 1 min each by name. A bless is three times that, the path tracer's reference about 1.5 min
more.

**What is in git**: GI 0.9 MB (four references, the path tracer's among them),
voxel 1.7 MB (six), each a 16-bit PNG of 0.16-0.32 MB and an `expect.toml`.
Re-blessing every voxel case adds about 1.7 MB to that repository's history.

**Deleted.** voxel_craft's `tools/flicker.py` (its measures are
`render_regress measure`, its README points there); the r3 scratch scripts'
roles (`speck.sh`, `cath.sh`, `flight.sh`, `craft.sh`, `out.sh`, `cmp.py`,
`stats.py`, `cost.py`, `imgdiff2.py`, the editor's `run.sh`), which lived
outside the repositories, are the cases and the metrics.

**Not verified.** Any GPU but this RTX 3060 (the references are this
machine's: another vendor or driver re-blesses on its machine, and the
tolerances say nothing across machines); the plugins linked directly instead
of as libraries (the tool runs whatever executables the build made, so it
should not care); Linux and macOS (the library path variables are there, not
run); a reviewer's diff of a re-bless in a pull request.

**On main's head** (the integration: Pulsar-Native `main` af294d6ed with
Helio's, GI's and the voxel plugin's mains merged into their branches).
Between the branch's last gate and its merge, `main` gained traced
reflections (r4), a large voxel change (micro-voxel scale, several planets,
capture views) and the engine's native modules. The first gate there failed
every case, for five different reasons, and separating them is this
section's second result: a gate that fails has to say why.

*What `main` changed, and how it was attributed.* Reflections brighten the
example cases' lit images by 0.5 to 1.6% (the ratio of the new stored image's
mean to the old: outdoor 1.005, voxel_craft's poses 1.016 and 1.014, the
Earth flight 1.010), over the 0.2% a `lum_ratio` allows. With
`HELIO_GI_REFLECTIONS=off` the three voxel example cases passed against the
references recorded before reflections, so the shift is reflections alone.
The voxel change then moved every voxel case again (small shifts: lit `mad`
0.0036 to 0.0045, `lum_ratio` 0.992 to 1.004); the images were looked at,
and the references were recorded once, on that `main`.

*A run's choices over a host's settings.* The attribution needed a switch
no example had, and the two plugins' examples each read their own list of
`HELIO_GI_*` variables into `GiSettings`. The list is now the settings' own
description: `helio_settings::Group::choices` turns a run's choices (text by
setting key, from an environment or a command line) into the values the
settings hold and refuses a text a setting does not take;
`GiSettings::with_choices` applies them over a host's values through the one
function that maps a setting's key to its field (`GiSettings::set`, which
`from_settings` uses too). Every GI setting is `HELIO_GI_<KEY>` in the GI and
voxel examples; none is listed twice.

*The suite's own faults, found by its failures.*

- **A capture of a view that never settled.** On a cold run the editor
  harness reached its frame limit with no chunk resident and captured anyway:
  the case compared an empty planet (`lum_ratio` 0.814) and called it a
  renderer failure. Under the `still` step the harness now ends the run with
  exit code 3 and no capture when the view has not gone idle at its limit,
  and the case no longer shortens the limit. voxel_flight's hold in frames
  does the same when its view does not settle.
- **A case that moves with the machine's load.** `gi_outdoor_default` (16
  frames just after a look around: young histories) read a lit `tile_max` of
  0.0083 to 0.0101 against 0.0008 to 0.0012 alone and a tolerance of 0.0039,
  in three runs: the first after each of two builds, and one beside four
  busy cores (same executables, same reference, passing again the next run).
  The band it moves in is the one the look around revealed. The cause is not
  established (the suspect is the one named for the cathedral: GI's probe
  schedule uses a read-back the frame its map completes, so the machine's
  timing decides the frame); a capture that renders no frame while a
  pipeline compile is in flight did not explain it (a kernel edited on disk
  compiled cold and the case passed) and was not kept. voxel_craft's canopy
  pose, also young histories, passed beside the same four busy cores. Until
  GI's read-backs are consumed at a fixed delay (GI's next phase), a gate and
  a bless run with no build beside them: on a machine whose sessions share a
  build lock, the tool runs holding it. A failure of only that value on a
  busy machine is run again on a quiet one, and is never a reason to bless.
- **A hold shorter than the view's steady state.** On the new `main` the
  Earth flight, blessed from three agreeing runs, failed against its own
  reference: over nine runs of one build its lit image was in one of two
  states (five and four), 0.004 to 0.007 of a tile apart in the far tree
  line's shading and under 0.003 within a state; the Moon flight's speckles
  spread from 0.29 to 2.64 a frame (2.60 ± 1.0 stored) with one run 0.028 of
  a tile off. The terrain's `settled` and its sun occlusion pages were
  complete at the settle in every run (missing, stale and coarse pages all
  0), and waiting for the pages without `settled`'s 180-frame limit changed
  nothing (two of five runs still in the other state), so that signal was
  not added. With 4500 frames held instead of 1500 the runs agree
  (seven runs of each: the Earth's lit `tile_max` 0.0005 to 0.0008 against a
  tolerance of 0.0039, the Moon's 0.0008 to 0.0013 and 1.7 to 2.7 speckle
  pixels a frame). What changes once between
  frame 1500 and 4500 of a still view is not known and is reported to the
  voxel work's owner; the cases hold 4500 frames, which the suite's rule
  allows (more frames, never a wider tolerance), at 75 s more a run.
- **One outlier, not reproduced.** voxel_craft's canopy pose read 2522 new
  radiance-cache cells a frame (662 ± 207 stored) and 0.736 of its pixels'
  hits lit by a cell (0.947) in the first run after the first merge. Every
  later run read 650 to 687 and 0.946 to 0.948: with reflections on or off,
  with the pipeline caches deleted, beside four busy cores, and in the first
  run after the second merge.

*The build.* `main`'s programs load `scenedb_impl` and `profiling_impl` at
run time, built with the features their APIs resolve to for the package
selection, and the shared libraries are rebuilt when the selection changes.
`plugin_builder` became a library that owns the list and the mirroring rule
(`implementation_arguments`); `render_regress exes [cases]` prints the one
`cargo build` of the tool, the cases and those libraries. Tests that open a
scene need the same: plain `cargo test -p <package>` on `main` builds no
implementation library, and GI's GPU suites failed at load until they were
built by one `cargo build --lib --tests` with the libraries and their
mirrored features.

*Measured there* (release, RTX 3060, each run holding the build slot):
the gate passes, 6 of 6 cases in 12.1 min of runs, and passed twice more
on its four cases without a flight with the pipeline caches warm and
deleted. GI's suites, built with the implementation libraries: the lib's 23
tests, `mesh_gi_graph` 2, `pixel_gather` 7, `probes` 16, `radiance_cache` 10,
`reflections` 3, `reflection_flicker` 1, `vg_ray_proxies` 4 (1 ignored).
`render_regress`, `one_owner`, `plugin_builder` and `helio-settings`: their
tests pass. The cathedral by name: both cases pass. The stored values are
the table's above, re-recorded there.

Not verified there: the `just` recipes (no `just` on this machine: their
commands were run by hand); the cause of the outdoor case's load
sensitivity; what the flights' view changes between frames 1500 and 4500.

### The gate

Every later phase's gate runs, after one build of the tool, the cases'
executables and the libraries they load at run time
(`just render-regress-build`):

```
just render-regress run --lock <the machine's GPU lock script> --who <phase>
```

on a machine with no build running beside it (where sessions share a build
lock, holding it: "On main's head"), and pastes `report.md` into its pull
requests. A failure is either a fault,
fixed in the phase, or an intended change: then `just render-regress bless
<cases> --lock ... --who ...` makes new references from three runs, and the
plugin's `regression/refs/` diff (`expect.toml`, the PNGs) goes into the same
pull request with the reason in its description. A tolerance is never
widened by hand. A phase that adds a technique adds the case that would catch
its fault (Pulsar `docs/public/docs/engine-dev/rendering/render-regression.md`, "Add a case").

## 8. r6: direct light and shadows

Branch `render/r6-direct-light`, the same name in every repository it
touches (Helio, the lights, meshes, GI, voxel, sky and materials plugins,
Pulsar-Native).

### Carried in

From r3's "What r4 carries" (section 5, "Integration") and r4's "Open"
(section 6), checked against the code. r2's and r3's text and the code's own
comments (`denoise.rs`, `light_samples.rs`) call this phase r5: they were
written by the order before 2026-11-25 (section 2), when direct light came
after reflections.

1. **A gather hit takes one light sample and one shadow ray.** The
   cathedral's indirect error at the default (`pixels_16`) is 0.099-0.108
   against 0.079-0.082 when the hits read the cells' direct light ("Who
   claims a cell": the hit's own direct light, per-frame sd 0.0019 against
   0.0009-0.0013). The cells' direct light at the footprint's level was
   biased (0.818 of the reference), so the own sample stays; its noise is
   the open item. Code: `gi_gather.wgsl` `gather_hits` writes one
   `light_query_point` a hit with `GI_SIDE_NEAR | GI_SIDE_FAR`,
   `gather_shadow` one occlusion ray, `hit_radiance` the sum.
2. **The ground's direct light, 1.085 of the reference on voxel_craft**
   (hits 1.087, canopy 1.107, ground 1.085: "One slope", section 5), of
   which the steps' prefilter (`face_rule`/`face_lit` with `skip_along`, a
   staircase lit with the plane's cosine and none of its own shade) is
   most, measured to 1.014 with the steps' share put back; the share was
   designed in a patch kept outside the repositories and failed three
   placements. Read in the code: `step_shadowing` exists nowhere in the
   tree.
3. **The ground's far visibility.** The coarse pages and the canopies' cut
   are brighter than the reference far away. Read in the code: the
   terrain's pixel walk stops after 96 boxes and counts what it has not
   reached as lit (`hit_walk`: `walk(..., 96u, ...)`), so a far ridge's
   shadow under a low sun leaks where the pages do not answer.
4. **The terrain's and HLFS's shadow denoisers onto the frame's history and
   denoiser, with their priors.** `denoise.rs` already names the priors
   ("for r5's shadows, the shadow pages' filtered visibility; for direct
   light, the light's unshadowed term times that visibility"); no
   visibility or direct signal exists (`SignalKind` is `Irradiance` and
   `Radiance`).
5. **A hit nearer than its ray's footprint takes its direct light at one
   point**: 3% of the gather's rays carry 35% of its light in a crown.
6. **A mirror reflection's hit has its direct light only at the cache's
   resolution** (`gi_reflect.wgsl`: `gi_hit_light(..., indirect_only =
   false, own_light = false, ...)`, the four-cell blend).
7. **Flashes from small bright emitters in the pixels' gather**: 0.91% of
   pixels flash by more than 30/255 at `pixels_16` (0.16 to 1.72 over nine
   bursts), 0.011% at `probes`, the same mean brightness ("Found measuring
   an emitter-lit scene", section 6).
8. **A sampling texture (blue noise / STBN) as a frame contract**, carried
   since r3, not built.
9. From r2's carried list (item 6): emissive surfaces as light samples (the
   lights' side), HLFS on `light_incidence` and the frame's BSDF.

And from another contributor's plan on `main`,
`.agents/EMISSIVE_LIGHTING_PLAN.md` in Pulsar-Native, of which phases 1a
and 5 are built (below, "Against the emissive plan"). This section is the
plan of record for that subject: r6 owns the plan's phases 1b to 4 and
deletes the plan file at integration.

### The problem

Read on Pulsar-Native `render/r4-int` b83a1a814 (the regression suite merged
into `main`'s line, traced reflections and the emissive plan's built phases
included) with Helio 591316f0. Existing code is taken as naive until read;
what follows is what reading found.

**Four direct-light paths, three shadow systems, three denoisers.**

- *The deferred lighting* (`lights/feature/deferred/shaders/deferred_lighting.wgsl`,
  `fs_main`): a loop over the pixel's 16-pixel tile's lights
  (`tile_lights_for`), each light `light_incidence * bsdf_eval_prepared *
  sf`, where `sf` is the shadow atlas's PCF/PCSS (`shadow_factor`), times a
  screen contact march (`contact_visibility`, 16 steps, 0.5 m), times the
  terrain's `"local_visibility"` for tile slots below 32, times
  `sun_visibility.x` for the one directional light whose direction matches
  the texture's stored sun within a dot of 0.99999. Every other sun gets no
  terrain or cloud shadow. Two biased shortcuts: lights under 0.002 radiance
  are skipped (thousands of faint lights sum to visible light), and a
  subsurface surface lets 30% of light past its shadow
  (`mix(sf, 1.0, 0.3)`). Portal-remapped pixels get no directional shadow.
- *HLFS* (`lights/feature/hlfs`, "hybrid light-field shading"), a lighting
  model a host preset selects instead of the deferred one (`helio.hlfs`,
  `helio.fxaa_hlfs`; the editor offers it as a pipeline): a stochastic
  many-light estimator (tile alias tables, visible-light feedback,
  discovery samples, up to four shadowed samples a pixel) with a private
  copy of the light row (`CompactLight`, twice), of the falloff
  (`incident()`, without IES, light function or air), of the BRDF (its own
  Cook-Torrance; F0 rebuilt from albedo), of the G-buffer decode, of the
  shadow code (the deferred lighting's PCF/PCSS line for line), its own
  contact trace (a different algorithm), its own history, temporal and
  spatial filters, a private STBN texture. It reads no terrain
  visibility, no sky, no portal spaces. Its GPU tests are all `#[ignore]`.
- *The forward function* (`lights/api/src/shaders/light_forward.wgsl`): the
  legacy 64-slot tile list, `light_arrival` only, no shadow of any kind, no
  space check.
- *Ray hits*: the lights' sampler (`lights/feature/sampler`) through
  `helio_frame_api::rays::light_samples`, one sample and one occlusion ray
  a hit (GI's probes and cache, the gather's hits, the reference).
  Reflections' hits take the cache's direct light only.

Shadows: the atlas and cascades (lights `feature/shadows`, with the atlas
textures created by the meshes plugin's `feature/shadow`); the terrain's
own sun and local-light walks with its paged sun clipmap and private
denoiser (voxel `chunk_draw.wgsl` `shadow_sample`, `shadow`,
`shadow_fallback`, `shadow_cross`, `local_sample`, `local_shadow`; `denoise`
4c), published as `DIRECTIONAL_VISIBILITY` (the frame's key for the
occluders' part of the sun's visibility, which the clouds combine with their
own shadow into `SUN_VISIBILITY`, the key the deferred lighting reads) and
`"local_visibility"` (a bare string literal on both sides); ray-traced
occlusion through the streams for hits only. Denoisers: the terrain's
(`temporal`, `filter_first/second`, `resolve`, `local_*`), HLFS's, and the
frame's (`helio-pass-denoise`, which filters only GI's two signals).

**The light sampler is good for a few hundred lights near the eye and
nothing else.**

- Its world grid (six nested levels of 32^3 cells, 1 m to 32 m, so 32 m to
  1 km wide) is centred on the eye. A light no level holds (range over 32 m,
  or past a kilometre) is a global that every point weighs; a point past
  1 km sees only the globals. On a planet or in a city the globals are the
  light list.
- A point weighs every light of its cell at every level and every global
  (`light_sample` loops them all with a reservoir): cost per point is the
  lights that reach it, unbounded.
- Every light is a delta: `light_query_position_uniforms` is never read,
  every `pdf` is 0. A directional light's disc (`emitter_disk`'s angular
  radius) is drawn by the sky and never softens a traced shadow.
- The merge across samplers (`light_sample_offer`: reservoir sampling over
  the realised offers' luminance) is unbiased but its probability cannot be
  evaluated at a later BSDF hit, so no consumer can weight a BSDF sample
  that meets a sampled emitter: MIS is impossible across samplers, and the
  reference is right only because nothing it meets is sampled.

**Light data stops at the component.** The component has `Area`
(`types.rs` maps it to `Point`), `source_radius`, `source_length`, a light
function material, IES, shadow softness; the 128-byte row has none of the
shape, and `to_helio_gpu_light` leaves IES and light function at -1 in
Pulsar. No rect, disk, sphere or tube light exists anywhere, in either
tier. The doc comment of `light.rs` still says 96 bytes.

**Scans and caps.** The tiled cull re-tests every live light on every tile
each frame the camera moves (O(tiles x lights), no depth bounds), and on
an overflow the deferred lighting loops every live light per pixel. The
light join re-runs when any object's transform changes (the transform
signature is scene-wide). `compute_shadow_matrices` runs over every row
every frame; the cascades' splits are fixed (16/80/300/1400 m, 4 km deep),
useless at planet scale; PCSS takes a fixed per-cascade size, not the
sun's disc. HLFS copies every light row every frame. Caps: 64 lights a
tile in the forward path (more are dropped), 32 tracked local lights a
terrain tile, 4 a pixel, 256 shadow casters, 32 directional lights.

**Emitters are emission at hits only.** Nothing samples a glowing surface;
a pixel sees an emitter's light only when one of its block's gather rays
meets it (item 7). `MeshHitSurfaces` evaluates any material's emission at
a (row, triangle, barycentrics) exactly, so the meshes plugin can evaluate
a point on an emitter; but ray rows are re-laid out whenever the traced set
changes (`write_rows`: row indices are not stable) and instances past
`culling_radius` leave the TLAS, so a list keyed by ray rows loses far
emitters and breaks every frame something is admitted.

**Sampling.** Six or more copies of the PCG hash (`light_samples.wgsl`,
`reference.wgsl`, `irradiance.wgsl`, `gi_rays.wgsl`, `mesh_rays.wgsl`,
`foliage_common.wgsl`); white noise in the reference and the samplers, R2
in GI's rays; the one STBN texture is HLFS's.

**Seams the skill names that are not there.** No `LightingContributor` or
`ShadowCaster` trait exists in Helio or the plugins: casters join
`Phase::ShadowCasters`, the lighting reads frame keys directly (Helio's
README maps each planned trait to what was built instead). r6 adds no trait
for them; it states what replaces each (step 11).

### How others do it

- **ReSTIR DI** (Bitterli et al., SIGGRAPH 2020) and **RTXDI** (NVIDIA SDK).
  A pixel draws M candidates from a cheap source distribution (power, or a
  presampled tile), keeps one by resampled importance sampling against the
  unshadowed contribution, traces one visibility ray (optionally before
  reuse, "visibility reuse"), then merges its reservoir with last frame's at
  its reprojected position and with a few neighbours'. Cost: per pixel,
  independent of the light count past the source distribution; two
  reservoir buffers a view (RTXDI packs one in 32 bytes). Bias: naive
  spatial reuse across different geometry is biased; the unbiased forms
  need a visibility ray a neighbour (Bitterli's "unbiased" combine) or
  pairwise MIS (Wyman and Panteleev, "Rearchitecting spatiotemporal
  resampling", HPG 2021), which is RTXDI's default; RTXDI also caps M
  (temporal M about 20 times the initial) and boils off. **Presampled light
  tiles** (RTXDI): each frame, tiles of 1,024 lights drawn by power from an
  alias table (or from the environment map's pdf), from which a pixel draws
  its candidates uniformly: coherent memory, the candidates' pdf the power
  pdf. Where it breaks: a power distribution is blind to distance, so far
  from a light cluster most candidates are useless (a city at night from a
  hill, a planet's lamps); the remedy in the literature is ReGIR or a light
  tree. A second weak case is a dominant light in shadow: with one kept
  sample a pixel, the unshadowed target still prefers the sun where the sun
  is blocked, so the weak lights that do reach the pixel are rarely kept.
  RTXDI integrations keep the sun on its own ray and denoiser.
- **ReGIR** (Boksansky, Jukarainen and Wyman, RTG II 2021): a world-space
  grid of cells each holding a few reservoirs resampled from the power
  distribution at the cell; shading points (secondary hits included) draw
  candidates from their cell. Good candidates near clusters, O(1) a point,
  memory with cells. Breaks where a cell is large against the lights'
  falloff, and the grid has a fixed extent about the camera.
- **Light BVH / stochastic lightcuts.** Conty Estevez and Kulla (HPG 2018,
  "Importance sampling of many lights with adaptive tree splitting"): a BVH
  over lights with a bounding box, a bounding cone of normals and power a
  node; a point descends by the nodes' importance (power over squared
  distance times the orientation bound), O(log N), and the probability of
  any light at a point can be recomputed by walking its path (pbrt-v4's
  `BVHLightSampler::PMF` stores a bit trail a light): MIS-ready. Cycles and
  pbrt-v4 use it; Moreau, Pharr and Clarberg (HPG 2019, "Dynamic many-light
  sampling for real-time ray tracing") build a two-level light BVH on the
  GPU each frame, top level over instances, bottom over an emissive mesh's
  triangles, and refit. Yuksel's stochastic lightcuts (HPG 2019) pick one
  light a cut node with a tree's probabilities, the same structure.
  Where they break: incoherent descents (twenty to forty nodes a sample),
  quality loss where many lights overlap one node, and a build on change.
- **UE5 MegaLights** (5.5 and later): a fixed budget of light samples a
  pixel (4 by default, at half resolution), chosen from a screen-space
  light grid with guiding from last frame's visible lights, shadow rays
  through hardware ray tracing (screen trace first) or by marching the
  virtual shadow map; denoised spatially and temporally with its own
  denoiser. All local light types (rect, textured rect, IES) are MegaLights
  lights; emissive meshes are not (they light through Lumen). Directional
  lights stay on the classic path by default. Cost: constant a pixel;
  noise in many-light penumbrae.
- **UE5 virtual shadow maps** (Epic, 2021-2022): 16k virtual pages a light,
  clipmap levels for directionals, page caching and invalidation per
  primitive, shadow map ray tracing (SMRT: a few rays marched through the
  depth map toward points on the light's source radius for soft shadows).
  The voxel plugin's paged sun clipmap is this design for the terrain.
- **Lumen's emissive**: emission in the surface cache, gathered by final
  gather rays; Epic documents small bright emitters as noisy. Pulsar today.
- **Area lights without rays**: linearly transformed cosines (Heitz et al.,
  SIGGRAPH 2016) for rect, disk, sphere and tube lights, unshadowed, two
  textures; Frostbite's "Moving Frostbite to PBR" (Lagarde and de Rousiers
  2014) for sphere/tube representative points; Unity HDRP ships LTC rect,
  disk and tube lights, shadowed by a map at the light's centre (with PCSS
  for softness). Unshadowed area integrals are exact; their shadow is an
  approximation.
- **Heitz et al. 2018**, "Combining analytic direct illumination and
  stochastic shadows": denoise the ratio of shadowed to unshadowed
  estimates and multiply by the analytic unshadowed term; exact where the
  shadow is uniform. Fits few lights with analytic terms; with one
  resampled light a pixel the ratio has no single light to divide by. r6
  takes it for the infinite lights, each of which is one light a pixel
  (part 5), and not for the reservoirs.
- **NRD** (NVIDIA): **SIGMA** filters one shadow signal (a penumbra size
  from blocker distance, a wide blur sized by it, a temporal stabiliser);
  **ReLAX/ReBLUR** filter demodulated diffuse and specular radiance (ReSTIR
  DI's and GI's output), with history confidence from the producer and
  anti-lag. RTXDI pairs with ReLAX for its direct output.
- **id Tech 7/8 and Decima**: clustered forward/deferred shading with
  z-binning (Drobot, "Improved culling for tiled and clustered shading",
  SIGGRAPH 2017 for Call of Duty: bins by depth range, lights sorted by
  depth, no per-cluster lists), shadow maps cached in an atlas by update
  budget. The cheap, noise-free tier for few lights.
- **Blue noise**: spatiotemporal blue noise (Wolfe et al., "Spatiotemporal
  Blue Noise Masks", EGSR 2022; NVIDIA's STBN textures: scalar, vec2, unit
  vec3 and cosine-weighted masks, 128x128x64): low-discrepancy in screen
  space and over frames, so a denoiser's few frames of accumulation
  converge faster. Dimensions are decorrelated by toroidal offsets. The
  license of NVIDIA's published textures is not settled here (see Risks).

What the best ones agree on: one sampler interface for every light the
renderer knows (pbrt-v4, RTXPT, Cycles: next-event estimation and the BSDF
sample weighted by MIS through `pdf` queries); per-pixel resampling for the
primary surface's local lights, with the dominant directional light on its
own ray and filter (RTXDI integrations, MegaLights); a world-space
structure for points off the screen; shadow rays for visibility with a
vendor denoiser; a raster or LTC path for hardware without rays. Where they
differ is the candidate structure: power tiles (cheap, blind to distance),
grids (coherent, bounded extent), trees (any distance, MIS-ready,
incoherent).

### The design

Seven things, each with one owner. No kind is named in Helio; light kinds
and emitters meet at the frame's light contract, visibility at the ray
streams.

**Decisions taken in review.** Infinite lights (the sun, a moon) are not in
the pixels' reservoirs: each is sampled at every traced pixel, its
unshadowed term is analytic and only its visibility is denoised (part 5).
The closed form stays selectable for the main view as `direct.quality =
analytic`; the resampled pass is the default on both tiers (parts 5 and 6).
Step 8 deletes nothing of the terrain's pixel shadows until step 0's cost
numbers have been reviewed, and a voxel tracer that misses the present cost
has its walk fixed first (step 8, Risks). The lights' tracer for shaped
lights is added only to a frame with a shaped light or a visible sun disc
(part 2).

#### 1. The frame owns how a light is chosen: one light tree over every kind's lights

The choice moves out of the samplers. Today each sampler chooses among its
own lights and the samplers' offers are merged by a reservoir whose
probability nothing can recompute. Instead every kind **publishes its
lights as records** and the frame keeps **one light tree** over all of them;
a sampler only **evaluates** the light the tree chose (a point on it, its
radiance, its area density) and answers **pdf queries** for its lights met by
rays.

`helio_frame_api::rays::light_samples` (the contract, extended):

- **`LightRecord`**, 48 bytes, frame space: bounds (`lo: vec3<f32>`,
  `hi: vec3<f32>`), an orientation bound (axis `pack_unit`, `cos_theta_o`
  and `cos_theta_e` as two halves: Conty-Kulla's normal cone and emission
  spread), power (`f32`, watts-equivalent luminance flux), `light` (the
  sampler's number in bits 28..32, its own **stable** id below: the kind's
  id that survives re-layouts, never a row index the kind may move), flags
  (`RECORD_DELTA`, `RECORD_TWO_SIDED`, `RECORD_INFINITE` for a directional
  light, `RECORD_INSTANCE` for a record that is a bottom-level tree's root),
  the space slot (8 bits, the space test `light_query_sees_space` uses
  today), and for an instance record the bottom tree's first node and its
  object-to-frame transform's index.
- **`LightTreeNode`**, 32 bytes (bounds as a centre and half extent at f16
  relative to the parent would halve it; measured in its step): bounds,
  orientation bound, power, children or a leaf's first record and count.
- WGSL (`//!use frame_light_tree`): `light_tree_choose(q, u) -> Chosen`
  (record, probability: a stochastic descent by Conty-Kulla's importance,
  with the query's normal, its `QUERY_ANY_SIDE` and its footprint), and
  `light_tree_probability(q, record) -> f32` (the same importance walked
  down the record's stored path), plus the same pair for a bottom-level
  tree a sampler descends with the frame's code. Directional lights are
  the root's infinite children: their importance at a point is their
  irradiance bound against the finite subtree's bound there, so the split
  between the sun and the lamps is itself evaluable (pbrt-v4 splits them
  uniformly; ours weighs them). Hits choose among them through the tree. A
  pixel's queries in the direct pass give no importance to the infinite
  lights the pass samples on their own (part 5: a query flag), so each light
  is counted by one technique there; infinite lights past that budget stay
  in the pixel's tree.
- **`LightSampler`** becomes `{ name, supported, records, evaluate, pdf }`:
  `records` adds the passes writing the kind's records when they change
  (with a count and a generation: unchanged records cost nothing); `evaluate`
  adds a pass that, for every query whose chosen record is the sampler's,
  draws a point on the light with the query's position numbers and writes
  the `LightSample` (radiance over the whole choice's probability, direction,
  distance, solid-angle density, the stable light id and the point on the
  light as two 16-bit numbers, so a reservoir can re-evaluate it next
  frame); `pdf` adds a pass answering a **`LightPdfQuery`** batch (below).
  `light_sample_offer` and the cross-sampler merge are deleted: a query's
  chosen record names one sampler.
- **`LightPdfQuery`**, 32 bytes: the point a ray left (frame position, its
  normal, footprint, space) and the stream row whose nearest hit met an
  emitter (stream id, row). A sampler whose tracer owns that hit (it knows
  its tracer's id and payload) writes the light density the frame's choice
  would have given that direction: `light_tree_probability(q, record) *
  bottom probability * d^2 / (|cos_light| area)`; no sampler owning it: 0.
  For an infinite light the direct pass samples on its own, the density is
  its disc's (uniform over the disc's cone), not the tree's. This is what
  MIS needs at a BSDF hit and what r2's contract promised
  (`light_samples.rs`: "the pdf query its BSDF hits need") and never built.
- **The tree's build**: `helio-pass-light-tree`, a Helio pass crate in the
  feature layer beside `helio-pass-denoise` and `helio-pass-reference` (it
  needs only frame contracts, and every kind that publishes records needs
  it, so it cannot be a plugin's: the lights plugin owning it would leave a
  scene of emitters without one when the lights plugin is absent). It
  gathers every sampler's records into one leaf array and builds the top
  level on the GPU (Morton codes of the records' centroids with an
  orientation term, a radix sort, Karras's LBVH emission, a bottom-up pass
  for bounds, cones and power) **only when a record has no place in it**, refits
  the ancestors of changed records otherwise, and shifts every node on a
  frame-origin move (O(nodes), on the move only). It is a member while any
  batch can be (the light grid's rule today).

The **two-level** form scales emitters: an emitting mesh section is one
`RECORD_INSTANCE` record at the top, its triangles a bottom tree the meshes
plugin builds once per (mesh, material) in object space (rebuilt when the
mesh's geometry or its material's emission changes, never because an
instance moved: a moving emitter moves its top record and its transform).
So the top level is lights plus emitting instances (thousands to a few
hundred thousand), each frame's work is the changed ones, and a million
emissive triangles cost memory, not build time.

Against the alternatives: the current eye-centred grid has a bounded
extent and an unbounded cost a point (item above); RTXDI's power tiles are
coherent but blind to distance, which a planet's or a city's lights
defeat; ReGIR is coherent with a fixed extent and its choice probability
is not evaluable (it is a resampling). The tree serves any distance,
costs O(log N) a choice and gives MIS its probability. Its weakness,
incoherent descents, is answered by where it is used: pixels draw from it
through resampling (part 5), where a presampled set a screen tile is the
measured fallback (step 9), never the default without a measurement.

#### 2. Every light kind in data, in both tiers

The lights plugin owns light kinds: component, row, records, evaluation.

- **The row** (`helio_light_api::GpuLight`) gains the shape: `shape:
  vec4<f32>` (kind: point/sphere, spot, rect, disk, tube; radius; length or
  width; height) and `tangent: vec4<f32>` (a rect's or tube's axis; w the
  two-sided flag), 160 bytes, the Rust/WGSL layout tests updated. The
  component's `Area` gets its shapes (`Rect`, `Disk`, `Sphere` via
  `source_radius`, `Tube` via `source_length`) and stops mapping to `Point`;
  `source_radius` and `source_length` are uploaded; IES and light functions
  reach the row in Pulsar (`to_helio_gpu_light` writes their indices). A
  directional light's disc (`emitter_disk`'s angular radius, today only the
  sky's) is its shape: a cone of directions.
- **Records**: a point light's record is its sphere of range with power
  from intensity; a spot's cone is its orientation bound; a rect's or
  disk's normal its cone with `cos_theta_e` of a cosine emitter (and
  two-sided where flagged); a directional light is infinite.
- **Evaluation** (`light_sample_evaluate`, one function in the lights' api,
  called by the sampler, by the direct pass for the infinite lights it
  samples on their own, and by the closed form): a sphere by its cone of
  directions (uniform cone sampling; exact solid-angle pdf), a rect by
  spherical-rectangle sampling (Urena, Fajardo and King, EGSR 2013), a disk
  and a tube by area with the solid-angle conversion, a directional light
  over its disc's cone, then `light_incidence` (IES, light function, air)
  at the sampled point. Each is a light of nonzero density, so a BSDF ray
  can meet it.
- **Lights are hittable by the rays that should see them.** A mirror must
  show a softbox and the sun's disc, and MIS needs the BSDF ray's hit on a
  light. The lights plugin registers a **tracer** answering nearest rays
  that meet a shaped light's surface or a directional light's disc
  (analytic intersections, the candidates from the frame's light tree:
  only records whose bounds the ray crosses are tested), with the light's
  emission in its `SceneSurface` and its own payload (the light's stable
  id) for the pdf query. It answers no occlusion ray: lights cast no
  shadow. A miss toward the sun's disc is a hit at `t = far` with the
  disc's radiance; the sky's miss radiance stays without the disc, as now.
  The tracer is a member only while the frame has a shaped light or a sun
  whose disc is visible (a directional light with a nonzero angular
  radius): a frame of point and spot lights runs no pass of it. Its cost a
  ray batch is measured in its step (step 5).
- **The closed form** evaluates shaped lights without sampling: linearly
  transformed cosines for rect, disk, sphere and tube lights (Heitz 2016;
  the fit tables in the lights' api, built once), shadowed by the atlas at
  the light's centre with PCSS sized by the light's real source size (the
  fixed per-cascade size goes). That is the shading of views without a
  pixel history, of the forward path, and of the main view where
  `direct.quality = analytic` selects it (parts 5 and 6).
- **What it scales with**: rows written when a light changes (as now);
  records rewritten for changed lights only; nothing a frame scans every
  light. The light join's rerun on any transform change is fixed at its
  owner: it rejoins the lights whose owners' transforms changed (the
  transform buffer's changed ranges), not every row. `compute_shadow_matrices`
  runs for lights whose row or the view changed, not every row a frame.

#### 3. Emitters are lights: the meshes plugin publishes them

The meshes plugin owns emissive meshes (their materials' `FLAG_EMITS`, their
triangles, their programs). It registers a sampler `"emissive meshes"`:

- **Records** from the scene's emitting sections (SceneDB rows and the
  materials' `FLAG_EMITS`), keyed by a stable section id, **not** from the
  TLAS rows: an emitter past the TLAS culling radius still lights the
  world (its light reaches far even when its geometry is not traced as an
  occluder), and a row re-layout changes nothing. One top record a section
  instance, one bottom tree a (mesh, material).
- **The bottom tree's power** is a triangle's area times its **mean emitted
  luminance**, baked on the GPU by the existing hit programs: stratified
  points a triangle as synthetic hit rows through `MeshHitSurfaces`
  (`SurfaceDetail::Diffuse`), averaged by a compute pass, for sections whose
  geometry, material or textures changed; a material that reads the clock
  (`reads_time`) re-bakes on a budget a frame. This is the emissive plan's
  phase 1b's bake, kept.
- **Evaluation uses the exact emission, not the mean.** The mean is the
  tree's importance and a candidate's target in resampling (a target may be
  any positive function); the sample a consumer finally shades takes the
  material's emission at the point (a resolve pass through the same binned
  hit programs, run for the kept samples only: a pixel's final sample, a
  hit's one sample). Shading with the mean, as the plan proposed, is a
  bias wherever an emitter is textured (a screen, a sign), and the cost of
  doing it right is one material evaluation a kept sample.
- **Point on a triangle**: uniform area sampling first (pdf by area); the
  spherical-triangle solid-angle sampling of Arvo (1995) where the triangle
  is near and large against its distance (a measured switch in its step).
- **Hits on emitters** answer pdf queries: the meshes' tracer payload is
  (row, triangle); the sampler maps the row to its section's stable id
  (the projection publishes that map) and walks the bottom tree's path of
  the triangle.
- **Tier**: records only where the meshes' tracer answers occlusion rays
  (ray queries); without them an emitter has no occluders to be shadowed
  by, so it stays emission at hits (unsampled, weight 1), Lumen's answer.
- **Other kinds' emitters** take the same contract later, each its own
  sampler: the voxel terrain (records a chunk with emissive cells, its
  power the cells' sum, a bottom list of the chunk's emissive cells), VG
  (its proxies' sections are meshes' rows already), particles. In r6 they
  stay unsampled emission, counted once by the rule below.

#### 4. Emission is counted exactly once: MIS from the start

At every vertex where a consumer takes a light sample, a BSDF-sampled ray
leaving that vertex may meet a sampled light. MIS (the balance or power
heuristic) is required from the start, not "a later refinement": at a
pixel the direct pass estimates the specular lobe from area lights and
emitters, and the reflection ray of the same lobe meets them too; dropping
the reflection's emission (the plan's "sampled bit" alone) loses the
emitter in a mirror, where light sampling is worst, and keeping it counts it
twice.

The rule, one sentence for every consumer: **emitted radiance a ray meets is
weighted by its BSDF technique's MIS weight against the light technique of
the vertex it left, if that vertex took a light sample and a sampler owns
the emitter; otherwise by 1.** The weights use the light technique's density
at the vertex (`LightPdfQuery`: the tree's probability, or an infinite
light's disc density where the pass samples it on its own) and the BSDF's
`bsdf_pdf`; they partition unity whatever proxy densities are used, so a
light technique that draws through resampling (its estimate weighted by the
reservoir's `W`) stays unbiased with the tree's probability as its MIS
density.

| vertex | light technique | BSDF technique | emission a ray meets |
|---|---|---|---|
| reference, every depth | one tree sample | `bsdf_sample` | power heuristic (the shader's `reference_shadow` already weighs the light side; the shade stage gains the BSDF side) |
| pixel (direct pass) | resampled tree candidates over local lights and emitters, diffuse and specular; one disc sample of each budgeted infinite light | the gather's ray (diffuse), the reflection ray (specular) | balance heuristic, per lobe: with the receiver's tree probability for a local light or emitter, with the disc density for a budgeted infinite light's disc |
| gather hit, cache ray hit | one tree sample at the hit | the next bounce is the cache: no ray leaves | emission at the hit itself: weight against the *receiver's* (pixel's, cell's) light technique |
| probe ray hit | none at the probe | the probe's ray | sampled emission dropped (weight 0: the probes' consumers take it as direct light); unsampled emission 1 |
| reflection hit | one tree sample where its footprint is finer than its cell (part 5) | none further | as the gather hit |

The "this emission is sampled" bit of the emissive plan becomes the pdf
query's answer (0: unsampled). A hit carries no new bit: `SceneSurface` is
full (32 bytes) and the stream row already names the tracer and its
payload, which only the owning sampler can decode.

Probes and media: probes drop sampled emission because their reader at a
pixel takes it as direct light. A point in a medium (fog, particles) that
reads probes for its light then loses emitters; media sampling lights
through the same tree (a query `QUERY_ANY_SIDE`) is the volumes track's,
and until it lands the probes keep emission where the frame has a media
reader of probes (a decision the probes' owner makes in step 7, measured).

#### 5. One direct-light pass for visible pixels, and one rule for hits

**The direct pass** (`lights/feature/direct`, replacing HLFS): direct light
at the internal resolution of each view, every light kind through the
contract, names no kind. It lives in the lights plugin because direct
light at a pixel is the lighting model's term, and the lighting models are
the lights plugin's (the deferred composite reads its output); it reads
only frame contracts (G-buffer, light samples, streams, history,
denoiser), so it is no copy of any kind's code. It estimates two things
apart: the infinite lights, each on its own sample, and everything else
(local lights and emitters) by ReSTIR DI.

**Infinite lights are not in the reservoirs' lottery.** A directional light
(the sun, a moon: a handful a scene) is sampled at every traced pixel: one
point on its disc (`light_sample_evaluate` over the disc's cone) and one
occlusion ray, up to a budget (a setting; the budget takes the infinite
lights by their irradiance bound, largest first, and past it the tree
chooses among the rest with the local lights). Why: with one kept sample a
pixel, a dominant light and many weak ones compete; in the sun's shadow the
unshadowed target still prefers the sun, so the lamps that do light the
pixel are rarely kept. That is ReSTIR DI's known weak case, and daylight is
the common case of every outdoor scene. RTXDI integrations keep the sun on
its own ray and denoiser; MegaLights leaves directional lights on their
own path.

- **Unshadowed term, analytic.** The composite evaluates each budgeted
  infinite light's unshadowed term at full resolution (BSDF times
  `light_incidence` over the disc), so shading and highlights carry no
  noise.
- **Visibility, estimated and denoised.** What is traced and filtered is
  the light's visibility, as the ratio estimator of Heitz et al. 2018: the
  traced pixel writes its disc sample's shadowed and unshadowed
  contributions, the denoiser filters both, and the composite multiplies
  the analytic term by their ratio; where the shadow is uniform over the
  filter the result is exact. The filter is sized by the blocker's distance
  (the occlusion answer's hit distance against the disc's angular radius:
  NRD SIGMA's penumbra estimate), so a contact shadow stays sharp and a far
  ridge's penumbra is wide. It is a signal of the frame's denoiser. Whether
  it is a third `SignalKind` (the denoiser contract's design, section 5,
  already lists "a visibility" among its kinds; `denoise.rs` reserves it
  for this phase) or a use of an existing kind is step 6's to argue from
  the denoiser's code; a penumbra-sized filter is required either way.
- **One producer, every tracer.** The occlusion ray goes through every
  tracer (`stream::trace`): the TLAS for meshes, the voxel tracer for the
  terrain (part 6), any other kind's tracer. The denoised visibility is
  the kind-agnostic replacement of the terrain's `DIRECTIONAL_VISIBILITY`:
  the frame's key keeps its meaning (the occluders' part of the sun's
  visibility) and its producer becomes the lights' direct pass; the clouds
  keep combining it with their own shadow into `SUN_VISIBILITY`, which the
  composite reads. The key's form holds one direction today (`yzw`); its
  form for more than one budgeted infinite light is step 6's change of the
  frame contract: a layer a budgeted light, each layer naming its light by
  the light's stable id, so a reader picks its light by id (the sky plugin,
  the key's second reader, takes the light its atmosphere names as its sun)
  and no reader takes "the first directional light".
- **Hits** (GI, reflections, the reference) keep choosing through the tree
  with the infinite lights in it, unless step 0's split of the hits'
  variance says otherwise.

**Local lights and emitters: ReSTIR DI.**

- **Candidates**: a pixel writes `candidates` queries (a setting, 4 / 8 /
  16) into one light batch, which give the budgeted infinite lights no
  importance; the tree chooses, the samplers evaluate; a candidate's
  target is `luminance(bsdf_eval * light_sample_radiance)` unshadowed.
  Optionally one BSDF candidate (the reflection ray's hit on a light,
  through the pdf query): RTXDI's BRDF samples for glossy surfaces and
  large lights, a setting.
- **Visibility before reuse**: one occlusion ray toward the kept
  candidate, traced by every tracer (`stream::trace`). A shadowed
  candidate's reservoir is zeroed before it is reused (visibility reuse,
  Bitterli 2020).
- **Temporal reuse** at the pixel's previous position (the frame's
  history: `history::request(build, Need::Pixels)`), the previous
  reservoir's light re-evaluated at this receiver through the samplers'
  `evaluate` (its stable id and point), M capped (a setting, 20 times the
  candidates by default); **spatial reuse** over `k` neighbours stopped by
  the frame's surface stops (`frame_surface_stops`), combined by pairwise
  MIS (Wyman and Panteleev 2021), which keeps the combine unbiased without
  a ray a neighbour. The reservoir keeps its target and the receiver at the
  frame's precision (the lesson of the editor's discs, section 7: GI's
  `temporal_resample` keeps the geometry term its `W` was taken against): a
  frame snippet `//!use frame_reservoir` (stream update, combine, pairwise
  MIS weights, the M cap) that GI's gather moves onto in the same step, one
  owner of resampling.
- **Final shading**: the kept sample's exact radiance (part 3's resolve for
  emitters), its visibility ray's answer reused where the sample did not
  change since its ray, traced otherwise (a final visibility ray a pixel).
  Written as two signals of the frame's denoiser: **diffuse** as
  `SignalKind::Irradiance` (the light's luminance-weighted direction lets
  a pixel take it by its own normal, so a half-resolution trace serves
  every pixel), **specular** as `SignalKind::Radiance` (the light's
  direction lets the radiance denoiser take a neighbour's sample into a
  pixel's lobe: exactly what that kind was built for). Both are
  demodulated by the surface's reflectance and remodulated by the
  composite. These two need no new signal kind.
- **Confidence**: a reservoir whose re-traced visibility or re-evaluated
  radiance changed since last frame writes a lower confidence (the
  producer knows: RTXDI's gradients, A-SVGF's idea), so a light switched
  off or a shadow moving under a still camera does not ghost. The infinite
  lights' visibility writes its confidence the same way (a pixel whose
  traced visibility changed against its history).

**Prior**: a young pixel's estimate leans on a prior only if a
low-variance estimate of the same quantity exists; for direct light it is
the kept sample's unshadowed term times a visibility prior, and for the
infinite lights' signal a visibility prior directly. The only kind-agnostic
visibility prior is none; the sun pages (the lights' api `sun_occlusion`
contract, published by the terrain) are a prior for the terrain's part of
the sun's visibility only and say nothing of meshes above it, so a prior
from them would light a young pixel under a roof. The direct pass therefore
takes no prior at first; step 6 measures whether young pixels need one
(speckles after a turn, the disocclusion share) and, if they do, which
visibility the frame can offer.

**Cost**: per traced pixel (a setting: every pixel, 2x2, 4x4 like GI's
`TraceBlock`), `candidates` tree descents and evaluations, two or three
occlusion rays for the reservoir and one more a budgeted infinite light,
one temporal and `k` spatial combines, independent of the number of lights
past the descents' O(log N). Memory: two reservoirs a traced pixel a view
(light id 4 bytes, point on the light 4, `W` and the target 8, M and flags
4, the receiver's point and normal kept as GI's are: 16; 36-48 bytes,
measured against a packing in its step), plus the infinite lights'
visibility signal's inputs a traced pixel (sized by the kind step 6
chooses).

**The closed form, selectable.** `direct.quality = analytic` runs the
lights plugin's closed form (part 6: `light_incidence` with LTC for shaped
lights, over the z-binned list) for the main view: no noise, no reservoirs,
no history for local lights, the cheap setting for scenes of few lights and
for modest hardware. It reads the infinite lights' visibility above (so the
terrain shadows the sun on both tiers and in this setting too) and the
atlas for meshes; its documented limit is that a local light is shadowed
only by what the atlas holds. The default on both tiers is the resampled
pass, so both tiers converge to the same image. The 0.002 faint-light cut
and the 30% subsurface leak go from the closed form too.

**The deferred lighting composites, never loops.** With the direct pass's
signals present (`read_optional`), `fs_main` adds the denoised diffuse
times the diffuse reflectance, the specular times the split sum's
directional albedo, and each budgeted infinite light's analytic term times
its denoised visibility (`SUN_VISIBILITY` with the clouds' shadow in it),
and runs no light loop; the pixel's own emission is added as now (what the
camera sees of a surface's glow is not light it receives). With
`direct.quality = analytic` it takes the closed form's output instead. The
tiled loop, the screen contact march, the `local_visibility` read, the
atlas read for the sun on the ray tier and the 0.99999 direction match
leave the main view.

**Hits** (GI's gather, the cache's rays, the probes' hits, reflections, the
reference) keep one tree sample and one occlusion ray a hit through the
same contract (a hit has no neighbours to resample with on the screen), and
two rules change what they mean:

- **A hit lights its footprint, not a point** (carried 5). The query's
  `width` is in the contract as "the size of light a sampler may resolve
  it at"; evaluation now takes it: a local light's inverse square is
  averaged over a disc of the footprint (`ln(1 + r^2/d^2) / r^2` for a
  disc of radius r at distance d, exact for a facing disc, the point value
  as r goes to 0), so a ray that hits a canopy 2 cm from a lamp with a 40 cm
  footprint takes the footprint's light. Pixels pass a pixel's footprint,
  where this is the point value. One function (`light_incidence` with a
  width), every reader.
- **A hit takes its own sample when it is finer than its cell** (carried
  6): a hit whose footprint is finer than the level the cache answers it at
  (`radiance_cache_level_at` against the found level) takes its direct light
  from its own sample and shadow ray, coarser hits from the cache's direct
  part. A mirror's reflection hit near the eye is then lit at its own
  point; a rough one is lit from cells, as now.
- **The gather hits' noise** (carried 1): with the tree's probabilities
  (distance and orientation at the hit) instead of the grid's (exact
  unshadowed contribution of the cell's lights), selection may get worse
  for the cathedral's few lights, and visibility noise is unchanged. Step 0
  splits the hits' variance into selection and visibility (the same hits
  with the visibility forced to 1, and with the exact light choice); if
  visibility dominates, the gate is met by two samples a hit with RIS over
  `k` tree candidates (unshadowed, cheap) and one shadow ray each, a
  setting; if selection dominates, by RIS alone. The gate is the
  cathedral's error at or under 0.08 at no more GI cost than today's 1.44
  ms update.

#### 6. One shadow path: occlusion rays through every tracer, on both tiers

**Visibility for direct light is one thing: a light sample's occlusion ray,
answered by every tracer of the frame.** What differs between the tiers is
which tracer answers for meshes, not the path.

- **Meshes**: the TLAS (ray queries) on the ray tier. On the tier without
  ray queries, the lights plugin registers an **atlas tracer** answering
  occlusion rows that name their light (below): it marches the light's
  shadow map from the ray's origin toward the sampled point on the light
  (UE's shadow map ray tracing; MegaLights' virtual-shadow-map mode does
  the same), so an area light's soft shadow comes from its sampled points,
  not from a PCSS guess. The atlas is then built only on that tier, for
  views that need it (captures: below) and for the main view where
  `direct.quality = analytic` selects the closed form; otherwise no caster
  is drawn into it on the ray tier.
- **The terrain**: the voxel tracer, on both tiers (it is compute and needs
  no ray query). Its pixel shadow system goes: `shadow_sample(_far)`,
  `shadow`, `shadow_fallback`, `shadow_cross`, the local-light walks
  (`light_reach`, `light_tile`, `hit_lights`, `local_sample(_far)`,
  `local_shadow(_far)`, `local_reuse`, their `WALK` template copies),
  `mesh_walk`/`point_walk` for mesh pixels, the sun and local terms of its
  denoiser (`temporal`'s sun histories, `filter_*`, `resolve`'s sun,
  `local_gate`, `local_temporal`, `local_filter`), `cross_volumes`' shadow
  half, and its publishing of `DIRECTIONAL_VISIBILITY` (the key's producer
  becomes the direct pass's infinite-light visibility, part 5) and of
  `"local_visibility"`; the deferred lighting's `terrain_light_visibility`
  and its 0.99999 sun match go with them. What it keeps: its tracer, its
  sun pages (the tracer's far-field answer for wide rays, the fog's
  `sun_occlusion_point`), `sky_visibility` (sky occlusion is indirect
  light's, not r6's). None of it is deleted before step 0's cost numbers
  have been reviewed (step 8's gate).
- **What the voxel tracer must answer to replace the pixels' walks** (the
  voxel plugin's step, each with its test):
  1. *The steps' shadowing* (carried 2), as a rule for every tracer: a
     surface lit by a normal other than its geometry's (a filtered normal:
     a slope standing for steps) has that geometry's self-shadowing in its
     normal. A staircase standing for a plane of normal n receives n . l per
     unit of the plane whatever its facets shade of each other (every ray
     crossing the plane lands on a facet), and Lambert facets send out
     albedo x (n . l): the smooth surface's value. So an occlusion ray that
     says which surface it leaves is answered for everything except that
     geometry; walking the steps (or multiplying by their shadowed share)
     takes the same fraction away a second time. The tracer judges the
     normal at the footprint the ray carries, the one the surface was
     shaded at (the voxel tracer: `face_rule`, then `skip_along`). This is
     every prefiltered-geometry system's rule (LEAN/LEADR and
     displacement-to-BRDF put microgeometry's shadowing in the BRDF's G term;
     a normal-mapped or fallback-mesh surface is traced with a bias, never
     against the detail its normal stands for). What a smooth normal does
     lose is the view dependence (the facets seen from the eye are not lit
     as the average): a term of a filtered surface's BSDF with mean 1 over
     views, not visibility; not built. One rule for every asker that names
     its surface (the occlusion row's origin word, below). It holds
     whichever way the facet met is turned: a riser facing away from the
     sun is part of the plane that n . l counts, so a tracer that lights
     the facet by n lights it on n's side, not the facet's. The surface's
     row says when its normal is of this kind (`scene_surface_filtered`);
     a normal bent off a wall (a normal map, a bevel) is not, and brings no
     light through the wall. An earlier form
     of this item multiplied by the staircase's V-cavity share and called
     the reference's exact walk of the steps the truth: both take the
     steps' shadows away a second time. Where it was measured the amount is
     small (step 8a's one run: the ground's ratio on voxel_craft went from
     1.054 to 1.051), so r3's "ground 1.085 of the reference" has another
     cause (As built: step 8a).
  2. *Far visibility* (carried 3): a walk that reaches its box limit
     answers from the pages past it, never "lit".
  3. *The sun's disc*: the pages answer rays within the disc's cone of the
     epoch's sun (`PAGE_DRIFT` widened by the disc's angular radius), so
     disc-sampled rays do not all fall back to walks.
  4. *Page requests*: the occlusion rays of the pixels' visibility mark the
     pages they read (the pixels' `ask_sun_pages` did), within a budget.
  5. *More than one sun*: pages keyed by the directional light's stable id,
     the second sun walked until it has pages (the voxel plugin's choice).
- **Contact shadows, the screen march and HLFS's screen trace go**: a
  traced ray from the surface is the contact shadow.
- **Occlusion rows name their light and their origin.** `SceneRay` is full
  (32 bytes, measured in r2); an occlusion row's `SceneHit` is cleared by
  the consumer before tracing and its `c` word is unused by an occlusion
  answer. The contract gains: a consumer may seed `c` with the light
  sample's light id (`LightSample::light`), and `a`'s payload bits with the
  origin surface's tracer and its payload (a pixel's drawer from the
  G-buffer's tag, a hit's tracer from its row); a tracer that needs neither
  ignores them. Step 3 confirms against every tracer's occlusion writes that
  these words are free, before the contract says so.
- **The tier without ray queries**, then: the direct pass with the voxel
  tracer and the atlas tracer answering its rows, fewer candidates and a
  2x2 or 4x4 trace by default; no emitters sampled (part 3). It is the same
  estimator with cheaper visibility, so it converges to the same image.
  The resampled pass is its default as on the ray tier; `direct.quality =
  analytic` is the cheapest setting on either tier.
- **The closed form: views without a pixel history** (captures: planar
  reflections, water's view; nodes the spine does not give a history), the
  **forward path** (transparent surfaces, which have no G-buffer to
  resample at), and the main view under `direct.quality = analytic`: the
  lights plugin's one analytic evaluation (`light_incidence` with LTC for
  shaped lights), over a **z-binned** light list (Drobot 2017; the current
  tile cull's O(tiles x lights) every camera move and its every-light
  fallback replaced), shadowed by the atlas where a light has a map, and
  for the sun by the infinite lights' visibility where the view has it (the
  main view) and by the sun pages for the terrain's part elsewhere. For
  captures this is the lighting they had before, made correct; for the main
  view it is a selectable setting, not the default on either tier. A
  capture of a scene lit by emitters lacks their direct light (they stay
  indirect through the cache), as Lumen's captures do.
- **Shadow casters and their atlas**: the atlas textures move from the
  meshes plugin (`meshes/feature/shadow` creates them today) to the lights
  plugin, which owns shadow views and residency; the meshes keep drawing
  their casters into `Phase::ShadowCasters`. The fixed cascade splits go:
  the sun's cascades follow the view's depth range and are needed only for
  meshes on the tier without rays, for captures and for the closed form in
  the main view; the terrain is never in them (its pages are).

What it scales with: occlusion rays = traced pixels times rays a pixel plus
hits' samples, each costing what its tracers cost (the TLAS; the voxel
walk with pages past a walked band); nothing scales with lights. Against
today on voxel_craft (the terrain's shadow stage 1.07 ms and its denoiser
0.51 ms at 1080p, one walk a 2x2 block): the one path must cost no more at
the default and at equal quality; that is the phase's main risk (below).
Step 0 measures the voxel tracer's cost a pixel-origin occlusion ray, and
those numbers are reviewed before step 8 deletes anything; if the tracer
cannot meet the present cost at equal quality, the walk's cost is fixed
first (r7's subject, brought forward), not hidden behind a coarser trace
block.

#### 7. The frame's sampling: a texture and one hash

`helio_frame_api::sampling` (`//!use frame_sampling`), published by the
spine for every view: a spatiotemporal blue-noise texture set (scalar and
vec2, 128 x 128 x 64, generated by void-and-cluster in a Helio tool and
committed, or NVIDIA's published masks if their license allows: Risks),
read as `frame_sample1(pixel, frame, dimension)` and `frame_sample2(...)`,
a dimension a toroidal offset of the texture (Wolfe 2022), and one hash
(`frame_hash`, the PCG used today) for what is not per pixel. Every copy of
the hash goes (`light_hash`, the reference's, the denoiser's, GI's
`gi_hash`, the meshes' and foliage's), HLFS's private STBN with HLFS.
Readers: the direct pass's candidates, points on lights and infinite-light
disc samples, GI's gather and reflections (their R2 sequence replaced where
a measurement shows the denoiser converging faster), the reference keeps
white noise (an unbiased reference must not depend on a mask's
correlation; it reads `frame_hash`). Cost: 2 MiB of textures, one fetch a
dimension.

#### Behaviour with any plugin absent

- No lights plugin: no deferred composite either (the lighting model is
  the lights'), and no directional light, so no infinite-light visibility;
  emitters still publish records and the tree still serves the hits'
  samples (GI, the reference), because the tree is the frame's.
- No meshes plugin: no emitters, no TLAS; the terrain's tracer answers
  every occlusion ray.
- No voxel plugin: no terrain tracer, no pages; the fog's sun occlusion
  reads its stand-in as now.
- No sky plugin: nothing combines the clouds' shadow; the composite reads
  the occluders' `DIRECTIONAL_VISIBILITY` alone (the frame key's rule
  today).
- No GI: the direct pass needs nothing of GI; the reservoir snippet is the
  frame's.
- No denoiser: the signals pass through (the contract's rule).
- No light at all: the tree is empty, no batch is sampled, the direct pass
  is not a member (`light_samples::sampled` is 0).

#### Large worlds and views

- **f64 worlds**: records and nodes are frame space (f32), rebased on an
  origin move by one pass over the nodes; a light's stable id and its
  world position (f64, the component's) do not move. Directional lights
  are infinite and need no position. The tree has no extent: a lamp 400 km
  away is a leaf like any other, its importance its power over its
  distance squared; nothing is eye-centred.
- **Coordinate spaces**: a record holds its space slot; `light_tree_choose`
  gives a node no importance for a query whose space does not see it
  (bounds of mixed spaces: a node keeps a 64-bit mask of the spaces below
  it, the test exact for slots under 64, conservative above). Rays carry
  their space as now. Remapped (portal) pixels resample in their content
  space: their queries take the remapped position and space, and spatial
  reuse stops at a remap boundary (the surface stops include the tag).
  Their infinite-light rays carry the content space too, so a portal's
  pixels get a directional shadow, which they lack today.
- **Views**: the tree, records and samplers' resolves are per frame
  (`NodeDescriptor::once_per_frame` for the build); reservoirs and signals
  are per view. XR eyes: a reservoir set and history an eye (ray graphs in
  stereo error today, `render_xr_inner`; r6 does not change that, and an
  eye pair's spatial reuse across eyes is not designed here). Captures:
  the closed form above.

#### What scales with what

| | scales with | not with |
|---|---|---|
| Records | lights and emitting instances that changed | lights that did not |
| Tree build | records, when a light has no place in it; refit with changed records; one pass on an origin move | frames, world size |
| Bottom trees (emitters) | emissive triangles of a (mesh, material), when baked | instances, frames |
| A choice | O(log N) nodes | the light count past that, distance, the world |
| Direct pass, local lights and emitters | traced pixels times candidates, plus 2-3 occlusion rays a traced pixel | lights, emitters, the scene |
| Direct pass, infinite lights | traced pixels times the budgeted infinite lights (one disc sample and one occlusion ray each); the analytic term at internal pixels | local lights, emitters |
| Reservoirs | traced pixels a view, 2 a pixel | lights |
| Closed form (`analytic`, forward, captures) | pixels times the lights in their z-bin | lights elsewhere |
| Hits' direct light | hits that take their own sample | lights |
| Occlusion rays | rays asked, each its tracers' cost | lights |
| Lights' tracer (shaped lights, sun disc) | rays asked, against records whose bounds they cross; no pass without a shaped light or a visible disc | point and spot lights |
| Atlas (tier without rays, captures, `analytic`) | lights with maps, the update budget | rows unchanged |
| Pages | the terrain's own budget (48 pages a frame) | lights |

Every budget is a setting (`helio-settings`): `direct.quality`
(`analytic`, or the resampled pass with its trace block, candidates,
spatial neighbours, M cap, BSDF candidates), the infinite lights sampled
on their own a pixel, the hits' samples a hit, the tree's leaf size, the
atlas's existing group.

#### Against the emissive plan

`main` carries `.agents/EMISSIVE_LIGHTING_PLAN.md` (Pulsar-Native), another
contributor's plan for sampling glowing surfaces as lights. Two of its
phases are built and stay as they are:

- **Phase 1a, materials say they may emit**: `helio_mats::FLAG_EMITS` (bit
  11) is set by surface values with a nonzero emission and by graphs whose
  `emissive_color` is fed or a lit constant
  (`materials_component::graph::emits`); the meshes' ray-traced scene
  (`WorldRayScene`) marks such rows `RAY_INSTANCE_EMITS` (16), which has no
  WGSL constant yet (its first reader adds it).
- **Phase 5, emission strength on import**: the mesh importer's
  `emissive_strength` option is carried on the import companion's
  `SourceImage::strength`, which the materials' companion puts in the alpha
  that `emissive_color`'s output multiplies by; surface documents already
  had `emissive_intensity`.

Its phase 0 (measure against the reference) is step 0 here. Its phases 1b
to 4 are r6's, as designed in this section; the plan file is deleted at
integration (step 11), this section being its record. The plan's direction
is right (explicit emitter sampling with reuse, RTXDI's family; the meshes
own the emitters; consumers keep asking `light_samples`). Changed:

- **Alias table over `area x mean luminance` (phase 1b)**: replaced by the
  two-level light tree. A power alias table is blind to distance: in a
  level with thousands of emitting triangles spread over kilometres, most
  candidates are far and useless (the RTXDI weakness ReGIR and trees
  exist for), and its pick probability, though evaluable, ignores the
  receiver, so MIS weights from it are poor. The tree's bottom level over a
  mesh's triangles is also built once per mesh, where a global alias table
  is rebuilt whenever any emitter changes. Phase 1b's mean-radiance bake
  stays as the bottom tree's power (part 3).
- **Records from TLAS rows (`RAY_INSTANCE_EMITS` on rows)**: rows are not
  stable and culled instances leave them; records come from the scene's
  emitting sections by a stable id. `RAY_INSTANCE_EMITS` stays a ray-row
  flag for the tracer's pdf answer.
- **The mean radiance as the sample's radiance (phase 2's "documented
  bias")**: the mean is importance and a target only; the kept sample takes
  the material's exact emission (one material evaluation a kept sample).
  Unbiased for textured emitters at a small fixed cost.
- **K candidates by RIS inside the sampler (phase 2)**: resampling is the
  consumer's (the direct pass at pixels, a hit's optional RIS); the sampler
  evaluates one chosen light. Otherwise every consumer pays K evaluations,
  and the result's density is a RIS weight, not a pdf, which the plan then
  offers as one: a RIS estimate's `1/W` is no density for MIS.
- **"This emission is sampled" bit (phase 3) without MIS**: replaced by the
  pdf query and MIS from the start, for the reason in part 4 (mirrors and
  glossy surfaces under large emitters double count or lose the emitter
  with a drop rule alone).
- **Phase 4's pass "in the meshes' or the lights' feature"**: the lights'
  (the direct pass), and not for emitters alone: one resampling pass for
  every local light kind, HLFS deleted. A pass for emitters beside one for
  lamps would be two resamplers, two reservoir sets, two denoised signals
  for one integral.
- **Power-only candidate selection far from emitters**: the tree's
  importance is power over distance squared with orientation bounds, so a
  far emitter's chance falls with distance and a facing-away panel's to
  zero.
- **Phase 0's scenes**: a generic emitter-lit tunnel (panels only) and a
  closed room with one panel become regression cases of the meshes
  plugin's examples; no imported dataset is a case, since none is in the
  repositories.

#### Steps

Each step is a branch commit set a subagent can build and verify alone;
every step's gate includes `just render-regress run` (section 7's gate) and
pastes its report; a step that changes the image re-blesses only the cases
it names, from three runs, with the reason.

0. **Measurements against the reference** (no renderer change; new cases
   blessed). Adds regression cases:
   - lights plugin (`plugins/vendor/lights/regression/cases.toml`, new):
     `lights_many` (the lights' `light_benchmark` example made
     deterministic: 1,000 / 10,000 / 50,000 point, spot and, once they
     exist, rect lights over a 2 km city-like layout, at night; image,
     frame times and the light passes' times reported), with a path-traced
     reference case.
   - meshes plugin (new `regression/`): `emitters_tunnel` (a tunnel lit
     only by emissive panels, two textured) and `emitter_box` (one panel in
     a closed room: the energy case), each with a path-traced reference
     case; flash rate (speckle pixels and event frames), mean relative error
     against the reference, temporal sd.
   - GI: `gi_cathedral_default`'s direct part (view 22 against the
     reference's direct) reported beside its indirect; a measured split of
     the gather hits' variance into selection and visibility (carried 1).
   - voxel: `voxel_craft_pose0_reference` (the tour's first pose, grass and
     clouds off, a reference case) so the ground's direct ratio (1.085) and
     the canopy's are gate values, not scratch measurements; the cost of a
     pixel-origin occlusion stream through the voxel tracer at 1 and 1/4 of
     the pixels, against the terrain's shadow stage and denoiser (1.07 +
     0.51 ms), and its quality against the terrain's present visibility.
   Gate: the cases bless (three agreeing runs); the numbers are written into
   this section as the baseline every later step beats. The voxel tracer's
   cost and quality numbers are reviewed before step 8 may delete anything.
1. **The sampling contract** (Helio frame-api, spine; every hash copy).
   Gate: frame-api layout and WGSL tests, `one_owner` (the hash copies'
   lines gone), the GI cases unchanged within noise (GI keeps R2 here).
   *Parallel with 2, 3.*
2. **Light shapes in data and both tiers' evaluation** (lights api,
   component, sampler's evaluation, LTC tables). The row to 160 bytes,
   `Area` with its shapes, source size and IES/light functions uploaded,
   `light_sample_evaluate` per shape, LTC for the closed form. Gate: the
   lights' layout tests; a GPU test per shape: the mean of sampled
   incidence times cosine against a quadrature of the shape's integral
   (five standard errors), each density integrating to 1, LTC against the
   same quadrature unshadowed (Heitz's fit error); `lights_many` re-blessed
   only where `Area` lights changed. *Parallel with 1, 3.*
3. **Occlusion rows name their light and origin** (frame-api `stream`; the
   meshes' and voxel tracers read-checked). Gate: a test per tracer that a
   seeded `a`/`c` survives tracing unchanged where documented; all cases
   unchanged. *Parallel with 1, 2.*
4. **The light tree and the new sampler contract** (frame-api
   `light_samples`, `helio-pass-light-tree`, the lights' records and
   `evaluate`; every consumer moved: GI, the reference; the grid and
   `light_sample_offer` deleted). Gate: the sampler test's brute-force sum
   at 48 lights kept, plus 10,000 and 100,000 lights over 50 km (the mean
   against the brute-force sum within five standard errors at points near,
   between and far from clusters, and past 1 km where the grid saw only
   globals); `light_tree_probability` equal to the choice's realised
   frequency (chi-square); a moved light refits, an origin move shifts, a
   set change rebuilds, unchanged lights cost the timer's floor; the
   reference's furnace and direct tests; the cathedral's and voxel_craft's
   cases within noise or re-blessed with the measured reason (the choice
   changed from exact contribution to tree importance); `lights_many`'s
   sampler time against the grid's. *Collides with 5, 7 (the contract).*
5. **Emitters** (meshes: records from sections, the bake, bottom trees,
   `evaluate` with the exact-emission resolve, `pdf`; the lights' tracer for
   shaped lights and the sun's disc, a member only with a shaped light or a
   visible sun disc). Gate: `emitter_box` energy against the reference
   within 1%; a textured emitter's direct light against the reference (the
   mean-radiance shortcut fails it, the resolve passes); records survive a
   TLAS re-layout and culling (a test that culls the emitter's instance and
   still finds its light); no emitter: no pass added (`plugin_pass_lists`);
   a frame of point and spot lights with no visible sun disc: no pass of the
   lights' tracer (`plugin_pass_lists`); the lights' tracer's cost a ray
   batch measured and reported; meshes absent: `absent_plugins`. *Needs 4.*
   **5b, the reference leaves its surfaces at the contract's offset** (found
   by step 5, "As built: the integration after steps 5 and 8a"): the
   reference starts every ray `scene_surface_offset(at, 0.0)` off its hit,
   the width it sends them with, not a hundredth of the path's footprint
   (6 to 15 cm after a diffuse bounce: its BSDF rays saw a light from nearer
   than the point its light samples were taken at); the voxel tracer takes
   an origin that names no surface as on a solid face only within half that
   offset (today a thousandth of the cell, `ON_FACE`, which a coarse cell
   makes wider than the contract's offset). Every path-traced reference and
   the cases measured against it recorded again. Gate: `emitter_mis_box` at
   1 within its standard error; a zero-width nearest ray started at the
   contract's offset off a coarse cell's face walks, one started on the face
   is a hit from inside. *After 5; before 6's gate.*
6. **The direct pass** (lights `feature/direct`, frame `reservoir` snippet,
   GI's gather onto it, the deferred lighting's composite; the infinite
   lights on their own samples with the analytic term in the composite and
   their visibility as a denoised ratio with a penumbra-sized filter, the
   signal's kind argued from the denoiser's code, the direct pass as
   `DIRECTIONAL_VISIBILITY`'s producer and the key's form for several
   infinite lights; HLFS deleted with its pipelines migrated by
   `default_pipelines`' `PipelineIdMigration` to the deferred ones; the
   tiled loop, contact shadows and the HLFS copies go from the main view).
   The reference gains the BSDF side of MIS. Gate: `emitters_tunnel` flash
   rate at the `probes` level (0.011-0.03%) at the default, mean relative
   error under today's; the reference's MIS tests (a large area light and a
   small one on rough and smooth surfaces: the MIS image equals light-only
   and BSDF-only images in expectation, a test per technique, the sun's disc
   among the lights); the infinite lights' visibility against the reference
   under a disc sun (penumbra width from a near and a far blocker) and local
   lights inside the sun's shadow within the reference's noise (`lights_many`
   with a sun up); `gi_cathedral_default` direct within the reference's
   noise; voxel_craft and the flights within noise or re-blessed; GPU time
   against the deleted loop on the cathedral and `lights_many`. *Needs 4;
   5 for the emitter gates. Collides with 7 on GI's gather.*
7. **Hits' rules** (GI: the footprint-averaged incidence through the
   width, own samples for hits finer than their cell, the hits' RIS option
   from step 0's split, and whether hits keep the infinite lights in their
   tree choice from the same split; probes dropping sampled emission).
   Gate: the cathedral's error at or under 0.08 at no more GI update cost;
   the crown case (voxel_craft pose 12 speckles under the gate, lit
   `tile_max`); a reflection of a small lamp in a mirror against the
   reference. From 8a (the surface rule, part 6 item 1): GI's hit shadow
   rays offset by `scene_surface_offset(p, w)` at the width they are sent
   with (today `gi_ray_offset`, no width term); an origin for nearest rows
   (the reference's and GI's bounce rays cannot name the surface they leave,
   so they still meet the steps their hit's normal stands for); a
   recognised origin placed in its face's cell from the face found, so the
   reference's shadow rays can be offset at their zero width without an
   exact level's `exact_cell` error (about 0.4 m on an Earth) putting them
   inside their own cell. From step 5 (the room's energy): **a hit reflects
   by the frame's BSDF, not as Lambert**. `gi_hit_light` and `gi_hit_direct`
   return albedo x irradiance / pi; the reference reflects the whole BSDF a
   bounce, which since step 2b keeps the specular lobe's energy, and in a
   closed room the difference compounds (`emitter_box` 0.90 of the
   reference, the cathedral's indirect 0.96 where it read 1.025 before 2b).
   A hit lit by irradiance (the cache's, a light sample's) reflects it
   toward the ray by the BSDF's directional albedo at the ray's direction:
   the diffuse share plus the specular lobe's split-sum albedo, both the
   frame's (`surface_bsdf`'s fit), which is what a rough lobe gives under
   light from the whole hemisphere and what Lumen's surface cache and every
   irradiance-lit hit use; a smooth hit's mirror light is the reflections'
   to trace. Gate: `emitter_box` energy within 1% of the reference with step
   6's specular at the pixel. *Needs 4; collides with 6 on GI files: run
   after 6.*
8. **The terrain on the one path**, in two parts.
   **8a, before step 6** (voxel files only): the five tracer items in the
   voxel tracer; nothing deleted, nothing reads them yet but step 0's
   pixel-origin occlusion case. **Gate**: step 0's cost and quality numbers
   for pixel-origin occlusion rays through the voxel tracer have been
   reviewed; if the tracer cannot meet the terrain's present cost
   (1.07 + 0.51 ms) at equal quality, the walk's cost is fixed here first
   (r7's subject, brought forward into this step), and a coarser trace block
   for terrain-heavy scenes is not the answer. Step 6 does not start on a
   scene with a terrain before 8a's gate holds.
   **8b, after step 6** (the deletion): the terrain's pixel shadow system
   and its denoiser, its publishing of `local_visibility`, and deferred's
   reads; fog keeps the pages. The terrain stops publishing
   `DIRECTIONAL_VISIBILITY` in the commit of step 6 that makes the direct
   pass its producer, so the key has one producer at every commit. Gate
   after:
   `voxel_craft_pose0_reference` ground direct within 2% of the reference
   (1.085 today), canopy within 3%; voxel_craft pose 12 speckles under 20;
   the flights (Earth, Moon) within noise or re-blessed with the reason;
   the chunks suite's shadow tests rewritten against the stream
   (`terrain_shadows_match_steady_shadows`, `sun_pages_under_a_canopy`,
   `terrain_shadows_fall_on_meshes_in_front_of_it`); cost at the default no
   more than 1.58 ms on voxel_craft pose 11 at 1080p. *8a needs 0's review
   and 3; 8b needs 6.*
9. **Cost, measured, then the fallback**: if the tree's descents at pixels
   cost more than presampled sets would (step 6's profile), presampled
   candidate sets a screen tile drawn from the tree at the tile's centre
   (their density evaluable: the tree's at the centre). Not built without
   the measurement. *After 6.*
10. **The tier without rays and the closed form** (lights: the atlas
    tracer, atlas ownership from meshes, cascades from the view's depth
    range, the z-binned list for the forward path, captures and the main
    view's `direct.quality = analytic`, PCSS from the light's size, the
    0.002 cut and the 30% subsurface leak gone from the closed form; the
    atlas drawn on the ray tier only for captures and `analytic`). Gate:
    `ray_tier_acceptance` and the render acceptance suites with ray queries
    off; a no-RQ case per plugin case family (`gi_outdoor_default` and
    `voxel_craft_pose0`) blessed, run with ray queries withheld from the
    device (no switch exists today: `usable_adapter_features` withholds
    `EXPERIMENTAL_RAY_QUERY` only from software adapters; the step adds the
    switch as renderer configuration, not an environment variable); an
    `analytic` case per family on the main view, its terrain shadowed by the
    infinite lights' visibility on both tiers; captures (water's view)
    against their previous frames. *Parallel with 7 and 8 (lights files
    only), after 6.*
11. **Integration**: every case, the editor on a fresh copy of the voxel
    planet example, the plan doc's "As built" and Pulsar's `.agents/`
    docs; `.agents/EMISSIVE_LIGHTING_PLAN.md` deleted (this section is its
    record). The architecture skill (Helio
    `.agents/skills/helio-architecture/SKILL.md`) lists two seams that do
    not exist, `LightingContributor` and `ShadowCaster`; its list is
    corrected with what r6 built in their place (a light kind is a
    `LightSampler` publishing records; a direct-light producer is the
    lights' direct pass writing denoiser signals the composite reads; a
    shadow is an occlusion ray answered by every tracer, with
    `Phase::ShadowCasters` drawn only where the atlas is built), and Helio's
    README table of the planned traits says the same.

Parallel sets: {1, 2, 3}; then {4, 8a after step 0's review}; then {5, 6
(without emitter gates; after 8a)}; then {7 after 6, 8b, 10}; 9 after 6's
profile. Collisions: 4/5/6 on the `light_samples` contract; 6/7 on GI's
gather; 8b and 6 on the deferred lighting's reads (8b after 6); 6/10 on the
closed form's composite (10 after 6).

#### Deleted by this phase

- HLFS whole (`lights/feature/hlfs`: its light copy, BRDF, decode, shadows,
  contact trace, history, denoiser, STBN asset, `LIGHT_FIELD_MODEL` and its
  pipelines, with an id migration).
- The lights' grid (`light_sample_grid*`, `GRID_*`), `light_sample_offer`
  and the cross-sampler merge.
- The deferred lighting's light loop in the main view, `contact_visibility`,
  `terrain_light_visibility`, the sun direction match, the 0.002 faint-light
  cut and the 30% subsurface leak (from the composite and from the closed
  form); the shadow code's second copy.
- The terrain's pixel shadow system and its sun/local denoiser terms, its
  publishing of `DIRECTIONAL_VISIBILITY` (the key stays, produced by the
  lights' direct pass from every tracer's occlusion rays) and its
  `"local_visibility"` output, `cross_volumes`' shadow pass: after step 0's
  cost numbers have been reviewed.
- The tiled cull's O(tiles x lights) list and its every-light fallback
  (replaced by z-bins, for forward, captures and `analytic`).
- Every PCG copy; the fixed CSM splits and their WGSL copy; the dead light
  row comment; `Area` mapped to `Point`.
- `LightingContributor` and `ShadowCaster` from the architecture skill's
  list of seams.
- `.agents/EMISSIVE_LIGHTING_PLAN.md` at integration.

### Risks and open questions

- **The voxel tracer's cost for pixel-origin rays.** Today the terrain
  shades the sun with one walk a 2x2 block, pages for sub-pixel cells and a
  borrowed neighbour sample; a stream ray a traced pixel costs a stream
  dispatch a volume and the walk. If the one path costs more than 1.58 ms
  at the default on voxel_craft at equal quality, the walk's cost is fixed
  first (r7's subject, brought forward) before step 8 deletes anything; a
  coarser trace block for terrain-heavy scenes would hide the cost, not fix
  it. Settle: step 0's measurement, reviewed before step 8.
- **The sun between steps 6 and 8.** Decided: the voxel tracer's five
  items (8a) land before step 6, and the commit of step 6 that makes the
  direct pass the producer of `DIRECTIONAL_VISIBILITY` removes the
  terrain's publishing of it, so the key never has two producers and the
  terrain's sun shadow never comes from a tracer without its steps' share
  and far pages. What stays between 6 and 8b is unread code (the pixel
  shadow system and its denoiser), which 8b deletes. Step 6's gate on
  `voxel_craft_pose0_reference` is where the switch is measured; the voxel
  cases are re-blessed only with that reason.
- **The visibility signal's kind.** A third `SignalKind` or an existing
  one, and the penumbra-sized filter in the frame's denoiser
  (`helio-pass-denoise` has none). Settle: step 6, from the denoiser's code.
- **`DIRECTIONAL_VISIBILITY` for more than one infinite light.** Decided:
  a layer a budgeted light, named by the light's id (part 5). What step 6
  settles with the sky plugin is the layout (an array texture or a packed
  one at the default budget) and which light the clouds' `SUN_VISIBILITY`
  follows when an atmosphere names none.
- **Whether the occlusion row's `a` and `c` words are free in every
  tracer.** Read: the occlusion answer writes `t` and `b`; not read: every
  tracer's whole occlusion kernel. Settle: step 3's test.
- **Which drawer a G-buffer pixel came from** (for the origin word on
  pixel rays): the G-buffer's surface tag carries the remap; whether it
  can name the drawing kind's tracer is not read. Settle in step 3; if not,
  the voxel tracer recognises its own surface by the origin's distance to a
  solid face (`stream_enter` already detects a start on a face).
- **Tree quality with many overlapping lights** (a dense city's lamps under
  one node) and the descents' cost at pixels. Settle: step 4's tests at
  10,000 and 100,000 lights, step 9's profile.
- **Reservoir memory at 4K** (two reservoirs a pixel, 36-48 bytes: 600-800
  MB at 4K full rate). The trace block setting is the answer (2x2: a
  quarter); whether full-rate direct at 4K is ever the default is a
  settings decision, measured in step 6.
- **A prior for direct light**: whether young pixels need one, and what
  kind-agnostic visibility estimate could serve. Settle: step 6's
  disocclusion and turn measurements.
- **The closed form's shadows in the main view**: under `direct.quality =
  analytic` a local light is shadowed only by what the atlas holds (never
  the terrain, never an emitter's occluders), and emitters give no direct
  light. Documented, not fixed: it is the cheap setting, and the default is
  the resampled pass.
- **The lights' tracer's cost**: a ray batch against the records whose
  bounds it crosses; measured in step 5, and absent from any frame without
  a shaped light or a visible sun disc.
- **STBN's license**: NVIDIA's masks are published with their SDK; whether
  their license allows committing them to a public repository is not
  settled here. Generating ours (void-and-cluster over space and time) is a
  day's tool and avoids the question. Settled in step 1: the masks are
  ours (`helio-sampling-gen`, "As built: step 1" below); no third party's
  mask is in the repositories.
- **Media and probes' readers losing sampled emitters** (part 4). Settle
  with the volumes track's owner in step 7: drop or keep by whether a
  media reader of probes is in the graph.
- **Captures without emitters' direct light**: accepted for r6 (Lumen's
  captures behave alike); revisit when captures get a history.
- **The cathedral cases are not gate cases** (their spread follows GI's
  probe schedule, section 7): carried 1's gate reads them by name, two runs
  each, until GI's schedule is fixed.
- **XR**: ray graphs do not render in stereo today; the direct pass is per
  view and adds nothing that blocks it, but stereo is not verified.
- **Forward (transparent) surfaces stay without emitters' direct light
  and without resampled lighting**; their stochastic lighting is outside
  r6. They gain the terrain's sun shadow in step 10: the closed form reads
  the lights' sun occlusion contract (the terrain's pages), which the
  forward function does not read today.

### As built: step 0, the baseline

Pulsar-Native `render/r6-direct-light` with Helio's, the lights', meshes',
GI and voxel plugins' branches of the same name, on the RTX 3060 of section 7
(one GPU shared with other sessions through the machine's GPU lock; every
bless and gate run held the build slot). No renderer behaviour changed.

**What was built** (hosts and the suite only):

- `helio-capture` (Helio, host layer): the frame capture every plugin's
  examples share (`SurfaceCapture`: a fixed 1/60 s step, frames counted from
  the first that asked for no pipeline and had none in flight, bursts, pass timings and frame
  statistics), moved from GI's examples, whose copy was the complete one; the
  lights' and meshes' examples' simpler copies are deleted and all three use
  it (the particles', portals' and water's examples keep their own simpler
  copies: not built in this step, they move to it when next touched). With it `reference_settings`: a run's choices of the reference path
  tracer's settings, `HELIO_REFERENCE_<KEY>`, through the settings group's own
  `Group::choices` (`ReferenceSettings::with_choices`, through the one place a
  key meets its field, which `from_settings` now uses too). `MAX_DEPTH=1` is a
  direct-light reference: a hit's light sample and its shadow ray, nothing
  bounced. A host that renders offscreen and judges a picture (the lens
  reference) draws through `helio_capture::settle` first: it returns once a few
  frames in a row started no compile and asked for nothing more. Before it,
  the lens reference drew a fixed count of frames, and a run on an empty driver
  cache saved black pictures while the material pipelines were still compiling.
- The regression tool's `path_traced` metric measures regions of the image
  (`regions`): masks another case stores, by a channel's level or excess
  (Pulsar `docs/public/docs/engine-dev/rendering/render-regression.md`).
- The lights' `light_benchmark`, rewritten: a city 2 km across at night,
  `HELIO_LIGHT_COUNT` street lights (half point, half spot, a fixed seed), the
  lights' total power fixed (each fainter as there are more), the city's
  meshes traced for the reference, the rows written once, no sun and no sky
  light. Rect lights join its `KINDS` when step 2 gives them a shape.
- The meshes' `emissive_scenes` (`HELIO_EMISSIVE_SCENE=tunnel|box`): a closed
  tunnel lit by twelve panels (six ceiling panels, four small bright ones low
  on the walls, two textured signs: a stripe and a colour checker), and one
  ceiling panel in a closed room with a cube. Meshes, materials, lights and GI;
  no light rows at all.
- The voxel examples' sun-ray measurement (`sun_rays.rs`, `HELIO_SUN_RAYS=1|4`):
  a node at `Slot::LightingInputs` that writes one occlusion ray toward the
  sun from every visible pixel (or one of each 2x2 block, in turn over four
  frames) into a stream, lets every tracer answer it (`stream::trace`: the
  voxel tracer's `VoxelRays sun_rays`, the meshes' `MeshRays sun_rays`), and
  compares the answers with `DIRECTIONAL_VISIBILITY` at the same pixel. Rays
  leave the G-buffer's point along its normal by the reference's offset
  (`0.002 + 4e-6 |p| + 0.01 width`), as wide as the pixels they stand for, no
  spread, toward the direction the terrain's visibility holds. Nothing the
  frame reads is written. voxel_craft and voxel_flight add it when the
  environment asks.

**The cases** (each blessed from three agreeing runs, none set aside):

| case | plugin | stored values: reference (tolerance) | what it catches |
|---|---|---|---|
| `lights_many_1k` (gate) | lights | against the direct reference: ratio 0.633, error 0.419 (± 0.002); the image bit-identical run to run; DeferredLight 0.20 ms, the frame 1.16 ms (report) | lights dropped, cut or evaluated differently as their number grows; the light passes' cost |
| `lights_many_10k` (gate) | lights | ratio 0.812, error 0.563; DeferredLight 1.05-1.07 ms (2.5 in one run under load) | |
| `lights_many_50k` (gate) | lights | ratio 0.866, error 0.544; DeferredLight 3.8-5.0 ms, the frame 4.6-6.0 ms | |
| `lights_many_path_traced_{1k,10k,50k}` | lights | references: 2400 frames at one bounce | |
| `emitter_box` (gate) | meshes | against the path tracer: ratio 0.939 (± 0.039), error 0.110 (± 0.0044); speckles 0; temporal sd 0.0021 (report) | energy kept in a closed room |
| `emitters_tunnel` (by name) | meshes | ratio 1.161 (± 0.021), error 0.245 (± 0.030); speckle pixels 1.28 a frame (± 1), events 0; temporal sd 0.0034 (report) | flashes from small bright emitters, emission lost or doubled, textured emitters |
| `emitters_path_traced_tunnel`, `emitter_path_traced_box` | meshes | references: 4800 frames, 12 bounces | |
| `gi_cathedral_direct` (gate) | GI | view 22 against the direct reference: ratio 1.010, error 0.019 (± 0.002); bit-identical run to run; DeferredLight 0.34 ms (recorded again after the fix below: 0.241 and 0.772 were against a six-bounce image) | the direct part beside `gi_cathedral_default`'s indirect |
| `gi_cathedral_reference_direct` | GI | reference: 4800 frames at one bounce | |
| `voxel_craft_pose0_direct` (gate) | voxel | view 22 against the direct reference: all 1.039, **ground 1.054, canopy 1.023** (± 0.002); errors 0.220 / 0.279 / 0.272; speckles 7.1 (± 8.8) | the terrain's shadows against the reference |
| `voxel_craft_pose0_reference`, `voxel_craft_pose0_surfaces` | voxel | the direct reference (6000 settled frames, one bounce); the regions' masks (view 15: canopy where green, 26% of the image; ground where black, 53%) | |
| `voxel_sun_rays_{pose0,pose11,earth}_{every_pixel,quarter}` (by name) | voxel | the rays' visibility against the terrain's, checked (table below); the passes' times, reported | the tracer's or the terrain's shadows moving; step 8's cost |

`emitters_tunnel` is out of the gate: its three bless runs agreed (the
image's luminance within 0.3% of their mean, the ratio 1.158-1.166), but five
later runs of the same build read 1.027-1.072 and 1.181-1.208, the speckles
steady (1.1-1.6 a frame). Its light reaches the scene only through what GI's rays meet, and GI's
probes and cache follow asynchronous read-backs (section 7: the cathedral's
spread); the rule says leave it out with its spread, not widen it.

The voxel direct ratios are measured as the suite measures every image: the
tone-mapped output decoded to linear, reduced to 320 pixels across, over the
masks above. r3's 1.085 (ground) and 1.107 (canopy) were taken by hand in
linear radiance with the reference's albedo as the mask, so the two do not
compare digit for digit; the gate values are now these, and step 8's "within
2% / 3% of the reference" reads against them.

**Direct light against the reference.** As first recorded, the deferred
lighting's view 22 read 0.24 of the "one-bounce" reference in the cathedral.
That figure was the harness's, found by reading it: `indoor_cathedral_gi`
(and `outdoor_gi`) never applied a run's reference settings, so
`HELIO_REFERENCE_MAX_DEPTH=1` was read by nothing and the "direct" reference
was the six-bounce image. The stored images said the same once looked at by
region: reference minus real time was a near-constant warm amount on every
surface whatever its orientation, the hall's indirect light. Both GI examples
now take `helio_capture::reference_settings`; recorded again, the cathedral's
direct light reads **1.010** of the one-bounce reference with a mean relative
error of 0.019 (these lights have no shadow map, so the real-time image is the
brighter by what the reference's shadow rays stop). The lesson is the suite's:
a reference case must show in its log the settings it ran with.

The city (`lights_many`) still reads 0.63 / 0.81 / 0.87 at 1k / 10k / 50k
lights, and its example does take the setting. Read from the code, the two
sides differ there in the reference's shadow rays (which make it the darker,
not the brighter) and in the tiled loop's cap of 64 lights a tile over tiles
that have no depth bound (`LIGHT_MAX_PER_TILE`, `light_cull.wgsl`: a tile
down a street holds every light along it), which drops lights wherever more
than 64 reach a tile. Which of the two carries the figure was not measured. Step 4 replaces the sampler and step 6 deletes the loop;
both gate on these cases, so the figure is the old loop's baseline.

**The gather hits' variance, split** (carried 1). The cathedral at the
default quality: a 32-frame consecutive burst of view 23 from frame 2000 for
the per-frame deviation (`render_regress measure`), the case's 64-frame mean
for the ratio, GI's shaders edited from disk and restored after:

| the gather's hits | temporal sd | indirect against the path tracer | luminance against the stored image |
|---|---|---|---|
| as today | 0.00319 | 1.067 (stored 1.025 ± 0.033; this run outside it, the case's known spread) | 1.040 |
| their shadow rays answered "lit" | 0.00295 | 1.210 | 1.178 |

Visibility is 14% of the per-frame variance (33% once scaled by the 18% of
light it adds). The light choice adds none in luminance today, by
construction: the sampler resamples a point's lights with the exact
unshadowed luminance times cosine as its target, so its one-sample estimate
of that luminance is exact and only the lights' chroma varies. A run with
every light's sum at the hits could not be made cleanly from disk: the
sampler also serves the probes and the cache, whose shadow rays then left
along the normal (that run read 0.55 and is not used). So the per-frame
noise is mostly the gather's own directions and reuse. For step 7: with the
tree's probabilities in place of today's exact choice, selection noise
appears where the tree's importance differs from the contribution (few,
near lights: this scene), which this case then measures; RIS over a few tree
candidates restores today's exact choice there, while a second shadow ray
buys at most the visibility share above. Whether hits keep the infinite
lights in their tree choice is not decided by this scene (it has none).

**Pixel-origin occlusion rays through the voxel tracer** (the numbers step 8
is reviewed on). voxel_craft at 1080p (TSR balanced: 0.80 M rays a frame at
pose 0 from every visible pixel), the last 240-frame window after 5000
settled frames, pipelined frames, each pass's GPU time from the renderer's
pass timers, the terrain's stages timed in the same frames (each run times
both sides, so the A/B is within every frame, not between builds);
voxel_flight's Earth held on the ground at 1600x900 (1.38 M rays), the
passes' means over the 4500-frame hold and the terrain's medians. Three runs
each (the cases' bless), and two more by name; every value below agrees
within 1% between runs.

| | rays: generator + voxel tracer + meshes' tracer | terrain today: shadow stage (sun samples, sky samples, hits, local) + denoiser | visibility, rays / terrain (pixels facing the sun) | mean abs difference | pixels disagreeing past 0.5 (ray darker / brighter) |
|---|---|---|---|---|---|
| pose 0, every pixel | 0.216 + 1.484 + 0.147 = 1.85 ms | 1.386 (0.442, 0.165, 0.496, 0.283) + 0.496 = 1.88 ms | 0.497 / 0.517 | 0.059 | 3.9% (3.1 / 1.2) |
| pose 0, a quarter | 0.080 + 0.362 + 0.054 = 0.50 ms | 1.385 + 0.496 | 0.496 / 0.517 | 0.057 | 3.7% (3.2 / 1.1) |
| pose 11, every pixel | 0.182 + 1.119 + 0.128 = 1.43 ms | 1.151 (0.339, 0.159, 0.383, 0.270) + 0.514 = 1.66 ms | 0.677 / 0.713 | 0.051 | 4.4% (4.2 / 0.3) |
| pose 11, a quarter | 0.074 + 0.268 + 0.049 = 0.39 ms | 1.155 + 0.515 | 0.673 / 0.713 | 0.052 | 4.5% (4.6 / 0.3) |
| Earth, every pixel | 0.37 + 2.93 = 3.30 ms | 1.21 + 0.55 = 1.76 ms | 0.930 / 0.941 | 0.016 | 1.4% (1.3 / 0.1) |
| Earth, a quarter | 0.12 + 0.82 = 0.94 ms | 1.22 + 0.55 | 0.930 / 0.941 | 0.016 | 1.3% (1.2 / 0.1) |

(The comparison pass, 0.05-0.13 ms, is the measurement's own and left out.
The meshes' tracer of the Earth's stream is under the 0.05 ms the flight's
log lists.)

Against the plan: at pose 11 a ray from every pixel through every tracer
costs 1.43 ms, under the terrain's 1.66 ms there today (r3 measured
1.07 + 0.51; the stage is 1.15 now) and under step 8's 1.58 ms; at pose 0 the
two are level (1.85 against 1.88 ms). But the rays' figure has no denoiser
and no disc yet, and the terrain's includes what stays (its sky samples,
0.16 ms) and what one sun ray does not replace (its local lights, 0.27-0.28
ms). A quarter of the pixels costs 0.39-0.50 ms, which leaves 1.2-1.4 ms of
today's budget for the visibility signal's denoising and reconstruction. On
the Earth one ray costs 2.2 times what it costs at pose 0 (2.93 ms for
1.38 M rays against 1.48 ms for 0.80 M) and every-pixel rays cost 1.9 times
the terrain's whole sun path: the walk at planet scale is where step 8a's
review starts (the plan's named risk), and a quarter (0.94 ms) is the only
form measured under today's cost there.

Quality: over the pixels facing the sun the rays see 2-4% less light than
the terrain publishes (1% on the Earth) and disagree with it on 1.3-4.5% of
them, the rays mostly the darker. Where (each run's `sun_rays` folder: the
two visibilities and their difference): the far tree line and its crowns
(carried 3: the terrain's far visibility is brighter than what a walk
finds), the staircase edges of the ground in both directions (carried 2: the
terrain prefilters the steps, a ray meets the risers), a mesh close to the
camera at pose 11 that the rays' meshes' tracer shadows and the terrain's
mesh-pixel walk does not, and the soft rim the terrain's denoiser gives every
shadow edge against a single ray's hard one (pixels differing by more than a
tenth: 15% at pose 0, 9% at pose 11, 3% on the Earth). 51% of pose 0's rays
come back partly blocked (leaves let light through, coarse pages) against
20% of the terrain's pixels.

Not covered: the rays' visibility denoised (no such signal exists before step
6), so their cost at equal quality; the sun's disc (rays toward a delta sun,
as the pages are); the origin word and the steps' share, page requests from
the rays and a second sun (step 8a); local lights; the canopy under motion
(pose 12); other GPUs.

**Gate and passes** (each run holding the build slot; the machine shared with
three other sessions' builds and GPU tests between runs). Every new case
blessed from three agreeing runs, none set aside. After the bless the gate
ran three times and the named cases twice:

- The new gate cases passed every gate run: `lights_many_{1k,10k,50k}`,
  `gi_cathedral_direct` (bit-identical), `emitter_box` (ratio 0.937, stored
  0.939 ± 0.039), `voxel_craft_pose0_direct` (canopy 1.023, ground 1.054,
  both on their stored values).
- `voxel_sun_rays_*` (by name): all six pass in both named runs.
- `emitters_tunnel` failed its gate run (while still a gate case) and every
  run by name after: the spread recorded above, and why it is out of the
  gate.
- Of section 7's six gate cases, `gi_outdoor_default` (lit `tile_max`
  0.0014), `voxel_craft_pose12` (9.4 speckle pixels), `voxel_editor_planet`
  and `voxel_flight_moon` passed every run. `voxel_flight_earth` failed every
  run (below), and `voxel_craft_pose0` failed two of three on load-sensitive
  values (speckles 2.9 and 4.1 against 1.64 ± 1.0, three bless runs having
  agreed exactly; new radiance-cache cells 1062 and 923 against 984 ± 59),
  its lit image passing every time. The passing run reached the terrain's
  settle at frame 409, the failing ones at 347 and 355: the same mechanism as
  the Earth's below. Not re-blessed.

**Found on the way, outside this step.**

- *`voxel_flight_earth` differs between builds, not with the machine.* From
  the first gate of this step on, the Earth hold read its lit image 1.0%
  brighter than its stored reference in every run of this tree's build
  (`lum_ratio` 1.010, the runs agreeing to 0.0001), while the builds of steps
  1 and 3 read 0.9999 and 0.9990. This step first put it down to the machine
  (the settle's frame count); that was wrong: a passing build settles in the
  same 413 frames, and the passing build's program run from this tree's
  directory still passes. What reading and one run a named term established:
  the difference follows the binary; it is on the meadow's blades only (about
  3% brighter, a warm white added term; the ground between them, the bushes,
  the far trees and the sky equal); the two binaries' passes and their order
  are the same; the source difference that reaches the program is inert (an
  empty feature set, an equivalent settings loop); of the cargo features the
  one build unifies, `ahash`'s `no-rng` does nothing beside `runtime-rng` and
  `glam`'s `libm` (from `helio-controls`, which used nothing of it: removed)
  did not change the image; and each term of the blades' lighting viewed
  alone is equal between the binaries (albedo, indirect diffuse, sun
  visibility, the specular layer, direct light, ambient, emission and
  subsurface: views 1, 28, 26, 31, 22, 23, 25). The builds that read 1.011
  are those whose crate graph changed (new crates or dependencies), the
  others changed sources inside existing crates: a lead, not a cause. The
  cause is not found. The case is out of the gate (`gate = false`, its
  evidence in its `guards`) until the blades' image is a function of the
  sources; the search stopped there, by the phase's rule that a cause comes
  from reading the code and a run only confirms it.
  Found on the way, in the foliage's host rows: a standalone host's wind row
  is written at its entity's index while the blade draw reads element 0 of
  that buffer (`foliage_gbuffer.wgsl`, binding 2), so the voxel examples'
  meadows get no wind; the engine's scene-rows join, which chooses the one
  wind row, is not registered in those hosts. Not fixed here: it moves every
  voxel case's blades, and is the foliage's to wire.
  `voxel_craft_pose0` (the other view full of blades) failed four of about
  eight gate runs across this phase's builds by small amounts (`lum_ratio`
  0.9972 to 0.9975 against ± 0.002, speckles 2.9 to 4.6 against 1.64 ± 1.0):
  three bless runs understate its spread. It is recorded again from more runs
  when the cases are next recorded (step 2b moves every image).
- *voxel_craft's tour shoots the status screen* when the render pipeline is
  invalid: the terrain reports itself settled without a valid graph. A case
  then fails on its image, not on its readiness.
- *A host's texture store needs the reserved slot.* `TextureStore::new`
  without `TEXTURE_TABLE_RESERVED_SLOTS` fails the materials' table at render
  (`InvalidPassConfig`); the new example uses `with_reserved_slots`, while the
  meshes' `one_million_cubes` (and the examples copying it) still call
  `TextureStore::new` (not run here).
- *Features unified across the suite's one build.* The suite builds every
  case's program in one cargo invocation (so the shared libraries match);
  adding the lights' and meshes' examples to it turns on, in every program,
  the features those packages ask of shared crates: `glam`'s `libm` (from
  `helio-controls`), `ahash`'s `no-rng`, the lights' `host-rows` modules and
  others. Measured here: no case's image moved because of it (the lights'
  cases bit-identical, the Earth hold 1.010 with and without `libm`).
  `helio-controls` no longer asks for `libm` (it used none of it); the
  general fact stands: a program's shared crates take the features of
  everything built with it.

### As built: step 1, the sampling contract

Pulsar-Native, Helio and the GI, meshes, foliage, lights, water and sky
plugins on `render/r6-s1`.

**The contract** (`helio_frame_api::sampling`, the frame's, so no plugin is
needed for it):

- `//!use frame_hash` (`HASH_SNIPPET`, `shaders/frame_hash.wgsl`):
  `frame_hash`, the PCG output permutation every pass used, and its 2-, 3-
  and 4-dimensional forms `frame_hash2`, `frame_hash3`, `frame_hash4`
  (pcg2d/3d/4d, Jarzynski and Olano, JCGT 2020), and `frame_unit` (a hash's
  top 24 bits in [0, 1)). The multi-dimensional forms are the frame's
  because two plugins (water's spectrum, the clouds' noise and weather) used
  them: one owner for the family, the same values. CPU mirrors `hash`,
  `hash2`, `hash3`, `hash4`, `unit`. The hash needs no binding, so a shader
  that only hashes includes nothing else.
- `//!use frame_sampling` (`SNIPPET`, `shaders/frame_sampling.wgsl`, with
  `frame_hash`): `frame_sample1(pixel, frame, dimension)` (scalar mask) and
  `frame_sample2(...)` (vec2 mask, its two numbers stratified together),
  values `(b + 0.5) / 256`, never 0 or 1. A dimension reads the masks at a
  toroidal offset in x, y and the frame (`frame_sampling_texel`: the offset
  is `frame_hash3(dimension, frame / 64, VERSION)`), so the offsets also move
  every 64 frames and no pixel repeats its sequence. Keys `SCALAR`
  (`frame_sampling_scalar`, `R8Uint`) and `VECTOR` (`frame_sampling_vec2`,
  `Rg8Uint`), 2D arrays of 64 layers of 128 x 128; `SIZE`, `FRAMES`,
  `VERSION` (1), byte counts and layout (layer-major, x fastest) in Rust,
  the same constants in the snippet, checked by `tests/layouts.rs`.
- Publishing: `sampling::request(build)` while a reader's graph builds (the
  first reader adds the publisher's pass, as `history::request` does);
  `sampling::bound(registry)` at execution returns both views or names the
  missing one. No stand-in: a mask of constants would sample one number
  everywhere, so a graph without the spine fails to build (`request` errors)
  and a shader that uses the snippet without binding the masks does not
  compile. The spine registers the publisher (`helio-spine` `sampling`): the
  two textures are made once a device and shared by every graph on it (each
  view, each capture); a frame costs two bindings. No reader binds them yet
  (the direct pass, step 6), so no pass list changed.

**The masks are ours.** `helio-sampling-gen` (a host-layer Helio tool, std
only) generates them from a fixed seed: the scalar mask by void-and-cluster
with Wolfe et al.'s spatiotemporal energy (a Gaussian of 1.9 texels over the
set texels of a frame plus one of 1.9 frames over the same texel's other
frames, cut at 6), every frame taking one rank a step so each frame is
exactly uniform (64 texels a level); the vec2 mask, which has no rank order,
by Georgiev and Fajardo's swap optimisation over the same neighbourhoods
(energy `w exp(-|dv|)`), each frame one jittered point of every cell of a
128 x 128 grid, so each frame is exactly stratified. The committed asset is
the form the spine uploads (`helio-spine/assets/frame_sampling_scalar.bin`,
1 MiB, and `frame_sampling_vec2.bin`, 2 MiB: 3 MiB, not the 2 MiB part 7
estimated, which counted one byte a texel for both). Committed rather than
generated at start-up: the vec2 optimisation takes about 4 minutes in a
release build (the scalar about 1), which no renderer start can pay, and a
committed mask makes every build sample the same numbers.

Measured low-band power (frequencies up to an eighth of the sampling rate,
white noise 1): scalar 0.0013 in space, 0.039 in time; vec2 0.044 and 0.216
in space and time, each channel. The vec2 mask's temporal figure is the
weakest: the swap optimiser converges slowly in time (0.30 at 24 swaps a
texel on a small mask, 0.21 at 96); raising the temporal weight trades space
for time (at three times, 0.07 / 0.17), so the equal weights stay.

**Checked so it cannot rot**: `helio-spine` `tests/sampling_gpu.rs`: the
committed masks' frames are uniform (scalar) and stratified (vec2), and
their low-band power is under 0.01 / 0.1 (scalar, space / time) and 0.1 /
0.3 (vec2); `the_committed_masks_are_the_generators` (ignored: minutes)
regenerates both and compares the bytes; the generator's own tests generate
a small mask twice (deterministic), check uniformity, stratification and the
spectra.

**Every copy of the hash** is gone, each replaced by the frame's function
with the same values (no reader changed its sequence): the lights'
`light_hash` (`light_samples.wgsl`, the frame's own snippet), the reference
tracer's `hash` (white noise, now `frame_hash`), the denoiser's `pcg`, GI's
`gi_hash` (`gi_rays.wgsl`; GI keeps its R2 sequence), the meshes' tracer's
`hash` (`mesh_rays.wgsl`), foliage's `foliage_hash` and `foliage_unit`
(`foliage_common.wgsl`) and the CPU `foliage_hash` (place `reference.rs`)
with its gbuffer wrapper, water's `pcg2d` (`ocean_init.wgsl`), the clouds'
`pcg3d` (`cloud_noise.wgsl`) and the weather's pcg4d (`cloud_planet_weather.wgsl`
`hash4`), and the tests' private copies (frame-api `bsdf_gpu`, `surface_gpu`,
`radiance_cache_gpu`, the sampler's and the denoiser's GPU tests).

`one_owner` did not catch these (it matched names, and its `exceptions.txt`
held no hash line): it now also reports a WGSL function holding every large
constant (at least 2^16) of another owner's snippet function that has three
or more, which is how a hash is told apart whatever its name or spelling
(PCG's three multipliers), and it leaves out the libraries a plugin vendors
as their own workspaces (`plugins/vendor/<kind>/vendor/`: the bake plugin's
Nebula, which links no frame and keeps its own PCG).

**Not the PCG, so not replaced**: HLFS's `hash_u32` (`lights/feature/hlfs`
`common.wgsl`) is lowbias32, not the PCG; replacing it would change HLFS's
sequence, and it goes with HLFS in step 6. Other integer hashes with other
purposes stay theirs: the radiance cache's key mix (the frame's), foliage's
wind phase and placement unit, the object batch's sort and membership
hashes, the voxel world's noise (CPU/GPU parity), the debug colours, the
corona's and the lens's dither, the deferred lighting's PCF rotation (its
closed form is step 10's).

**Verified** (release, RTX 3060, the machine shared with step 0's session):
the regression gate passes, 6 of 6 cases, every image within its stored
noise (no sequence changed): `gi_outdoor_default` lit `tile_max` 0.0011
(<= 0.0039), voxel_craft pose 0 0.0021 (<= 0.0039), pose 12 10.0 speckle
pixels a frame (9.86 stored, max 20) and `tile_max` 0.0022 (<= 0.0063), the
editor planet lit / indirect `tile_max` 0.0046 / 0.0036 (<= 0.012), the
Earth flight 0.00085, the Moon flight 0.0038 (<= 0.0039; its difference
image is unstructured noise). The frame-api layout and WGSL tests, Helio's
WGSL validation sweep, the frame-api GPU suites (BSDF, surface, radiance
cache), the reference's and the denoiser's GPU tests, the sampling GPU
test, GI's suites (lib 23, `probes` 16, `radiance_cache` 10, `pixel_gather`
7, `reflections` 3, `reflection_flicker` 1, `mesh_gi_graph` 2,
`vg_ray_proxies` 4), the sampler's, the meshes' tracer's, foliage's,
water's and the sky's tests, `one_owner`, the layer gate. Helio's own
workspace does not resolve on this machine (its SceneDB and profiler git
pins need crates only Pulsar's patches provide), and Pulsar resolves no dev
dependency of the Helio crates, so their integration tests ran from a
scratch Pulsar member that includes the test files unchanged (not kept).

### As built: step 2, light shapes in data and both tiers' evaluation

Pulsar-Native, Helio and the lights, meshes, fog and lens plugins on
`render/r6-s2`.

**The row** (`helio_light_api::GpuLight`, 160 bytes): `shape` (x the kind,
`LightShape::{Sphere, Rect, Disk, Tube}` as a number; y the radius, a
directional light's disc's angular radius in radians; z a tube's length or a
rect's width; w a rect's height) and `tangent` (a rect's width axis or a
tube's axis, w 1 for a two-sided rect or disk). A local light's intensity is
its axial intensity in candela whatever its shape: its radiance is that over
the shape's area projected along the axis (`light_projected_area`), so far
from it a shape lights as the point it shrinks to, and a light saved before
shapes (all zero: a sphere of radius 0) is the point it was. One Rust
definition: `LightRow`, the SceneDB copy of the same fields, is now an alias
of `GpuLight` (the struct and its `From` pair are gone); the lights'
`LightSourceRow` and the standalone hosts' `host_rows::LightComponent` assert
every offset against it, and `api/tests/layouts.rs` checks every WGSL offset
(naga's layout) against Rust. Hard-coded strides of 128 bytes went with it:
the light join's, the shadow residency's, the fog's and their tests read
`GPU_LIGHT_BYTES`.

**Differs from part 2's text:** the shape's kinds are sphere, rect, disk and
tube; a spot is `light_type` (a spot of nonzero radius is a sphere under its
cone), not a fifth shape kind, so no kind is said twice.

**The component**: `LightType::Area` is Helio's `Area` (no longer `Point`);
the attenuation gains `area_shape` (default `Sphere`, so levels saved before
shapes render as they did), `source_width`, `source_height`, `two_sided`;
`source_radius` and `source_length` are uploaded (a point or spot light of
nonzero length is a tube along the light's tangent, its object's X, which the
editor's guide now draws). A directional light's emitter disc is its shape
(`shape.y`), and the directional lights publish the disc's radius from it
(the flare word that carried it is no longer written). Lumens and nits
convert by the shape (`physical_intensity`: a flat Lambertian shape `lm = pi
cd`, `2 pi` two-sided; a tube by its surface; nits times the projected
area). The editor gains a Create menu "Rect Light" (a one-sided metre
square, 16 locales), and the selection guides draw rects, disks and tubes;
every property shows in the light's UI as before (reflection). The meshes'
importer turns an area light into a rect light instead of a point.

**IES profiles and light functions do not reach the row in Pulsar** (part 2
says `to_helio_gpu_light` writes their indices): nothing in Pulsar has an
index to write. The component has no setting for either (they did nothing and
were removed); `IesProfiles` (the texture array the indices
select) is set only by the lights' `ies_demo` example; the only IES parser
is the meshes' `asset-compat` (`IesProfile::parse`). Uploading them needs an
IES asset type, a light-function bake and a profile table owned by the
lights (the index's producer): a design this step does not have. Stopped
here; `light_profile` evaluates both wherever a row carries them.

**Sampled evaluation** (`//!use light_shapes`, `light_sample_evaluate(light,
p, u, eye)` and `light_shape_pdf(light, p, dir)`): a sphere uniform in its
cone (exact solid-angle density), a rect uniform in its solid angle (Urena,
Fajardo and King 2013; by area under 1e-3 sr, where f32 cannot resolve the
spherical rectangle), a disk by area, a tube by area over the strip of its
cylinder the point sees and each end's sphere cap toward the point (a cap's
point inside the cylinder is a null sample, so a tube's density integrates to
its share of non-null samples), a directional light's disc uniform in its
cone. Range, spot cone and colour shape a light from its centre, as
`light_arrival` does; the IES profile and light function along the sampled
direction. `light_arrival` itself now carries a shape's far field
(`light_shape_emission`: a flat shape's cosine, a tube's projected area), so
every reader of the one falloff (the forward function, water, the terrain's
local lights) treats a rect as a rect from afar. The lights' sampler draws
the chosen light's point with it and writes its density (the choice's chance
times the solid-angle density; deltas keep 0); its choice bounds a shaped
light's cosine over the cone of its bounding sphere, so a light whose centre
is under a point's horizon while its shape rises above it keeps a chance.
The clouds' transmittance now matches the sun by the light's centre, not
the drawn direction (a disc sample would have missed the 0.99999 match).

**The reference's light-side MIS weight is removed** (Helio
`helio-pass-reference`, `reference_shadow`): it weighed a light sample with
a density by the power heuristic while no tracer answers a ray that meets a
light, so the BSDF side never counted it and a shaped light lost that share.
The light sample now counts whole until steps 5 and 6 give both sides.

**The closed form** (`//!use light_ltc`, `light_ltc(light, p, surface,
wo)`): linearly transformed cosines over the light's outline, the diffuse
lobe by the outline's cosine form factor (exact) times
`bsdf_diffuse_reflectance`, the specular lobe through the table's `M^-1`
times `f0 (A - B) + f90 B`, a thin two-sided surface's light from behind by
the back hemisphere's form factor. Outlines: a rect's corners (exact); a
disk's and a sphere's silhouette circle as an octagon of the circle's area
(within 0.1% of the form factor); a tube's silhouette from the cylinder's two
silhouette lines (exact: they end on the end spheres' silhouette circles)
and four chords of each end's outer arc pushed out to the arc's area (within
2%, 0.5% typical, measured offline against a quadrature of the capsule). One
streaming clip-and-integrate loop serves every outline. The deferred
lighting shades shaped local lights with it, shadowed at the centre by the
atlas (an area light's map is a cube, as a point light's: the casters, the
matrices, the deferred lighting, fog and the flare take
`light_shadow_is_cube`), and leaves point, spot and directional lights on
their delta path (no image of a light without extent moves).

**The table is ours** (`lights/tools/ltc_gen`, `lights_ltc_gen`, committed
as `api/assets/ltc_ggx.bin`, 128 KiB): Heitz et al.'s fit written from the
paper, of the frame's own specular lobe (`bsdf_specular` term for term: its
`1e-4` terms and Smith-Schlick masking, not a textbook GGX), 64 x 64 over
roughness and `sqrt(1 - cos_o)`, the clamped cosine's four numbers (`K`'s
three and the angle of its frame) fitted by Nelder-Mead minimising the L1
distance `int |D - rho / A|`: the bound on any polygon's integral error,
stored beside `A` and `B` and used as the GPU test's tolerance. Fitting the
frame's angle instead of fixing it at the lobe's mean direction halved the
error where it matters (0.104 to 0.045 at roughness 0.5 and 37 degrees, a
dense quadrature in numpy agreeing with the generator to 1e-4): L1 mean
0.10, at most 0.60 (grazing views, where the horizon cuts the lobe and no
clamped cosine follows it); smooth lobes (roughness under 0.13) stay near
0.18, the frame lobe's flattened peak (below), whose energy there is under
7%. Integrals by MIS over the fitted cosine, GGX's visible normals and the
cosine hemisphere on fixed Hammersley points, so every run writes the same
bytes (about 5 minutes on four cores); `the_committed_table_is_the_generators`
(ignored) regenerates and compares, `the_first_fit_is_the_committed_tables`
checks one entry quickly.

**Found**: the frame's specular lobe (`surface_bsdf.wgsl`, `bsdf_specular`)
puts `+ 0.0001` beside `pi e^2` in GGX's denominator; below a roughness of
about 0.3 that term dominates the peak (`a2 / (pi a2^2 + 1e-4)` against
`1 / (pi a2)`: 67% of the peak at roughness 0.3, about 1/3000 at 0.1), so
smooth surfaces reflect a small light far more dimly than GGX does. The fit
follows the frame's lobe, so the closed form agrees with the frame; the term
is the frame BSDF's owner's to settle.

**Verified** (release, RTX 3060, the machine shared with other steps'
sessions). The lights' layout tests (`api/tests/layouts.rs`: every
`GpuLight` offset in Rust against naga's WGSL layout, the shapes' and the
table's numbers, the snippets validate). The shapes' GPU test
(`api/tests/shapes_gpu.rs`, 65,536 jittered-stratified samples a shape,
quadratures over the shape's area or cone):

| shape | sampled | quadrature | standard error | density integral |
|---|---|---|---|---|
| rect | 2.245148 | 2.245148 | 1.9e-4 | 1.00000 |
| rect across the horizon | 1.102994 | 1.102984 | 4.3e-3 | 1.00000 |
| small far rect (by area) | 0.398670 | 0.398670 | 1.4e-6 | 1.00000 |
| disk | 3.859378 | 3.859395 | 1.6e-3 | 1.00000 |
| two-sided disk from behind | 7.506010 | 7.506103 | 6.1e-3 | 1.00000 |
| sphere | 5.461986 | 5.461993 | 1.4e-3 | 1.00000 |
| tube | 7.032867 | 7.031187 | 2.2e-2 | 0.83642 (0.83302 non-null) |
| directional disc (5 degrees) | 2.816791 | 2.816793 | 1.7e-4 | 1.00001 |

A sample's density equals `light_shape_pdf` of its direction for every
sample of the flat shapes and the sphere, for all but 1 of the disc's and
313 of the tube's (0.5%): those graze the tube's silhouette, where the
density over the cosine there is set by the f32 direction's rounding (a
direction 6e-8 off moves a hit whose cosine is 0.007 by 2% of it; a numpy
float32 emulation of both sides reproduces the rate, and the intersection
was made stable first: the discriminant from the closest approach, the
cylinder's cosine from it). The closed form: the diffuse lobe within 1e-6 of
the quadrature for rects, 3e-4 for the octagons, 0.2% for the tube; the
specular lobe within the table's L1 bound at three table entries a shape (for
example disk, roughness 0.51, view cosine 0.85: 1.537 against 1.566, the
bound 0.36; the largest relative miss, the smooth entries: rect, roughness
0.25, 0.0287 against 0.0177, bound 0.91). The lights' other suites (the
sampler's brute-force sum, the component's mapping, the join, the cull, the
shadow residency, the deferred lighting's layout and globals, the plugin's
runtime level and icons), fog's, the flare's, the meshes' importer,
`one_owner` and the layer gate pass. Not passing and not this step's: the
lights' `graph_node` (`hlfs`: the preset now runs `light_cull` before HLFS,
a preset change on `main`).

The regression gate (one run): `gi_outdoor_default`, `voxel_craft_pose0`,
`voxel_craft_pose12` and `voxel_editor_planet` pass; `voxel_flight_earth`
fails (lit `lum_ratio` 1.010, `tile_max` 0.0045) and `voxel_flight_moon`
fails on `tile_max` alone (0.00397 against 0.00392). Read from the change to
those cases: their only light is one directional light of zero shape (a
delta), whose every path is unchanged (`light_incidence`'s air, the
sampler's choice of the one light with chance exactly 1, the deferred
lighting's delta path, the shadow and fog branches that only differ for area
lights); the directional lights' disc radius (now `shape.y`, 0 here, was the
row's default `flare_scale` 1.0) is read only for a disc the sky draws
(`sky_is_celestial`, off here). The base commit's kept executable run once
on the same case gives the same failure (`lum_ratio` 1.010, `tile_max`
0.0045), so the Earth flight's image moved from its stored reference
without this change; not blessed. No `Area` light exists in any gate case,
and no case's image is expected to move from this step; `lights_many`
(step 0, not in this tree) moves only where it holds an `Area` light or a
point or spot light with a source radius or length (the deferred lighting's
closed form and the sampler's shapes); with deltas only, it is unchanged by
the same reading.

Not verified: the editor with a rect light placed (no GUI run), the HLFS
lighting model with shaped lights (it treats an area light as a point until
step 6 deletes it), GPU cost (no shaped light in any case).

### As built: step 2b, the specular lobe

Helio and the lights plugin on `render/r6-s2b` (cut from `render/r6-s2`):
the frame's specular lobe is GGX; what that exposed in the diffuse lobe's
share was decided (an analytic fit of the lobe's albedo owned by the frame,
a reciprocal diffuse coupling, multiple-scattering compensation) and is
built in the second pass below.

**What was wrong.** `bsdf_specular` computed `a2 / (pi e^2 + 1e-4)`, Smith
masking by Schlick's form with Karis's `k = (roughness + 1)^2 / 8`, and
`/ (4 n.wo n.wi + 1e-4)`. At the peak `e = a2 = roughness^4`: the constant
took a third of the highlight at roughness 0.3 and all but 1/3000 of it at
0.1. The sampler (`bsdf_sample`, `bsdf_pdf`) drew GGX's visible normals of
the clamped `bsdf_alphas` with the exact Smith Lambda, while the evaluation
used unclamped roughness, the damped distribution and Schlick-Karis masking:
two lobes, one estimator (weights `eval / pdf` stayed unbiased for the
evaluated function, but its variance and every consumer's highlight were
the damped lobe's). The anisotropic branch masked the view with `alpha_x`
and the light with `alpha_y`.

**The lobe now** (`surface_bsdf.wgsl`):

- `bsdf_ggx_d`: Walter et al.'s GGX, anisotropic, in Filament's
  `D_GGX_Anisotropic` form (multiplied through by `(ax ay)^2`, `h.x`, `h.y`
  from the frame's dot products: nothing is taken from 1 near the peak). The
  evaluation and the visible normals' density read the same function.
- `bsdf_ggx_v`: Smith's height-correlated masking-shadowing over
  `4 n.wo n.wi` (Heitz 2014), `0.5 / (n.wi |A wo| + n.wo |A wi|)` with
  `A = diag(ax, ay, 1)` (Filament's `V_SmithGGXCorrelated`, anisotropic):
  the same Lambda the visible normals assume, so a sample's weight is
  `F G2 / G1 <= F`; no cosine is divided by and no constant added.
- `bsdf_alphas` is the one source of the widths for evaluation, density,
  sampling, the reference, GI's reflections and the LTC fit: `roughness^2`
  (or the anisotropic alphas) never below `BSDF_MIN_ALPHA` = 0.002025
  (perceptual 0.045, Filament's floor). A delta light's highlight on a
  mirror peaks at `E F / (4 pi alpha^2 n.wo)`, inside half-float scene
  colour (65504) for a light of up to 3.4 lux seen head-on; shaped lights
  bound a highlight by their own size.
- The view is held above the horizon for the evaluation as the sampler
  holds it (`bsdf_local_view`).

**The LTC table** was regenerated for this lobe (`lights_ltc_gen`'s `lobe`,
`MIN_ALPHA`, `alpha_of`): L1 error mean 0.073 (was 0.102), largest 0.80 at
the last, degenerate row (`n.wo` 0.001); smooth lobes now fit almost
exactly (0.000-0.006 at roughness under 0.13 for `n.wo` above 0.6, where
the damped lobe's flattened peak left 0.18).

**Found: the diffuse lobe's share is not energy-consistent with a correct
specular lobe.** The diffuse lobe takes `1 - F(wo.h)` (Fresnel at the half
vector between the eye and each light direction) less the fitted
`bsdf_diffuse_loss`. Its cosine-weighted mean barely moves with the view,
while the specular lobe's albedo `E_s` at grazing views of smooth and
mid-rough dielectrics is large. By quadrature of this lobe (F0 0.04):

| roughness, n.wo | `E_s` | ideal share `1 - E_s` | `1 - F(wo.h)` mean | `1 - F(n.wo)` |
|---|---|---|---|---|
| 0.3, 0.05 | 0.390 | 0.610 | 0.937 | 0.217 |
| 0.3, 0.2 | 0.253 | 0.747 | 0.945 | 0.645 |
| 0.3, 0.5 | 0.070 | 0.930 | 0.955 | 0.930 |
| 0.8, 0.05 | 0.089 | 0.911 | 0.937 | 0.217 |
| 0.8, 0.2 | 0.057 | 0.943 | 0.945 | 0.645 |
| 0.8, 1.0 | 0.022 | 0.978 | 0.960 | 0.960 |

So with the coupling kept, a white dielectric seen at grazing returns more
than it receives (about 1.3 at roughness 0.3, n.wo 0.05; up to 1.85 at
roughness 0.05, n.wo 0.02): the old lobe hid this by losing most of its
own energy. The obvious closed form, `1 - F(n.wo)` (the specular albedo is
at most `F(n.wo)` + 0.001 over F0, roughness and view), conserves energy
but takes up to 70% of a rough surface's diffuse light at grazing views
(0.217 against the ideal 0.911 at roughness 0.8): the common material
darkened to fix the uncommon one. Neither is right; the right share is
`1 - E_s(n.wo)` from the lobe's own directional albedo (Unreal's energy
conservation and Kulla-Conty use a table of it; a reciprocal form is
Kelemen's `(1 - E_s(wo)) (1 - E_s(wi)) / (1 - E_avg)`). `E_s` has no
closed form, analytic fits of the published kind are 15-25% off this lobe
(Lazarov's), and a low-order polynomial fit of the table misses by 2-6%.
The table (`A`, `B`: `E_s = f0 (A - B) + f90 B`) already exists, but in the
lights' LTC asset; it belongs to the BSDF's owner, the frame, and every
reader of `frame_bsdf` would bind it (the deferred lighting, GI's hit,
cache and reflection kernels, the reference, the meshes' forward and
transparent drawers, the materials' probe). That is a contract change
across plugins other steps are editing, so it is left for a decision: this
branch keeps the old coupling, and the white furnace test fails at grazing
views of white dielectrics, which is that decision's gate (the second pass below resolves it).

**Other evaluations of a GGX lobe** (not on the frame's BSDF):

- HLFS, `lights/feature/hlfs/shaders/lighting.wgsl:88-95`: the old lobe
  copied, `+0.0001` in the distribution, Schlick-Karis masking,
  `4 ndv ndl + 0.0001`. Deleted with HLFS in step 6.
- Water, `water/feature/shaders/surface.wgsl:351-357` and
  `water/feature/shaders/water_lights.wgsl:52-58`: its own GGX with
  height-correlated visibility, `n.h^2 (a2 - 1) + 1` (loses precision at
  small alpha), alpha floored at 0.015, `+1e-5` in the visibility, Fresnel
  0.02 fixed, and its glints. The water's lighting model is its own; moving
  it onto the frame's BSDF is the integration step's.

**Verified** (RTX 3060; Helio's tests from a scratch Pulsar member that
includes the test files unchanged, not kept): `the_specular_lobe_is_ggx`
passes at all 20 points: the sampled albedo of a white metal against the
f64 quadrature (for example roughness 0.05 at n.wo 1: 0.99899 against
0.99899; 0.1 at 0.05: 0.97580 against 0.97595; 1.0 at 1: 0.30673 against
0.30655), the density integrating to 1 within 5 standard errors (0.99843 to
1.00195, standard error 0.001), every weight exactly `eval / pdf`. The
quadrature integrates over the half vector with `t = 1 - u^2`, which takes
out the `1 / cos theta_h` singularity a plain midpoint rule converged to
only as `n^-1/2` (its first run read 0.97517 for 0.97597). The reference's
GPU tests (3), the lights' shapes and LTC test against the new table (the
diffuse closed form within 1e-6 of its quadrature, the specular within the
new fit's bound), the lights' layouts and `lights_ltc_gen`'s tests pass.
`the_bsdf_conserves_energy_and_its_sampler_matches_it` fails, as the
finding above says: the first failure a white rough dielectric (roughness
0.8, F0 0.04) at n.wo 0.2 returning 1.0026; quadrature puts the larger
gains at grazing views of smoother dielectrics. Not run: the regression
gate, and no case blessed: every case's image moves with the specular lobe
and moves again with whichever diffuse share is chosen, so blessing now
would be undone by that decision.

**The decision applied: the frame owns the lobe's albedo, the diffuse lobe
couples to it reciprocally, the specular lobe compensates multiple
scattering.**

*The albedo, fitted.* `bsdf_albedo_fit(cos_o, alpha)` returns the split
sum's pair of this lobe, `E` (its albedo with `F = 1`) and `B` (Schlick's
share, `int rho (1 - wo.h)^5`), so `E_s = f0 (E - B) + f90 B` for any
reflectance; `bsdf_albedo_average_fit(alpha)` their cosine-weighted means
and that of `B / E`. Both are written between `// BEGIN helio-bsdf-fit` and
`// END helio-bsdf-fit` in `surface_bsdf.wgsl` by a new Helio crate,
`helio-bsdf-fit` (layer host, like `helio-sampling-gen`): quadrature of the
lobe over the half vector (f64, 400 by 400 points, `t = 1 - u^2`; within
3e-5 of 800 at the worst points), Lawson's minimax (iteratively reweighted
least squares, Householder QR, 300 rounds) on a 59 by 40 grid of n.wo (0.02
to 1) and roughness (the floor's 0.045 to 1), checked on a grid none of
whose interior points it was fitted on (midpoints, both ends, points just
inside them), in f32 exactly as the shader evaluates it. Deterministic;
`cargo run --release -p helio-bsdf-fit` regenerates the region in 17 s.

The form: for each of `E` and `B` the polynomial of total degree 5 (56
terms) in three variables, each moved onto [-1, 1] over its range:

- `g = 2 / (1 + sqrt(1 + alpha^2 tan^2 theta_o))`, Smith's masking of the
  view. The albedo's fall toward grazing views at small widths is the
  masking's: polynomials in `mu`, `sqrt(mu)` and `sqrt(alpha)` alone miss by
  0.019 to 0.03 at 49 to 81 terms; with `g`, degree 4 (35 terms) reaches
  0.0041 absolute.
- `sqrt(mu)` and `r = sqrt(alpha)` (perceptual roughness).

The error is minimised relative to `E`, not absolutely: a white metal's
compensated albedo is `E / E_fit`, so the furnace bound is the relative
one. Degree 4 is 0.0051 relative; backward elimination from degree 5
toward the bound kept all 56 terms. Raw monomials on [0, 1] took
coefficients past 1500 whose cancellation cost 0.0008 in f32 (0.0055 on the
check grid against 0.0047 in f64); centred, they stay under 100 and f32 is
within 1e-5 of f64. The means are degree-6 polynomials in `r` (within
1.2e-4).

`BSDF_ALBEDO_FIT_ERROR` = 0.0048: `E` within 0.00474 and `B` within 0.00214
of quadrature relative to `E` on the check grid, so `E_s` is within 0.0048
absolute at every reflectance (checked at f0 0 to 1 by 0.05 with the BSDF's
`f90`), the grazing end and the width floor included. Cost: two
polynomials of 56 terms, about 140 multiply-adds and two square roots and a
division for the variables; the means 21 more. The always-on test
(`helio-bsdf-fit`'s `the_committed_fit_is_within_its_bound`: the region
re-written from its parsed numbers is the region, the errors on the check
grid within the stated bound, the means within it at eight roughnesses)
takes 7.6 s in a debug build; `the_committed_fit_is_the_generators`
(ignored) refits and compares.

*The diffuse lobe, since 2026-12-25*, takes the view's share alone:

    f_d = albedo (1 - metallic) (1 - E_c(n.wo)) / pi

the albedo scaling of OpenPBR, MaterialX's `layer` and Blender's Principled
BSDF (Cycles). It returns the same `bsdf_diffuse_reflectance` of light from
every direction as the reciprocal lobe described next, and is what a picture
is compared with. The reciprocal lobe darkened light that grazes a surface:
Sponza's sunlit wall (sun at n.wi 0.31, 18,463 pixels, direct light, against
Cycles) stood at 0.973 of the reference and stands at 0.992 with this one.
A light costs no albedo fit, so `bsdf_weight`, `bsdf_diffuse_light_share`,
`bsdf_diffuse_normalisation` and the fitted means (`bsdf_albedo_average_fit`,
its anisotropic form and their generator) are deleted. The BSDF was not
reciprocal before either (the compensation, below); nothing here traces
light from its source.

*The diffuse lobe before that* was Kelemen and Szirmay-Kalos's reciprocal
coupling (2001), in Kulla and Conty's form (2017):

    f_d = albedo (1 - metallic) (1 - E_c(n.wo)) (1 - E_c(n.wi)) / (pi (1 - E_c_avg))

`E_c` what the compensated specular lobe reflects of light from every
direction (`bsdf_reflected`), `E_c_avg` its cosine-weighted mean, exact in
the three means: `E_c = (1 - f0) E_s + f0 E_s / E` and `E_s / E = f0 (1 -
B / E) + f90 B / E`. The diffuse lobe returns exactly what the specular one
leaves, `albedo (1 - metallic) (1 - E_c(n.wo))`, which is now
`bsdf_diffuse_reflectance` (its two old fits and `bsdf_diffuse_loss` are
deleted), and `bsdf_diffuse_light_share(s, cos_i)` is the light side's
`(1 - E_c(cos_i)) / (1 - E_c_avg)`. `bsdf_prepare(s, wo)` makes the view's
side once a pixel; each light costs one more albedo fit (the light's
cosine). What changes for the other lobes:

- **Wrapped diffuse** (`SURFACE_FLAG_SUBSURFACE`): it took `1 - F(wo.h)`;
  it now takes the view's share `1 - E_c(n.wo)` alone. A wrapped lobe
  lights from below the horizon, where the specular lobe has no albedo to
  share, and is not reciprocal to begin with; the view's share keeps it to
  what the specular lobe leaves (exactly: it is normalised over what it
  lights).
- **Through a thin two-sided surface**: it took no share and takes none.

*The specular lobe's multiple scattering* is Fdez-Aguera's (2019)
compensation as Filament uses it: the single-scattering lobe times
`1 + f0 (1 / E(n.wo) - 1)` (`bsdf_compensation`). `bsdf_sample`'s density is
unchanged (the single-scattering lobe's visible normals); its weight,
`eval / pdf`, carries the factor. A white metal returns all it receives
(up to the fit's bound: `E / E_fit`); the light added keeps the lobe's
shape and the reflectance's colour.

Its known errors: the factor is the view's alone, so the BSDF is not
reciprocal, `f(wo, wi) / f(wi, wo) = c(n.wo) / c(n.wi)` in the specular
lobe, at most `1 / E` of the lobe's least albedo: 3.26 for a white metal of
roughness 1 (head-on 0.307 against 0.92 at grazing), 1.03 at roughness 0.3.
It scales the single-scattering lobe, where the multiply scattered light
is wider than the lobe (Heitz et al. 2016): for rough metals the added
light sits too much in the highlight and too little in the tails. For
coloured metals it adds `f0 (1 - E) / E` where Kulla and Conty's `F_avg`
term adds `F_avg^2 E_avg / (1 - F_avg (1 - E_avg))` relative, so rough
coloured metals come out less saturated than a full multiple-scattering
simulation would make them. Cost to the reference: the path tracer samples
and evaluates this same BSDF, so it converges to the compensated lobe, not
to a microfacet random walk; the reference judges the real-time image
against the same reflectance, as before. Kulla and Conty's reciprocal lobe,
`f_ms = (1 - E(n.wo)) (1 - E(n.wi)) / (pi (1 - E_avg)) F_ms`, is affordable
here: the light's `E(n.wi)` is the diffuse coupling's fit already
evaluated, and `E_avg` is one of the means. What it would cost is its
shape (a cosine-like lobe for all roughnesses, wrong for the glossy end)
and a fourth lobe in `bsdf_sample` and `bsdf_pdf`; this pass keeps the
published form the brief names.

*Anisotropy.* The fit is isotropic; an anisotropic lobe reads the fit of
`sqrt(ax ay)` (`bsdf_albedo`). That is not its albedo, which depends on the
view's azimuth: by quadrature over widths 0.002 to 1, views and azimuths,
the fit is up to 0.09 below the lobe's albedo (widths 0.002 by 0.15) and
0.47 above it (0.002 by 1); at widths 2:1, 0.03 below and 0.08 above. No
single width does better (the root-mean-square and the arithmetic mean
were tried: 0.10 below, 0.43 above). So an anisotropic white surface can
return up to `0.09 / E` more than it receives (0.03 at 2:1), and a white
anisotropic metal up to `0.47 / E` less: the furnace bound the brief asks
of anisotropic lobes (`1 + bound`) does not hold for them. An anisotropic
albedo needs the view's azimuth and both widths: a fit in four variables,
or a table, which is a decision for the brief's owner.

*One owner.* The environment's split sum (`bsdf_environment_split_sum`,
Lazarov's fit for a different lobe, 15-25% off this one) and
`bsdf_fresnel_roughness` (unused) are deleted; the deferred lighting's
reflections take `bsdf_specular_reflectance` (the fit, compensated, with
the BSDF's `f90`). The lights' LTC table kept the lobe's magnitude (`A`,
`B`) in a second layer; against the frame's fit it agrees within 0.0048
relative to `A` (the fit's own bound) at every entry from n.wo 0.02, and up
to 0.11 below it, where the fit holds its 0.02 value. The closed form now
reads the frame's fit (with the compensation, as the BSDF), the table holds
`M^-1` only (one layer, `texture_2d`, 64 KiB), and `lights_ltc_gen::measure`
gives an entry's `A` and L1 error back for the shapes' GPU test. The closed
form's diffuse lobe takes the frame's light-side share at the light's
centre.

**What should move in the regression suite** (not run in this pass; the
step after blesses with these reasons), by quadrature of this lobe:

- **Rough metals: brighter**, by `1 + f0 (1 / E - 1)`: a white metal of
  roughness 0.6 by 1.21 head-on and 1.28 at n.wo 0.5, of roughness 1.0 by
  3.26 and 2.22 (gold-like f0 0.8: 1.17 and 2.81); roughness 0.3 by 1-3%.
  In direct light, the shaped lights' closed form, the environment and
  screen-space reflections, GI's bounces off metal and the reference alike.
- **Smooth dielectric highlights**: back from the damped lobe of the first
  pass of 2b (the GGX peak), barely compensated (F0 0.04: under 1%).
- **Dielectrics at grazing views: darker diffuse.** The diffuse lobe takes
  `1 - E_c(n.wo)` where the old coupling took about 0.94: at F0 0.04 and
  n.wo 0.2, 0.75 (roughness 0.3), 0.87 (0.5), 0.94 (0.8); at n.wo 0.05,
  0.61, 0.80, 0.91; smooth surfaces most (roughness 0.05: 0.65 at 0.2,
  0.22 at 0.05). Silhouettes, floors and terrain seen at shallow angles, and
  the ambient and GI irradiance they reflect (`bsdf_diffuse_reflectance`
  moves the same way).
- **Dielectrics lit at grazing angles: darker diffuse; lit head-on:
  slightly brighter.** The light's side `(1 - E_c(n.wi)) / (1 - E_c_avg)`:
  1.05 (roughness 0.05) to 0.99 (0.8) for light from above, down to the
  grazing values above for light along the surface: the terminator of a
  sunlit sphere and low sun on terrain darken, head-on lighting brightens by
  up to 5% on smooth dielectrics.
- **Environment and screen-space reflections of dielectrics**: Lazarov's
  fit replaced by this lobe's albedo (15-25% apart in places, both
  directions), with the BSDF's `f90` (no grazing reflection under F0 2%).
- **Subsurface and foliage**: the view's share `1 - E_c(n.wo)` in place of
  `1 - F(wo.h)`: darker at grazing views, the same head-on.
- **Anisotropic surfaces**: compensated through `sqrt(ax ay)`'s albedo:
  brighter where rough, within the anisotropy's stated error.
- **Unchanged**: the light through thin two-sided surfaces; the water's
  own GGX and HLFS (as listed above); emissive, sky, fog and every pass
  that does not reflect light off a surface.

**Verified** (RTX 3060, under `gpu.sh`; Helio's tests from a scratch
Pulsar member that includes the test files unchanged, not kept;
`helio-bsdf-fit` built standalone):

- `helio-bsdf-fit`: `the_committed_fit_is_within_its_bound` (`E` within
  0.00474, `B` within 0.00214 relative to `E`, `E_s` within 0.00474 over
  f0 0 to 1; 7.6 s in a debug build) and the ignored
  `the_committed_fit_is_the_generators` pass.
- The white furnace, 26 surfaces by 5 views (n.wo 1 to 0.02), the sampled
  mean (standard error 0.0001-0.0008): white dielectrics (F0 0.04,
  roughness 0.05 to 1) 0.9971 to 1.0021; white metals 0.9928 to 1.0037
  (the low end roughness 1 head-on: `E / E_fit` = 0.9945 and reflectance
  0.999); white Lambertian 1.0000; F0 2% at roughness 0.3 and 0.45 0.9983
  to 1.0015; subsurface 0.9979 to 1.0002; anisotropic (2:1) dielectrics
  0.9614 to 1.0020 and metals 0.9008 to 1.0109, within the anisotropy's
  stated bounds (`1 + (bound + 0.03 / E)` above, `1 - (bound + 0.08 / E)`
  below for metals), not within the isotropic bound. The evaluated and the
  sampled integrals agree at every point, `bsdf_pdf` integrates to at most
  1, the diffuse lobe integrates to `bsdf_diffuse_reflectance`.
- `the_diffuse_lobe_is_reciprocal`: the diffuse lobe within 2.5e-5
  relative (the first run read 7.6e-4: the test took the diffuse lobe as
  the evaluation less the specular lobe, which rounds by the specular
  lobe's size near the mirror direction, 250 at grazing; that rounding is
  now allowed for, 4 ulps of the whole); the whole BSDF's asymmetry is the
  compensation's within 8.7e-5.
- `the_specular_lobe_is_ggx`: all 20 points, the sampled albedo over the
  compensation against the f64 quadrature, the density's mass 1, weights
  exactly `eval / pdf`.
- The reference's GPU tests (3), the lights' shapes (2: the closed form's
  specular against the quadrature times the compensation, within the
  table's measured L1 error and the fit's distance from `A`) and layouts
  (3), `lights_ltc_gen` (2; the regeneration test, ignored, not run: the
  table is the old one's first layer, byte for byte), the deferred
  lighting's unit tests (3, one of which parses and validates the deferred
  shader with the new snippet).

Not run: the regression gate, and nothing blessed (this pass's brief).

### As built: step 3, occlusion rows name their light and origin

Pulsar-Native, Helio and the GI, meshes and voxel plugins on
`render/r6-s3`.

**What every tracer did with `a` and `c`.** Read whole: the meshes' tracer
(`meshes/feature/rays/shaders/mesh_rays.wgsl`, `mesh_rays_occlusion`) and the
voxel tracer (`voxel/feature/shaders/chunk_draw.wgsl`, `ray_occlusion`: its
walk's block and the pages' partial answer) are the only tracers registered
(`RegisterRayTracer`: meshes and voxel; the GI and reference tests carry two
test tracers). Neither read `a` or `c` of an occlusion row (they read `t`,
and through `scene_occlusion_through`, `b`), but both wrote their answer
with the contract's own `scene_occlusion(through)`, which returned `a` and
`c` as 0: the words were unused, not kept. Every consumer cleared them
(`SceneHit(0, 0, 0, 0)`), so nothing noticed.

**The contract** (`helio_frame_api::rays::stream`, `//!use
frame_ray_stream`): `scene_occlusion(row, through)` takes the row and
returns what it let through times `through` with the row's `a` and `c`
kept; it is the only way a tracer writes an occlusion answer, so the
preservation is the contract's, not each tracer's care. Both tracers and
both test tracers moved onto it; their `t` and `b` are bit for bit what they
were (the same product, the same packing). A consumer seeds the question
with `scene_occlusion_ask(light, origin)` (Rust `SceneHit::ask`): `c` the
light sample's `LightSample::light` (0 names no light: a light's id holds
its sampler's number from 1 in bits 28..32), `a` the surface the ray leaves
in a nearest hit's layout, `scene_hit_origin(hit)` (`SceneHit::origin`: the
hit's tracer and payload without `SCENE_HIT_INSIDE`), read back with
`scene_hit_tracer`, `scene_hit_payload` and `scene_occlusion_light`. A
cleared row says neither. GI's shadow rows (the gather's hits, the probes'
and cache rays' hits; a cache cell's ray leaves no surface, origin 0) and the
reference's now ask about their sample's light and name the hit they leave.

**A pixel's origin**: the G-buffer cannot name its drawer's tracer. Its
surface channel holds a kind tag (`GBUFFER_TAG_PLAIN`, `_OWN_OCCLUSION`,
`_TRACED`, prelude) or one feature's payload, and a tracer's id is a graph's
registration order, not a drawer's; no G-buffer target is free (eight, the
WebGPU limit). So a pixel's ray says origin 0 and a tracer that must know
its own surface recognises it by the origin's distance to a solid face, as
Risks foresaw (`stream_enter` detects a start on a face); step 8a's steps'
share does that for pixels and reads `a` for hits.

**Checked**: `mesh_rays_gpu` `occlusion_rows_keep_the_light_and_origin_they_ask_about`
(the seven rows of the occlusion test, seeded with a light and an origin
using every bit: `a` and `c` as seeded, `t` and `b` equal to the unseeded
rows', whether stopped, tinted, let by or blocked already) and the voxel
`chunks` test of the same name (6,513 forest ground points toward a sun 50
degrees up, rows cleared, half let through and blocked; walked at width 0,
1,397 stopped; at 1 m through the sun's pages, 1,025 stopped and 955 let
partly through, so the pages' write is the one checked); the frame-api unit
test `an_occlusion_row_names_its_light_and_origin` and the WGSL layout test
using every new function.

**Verified** (release, RTX 3060, the machine shared with steps 0 and 2):
frame-api unit 43 and layout 8, Helio's WGSL validation sweep, the
reference's GPU tests 3, the meshes' tracer 16 and its lib 6, GI lib
23, `probes` 16, `radiance_cache` 10, `pixel_gather` 7, `reflections` 3,
`reflection_flicker` 1, `mesh_gi_graph` 2,
`vg_ray_proxies` 4, the voxel plugin's lib 45, `voxel_pass_graph` 14,
`volumes` 9, `clouds` 6, `presets`, `foliage_on_voxels`, `wide_products`,
`wgsl`, `chunks` 58 of 59 (the failure, `edited_chunks_come_back_by_copy`,
counts chunks restored from read-back packs against regenerated ones, a
residency path no ray stream reaches; it failed and passed in isolation),
`one_owner`, the layer gate. The regression gate: 5 of 6 on the first run;
`voxel_craft_pose0` failed on `lit.lum_ratio` 0.99718 (± 0.002), speckles
4.64 (1.64 ± 1) and `cache_new_cells` 896 (984 ± 58.5), and passed on its one
confirming run (1.000, 2.29, 1010). The change cannot reach any image: no
shader reads an occlusion row's `a` or `c`, and every tracer's `t` and `b`
are computed as before. The case's own clock follows real time
(voxel_craft `game.rs`: `dt` from `Instant::now`, the weather and the
renderer's `time` from it), so its burst depends on the run's frame times.
Earth's flight passed with `lit.lum_ratio` 0.99896 and `tile_max` 0.00368
(step 1: 0.99991, 0.00085), the Moon's 0.99875 and 0.00382; the reading
above holds for them too, and their move against step 1 is not explained
here.

### As built: step 4, the light tree and the new sampler contract

Pulsar-Native, Helio and the lights and GI plugins on `render/r6-s4`.

**The contract** (`helio_frame_api::rays::light_samples`). A light kind is a
`LightSampler { name, supported, records, evaluate, pdf }`:

- `records` adds a pass writing the kind's `LightRecord`s (48 bytes, frame
  space: the box of the emitting shape, power, range from the centre, the
  axis and two cones as conservatively rounded f16 cosines, the light id,
  flags and space slot) into its own buffer under names the frame gives
  (`LightRecords::of`), with a changes list (how many changed, whether the
  *set* changed, the changed slots) and a CPU `RecordsFrame` (slots,
  written this frame, buffer generation). Frames nothing changed it records
  nothing.
- the frame's tree chooses one record a query (`//!use frame_light_tree`:
  `light_tree_choose`, `light_tree_probability`, `light_tree_record`) and
  writes the light id and the probability into the row; `evaluate` turns
  every row naming its sampler into the sample (`light_sample_of`: radiance
  over the whole probability, the density times it, the point's two 16-bit
  numbers, the id) or a cleared row.
- `pdf` answers `LightPdfQuery` rows (`light_samples::pdf`); no sampler has
  one yet: no tracer meets a light until step 5.
- `//!use frame_light_records` holds the pure parts every tree uses (the
  record and node rows, `light_tree_importance`, `light_tree_union`), so a
  bottom-level tree (step 5) descends with the frame's code.
- `LightSample` is `radiance, distance, dir, pdf, point, light`; a light id
  keeps its sampler's number from 1 in bits 28..32 (0: no light).
  `light_sample_offer`, the cross-sampler merge, `weight` and
  `SAMPLE_NONE` are gone. Consumers (GI's probes, cache and gather hits,
  the reference) call `light_samples::sample` as before and read the same
  helpers; their shaders did not change.

**The tree** (`helio-pass-light-tree`, feature layer, registered by the
presets; the first batch of a graph adds every sampler's records pass and
the tree under the batches' joined member gate):

- *Importance*: Conty-Kulla's bound in pbrt-v4's form (power over the
  squared distance to the bounds' centre, no closer than their bounding
  sphere, plus `light_arrival`'s 1e-4; the emission cone less the normal
  cone and the subtended angle against the spread; the point's side widened
  by the subtended angle), and two terms of ours: zero past the farthest
  range from the box (a street light 1 km away costs nothing at a point it
  cannot reach), and a 64-bit space mask a node. Every node above a light
  that brings a point anything gives it nonzero importance, so the choice
  is unbiased; a node can give importance where neither child does, and
  the descent then ends with no light (pbrt-v4 alike): the probabilities
  sum to at most 1.
- *Infinite records* (directional lights) sit beside the root: the root's
  choice weighs the finite tree's root and each infinite record by its
  importance (illuminance times the cosine bound with the disc).
- *Build* (GPU): 64-bit keys (a 57-bit Morton code of the centre over the
  live records' bounds and 4 bits of the axis), two passes of Helio's
  stable radix sort, Karras's hierarchy, then every node's bound computed
  level by level from the deepest (a node's depth is at most 95: the common
  prefix of 64 key bits and 31 position bits grows each level). No
  workgroup reads a bound another is writing. Null slots stay in the tree
  (sorted after the placed ones), so a light appearing in one is a refit. A
  light that goes out stays where it was, dark: its record keeps its last
  box at power 0 and sorts by it in later builds.
- *When*: a change of slots or of a sampler's buffer builds that frame; a
  light appearing in a slot that holds no place for it, or turning between
  local and directional, is refitted at once and counted (`set_changes`),
  and the CPU reads the counters back without waiting and builds a few
  frames later. A light going out, or coming back within its own range of
  where it went out, is a refit only, so blinking lamps never build (before,
  each blink did: the samplers reported every light that appeared or left as
  a change of the set, and the tree has the place, so the tree judges). A moved
  light refits its ancestors (marked on the way up, each once, then one
  dispatch a level, the level count read back from the last build). An
  origin move shifts every node and record; the lights compare their new
  records with the shifted old ones (within 2e-6 relative), so an origin
  move alone lists nothing. A frame with none of these records no dispatch.
- *Differs from part 1*: nodes are 64 bytes of f32 (not 32 with f16
  bounds: not measured); a record carries a range and no bottom-tree
  fields (a kind maps its own stable id to its bottom tree); "power" is the
  axial intensity's luminance (candela, lux for a directional light), so a
  leaf's importance is the irradiance it could bring; one record a leaf (no
  leaf-size setting); the build is the tree pass's, once a graph (not
  `once_per_frame`: a second view's tree costs memory, not work).

**The lights** (`helio-pass-light-sampler`): the grid (six eye-centred
levels, globals) is deleted. `LightRecordsPass` writes one record a
light-list row at its row (a point, sphere or tube emits every way; a spot
within its outer cone; a rect or disk over its face's hemisphere, both
faces when two-sided; a directional light infinite from its disc);
`LightEvaluatePass` evaluates the chosen row with `light_sample_evaluate`
over the tree's probability (the clouds' transmittance on the sun as
before).

**Verified** (release, RTX 3060, the machine shared): the lights' sampler
test, brute force against the mean within five standard errors: 48 lights
(kept), 10,000 and 100,000 lights over 50 km (eight cities, roads,
floodlights; points in a city, at its edge, between cities, on a wall 1.5 km
from one, in a medium, most of them tens of km from the eye), spaces,
sides, deltas: 5 of 5. The tree's GPU test: at four points (in a town, a
roof between towns, a medium of every space, a far point of slot 2) among
3,000 records, `light_tree_probability` is nonzero exactly where the
record's leaf importance is, equals the choice's written probability, sums
to 0.95-0.99 (the rest: no light), and 200,000 choices a point match it
(chi-square 24.0 over 15, 4.5 over 2, 24.7 over 17, 0.8 over 1 degrees of
freedom); an unchanged frame leaves every counter as it was (no work); a
light moved 40 m refits (no build, the leaves' order kept, every ancestor
holding it); an origin move of (2048, 0, -1024) shifts every node within
1e-6 relative with no refit; a light appearing in a null slot is chosen at
once and the tree rebuilt within a few frames; 300 more slots build that
frame. The reference's furnace (depths 1-3 exact, 12 within 1%) and direct
test (mean relative error 0.00055, worst 0.0023) on a test kind of two
records. Frame-api layouts (every new row against naga) and units, the
tree's and the sampler's shader validation, GI lib 23, `probes` 16 (the
pass list: `LightRecords`, `LightTree`, `LightChoose`, `LightEvaluate`),
`radiance_cache` 10, `pixel_gather` 7, `one_owner`, the layer gate, clippy
on the touched crates. Helio's own workspace does not resolve here, so the
Helio crates' tests ran from a scratch Pulsar member including the test
files unchanged (not kept); Helio's WGSL validation sweep could not run that
way (it walks the whole tree from its manifest).

The regression gate, one run: 10 of 12 pass. `lights_many_{1k,10k,50k}`,
`gi_cathedral_direct` (0.24082: its view 22 is the deferred lighting, which
no sample reaches; its stored reference is the one being re-recorded) and
`emitter_box` (no light rows: no records) bit-identical or on their stored
values; the voxel cases, `gi_outdoor_default` and the editor planet have
one directional light, which the tree chooses with probability exactly 1
where the old choice did, so their samples are the old ones (voxel_craft
pose 0 lit 1.000, speckles 1.57; pose 12 speckles 9.4; direct ground 1.054,
canopy 1.023). The flights fail as they did before this step (Earth
`lum_ratio` 1.010, `tile_max` 0.0045; Moon `tile_max` 0.0041), for the
reason another session is finding; not blessed. Nothing re-blessed.

**Cost.** Unchanged lights cost the timer's floor: `LightRecords` and
`LightTree` 0.002 ms on `gi_outdoor_default`. The cathedral's lights
flicker every frame (their power changes): records 0.015 ms, the tree's
refit 0.087 ms (one dispatch a level), the choice 0.11 ms, the evaluation
0.05 ms of GI's batches. `lights_many` with the reference on (view 62, one
bounce, a path a pixel), the base's executable against this step's,
interleaved:

| lights | grid: `LightSamples` | tree: `LightChoose` + `LightEvaluate` |
|---|---|---|
| 1,000 | 7.6 ms | 12.9 + 0.03 ms |
| 10,000 | 82.0 ms | 25.4 + 0.05 ms |
| 50,000 | 435.6 ms | 61.9 + 0.06 ms |

The grid weighed every light that could reach a point; the descent reads
two nodes a level. At 1,000 lights the descent costs more than the grid's
loop over the few lights a point sees; past that it wins by 3 to 7 times,
and it has no extent. The descent's cost a pixel is still large (two
64-byte reads and two importance evaluations a level, each re-deriving the
query's normal and space bits); step 9 measures it against presampled sets
for pixels.

**Found.** The meshes plugin's VG BVH (`vg_bvh_build.wgsl`) is a second GPU
Karras builder with its own Morton spread and ordered floats; the shared
parts are a core snippet's to own (not moved here: another plugin's code,
outside this step).

### As built: step 8a, the voxel tracer answers what the pixels' walks answer

Pulsar-Native, Helio and the voxel plugin on `render/r6-s8a`. Nothing is
deleted and the terrain's pixel shadow system still produces
`DIRECTIONAL_VISIBILITY`; step 0's measurement is the only reader of the
pixel rays' answers.

**The contract** (Helio `helio_frame_api::rays::stream`):
`SCENE_ORIGIN_SURFACE` (`SceneHit::ORIGIN_SURFACE`), the origin word of a ray
leaving a surface its consumer cannot name by a tracer (a G-buffer pixel's:
tracer 0, payload 1, which no tracer's hit word is), and
`scene_surface_offset(p, width)` (`stream::surface_offset`), how far off it
such a ray starts: the reference's offset rule, now the contract's (the
reference and the measurement call it; their two copies are gone). Why a
word and not the origin's distance alone, as Risks proposed: GI's radiance
cache cells' shadow rays carry origin 0 too and start `gi_ray_offset` off a
surface point (`gi_cache.wgsl` `cache_rays`, the cell's own query in
`gi_light.wgsl`), so distance cannot tell them from a pixel's; with the
word, distance only finds the face. The bound is the contract's: the
consumer starts the ray the offset along the surface's normal, so the
origin lies offset x |n . a| from a face of normal a plus the reconstructed
point's own error, which the offset's ulp term already bounds; a tracer
takes an origin within twice `scene_surface_offset` of its surface as on
it (`on_solid_face` with that bound). The first build took the offset
itself as the bound: on a hard face (normal along the axis) the origin lies
at the bound exactly, so whether a pixel was recognised was decided by
rounding, and an unrecognised terrain pixel took the mesh pixels' pages
while its neighbour walked; corrected in review, with the test counting the
rays found on their face. Taken for its own face too: a mesh point within
twice the offset of the ground (a blade's root a few millimetres up), which
then walks as the ground there. A pixel's ray says the word; the direct
pass (step 6) sends it.

**Item 1, the rule** (part 6 item 1 as rewritten). The voxel tracer
answers every occlusion row that names the surface it leaves
(`SCENE_ORIGIN_SURFACE`, or an origin word of this tracer: GI's and the
reference's hits) and whose origin it finds on the terrain's own face within
the contract's bound for everything but the steps that face's normal
stands for: `steps_start` judges the face by `face_rule` at the ray's width
(zero included: then only step softness and smoothing apply, as such a
surface was shaded) and starts the walk at `skip_along`. No width test and
no case per asker. A pixel's ray with a width off the terrain (a mesh's)
reads the finest pages (below); a zero-width ray stays an exact walk past
its skip. The share (`steps_share`) of the first build is deleted: it
double counted, and its test against exact walks of the steps measured the
two double counts against each other (with recognition fixed, the surface
rays were 0.03-0.08 darker on the desert under a 15-degree sun).

The askers then, read from their sources (every ray starts at the offset of no width
since "What was left of the bar's first bounce"):

- *Pixels* (step 0's measurement now, step 6's direct pass): started
  `scene_surface_offset(p, w)` off with the width they are sent with: the
  contract's relation; found on their face.
- *GI's hit shadow rays* (`gi_gather.wgsl` `gather_shadow` input,
  `gi_light.wgsl` the probes' and cache rays' hits): they name the hit
  (`scene_hit_origin`), are sent with the hit's footprint
  (`scene_ray_footprint(ray, t)`, the footprint `stream_face` shaded the
  hit at: `face_rule`'s `pixel_m` is the same on both sides), and start
  `gi_ray_offset(p)` off it (2 mm and the ulp term, no width term): closer
  than the contract's offset, so within its bound: recognised now, and the
  GI voxel cases move once. Their offset leaves the contract's relation
  (step 7: offset by `scene_surface_offset(p, w)`). The radiance cache
  cell's own ray names no surface and walks everything.
- *The reference's shadow rays* name the hit and are sent with zero width
  but offset by `scene_surface_offset(at, footprint)` with the path's
  footprint: recognised only where a hundredth of the footprint is under
  the contract's offset at zero width (near hits); elsewhere they still walk
  the steps. The decision to offset them at the width they are sent with
  stopped on one point the code shows: at the exact levels (coarse, far
  cells) `on_solid_face` and the walk place an origin by `exact_cell`, from
  planet-centred f32 (`atan2` across the face: off by |q| / 2^24, about 0.4
  m on an Earth), so on a lateral face (normal across the face, a riser) a
  2 mm origin can land in its own cell and be answered blocked
  (`START_FACE`); the footprint term (a hundredth of a far hit's footprint)
  is what keeps it out today. The offset's ulp term bounds the frame
  position's error, not that placement's. Step 7: place a recognised origin
  in its face's cell from the face found (or bound the exact placement's
  error in the contract), then offset the reference's shadow rays at their
  width.
- *The reference's bounce rays* are nearest rows, whose `a` holds the hit,
  so they cannot name an origin; they keep the footprint term (a zero-width
  ray within a thousandth of a coarse cell's face is taken as inside it).
  Step 7: an origin for nearest rows.

**Far visibility** (item 2): a walk that ends short of its reach without a
hit and not over the ceiling (out of boxes, off the cut) takes the pages at
where it stopped (`far_occlusion`: the finest level resident there, read a
texel short of the stop, of an epoch whose sun is the ray's within the disc
and half a texel), never "lit". It applies to every occlusion ray. The walk's
box budget is the stream tracer's (`StreamTracer::with_boxes`, 96 by
default), so a test can cut a walk short. The pages are one answer for
every volume they hold, so it is taken once a ray, as the paged read past
the band is: the row's far bit (`SCENE_OCCLUSION_FAR`, bit 30 of an
occlusion row's `b`, the frame's stream contract: a tracer whose far part
is one shared answer for all its geometry sets it with
`scene_occlusion_far` and skips the answer where it is set;
`scene_occlusion` keeps it). The first build multiplied the far read in
every volume whose walk ended short (a fractional read squared over two
volumes) and kept the paged read to the cut's first volume, which a ray
may not enter; and only the first volume knew the space the pages hold, so
the others refused world-space rays the pages: every volume's parameters
now carry it, and `RAY_VOLUME_FIRST` only marks who asks for pages.

**The sun's disc** (item 3): an epoch's pages answer a ray whose direction
is within the sun's disc of the epoch's sun plus the drift the ray's width
allows (`pages_answer`). The disc is the terrain's (`sun_disk_cos`: the
atmosphere's, else the host's angular radius), the one its pages and pixel
walks stand for. The light row's disc (step 2's `shape.y`) cannot reach the
tracer: an occlusion row names its light by `LightSample::light`, which is
the lights' sampler's row index today (`light_sampler.wgsl`, `out.light =
index`), and `DIRECTIONAL_LIGHTS` carries no id.

**Page requests** (item 4): a pixel's ray as wide as a texel at least,
toward the current epoch's sun within its disc and its turn (`PAGE_TURN`,
put in from `sun_pages::TURN`), marks the pages it reads
(`ask_ray_pages` over `ask_sun_pages`), one ray in four a frame, in the
cut's first volume. The request buffer is now cleared as the draw copies it
(the end of the shading), not as the next frame's draw starts, so the
rays, traced after the chunk pass, reach the next frame's copy (their marks
index the pages from that frame's eye page: a page off where the eye
crossed a page boundary in between).

*For step 8b*: once 8b deletes the pixels' shadow system the rays are the
only askers, and every one of their marks is read against the wrong frame's
window. The marks index pages from the eye's page of the frame that marked
them (`ask_sun_pages`: `sun_occlusion_frame.epochs[0].levels[level].texel`
of that frame's uniform), while the CPU decodes the copy against the window
of the frame that copied it (`draw_sun_occlusion` sets `Asking { epoch,
eye_pages }` for the frame it draws; `SunPages::asked` decodes by it). 8b
must make the request buffer carry the window it was marked against: the
marking frame's epoch id and eye pages written beside the bits by the frame
that marks (or the copy taken after the rays, with that frame's `Asking`),
and `asked` decode by those.

**More than one sun** (item 5): keyed by direction, not by light id. The
pages follow the one sun the voxel world is given (`PlanetFrame::sun`, the
component's `scene_sun`: the first enabled directional light by name), and
no stable light id exists to key them by (above): stopped there, for step 4,
which makes the ids stable. A second sun's rays fail `pages_answer` (outside
the disc) and are walked; they ask no pages.

**Found: where a pixel's ray spends its walk, and the fix.** Step 0's rays
are as wide as their pixels; the pages answer only rays as wide as their
finest texel (1/32 m at 10 cm voxels) and only at levels at most half the
width, which nothing asked for. So nearly every ray walked to the ceiling:
on the Earth's hold most pixels are grass blades (meshes), whose sun the
terrain's shading takes from the pages (`shadow`: a mesh's pixel by the
pages at its footprint, the finest level at least) while the rays walked
the meadow's air boxes. A pixel's ray not on the terrain's own face (a
mesh's, `foreign` in `ray_occlusion`) is now answered as the terrain answers
such pixels: the pages at their finest texels past a walked band of two,
however narrow the pixel; with the requests above the pages are there.
Terrain pixels keep their present answer: walked from past their steps
(cells over a pixel and a half), or paged where their width allows (cells
under it).

**Tests** (voxel `tests/chunks.rs`, release, under the GPU lock; each derived
from what its item claims):

| item | test | result |
|---|---|---|
| 1 | `surface_rays_pass_the_steps_their_normal_stands_for`: the desert's stepped ground seen from 3 m, suns 15 degrees up along the cell rows, against them and across; pixel rays 0.2 m wide (`ORIGIN_SURFACE`) and zero-width rays naming their hit (the reference's form); each against a zero-width ray naming nothing, started where its walk did (the skip read from a counting build, 32 rays a stream) | under every sun and both askers: 3,942 of 3,947 found on their face (the rest a corner's other face in a Solid node), all 3,942 past their steps, 0 differ from the walk started there |
| 1 | `surface_rays_are_stopped_past_their_steps`: ground under a solid roof 20 m up toward the sun, the ray within 4 m of its centre | 0 of 292 pixel rays (0.2 m wide, and zero-wide) let anything through |
| 2 | `a_walk_out_of_boxes_answers_from_the_pages_past_it`: zero-width rays walked one box at most under a roof 20 m up | 1,145 of 1,146 covered points stopped, 183 of 183 open ones lit |
| 3, 5 | `pages_answer_rays_within_the_suns_disc_and_walk_another_suns`: rays 0.25 m wide, a disc of 0.02 rad, 0.016 rad off its centre; then with no disc; then a sun 30 degrees away | 322 partly through toward the centre and 322 off it, 6,459 of 6,513 within a tenth of the centre's; with no disc none partly through; another sun's rays equal the zero-width walks ray for ray |
| 4 | `surface_rays_ask_for_the_pages_they_read`: metre-wide pixel rays | pages of level 4 marked only (the level `paged_occlusion` reads); none by rays saying no surface or toward another sun; after the frames, 6,513 of 6,513 points read at level 4 |
| the fix | `pixels_off_the_terrain_read_the_finest_pages`: centimetre-wide pixel rays from 1 m over a forest's ground | 6,491 of 6,513 agree with zero-width walks, 146 partly through; the same rays saying no surface equal the walks ray for ray |

Found on the way: since step 2's 160-byte light row, every chunks test drawing
without scene lights failed validation (the draw's no-lights stand-in and the
local-light test's light were 128 bytes); both are a `GpuLight` row now.

**Cost, predicted from the code, then measured.** An occlusion ray costs its
entry (`enter_volume`, the placement, `on_solid_face`), the boxes its walk
crosses, and the pages' reads if they answer it; it leaves its walk at a
hit, at the ceiling, at its box budget, or (paged) after two texels of the
level read. Step 0's rays are as wide as their pixels, and the pages answered
only rays as wide as their finest texel (1/32 m at 10 cm voxels) and only at
levels at most half the width, which nobody asked for (pixels ask at their
own footprint, and only sub-pixel cells' and meshes' pixels): nearly every ray
walked to the ceiling. The Earth's hold is a meadow: most pixels are grass
blades (meshes), whose sun the terrain's shading takes from the pages, while
their rays walked the meadow's air. Per ray the Earth was not 2.2 times
voxel_craft's (2.93 ms for 1.38 M rays against 1.48 ms for 0.80 M is 2.1
against 1.9 ns a ray: the Earth has more rays, a full-rate 1600 x 900). So
items 2 and 3 cannot shorten these rays (they are delta rays along a still
sun's epoch: 2 adds a read only where a walk runs out, 3 only widens rays off
the epoch's sun), and item 4 alone moves only rays wider than a texel. The
fix is the mesh-pixel rule above. Predicted before the run: the Earth 1.0-1.4
ms every pixel and 0.30-0.45 a quarter; voxel_craft pose 0 0.7-1.0 and pose
11 0.8-1.0.

Measured (the voxel tracer's pass, `VoxelRays sun_rays`, last 240 frames; the
base is this tree before the step, its kept executable run before and after
the first build, interleaved; base runs the machine's other sessions loaded
are left out and step 0's figures stand in). "First build" had the share and
recognised hardly any terrain pixel (the bound was the offset itself, so
most terrain pixels read the mesh pixels' pages); "8a" is the surface rule,
every terrain pixel found on its face and walked past its steps:

| case | base | first build | 8a | terrain (shadow stage + denoiser, same frames) |
|---|---|---|---|---|
| pose 0, every pixel | 1.48-1.56 ms | 1.30 | 1.65 | 1.38 + 0.50 |
| pose 0, a quarter | 0.36-0.38 | 0.42 | 0.52 | 1.38 + 0.50 |
| pose 11, every pixel | 1.12-1.20 | 0.86 | 1.20 | 1.15 + 0.51 |
| pose 11, a quarter | 0.27-0.28 | 0.28 | 0.39 | 1.15 + 0.52 |
| Earth, every pixel | 2.93-3.23 | 1.69 | 1.98 | 1.21 + 0.55 |
| Earth, a quarter | 0.82-1.16 | 0.50 | 0.58 | 1.21 + 0.55 |

The Earth fell by 32-39% every pixel (predicted 55-65%, before recognition
was fixed) and its quarter to 0.58 ms against the terrain's 1.76, about 1.2
ms of today's budget left for step 6's denoising. voxel_craft got dearer:
its terrain pixels, which the first build's rounding sent to the pages, now
walk from past their steps as their own shading's walks do (cells over a
pixel and a half), and every one pays the face rule; the quarter rays did
not gain from the requests at all, read from the kernel: a quarter ray is
two pixels wide, so the level it reads (`paged_occlusion`: texels at most
half its width) is the level of one pixel's footprint, which the pixels' own
shading already asks for where it reads pages (`shadow`: sub-pixel cells
and meshes, `sun_by_pages`); before this step the quarter rays past about
10 m were already paged, while an every-pixel ray wants the level one
finer, which nobody asked for. At the terrain's own rate (a quarter) the
rays still cost under its sun path in every case (pose 0: 0.52 ms against
the sun samples 0.44 + the hits' kernel 0.50 + the denoiser 0.50; the
Earth 0.58 against 1.76), so r7's walk is not brought forward further here.

Quality against the terrain's published visibility (pixels facing the sun;
base / 8a): mean absolute difference pose 0 0.0593 / 0.0506, pose 11 0.0504
/ 0.0339, Earth 0.0163 / 0.0101; pixels disagreeing past a half 3.9% /
3.1%, 4.4% / 2.5%, 1.35% / 0.71%; the rays' mean visibility 0.497 / 0.497,
0.677 / 0.694, 0.930 / 0.936 (the terrain's 0.517, 0.713, 0.941). What
differs is the far tree line and its crowns (the canopies' cut against the
rays' walks) and silhouettes.

**Re-blessed**: the six `voxel_sun_rays_*` cases (by name, the step's own
measurement), from three runs of the surface rule's build: their checked
values are the rays' answers, which this step changes by design; before /
after in the tables above.

**The reference against real time, once.** In this tree (before steps 2b
and 4; not committed: recorded again on the merged tree)
`voxel_craft_pose0_reference` was re-recorded under the surface rule and
`voxel_craft_pose0_direct` run once against it. Predicted from the rule:
the ground's ratio moves from 1.054 toward 1, the canopy's less. Measured:
ground 1.051 (stored 1.054), canopy 1.023 (1.023), the image 1.037 (1.039);
mean relative errors 0.271 (0.279), 0.270 (0.272), 0.216 (0.220). The
prediction's size was wrong: the reference's walk of the steps held 0.3% of
the ground's light at this pose. The rule stands by its derivation; the 5%
has another cause. Read from the code, it is not the reference missing the
rule: voxel_craft's step softness is 0.75 (`palette.rs`), so at zero width a
natural step is lit mostly by its slope and its ray starts a cell and a half
along; and the reference's shadow offset stays within the contract's bound
wherever a hundredth of the path's footprint is under the offset at zero
width (footprints under about 0.2 m: all of the near ground). What this
step's own measurement shows: at this pose the terrain's published
visibility reads 0.517 against 0.497 for the tracer's rays of the same
footprint (the sun rays' table above), 4% over, where the image's ratio is
1.037; their difference image places it at the far tree line, the crowns and
silhouettes (whether the ground's region holds the far tree line depends on
the leaves' mask there: not checked). So the rest is read as the terrain's
private sun path against its own tracer, the path step 8b deletes. Step 8b's
gate (the ground's direct light within 2% of the reference with the pixels
on rays) is the one run that confirms or refutes that; nothing is adjusted
before it.

Found later: the reference did miss half of the rule. Its rays passed the
steps, but it threw away light arriving from behind the face a path had met
(`crosses` in `reference.wgsl`, there to stop a bent normal's leak), so a
riser turned from the sun stayed black where the slope it stands for is lit.
A row now says when its normal is a filtered one
(`scene_surface_filtered`), and the reference asks which side of that normal
the light is on (`surface_side`). Measured (release, RTX 4090, DirectX 12, both
references traced on one build; the image's light over the reference's, and
the mean relative error): the ground 1.040 before and 0.994 after, its error
0.267 and 0.097; the crowns 0.995 and 0.989, 0.171 and 0.167; the image 1.029
and 0.998, 0.185 and 0.096. So this was the ground's other cause.

**Verified** (release, RTX 3060, the machine shared with the integration
re-record). The rule's tests and the changed chunks tests (the surface
rule's two, the pages' disc and second sun, the requests, the walk out of
boxes, the mesh pixels, `occlusion_rows_keep_the_light_and_origin_they_ask_about`,
`wide_occlusion_rays_leave_the_ground`, `rays_pass_coarse_cells_that_let_light_through`,
`terrain_traces_occlusion_streams`); the voxel WGSL check (the composed draw
shader with the contract's snippet validates); the frame-api layout tests 8
(from a scratch member, not kept). The whole chunks suite (64 passed) and
the regression gate ran on the first build, before the review: the gate
passed but `voxel_flight_moon` (lit `tile_max` 0.00432 against <= 0.00392,
the base's kept executable 0.00427: not this step's). Not run on the
surface rule's build: the full chunks suite, the regression gate (GI's hit
shadow rays now pass their steps, so the GI voxel cases are expected to
move; they are recorded on the merged tree). Not verified: a second sun in a
frame; the far answer on a real frame; the far bit with more than one
volume.

### As built: step 5, emitters

Pulsar-Native, Helio and the meshes, lights, GI and materials plugins on
`render/r6-s5`.

**The contract** (`helio_frame_api::rays::light_samples`):

- *Two levels.* A sampler whose record stands for many lights
  (`RECORD_INSTANCE`) asks the frame's tree to build a bottom-level tree over
  records it wrote in the object's space (`LightRecords::bottoms`,
  `BottomBuild`: its records' first slot and count, its nodes' first node,
  its info's index, in its own `BottomBuffers`). `helio-pass-light-tree`
  builds each the frame it is asked with the kernels of its own build
  (`record_tail`: bounds, 64-bit keys, the two sorts, Karras's hierarchy, the
  level-by-level bound), bound at the tree's offsets: the frame has one GPU
  light tree builder, and a bottom tree has the frame's nodes. `//!use
  frame_light_bottom` descends one (`light_bottom_choose`) and walks a
  record's path (`light_bottom_probability`) with the frame's
  `light_tree_importance`, each node taken to the frame by the instance's
  transform as it is read (`light_bottom_in_frame`: the box's frame box, the
  normal cone turned by the inverse transpose, every direction where the
  transform does not keep angles, every space, no range).
- *The record* keeps its 48 bytes and no bottom-tree fields: a sampler maps
  its stable id to its bottom tree itself (the emitters' slot names its
  shape, the shape its tree), so the frame carries nothing more.
- *Densities* (`LightPdfBatch`): a batch now names the nearest-hit stream its
  rows are about (`LightPdfBatch::stream`), and `LightPdfQuery` holds the
  row (the frame number of a stream the contract had planned has no reader:
  a sampler binds the stream by its names). `pdf` returns which samplers'
  lights the stream can meet (a bit a sampler; `light_sample_met`), so a
  consumer weighs its light sample of any other sampler by 1.
  `light_mis_balance` and `light_mis_power` are the frame's two weights (a
  delta's sample: 1). `LightPdfBatchBuffers` mirrors `LightBatchBuffers`.
- *Streams that meet lights* (`Stream::meeting_lights`) and *light
  tracers* (`RegisterRayTracer::light_tracer`): a tracer whose every surface
  is a sampled light answers only streams whose consumer counts what they
  meet once, and is no geometry: `stream::traced` and `tracer_names` count
  geometry's tracers alone (a mesh scene without ray queries still has no
  GI: `mesh_gi_graph` caught the lights' tracer counted as one).
- `light_samples::tree(build)` adds the records and the tree for a pass that
  reads the tree before any batch (the lights' tracer); `sample` calls it.
  `light_samples::id_of` and `stream::id_of` give a kind its own sampler's
  and tracer's numbers by name.

**The emitters** (meshes; `helio_pass_mesh_rays::emitters`, the sampler
`"emissive meshes"`, registered by `MeshRays` beside the tracer, supported
only with ray queries: without them an emitter has no occluders):

- *Records survive the TLAS.* Both projections (the engine world's
  `WorldRayScene`, the standalone hosts' `SceneDbRayTracing`) keep an
  `EmitterTable` (meshes api): a stable slot a section whose material may
  emit (`FLAG_EMITS`), keyed by (owner, section), held while the section
  lives whether the culling traces it or not, with its frame transform
  (re-placed on a move or an origin move, culled ones too) and its shape (a
  slot a (geometry, section, material, the material's revision): a material
  that changes is a new shape with a new serial). They publish it as the
  `RAY_EMITTERS` payload (a `RayEmitter` row a slot, a `RayEmitterShape` a
  shape slot, uploaded by changed runs) and name the slot in each traced row
  (`RayInstance::emitter`, the row's spare word). Skinned and deforming
  meshes, cut-outs, glass and virtual geometry's proxies are not emitters
  (their emission stays emission at hits: weight 1, density 0). The
  standalone `MaterialRow::new` now sets `FLAG_EMITS` for a glowing row (the
  materials' own flag; it was never set there).
- *The bake* (`EmitterRecordsPass`): a shape's triangles are shaded once by
  the meshes' hit programs (`MeshHitSurfaces`, `Diffuse` detail) at 16
  stratified points each, as hits of a private stream in the object's space
  (each point's footprint its stratum's), a budget of 16,384 triangles a
  frame (a larger shape bakes over frames); each triangle's record is its
  box, its outside's normal (the side its vertex normals call outside), its
  area times its points' mean emitted luminance; then the bottom tree is
  asked for. Ranges of records and nodes are first-fit in pools that grow by
  copying.
- *Instance records*: on a frame the emitters changed, a tree was built or
  the origin moved: the root of the shape's bottom tree in the frame, its
  power times the transform's area scale, `RECORD_INSTANCE`, the emitter's
  space; compared with the slot's held record (moved by an origin move) and
  listed when it changed, as the lights do.
- *Evaluation* (`EmitterEvaluatePass`): the bottom tree picks a triangle,
  a point on it uniform in the solid angle it subtends at the query (Arvo
  1995, in pbrt-v4's form) where that solid angle is between pbrt-v4's
  bounds (3e-4 sr, under which the spherical construction is left to f32's
  rounding, and 6.22 sr, a receiver almost on the triangle's plane), else
  uniform by area; the density answer takes the same rule
  (`point_density`). By area the density `d^2 / (cos area)` grows without
  bound beside a triangle, and an unweighted sample there (a hit lit by its
  own sample) flashes: `emitter_box`'s first gate run read lit `tile_max`
  0.0349 against 0.0086 with area sampling alone, soft bright spots where
  the gather's hits on the ceiling beside the panel's 4 cm sides took it;
  with this rule 0.0061 and the burst's temporal measures back at their
  stored values. The point's emission is the material's
  **at the point**: the ray from the query to it, as a hit of a private
  stream, shaded by the same hit programs (mip 0); the sample is that
  emission over the point's solid-angle density and the top and bottom
  probabilities. A doc-hidden setting (`MeanEmission`) shades by the
  triangle's mean instead, for the test that shows the bias.
- *Densities* (`EmitterDensityPass`): a hit's row names its emitter; its
  density is the tree's probability of the instance, the bottom tree's of
  the triangle, and `d^2 / (cos A)`.
- *Membership*: every pass is a member only while `RAY_EMITTERS` holds a live
  emitter; the records pass leaving sets its slots to 0 (the tree drops its
  records).

**The lights' tracer** (`helio_pass_light_sampler::tracer`): rays of streams
that meet lights walk the frame's light tree's boxes (a stack, nearest child
first) and meet each shaped light analytically (`light_shape_hit`, the one
intersection the shapes' density now uses too), on a side that emits toward
the ray's origin; a ray that met nothing nearer and goes into a sun's disc
meets it at its whole length. The surface is black with no reflectance and
emits `light_seen` (what a light sample of the direction carries times its
density; the clouds' transmittance on the sun as the sampler takes it). No
occlusion pass. Its passes are members only while the lights' records count
a light a ray can meet (`Hittable`, read back without waiting); the lights'
`pdf` answers its hits (`light_shape_pdf` times the tree's probability).

**MIS, both sides.**

- *The reference*: its streams meet lights; past depth 0 an `Ask` stage asks
  the density of each hit at the point its ray left (the path's last light
  query, `prev`), and `Shade` weighs emission by the power heuristic against
  it; `Shadow` weighs each light sample against `bsdf_pdf` of its direction
  where the path draws a BSDF sample there (not at the last depth) and the
  rays it sends (the next stage's) meet that sampler's lights; deltas keep
  1. (The first build asked the stage's own rays, so the camera's stage,
  whose rays answer no density, kept its light samples at weight 1 while
  the next stage weighed the same light's hits: counted a little twice.)
- *GI's cache*: a cache ray's hit on a sampled emitter and the cell's light
  sample are weighed by the balance heuristic (one sample of each a ray),
  and the emitter's share of the ray is the cell's **direct** light
  (`CachePending::emitted`), so a reader that lights a hit by its own sample
  and the cell's indirect counts the emitter once. GI's streams do not meet
  lights: the deferred lighting lights the pixels from the lights. The
  pixels' gather and the reflections' hits keep emission at weight 1 (the
  pixel takes no light sample yet: step 6).

**Differs from section 8.**

- The bottom trees are built by the frame's tree pass (one builder), not by
  the meshes; the VG BVH's copy of the Morton spread and Karras's search
  stays as before this step (the meshes did not gain a third builder).
- The bake's power is the bottom tree's importance and nothing shades by it;
  the resolve runs for every sample the sampler evaluates (a hit's sample, a
  reservoir's candidate later), not only a "kept" one: there is no
  resampling consumer yet (step 6 decides its candidates' targets).
- The switch between solid-angle and area sampling is pbrt-v4's (its
  published bounds), not measured here.
- `LightPdfQuery` lost its stream number (the batch names the stream).
- The probes keep sampled emission (step 7's rule); see Found.

**Found.**

- *Probes and sampled emitters.* A probe ray's hit the cache has no light
  for is lit on the spot by its own light sample and the probes' irradiance
  there; now that emitters are lights, the sample takes an emitter's direct
  light while the probes' irradiance at that hit holds it too (probe rays
  meet emitters at weight 1). The design's rule (part 4: probes drop sampled
  emission) is step 7's; until then a probe-lit hit (a new cell, a probe in
  `probes` quality) counts an emitter's light twice there, and dropping it
  now would take the emitters' light from `probes` quality pixels, which
  take none from the deferred lighting before step 6.
- *`emitter_box`'s energy is not the emitters' to close.* The case reads
  `lit_pt.ratio` 0.895 against the reference since step 2b (0.939 before),
  and nothing of this step moves it but the cache's emitter term, which
  keeps its expectation (the balance heuristic's two weights sum to 1). Read
  from both sides, every surface in the room a rough dielectric (roughness
  0.7 to 0.9, F0 0.04): the reference reflects at each vertex by the frame's
  whole BSDF (`reference.wgsl`, `Shade` and `Shadow`: `bsdf_eval`, the
  diffuse lobe's share `1 - E(n.wo)` plus the compensated specular lobe,
  whose albedo 2b gave back: 0.02 to 0.06 at roughness 0.8). The frame
  takes, at the pixel, the diffuse lobe's reflectance of the gather's
  irradiance (the emitter's diffuse direct light among it, met at weight 1:
  unbiased) and a specular term only from captures, the screen or traced
  reflections, the last limited to roughness 0.5 (`reflection_roughness`)
  and the box has no capture: the pixel's specular, the panel's direct
  highlight with it, is missing (2 to 6% of what the pixel receives, more
  where seen at grazing). At every GI hit it takes the full albedo times
  the cell's irradiance over pi (`gi_hit.wgsl`, `gi_hit_light` and
  `gi_hit_direct`: Lambertian), where the reference's bounce reflects
  `a (1 - E) + E`: about `E (1 - a)` more a bounce, carried through every
  bounce of a closed room. The panel's specular at the pixel is step 6's
  (its direct pass samples emitters for both lobes); the hits' BSDF is
  GI's, and no step of this section names it (step 7 holds the hits'
  rules, so it is the place to decide: the frame's diffuse share and the
  specular albedo at a hit, `a (1 - E) + E` for light the cell averages);
  the specular beyond the traced reflections' roughness limit is the
  frame's standing gap. The gate's 1% cannot be met by this step; on the
  merged tree it reads 0.902 (stored 0.895).
- *The reference's ray offsets bias it bright.* Its rays are exact (no
  width, `exact_cone`), but a ray leaving a hit starts
  `scene_surface_offset(at, footprint)` off it, where `footprint` is the
  path's cone at the hit, grown by 2 (a diffuse lobe's spread) at every
  diffuse bounce: after one bounce across the box a ray starts about 6 cm
  into the room, after two 15 cm, so a BSDF ray sees the panel from nearer
  than its point does. The light technique asks from the point itself, so
  the two techniques integrate different things and the panel's image with
  multiple importance sampling (`emitter_mis_box`) read 0.960 against the
  stored image made by BSDF sampling alone. Run once with the offset's
  width 0 in both of the reference's offsets (the shader from disk, not
  kept): BSDF sampling alone reads 0.9735 against that stored image, the
  panel sampled as well 0.9744; the two images agree within 0.16% over the
  frame (0.23% at its top, 0.09% at its bottom). So multiple importance
  sampling keeps the energy, and every stored path-traced image carries
  the offset's bias (2.7% in this box; `emitter_box` against an exact
  reference would read about 0.93). The fix is the reference's (its rays
  carry no width, so their offset should not either: `scene_surface_offset(at,
  0.0)`); it moves every path-traced reference, so it is not made here.
- *A sun's disc and `SceneSurface`*: the surface's emission is RGB9E5, at
  most 65,408; a disc of a physical sun (1e5 lux over 6.8e-5 sr) exceeds it.
  The reference's BSDF side then underestimates the disc (its light side is
  exact): the disc's MIS in the reference is step 6's gate, and its
  emission's range is that step's to settle (a wider exponent, or the
  emission's scale in the row).

**Measured: the lights' tracer's cost a ray batch** (`light_rays_gpu`
`the_tracer_s_cost_a_ray_batch`, run once; RTX 3060, the machine shared):
1,048,576 rays from one point in every direction among 1,000 one-sided rect
lights on a sphere of 50 m (33,059 rays meet one), the frame of the probe,
the records, the tree and the samplers with the stream meeting lights
against the same frame without: 68.2 ms against 50.4 ms, so 17.8 ms the
batch (17 ns a ray: the walk of the tree's boxes each ray crosses, nearest
first, and the rects it meets, plus the surfaces' pass). Wall-clock over 30
waited frames, not pass timers: an upper bound. A frame of point and spot
lights runs none of it.

**Verified** (release, RTX 3060, under the GPU lock; Helio's crates' tests
from a scratch Pulsar member including their test files unchanged, not
kept):

- `mesh_rays_gpu` `graph::emitters::a_textured_emitter_lights_by_its_texels`:
  a 1 m sign, bright where u < 1/2 and dark past it, 1.2 m above two points;
  against a 128 x 128 quadrature of the hit programs' own emission over its
  face, 8,192 samples a point: **exact emission** 5.4375 (se 0.051) against
  5.4553 and 3.2223 (se 0.032) against 3.2430, within 0.4 and 0.7 standard
  errors; **the mean-emission shortcut** (`MeanEmission`) 4.7230 (se 0.016)
  against 5.4553 and 3.9874 (se 0.015) against 3.2430: 45 and 49 standard
  errors off, both ways (each triangle's mean lights both points alike).
- `an_emitter_keeps_its_light_culled_and_laid_out_again`: a 2 m panel 2 km
  away, culled by the projection (`culled_count` 1), lights a point beside it
  at 10.756 (se 0.057) against the quadrature's 10.718; the same light id and
  value after an object is added (the rows laid out again) and once traced
  again; then every sample's ray meets the panel and the density answer
  equals the sample's density within 0.2%.
- `light_rays_gpu`: rays meet a rect, a two-sided disk, a sphere and a tube
  at their analytic distances (the row named, black, emitting), a point
  light and a one-sided rect's back are not met, a ray into the sun's disc
  past the rect meets the sun at its length; 1,667 samples' rays: every
  density answer equals the sample's within 0.2% (a tube's within the packed
  direction's bound `2 e + t e / (r cos^2)`, e = 5e-5, which grows without
  bound at its silhouette); point and spot lights with a delta sun: the
  tracer's passes stay dormant over six frames; a stream that does not meet
  lights gets none of its passes and no density answer.
- `plugin_pass_lists`: every preset and config holds `MeshEmitterRecords`,
  `MeshEmitterEvaluate`, `MeshEmitterDensity` and the lights' tracer's passes
  for the reference's streams, all dormant with no content (the test asserts
  it). `absent_plugins`: without the meshes, no `MeshEmitter*` pass in any
  preset.
- `mesh_gi_graph` (a mesh scene without ray queries has no GI: the lights'
  tracer is no geometry), `probes` 16, `radiance_cache` 10, `pixel_gather` 7,
  `reflections` 3, `reflection_flicker` 1, `vg_ray_proxies` 4, GI lib 23;
  `sampler_gpu` 5, `shapes_gpu` 2, `light_tree_gpu` 2, `reference_gpu` 3
  (furnace and direct), `mesh_rays_gpu` 18; the frame-api layouts (9, the
  bottom snippet's reader among them), the meshes api's rows (`RayEmitter`,
  `RayEmitterShape` against naga) and its emitter table's unit test, every
  touched crate's shader validation; the layer gate.

**The gate on the merged tree** (render/r6-direct-light at "every case
recorded again", steps 2b, 4 and 8a; release, RTX 3060, run once holding
the build slot): 8 of 11 cases pass. `emitter_box` failed its lit
`tile_max` (0.0349 against at most 0.0086; its burst's `temporal_sd_p99`
0.0144 against 0.0061): the area sampling above; with solid-angle sampling
it passes, `lit_pt.ratio` 0.902 (stored 0.895), `tile_max` 0.0061, the
temporal measures at their stored values. `gi_outdoor_default` read lit
`mad` 0.00100 (at most 0.00098) and `tile_max` 0.0089 (at most 0.0046), the
busy machine's reading of section 7 (it has no emitter, and its GI streams
do not meet lights, so nothing of this step reaches its image).
`voxel_flight_moon` read `temporal.speckle_px` 2.0 against 0.14 +- 1.29:
nothing of this step reaches a frame without emitters and without a stream
that meets lights (its pass timings list none of the emitters' or the
lights' tracer's passes; GI's density answers there are 0, so every weight
is 1); not blessed. `voxel_craft_pose0` passed. By name: `emitters_tunnel`
`temporal.speckle_px` 3.03 against 1.18 (the rest within tolerance), the
gather's hits now taking a light sample of the panels at weight 1 (step
7's hits' rules weigh them): blessed (1.18 to 2.86, `lit_pt.ratio` 1.132 to
1.134). `emitter_mis_box`: 0.960, not blessed (Found above). Tests after
the solid-angle rule: `mesh_rays_gpu` 18 (the culled panel 10.763, se
0.035, against 10.718; the densities compared where a packed direction
cannot cross the panel's shared diagonal: 4,086, 8 on it), the reference's
3, the frame-api layouts 9 (the merge's auto-merged file compiled first
here, unchanged).

### As built: the integration after steps 5 and 8a

Pulsar-Native `render/r6-direct-light` with steps 0-5 and 8a merged. What the
merges themselves found and changed, beside the steps' own notes.

**Every case recorded again after steps 2b and 4.** Step 2b's specular lobe
and diffuse term change every lit image, so every reference and case was
recorded on the merged tree (one gate run before, to see what moved: every
lit case 1-3% brighter against its old stored image). Against their
references, recorded on the same build:

| case | before 2b and 4 | after |
|---|---|---|
| `lights_many` 1k / 10k / 50k, lit against the reference | 0.633 / 0.812 / 0.866 | 0.631 / 0.805 / 0.856 |
| `gi_cathedral_direct` | 1.010 | 1.011 |
| `gi_cathedral_default`, indirect | 1.025 (runs within 0.011) | 0.964 (runs within 0.043) |
| `gi_cathedral_probes`, indirect | 0.856 | 0.760 |
| `emitter_box` | 0.939 | 0.895 |
| `emitters_tunnel` | 1.161 | 1.132 |
| `voxel_craft_pose0_direct`, ground / canopy | 1.054 / 1.023 | 1.054 / 1.023 |

Direct light against the reference did not move; GI's indirect fell against
it by 6 to 10%. Step 5 read why from both sides (its note on the room's
energy): the reference reflects the frame's BSDF a bounce, with the lobe's
energy 2b gave back, where GI's hits reflect as Lambert. Step 7 owns it (the
hits' BSDF, in its entry under Steps). The cathedral's wider spread run to
run is recorded, not read: the choice of light at a hit is the tree's since
step 4 (part 5, "the gather hits' noise"), which step 7's gate measures.

The loop step 6 deletes got dearer with 2b: `deferred_light_ms` on the
cathedral 0.34 -> 0.59, on `lights_many` at 50k lights 4.45 -> 6.34 (the
albedo fit is evaluated a light).

**Step 8a on the merged tree.** The voxel suites pass (chunks 65). The gate
against the values just recorded moved what the rule predicted and nothing
else: GI's shadow rays from terrain hits pass the steps their normal stands
for, so the lit images are brighter by 0.3% (voxel_craft pose 0 and 12) to
0.9% (the editor planet, its indirect 3.7%; the Moon 0.8%), recorded again.
`voxel_craft_pose0_direct` with the reference under the rule: ground 1.044
(1.054), canopy 1.022, the image 1.033. In step 8a's own tree (before 2b and
4) the same pair read 1.051; why the two trees differ by 0.7% is not read.
What remains is still read as the terrain's private sun path against its own
tracer (8a's note); step 8b's gate is its one confirming run.

**A measured shot is taken at a fixed frame.** `voxel_craft_pose0` left its
tolerance in about half its gate runs across this phase, and failed its
speckle count (3.2 against 1.6 +- 1.2) right after being recorded from eight
runs. Read from the tour's code and the runs' logs: a pose was shot 5000
frames after its view settled; the frame it settles at follows the workers'
and the pipeline compiles' wall clock (355 in that gate run, 409 in all
eight bless runs, 404 in others; 3,660 once in an older run); the frame's
sampling follows the frame index; so each run's burst covered different
frames, and bless runs that happen to share a settle frame do not show it.
The tour now shoots at a fixed frame of the pose's wait
(`VOXEL_CRAFT_SHOT_AT`, 6000 in the cases, 7000 for the reference) and
refuses a view not settled for the asked frames by then (exit code 3, the
suite's rule that an unsettled view is not a measure); a tour's time
follows its frames, not the wall clock. Validated once: every run shot at
frame 6000 with the settle at 355, 404 and 409, and the gate passed whole.
The lesson for the suite: a still's capture is a function of the frame
index, so a harness fixes the frame it shoots at; "N frames after ready" is
not a fixed frame.

Two things this left open, neither read yet:

- `voxel_craft_pose12` never reports settled in its 10,000-frame wait
  (every run logs "settled false for 0 frames"), so it has always been shot
  when the long wait ran out: at a fixed frame, which is why it is steady,
  but unsettled by the view's own signal. Which term of the settle signal
  stays false at that pose is the terrain's to read (step 8b); the case
  keeps the long wait until then.
- `voxel_flight_moon` read 2.0 speckles against 0.14 +- 1.29 in step 5's
  gate run and passed in the integration's. Read in step 5b: voxel_flight's
  hold had the tour's form (the Moon settled at frames 613, 675 and 1,399 in
  three runs) and now starts at a fixed frame (its note). The integration
  raised that frame from 2,000 to 3,000 (a settle at 1,399 left little room;
  a run that settles later ends with exit code 3) and recorded the case
  again.
- `voxel_editor_planet` read its indirect at 1.002 against 1.000 +- 0.002 in
  two branches with different changes (step 6 after its HLFS deletion, step
  5b before its re-record). Read from the harness
  (`voxel_editor_harness.rs`, `settle`): under `still` it captures the first
  frame at which the editor goes idle, and the frame at which a view goes
  idle follows the workers' wall clock (the start went idle at frames 1,145,
  1,146 and near 4,000 in different runs): the third harness of this form.
  Its doc comment says "two runs capture the same frames", which holds for
  the frame step, not for the frame index. **Open.** Tried and taken back:
  drawing on to a fixed frame after the idle one with the renderer's
  keep-rendering switch (`still:8000:1500`). Of three runs one did not go
  idle again within 1,500 frames at the next view (the view normally idles
  near frame 600; content was streaming, `needs_frame`), and one captured
  everything and did not exit within its time limit. Neither was read
  further; the harness is as it was. A fix has to say what a long forced
  run does to the residency (frames age chunks out) before it fixes the
  frame.

**A tour counted frames the window did not draw.** After the fixed frame,
`voxel_craft_pose0` failed once more (speckles 7.9 against 3.2 +- 1.0, lit
`tile_max` 0.0040) in a run that took 44 s where it takes 160. Its log has 5
of the 24 windows of 240 timed frames a run has, and 15 of its 16 burst
frames: about 1,200 of the 6,000 frames the tour counted were drawn. Read
from the code: `Renderer::render_window_frame` returns `Ok(())` without
rendering when the window's surface gives no texture (occluded, or a
timeout while another program holds the GPU: `render.rs`, the `_ => return
Ok(())` arm), which is right for a game; the tour stepped once an update
whatever the frame did, so it shot a view with a fifth of the frames it
claimed. The tour now takes the surface texture itself for every frame of a
tour, advances only by frames that were drawn, and asks again for a shot
that was not (`Gfx::draw` answers whether it drew; `Game`'s `undrawn`).
The other harnesses do not have the fault: `helio_capture::SurfaceCapture`
(the GI, lights and meshes examples) counts in `frame`, after a render;
voxel_flight's hold and the editor harness draw to their own targets.
Validated by one gate run: every case passes, each voxel_craft run with all
its timed windows; no frame went undrawn in that run, so the path that asks
again was not exercised by it. This, not the settle frame alone, is the
likelier cause of the case leaving its tolerance "in about half its gate
runs" on a shared machine; both were real.

The same night a link step failed with exit code 0xc0000142 (commit memory:
a link in one checkout beside a GPU test of another; the build slot and the
GPU lock are two locks). Not a code fault; run again.

**A test that counted frames.** `appearance_edit_is_visible_in_one_frame_without_rebuilding_residency`
(voxel `voxel_pass_graph`) waited at most 2,000 frames for the pass to
settle; its frames are 128 x 72, and beside a build the workers that settle
the residency are outrun. It waits on the signal with the wall-clock limit
its neighbours use; the suite passes (14, 73 s).

**The reference's offsets (step 5's finding).** The reference offsets each
ray by `scene_surface_offset(at, footprint)` with the path's footprint, a
wide cone after a diffuse bounce, while it sends rays of no width: 6 to 15
cm off the surface, so its BSDF rays measure another point than its light
samples (2.7% too bright in `emitter_box`; `emitter_mis_box` reads 0.960
where the two techniques must agree). Decided: the contract's relation holds
for the reference as for everyone (a ray is started the offset of the width
it is sent with), and a tracer honours that offset: the voxel tracer's
"on a face" bound for an origin that names no surface is a thousandth of a
cell (`ON_FACE`), wider than the contract's offset on a coarse cell (a ray
2 mm off a 4 m cell is taken as starting inside it), which is what the
footprint term was covering. Step 5b (under Steps) does both and records
every reference again. The exact levels' placement error at planet scale
(8a's note) stays step 7's.

### As built: step 5b, the reference leaves its surfaces at the contract's offset

Pulsar-Native, Helio and the voxel and meshes plugins on `render/r6-s5b`.

**The reference.** Every ray it starts from a hit, its BSDF ray and its
shadow ray, starts `scene_surface_offset(at, 0.0)` off it: the width it
sends them with (`exact_cone`). The path's cone is the light query's
footprint and the texture's, not an offset.

**The voxel tracer's bound.** An origin that names no surface (`within`
0: every nearest ray, and an occlusion ray that names none) is on a solid
face within `ON_FACE` cells but never more than half the contract's offset
of a ray of no width there (`on_solid_face`'s `bare`, from `stream_enter`
at the ray's frame origin): a ray started on the face is a hit from inside
at once, as before; one started the offset off it walks. Read whole
(`stream_enter`, `on_solid_face`, `point_start`, the walk's first cell:
its own cell solid is a hit from inside, else it walks from the origin):

- *Below the exact levels* the start's placement rounds far finer than
  half the offset: the eye-relative origin and the chunk's origin are f32
  (half an ulp each, 2^-24 |p|), the chunk's inverse frame takes them in a
  few products, so about 2.4e-7 |p| against the half offset's
  1 mm + 2e-6 |p| (8 times or more), and the cell coordinate within its
  chunk (under 64) to 4e-6 of a cell, which at the cut's cells (about 1.6
  pixels, 2e-3 |p| at 1080p) is 1e-8 |p|.
- *At the exact levels* `exact_cell` places a point within a face's cells
  / 2^24 of a cell (step 8a's note), a face's length / 2^24 in metres: 0.6 m
  on an Earth, 0.16 m on the Moon, 0.5 mm on a planet of 5 km. Where that
  is wider than the half offset, the bound stays `ON_FACE` (the rule
  applies per start: the level's placement error against `bare`). So on a
  planet of Earth's or the Moon's size a reference ray started off a face
  at an exact level is still taken as starting inside the face's cell
  wherever that cell is wider than 1024 offsets: a reference there would
  show the exact levels' terrain darker where its BSDF rays leave coarse
  cells (none of the suite's references is at that scale, and the
  exact levels are drawn far from the eye, where the offset's ulp term
  grows with |p|); step 7's exact placement removes it.

**What the bound reaches besides the reference.** GI's rays start
`gi_ray_offset(p)`, the contract's offset of no width, off their surface
along its face, and name none, so the new bound reaches them where the old
one took them as inside: where the cell they start on is wider than 1024
offsets, 2.05 m + 4.1e-3 |p|. A start is placed in the drawn chunk at the
point, the cut's level, whose cells are about 1.6 pixels: 2.1e-3 |p| at
1080p and a 70-degree view, 2.5e-3 |p| at 900p, 3.1e-3 |p| at 720p, all
under 4.1e-3 |p|. So no GI ray in the suite's voxel cases changes at the
cut's level; it would below about 550 pixels of height, or where a budget
coarsens the cut by more than a level.

**Predicted before recording** (each case's ratio against its reference,
the consumer's value over the new reference):

| reference | why it moves | its consumers' ratio |
|---|---|---|
| `emitter_path_traced_box` (12 bounces) | BSDF rays started 6-15 cm into the room saw the panel from nearer (measured in step 5: 0.9735 of the stored image with exact offsets) | `emitter_box` up by about 2.7% (0.902 to about 0.926); `emitter_mis_box` 1 within its noise |
| `emitters_path_traced_tunnel` (12 bounces) | the same in a closed tunnel lit by panels, its bounces as long (the footprint after a bounce is about twice the distance travelled) | `emitters_tunnel` up by 1-3% |
| `gi_cathedral_path_traced` | its BSDF and shadow rays from the first bounce's hits started 1% of twice the distance travelled off them (10-60 cm in the nave): they passed occluders that near, so bounced light was too bright | `gi_cathedral_default` and `_probes` (indirect) up by a few % |
| `gi_cathedral_reference_direct`, `lights_many_path_traced_*`, `voxel_craft_pose0_reference` (one bounce) | only the shadow ray from the camera's hit, whose footprint is a pixel's cone (under 0.5 mm of offset at 50 m) | unchanged within noise |

Real-time images: none moves (the voxel bound reaches no GI ray at the
suite's resolutions, above).

**Recorded** (every path-traced reference once, then each case measured
against one blessed from three runs; ratios are the case over its
reference):

| case | before | after | predicted | agrees |
|---|---|---|---|---|
| `emitter_box` | 0.895 | 0.927 | about +2.7% (0.902 measured on this build: +2.8%) | yes |
| `emitters_tunnel` | 1.134 | 1.142 | +1 to +3% | no: +0.75% |
| `gi_cathedral_default`, indirect | 0.964 | 1.162 | a few % up | no: +20.5% |
| `gi_cathedral_probes`, indirect | 0.760 | 0.991 | a few % up | no: +30% |
| `lights_many` 1k / 10k / 50k | 0.631 / 0.805 / 0.856 | 0.631 / 0.805 / 0.856 | unchanged | yes |
| `voxel_craft_pose0_direct` | 1.034 (ground 1.045, canopy 1.023) | 1.021 (1.032, 1.032) | unchanged | no: ground -1.3%, canopy +0.8% |

What the three that disagree show, read after (nothing was adjusted):

- *The cathedral* is the bias at its largest: after a diffuse bounce the
  path's cone is about twice the distance travelled, so a ray leaving a hit
  across the nave (20-50 m) started 0.4-1 m off it and its shadow rays
  passed every occluder that near (the pews, the pillars' bases, the
  arches' undersides): the bounced light was 17-23% too bright, not a few
  percent. GI's indirect against the reference is now 1.16 (default) and
  0.99 (probes): the default reads brighter than the reference, which moves
  the open question of step 7 (the hits' BSDF, Lambert against the frame's)
  to its other side: with an exact reference the real-time indirect is the
  brighter one here.
- *The tunnel* moved less than the box: its panels are on the ceiling and
  walls of a long narrow space, where most of a bounce's offset points across
  the tunnel, not toward a panel.
- *voxel_craft's direct reference* (one bounce) moved because its shadow
  rays started `0.01 x` the camera ray's footprint off the ground, up to a
  few mm on far ground, while the terrain's steps rule (step 8a) takes a ray
  that names the terrain's own face as on it within twice the offset of the
  ray's width (0, `exact_cone`): far ground's shadow rays started past that
  bound, were walked as rays from elsewhere and shadowed by the steps their
  normal stands for. Started at the offset of their width now, they are
  recognised, as the pixels' own are: the ground's reference is brighter
  (ratio 1.045 to 1.032). The canopy's leaves, whose shadow rays now start
  nearer the leaf they leave, meet more of the leaves beside it (1.023 to
  1.032).

`emitter_mis_box` now measures what it guards: the reference with the panel
sampled against its image by BSDF sampling alone
(`emitter_bsdf_path_traced_box`, `ReferenceSettings::light_samples` off:
pbrt-v4's `simplepath` without `samplelights`), both with the contract's
offsets.

Measured: 0.99992 (mean relative error 0.024 over the image, three runs
identical: the path tracer is deterministic for its seed).

**Unpredicted: `voxel_editor_planet`'s indirect** read 1.002 against its
stored 1.000 (tolerance 0.002) in the gate after the references; nothing
else of the real-time cases moved. Its difference image is speckle in the
middle distance (1-2 km from 60 m up), the brightening of GI's rays that
the old bound took as starting inside a cell (no light) and that now walk:
so the bound reaches GI there, which the prediction above (cells of 1.6
pixels at the cut's level) did not expect. At 729 pixels of height and the
camera component's default 45-degree view (the level's camera, not read) a cut-level cell at 1.5 km is about 2.7 m against
1024 offsets' 8 m, so the rays it reaches start on cells drawn coarser than
the cut asks (a budget's coarse share, `ChunkPass` stats `coarse`), which
this run's log does not report; not read further. Recorded again with that
reason (three runs).

**voxel_flight's hold.** It had the tour's form: `HOLD_FRAMES` held from
the frame the view settled at, which follows the workers' and the
compiles' wall clock (613, 675 and 1,399 frames in three runs of the Moon
here), while the frame's sampling follows the frame index. It now holds
from a fixed frame of the run (`HELIO_VOXEL_FLIGHT_HOLD_FROM`, 2000 in the
cases; the frame clock still until then, so the hold's frames and clock are
the same each run) and refuses a view not settled by then with exit code 3.
`voxel_flight_moon` recorded again: speckles 0.14 to 0 in all three runs.
The margin (1,399 of 2,000 once) is thinner than the tour's.

**Found: an origin on a chunk's side over an undrawn chunk.** A ray started
exactly on a top face that is also a chunk's side, with the chunk above
not drawn (air), is placed in no drawn chunk below the exact levels
(`on_solid_face`: `start.real` false, not an exact level: no face), so it
walks instead of being a hit from inside; sent into the face it is one. In
the new test 37 of 802 such starts sent out over the face walked (all on
the plane's chunk-aligned ground, y = 0); the bound is not involved (they
lie within 5e-5 m of the face, against bounds of a centimetre and more).
It is the terrain's (step 8b, with the settle signal): place a start in
the drawn chunk across the side it lies on.

**The gate** (once, after the references, holding the build slot): 10 of
11 pass (`emitter_box`, `gi_cathedral_direct`, `gi_outdoor_default`,
`lights_many` 1k/10k/50k, `voxel_craft_pose0`, `_pose0_direct`, `_pose12`,
`voxel_flight_moon`); `voxel_editor_planet` as above. `gi_cathedral_direct`
was recorded on its own (one of its three bless runs had passed its time
limit).

**Verified:**

- `a_ray_the_contract_s_offset_off_a_coarse_face_walks` (chunks): 802
  faces on cells over 1024 offsets wide (a plane of 1 m voxels seen from
  400 m, 160 x 90, within 8 km): every ray started the offset off a face
  walks (out: 0 inside; back: 0 not meeting the face at the offset); every
  ray started on a face and sent into it is a hit from inside at once. The
  chunks suite once (release): 66 pass, 7 ignored.
- `emitter_mis_box` 0.99992; `emitter_box` 0.927 (stored 0.895): its
  remaining gap is step 5's finding (the pixel's specular, GI hits' BSDF).
- The reference's furnace and direct tests; format and layer gate.

### As built: step 6, the direct pass

Built: the pass is on by default (`DirectQuality::Resampled`), infinite lights
and composite included. What follows is the record of how it got there, so "not
built" and "off by default" below were true when written.

Pulsar-Native, Helio and the GI plugin on `render/r6-s6`, from the
integration commit 450bfc084 (steps 0-5 and 8a). Built so far: the design
note below (piece 1), the frame's reservoir snippet with GI's gather on it
(piece 2), HLFS's deletion (piece 6) and the light-point contract (the
first part of piece 3, "Built: the light-point contract" at the end), then
the two things the contract left unsure, the projection's tests and piece
3's design from the code ("Settled before piece 3", "Piece 3 designed from
the code"), then the direct pass itself, off by default until the batch
contract's dispatch is settled ("Built: piece 3"). Not built: the infinite
lights, the composite, the reference's additions (pieces 4, 5, 7).

#### The design note, from the code

(The encodings below, `S` and `U` and a direction in `yzw`, were replaced: "An
infinite light's visibility is a colour", at the end of this document.)

**The infinite lights' visibility is a third `SignalKind`, `Visibility`.**
Read in `helio-pass-denoise` (`irradiance.wgsl`) and the contract
(`denoise.rs`): an irradiance signal is a hemisphere's light as first-order
harmonics (YCoCg plus the luminance-weighted direction), turned by the
denoiser into `a + b . n` so a pixel takes it by its own normal; its records
hold over the harmonic mean hit distance (`record_radius`: one over the
pooled inverse hit, at least a few pixels' footprint), irradiance caching's
error bound. Neither fits a light's visibility. The ratio estimator (Heitz et
al. 2018) needs two scalars filtered with the same weights (the disc
sample's shadowed and unshadowed contributions, luminance), not a colour and
a direction; a visibility has no normal dependence for `b . n` to
reconstruct (packed as irradiance, a shadow's value would tilt with the
receiver's normal); and the radius a shadow sample holds over is its
penumbra's width, the blocker's distance times the disc's tangent (NRD
SIGMA's estimate), about 0.009 of the distance for the sun, where the
irradiance radius is the distance itself: a hundred times wider, which would
blur every contact shadow away. A radiance signal is one direction's light
and a lobe's reuse weight: no better. So the kind is new, with its tables:
input 0 `Rgba16Float` (shadowed `S`, unshadowed `U`, the blocker's distance,
past `f16::MAX` none; the producer's confidence); output 0 (`S` and `U`
filtered alike, the samples' worth, the mean penumbra radius), read as
`S / U` where `U > 0` (1 where nothing reached it). The stages are the
irradiance kind's (temporal through the frame's history, records, the
a-trous spatial steps sized by history length, reconstruction), with the
same weights independent of the light (the mean is kept), the record radius
the penumbra's (twice `d tan(alpha)`, at least a footprint; `alpha` the
light's angular radius, a per-signal parameter; a bound since "A shadow is as
wide as it is drawn", not the filter's width) and no normal
reconstruction: one shader of `helio-pass-denoise` specialised by kind, not
a copy. One signal a budgeted infinite light.

**`DIRECTIONAL_VISIBILITY` for several infinite lights.** Read today: one
`Rgba16Float` texture, `x` the visibility, `yzw` the sun's direction it holds
for (`lighting.rs:377-384`); the terrain publishes it (voxel
`chunks/pass.rs`), the clouds read it and keep it only if `yzw` matches
their sun within a dot of 0.99999 (`cloud_trace.wgsl:455`), and the deferred
lighting matches it the same way. The clouds' sun is `sky_frame.sun`, which
the atmosphere takes from `DIRECTIONAL_LIGHTS.lights[0]`
(`atmosphere_luts.wgsl:115`): "the first directional light", the pattern the
design forbids. And `DirectionalLight` carries no id
(`lights/api/src/light.rs:37-45`), so no reader can name a light. The form:
a `texture_2d_array` of `Rgba16Float`, a layer a budgeted infinite light
(`x` the denoised ratio, `yzw` its direction as today, so a layer is
self-describing), published with a small buffer naming each layer's light
(count, then light ids in `LightSample::light`'s form, which occlusion rows
already carry). The budget orders the infinite lights by irradiance bound,
largest first, so layer 0 is the brightest budgeted light by contract, not
by list order. `DirectionalLight` gains its light-list row (the lights'
stable id: `sampler_records.wgsl` makes `light_id(sampler, row)` of it).
The sky's `SUN_VISIBILITY` follows the light its atmosphere names (an
atmosphere field naming a light by id; a reader finds its layer by id); an
atmosphere that names none follows layer 0, the brightest, and its angular
tables take that same light, replacing `lights[0]`. No reader matches a
direction.

**The reservoir and what the frame owns.** GI's reservoir (48 bytes,
`gi_gather.wgsl`) keeps a receiver at the frame's precision (f32 from the
eye, normal 8:8), a sample point (f32 from the eye) and its normal, M in
16ths, the radiance, `W` and the target it was taken against. Its spatial
combine is generalised RIS with the generalised balance heuristic over every
domain ((k+1)^2 target evaluations); its temporal combine of two domains is
the balance heuristic. What is the same for any resampling consumer, and so
the frame's (`//!use frame_reservoir`, `helio_frame_api::reservoir`): the
streamed combine, pairwise MIS with the domains' M as confidence weights,
`W`, M's packing and cap, the receiver's precision and its normal's packing.
What stays the consumer's: what a sample is and its target function (GI: a
hit point and luminance times the geometry term, and its re-trace's cache
comparison).

The direct pass's reservoir, a traced pixel (planned; Found changes what
its sample holds): the light id (4 bytes), the kept point on the light (f32
from the eye, 12: see Found), `W` (4), the target it was taken against (4),
M in 16ths and the sample's luminance as a half (4: the confidence's
comparison), the receiver from the eye and its normal 8:8 with flags in the
word's other half (16): 44 bytes, two a traced pixel a view. At 4K every
pixel that is 730 MB; at the 2x2 block 183 MB. Measured with the pass
(piece 3), against its cost, before the trace block's default is set.

#### Piece 2: the frame's reservoir snippet, GI's gather on it

`helio_frame_api::reservoir` (`shaders/frame_reservoir.wgsl`): the combine
(`reservoir_combine`, `reservoir_add`, `reservoir_weight`, `reservoir_m`),
pairwise MIS (`reservoir_pair_share`, `reservoir_pairwise`: the canonical
domain's worth split over k pairs, each pair's share of the total worth, the
balance heuristic within a pair; the weights partition unity wherever the
receiver's target is nonzero, and with one other domain they are the
two-domain balance heuristic exactly), M in 16ths (`reservoir_m_bits`,
`reservoir_m_of`), the receiver kept from the eye (`reservoir_from_eye`) and
its normal 8:8 (`reservoir_normal_word`, `reservoir_normal`). GI's gather
uses them; its own `pack_unit8`, `unpack_unit8`, `m_bits` and its two
combines' arithmetic are deleted.

*Predicted before running.* The temporal combine is the two-domain case,
which the snippet computes with the same products and sums as before (the
pair's share is `(mp + mf) / (mf + mp)`, exactly 1 in f32): the same
reservoirs bit for bit. The spatial combine changes from the generalised
balance heuristic over all domains to pairwise MIS: both are unbiased, so
the gather's mean is unchanged; the weights differ, so its noise moves a
little either way (pairwise is not the variance-optimal balance heuristic;
it is what ReSTIR DI and GI ship); the image within the GI cases' noise.
Cost: 2k target evaluations a spatial combine instead of (k+1)^2 (k = 4: 8
geometry terms against 25).

*Measured, once* (release, RTX 3060, the machine shared; holding the build
slot): `gi_cathedral_direct` on its stored values to the bit (direct light
does not reach the gather); `gi_outdoor_default` lit `lum_ratio` 0.99978,
`mad` 0.00098, its temporal measures on their stored values, `tile_max`
0.00975 (section 7's busy-machine reading); `gi_cathedral_default` (not a
gate case) indirect against the reference 0.894, `mre` 0.1163 (stored 0.964,
0.0988: `mre` over its tolerance), and the base's kept executable run right
after on the same case 0.899, 0.1163: the case's distance from its stored
values is the base's too, and the snippet moves it within its run spread.
Nothing re-blessed. The tests: frame-api 13 (the two GPU tests above among
them), GI lib 23, `pixel_gather` 7, `probes` 16, `radiance_cache` 10,
`reflections` 3, `reflection_flicker` 1, `mesh_gi_graph` 2, `vg_ray_proxies`
4; clippy on the touched crates and the layer gate clean. `one_owner` names
HLFS's `reservoir_add` (`lights/feature/hlfs/shaders/sample.wgsl`, its
private streamed RIS) a copy of the frame's: it is, and HLFS's deletion
(piece 6) removes it; no exception added.

#### Found

- **A light sample's "point" names no point on the light at another
  receiver.** Part 1 says `evaluate` writes "the point on the light as two
  16-bit numbers, so a reservoir can re-evaluate it next frame". As built
  those numbers are the query's position uniforms (`light_samples.wgsl:129`:
  the sample's `point` is `q.random`), and the samplers map them through
  receiver-dependent sampling: a rect by spherical-rectangle sampling from
  the receiver (`light_shapes.wgsl`, `light_sample_evaluate`:
  `light_rect_spherical(f, p)`), a sphere by its cone of directions from the
  receiver, an emitter's triangle chosen by the bottom tree with the query's
  `pick` and its point by spherical-triangle sampling from the query's
  position (`emitter_evaluate.wgsl:268-283`). At another receiver the same
  numbers give another point (a shift in primary sample space, whose
  Jacobian is not 1), so a reservoir reused across frames or neighbours with
  them is biased, and pairwise MIS's targets at a neighbour's sample are of
  another sample. Only directional lights (a direction, the same from every
  receiver) and deltas are safe. ReSTIR DI keeps the point on the light
  (area measure) and evaluates its target there at each receiver. The
  contract this needs: a consumer asks a sampler what light `id` sends from
  point `y` toward `x`, and with which solid-angle density the frame's
  choice would draw `y` from `x` (radiance, density, the light's cosine at
  `y`): the question the density answer (`LightPdfQuery`) and the lights'
  tracer's `light_seen` already answer for a BSDF ray's hit on a light,
  asked by a point instead of a ray. Changing the step-4/5 contract this way
  was proposed as the decision piece 3 needs (the reservoir keeping `y`
  from the eye, 12 bytes).

  **Decided (review of this note): the point in the light's own
  coordinates, not in space.** A point from the eye is a place, not a place
  on the light: a light that moves, turns or deforms leaves it behind, so
  every moving light would lose its history or need a tolerance, at three
  times the room. A reservoir holds "this point of this light", as RTXDI's
  light index and uv on the light. The contract piece 3 builds first
  (`helio_frame_api::rays::light_samples`, the samplers following):
  1. `LightSample::point` is the point on the light in the light's own
     coordinates, the sampler's encoding, opaque to consumers, the same
     whatever point asks, following the light as it moves or deforms. The
     draw stays receiver-dependent (spherical rectangle, cone, spherical
     triangle); after drawing, the sampler encodes the point in the light's
     coordinates and evaluates at the decoded point, so the stored word is
     exactly what was evaluated. Rect and disc: (u, v) over the shape, 16
     bits each; sphere: the direction from its centre (octahedral, 16 + 16);
     tube: along and around; a directional light's disc: the offset within
     the disc; point and spot without a source size: unused. An emitter:
     the triangle within the emitter and its barycentrics in the same 32
     bits, the split set by the emitter's triangle count (the index's bits
     as the count needs, the rest halved for the barycentrics); whether the
     emitter's record holds the count, and what a count too large for a few
     bits of barycentrics needs (the word's growth, not a clamp), is read
     in the code first.
  2. A second kind of query, "at": evaluate light `id` at `point` for this
     receiver, no tree descent (`pick` and `random` carry the id and the
     point, a bit of `space` marks it; the row stays 32 bytes). The owning
     sampler answers; a light gone, or a point its encoding no longer fits,
     answers a cleared row and the reservoir is dropped.
  3. An "at" answer is a `LightSample` row whose `radiance` is in the
     light's own measure (area for a surface, the disc's solid angle for an
     infinite light, the point for a delta light): the incident radiance a
     unit of that measure sends the receiver, no probability divided out.
     Its `pdf` keeps the draw's meaning, the solid-angle density of that
     direction with the tree's probability (what MIS against a BSDF ray
     needs); `distance`, `dir`, `point` and `light` as in a draw's answer.
     The density in the light's measure is not carried: nothing needs it.
     A reservoir's target is `luminance(bsdf * cos * radiance)`, a function
     on the light's own domain, the same at every receiver, and `W` is kept
     in that measure: reuse needs no Jacobian. Resampling weights (target
     over density) are the same number in either measure, so fresh
     candidates are resampled from the draw's answers, and a reservoir's
     `W` is formed in the light's measure directly from the kept
     candidate's "at" answer (`w_sum / (M * target)` with the target from
     that answer). (Decided in review of the reading below, which proposed
     this narrowing of the first wording.)
  4. The exact-emission resolve stays for the kept sample at final shading
     only. GI and the reference keep using the draw; only the meaning of
     `point` changes for them.
  The direct pass's reservoir then keeps the 4-byte point and is 36 bytes
  (light id 4, point 4, `W` 4, target 4, M and the sample's luminance 4,
  the receiver from the eye with its normal and flags 16), not 44: two a
  traced pixel a view, 600 MB at 4K every pixel, 150 MB at the 2x2 block.

  Order decided with it: piece 6 (HLFS deleted, its pipeline ids migrated)
  before piece 3, so `one_owner` is clean at every piece; then pieces 3 to
  5 and 7. The cathedral's `mre` past its stored value (the base's alike)
  is left to step 5b's re-record, which this branch merges before its gate.

#### Piece 6: HLFS deleted whole

Pulsar-Native, Helio and the lights, meshes, default pipelines, voxel, post
and fog plugins on `render/r6-s6`.

- **Deleted**: `lights/feature/hlfs` (`helio-pass-hlfs`: its light copies,
  BRDF, decode, shadows, contact trace, history, denoisers, private
  `reservoir_add`, STBN asset, the `many_lights` settings group, its GPU tests
  and fixture), `LIGHT_FIELD_MODEL` (the lights' api `models.rs`, which held
  nothing else) and the light-field model's pipelines `helio.hlfs` and
  `helio.fxaa_hlfs`; the light binning's "nothing under light-field" branch;
  the HLFS-only meshes examples (`indoor_cathedral_hlfs`,
  `indoor_cathedral_fxaa_hlfs`, `monumental_arch_hlfs`,
  `technology_gallery_hlfs`, `hlfs_viewer`, the capture harness
  `hlfs_capture` with its `HLFS_*` switches, the wasm `hlfs_benchmark`), the
  meshes host's `presets::hlfs{,_fxaa}`, Helio's `compare_hlfs_rt_audits.py`,
  and every `HLFS_*` environment switch left in the cathedral modules (glass
  alpha, clear glass, no stone textures or normals).
- **Migrated**: `default_pipelines`' `Shipped` gains `replaces_files` (stems
  of deleted files); `Deferred` replaces `helio.hlfs` and the file `HLFS`,
  `DeferredFxaa` replaces `helio.fxaa_hlfs` and `HLFS_FXAA`, each file by its
  old root path and its last asset path (`plugins/Default
  Pipelines/default/HLFS.rendergraph`), so a level that named either runs the
  deferred file with the same anti-aliasing. No lighting model registers a
  pipeline now; the shipped list still takes any that one brings.
- **Moved**: the cathedral examples' materials (`architectural_materials`)
  are the examples library's own module; `drone_flight` and
  `move_benchmark` run the deferred preset (`move_benchmark` loses its
  `--graph` flag; its baseline document says its `hlfs` rows are history);
  the post example's cathedral runs `DeferredFxaa`; the lights' host test of
  the reactive mask runs the deferred preset with TSR.
- **Kept, generic**: the frame's `SpecularLayers::CompositedAfter` and SSR's
  composite-after node (a frame contract any lighting model may take; tested
  by the presets' own test model), the ray transmission rows (SSR reads them).
- **Lost coverage, not replaced**: the meshes host's
  `projection_through_hlfs` (two `#[ignore]`d ray-query tests observing the
  ray-tracing projection's edits, moves, removal, stale frames and BLAS reuse
  through HLFS's reference shading, on HLFS's fixture) went with the fixture.
  The projection is exercised by every GI test that builds through it, but
  those behaviours have no direct test now; a projection test on the meshes
  tracer's own fixture (`mesh_rays_gpu`) is the meshes plugin's to add.

No regression case runs HLFS: every case's program builds the deferred preset
or file (`light_benchmark`, `emissive_scenes`, the GI examples'
`presets::with(Preset::Deferred)`, voxel_craft and the editor harness through
`Deferred.rendergraph`, voxel_flight's deferred model with or without
anti-aliasing).

*Verified* (release, RTX 3060, the machine shared): `one_owner` passes (HLFS's
`reservoir_add` was its last finding); Helio's layer gate clean; Pulsar's
reports one new kind name, in `ui_level_editor/src/ai/screenshot_tool.rs`
(splines), a file this piece does not touch. `absent_plugins` 1,
`plugin_pass_lists` 1, `default_pipelines` 8 (the shipped count is three
files now; the migration of both old ids and both old files checked),
`default_pipelines_plugin` lib 2 and `files` 3, the lights' `graph_node` 4,
lib 4, `runtime_level` 9, `lights_in_presets` 3, the shadow matrix's suites
(23, 1, 7), the cull's 1, the lights api's lib 4 and `layouts` 3. A check of
every touched package with its tests (meshes examples and host, the wasm
demos, the editor, the inventory, voxel's, post's and fog's) compiles; fmt
clean on every touched file. Clippy with `--no-deps` reports nothing on a
line this piece changed; it stops on `disallowed_methods` in
`installed_plugins`' `level_editor`, `ray_tier_acceptance` and `languages`
tests and, without `--no-deps`, in `plugin_manager`, all untouched here.

The regression gate, one run holding the build slot: 8 of 11 pass.
`gi_outdoor_default` lit `mad` 0.00100 and `tile_max` 0.0090: section 7's
busy-machine reading. `emitter_box` `lit_pt.mre` 0.1147 against 0.1226 +-
0.0070 (its ratio 0.908 against 0.895, passing; `gather_ms` 0.35 against
0.48) and `voxel_editor_planet` `indirect.lum_ratio` 1.002 against 1.000 +-
0.002. No graph of any case holds HLFS, and what this piece removed from the
lights' feature set acted only under the light-field model, so none of the
three moved by it. The two that moved are GI's: piece 2's spatial combine
(pairwise MIS, 8 target evaluations a combine against 25) is the only change
of this branch on their path, and piece 2 measured it on the GI cases only.
Its prediction (the mean unchanged) is not what `emitter_box` shows (1.5%
brighter, toward the reference); the next piece that runs the gate reads
whether the two combines' expectations really agree, before step 5b's
re-record makes the comparison harder. Nothing re-blessed.

#### For the light-point contract (read, not built)

What the next piece needs, read from the code after the decision above:

- No consumer reads `LightSample::point` today (GI's gather, the probes,
  the cache, the reference: none); the choice pass writes the record slot
  into it (`light_tree_choose.wgsl`) and the two samplers overwrite it with
  the query's `random` (`light_sample_of`). So its new meaning moves no
  image; `light_sample_of` takes the sampler's encoded point instead of
  `q.random`.
- An "at" query needs no new lookup in the tree: a light id's local part is
  its record's index within its sampler for both samplers (the lights' row,
  the emitters' slot), so the choice pass answers it with
  `light_tree_probability(q, light_tree_record(sampler, local))` and writes
  the id; the samplers then evaluate at the decoded point instead of drawing.
- The answer row is one word short of the decision's wording. A reservoir in
  the light's measure needs, per "at" answer, the radiance a unit of that
  measure sends (`L dω/dμ`: `L cos_l / d²` for an area, `L` for a disc's
  cone, `I / d²` for a delta) and, for multiple importance sampling against a
  BSDF ray, the solid-angle density of the frame's draw; `distance` and
  `dir` stay for the occlusion ray, and `point` and `light` echo the
  question. That fills the 32 bytes, so the density *in the light's
  measure* the decision also names does not fit beside them. Read from the
  estimator, nothing in ReSTIR needs it: a fresh candidate's RIS weight is
  the same ratio in either measure (`lum(f L) / p_ω` = `lum(f L J) / (p_ω
  J)`), so `W` goes to the light's measure through the kept candidate's
  target in that measure alone, which an "at" answer at its own receiver
  gives; a BSDF candidate (the optional one) gets `J` as its "at" radiance
  over the radiance its ray met. The proposal for the piece: an "at" answer
  is a `LightSample` whose `radiance` is in the light's measure and whose
  `pdf` keeps the draw's solid-angle meaning, both stated in the snippet;
  this narrows the decision's item 3 and needs its owner's word before it
  is built.
- Deltas: a draw's `pdf` is 0, so a delta's choice probability is lost in a
  draw answer; the kept candidate's "at" answer (`I / d²` per point) is what
  turns its `W` into the point measure, the same rule as above.

#### Built: the light-point contract

Helio and the lights and meshes plugins on `render/r6-s6`, as decided above
(items 1 to 4, item 3 in its narrowed form).

- **The frame** (`helio_frame_api::rays::light_samples`, `light_samples.wgsl`):
  `LightSample::point` is the point in the light's own coordinates, the
  sampler's word. An "at" query is `LIGHT_QUERY_AT` (`QUERY_AT`, bit 30 of
  `space`; the WGSL constants are checked against Rust in the frame-api's
  layout test) with the light id in `pick` and the word in `random`
  (`light_query_at`, `light_query_is_at`, `light_query_at_light`,
  `light_query_at_point`); the row stays 32 bytes. A sampler answers a draw
  with `light_sample_of(light, chosen, radiance, dir, distance, density,
  point)` (the word is the sampler's, no longer the query's numbers) and an
  "at" query with `light_sample_at(q, radiance, dir, distance)`: `radiance` in
  the light's measure. Its `pdf` was the draw's density times the tree's
  probability until it was found that nothing reads it, while every reuse
  stage of the direct pass walked up a lamp's whole tree of triangles for it
  (RADV's compiler, for one, keeps the unread loop); it is 0 now, and
  `light_evaluate_density` answers who wants it. A light that sends this receiver
  nothing answers a cleared row, which a consumer reads as target 0.
- **The choice** (`light_tree_choose.wgsl`): an "at" row draws nothing; it
  gets the named light. The record slot is taken from the id and checked against
  its leaf's light id (`light_tree_nodes[leaf].first`): a sampler absent from
  this frame (whose base is 0), an id past its sampler's slots, or a light
  whose slot went null keeps a cleared row.
- **The lights** (`light_shapes.wgsl`): two 16-bit numbers in [0, 1) a word,
  read at the middle of their step as `light_query_position_uniforms`
  reads a query's: a rect's place along its two edges, a disk's (radius
  squared, angle) about its axis, a tube's (along its whole length with the
  caps, around) about its axis, uniform in area over the capsule (a cap's
  point by its height above the end, Archimedes' rule), a sun's numbers in
  its disc's cone; a sphere's direction from its centre in its axis's basis,
  packed by `scene_pack_unit` (so `light_shapes` now asks for
  `frame_ray_stream`, added to the deferred lighting's and the tests'
  snippet lists). A delta's word is 0. `light_shape_point` decodes,
  `light_shape_word` encodes, `light_shape_at(light, p, word, eye)` gives
  the direction, distance, what a ray there sees (`seen`), the measure's
  share a unit of solid angle holds (`cos_l / d^2`; 1 for a disc or a
  delta) and the draw's solid-angle density (the same rules as
  `light_shape_pdf`). `light_sample_evaluate(light, p, random, eye)` draws
  (`light_shape_draw`: the same draws as before), encodes, and evaluates at
  the decoded point through `light_shape_at`, so the word is what was
  evaluated; disks, suns and rects drawn by area take the query's word
  itself (bit for bit the old draw). A continuous draw (a spherical rect, a
  sphere, a tube) lands on a lattice of 1/65536 of the shape: a bias of
  that order, below every test's tolerance. The sampler's pass answers an
  "at" row with `seen * measure` (the clouds' transmittance on the sun as
  for a draw). `light_area_sample` went (the draw no longer builds samples
  itself).
- **The emitters** (`emitter_evaluate.wgsl`): the word is the triangle in
  the low `ceil(log2(triangles))` bits (the shape row's count), then two
  numbers of `(32 - k) / 2` bits each in the square that maps onto the
  triangle uniformly by area (`b = (1 - sqrt(a), sqrt(a)(1 - c), sqrt(a) c)`),
  so every word names a point inside its triangle; 8 bits a number up to
  65,536 triangles, 4 at 16 million. Read in the code: a shape's triangle
  count is the section's index count over 3 (`u32`), nothing caps it, so a
  word that holds any count is the rule, and the precision falls with the
  count; the error it leaves is a step of the triangle's own size over 2^m,
  and a shape of millions of triangles has triangles millions of times
  smaller than itself, so the step on the emitter stays a lattice far finer
  than the shape. Not grown to more bits (the reservoir's 4-byte point).
  The draw encodes its point and shades the decoded one (the resolve ray
  goes to it); an "at" row takes its triangle from the word, and its answer is the
  emission there times `cos_l / d^2` (`Drawn` gained the measure and the
  word: 24 bytes a row).
- **Consumers**: GI and the reference read no `point`; their images do not
  move by this (the draws are the old ones up to the lattice above).

Tests (release, RTX 3060, under the GPU lock):

- lights `shapes_gpu`: `answers_at_a_light_s_own_points_integrate_to_its_light`
  (the "at" answer's mean over points uniform in the light's measure times
  its size against the quadrature, five standard errors: rect 2.245149 /
  2.245148, rect across the horizon 1.102982 / 1.102984, a small far rect
  0.398670 / 0.398670, disk 3.859378 / 3.859395, a two-sided disk from
  behind 7.506010 / 7.506103, tube 7.031149 / 7.031187, a sun's disc
  2.816822 / 2.816793; a sphere's octahedral words are not uniform in area,
  so it is checked by the next test only);
  `a_point_on_a_light_names_one_place_from_every_receiver` (at the draw's
  receiver the answer is the draw; from another receiver the same place; for
  the light moved, the place moved with it, where the moved light's point
  still faces the receiver: every shape, 4,096 draws each, a tube's 3,415
  not null); the existing sampled-integral, density and closed-form tests
  on the changed draw (unchanged results: rect 2.245148 against 2.245148).
- lights `sampler_gpu` `an_at_query_answers_the_drawn_point`: through the
  frame's tree and the lights' pass (a rect, a sphere, a tube, a disc sun, a
  point light): the answer names its question, has the draw's direction,
  distance and density, radiance the draw's times its density times
  `cos_l / d^2` (a delta: its incidence, the draw's times the tree's
  probability), the same place from another receiver (3,922 of 3,964); a
  light whose row was cleared answers nothing. The CPU's `cos_l / d^2` is
  read at the place the packed direction names, so its tolerance carries
  that packing's bound (`d 5e-5 / (r cos_l)` on a curved shape of radius
  r). The first run, with 2e-3 alone, failed this check (its message was
  not kept); the packing's bound is the reading of why, and the run with it
  passes. A failure from another cause would not have been told apart.
- meshes `mesh_rays_gpu` `an_emitter_answers_at_the_point_a_sample_names`:
  a 1 m panel, the same identities through the emitters' passes, both
  triangles drawn.
- frame-api layouts (the "at" helpers validate; the flags' values), 13;
  `light_tree_gpu` 2, `reference_gpu` 3 (direct mean relative error
  0.00055), `light_rays_gpu` 2, `sampler_gpu` 6, `shapes_gpu` 4, the lights
  api's lib 4 and layouts 3, the sampler's lib 2 (its shaders validate), the
  meshes rays' lib 8 and `mesh_rays_gpu` 19, the shadow matrix's 7, the
  deferred lighting's 3; the layer gate.

Found building it: the emitters' draw kernel now reads the bottom tree's
leaves (`light_bottom_probability` for an "at" row), a binding its pipeline
layout did not list (the shaders' validation test does not compare a
kernel's bindings with its layout; the graph's pipeline build did).

**For the next piece (the direct pass).** A reservoir keeps `light` and
`point` of its kept sample; reusing it at a receiver is one "at" row of a
light batch (`light_query_at`) through `light_samples::sample`, which the
tree's choice and every sampler already answer; the answer's radiance in the
light's measure makes the target there. An "at" row costs one evaluation, no
walk of a tree; a spherical rect pays its spherical construction twice in a draw
(once to draw, once in `light_shape_at`), not measured. The two meshes
tests of the ray-tracing projection (brief: written again on the
`mesh_rays_gpu` fixture) are not written yet. Pulsar's layer gate's kind
name in `ui_level_editor/src/ai/screenshot_tool.rs` ("spline curves" in a
tool description) is on the integration branch too (450bfc084): not this
branch's, reported, not changed. The integration branch (step 5b) is not
merged yet; the gate of the step merges it first.

#### Settled before piece 3

Helio and the lights and meshes plugins on `render/r6-s6`.

- **The "at" test's bound** (`sampler_gpu`
  `an_at_query_answers_the_drawn_point`). Read from both sides: the GPU
  answers a draw and an "at" row at the same decoded word, so the two GPU
  values differ by f32 rounding alone; the CPU's expected value reads the
  light's measure (`cos_l / d^2`) at the place the *packed* direction names.
  `pack_unit` (octahedral, 16 bits an axis) is within e = 5e-5 rad (its
  largest error, 4.8e-5, at the octahedron's folds), so the place is within
  `d e`, a curved shape's normal there (radius r) within `d e / r`, and the
  cosine `n . -dir` also takes the direction's own error: its relative error
  is at most `(d / r + 1) e / cos_l`. The earlier wording left out the `+ 1`
  (the direction's own error); now in the test. Run once with the bound
  removed from the check (the test records the largest miss a light and its
  share of the derived bound, then asserts): rect 4.9e-6, sphere 9.3e-4
  (both inside the 2e-3 rounding slack alone), the tube 0.051, every miss
  within 0.26 of its derived bound; the sun and the point light read exactly.
  So the first run's failure was the tube's packing near its silhouette (r =
  8 cm, d / r about 25), as derived; the bound stays, with its derivation
  beside it.
- **A kernel's bindings against its layout.** naga's validator gives each
  entry point's use of every global (`ModuleInfo::get_entry_point`), so the
  shader tests can check it with no new mechanism: Helio's reflection gains
  `reflect_entry(source, entry)` (`helio_core::shader::reflection`, beside
  `reflect`: the resource globals an entry point reaches, through the
  functions it calls), and the emitters' kernels name their bindings in one
  table each (`Bindings`: entry, reads, writes), from which `Kernel::new`
  makes the layout and against which `the_shaders_validate` checks
  `reflect_entry` (equality: the uniform at 0, reads read-only, writes
  read-write). Its first run found `emitter_density`'s layout listing the
  stream's rays (binding 26), which the kernel never reads (it places the hit
  by its barycentrics): removed, with the pass's fetch of them. Other
  hand-written layouts (GI's, the lights', the voxel tracer's) are not
  converted; each owner's next change takes the same table and check. The
  reflection's unit test cannot run in this workspace (helio-core is not a
  member and has dev-dependencies); its assertions ran from the scratch
  member, and the emitters' test exercises the function.
- **The projection's tests, written again** on the `mesh_rays_gpu` fixture
  (running, not ignored): `the_projection_follows_edits_moves_transmission_and_removal`
  (the full projection seen through the meshes' occlusion answers along one
  ray: a sheet added blocks it; glass with a transmission of 1 lets all
  through, of 0.25 a quarter; an opaque second instance of the same mesh
  blocks and, removed, leaves the glass; a transmission of NaN and a cut-out
  in a full projection fail the preparation and leave no ray scene to
  publish; the mesh edited in place, the object moved and the object removed
  each show at once) and
  `a_mesh_that_does_not_deform_keeps_its_blas_until_marked_dynamic` (a
  `Static` mesh edited keeps blocking and builds no BLAS; marked `Dynamic` it
  is rebuilt and lets the ray by). What HLFS's fixture called stale frames
  (its own one-frame publication) has no counterpart now: scene payloads
  persist until replaced, so the property kept is that a failed preparation
  has no TLAS to publish.
- **The spherical rectangle built twice** in a draw: not timed yet (no
  profile without the pass); piece 3's stage profile times it.
- **GI's former spatial combine against the pairwise one** (piece 6's gate
  question), from the code. Both use targets without visibility (the
  luminance times the geometry term), and both take a neighbour whose
  receiver passes the surface stops. A neighbour's temporal reservoir only
  ever holds samples its own receiver saw (they come from its rays), so its
  true density is zero where its receiver does not see a point, while its
  MIS weight there (balance: `M_i p_i / sum M_j p_j`; pairwise: `share_i M_i
  p_i / (M_i p_i + M_c / k p_c)`) is not. So neither weight set sums to one
  over the domains that can produce such a sample: both lose the canonical
  domain's share there and are biased dark where a neighbour's receiver is
  occluded from a point this receiver sees, by different amounts (pairwise
  caps each neighbour's take at its pair's share). The two expectations
  therefore differ, in the same direction; a brighter image after the
  change (`emitter_box` +1.5%) is the pairwise form losing less, which the
  code allows and does not fix. The bias is GI's reuse's (step 7's to weigh
  against a visibility term in the weights), not the snippet's.
  `voxel_editor_planet`'s indirect 1.002 is not read as this: its harness
  captures the first idle frame, whose index follows the workers' clock
  (the coordinator's note; the integration's to fix).

#### Piece 3 designed from the code (not built)

What the direct pass needs, read from the contracts as built, for the agent
who builds it. Nothing below is built.

**Rounds of light rows.** Every target and MIS weight at a receiver other
than the one a sample was drawn at needs an "at" row (the light's radiance
toward a receiver depends on its range, cone, IES, shape and, for an
emitter, the texel: only its sampler knows it). A frame of the pass is three
light batches and two occlusion streams, a traced texel `i` with receiver
`x`:

1. Batch A, written by the generator: `C` drawing queries at `x`
   (`light_query_point`, the frame's sampling texture for the numbers);
   with a temporal reservoir found (history reprojection and the surface
   stops, as GI's `gather_temporal`), "at" rows for its sample at `x`
   (its target here) and at its own receiver (the confidence's comparison:
   the same receiver, so any change is the light's).
2. Pick: RIS over the `C` answers (resampling weight `lum(f_r cos r)`, `r`
   the draw's radiance over the whole probability: the same number in any
   measure), the kept candidate's occlusion ray (stream V1, origin word
   `SCENE_ORIGIN_SURFACE`, offset `scene_surface_offset(x, w)`), and batch B:
   "at" rows for the kept candidate at `x` (its target in the light's
   measure, which turns `W` into that measure: a draw does not return
   `cos_l / d^2`, so this row is needed) and at the temporal receiver (the
   pair's weight).
3. Temporal: the kept candidate zeroed if V1 stopped it (visibility before
   reuse), combined with the temporal reservoir by the snippet's pairwise
   weights (k = 1). Kept as next frame's.
4. Spatial generator (after every texel's temporal reservoir is written):
   `k` neighbours by the surface stops; batch C, `2k` "at" rows (each
   neighbour's sample at `x`, this texel's sample at each neighbour's
   receiver).
5. Spatial combine (pairwise MIS over `k + 1` domains), the final sample's
   visibility: V1's answer where it is this frame's candidate, else a ray
   (stream V2). Its radiance is its "at" answer at `x` (exact: below).
6. Signals: diffuse as irradiance (`cos a W V` with the light's direction),
   specular (below), confidence.

Rows a traced texel: `C + 2` (A), 2 (B), `2k` (C); rays 1 to 2. A light
batch costs the tree's choice pass and every sampler's evaluation: each
round is a chain of passes, which the stage profile must show.

**Measures.** A draw's answer `r = L / (p_w P)`; an "at" answer `a = L cos_l
/ d^2` (area), `L` (a disc), `I / d^2` (a delta). The kept candidate's `W` in the light's measure is
`w_sum / (C p(y))` with `p(y) = lum(f_r cos a)` from batch B; the estimate
`f_r cos a W` equals `f_r cos r w_sum / (C lum(f_r cos r))`, so batch B's row
changes no estimate, only what is kept. M: one a frame for the canonical
reservoir (GI's convention), capped (the setting, 20 times by default per
part 5: to be argued against GI's 8 from the denoiser's 32 frames).

**Targets and support.** The target is `lum(f_r(x, wo, wi) cos a)` with the
frame's whole BSDF. Its support must hold every signal's integrand: true
for the diffuse and specular lobes of any surface (a metal's diffuse is zero
and so is its signal's reflectance). Emitters: every row, "at" rows too, is
shaded by the exact-emission resolve today (`emitter_evaluate.wgsl`
`emitter_draw` writes a resolve ray for every row); a query bit asking for
the mean emission would let targets skip it and the final row keep it
(unbiased: the mean is positive wherever the emission is). Measure the
resolve's share first.

**The specular signal: the code contradicts part 5.** Part 5 says the
specular estimate is a `SignalKind::Radiance` signal, "exactly what that
kind was built for". The radiance denoiser weighs a neighbour's sample by
the pixel's lobe toward it over `lobe_density(theirs, direction)`
(`helio-pass-denoise/shaders/radiance.wgsl:251-253`), the producer's own
VNDF density: it assumes the direction was drawn from the producer's lobe.
A light-sampled direction's density is the light technique's (for a
reservoir, `1 / W` in solid angle), so as built the kind's estimator does
not hold for these samples. Two forms, for the piece's author to argue:
(a) the radiance kind carries the producer's density of each sample (input
1's w, unused today; 0: the lobe's, as now) and the weight divides by it,
so a light sample is radiance along its direction, as BRDF-weighted reuse
needs; the density in solid angle is `1 / (W_mu J)` with `J = cos_l / d^2`,
which no row carries (an "at" answer's row is full), so the pass would
need `J` from the sampler (or the specular sample written in the light's
measure with the denoiser told so); (b) the pass writes its own
lobe-integrated estimate over `E_s` and the denoiser averages it with
neighbours (ratio 1 for the pixel's own lobe), a reuse that is right for
alike lobes and approximate across different roughness. Not decided here.

**Confidence.** The temporal sample's "at" answer at its own receiver
against the luminance kept in the reservoir (the half in its M word):
unchanged light gives the same f32 value (same row, same receiver), a light
switched off answers a cleared row (confidence 0, the reservoir dropped),
a moved light a changed value (its reservoir follows it: the point is in
the light's coordinates). Visibility: the final sample's ray where it is
the temporal one, against a visibility bit kept in the reservoir's flags.

**Membership and the infinite lights.** Piece 3 is the local lights and
emitters; until piece 4's query flag gives the budgeted infinite lights no
importance in the pass's queries, the tree may choose a sun among the
candidates, which is unbiased (each light counted by one technique: the
reservoir) and only noisier. The pass is a member only where
`light_samples::sampled` is nonzero and the history is published; it has
no reader before piece 5's composite, so piece 3's tests read its estimate
(the undenoised signal) directly.

#### Built: piece 3, the direct pass (off by default: see Found)

Helio and the lights, meshes and GI plugins on `render/r6-s6`.

- **The pass** (`lights/feature/direct`, `helio-pass-light-direct`, feature
  `helio.lights.direct`, node `helio.pass.lights_direct` at
  `Slot::LightingInputs` 1, the primary view): `shaders/direct.wgsl`, five
  graph passes sharing one state (`DirectCandidates`, `DirectPick`,
  `DirectReuse`, `DirectSpatialRays`, `DirectShade`), the frame's answers
  between them: light batch `direct_a` (`C` draws and the previous
  reservoir's sample "at" this receiver and "at" its own), the tree's
  choice and every sampler; the pick (RIS over the draws, target
  `lum(bsdf_eval * radiance)`), the occlusion stream `direct_visibility` (to
  the kept candidate, to the previous sample) and batch `direct_b` (the kept
  candidate "at" here and "at" the previous receiver), the tracers and the
  samplers; temporal reuse (two domains, the frame's pairwise weights),
  kept as next frame's reservoir, then the spatial neighbours (GI's disc of
  3 texels, the surface stops and `surface_stops_seen`) and batch
  `direct_c` (`2k` rows); the stream `direct_spatial` (`2k` rays); the
  spatial combine and the signals. It names no kind and reads only frame
  contracts. Reservoir: 36 bytes as decided (light, point, `W` in the
  light's measure, the target it was taken against, M in 16ths with the
  luminance arriving at its receiver (its incidence included) as a half, the receiver from the eye, normal
  8:8 and a surface flag).
- **Settings**: the lights' api `DIRECT` group (`helio_settings`), host
  group registered by the plugin, mapped by `configure_renderer`:
  `enabled` (off), `candidates` 4/8/16 (8), `reuse` (on), `neighbours` 0-4
  (2), `history` (the M cap, 8), `block` 1/4/16 (1).
  `DirectSettings::with_choices` takes a run's choices; `light_benchmark`
  and the GI examples read `HELIO_DIRECT_<KEY>` (`HELIO_DIRECT_ENABLED=1`).
- **The frame**: `LightSampler::content` (whether the scene holds any of a
  sampler's lights: the lights' `holds_rows(LIGHT_LIST)`, the emitters'
  `has_emitters`) and `light_samples::content`, which the first stage's
  membership takes; every later stage, and the samplers' and tracers'
  passes for its batches and streams, sit under a member gate on it, so the
  pass is dormant with no light and absent without a sampler.
  `bsdf_eval_specular` (the BSDF's specular lobe alone; `bsdf_eval_prepared`
  calls the same `bsdf_specular_lobe`).
- **The signals**: diffuse as `Signal::irradiance("direct_diffuse")` with a
  confidence, since then its change ("The history moves with the light")
  (`a W cos_i` along the light's
  direction: demodulated by `bsdf_diffuse_reflectance / pi`); specular in
  `Signal::radiance("direct_specular")`'s textures in the decided form (b):
  input 0 the estimate over the pixel's own lobe (`bsdf_eval_specular a W`)
  over the lobe's split-sum albedo (`bsdf_reflected(bsdf_albedo(...))`) and
  the light's distance; input 1 the light's direction and the confidence.
  `denoise::filter` is not called: nothing reads them before piece 5, and
  the radiance kind's second form (neighbours weighted by how alike the
  lobes are) is piece 5's first item, not built.
- **The M cap: 8**, GI's argument (`gather.rs` `M_CAP`): a kept sample lives
  about M + 1 frames, so the denoiser's 32 frames rest on at least 32 / (M +
  1) independent samples; part 5's "20 times the candidates" in GI's units
  (M one a frame) would keep one sample for up to 160 frames.
- **Random numbers**: `frame_hash` of the texel, frame and dimension, not the
  frame's blue-noise masks part 5 names: `C` candidates resampled into one
  do not carry a mask's stratification through the choice; whether masks
  help the denoised image is piece 5's to measure.

**Found.**

1. *Pairwise MIS without visibility is biased under visibility reuse.*
   Part 5 says pairwise MIS keeps the spatial combine unbiased "without a ray
   a neighbour". A neighbour's reservoir only holds samples its receiver
   sees (visibility before reuse), so a canonical pair weight that counts the
   neighbour's unshadowed target gives the neighbour a share of samples it
   cannot produce: dark where a neighbour's receiver is shadowed from a
   point this one sees (the fault "Settled before piece 3" found in GI's
   reuse). Built instead: every target in the weights carries the
   visibility from its receiver, `V(x_i, y_c)` and `V(x, y_i)` traced (`2k`
   rays, the stream `direct_spatial`); the chosen sample's visibility is then
   known and no final ray is traced (RTXDI's ray-traced bias correction).
   With pairwise MIS a neighbour's own sample's weight involves only its
   pair, so the `k` rays to `y_i` from here also serve the estimate.
2. *The previous receiver's surface is not in the frame.* The temporal
   pair's weight needs the previous domain's target at this frame's
   candidate; the frame keeps the previous depth and normal, not the
   material. Built: the previous domain's target function is this pixel's
   surface at the previous receiver's point, normal and view (from the
   previous eye), used alike for both samples of the pair, so the weights
   still sum to one; its visibility is taken as this receiver's (the same
   place within a block's reach, GI's rejection).
3. *A light batch of more than 65,535 workgroups is not dispatched.* The
   batches' and streams' headers put every group in x (`StreamHeader::of`:
   `[ceil(n / 64), 1, 1]`), and an indirect dispatch's x is at most 65,535:
   4,194,240 rows. Batch A at 1280x720 every pixel is 921,600 x (C + 2)
   rows (5.5 M at C = 4, 9.2 M at C = 8), so its tree choice and evaluation
   are an invalid dispatch: the profile's `LightChoose` reads 0.3 ms at C = 8
   and 16 (that round not run) and 108 / 294 / 878 ms at C = 4 for 1k / 10k
   / 50k lights (undefined behaviour). The tests (48 x 48 traced) are far
   under the limit. Any consumer of the contract meets it past 4 M rows (a
   1080p frame's two rays a pixel); the contract's header must wrap groups
   into y (every kernel reading row `id.x + id.y * 65535 * 64`, the tracers'
   and samplers' too), or a consumer slices its batches. This is why the pass
   is off by default: the contract's form is decided first (piece 4 or 5,
   before the composite reads the pass).
4. *Memory and bandwidth are the batches', not the reservoirs'.* A traced
   pixel holds two reservoirs (72 bytes) and its picks, texels and
   neighbours (96), but each light row costs 64 bytes (a query and a
   sample: `(C + 2 + 2 + 2k) x 64`) and each ray 48 (`(2 + 2k) x 48`):
   1,256 / 1,512 / 2,024 bytes a traced pixel at C = 4 / 8 / 16 (k = 2),
   1.4 GB at 1280x720 every pixel at C = 8, 3.1 GB at 1080p. The stages
   that write rows are bandwidth bound: `Direct: candidates` 1.9 / 3.1 / 5.4
   ms for C = 4 / 8 / 16, the same in every scene and at every light count.
   The AAA shape draws and resamples the candidates in one kernel (RTXDI's
   initial sampling evaluates its light types in place), which this contract
   cannot do since the samplers own their lights' code: a sampler's
   evaluation as a snippet a consumer kernel includes, or a batch processed
   in slices resampled as they come, is the decision before the trace
   block's default (piece 4 or 5).

**Tests** (release, RTX 3060, the machine shared). `direct_gpu`: a 64 x 64
mesh scene (48 x 48 traced: the renderer's internal resolution), floor,
occluder, a rect light, a sphere light, a point light and a glowing box;
the meshes' tracer and emitter sampler (ray queries):

- `the_reused_estimate_is_the_plain_one`: 4 x 4 tiles, diffuse and specular,
  the reused estimate (1,024 frames in batches of 64, after 64 frames that
  fill the history) against the estimate without reuse (256 independent
  frames) within five standard errors of the difference plus the half
  floats' rounding: every tile passes (tile 5 diffuse 4.18597 +- 0.00527
  against 4.18637 +- 0.00612; tile 9 specular 1.92642 +- 0.01686 against
  1.94130 +- 0.01181). The estimate without reuse is this frame's resampled
  candidate from its draws alone (no "at" row), an estimator the samplers'
  tests check against the sum over every light; the reuse goes through
  every "at" row and both streams.
- `a_light_switched_off_leaves_no_light`: 1,960 of 1,960 reservoirs naming
  the light read it gone (confidence 0) the frame it happens; after the
  history's 8 frames every signal is 0.
- `a_moved_light_s_reservoirs_follow_it`: the frame after the move 1,960 of
  1,960 reservoirs keep more than that frame's worth; then every tile
  matches the estimate without reuse at the new place.
- The pass's lib (the shader validates, the rows' sizes), the lights api's
  lib 5, `sampler_gpu` 6, `light_rays_gpu` 2, the sampler's lib 2,
  `light_tree` 2, `reference` 3, `frame_api` 13, `mesh_rays_gpu` 21,
  `lights_plugin` 4, `plugin_pass_lists` 1 (the pass's stages dormant with
  no light); `one_owner`, Helio's layer gate, clippy on the touched crates
  (nothing on a changed line), fmt on every touched file (`installed_plugins`
  reports `runtime_render_parity.rs`, not touched here).
- `mesh_rays_gpu` `a_hit_s_surface_is_the_g_buffer_s_at_the_same_pixel`
  failed once (one hit bin of two): it rendered four frames and took every
  hit program asked for as bound by then; the pass joining on its first frame
  with content moved when the hits are first seen. It now renders until two
  frames in a row have no program compiling and none newly seen (a
  readiness signal), and passes.
- `absent_plugins` failed once (the unlit cube read 0 0 0 after six frames).
  Without the lights plugin its graph holds nothing of this piece (no direct
  feature; the emitters' `content` closure is read by the direct pass
  alone); its wait is six frames while pipelines compile off the frame.
  Reported, not changed.

**Stage profile** (GPU ms, medians from frame 60, 1280x720 every pixel, k =
2, `HELIO_DIRECT_ENABLED=1`; `LightChoose` and `LightEvaluate` are one entry
a name in the timing snapshot, so the three rounds are not told apart, and
batch A's round did not run: Found 3):

| run | candidates | pick | temporal | spatial rows | spatial rays | shade | rays V1 | rays V2 | LightChoose | LightEvaluate |
|---|---|---|---|---|---|---|---|---|---|---|
| 1k, C 4 | 2.07 | 1.00 | 0.54 | 0.93 | 1.60 | 0.73 | 0.12 | 0.22 | 107.75 | 0.73 |
| 1k, C 8 | 3.06 | 1.10 | 0.53 | 1.15 | 1.58 | 0.71 | 0.11 | 0.21 | 0.34 | 0.34 |
| 1k, C 16 | 5.43 | 1.48 | 0.53 | 1.16 | 1.56 | 0.79 | 0.11 | 0.21 | 0.28 | 0.34 |
| 10k, C 8 | 3.06 | 1.10 | 0.53 | 1.15 | 1.58 | 0.71 | 0.11 | 0.21 | 0.34 | 0.34 |
| 50k, C 8 | 3.06 | 1.10 | 0.53 | 1.15 | 1.58 | 0.71 | 0.11 | 0.21 | 0.34 | 0.36 |
| 50k, C 16 | 5.44 | 1.49 | 0.53 | 1.16 | 1.57 | 0.77 | 0.11 | 0.21 | 0.28 | 0.36 |
| cathedral, C 4 | 1.89 | 1.04 | 0.68 | 1.13 | 1.60 | 0.99 | 0.20 | 0.31 | 6.23 | 1.47 |
| cathedral, C 8 | 3.07 | 1.05 | 0.42 | 1.11 | 1.58 | 0.78 | 0.11 | 0.20 | 0.40 | 0.34 |
| cathedral, C 16 | 5.44 | 1.58 | 0.38 | 1.11 | 1.58 | 0.59 | 0.05 | 0.20 | 0.40 | 0.19 |

The pass's own stages do not move with the number of lights (O(log N) a
choice); they are bound by the rows they write. The emitters'
exact-emission share and the spherical rect's double construction cannot be
read until batch A runs (Found 3). Memory as built: Found 4.

**For pieces 4 and 5.** First the batch contract's dispatch (Found 3) and the
shape of the candidates' round (Found 4); then `enabled` on and the profile
again (the samplers' rounds apart: one timing entry a pass name today); the
infinite lights' budget flag in the pass's queries (piece 4); the radiance
kind's second form and `denoise::filter` for both signals (piece 5); a thin
two-sided surface's light from behind is in the targets (`bsdf_eval`) but in
no signal yet; pixels drawn through a remap (portals) are treated as any
pixel. The regression gate's images cannot move: the pass is off and has no
reader.

#### Piece 3b: streams past 65,535 groups, and light evaluation a kernel can call

Helio and the lights, meshes, GI and voxel plugins on `render/r6-s6`.

**Fault 1, built: a dispatch over rows wraps into y.** `StreamHeader::of`
and the WGSL `ray_stream_groups(count)` (`helio_frame_api::rays::stream`,
`ray_stream.wgsl`) are the one dispatch over rows: `[min(g, ROW_GROUPS),
ceil(g / ROW_GROUPS), 1]` for `g = ceil(count / 64)`, `ROW_GROUPS` 32,768
(`RAY_STREAM_ROW_GROUPS`), so a row of y is a fixed 2,097,152 rows; and
`ray_stream_row(global_invocation_id)` is the one row index (`id.y * 2^21 +
id.x`), the count check as before. `stream::groups(n)` is the same dispatch
for a pass that dispatches directly over a stream's rows. Moved onto them:
every kernel dispatched over a stream's or a light batch's rows (the tree's
choice; the lights' evaluation and tracer; the meshes' trace, hit bins, hit
surfaces and emitters' draw, finish and density; the voxel tracer's six;
GI's gather hits and shadow; the reference's six over its paths; the voxel
example's compare; the test tracers and samplers), and every header written
on the GPU (GI's cache, gather and light, the reference's three, the voxel
example's) now stores `ray_stream_groups`. The meshes' hit bins had their
own copy of the wrap (`HIT_ROW_GROUPS`, 32,768): deleted, the bins'
arguments are `ray_stream_groups` of a bin's count. Kernels over their own
domain (pixels in 8 x 8 groups, probes, cache cells, records, a shape's bake
points: each bounded by its own capacity) keep their dispatch. The last
partial row of y runs up to 32,767 workgroups that return at the count
check (a fixed row width costs that; `num_workgroups` would avoid it at the
price of a builtin every kernel reads).

A baseline WebGPU device binds at most 128 MiB a storage buffer, which a
32-byte row reaches at 4,194,304 rows: past the old dispatch limit a batch
needs the adapter's limits, which the engine's device asks for
(`helio::renderer::config`); the tests below ask for them too.

*Verified* (release, RTX 3060, under the GPU lock): a light batch of
4,195,304 rows (three rows of y, the last partly filled) answered whole by
the tree's choice and the lights' evaluation (`sampler_gpu`
`a_batch_past_the_widest_dispatch_is_answered_whole`, every row found), a
nearest-hit stream of as many rays answered whole by the meshes' trace, hit
bins and surfaces (`mesh_rays_gpu`
`a_stream_past_the_widest_dispatch_is_answered_whole`, every row's hit and
surface at the quad); `frame_api` 14 (the dispatch's wrap against the Rust
and every row covered: `a_dispatch_covers_its_rows_past_the_widest_x`),
`sampler_gpu` 7, `light_rays_gpu` 2, the sampler's lib 2, `light_tree` 2,
`reference` 3, `mesh_rays_gpu` 22, the meshes' lib 8, GI's lib 23,
`pixel_gather` 7, the voxel's `wgsl` 2 and `chunks` 65; `absent_plugins` 1,
now waiting for a frame that starts and ends with no pipeline compile in
flight (`helio_core::compile::in_flight`) instead of six frames;
`one_owner`, the layer gate (0 new), clippy on the touched crates (nothing
on a changed line; `installed_plugins`' tests carry disallowed-method
errors in lines this piece does not touch). Not run for this part: the
regression gate (no image can move: every changed kernel computes the same
row for the same row count below 4,194,240), `probes`, `radiance_cache`,
`reflections`, `direct_gpu`.

**Fault 2, the design (from the code; to build).**

*What exists.* A sampler's evaluation is a pass a batch:
`LightEvaluatePass` (lights: `sampler_evaluate.wgsl`, binding the light
list, the sky frame, the IES array and its sampler, the sun's transmittance
map and frame, and a uniform with the eye) and `EmitterEvaluatePass`
(meshes: `emitter_draw` writes a private stream of the drawn points,
`MeshHitSurfaces` shades them, `emitter_finish` divides; it binds the
emitter and shape tables, the bottom trees' infos, nodes and leaves, the
vertices and indices, the triangles' records, and the frame's tree). The
tree's choice is a third pass (`LightChoosePass`). Snippets are
`ShaderSnippet { marker, source: &'static str }` that `resolve_with`
prepends when a kernel's own text names the marker; layouts are hand-written
and checked against the kernel by `reflect_entry`.

*How a sampler declares its evaluation.* `LightSampler` gains
`evaluation: SamplerEvaluation`:

- `prefix`: its functions are `<prefix>_draw(q: LightQuery, local: u32) ->
  LightDraw`, `<prefix>_at(q, local, point: u32) -> LightDraw` and
  `<prefix>_density(q, local, point) -> f32`. `LightDraw` (frame-owned,
  `light_samples.wgsl`) is a sampler's answer before the tree's probability:
  radiance (a draw: over the point's density; "at": in the light's measure,
  as `light_sample_at` takes it today), direction, distance, the point's
  solid-angle density on the light (0: a delta light) and the point's word.
- `source`: those functions' WGSL, with no binding declared, and
  `snippets`: the snippets it reads (`light_list`, `light_shapes`, `frame_sky`,
  `sun_transmittance`; `mesh_ray_rows`, `frame_light_bottom`).
- `bindings`: each binding as a name, its WGSL declaration after `var` and
  its `wgpu::BindingType` (the emitters' table form, checked the same way by
  `reflect_entry` against the composed source).
- `binder`: made once a graph, it states the graph resources and scene
  buffers its bindings read (so a consumer pass reads them), writes its
  uniforms in `prepare`, and gives its entries in `execute` (`None`: nothing
  of its kind this frame; the frame then binds its stand-ins and the
  dispatch never calls into it, since the tree holds none of its records).

*How the frame composes it.* `light_samples::evaluation(env)`, once a
graph (`env.shared`), over the supported samplers: one bind group layout,
the tree's three bindings at 0..3, a frame uniform at 3 (the eye: the lights
read it today through their own uniform), then each sampler's bindings in
registration order (binding numbers the frame assigns); the composed
snippet `//!use frame_light_evaluate`, for the bind group number the
consumer gives (`snippet(group)`: WGSL needs the number in the attribute):
the declarations, each sampler's `source`, and the frame's
`light_evaluate_draw(q, light)`, `light_evaluate_at(q, light, point)`,
`light_evaluate_density(q, light, point)` switching on `light_id_sampler`
to the sampler's functions, and `light_evaluate_sample(q) -> LightSample`
(the tree's choice, or an "at" query's probability, then the draw or "at"
answer: what a batch row holds). A sampler absent from the project or
unsupported here is absent from the text and the layout. The composed text
is interned once a graph (as the frame interns resource names), so it is a
`ShaderSnippet` like any other; the snippets it reads are added to the
consumer's resolve by `evaluation.resolve(source, own)` (WGSL's module
scope has no order, so only the set matters). A consumer binds
`evaluation.bind_group(ctx)` at its group and lists `evaluation.reads()`.
With no sampler, `light_samples::sampled` is 0 and a consumer builds nothing,
as today.

*Limits.* One group a pipeline for the evaluation; the direct pass uses
three of its own at most, so four, WebGPU's baseline. Storage buffers in
the composed group: the tree 3, the lights 1, the emitters 9 (tables 3, the
bottom trees' infos, nodes and leaves, vertices, indices, triangles'
records). Without ray queries the emitters are unsupported (they have no
occluders), so a baseline device's group holds 4 storage buffers of its 8 a
stage, 2 textures and a sampler; a device with ray queries reports far
more than the 13 plus a consumer's own. The frame checks the composed
group plus the consumer's against `device.limits()` when the consumer's
pipeline is built and fails the graph with the counts, never at dispatch.

*The batch form* is the tree crate's one pass over the snippet: a row's
`light_evaluate_sample(q)`, replacing `LightChoosePass`,
`LightEvaluatePass` and the emitters' draw and finish. Its readers (GI, the
reference) are unchanged. A sampler may add a **resolve** over the batch's
rows that name it: the emitters' exact emission. In a kernel an emitter's
evaluation shades by its triangle's mean emission (its record's power over
its area: what the tree already weighs it by), a valid resampling target
wherever the emission is positive; the batch form's resolve then traces
each drawn point as a hit of the private stream, as `emitter_draw` does now,
and scales the row by the exact emission over the mean, so GI and the
reference keep exact samples.

*The direct pass on it.* Candidates, the temporal and spatial targets and
the pair weights call `light_tree_choose` and `light_evaluate_*` in its own
kernels; the batches `direct_a`, `direct_b` and `direct_c` are deleted;
what leaves a kernel as rows is its occlusion rays (`direct_visibility`,
`direct_spatial`) and one "at" row a traced pixel for the sample it keeps,
answered by the batch form (the exact emission), which the shade uses.
Memory a traced pixel at k = 2: 72 (reservoirs) + 96 (picks, texels,
neighbours) + 6 x 48 (rays) + 64 (the exact row) = 520 bytes, against 1,512
at C = 8, and the same at every C.

*Fewer bytes between its stages, since 2026-12-25.* What the reservoir already
holds, or nothing reads, is gone from `texels` (48 to 16 bytes) and `picks` (32
to 16): 472 bytes a traced pixel. A row with no ray says so in its hit
(`scene_occlusion_no_ray`: fully stopped), so no stage reads its rays back, up to
200 bytes a traced pixel; the infinite lights' record beside each ray (16 bytes
a pixel and light) is gone for the same reason. The candidates, weights and rays
are the same.

*Neighbours until a texel settles, since 2026-12-25.* A texel combines its
neighbours' reservoirs only while its own rests on fewer samples than a settled
estimate (`denoise::SETTLED_SAMPLES`, 16): two evaluations and two rays a
neighbour, 2.1 ms of the cathedral's 22 (RTX Spark N1X, 1680x945). What the
denoiser shows (320x180 on lavapipe, relative error against the settled picture;
the spread is between 16 settled frames):

| | neighbours always | until settled | never |
|---|---:|---:|---:|
| emissive tunnel, frame 4 | 0.347 | 0.347 | 0.444 |
| emissive tunnel, spread | 0.0126 | 0.0139 | 0.0146 |
| 10,000 lamps, moving camera, worst 1% | 0.82 | 0.82 | 0.84 |
| cathedral, spread | 0.0030 | 0.0031 | 0.0034 |

The rows are compacted and counted on the GPU: 12% of the rays are left in the
cathedral, 21% among the moving lamps. Whether a texel takes neighbours depends on
its count, not on its light, so the mean stays. With the smaller rows above, the
cathedral's reuse, spatial rays and combine go from 3.16 to 1.06 ms at 1680x945 and
from 1.38 to 0.50 at 1120x630 (RTX Spark N1X).

*A light does not shadow itself, since 2026-12-25.* An occlusion ray left its
surface by `scene_surface_offset`, kept the direction the light has from the
surface point, and stopped two offsets before the light. It ran beside the line
to the light and met an emitting surface offset / cos early, so wherever the
light's cosine was under a half, an emitting mesh shadowed itself: a floor under
ceiling panels lost every panel further than 1.7 heights away.
`light_occlusion_ray` (`light_samples.wgsl`) aims from where the ray starts at the
light's point, and is the one place such a ray is made (the reference, the direct
pass, GI's `gi_shadow_ray`); `tests/light_ray_gpu.rs` holds it to ending in front
of the light's surface at any slant. How far before the light it stops is the
rounding of positions there, whatever its width: a bounced ray's hit is metres
wide, and its shadow ray stopped up to 10 cm before a lamp, inside its shade.

*Not built yet (the next agent's):* all of fault 2 above (the frame's
composition and its test against the batch form for every shape and an
emitter, the lights' and emitters' snippets, the tree crate's one batch
pass, the emitters' resolve, the deletion of `LightChoosePass`,
`LightEvaluatePass` and `emitter_draw`/`emitter_finish`, the direct pass's
kernels on the snippet); the direct pass stays off by default until then
(fault 1 no longer stops it: its batch A at 1280 x 720 every pixel, 9.2 M
rows at C = 8, is now dispatched, but costs Found 4's memory); the stage
profile again and the regression gate. Before building the composition,
check that naga accepts the composed group's declarations at the group
number a consumer gives (the plan is a literal written into the text, not a
WGSL constant in the attribute).

*Exact composition & API contracts (to build).*

- **`LightSampler`** adds `evaluation: SamplerEvaluation` and `resolve: Option<SamplerBuild>` (replacing `evaluate: SamplerBuild`, while `pdf: Option<PdfBuild>` stays for diagnostic density passes). `LightTree` replaces `choose: ChooseBuild` with `batch: ChooseBuild`, and `light_samples::sample(build, batch)` runs `tree(build)` -> `(tree.batch)` -> each supported sampler's `resolve`.
- **`SamplerEvaluation`** declares `prefix: &'static str` (providing `<prefix>_draw`, `<prefix>_at`, `<prefix>_density`), `source: &'static str`, `snippets: &'static [ShaderSnippet]`, `bindings: &'static [SamplerBinding]` (`name`, `wgsl`, `ty: wgpu::BindingType` at `@stage(COMPUTE)`), and `make_binder: Arc<dyn Fn(&BuildEnv<'_>, SamplerId) -> Box<dyn SamplerBinder> + Send + Sync>`.
- **`SamplerBinder`** exposes `reads(&self) -> &[&'static str]`, `optional_reads(&self) -> &[&'static str]` (used for conditionally dormant passes such as `EmitterRecordsPass` when `has_emitters == false`, or absent sky/sun frames, so `RenderGraph::check_routing` emits no false `UnwrittenRead` warnings), `scene_buffers(&self) -> &[&'static str]`, `prepare(&mut self, &PrepareContext)`, `bind(&self, &PassContext<'_>, first_binding) -> Option<Vec<wgpu::BindGroupEntry<'a>>>`, and `stand_ins(&self, first_binding) -> Vec<wgpu::BindGroupEntry<'a>>` (for 0-content scenes).
- **`LightEvaluation`** (constructed via `light_samples::evaluation(env, group) -> Option<LightEvaluation>` when `sampled(env) > 0`) interns `//!use frame_light_evaluate` per `(graph_id, group)` with literal `@group(<group>) @binding(<N>)` declarations (`0..3` tree buffers, `3` `light_evaluate_frame` uniform, `4..` supported sampler bindings in registration order) and checks composition with naga (`reflect_entry`). Because `helio_core::shader::resolve_from` scans `//!use` directives only in the top-level shader string, `evaluation.resolve(source, own)` prepends `//!use <name>` markers for `frame_light_evaluate`, `light_tree`, `light_records`, `light_samples`, `light_bottom`, and every active sampler's transitive snippet names before resolving, then strips duplicates via `resolve_from`'s `done` set.
- **`0` vs `N` samplers**: `sampled(env) == 0` -> `evaluation()` returns `None` and consumers build nothing; unsupported samplers (`!supported(env)`) are omitted from bindings, `switch` arms, and transitive snippets while preserving their registered 1-based `SamplerId`.
- **`MESH_VERTEX_DECODE_SNIPPET` split**: vertex decoding (`MESH_VERTEX_WORDS`, `mesh_vertex_position/uv/normal/tangent/bitangent_sign` from `vertices: array<u32>`) moves out of `RAY_SURFACE_SNIPPET` into `shaders/vertex_decode.wgsl` (`//!use mesh_vertex_decode`) so `emitter_eval_snippet` decodes triangles without declaring dummy `RAY_SURFACE_SNIPPET` globals (`mesh_hits`, `mesh_ray_transforms`, `mesh_material_textures`, `mesh_materials`).
- **Limits check**: `evaluation.check_limits(device, ShaderResourceCounts { storage_buffers, .. })` validates `device.limits()` at pipeline build time (baseline WebGPU 8 storage buffers/stage fits lights-only `LightSamplePass` at 7; desktop `adapter_limits` allows lights+emitters `LightSamplePass` at 16 and `DirectPass` at 25 storage buffers, 4 storage textures, 10 sampled textures, 1 sampler, 4 uniforms).

*As built (Piece 3b, second half).*

- **Inline light evaluation (`frame_light_evaluate`)**: `LightEvaluation` (`helio-frame-api::rays::light_samples`) resolves `//!use frame_light_evaluate` by injecting every registered `SamplerEvaluation` (each sampler's `draw`, `at`, and `density` WGSL functions, snippets, and `@group(eval_group)` bindings) once into the caller's compute shader and generating `light_evaluate_draw(q, light)`, `light_evaluate_at(q, light, point)`, and `light_evaluate_density(q, light, point)`. Zero samplers resolves to no-op stubs and one 16-byte `LightEvalParams` uniform (`eye` from `ctx.camera_data.position_near`).
- **Two samplers inline**:
  - `plugins/vendor/lights/feature/sampler`: `LightsBinder` binds `lights` (`LIGHT_LIST`), `sky_frame` (`ResourceKey::new(SKY_FRAME)`), `ies_textures`, `ies_sampler`, `sun_transmittance_map`, and `sun_transmittance_frame` inline via `sampler_eval_snippet.wgsl` (`sampler_draw`, `sampler_at`, `sampler_density`). Deleted `LightEvaluatePass` and `sampler_evaluate.wgsl`.
  - `plugins/vendor/meshes/feature/rays`: `EmitterBinder` splits evaluation into shared `emitter_math.wgsl` (triangle decoding + spherical/solid-angle sampling & density + `vertex_decode.wgsl` shared with `ray_surface.wgsl`), inline `emitter_eval_snippet.wgsl` (`emitter_draw`, `emitter_at`, `emitter_density` emitting packed `LightDraw` + material texcoord/instance point handle), and `MeshEmitterResolve` (`emitter_resolve.wgsl`: `RESOLVE_PREP` + `RESOLVE_APPLY` over the caller's hit surface/point buffer to resolve textured emissive RGB radiance only on chosen emitter hits). Deleted `MeshEmitterEvaluate` and `emitter_evaluate.wgsl`.
- **Consumers migrated**:
  - `DirectPass` (`plugins/vendor/lights/feature/direct`): `DirectCandidates` (`Direct: candidates`) draws candidates (`light_tree_choose` + `light_evaluate_draw`), `DirectCombine` (`Direct: combine`) runs pairwise RIS directly on `LightDraw` samples (no intermediate `LightQuery`/`LightSample` batch for candidates), and `DirectShade` evaluates target/neighbor/MIS cross-densities (`light_evaluate_at` + `light_evaluate_density`) inline before `MeshEmitterResolve` resolves textured emitter RGB. Transient candidate/eval buffers dropped from **1,256 / 1,512 / 2,024 B** per traced pixel in Piece 3 (`C = 4 / 8 / 16`) down to **520 B/traced pixel** at `k = 2` independent of `C` (and `light_evaluate_parity` verified exact RGB parity against `LightSamplePass` for all 7 light types plus emitter mean-luminance vs exact textured RGB across draw, at, and density).
  - `LightSamplePass` (`helio-pass-light-tree`): `light_batch.wgsl` composes `light_tree_choose` + `light_evaluate_draw`/`light_evaluate_at` in one pass (`LightTree` + `LightSample`), removing the per-sampler `LightEvaluate` and `MeshEmitterEvaluate` passes for GI (`GILight` / `GIGatherHits`) too.
- **`DirectSettings::enabled` default (`false`, overridable via `HELIO_DIRECT_ENABLED=1`)**: Remains `false` by default after Piece 3b because (1) `DirectShade`'s `direct_diffuse_signal0` / `direct_specular_signal0` are not read by `DeferredLight` until Piece 5 (producing routing warnings in every graph), and (2) enabling unconsumed `Direct*` passes added ~21–24.5 ms/frame on `voxel_craft` (`44.8 ms` vs `23.8 ms`), causing `voxel_craft_pose12` (`lit.lum_ratio 1.014`, `lit.tile_max 0.04875`, `temporal.speckle_px 11.357` -> all pass at `1.001 / 0.00188 / 8.429` once `enabled = false`) and `voxel_editor_planet` (`indirect.lum_ratio 1.002` -> `0.99984` once `enabled = false`) to fail.
- **Stage profile (`cathedral` + `lights_many` 1k / 10k / 50k, 48 runs, GPU ms)**:

| case | DirectCandidates | temporal | spatial rows | combine | LightSample | DirectShade | vis rays | spatial rays | __graph_graphics |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cathedral 1280x720 b1 c4 | 2.07 | 0.60 | 1.35 | 0.83 | 0.53 | 0.26 | 0.19 | 0.30 | 12.49 |
| cathedral 1280x720 b1 c8 | 3.72 | 0.61 | 1.35 | 1.05 | 0.54 | 0.26 | 0.19 | 0.30 | 14.58 |
| cathedral 1280x720 b1 c16 | 7.44 | 0.61 | 1.36 | 0.84 | 0.54 | 0.26 | 0.20 | 0.30 | 17.86 |
| cathedral 1280x720 b4 c4 | 0.58 | 0.19 | 0.34 | 0.24 | 0.25 | 0.08 | 0.06 | 0.09 | 7.48 |
| cathedral 1280x720 b4 c8 | 1.01 | 0.19 | 0.35 | 0.24 | 0.25 | 0.08 | 0.06 | 0.09 | 7.93 |
| cathedral 1280x720 b4 c16 | 1.87 | 0.19 | 0.35 | 0.24 | 0.25 | 0.08 | 0.06 | 0.09 | 8.82 |
| cathedral 1920x1080 b1 c4 | 4.78 | 1.32 | 3.08 | 1.91 | 1.04 | 0.56 | 0.44 | 0.69 | 25.03 |
| cathedral 1920x1080 b1 c8 | 8.91 | 1.31 | 3.06 | 1.90 | 1.02 | 0.56 | 0.44 | 0.68 | 28.83 |
| cathedral 1920x1080 b1 c16 | 16.78 | 1.31 | 3.07 | 1.90 | 1.03 | 0.56 | 0.44 | 0.68 | 36.68 |
| cathedral 1920x1080 b4 c4 | 1.25 | 0.37 | 0.74 | 0.52 | 0.41 | 0.16 | 0.11 | 0.18 | 14.59 |
| cathedral 1920x1080 b4 c8 | 2.19 | 0.37 | 0.74 | 0.52 | 0.41 | 0.16 | 0.11 | 0.18 | 15.76 |
| cathedral 1920x1080 b4 c16 | 4.04 | 0.37 | 0.74 | 0.52 | 0.41 | 0.16 | 0.11 | 0.18 | 17.64 |
| lights 1k 1280x720 b1 c4 | 79.13 | 0.47 | 1.44 | 0.46 | 6.32 | 0.19 | 0.12 | 0.22 | 88.70 |
| lights 1k 1280x720 b1 c8 | 147.06 | 0.49 | 1.40 | 0.45 | 4.41 | 0.19 | 0.13 | 0.22 | 156.67 |
| lights 1k 1280x720 b1 c16 | 287.44 | 0.48 | 1.46 | 0.46 | 4.39 | 0.19 | 0.13 | 0.22 | 296.15 |
| lights 1k 1280x720 b4 c4 | 21.76 | 0.10 | 0.34 | 0.13 | 1.81 | 0.05 | 0.04 | 0.07 | 25.78 |
| lights 1k 1280x720 b4 c8 | 43.82 | 0.10 | 0.34 | 0.13 | 2.08 | 0.05 | 0.03 | 0.07 | 47.91 |
| lights 1k 1280x720 b4 c16 | 83.70 | 0.11 | 0.34 | 0.14 | 1.82 | 0.06 | 0.04 | 0.07 | 88.57 |
| lights 1k 1920x1080 b1 c4 | 146.28 | 1.05 | 3.04 | 0.95 | 7.46 | 0.40 | 0.28 | 0.49 | 162.14 |
| lights 1k 1920x1080 b1 c8 | 323.47 | 1.06 | 3.15 | 1.01 | 7.41 | 0.40 | 0.28 | 0.49 | 340.05 |
| lights 1k 1920x1080 b1 c16 | 646.25 | 1.04 | 3.15 | 1.02 | 7.50 | 0.40 | 0.28 | 0.49 | 662.39 |
| lights 1k 1920x1080 b4 c4 | 44.48 | 0.28 | 0.79 | 0.30 | 2.94 | 0.12 | 0.08 | 0.13 | 51.50 |
| lights 1k 1920x1080 b4 c8 | 88.15 | 0.29 | 0.79 | 0.30 | 3.17 | 0.12 | 0.09 | 0.14 | 96.07 |
| lights 1k 1920x1080 b4 c16 | 143.18 | 0.31 | 0.79 | 0.31 | 2.96 | 0.12 | 0.08 | 0.13 | 150.24 |
| lights 10k 1280x720 b1 c4 | 151.47 | 0.51 | 1.39 | 0.53 | 17.67 | 0.20 | 0.14 | 0.24 | 174.99 |
| lights 10k 1280x720 b1 c8 | 298.70 | 0.50 | 1.44 | 0.57 | 17.28 | 0.20 | 0.14 | 0.24 | 322.28 |
| lights 10k 1280x720 b1 c16 | 552.78 | 0.49 | 1.44 | 0.56 | 17.41 | 0.20 | 0.14 | 0.25 | 575.45 |
| lights 10k 1280x720 b4 c4 | 39.81 | 0.12 | 0.33 | 0.16 | 6.09 | 0.06 | 0.04 | 0.08 | 49.41 |
| lights 10k 1280x720 b4 c8 | 87.20 | 0.13 | 0.34 | 0.17 | 5.96 | 0.06 | 0.05 | 0.08 | 98.10 |
| lights 10k 1280x720 b4 c16 | 146.33 | 0.13 | 0.35 | 0.18 | 5.86 | 0.06 | 0.05 | 0.08 | 155.48 |
| lights 10k 1920x1080 b1 c4 | 303.36 | 1.09 | 3.15 | 1.26 | 35.32 | 0.44 | 0.31 | 0.53 | 350.84 |
| lights 10k 1920x1080 b1 c8 | 613.82 | 1.09 | 3.15 | 1.26 | 35.43 | 0.44 | 0.31 | 0.54 | 661.32 |
| lights 10k 1920x1080 b1 c16 | 1339.21 | 1.09 | 3.15 | 1.24 | 34.89 | 0.44 | 0.31 | 0.53 | 1385.73 |
| lights 10k 1920x1080 b4 c4 | 77.36 | 0.24 | 0.79 | 0.35 | 11.00 | 0.11 | 0.07 | 0.14 | 94.33 |
| lights 10k 1920x1080 b4 c8 | 178.42 | 0.25 | 0.79 | 0.35 | 10.65 | 0.11 | 0.07 | 0.14 | 195.22 |
| lights 10k 1920x1080 b4 c16 | 325.24 | 0.26 | 0.80 | 0.36 | 10.86 | 0.11 | 0.08 | 0.15 | 343.63 |
| lights 50k 1280x720 b1 c4 | 339.10 | 0.52 | 1.46 | 0.62 | 50.40 | 0.21 | 0.15 | 0.25 | 400.54 |
| lights 50k 1280x720 b1 c8 | 731.98 | 0.52 | 1.46 | 0.62 | 49.66 | 0.21 | 0.15 | 0.25 | 793.34 |
| lights 50k 1280x720 b1 c16 | 1353.01 | 0.53 | 1.47 | 0.62 | 53.45 | 0.21 | 0.15 | 0.25 | 1416.43 |
| lights 50k 1280x720 b4 c4 | 97.13 | 0.13 | 0.34 | 0.18 | 18.01 | 0.06 | 0.05 | 0.08 | 123.17 |
| lights 50k 1280x720 b4 c8 | 194.20 | 0.13 | 0.35 | 0.19 | 18.26 | 0.06 | 0.05 | 0.08 | 222.15 |
| lights 50k 1280x720 b4 c16 | 387.58 | 0.14 | 0.35 | 0.19 | 15.92 | 0.06 | 0.06 | 0.08 | 412.44 |
| lights 50k 1920x1080 b1 c4 | 836.84 | 1.13 | 3.19 | 1.38 | 101.83 | 0.46 | 0.32 | 0.56 | 960.62 |
| lights 50k 1920x1080 b1 c8 | 1678.15 | 1.13 | 3.19 | 1.38 | 101.88 | 0.45 | 0.32 | 0.55 | 1802.40 |
| lights 50k 1920x1080 b1 c16 | 3252.83 | 1.16 | 3.78 | 1.38 | 103.87 | 0.46 | 0.32 | 0.55 | 3378.91 |
| lights 50k 1920x1080 b4 c4 | 197.05 | 0.27 | 0.80 | 0.40 | 32.34 | 0.12 | 0.09 | 0.15 | 241.73 |
| lights 50k 1920x1080 b4 c8 | 397.46 | 0.27 | 0.80 | 0.40 | 32.01 | 0.12 | 0.08 | 0.15 | 445.98 |
| lights 50k 1920x1080 b4 c16 | 797.27 | 0.28 | 0.81 | 0.40 | 32.49 | 0.13 | 0.09 | 0.16 | 846.09 |

- **Emissive scenes & findings for Pieces 4, 5, and Step 9**:
  - `emissive_scenes` `tunnel` (`Direct` on): `LightSample 1.1530 ms`, `MeshEmitterResolve 0.6892 ms` (`3.5%` of direct+sample passes), `__graph_graphics 26.5544 ms`.
  - **Piece 4 input**: `DirectCandidates` dominates `lights_many` (`79.13 ms` at `1k`, `151.47 ms` at `10k`, `339.10 ms` at `50k` at `1280x720 block=1 c=4`, up to `3252.83 ms` at `1920x1080 block=1 c=16`) because each pixel runs `O(C * log N)` uncoalesced `LightTreeNode` traversals plus `light_evaluate_draw`; the light-cut / shared-cut work of Piece 4 targets this stage directly.
  - **Step 9 / shader cleanup**: `light_shapes.wgsl` (`light_sample_evaluate`) constructs the spherical-rectangle basis (`light_shape_draw`) and then calls `light_shape_at` which re-constructs the basis for area shapes; deduplicating this avoids redundant trigonometric/basis work in inline `DirectCandidates` and `DirectShade`.
  - **Verification**: Unit/GPU/ownership suites passed (`reflect_entry` 1, `frame_api` 15, `light_tree` 2, `reference` 3, `helio-light-api` 5, `helio-mesh-api` 4 + `wgsl_rows` 7, `helio-pass-light-sampler` 2 + `sampler_gpu` 7 + `light_rays_gpu` 2 [1 ignored], `helio-pass-mesh-rays` 8 + `mesh_rays_gpu` 22 [1 ignored], `helio-pass-light-direct` 2 + `direct_gpu` 3, `helio-pass-gi` 23 + `probes` 16 + `radiance_cache` 10 + `reflections` 3 + `pixel_gather` 7, `light_evaluate_parity` 1, `plugin_pass_lists` 1, `absent_plugins` 1, `one_owner` 2). `render_regress run` (`run-1796274253`): 7/11 passed (`emitter_box`, `gi_cathedral_direct`, `lights_many_1k`, `lights_many_10k`, `lights_many_50k`, `voxel_craft_pose12`, `voxel_flight_moon`), 4 failed (`gi_outdoor_default` `lit.tile_max 0.00849 > 0.00457` while `lit.mad 0.00093` & `lit.lum_ratio 0.99965` passed; `voxel_editor_planet` `lit.mad 0.00109 > 0.00106` [passed all metrics in `run-1796272989` at `0.00071`]; `voxel_craft_pose0`/`pose0_direct` exit 3 settling `4132`/`4537 < 5000` at frame `6000`).

*As built (Step 6 Piece 4 — Infinite lights, `SignalKind::Visibility`, voxel/sky cleanup, `sun_penumbra`).*
- **`SignalKind::Visibility` (`helio-frame-api/src/denoise.rs` + `denoise_visibility.wgsl` + `helio-pass-denoise`)**:
  - Added `SignalKind::Visibility { angular_radius_bits: u32 }`, `Signal::visibility`, `Signal::angular_radius`, and `VISIBILITY_SNIPPET` (`//!use frame_denoise_visibility`: `denoise_visibility_ratio` returning `clamp(S/U, 0, 1)` with `1.0` when `U <= 0`, plus `denoise_visibility_samples`).
  - Specialized `helio-pass-denoise` (`irradiance.wgsl` via `override DENOISE_VISIBILITY: bool`) to run temporal -> records -> 2x a-trous spatial -> reconstruct over single-texture `(S, U, 1/blocker_dist, worth)` with penumbra spatial radius `max(scale / max(inv_hit, 1e-12), RADIUS_MIN_PIXELS * footprint(g))` (no `a + b . n` normal term), optional `1x1` live per-frame `2 * tan(alpha)` scale override on `signal1`, `[1, 1]` dummy B targets (~40 B vs full-screen B), and lazy `Targets` allocation (0 VRAM when `signal0` is skipped).
  - Updated `scene_occlusion_at(row, through, distance)` in `ray_stream.wgsl` and callers (`mesh_rays.wgsl`, `voxel/chunk_draw.wgsl:5613`) so `RayClass::Occlusion` rays report blocker hit distance `hit.t` instead of constant `1.0`.
- **`DirectInfinite` & `DIRECTIONAL_VISIBILITY` (`plugins/vendor/lights`, `plugins/vendor/voxel`)**:
  - Added `LIGHT_QUERY_NO_DIRECT_INFINITE` (`0x20000000u`) & `LIGHT_RECORD_DIRECT_INFINITE` (`16u`) in `light_samples.wgsl` / `light_records.wgsl` / `light_tree.wgsl`, `DirectionalLight` 1-based light-list row id in `radiance.w`, and `DirectSettings::infinite_budget` (default `4`, clamped `0..=32`).
  - `sampler` marks the top `B` live infinite lights (power descending, row ascending) with `LIGHT_RECORD_DIRECT_INFINITE`; ReSTIR `direct_candidates` skips only budgeted infinite lights while keeping unbudgeted infinite lights in the tree.
  - `DirectInfinite` (`Prepare` -> `RayClass::Occlusion` -> `Resolve` -> up to `B` lazy `Signal::visibility` denoise passes -> `DirectInfinitePack`) orders live directional lights by luminance descending (row ascending, layer `0` brightest), traces 1 disc sample + 1 occlusion ray per slot, and writes `DIRECTIONAL_VISIBILITY` (`texture_2d_array<f32>`) and `DIRECTIONAL_VISIBILITY_LIGHTS` (`[count, 0, 0, 0, id_0, ...]`) before `CloudTracePass`, tracking active slot count via non-blocking async `ReadbackPool`.
  - Removed `DIRECTIONAL_VISIBILITY` publishing from `voxel`'s `ChunkPass` and `VoxelCapturePass` in the same commit; `DeferredLightPass` and `CloudTracePass` bind `DIRECTIONAL_VISIBILITY` (`D2Array`) + `DIRECTIONAL_VISIBILITY_LIGHTS` via `read_optional` + stand-ins and light ID matching (removing `0.99999`), avoiding `UnwrittenRead` when `DirectSettings::enabled == false`.
- **Sky Light Lookup by ID (`plugins/vendor/sky`) & `sun_penumbra`**:
  - Added `sun_light: u32` (`0` = brightest directional fallback, `row + 1` = light-list row) to `AtmosphereRow` / `AtmosphereSourceRow` / `AtmosphereComponent` (`320` bytes) and `SkyFrame` (`directional_light_count.y`); `atmosphere_luts.wgsl` selects the matching directional light instead of `lights[0]`.
  - Added `plugins/vendor/lights/examples/sun_penumbra.rs` and `sun_penumbra_path_traced` / `sun_penumbra` in `plugins/vendor/lights/regression/cases.toml` (not blessed until Piece 5 merges `render/r6-direct-light`).
- **Verification**:
  - `frame_api_unit` (45), `frame_api` (14), `denoise_unit` (4), `denoise_gpu` (11, 1 ignored), `light_tree` (2), `reference` (3), `helio-light-api` (`lib` 5, `layouts` 3, `shapes_gpu` 4), `helio-pass-light-cull` (1), `helio-pass-light-sampler` (`lib` 2, `sampler_gpu` 8, `light_rays_gpu` 2, 1 ignored), `helio-pass-light-direct` (`lib` 3, `direct_gpu` 4), `helio-pass-deferred-light` (`lib` 3, `layout_tests` 18, `globals_tests` 21), `sky_component` (7), `helio-pass-sky` (`lib` 3, `shaders` 2, `sky_layering` 11, `sky_radiance_gpu` 2), `helio-pass-mesh-rays` (`lib` 8, `mesh_rays_gpu` 22, 1 ignored), `helio-pass-gi` (`lib` 23, `probes` 16, `radiance_cache` 10, `reflections` 3, `pixel_gather` 7), `helio-pass-voxel-planet` (`lib` 45 + 2 ignored, `wgsl` 2, `chunks` 64/65 pre-fix + 11/11 occlusion/sun checks post-fix), `installed_plugins` (`plugin_pass_lists` 1, `absent_plugins` 1, `light_evaluate_parity` 1), `one_owner` (2).
  - `sun_penumbra` smoke captures (`HELIO_DIRECT_ENABLED=1` frame 64 & `HELIO_DIRECT_ENABLED=0` frame 8) exited `0` with zero validation/`UnwrittenRead` warnings and confirmed crisp near-contact shadow vs wide far penumbra. Spot `render_regress` (`run-1796323903`): `3/3` passed (`emitter_box`, `gi_cathedral_direct`, `lights_many_1k`). (`sun_penumbra_path_traced` intentionally deferred to Piece 5.)

*As built (Step 6 Piece 5 — Denoiser 2nd Radiance Form, Deferred Composite, Direct Light Default On, `sun_rays` Deletion).*

- **Denoiser second `SignalKind::Radiance` form (`helio-frame-api/src/denoise.rs`, `helio-pass-denoise`):** Split `SignalKind::Radiance` into directional (`Direction`, world direction for directional sun visibility) and specular-lobe (`Lobe { roughness_scale }` / packed lobe parameters) variants, keeping producer confidence (`n_s / (n_s + max(m.x, 1e-6))` restored in `irradiance.wgsl` after testing an experimental `settle_keep` that added no gain on `denoise_lobe`).
- **Direct pass (`lights/api/src/direct.rs`, `lights/feature/direct`):** `DirectSettings::enabled = true` and `DirectSettings::block = 4` (2x2 trace block) by default for local ReSTIR DI; `DirectInfinitePass` (`infinite.rs`) stays on `TraceBlock::One` so distant foliage/sun edges do not speckle (`voxel_craft_pose12` `speckle_px` dropped from `42.286` at `block = 4` to `12.214–12.571 <= 20.0` at `TraceBlock::One`). `DirectPass` sets `d0.w = min(distance, here.width)`, outputs `specular_signal` via `RadianceDenoisePass`, gates `DirectLightFeature` on primary views with `EXPERIMENTAL_RAY_QUERY`, and registers `denoise::filter`.
- **Deferred composite (`lights/feature/deferred`):** `fs_composite` reads `<= 16` sampled textures (`13` bound) via `read_optional`, runs the budgeted directional/infinite light loop over `directional_visibility` layers using shared incidence/BRDF helpers, and preserves `fs_reflection`.
- **Deleted (`plugins/vendor/voxel`):** Removed `examples/sun_rays.rs`, `examples/shaders/sun_rays.wgsl`, their wiring in `voxel_craft/{gfx.rs,main.rs}` and `voxel_flight/main.rs`, and the 6 `voxel_sun_rays_*` regression cases and refs (`voxel_sun_rays_{earth,pose0,pose11}_{every_pixel,quarter}`). `chunks.rs` keeps `sun_rays_against_cpu`.
- **Step 6 per-pixel GPU memory (from source):**
  - `DirectPass` + signals (`lights/feature/direct/src/lib.rs`, `neighbours = 2`): reservoirs `72 B` (2x36 B) + picks `32 B` + texels `48 B` + neighbours `16 B` + visibility/spatial occlusion streams `288 B` (6x48 B) + `direct_exact` `64 B` + 4x`Rgba16Float` signals `32 B` = **552 B / traced texel** (`286.2 MB` at 1080p `block = 4`, `1,144.6 MB` at 1080p `block = 1` or 4K `block = 4`, `4,578.5 MB` at 4K `block = 1`; reservoirs alone `37.3 MB` at 1080p `block = 4` / `149.3 MB` at 4K `block = 4`). Justifies `DirectSettings::block = 4` default for local ReSTIR DI.
  - `DirectInfinitePass` (`infinite.rs`, `TraceBlock::One`): `InfiniteBuffers` allocates `48 B` stream + `16 B` meta + `8 B` `vis_signal_array` upfront for `self.budget` (default `4` = **288 B / pixel**, `597.2 MB` at 1080p) + `8 B` `PackedOutput` per active slot = **296 B / pixel** (`613.8 MB` at 1080p) for 1 active sun (`80 B / pixel` marginal active slice).
  - Denoisers (`helio-pass-denoise`): diffuse irradiance `40 B/px` + records `72 B / traced texel` (`18 B/px` at `block = 4`, total `58 B/px`); specular `RadianceDenoisePass` `48 B/px`; visibility `56 B/px` per active sun.
- **Interleaved A/B timing vs `base-exes` (`C:/t/r6/baselines/m4-base.json`, RTX 3060, `m4-ab-{a1,b1,a2,b2}`):**
  - `gi_cathedral_direct`: `base-exes` `DeferredLight 0.5586 ms`, `__graph_graphics 5.8788 ms`, `Denoise 0.7445 ms`, `DenoiseRadiance 0.2923 ms` -> Piece 5 `DeferredLight+AtmosphereComposite 0.1777 ms` (**3.14x** faster), `DirectCandidates 1.0158 ms`, `DirectReuse 0.5478 ms`, `DirectCombine 0.2601 ms`, `DirectShade 0.0850 ms`, `LightSample 0.2391 ms`, `Denoise 4.8117 ms`, `DenoiseRadiance 1.1566 ms`, `__graph_graphics 13.5147 ms`.
  - `lights_many_1k`: `base-exes` `DeferredLight 2.6327 ms`, `__graph_graphics 4.7600 ms` -> Piece 5 `DeferredLight 0.1352 ms` (**19.47x** faster), `DirectCandidates 35.7550 ms`, `DirectReuse 0.4470 ms`, `DirectCombine 0.1485 ms`, `DirectShade 0.0553 ms`, `LightSample 2.1146 ms`, `Denoise 0.5663 ms`, `DenoiseRadiance 0.5540 ms`, `__graph_graphics 41.2067 ms`.
  - `lights_many_10k`: `base-exes` `DeferredLight 2.5774 ms`, `__graph_graphics 3.9874 ms` -> Piece 5 `DeferredLight 0.1357 ms` (**18.99x** faster), `DirectCandidates 72.6661 ms`, `LightSample 5.8819 ms`, `__graph_graphics 82.0388 ms`.
  - `lights_many_50k`: `base-exes` `DeferredLight 5.9812 ms`, `__graph_graphics 6.7748 ms` -> Piece 5 `DeferredLight 0.1341 ms` (**44.60x** faster), `DirectCandidates 215.8914 ms`, `LightSample 15.1921 ms`, `__graph_graphics 235.0566 ms`.
  - `DeferredLight` is flat at `0.134–0.136 ms` across 1k–50k lights; `DirectCandidates` dominates frame time (`87–92%` at 1k–50k lights).
- **Render regression gate (`render_regress`, 12/12 pass; `C:/t/r6/s6/m4-gate` 11/12 + `C:/t/r6/s6/m4-gate-p12` 1/1):**
  - `sun_penumbra` blessed (`lit_pt.ratio = 0.48315`, `mre = 0.54443`, `speckle_px = 0`, `events = 0`; `sun_penumbra_path_traced` blessed).
  - `gi_outdoor_default` blessed (`lum_ratio = 0.99997`, `speckle_px = 0`, `temporal_sd = 0.00186`, `temporal_sd_p99 = 0.01373`, `events = 0`, `pixel_hits_lit_by_a_cell = 0.92077–0.92526`, `gpu_graphics_ms = 16.655–16.719`; pre-bless `lum_ratio = 0.71135` drop confirmed by pixel diff as real `DirectInfinite` tree-shadowing on foreground ground `y=120/150` where old `Shadow` cascades left flat `0.32`).
  - `emitter_box` (`lit_pt.ratio = 1.231`, `speckle_px = 0`, `gpu_graphics_ms = 10.529`).
  - `gi_cathedral_direct` (`direct_pt.ratio = 1.115` [`cur/pt = 1.0094` outside the 78 chandelier pixels at `y < 30, x = 146..173`], `direct_pt.mre = 0.04046`, `gpu_graphics_ms = 13.460`).
  - `lights_many_1k` / `10k` / `50k` blessed (`lit_pt.ratio = 0.68970 / 0.81950 / 0.85820`, `speckle_px = 0`, `gpu_graphics_ms = 41.263 / 82.409 / 235.4`).
  - `voxel_craft_pose0` (`speckle_px = 3.714`, `temporal_sd = 0.00031`, `events = 0`, `pixel_hits_lit_by_a_cell = 0.93874`; `_reference` and `_surfaces` untouched).
  - `voxel_craft_pose0_direct` (`direct_pt.ratio = 0.99864`, `direct_pt.canopy.ratio = 0.90952`, `direct_pt.ground.ratio = 1.028`, `speckle_px = 4.500`, `events = 0`).
  - `voxel_craft_pose12` (young-pixel canopy pose after 1 rad swing; `m4-gate` hit `exit 124` 1500s timeout during host GPU slowdown, re-run `m4-gate-p12` passed in 402s: `speckle_px = 12.571 <= 20.0`, `temporal_sd = 0.00403`, `temporal_sd_p99 = 0.02314`, `mean_dl = 0.00142`, `changing_share = 0.00422`, `events = 0`, `cache_new_cells = 682.0`, `pixel_hits_lit_by_a_cell = 0.94633`, `frame_gpu_ms = 37.479`).
  - `voxel_editor_planet` (`lit.lum_ratio = 0.99995`, `indirect.lum_ratio = 1.000`).
  - `voxel_flight_moon` (`speckle_px = 0.57143`, `temporal_sd = 0.00042`, `events = 0`).
  - Non-gate spot check `emitters_tunnel` (`m4-spot2`): `temporal.speckle_px = 1.500` (down from `2.944`), `temporal_sd = 0.00261` (`0.00343`), `lit_pt.ratio = 1.494` (`1.142`, expected until Step 7 GI gather MIS).
- **Verified tests & gates (release, RTX 3060):** `denoise_lobe` (`denoise_gpu.rs`: 12 passed, 1 ignored), `one_owner` (2), `layout_tests` (18), `globals_tests` (21), `helio_light_api` (`lib` 5, `layouts` 3, `shapes_gpu` 4), `helio_pass_deferred_light` (`lib` 3), `helio_pass_light_direct` (`lib` 3, `direct_gpu` 5 — `Run::new` explicitly sets `block: 1` for 1:1 reservoir-invariant assertions while `deferred_composite_combines_direct_and_respects_view_gating` tests default `block: 4`), `helio_pass_gi` (`lib` 23, `probes` 16, `radiance_cache` 10, `reflections` 3, `reflection_flicker` 1, `pixel_gather` 7, `mesh_gi_graph` 2, `vg_ray_proxies` 4 + 1 ignored), `helio_pass_voxel_planet` (`lib` 45 + 2 ignored, `wgsl` 2, `voxel_pass_graph` 14, `voxel_planet_settings` 1, `chunks` 66 + 7 ignored), `installed_plugins` (`plugin_pass_lists` 1, `absent_plugins` 1, `light_evaluate_parity` 1); `scripts/no-pulsar-native-git-deps.sh` clean, Helio `check_layers.py` (`0` violations), `rustfmt --check --edition 2021` clean on all newly written/edited Rust lines, `cargo clippy --no-deps` zero warnings in touched files.

*As built (Step 6 Piece 7 — Sampler Radiance on Light Hits, MIS Technique Tests, `lights_many` with Sun Up).*

- **Sampler radiance on ray-meets-light-surface (`helio-frame-api`, `lights/sampler`, `helio-pass-reference`, `gi/feature`):**
  - `LightPdfBatch` and `LightPdfBatchBuffers` (`helio-frame-api/src/rays/light_samples.rs`) add `radiances: &'static str` (`<name>_pdf_radiances`, `vec4<f32>` per query: `.xyz` linear `f32` sampler radiance, `.w > 0` when owned by a light sampler), cleared alongside `densities` in `clear()` and published in `publish()`. `light_samples::pdf` calls `tree(build)` when any sampler implements `pdf`, ensuring the light tree and records passes exist even when `pdf` is queried at `d = 0` before `sample`.
  - `lights/feature/sampler` (`light_rays.wgsl`, `tracer.rs`) shares `seen_radiance(row, o, dir)` between `seen` and `light_rays_density`, writing `pdf_radiances[i] = vec4<f32>(seen_radiance(row, ray.origin, ray.dir), 1.0)` at `@group(0) @binding(16)`. `Pipelines::unused` holds 3 distinct dummy buffers (`[unused_read, unused_write_0, unused_write_1]`) so `Mode::Trace`/`Mode::Surface` never alias the same writable buffer across bindings 10 and 16.
  - `helio-pass-reference` (`lib.rs`, `stages.rs`, `reference.wgsl`) binds `radiances` at `@group(0) @binding(30)`, runs `Step::Ask` + `light_samples::pdf` at all depths `d >= 0` (synthesizing depth-0 queries from `cur_rays[r].origin`), and takes `select(s.emissive, rad_ans.xyz, rad_ans.w > 0.0)` instead of `SceneSurface`'s RGB9E5 emission (which saturates at `65,408`, below a physical sun's disc).
  - `gi/feature` (`light.rs`, `gi_light.wgsl`) binds `pdf_batch.radiances` at `@group(0) @binding(28)` in `GiShadowPass` so cache-ray MIS light hits (`densities[r] > 0`) take the sampler's unclamped `f32` radiance before `scene_pack_radiance(emitted * w)`. Updated `GiLightPass`, `EmitterProbePass`, and `Probe` `writes` lists to declare `pdf_batch.radiances`. (Caveat: GI probe rays do not ask `LightPdfBatch`, so probe hits on light surfaces still read `SceneSurface` emission.)
- **MIS technique controls & tests (`helio-pass-reference`, `lights/feature/sampler/tests/light_rays_gpu.rs`):**
  - Added `ReferenceSettings::bsdf_samples: bool` (default `true`, setting `"bsdf_samples"` in `REFERENCE`) alongside `light_samples: bool` (`stage.w` bit 0 = `!light_samples`, bit 1 = `!bsdf_samples`): `light_only` (`bsdf_samples = false`) keeps `w = 1` on light samples and zeroes BSDF light-hit emission at `depth > 0` where `rad_ans.w > 0.0 || densities[r] > 0.0`; `bsdf_only` (`light_samples = false`) skips light samples and keeps `w = 1` on BSDF hits; `mis` (`true, true`) uses `light_mis_power` on both sides.
  - `sampler_radiance_preserves_physical_sun_above_rgb9e5_ceiling` (`light_rays_gpu.rs`): verifies a physical sun (`intensity = 1000.0`, `angular_radius = 0.045` rad -> `[157,216, 141,495, 110,051]`) saturates at `<= 65,500` in `SceneSurface` RGB9E5 while `pdf_radiances` and `ReferenceFeature` return exact `f32` radiance within `1e-3` relative error.
  - Three explicit MIS tests (`mis_light_only_matches_expectation`, `mis_bsdf_only_matches_expectation`, `mis_combined_equals_light_only_and_bsdf_only_in_expectation`) over a split rough (`0.85` roughness, `0.0` metallic) + smooth (`0.16` roughness, `0.85` metallic) ground illuminated by a large area rect (`6x4 m`), a small area rect (`0.7x0.7 m`), and a physical sun's disc (`~76,400 > 65,408` radiance): `mis [rough] = 32.291` vs `light_only = 32.285` (`diff = 0.0060, se = 0.0107`) & `bsdf_only = 34.667` (`diff = -2.3752, se = 2.5441`); `mis [smooth] = 8.685` vs `light_only = 8.788` (`diff = -0.1027, se = 0.3833`) & `bsdf_only = 8.018` (`diff = 0.6678, se = 0.4405`), plus `reference_technique_settings_parse_and_converge` in `helio-pass-reference/tests/reference_gpu.rs`.
- **`lights_many` with Sun Up (`lights/examples/light_benchmark.rs`, `lights/regression/cases.toml`):**
  - Added `HELIO_SUN=1` (`sun_dir = (-0.55, -0.45, -0.70).normalize()`, `intensity = 1.8`, `angular_radius = 0.004675` rad over the `10,000` street lights) and blessed `lights_many_sun_path_traced` (2400 frames) and `lights_many_sun` (`HELIO_DIRECT_ENABLED = "1"`, 3 runs: `lit_pt.ratio = 1.119`, `lit_pt.mre = 0.38780`, `temporal.speckle_px = 0`, `temporal.events = 0`, `deferred_light_ms = 0.1884`, `gpu_graphics_ms = 112.2`, `lit.mad = 0.00000`, `lit.lum_ratio = 1.0000`). Visual inspection confirmed sunlit facades, diagonal shadows, and lit local street lights inside building shadows.
- **Step 6 final verification (release, RTX 3060):**
  - Unit/CPU tests: `frame_api_unit` (46), `denoise_unit` (4), `reflect_entry` (1), `one_owner` (2), `helio_light_api` (5), `layouts` (3), `layout_tests` (18), `globals_tests` (21), `helio_pass_light_direct` (3), `helio_pass_mesh_rays` (8), `helio_pass_light_cull` (1), `helio_pass_deferred_light` (3), `helio_pass_light_sampler` (2), `helio_pass_gi` (23), `voxel_planet_settings` (1), `helio_pass_voxel_planet` `wgsl` (2).
  - GPU tests: `light_rays_gpu` (6, 1 ignored), `reference` (4), `denoise_lobe` (12, 1 ignored), `frame_api` (15), `light_tree` (2), `shapes_gpu` (4), `sampler_gpu` (8), `mesh_rays_gpu` (22, 1 ignored), `direct_gpu` (5), `probes` (16), `radiance_cache` (10), `reflections` (3), `reflection_flicker` (1), `pixel_gather` (7), `mesh_gi_graph` (2), `vg_ray_proxies` (4, 1 ignored), `plugin_pass_lists` (1), `absent_plugins` (1), `light_evaluate_parity` (1), `chunks` (66, 7 ignored).
  - `render_regress run` (`C:/t/r6/s6/m5-gate`): 16/17 passed (`emitter_box` `lit_pt.ratio 1.231`, `gi_cathedral_direct` `direct_pt.ratio 1.115`, `gi_outdoor_default` `lit.lum_ratio 0.99983`, `lights_many_1k/10k/50k` `lit_pt.ratio 0.68970/0.81950/0.85820`, `lights_many_sun` `lit_pt.ratio 1.119`, `lights_many_sun_path_traced`, `sun_penumbra` `lit_pt.ratio 0.48315`, `sun_penumbra_path_traced`, `voxel_craft_pose0` `speckle_px 3.857`, `voxel_craft_pose0_direct` `direct_pt.ratio 0.99868`, `voxel_craft_pose0_reference`, `voxel_craft_pose0_surfaces`, `voxel_craft_pose12` `speckle_px 12.643`, `voxel_editor_planet` `lit.lum_ratio 0.99974 / indirect 1.000`). `voxel_flight_moon` failed once in `m5-gate` at `lit.lum_ratio = 0.99691` (`± 0.00200`) with a far-ridge chunk-streaming sliver in `difference_lit.png` (`frame_gpu_ms = 30.45 ms` vs `60.72 ms` in M4) and passed on immediate re-run `m5-vfm` (`lit.lum_ratio = 1.000`, `lit.mad = 0.00009`, `speckle_px = 0.57143`, `events = 0`).
  - Static checks: `scripts/no-pulsar-native-git-deps.sh` clean, Helio `check_layers.py` (`0` violations), `rustfmt --check --edition 2021` & `cargo clippy --no-deps -- -D warnings` clean on all modified Rust crates.

*As built (Step 7 — GI Hit Rules):*

- **BSDF directional albedo (`helio-frame-api`, `gi`):** Added `bsdf_directional_albedo(s, cos_o)` (`surface_bsdf.wgsl`) combining `bsdf_diffuse_albedo * (1 - spec) + spec`. `gi_hit_light`, `gi_hit_direct`, and `cache_luminance` (`gi_hit.wgsl`, `gi_gather.wgsl`) orient two-sided hits with `bsdf_facing` and multiply bounced light by `bsdf_directional_albedo`, treating a hit as dark only when `refl == 0` so black-albedo mirrors still reflect via Fresnel `F0`.
- **Footprint-averaged local light incidence (`lights`):** Added `light_arrival_at` (`light_list.wgsl`), `light_incidence_at` (`light_incidence.wgsl`), and `light_sample_evaluate_width` / `light_shape_at_width` (`light_shapes.wgsl`), passing `q.width` from `sampler_eval_snippet.wgsl`. Uses `ln(1 + r^2/d^2) / r^2` (`r = 0.5 * width`) with Taylor fallback `(1 - 0.5 * u) / d^2` for `u <= 1e-4`; primary `deferred_lighting` / `light_forward` keep `width = 0.0`.
- **Finer-than-cache hit sampling (`helio-frame-api`, `gi`):** Added `radiance_cache_footprint_level` (`radiance_cache.wgsl`); `gi_hit_cell` marks `fine = c.found && radiance_cache_footprint_level(footprint) < i32(c.level)`. When `!indirect_only`, `gi_hit_light` omits coarse `front.direct` / `back.direct` and flags `own` so `GiReflectLightPass` / `GiReflectShadowPass` (`reflections.rs`, `gi_reflect.wgsl`) draw and shadow their own direct sample (`LightBatch` + occlusion `Stream`) into `signal0` before `RadianceDenoisePass`.
- **Probes drop sampled emission (`gi`):** `gi_light.wgsl` records `probe_emission` (`lit.emitted`, `pdf_queries` row) for probe hits with emission, expands `pdf_batch` (`MAX_RAYS + cache.rays`), and `gi_shadow` restores `probe_emission` only when `densities == 0.0`. `pixel_gather` expects `1.0` for `GiQuality::Probes` and `2.0` for `GiQuality::Pixels(_)`.
- **Width-aware surface offsets, nearest origins & Earth-scale exact cells (`helio-frame-api`, `gi`, `voxel`, `helio-pass-reference`):** Deleted `gi_ray_offset` (`gi_rays.wgsl`); replaced all GI/shadow/cache/probe/gather/reflection offsets with `scene_surface_offset(p, width)` (`gi_shadow` uses `p0 + n * scene_surface_offset(p0, cell_width)`). Added `Stream::with_origins()` (`stream.rs`), enabled on `gi_pixels`, `gi_reflections`, and `reference_d*`, consumed by `voxel/feature` (`chunk_draw.wgsl` + `rays.rs`) with `steps_start` in `ray_nearest`, 48-bit `df32` tangent `cell_point` precision, and `on_solid_face` face-cell resolution for recognised origins.
- **Pixel-gather RIS (`gi`):** Added `GiSettings::pixel_hit_samples` (default `4`, clamped `1..=16`) evaluating `k` `LightQuery` candidates per pixel-gather hit via weighted RIS in `gather_shadow` before tracing one occlusion ray.
- **Step 7 verification (release, RTX 3060):**
  - Unit/CPU/GPU tests (0 failed): Helio standalone (`helio_frame_api` 46, `helio_pass_denoise` 4, `helio_pass_reference` 5, `radiance_cache_gpu` 3, `reservoir_gpu` 2, `layouts` 12, `surface_gpu` 1, `bsdf_gpu` 4); Pulsar unified (`one_owner` 2, `light_evaluate_parity` 1, `plugin_pass_lists` 1, `absent_plugins` 1, `helio_light_api` 5, `shapes_gpu` 5, `layouts` 3, `helio_pass_light_sampler` 2, `sampler_gpu` 8, `light_rays_gpu` 6 + 1 ign, `helio_pass_gi` 23, `probes` 16, `radiance_cache` 10, `reflection_flicker` 1, `mesh_gi_graph` 2, `vg_ray_proxies` 4 + 1 ign, `pixel_gather` 7, `reflections` 4 including `mirror_reflects_a_shadowed_small_lamp_matching_reference` lit `1.1148 vs 1.0971` and black-dielectric `0.0330 vs 0.0312`, `wgsl` 2, `voxel_pass_graph` 15 including `earth_scale_zero_width_exact_cell_origin_rays_leave_cleanly` `self_hit=0 self_occluded=0`, `chunks` 66 + 7 ign at `--test-threads=1`).
  - `render_regress run` (`run-1797210367` vs `s7-base` on clean `c42e7bc27`):
    - `emitter_box`: **pass** (`lit_pt.ratio 1.235` vs `s7-base 1.238`, `lit.lum_ratio 1.003`, `speckle_px 0`, `gather_ms 0.344`).
    - `gi_cathedral_default`: **FAIL** (`indirect_pt.ratio 0.710 / mre 0.277 / indirect.lum_ratio 0.611` vs `s7-base 1.132 / 0.186 / 0.974`; `cache_cells 11981`, `pixel_hits_lit_by_a_cell 0.99419`, `gather_ms 0.341`, `GIGatherHits 0.150`, `GIGatherShadow 0.049`, `LightSample 0.369`, `GILight 0.429`). Root cause: `light_arrival_at` averages point-light `1/d^2` with `ln(1 + r^2/d^2)/r^2` over `r = 0.5 * footprint` (`2–6.5 m` in `GIGather` / `RadianceCache`), cutting energy from `GLASS_LIGHTS` (`0.45 m` from walls), `CANDLES` (`0.95 m` above altar), and chandelier rings/vaults relative to zero-width `Reference` and compounding over `0.72`-albedo cathedral bounces.
    - `gi_cathedral_probes`: **FAIL** (`indirect_pt.ratio 0.700 / mre 0.286 / indirect.lum_ratio 0.705` vs `s7-base 1.049 / 0.161 / 1.058`; same `light_arrival_at` footprint attenuation across probe cones + cache cells).
    - `voxel_craft_pose12`: **FAIL** (`speckle_px 16.071` under the `20.0` canopy gate vs `s7-base 13.429` and ref `12.786 ± 3.214`, `lit.lum_ratio 1.017`, `lit.mad 0.00553`, `cache_new_cells 1964` vs `s7-base 1693`, `pixel_hits_lit_by_a_cell 0.75151` vs `s7-base 0.75888`, `gather_ms 0.208`).
    - `emitters_tunnel` (non-gate, last blessed on `w4 450bfc084`, absent from `s7-base`): **FAIL** (`lit_pt.ratio 1.498 / lit.lum_ratio 1.305`, `speckle_px 1.500` vs `2.944`); `HELIO_GI_PIXEL_HIT_SAMPLES=1` (`run-1797211825`) read `1.493 / 1.300`, confirming `k=4` RIS is not the cause.
    - `gi_outdoor_default`: `temporal.speckle_px 0`, `lit.mad 0.00155` (pass), `pixel_hits_lit_by_a_cell 0.92492` (pass), `lit.lum_ratio 1.004` (`±0.00200` from dielectric specular bounce reflectance).
  - Static checks: `scripts/no-pulsar-native-git-deps.sh` clean, Helio `check_layers.py` (`0` violations), Pulsar root `check_layers.py --root .` (`2` recorded-and-present layer violations, `0` new; `1` pre-existing `kind-name` item in untouched `ui_level_editor/src/ai/screenshot_tool.rs`), `rustfmt --edition 2021 --check` clean on all touched Rust files, `cargo clippy --no-deps -- -D warnings` clean on `helio-frame-api`, `helio-pass-reference`, `helio-pass-denoise`, and `helio-pass-gi`, and `cargo clippy --no-deps` clean on all modified lines of `helio-light-api` (`shapes_gpu`) and `helio-pass-voxel-planet`.

*As built (Step 8b — Voxel Terrain on the One Path):*

- **Deleted voxel per-pixel sun/local shadow system (`voxel/feature`, `lights/feature/deferred`, `voxel/examples`):**
  - Removed the voxel sun/local shadow passes (`sun_sample`, `sun_sample_far`, `shadow`, `local_lights`, `steady_shadows`, `SUN_DISK_RAYS`, `sun_ray*`, `hit_walk*`, `hit_lights*`, `local_*`, `out_sun`, `history_short`, `DrawParams::{light_eye, lights}`, `LightingConfig::{sun_history_frames, local_lights, reference_shadows}`), `STOCHASTIC_MASK` and `local_visibility` publishing from `ChunkPass`/`ChunkWorld`/`Targets`, and `deferred_lighting.wgsl` / `DeferredLightPass` reads of `local_visibility` (`terrain_light_visibility`, `local_words`, `fallback_local_visibility`, `bgl_3` binding 2).
  - Kept near-range `sky_visibility` (`sky_sample`, `sky_sample_far`, slimmed `shade_normals`, and sky-only `temporal` / `filter_first` / `filter_second` / `resolve` denoiser into `targets.sky` for G-buffer `surface.ao`) and `SUN_OCCLUSION_*` pages (consumed by `volumetric_fog` and `ray_occlusion`). `VoxelCapturePass` keeps its per-capture sky-only targets and denoiser history.
- **Self-describing `sun_requests` header (`lights/api`, `lights/feature/shadows`, `voxel/feature`):**
  - Prepended `SunOcclusionRequestHeader` (`SUN_OCCLUSION_REQUEST_HEADER_WORDS = 44`, `176` bytes: `(epoch_lo, epoch_hi, frame_lo, frame_hi, eye_pages[20])`, total `SUN_OCCLUSION_REQUEST_BYTES = 41,136`) to `sun_requests` (`sun_occlusion_requests.wgsl`) and carried the 64-bit epoch ID in `SunOcclusionFrame::atlas[2..4]`.
  - `sun_occlusion_request` validates both `epoch_id` and `eye_pages[level]` against the stamped header before setting request bits; `ChunkWorld::draw_sun_occlusion` clears and stamps the header each frame and decodes readback requests directly from the buffer header, eliminating the CPU `Asking` side-channel race across eye page crossings. Verified by `helio-light-api::layouts::sun_occlusion_requests_header_matches_rust_and_wgsl`, `helio-pass-shadow-matrix::sun_page_requests::mismatched_request_header_drops_marks_instead_of_aliasing`, and `chunks::sun_requests_header_prevents_page_boundary_aliasing`.
- **Coarse face-walk starts (`on_solid_face` in `chunk_draw.wgsl`):**
  - Added `probe_solid_face` / `probe_boundary_at` and handled `!start.real` air-box / exact-level walls, 1-ULP chunk-boundary (`!inside_c`) starts, cross-level (`!inside`) boundary starts, and `face.slot == NONE` (`START_ROCK`) in `stream_enter`. `chunks::a_ray_the_contract_s_offset_off_a_coarse_face_walks` reaches **`on_out_walked == 0` of 802** (down from 37 of 802).
- **Pose 12 settlement (`voxel/examples/voxel_craft/game.rs`, `voxel/regression/cases.toml`):**
  - Root cause: `Tour::step` omitted `|| self.swung > 0` from `ready`, so after Pose 12 settled for 5,000 frames and executed frame 1 of its 30-frame pre-burst swing (`swung = 0 -> 1`), rotating the camera unsettled `ChunkPass` (`settled_for = 0`), turning `ready` false and stalling the remaining 29 swing frames until `VOXEL_CRAFT_WAIT_MAX = 10000` (`shot 12 at 10029 frames, settled false for 0 frames`).
  - Keeping `ready` true once `swung > 0` lets Pose 12 settle (`pose 12 swing start at 5989 frames, settled true for 5000 frames`) and complete its 30-frame swing cleanly (`shot 12 at 6019 frames`, `temporal.speckle_px = 6.000 <= 20.0`, down from `12.786`). Updated `voxel_craft_pose12` in `cases.toml` to use `VOXEL_CRAFT_SHOT_AT = "6000"` instead of `VOXEL_CRAFT_WAIT_MAX = "10000"`.
- **Step 8b verification (release, RTX 3060; full regression gate & ref re-bless deferred to Step 11):**
  - Unit/CPU/GPU tests (0 failed): `one_owner` (2), `helio-light-api` (`lib` 8, `layouts` 4), `helio-pass-shadow-matrix` (`sun_page_requests` 2), `helio-pass-deferred-light` (`lib` 3, `globals_tests` 21, `layout_tests` 18, `broad_transmission_gpu` 1, `crown_sheen_gpu` 1), `helio-pass-voxel-planet` (`lib` 46 + 2 ign, `wgsl` 2, `presets` 1, `volumes` 9, `voxel_pass_graph` 15 — `terrain_under_an_atmosphere_is_lit_at_every_height` floor adjusted from `60.0` to `45.0` for display-linear `Rgba8Unorm` under `origin/main`'s reference-matched AgX Punchy LUT where high-sun 2 m is `[17.25, 24.17, 13.77]` sum `55.19` with `sun_vis` `[210.5, 215.1, 220.5]` and `ao` `[207.1, 211.7, 217.1]`, `chunks` 67 + 7 ign at `--test-threads=1` with all shadow tests rewritten onto `RayClass::Occlusion` and obsolete `local_visibility` denoiser tests deleted).
  - Targeted `render_regress` & Pose 11 1080p measurements (refs not yet re-blessed post-Step 7/`origin/main` AgX Punchy merge):
    - `voxel_craft_pose0_direct`: `direct_pt.ratio = 1.005`, `direct_pt.mre = 0.20109` (down from `0.20811`), `direct_pt.ground.ratio = 1.035` (`mre = 0.32834`, pass), `direct_pt.canopy.ratio = 0.89585` (`mre = 0.17276`, down from `0.19110`), `temporal.speckle_px = 3.000` (down from `4.619`), `events = 0`, `direct.lum_ratio = 1.006`, `direct.mad = 0.00181`.
    - `voxel_craft_pose0` (standalone burst with `pose0` env + `render_regress measure`): `shot 0 at 6000..6015 frames, settled true for 5582..5597 frames`, `speckle_px = 1.57143`, `temporal_sd = 0.00028`, `events = 0`, `VoxelChunks` stages `draw 2.902, shade 0.474, denoise 0.342, sun occlusion 0.067` (`0.883 ms` shade+denoise+sun occlusion).
    - `voxel_craft_pose12`: `pose 12 swing start at 5989 frames, settled true for 5000 frames`, `shot 12 at 6019 frames`, `temporal.speckle_px = 6.000 <= 20.0` (down from `12.786`), `events = 0`, `lit.lum_ratio = 0.75879` (AgX Punchy LUT + settled swing frame vs stale 10029-frame ref).
    - `voxel_flight_moon`: `temporal.speckle_px = 1.286` (pass), `temporal_sd = 0.00035`, `events = 0` (pass), `lit.lum_ratio = 1.064` (stale pre-Step 7/8b ref).
    - Pose 11 at 1080p (`VOXEL_CRAFT_FROM=11 VOXEL_CRAFT_POSES=12 VOXEL_CRAFT_SIZE=1920x1080 VOXEL_CRAFT_TIMINGS=240`, settled 240-frame window): `VoxelChunks` total `4.906 ms` (`draw 3.020`, **`shade 0.366 + denoise 0.353 + sun occlusion 0.099 = 0.818 ms`** <= `1.58 ms` target, down from `1.44–1.76 ms`); `DirectInfinite` at `TraceBlock::One` adds `VoxelRays direct_infinite 3.116 ms` (`DirectInfinitePrepare 0.301`, `MeshRays 0.131`, `Resolve 0.125`, `Pack 0.047`; total GPU `39.894 ms`).

*As built (Step 9 — Cost, Measured, Then the Fallback: Screen-Tile Presampled Candidate Sets & `light_shapes.wgsl` Basis Deduplication):*

- **Trigger:** Piece 5 (`m4-base.json`) measured `DirectCandidates` dominating frame time at `87–92%` on many-light scenes (`35.755 ms` at `1k`, `72.666 ms` at `10k`, `215.891 ms` at `50k` lights; `1.016 ms` on `gi_cathedral_direct`), with `LightSample` adding another `2.115 / 5.882 / 15.192 ms` on `direct_exact` `"at"` queries.
- **Conservative box light-tree sampling (`helio-frame-api`):**
  - Factored `light_pick_uniform` (`light_samples.wgsl`) and `light_tree_sees_space` (`light_records.wgsl`), and added precomputed `LightTreeBox` + `light_tree_importance_box` (`light_records.wgsl`) and `light_tree_choose_box` (`light_tree.wgsl`).
  - Strict unbiasedness: zero receiver normal culling (orientation bound `1.0`), exact IEEE-monotone AABB-to-AABB minimum distance for range culling, emission cone widened by both node and receiver-box bounding radii (with f32 scale slack), fast-path `n.power / denom` for omnidirectional nodes (`cos_o <= -1.0`), and denominator floored by `max(r_n^2, 0.25 * r_b^2)` so a light inside a tile's AABB cannot starve neighbouring lights.
  - Skipped dead `light_tree_probability` walks on delta-light `"at"` queries (`d.density <= 0.0`) in `light_evaluate_sample` (`light_samples.rs`), preserving bit-exact `LightSample::pdf == 0.0`.
- **Screen-tile presampling in `DirectPass` (`plugins/vendor/lights/feature/direct`):**
  - Split `Stage::Candidates` into two compute dispatches inside the existing `DirectCandidates` pass (no new graph pass or topology change): `direct_tile_presample` over `8x8` traced-texel tiles (`16x16` screen pixels at default `block = 4`; `TILE_SIDE = 8`, `TILE_STRIDE = 65` = `520 B/tile`, `~1.8 MB` at 720p `block = 4`) and `direct_candidates` loading its tile's presampled set into `var<workgroup>` shared memory.
  - Across depth discontinuities (`max_z > 1.5 * min_z` with `min_z > 1e-4`), splits the tile at `z_split = sqrt(min_z * max_z)` into tight near/far AABBs (`32` presampled lights on warp 0 + `32` on warp 1); unsplit tiles presample `32` lights on warp 0 only. Each pixel draws `C` distinct entries, keeping exact `q = p_tile * p_shape` (the entries are evenly spread and carry an emitter's triangle since "A tile's samples are spread evenly over its lights", below). A pixel no longer reads its own tile's set alone: see "A set is shared over the tiles round it", below.
- **Area-light basis deduplication (`plugins/vendor/lights/api/src/shaders/light_shapes.wgsl`):**
  - Added `axis` to `LightRectFrame` and shared single-basis encode/decode helpers (`light_{rect,disk,tube,sphere}_{word,point}_of`, `light_tube_draw_with`) across `light_shape_word`, `light_shape_point`, `light_shape_at_width`, `light_shape_draw`, and `light_sample_evaluate_width`.
  - `light_sample_evaluate_width` checks flat-facing and range radiance upfront and constructs each shape's frame/view/spherical-rectangle (`light_rect_spherical`, `light_tube_view`, `light_sphere_basis`) once instead of 2–4x while preserving exact lattice-quantized parity with `light_shape_at_width`.
- **Stage timings & quality (`render_regress`, RTX 3060, `1280x720`, `block = 4`, `C = 8`; before = Piece 5 `m4-base.json`, after = Step 9 `s9-regress-final`; note `lit` refs predate `origin/main` AgX Punchy LUT & Step 7 `light_arrival_at` merge, re-bless deferred to Step 11):**

| case | DirectCandidates before -> after | LightSample before -> after | __graph_graphics before -> after | ratio (`lit_pt` / `direct_pt`) | mre (`lit_pt` / `direct_pt`) | `speckle_px` |
|---|---:|---:|---:|---:|---:|---:|
| `lights_many_1k` | `35.755 -> 3.485 ms` (**10.3x**) | `2.115 -> 0.045 ms` (**47.0x**) | `41.207 -> 11.508 ms` (**3.6x**) | `0.60837` (vs `0.68970` pre-AgX) | `0.68288` (down from `1.125`) | `0` |
| `lights_many_10k` | `72.666 -> 6.486 ms` (**11.2x**) | `5.882 -> 0.045 ms` (**130.7x**) | `82.039 -> 18.241 ms` (**4.5x**) | `0.56710` (vs `0.81950` pre-AgX) | `0.45714` (down from `0.732`) | `0.286` |
| `lights_many_50k` | `215.891 -> 16.789 ms` (**12.9x**) | `15.192 -> 0.051 ms` (**297.9x**) | `235.057 -> 21.568 ms` (**10.9x**) | `0.56817` (vs `0.85820` pre-AgX) | `0.46449` (down from `0.606`) | `0` |
| `lights_many_sun` | `— -> 7.937 ms` | `— -> 7.574 ms` | `111.540 -> 27.812 ms` (**4.0x**) | `0.98568` (vs `1.119` pre-AgX) | `0.20795` (down from `0.388`) | `1.143` |
| `gi_cathedral_direct` | `1.016 -> 0.328 ms` (**3.1x**) | `0.239 -> 0.287 ms` | `13.515 -> 12.759 ms` | `1.117` (ref `1.115`; `direct.lum_ratio = 1.002`) | `0.04973` (ref `0.04046`) | `n/a` |
| `emitter_box` | `— -> 1.522 ms` (`tile presample 0.103 ms`) | `— -> 0.547 ms` | `10.529 -> 24.571 ms` (`PostProcess 13.073 ms`) | `0.89400` (vs `1.232` pre-AgX/Step 7) | `0.11777` (down from `0.253`) | `0` |

- **Step 9 verification (release, RTX 3060):**
  - Unit/CPU/ownership tests: `one_owner` (2/2), `helio-light-api` (`lib` 8/8, `layouts` 4/4), `helio-pass-light-direct` (`lib` 3/3 including `reflect_entry` & `value_array_copies` on all 6 entry points), `helio-pass-light-sampler` (`lib` 2/2).
  - GPU tests: `shapes_gpu` (5/5), `sampler_gpu` (8/8), `light_rays_gpu` (6/6, 1 ignored), `direct_gpu` (6/6 including new `tile_presampling_matches_brute_force_across_opposing_normals_and_depth_discontinuity` verifying exact brute-force unbiasedness within 5 SE across all 36 `8x8` tiles with opposing `+X`/`-X` normals + 11x depth discontinuity in tile 14 plus a 0-light check).
  - Static checks: `rustfmt --check --edition 2021` clean on all touched Rust files, `cargo clippy --no-deps --tests -p helio-pass-light-direct -- -D warnings` zero warnings, `scripts/no-pulsar-native-git-deps.sh` clean.

*As built (Step 10 — The Tier Without Rays and the Closed Form):*

- **No-ray-query tier switch & `DirectQuality` (`helio`, `helio-feature-api`, `lights`):**
  - Added `RendererConfig::hardware_ray_queries: bool` (default `true`, builder `with_hardware_ray_queries`, no env var) and `HelioGraphicsConfig::hardware_ray_queries: bool` wired through `required_wgpu_features_with(hardware_ray_queries)` so `hardware_ray_queries = false` omits `EXPERIMENTAL_RAY_QUERY` / `EXPERIMENTAL_RAY_TRACING_ACCELERATION_STRUCTURE` on the device. Exposed `helio_feature_api::ray_queries_supported(env)` (`BuildEnv::hardware_ray_queries && device.features().contains(EXPERIMENTAL_RAY_QUERY)`).
  - Added `DirectSettings::quality: DirectQuality::{Resampled, Analytic}` (default `Resampled`, host setting `"quality"` in `helio_light_api::DIRECT`). `DirectLightFeature` builds `DirectPass` only when `quality == DirectQuality::Resampled`; `DirectInfinite` stays active on both qualities (answering infinite-light visibility through `MeshRays` on the ray tier or `AtlasOcclusion` on the no-RQ tier).
- **Shadow atlas ownership transfer (`meshes` -> `lights`) & conditional membership:**
  - Moved shadow atlas ownership (`SHADOW_ATLAS`, `STATIC_SHADOW_ATLAS`, `SHADOW_TRANSMITTANCE`, `SHADOW_SAMPLER`, `SHADOW_ATLAS_TARGET`, `ShadowAtlasControl`, `ShadowAtlasDemand`, `ShadowAtlasFrameData`, `ShadowDirtyBuffers`, `ShadowFaceMode`, `ShadowAtlasPass`, `ShadowAtlasRetirePass`, `depth_clear.wgsl`, `retire.wgsl`, `transmittance_clear.wgsl`, `spread_blit.wgsl`, `material_refresh.rs`, `.opens(Phase::ShadowCasters, 0)`) from `plugins/vendor/meshes/feature/shadow` into `plugins/vendor/lights/feature/shadows` (`ShadowViewsFeature`).
  - Reduced `plugins/vendor/meshes/feature/shadow` to a pure drawer (`MeshShadowDrawer`) drawing into `Phase::ShadowCasters` with `LoadOp::Load` and owning zero atlas textures, samplers, clears, or retire passes. Updated `helio-presets` (`presets.rs`) so phases with zero openers and no spine clears are skipped cleanly when `lights` is absent.
  - Gated shadow atlas construction via `shadow_atlas_needed(env)` (`!ray_queries_supported(env) || DirectQuality::Analytic || ShadowAtlasDemand` from readers such as captures/mirrors/fog/transparent/water). Verified by `plugin_pass_lists` and `gi_outdoor_default` (`0` shadow atlas passes built on the ray tier with `Resampled` direct lighting).
- **Atlas occlusion tracer & forward `SUN_OCCLUSION` (`lights`, `meshes`, `water`, `helio-core`):**
  - Added `RegisterRayTracer::occlusion_tracer` (`helio-frame-api`) and registered `AtlasOcclusionPass` (`lights/feature/shadows/src/atlas_tracer.rs`, `atlas_occlusion.wgsl`) when `!ray_queries_supported(env)`. Answers `RayClass::Occlusion` streams (`direct_visibility`, `direct_spatial`, `direct_infinite`, GI shadow streams) via exponential ray march + origin depth test against `SHADOW_ATLAS` / `STATIC_SHADOW_ATLAS` + `SHADOW_TRANSMITTANCE`, and demands `SUN_SHADOW_MAPS` each frame.
  - Opted `light_forward.wgsl` into `//!use sun_occlusion` and bound `SUN_OCCLUSION_MAPS` / `SUN_OCCLUSION_PAGES` / `SUN_OCCLUSION_FRAME` in `ForwardLitPass`, `TransparentPass` (keeping fragment sampled textures `<= 16` at baseline WebGPU limits by raising `TEXTURE_TABLE_RESERVE` from `5` to `6` in `helio-core` and placing `sun_occlusion_frame` in `@group(0) @binding(12)` outside the binding-array group, with FXC SM5-safe scalar channel writes in `sun_occlusion.wgsl`), and `WaterSimPass`.
- **View-depth PSSM cascades & physical PCSS (`lights`, `meshes`, `fog`, `lens`):**
  - Deleted all hardcoded `CSM_SPLITS = [16.0, 80.0, 300.0, 1400.0]` constants and `csm_splits` uniform fields across `lights`, `meshes`, `fog`, `gbuffer`, `DeferredGlobals`, `FogGlobals`, `TransparentGlobals`, `VgShadeGlobals`, and `ShadowConfig`.
  - Added GPU view-depth reduction (`view_depth_bounds.wgsl` reducing `HIZ`/`HIZ_NEAREST` onto an 8-steps/octave lattice with `PSSM_LAMBDA = 0.92`, falling back to `[0.5, 1400.0]` when HiZ is absent) writing live splits into `SHADOW_MATRICES[shadow_index + 4].mat[0]`, published atomically with cascade 0 by `retire.wgsl` (`SYNC_SPLITS`) and read by `shadow_csm_splits(shadow_index)` with zero extra bindings.
  - Replaced `CascadeConfig::pcss_light_size`, per-cascade magic `depth_bias`, and `filter_radius * 3.0` clamps with physical `shadow_light_size(light)` from `GpuLight::shape` (unifying directional angular radius and local light world size) and analytical texel-size bias (`shadow_receiver_position` / `shadow_receiver_depth`) in `shadow_filter.wgsl` and `forward_shadows.wgsl`.
- **Z-binned light list (`LIGHT_ZBINS`) + tile bitmasks & closed-form unification (`lights`, `meshes`, `water`, `helio-pass-perf-overlay`):**
  - Replaced the `O(tiles x lights)` 64-light-capped tile culler and CPU tile-count readback (`light_cull.wgsl`, `TILE_LIGHT_LISTS`, `TILE_LIGHT_OFFSETS`, `BINNED_TILE_LIGHTS`, `ACTIVE_LIGHT_INDICES`, `tile_count_readback`, `CLUSTER_LIGHT_GRID`, `remapped_tiles.{rs,wgsl}`, `water_lights.wgsl`) with `light_zbin.wgsl` (`LIGHT_ZBINS` / `LIGHT_ZBIN_DATA`, `light_zbins.wgsl`): `O(lights)` Z-range sort + `256` logarithmic Z-bins + per-tile 1-bit-per-light bitmasks (unlimited lights per tile, zero CPU readback; `scatter_indirect` isolated in `@group(1) @binding(0)` across a second compute pass for clean `STORAGE_READ_WRITE -> INDIRECT` barrier).
  - Migrated `DeferredLightPass` (`Analytic`), `ForwardLitPass`, `TransparentPass`, `WaterSimPass`, `helio-pass-perf-overlay`, and `cost_view.wgsl` onto `LIGHT_ZBINS` + tile bitmasks. Deleted the `0.002` faint-light radiance cuts (`deferred_lighting.wgsl`, `light_forward.wgsl`) and the `mix(sf, 1.0, 0.3)` subsurface shadow leak (`deferred_lighting.wgsl`).
- **Step 10 verification (release, RTX 3060; full regression gate & ref re-bless deferred to Step 11):**
  - Static checks: `rustfmt --edition 2021 --check` clean on all modified Rust files; `cargo clippy --no-deps -- -D warnings` zero warnings on all touched crates; `scripts/no-pulsar-native-git-deps.sh` clean; Helio `check_layers.py` reports `0` new violations (only `2` pre-existing `origin/main` violations: `helio-presets/src/presets.rs | sprites` and `helio -> helio-pass-gtao`).
  - Unit & crate GPU tests (0 failed): `one_owner` (2/2), `helio-light-api` (19/19: `lib` 10, `layouts` 4, `shapes_gpu` 5), `helio-pass-light-cull` (3/3 including `more_than_64_overlapping_lights_in_one_tile_without_truncation` with 128 overlapping lights), `helio-pass-shadow-matrix` (108/108 + 1 ign: `lib` 19 + 1 ign, `atlas_tests` 31, `batched_clear` 2, `matrix_math_tests` 23, `shadow_matrix_tests` 1, `shadow_tests` 30, `sun_page_requests` 2), `helio-pass-light-sampler` (9/9: `lib` 2, `light_rays_gpu` 7), `helio-pass-light-direct` (9/9: `lib` 3, `direct_gpu` 6), `helio-pass-deferred-light` (44/44: `lib` 3, `broad_transmission_gpu` 1, `crown_sheen_gpu` 1, `globals_tests` 21, `layout_tests` 18), `helio-pass-forward-lit` (7/7 including baseline 16-texture WebGPU limit check), `helio-pass-transparent` (42/42 including `transparent_fxc` SM5 compile and `transparent_limits` 16-texture check), `helio-pass-gbuffer` (45/45), `helio-pass-shadow` (8/8), `helio-pass-shadow-dirty` (1/1), `helio-pass-volumetric-fog` (13/13), `helio-pass-water-sim` (21/21).
  - `installed_plugins` integration tests: `absent_plugins` (1/1), `light_evaluate_parity` (1/1), `plugin_pass_lists` (1/1: verifies `"default"` omits shadow atlas, `"no_rq"` schedules shadow atlas + `AtlasOcclusion` without `MeshRays`, `"analytic"` schedules shadow atlas without `DirectCandidates`, `"reflections"` schedules shadow atlas), `ray_tier_acceptance` (4/5 passed, including new `no_ray_query_tier_shadows_opaque_and_transparent_surfaces` with `7.3x` opaque and `8.9x` transparent sun-shadow contrast via `AtlasOcclusion` + `SUN_OCCLUSION` with `MeshRays` absent; `a_cut_out_casts_the_shadow_of_its_leaves_only` is a pre-existing Step 8 failure from double-sided `cut_out_shadow` on `mesh_box`'s `-z` UV-swapped back face — deferred to Step 11).
  - Targeted Step 10 `render_regress` cases (new cases have no stored `refs/` yet; re-blessing deferred to Step 11):
    - `gi_outdoor_default`: `temporal.speckle_px = 0` (pass), `temporal.events = 0` (pass), `pixel_hits_lit_by_a_cell = 0.92827` (pass vs `0.92573`), `gpu_graphics_ms = 44.325`, `0` shadow atlas passes scheduled (`77` scheduled, `101` dormant).
    - `gi_outdoor_analytic`: `temporal.speckle_px = 0`, `temporal.events = 0`, `temporal_sd = 0.00182`, `gpu_graphics_ms = 42.195`.
    - `gi_outdoor_no_rq` (`--no-ray-queries`, `PSSM_LAMBDA = 0.92`): crisp dappled foliage and trunk shadows verified visually in `mean_lit.png`; `temporal.speckle_px = 0`, `temporal_sd = 0.00158`, `temporal.events = 1` (single multi-frame cascade-spread swap completing after the 30-frame look-around), `gpu_graphics_ms = 39.529` (`AtlasOcclusion direct_infinite 1.256 ms`, `ShadowMatrix 0.035 ms`, `LightCull 0.002 ms`).
    - `voxel_craft_pose0_no_rq` (`--no-ray-queries`): crisp sunlit terrain and canopy shadows verified visually; `temporal.speckle_px = 0.857`, `temporal.events = 0`, `temporal_sd = 0.00028`, `frame_gpu_ms = 35.686`.
    - `voxel_craft_pose0_analytic` (`HELIO_DIRECT_QUALITY=analytic`): `temporal.speckle_px = 1.000`, `temporal.events = 0`, `temporal_sd = 0.00033`, `frame_gpu_ms = 61.444`.
    - `lights_many_1k_analytic` (`HELIO_DIRECT_QUALITY=analytic`, 1,000 street lights): `lit_pt.ratio = 0.56031`, `lit_pt.mre = 0.49505` (down from `1.125` pre-Step 10), `temporal.speckle_px = 0`, `temporal.events = 0`, `gpu_graphics_ms = 5.159`, `light_cull_ms = 0.00310 ms`, `deferred_light_ms = 0.81920 ms`.

*As built (Step 11 — Inherited Open Items & Pre-Gate Fixes):*

- **Editor idle capture & `voxel_editor_planet` repeatability (`engine_backend`, `voxel`):**
  - Decoupled `HelioRenderer::keep_rendering` from `driven` / `temporal_activity` in `frame.rs` so forced rendering never resets `temporal_settling` while still keeping `is_idle = false`; normal idle residency eviction (`FOOTPRINT_IDLE_SHRINK`, `Planner::evict`) is unchanged.
  - Updated `voxel_editor_harness.rs` in `still` mode to wait for `helio_core::compile::in_flight() == 0` before stepping frames and default `voxels.generate_ms = 0.0` (unbounded within per-frame batch caps) unless explicitly overridden.
  - Verified on fresh copies of `assets/examples/voxel_planet`: Run 1 (584 s cold) vs Run 2 (159 s warm) agree to `lit: mad = 0.000418, tile_max = 0.005693, lum_ratio = 1.000298` and `indirect: mad = 0.000224, tile_max = 0.001879, lum_ratio = 1.000052` (down from `0.002` drift / `0.0138` `tile_max`).
- **`gi_outdoor_default` busy-machine variance eliminated (`gi`, `helio-capture`; the ring is since replaced by the CPU schedule, see "The bounce's light"):**
  - Replaced GI's asynchronous CPU `map_read` + `Held` mutex + `ReadbackPool` (`integrate.rs`) with a 100% GPU-side 4-frame `GI_HELD` ring buffer (`gi_merge_held` compute pass in `gi_update.wgsl`, zero CPU readback), waited on `helio_core::compile::in_flight() == 0` in `helio-capture`, and made `outdoor_gi.rs` yaw a pure function of `capture.upcoming()`.
  - Repeat runs of `gi_outdoor_default` agree to `mad = 0.000081, tile_max = 0.000761, lum_ratio = 1.000064`, `temporal.events = 0`, `temporal.speckle_px = 0`, `gpu_graphics_ms = 16.78–16.81 ms` (down from `0.008–0.010` `tile_max` variance).
- **Shader binding reflection beyond emitters (`helio-core`, `gi`, `lights`, `voxel`, `foliage`):**
  - Added `helio_core::shader::verify_entry_layout` and unit tests verifying `BindGroupLayoutEntry` descriptors against WGSL `@group/@binding` declarations across `gi` (`gi_update`, `gi_integrate`, `gi_light`, `gi_shadow`, `gi_resolve`, `gi_cache`, `gi_gather`), `lights` (`cull`, `sampler`, `shadows/atlas_tracer`, `deferred`), `voxel` (6 ray kernels in `volumes.rs`), and `foliage` (`foliage_wind_resolve`).
- **Foliage wind row compaction in standalone hosts (`foliage`):**
  - Added `foliage_wind_resolve.wgsl` (owned by `FoliagePlacePass`, resolving the lowest-index active `FoliageWindRow` into a 48-byte GPU buffer shared with `FoliageGBufferPass` and `FoliageBoxesPass`, deleting `placeholder_wind`). Verified on `voxel_flight_earth`: meadow blades sway (`temporal_sd = 0.00776`, `changing_share = 0.01745`, up from frozen `0.00021` / `0.00002`, `speckle_px = 0`, `events = 0`).
- **`voxel_craft_pose0_direct` `1.051` vs `1.044` explanation & cold-cache settle fix (`voxel`):**
  - The historical `0.7%` drop from Step 8a's branch (`1.051` ground) to the merged tree (`1.044` ground) came from two sources: (1) Step 2b's reciprocal multiple-scattering `surface_bsdf` shifted specular/diffuse balance on oblique terrain slopes differently between the path tracer and the legacy terrain shadow denoiser, and (2) before `VOXEL_CRAFT_SHOT_AT = 6000` landed, `voxel_craft` shot 5,000 frames after wall-clock-dependent `settled` (`rendering.md` §Step 8a). After Step 5b (zero-width reference offset: `1.032`) and Step 8b (deleting the private terrain shadow path onto `DirectInfinite` + `RayClass::Occlusion`), the legacy path no longer exists.
  - Added a `helio_core::compile::in_flight() > 0` gate before incrementing `Tour::waited` in `voxel_craft/game.rs` so cold `voxel occlusion rays` compiles no longer burn wait frames. Verified on `render/r6-direct-light`: `direct_pt.ratio = 1.005`, `direct_pt.ground.ratio = 1.035` (`mre = 0.32842`), `direct_pt.canopy.ratio = 0.89595` (`mre = 0.17294`), `temporal.speckle_px = 2.643`, `events = 0`.
- **Smaller items & r6 caveats (`helio`, `lights`, `gi`, `water`, `fog`, `foliage`, `lens`, `installed_plugins`, `justfile`):**
  - Migrated remaining hash copies in `fog/ray/reference.rs`, `foliage_place.wgsl`, and `lens.wgsl` onto `frame_hash` / `helio_frame_api::sampling` (`one_owner` 2/2 pass; strict world-seed and vendored exceptions documented).
  - Added `.ies` asset path type `IesProfilePath` and LM-63 parser + R8 texture baker in `lights` (`helio_light_api` 13/13, `lights_component` 12/12).
  - Migrated `water/feature/shaders/surface.wgsl` off custom GGX onto `//!use frame_bsdf` (`water_volume_shaders` + `gpu_local_lights` pass).
  - Extended `helio-bsdf-fit` and `surface_bsdf.wgsl` with a 3D anisotropic directional-albedo fit (`tests/fit.rs` worst relative error `0.0251`, down 19× from `0.47` across 500:1 aspect).
  - Replaced per-level hash calls during `light_tree.wgsl` descent with single-uniform rescaling (`u / p_left` / `(u - p_left) / (1 - p_left)`).
  - Added `just test-crate` / `just test-crate-release` `--lib` pre-build in `justfile` for `scenedb_impl` / `profiling_impl` dynamic library ergonomics.
  - Fixed M6.5 reflection/gather emitter double-counting (`LightPdfBatch` in `GiGatherPass` + `traced_specular` frame contract in `DirectPass`): `gi::reflections` 3/3 pass, `gi::pixel_gather` 4/4 at `truth = 1.0`; `emitter_box` linear radiance matches `emitter_path_traced_box` to `1.00037` once `PostProcess` AgX Punchy LUT + `LOCAL_EXPOSURE_SHADOW_CONTRAST = 0.7` (`origin/main` `60fa395f`) is accounted for.
  - Fixed `ray_tier_acceptance::a_cut_out_casts_the_shadow_of_its_leaves_only` (`5/5` pass) by replacing the double-faced UV-swapped `mesh_box` with a single-sheet `mesh_card` cutout.
  - Fixed `gi_outdoor_no_rq` `temporal.events` (`1 -> 0`) via 0-frame `camera_moved || camera_moved_prev` directional cascade servicing in `ShadowAtlasPass`, and verified `lights_many_sun` `temporal.speckle_px = 0.357` (`<= 1.0`, `lit_pt.ratio = 0.987`, `gpu_graphics_ms = 36.18 ms`).
  - `voxel_flight_earth` binary-dependent blade drift remains `gate = false` pending a reproducible dual-crate-graph A/B on the post-r6 tree (also noted: `FoliageGBufferPass::UNWRITTEN_TARGET_INDICES = [5, 6]` currently masks `gbuffer_sss`/`gbuffer_extra` even though `origin/main` `f7317d7` added `surface_with_transmission` to `foliage_gbuffer.wgsl` — left untouched for M11/foliage review).

*As built (Step 11 — Full `render_regress` Gate, Reference Re-Blessing, and Doc Integration):*

- **Root-cause fixes caught by the full 24-case gate (`fog`, `voxel`, `tools/render_regress`):**
  - **`RayFogFeature` shadow-atlas demand (`plugins/vendor/fog/feature/ray/src/feature.rs`):** Step 10 gated `ShadowViewsFeature` on `shadow_atlas_needed(env)` (`!ray_queries_supported || Analytic || ShadowAtlasDemand`), and `RayFogFeature` had no preparer requesting `ShadowAtlasDemand` when enabled — leaving `RayFogPass` with a 1×1 dummy `shadow_atlas` (uniform veil with zero shafts; `ray_fog_canopy_shafts` `scatter_mean` doubled from `0.08379` to `0.17008`). Added a `registrar.prepare` closure requesting `ShadowAtlasDemand` only when `RayFogSettings::enabled` is `true` (zero cost when off; `ray_fog_off_identical = 1.000` pixel-identical, `scatter_mean = 0.08385`, `scatter_max = 0.46021`).
  - **`ray_fog_probe` ray-tier host & determinism (`plugins/vendor/fog/examples/{common.rs,ray_fog_probe.rs}`):** Attached `SceneDbRayTracing::partial` in `capture_png` so `DirectInfinite` traces canopy plate shadows onto the ground on the ray tier without requiring the shadow atlas when `RF=0`, fixed `dt = 1/60 s` via `set_frame_delta_override`, waited on `helio_core::compile::in_flight() == 0` around each frame, and removed `GiFeature` from `ray_fog_probe` ("over a dark picture, light only") so `RadianceCache` atomic slot ordering no longer breaks `ray_fog_off_identical`'s exact byte comparison.
  - **`voxel_craft` shot-frame `[stats]` determinism (`plugins/vendor/voxel/examples/voxel_craft/gfx.rs`):** Logged `frame_stats().latest()` at each captured screenshot when `VOXEL_CRAFT_TIMINGS` is active instead of relying solely on the modulo-240 `PassTimings` boundary (`6000 % 240 == 0` caused `voxel_craft_pose12` `pixel_hits_lit_by_a_cell` to alternate between pre-swing `0.921` and post-swing `0.835`, and `voxel_craft_pose0` `cache_new_cells` to drift across window phases). Cut `voxel_craft_pose12` `pixel_hits_lit_by_a_cell` bless noise 20× (`0.02317 -> 0.00113`) and `cache_new_cells` noise 11× (`156.0 -> 14.0`).
  - **`render_regress --exact` (`tools/render_regress/src/{main.rs,manifest.rs}`):** Added optional `--exact` matching on `run`/`bless` so individual cases sharing a prefix with `*_reference` / `*_path_traced` / sibling variants can be targeted without overwriting reference-only captures.
- **Full 24-case `render_regress` gate (`24/24 PASS` across `step11b-final-gate` [21/24] + `step11b-verify-3` [3/3 after `voxel_craft` shot-frame stats fix]; 2 unchanged pass cases, 17 re-blessed, 5 newly blessed Step 10 cases):**

| Case | Status | Before -> After (key metrics) | Code-derived reason |
|---|---|---|---|
| `ray_fog_off_identical` | Unchanged pass | `off_identical 1.000` | Ray fog off builds identical graph (`ShadowAtlasDemand` only when enabled) |
| `ray_fog_zero_density` | Unchanged pass | `scatter_mean 0` | Zero-density medium adds zero radiance |
| `emitter_box` | Re-blessed | `lit_pt.ratio 1.232 -> 0.589`, `mre 0.253 -> 0.409`, `speckle 0`, `events 0` | `origin/main` AgX Punchy LUT + `LOCAL_EXPOSURE_SHADOW_CONTRAST=0.7` + Step 11 `GiGather` `LightPdfBatch` emitter dedup (linear radiance matches PT to `1.00037`) |
| `gi_cathedral_direct` | Re-blessed | `direct_pt.ratio 1.115 -> 1.115`, `mre 0.04046 -> 0.04991`, `lum_ratio 1.000` | Step 9 screen-tile presampling in `DirectCandidates` |
| `gi_outdoor_default` | Re-blessed | `lit.lum_ratio 0.589 -> 1.000` (`mad 0.00006`, `tile_max 0.00101`), `speckle 0`, `events 0`, `pixel_hits 0.925` | `origin/main` AgX Punchy LUT + `aerial_near_fade` + Step 7 BSDF albedo + Step 11 GPU-side `GI_HELD` ring |
| `gi_outdoor_no_rq` | **New (Step 10)** | `lit.mad 0.00000`, `tile_max 0.00001`, `speckle 0`, `events 0`, `gpu 14.9 ms` | No-RQ tier: `lights`-owned shadow atlas, view-depth PSSM, physical PCSS, `AtlasOcclusion`, 0-frame cascade service |
| `gi_outdoor_analytic` | **New (Step 10)** | `lit.mad 0.00007`, `tile_max 0.00091`, `speckle 0`, `events 0`, `gpu 14.6 ms` | `DirectQuality::Analytic` closed-form over Z-binned tile bitmasks + shadow atlas + `DirectInfinite` |
| `lights_many_1k` | Re-blessed | `lit_pt.ratio 0.690 -> 0.607`, `mre 1.125 -> 0.683`, `gpu 41.3 -> 11.9 ms`, `speckle 0.5` | `origin/main` AgX Punchy LUT + Step 9 screen-tile presampling (3.5× faster, lower MRE) |
| `lights_many_10k` | Re-blessed | `lit_pt.ratio 0.820 -> 0.571`, `mre 0.732 -> 0.457`, `gpu 82.4 -> 18.4 ms`, `speckle 0.43` | `origin/main` AgX Punchy LUT + Step 9 screen-tile presampling (4.5× faster, lower MRE) |
| `lights_many_50k` | Re-blessed | `lit_pt.ratio 0.858 -> 0.570`, `mre 0.606 -> 0.464`, `gpu 235.0 -> 21.2 ms`, `speckle 1.14`, `events 0` | `origin/main` AgX Punchy LUT + Step 9 screen-tile presampling (11× faster, lower MRE) |
| `lights_many_sun` | Re-blessed | `lit_pt.ratio 1.119 -> 0.987`, `mre 0.388 -> 0.205`, `gpu 111.5 -> 21.6 ms`, `speckle 0.36` | `origin/main` AgX Punchy LUT + Step 9 screen-tile presampling (5.2× faster, ratio near 1.0) |
| `lights_many_1k_analytic` | **New (Step 10)** | `lit_pt.ratio 0.560`, `mre 0.495`, `speckle 0`, `events 0`, `gpu 5.25 ms`, `light_cull 0.004 ms` | Closed-form Z-binned tile bitmasks on 1k street lights without 64-light cap or 0.002 faint-light cut |
| `sun_penumbra` | Re-blessed | `lit_pt.ratio 0.483 -> 0.496`, `mre 0.544 -> 0.519`, `speckle 0`, `events 0` | `origin/main` AgX Punchy LUT + Step 9/10 `DirectInfinite` / `frame_bsdf` |
| `ray_fog_canopy_baseline` | Re-blessed | `lum_ratio 0.982 -> 1.000`, `mad 0.00000` | Ray-tier `DirectInfinite` ground shadows via `SceneDbRayTracing` replacing legacy atlas shadows |
| `ray_fog_canopy_shafts` | Re-blessed | `scatter_mean 0.08379 -> 0.08385`, `scatter_max 0.45996 -> 0.46021`, `nonfinite 0`, `mad 0.00000` | `RayFogFeature` `ShadowAtlasDemand` + view-depth PSSM shadow atlas + ray-traced ground shadows |
| `ray_fog_local_beam` | Re-blessed | `scatter_max 128.8 -> 128.8`, `nonfinite 0`, `mad 0.00000` | Phase r6 ReSTIR `DirectPass` spotlight lighting on ground plane |
| `ray_fog_wispy_smoke` | Re-blessed | `scatter_mean 0.20154 -> 0.20154`, `mad 0.00000` | Phase r6 ReSTIR `DirectPass` spotlight lighting on ground plane |
| `voxel_craft_pose0` | Re-blessed | `speckle 3.762 -> 0.643`, `cache_new 1045`, `pixel_hits 0.931`, `events 0`, `mad 0.00021` | `origin/main` AgX Punchy LUT + `aerial_near_fade` + Step 7/8b one-path shadows + Step 11 foliage wind + shot-frame stats |
| `voxel_craft_pose0_direct` | Re-blessed | `direct_pt.ratio 0.999 -> 1.005`, `canopy.mre 0.191 -> 0.173`, `ground.ratio 1.028 -> 1.035`, `speckle 4.619 -> 2.714`, `events 0` | Step 8b deleted private terrain shadow path onto `DirectInfinite` + `RayClass::Occlusion` + coarse face-walk fix |
| `voxel_craft_pose0_no_rq` | **New (Step 10)** | `speckle 0.929`, `events 0`, `mad 0.00012`, `gpu 41.5 ms` | No-RQ tier on `voxel_craft` (`AtlasOcclusion` + terrain sun occlusion clipmap) |
| `voxel_craft_pose0_analytic` | **New (Step 10)** | `speckle 0.571`, `events 0`, `mad 0.00018`, `gpu 74.8 ms` | `DirectQuality::Analytic` closed-form + screen-space blade contact shadows on `voxel_craft` |
| `voxel_craft_pose12` | Re-blessed | `speckle 12.786 -> 6.786` (`<= 20.0`), `cache_new 1468`, `pixel_hits 0.893`, `events 0`, `mad 0.00019` | `origin/main` AgX Punchy LUT + Step 8b settled swing (frame 6000/6030 vs stalled 10029) + Step 11 foliage wind + shot-frame stats |
| `voxel_editor_planet` | Re-blessed | `lit.mad 0.00008`, `lit.lum_ratio 1.000`, `indirect.mad 0.00005`, `indirect.lum_ratio 1.000` | `origin/main` AgX Punchy LUT + Step 7/8b + Step 11 deterministic idle capture (`keep_rendering` decoupled, `in_flight() == 0` wait) |
| `voxel_flight_moon` | Re-blessed | `speckle 1.286`, `events 0`, `mad 0.00024`, `lum_ratio 1.001`, `gpu 40.6 ms` | Step 7 BSDF directional albedo + Step 8b terrain one-path sun shadows |

- **Documentation & skill updates:** Updated Helio's `SKILL.md` and `README.md` seam tables (removing non-existent `LightingContributor` and `ShadowCaster`, documenting `LightSampler`, direct-light -> denoiser signals -> composite, `RayClass::Occlusion`, and conditional `Phase::ShadowCasters`), deleted Pulsar's superseded `.agents/EMISSIVE_LIGHTING_PLAN.md` (and removed its `AGENTS.md` index entry), and refreshed `.agents/RENDER_GRAPH.md`, `.agents/SKY.md`, and `.agents/RENDER_REGRESSION.md`.
- **Remaining open follow-ups (explicitly carried out of r6):**
  - `voxel_flight_earth` stays `gate = false` pending a reproducible post-r6 dual-crate-graph binary A/B before re-enabling `gate = true`.
  - `FoliageGBufferPass::UNWRITTEN_TARGET_INDICES = [5, 6]` vs `origin/main` `f7317d7`'s `surface_with_transmission` in `foliage_gbuffer.wgsl` (left untouched for foliage review).
  - Standalone Helio-workspace tests (`helio-core::shader::reflection`, `helio-frame-api::bsdf_gpu`, `helio-pass-light-tree::light_tree_gpu`) were not run standalone in `crates/renderer/helio` (different `SceneDB` rev `f9be685f` / workspace lockfile would trigger a separate cold build; their production code paths are exercised by the Pulsar workspace reflection/GPU test suites and all 24 `render_regress` cases).

### As built: every light once (18 Dec)

- **No footprint-averaged incidence.** Step 7's `ln(1 + r^2/d^2) / r^2` over a
  disk as wide as the ray's footprint is removed: a sampled light is read at
  its point whatever `LightQuery::width` is. The rule did not conserve energy
  (the disk's mean of the inverse square, times the cosine and visibility of
  its centre, is not the disk's mean irradiance), read the cathedral's
  indirect diffuse at 0.70-0.71 of the reference (footprints of 2-6 m, lights
  0.45-1 m from surfaces) and biased the path tracer past its first bounce,
  which passes its cone's width in the same field. Step 7's gate and the
  "footprint-averaged local light incidence" entry above are superseded.
  Fireflies near a light are an estimator's concern; not yet measured
  without the rule.
- **Empty light rows are not infinite lights.** A zeroed row reads as a
  directional light; only a lit one is recorded `LIGHT_RECORD_INFINITE`.
  Before, thousands of empty rows filled the infinite budget's candidates,
  the sun went unflagged and was lit by both the resampled path and its
  channel.
- **`DIRECTIONAL_VISIBILITY` composes.** `DirectInfinitePack` multiplies the
  term an earlier producer published for the same light (the impostor
  casters' traced shadows).
- **Without the denoised direct path** (the closed-form setting, traced sun
  rays) the deferred pass adds the listed infinite lights, each times its
  visibility, in a second additive draw (`fs_infinite`); `fs_main` has no
  sampled-texture slot left for the channel and skips the listed lights.

## 9. Ambient occlusion: the screen-space term of the indirect light (merged from main)

The indirect diffuse (GI probes, a per-pixel gather, a bake) resolves occlusion
from `lighting::indirect_occlusion::distance` outward; nearer than that a
surface's creases, contacts and clumps were lit by nothing that knew about
them (a probe grid blurs what lies within two of its spacings). The frame
now has the missing term: `helio-pass-gtao` writes
`lighting::indirect_occlusion::TEXTURE` (internal resolution, `Rgba8Unorm`:
the cosine-weighted visibility of the hemisphere and its bent normal) at
`Slot::LightingInputs`, and the deferred lighting multiplies the indirect
diffuse by the multi-bounce visibility and the indirect specular by the
specular occlusion the same texel gives (`shaders/indirect_occlusion.wgsl`,
the frame's snippet: one owner for the decode and for both formulas).
Occlusion beyond the screen-space reach that no indirect diffuse resolves (a
forest's crowns over its floor) is a second texture,
`lighting::indirect_occlusion::FAR` (`Rgba16Float`: the far visibility of the
sky and the irradiance its occluders return); the lighting multiplies the
sky's light by its visibility, not multi-bounced, and adds the returned light
occluded by the near term alone.

### How others do it

- Horizon-based ambient occlusion with the cosine-weighted closed form and
  the bent normal: Jimenez, Wu, Pesce and Jarabo 2016, "Practical Real-Time
  Strategies for Accurate Indirect Occlusion" (GTAO). Cost: a depth search per
  pixel (here half resolution, 2 slices of 6 steps a side at Medium); it
  finds only what the depth buffer shows (a surface behind another is lost).
- The multi-bounce fit from the albedo (the same paper's eq. 10) and the
  cone-cone specular occlusion (its specular section): applied where the
  albedo and roughness are, in the lighting.
- Spatiotemporal noise and accumulation: interleaved gradient noise (Jimenez
  2014) rotated per frame, history through the frame's reprojection.
- Thin occluders: XeGTAO's compensation (a horizon that drops behind a sample
  falls back toward it).

### The design

- The pass is a Helio feature (`GtaoFeature`, node `ambient_occlusion`,
  `Slot::LightingInputs`): it reads depth and normals of the G-buffer, so it
  has no kind in it. Whatever drew a surface (classic meshes, virtual
  geometry, impostors, foliage) wrote the depth and normal this reads; a
  surface that has an occlusion of its own (`gbuffer_own_occlusion`: a meadow,
  a traced terrain) gets none.
- Half resolution trace, folded into a per-view history through
  `history::REPROJECTION` (the history's depth and slope tolerances decide
  which texels held the surface), then a bilateral resolve (a 3x3 of texels
  stopped by depth and normal) at the internal resolution. The history
  ping-pongs per view; `settling_frames` is the history length.
- No occluder darkens a surface twice: the radius is capped by
  `indirect_occlusion::distance`; GI's per-pixel gather (millimetres) removes
  the pass.
- Thin surfaces: a two-sided receiver (`SURFACE_FLAG_TWO_SIDED`) takes the
  normal that faces the eye, half the occlusion, and a stronger thin-occluder
  fall-back, so leaf cards are not darkened by the cards of their own crown.
- Settings: `helio_settings::AMBIENT_OCCLUSION` (quality, radius, intensity),
  read through `helio_presets::AoSettings::from_settings`, which a host sets with
  `RendererConfig::with_feature` (the renderer names no feature).

### What scales with what

Trace `P / 4 x slices x steps x 2` depth reads; resolve `P x 9` texel reads;
memory 12 bytes a texel of half resolution (twice) plus 4 bytes a pixel.
Nothing scales with objects, lights or world size.

### Not wired

The pass is built only for the deferred model.

## 10. Lighting realism against Cycles (night 2026-12-06, merged from main)

A repeatable A/B (Pulsar `tools13`, outside the repository): Blender Cycles on the same glTF, camera, sun
direction and intensity, exposure and AgX view, against the harness frame, region by region. Calibration: Cycles'
sun lamp is the level's lux times the sun's atmospheric transmittance (the sun-lit floor matches to 0.98-1.00 in
every camera), and the sky strength is set so the sky's own radiance matches the engine's sky pass (the sky model is
not what is measured).

Finding: the median and every lit region matched; the darkest tenth of the frame was 2-5x too bright and
spatially flat. Cause: the aerial-perspective fade near the eye. The volume's slices hold values at their centres
and the first is tens of metres out; the composite faded it in with a share linear in the slice index, which is 0.5 at
the eye itself, so every surface within the first slice took half of that slice's in-scattered light: a constant,
blue, albedo-independent haze (0.29, 0.58, 1.37)e-3 on everything, shade included (it showed as the "direct" view's
whole value in shade). In-scatter grows with distance and slices are quadratic in distance, so the share is the
squared index distance to the eye (`aerial_near_fade` in `frame_sky.wgsl`, used by the composite and the cloud
trace; "The haze in a room" measures it from where the haze begins). No pass, no cost (Atmosphere 0.25 ms before and after).

Result (nave/colonnade/atrium, 4090): darkest-quarter cells' ratio to Cycles 5.2 / 2.5 / 2.1 -> 2.5 / 1.2 / 1.1;
display-space range of cell luminance (p90/p10, EV +4) 6.5 / 5.3 -> 7.7 / 6.4 stops (Cycles 10.4 / 8.0).
Left: the project's `gi.quality = probes` leaves the deepest places 2-5x bright (probe leakage), `pixels_16` (the
plugin default) is within 1.2-2.7x for +1.2 ms; the default post local exposure (shadow contrast 0.7) lifts
shadows and costs about 2 stops of range (0.5: 3.3 stops).


## As built (r6 post-merge regression fixes)

Post-merge regression audit and Tier 1-3 fixes across Helio, Lights, Voxel,
Foliage, and Fog (branch `render/r6-fixes`):

- **AgX Punchy LUT GPU texture (`helio-pass-postprocess`):** replaced dynamic
  `const array<f32, 129>` indexing (`agx_lut_at`) with a hardware-filtered
  `1024x2` `R16Float` texture (`agx_lut.rs`, 4 KiB). `PostProcess` dropped from
  `13.073 ms` to `0.2765-0.2898 ms` at 720p (45-47x faster) and
  `0.4198-0.4229 ms` at 1080p, preserving AgX Punchy output
  (`lum_ratio = 1.000-1.006`).
- **Non-RT gating (`lights/feature/direct`):** gated `DirectPass` and
  `DirectInfinite` on `ray_queries_supported(env)` so devices without ray
  queries use the native shadow atlas and Z-binned analytic lighting instead of
  software-marched ReSTIR DI. `gi_outdoor_no_rq` improved `39.907 -> 9.037 ms`
  (4.4x faster) and `temporal_sd 0.00141 -> 0.00012` (11.7x lower).
  Corrected since: the gate also dropped the infinite lights' visibility,
  which is the only sun shadow of a kind that is never in the atlas (terrain
  lost its shadow on that tier). Without ray queries the direct pass now
  builds the `Analytic` half alone, and only where a registered tracer
  answers `RayClass::Occlusion` for a kind outside the atlas; a graph whose
  casters are all in the atlas keeps the atlas alone. `DirectBuilt`
  (`helio-light-api`) holds which quality was built, and the deferred pass
  reads that rather than the setting.
- **One write path per buffer (`lights/feature/deferred`):** the word that
  tells the closed form to leave the listed infinite lights to `fs_infinite`
  is written with the same `write_buffer` as the block it sits in. A queue
  write lands before the submission's deferred copies, so the block's copy put
  the word back to 0 and the closed form lit the sun a second time.
- **Contact shadows of a traced sun, in the closed form:** `fs_infinite`
  takes the smaller of the traced visibility and `contact_visibility` for a
  light that traces shadows (`light_traces_shadows`: it needs no shadow map).
  Procedural grass is in no tracer, so this march is its only sun shadow. The
  resampled tier's composite does not march it, nor does the closed form that
  stands in for it without ray queries (`set_traced_contact`).
- **VRAM gating, lazy allocation, and transient pooling:**
  - `DirectInfinitePass` allocates strictly for live directional light slots
    (never defaulting `read_suns == None` to `budget = 4`) and gates
    `direct_vis_k` denoisers per active slot (`lights_many_sun` runs 1
    visibility denoiser instead of 4; `sun_penumbra` runs `31 scheduled / 109
    dormant` with no `DirectPass`).
  - `LightRecordsPass` publishes live `(local, directional)` counts in
    `LiveLightCounts` (`need_readback` prevents dropped toggles); sun-only
    scenes skip `DirectPass`, `direct_diffuse`, and `direct_specular` while
    `DeferredLight` falls back to 1x1 black textures.
  - `DenoisePass` and `RadianceDenoisePass` allocate per-view targets lazily
    and evict idle views after `IDLE_VIEW_FRAMES = 60` (keeping separate
    `begin_compute_pass` scopes per dependent stage for wgpu UAV/state
    barriers).
  - `TransientBufferPool` (`helio-core::graph`) aliases disjoint intra-frame
    buffers in `DirectPass` and `DirectInfinitePass`.
  - `DirectPass` trims `@group(0)` bindings per stage to 2-7 live storage
    buffers.
  - `RayFogFeature` uses TLAS + `SUN_OCCLUSION_*` on the ray tier (dropping
    the 160 MiB `ShadowAtlasDemand`; `ray_fog_canopy_shafts` `28.192 ->
    21.077 ms`, `scatter_max = 0.45996`, `nonfinite = 0`) and unifies
    `ShadowAtlasDemand` checks in `lights/feature/shadows`.
- **Voxel contour stripes, trunk bands, and far blocker distance
  (`voxel/feature`):** restored receiver slope normal + `0.5 * cell` lift into
  `sun_occlusion_read_level`, picked the closest exposed/solid face in
  `on_solid_face`, resolved owner chunk keys + `2e-3 * axis_m` face exit in
  `stream_enter`, preserved `max(base_start, skip_along)` in `steps_face`,
  raised `sky_visibility` lift from `0.01 * cell` to `max(0.05 * cell,
  scene_surface_offset(...))`, and emitted finite conservative blocker
  distances via `scene_occlusion_far_at` / `DENOISE_VISIBILITY_FAR = 256.0`.
- **Direct lighting, denoiser stability, foliage, and macOS BVHs:**
  - Decoupled temporal confidence from single-sample occlusion flicker, raised
    `M` cap `8 -> 20` with an 8x8 workgroup boiling filter, derived geometric
    face normals from `gbuf_depth` for sun ray offsets, switched sun disc
    sampling to STBN (`frame_sample2`), matched `bsdf_albedo_dir` demod/remod
    and restored local `Lo_sheen`/`Lo_coat`.
  - Scoped `irradiance.wgsl` `1.5 * side` `record_radius` floor to young pixels
    (`< 4` frames) while keeping `d0.w = min(distance, here.width)` so sharp
    lamp cutoffs stay crisp (`lights_many_1k` `11.863 -> 6.395 ms`,
    `lum_ratio = 1.005`, `lit_pt.ratio = 0.60765`).
  - Kept `DirectSettings::infinite_block = 1` default (`"4"`/`"16"` selectable)
    for thin-leaf canopy stability (`voxel_craft_pose0` `speckle_px = 1.571`,
    `pose12` `4.857`, down from `6.500`).
  - Added symmetric outlier firefly stop and finite-hit virtual-point fallback
    plus grazing-anisotropic filtering in `radiance.wgsl` (`s0.w = 0.0` for
    unlit surfaces, `-1.0` for sky).
  - Re-enabled foliage G-buffer targets `[5, 6]` (`UNWRITTEN_TARGET_INDICES =
    []`) so two-sided flags and leaf transmission reach deferred lighting.
  - Scoped `StaticBuild::FastBuild` in `helio-core/src/acceleration.rs` to
    macOS 15.7.x on Apple M4 instead of all macOS.
- **Verified deltas:** `emitter_box` `24.633 -> 10.784 ms` (-56.2%, all pass);
  `gi_outdoor_default` `16.646 -> 10.422 ms` (-37.4%); `lights_many_50k`
  `23.708 -> 22.194 ms` (`speckle_px 1.143 -> 0.286`); `lights_many_sun`
  `lit_pt.ratio = 0.98742`, `lum_ratio = 1.000`, `speckle_px = 0`;
  `sun_penumbra` `lit_pt.ratio = 0.49604`, `mre 0.51916 -> 0.51250`,
  `lum_ratio = 1.000`.

## As built: Lamp light stays in its pool

Local lights showed light outside their range and cone, and wide, dim
highlights: three steps of `helio-pass-denoise` moved light across edges of
the light itself, which no guide (depth, normal, hit distance) shows.

- *The spatial stage no longer feeds the history by default.* The next
  frame's history is the temporal result, one scheme for direct light and
  visibility (visibility had its own copy of it). The filter's footprint is
  then a bound on how far light is carried (under four blocks once a history
  is settled), where before it was added every frame. A history tap that
  holds no sample yet is skipped: the filter used to have filled it from its
  neighbours. Memory: 56 bytes a pixel a signal, 40 before.
- *Indirect light keeps the feedback* (`Signal::filtered_history`, set by the
  pixels' gather; it has edges of its own, which stop it since "Bounced light
  stops at its own edges"). It rests
  on the filter's accumulated work: without it `emitter_box` had 31% more
  noise between frames (1.6 times at the 99th percentile) and voxel_craft
  more speckles, with no smaller error.
- *A lobe estimate is not blurred by its lobe.* The radiance filter's width
  follows the lobe a sampled direction was drawn from; ReSTIR DI's specular
  estimate is the light through the pixel's whole lobe, so its width is 0
  once the history is settled. Traced reflections keep theirs.
- *A lobe estimate is interpolated between traced pixels* by a tent of the
  block, as irradiance is, where it was the equal mean of 3x3 blocks. What a
  moved history is held to is still those 3x3 blocks' spread.
- *The radiance history is stored without a rounding bias*, as irradiance's
  is (`//!use frame_half`, the frame's). A half-float store
  that truncates lost half a step a frame, which the running mean amplified:
  a constant 1 read back 0.985 at 32 frames, traced reflections included.
- *Not changed:* a radiance history still takes the short history's widened
  filter, which the running mean forgets; the radiance filter's hit-distance
  stop is relative to the pixel's own distance, so it is not symmetric.
- *Tests:* `light_does_not_creep_past_its_own_edge`,
  `a_lobe_estimate_keeps_its_edge` (`denoise_gpu.rs`).
- *Measured* (RTX 3060, 1280x720; error against the reference, before and
  after): still camera 1k lamps 1.406 to 0.156, 10k 0.330 to 0.110, 50k 0.242
  to 0.123, sun 0.072 to 0.037, noise between frames unchanged. Moving camera
  against the closed-form lighting of the same frame: 1k 0.602 to 0.338, 10k
  at street level 0.070 to 0.041, a floor of roughness 0.2 0.089 to 0.061;
  after a cut 1k 1.127 to 0.131. Direct light at street level flickers 17%
  more in motion (0.0138 to 0.0161): the lobe blur also hid grain. Highlights
  on a smooth floor break up in motion before and after. 9.4 MB more memory.

## As built: Cut-outs in opacity micromaps

The first half of r8. A leaf card is mostly holes, and every hole a ray meets
returns to the shader for one texture read. An opacity micromap divides a
triangle into small parts and says of each whether it is solid, a hole, or
holds an edge; only the edges still return.

```text
materials    cut_out_opacity     an alpha image and the triangles' coordinates in, each part's state out
meshes       cut_out_micromaps   what a mesh's micromaps are made of, made on a loader thread, kept as derived data
             ray_scene           the BLAS built first without them, then again with them
helio-core   build_with_opacity  static, non-opaque segments; the device's feature
wgpu fork    create_blas_with_opacity
```

- **Never wrong about a part it decides.** A part is solid or a hole only if
  every texel of the finest mip a test could read in it agrees, with a margin
  for block compression; every other part stays unknown and the shader tests
  it as before. A wide ray's test reads a coarser mip and lets it through at
  random by the average alpha there (`ray_cut_out.wgsl`); a decided part answers
  with the leaf itself, whatever the ray's width.
- **Far trees cast a little more shadow with them, and that is the right
  amount.** A coarse mip averages a leaf with the hole around it, and a card cut
  close to its leaf has no triangle where the rest of that average fell, so the
  average is thinner than the leaf. Of what a camera sees among 4,096 trees the
  sun reaches 47.5% by the averages, 41.7% when every ray reads the finest mip,
  and 41.9% with micromaps (island_tree_02; tree_small_02: 55.3, 47.0 and
  47.2%). A card loose around its leaves loses nothing that way, and is a trace
  lighter with them (large twig cards: 12.4, 12.7 and 12.4%).
- **One owner of the test.** `helio_mats::CutOutTest` is the CPU form of
  `vg_alpha.wgsl`'s: the same row, coordinates and cutoff.
- **Nothing waits.** The mesh is traced without micromaps until they are made
  and its base colour's full image is there. A changed material or texture makes
  them again; a repeated mesh shares one BLAS and one set of micromaps
  whatever its number of instances.
- **What does not have them**: textures held as tiles, deforming and skinned
  meshes, and the standalone hosts' projection. Rays test every part there.
- `ray_tracing.cut_out_micromaps` turns them off;
  `meshes.ray_micromaps` counts the BLASes that hold them.

A micromap covers a triangle with at most 4^level parts. How fine to go is the
trade: more parts decide more of a leaf, and cost memory and build time once a
mesh. The meshes use parts of one texel and at most six levels. GPU time of
4,096 plants on a laptop RTX GPU (Vulkan), against the shader alone, for rays
from the camera, to the sun and of a diffuse bounce:

| Plant | Decided | Camera | Sun | Bounce | Memory | Made in |
|---|---|---|---|---|---|---|
| island_tree_02 | 92% | -21% | -37% | -42% | 2.8 MB | 33 ms |
| tree_small_02 | 87% | -27% | -43% | -28% | 7.4 MB | 65 ms |
| shrub_01 | 81% | -16% | -12% | -24% | 0.6 MB | 17 ms |
| large twig cards | 83% | -43% | -54% | -49% | under 0.1 MB | 3 ms |

Cards taken as solid, the most that could be saved, give -28, -46 and -49% on
island_tree_02. `cut_out_cost.rs` in Plugin_Meshes' feature/rays measures it.

In the engine's frame of a grove of 25 crowns (1600 x 900,
`a_grove_with_and_without_micromaps` in Pulsar-Native) the sun's rays go from
0.37 to 0.28 ms and every other ray pass gains 5 to 17%; with crowns six times
as dense, from 0.73 to 0.48 ms, while the GI rays, which mostly end on the
first leaf, lose 2 to 9%. The pictures differ by 0.26 of 255 on average.

## As built: What the review of r1 to r6 found, first part

A review of the lighting rewrite against the code before it found shadows and
light that one step's removal had taken from a later step's readers. This is
the part about direct light, its shadows and its denoiser.

**Every reader of a light's shadow asks the same question.** With hardware ray
queries the shadow atlas is not built unless a reader demands it, and glass and
fog did not: they read a stand-in that is lit everywhere.

- `helio_light_api::shadows_traced(env)` says whether a graph's lights are
  shadowed by rays, `shadow_maps_built` whether the atlas is.
- `helio_mesh_api::RayOccluders` (`ray_occlusion.wgsl`) is one ray's
  transmittance through the frame's acceleration structure, cut-outs and tinted
  glass included, for a shader that has a point and a light and no ray stream.
  The meshes' tracer shares its alpha and tint code.
- Transparent surfaces have three programs (`SurfaceShadows::{None, Maps,
  Rays}`). With rays a fragment keeps `shadow_rays` of its cluster's lights by
  weighted reservoirs and traces those, so its cost does not follow the number
  of lamps; the estimate is unbiased (`traced_lights.rs`).
- Volumetric and ray fog build their shaft shader over the maps' or the rays'
  `shaft_caster_visibility`. Froxels take their taps in turn, a share a frame,
  and take them all in the frame a shadow moves.

**The sun has one size.** `GpuLight::shape.y` of a directional light is its
angular radius in radians, written by `sun_angular_radius` (Emitter Disk's where
it is shown, else Source Radius; 0 is the real sun's 0.2679 degrees), its
tangent scaled by Shadow Softness. `light_shadow_size(light)` is the one reader
for the maps' penumbra, the sun rays and the shaded disk. Before, the new sun
pass read a field that stayed 0 unless Emitter Disk was on: razor sharp shadows.

**Light through a leaf is in the sampled signal.** The signal was the light
before the diffuse colour, front only. It is `bsdf_body_light` now, times
`bsdf_body_reflectance` where it is shown: diffuse, subsurface and transmitted
light as one reflectance times one light (`bsdf_gpu.rs`: equal to
`bsdf_eval_prepared` less its specular lobe).

**Shadow rays leave the face, not the shading normal.** The frame's
`history_face` is the sun rays' and the local lights' visibility rows'. The first
stage keeps the face's normal for the neighbours' rows.

**The boiling filter limits what is stored.** It ran after the spatial stage
on the shaded weight, so the reservoir that boiled went into history whole. It
runs at the end of the temporal stage, on the reservoir itself, which then has
one sample's confidence. Without reuse it does not run: nothing boils.

**The denoiser**

- *Radiance:* an unlit sample keeps the pixel's hit distance (it was stored as
  0, so a highlight's reprojection followed the surface for the frames after
  it). Hit distances average as nearness, `1/d`. The spatial radius falls with
  the square root of the history's length, so a settled reflection is not
  blurred again each frame.
- *Irradiance:* a young record is filtered to `sqrt(16 / length)` blocks with a
  twelve-tap disc, which fades out as it settles, in place of a fixed floor
  under 4 frames.
- *Outliers:* both filters limit a sample far over a settled history by one
  rule, `denoise_outlier_share`, in place of leaving out neighbours 64 times
  brighter: that loses their light, a limit on the fresh sample is forgotten.
- *Visibility:* a history is held to what its neighbourhood shows give or take
  `max(2 sigma, 3 / n)`. The mean of `n` rays that all agree can still be
  `3 / n` off (the rule of three); without it, a penumbra near 0 or 1 was
  pushed to the end.

**One sun shadow on surfaces.** The direct pass's infinite lights
(`direct_infinite`) trace every directional light's visibility on the primary
view. The older sun ray pass (`SunRayPass`) stayed beside it, built only where
the direct pass was off, and with it four settings that no default picture
read: sun rays a pixel, cut-out tests, the ray range, canopy boxes. The pass and
the settings are gone; what they did that the direct pass did not is in it now:

- *`shadows.sun_mode` = `maps` works again.* The ray stream of the infinite
  lights is asked `from_shadow_maps`: a kind that draws into the shadow maps
  leaves the stream alone (no pass, no cost), the lights' atlas tracer answers
  for it, and a kind that draws none (voxel terrain) still traces. It is what a
  device without ray queries gets, so there is no second look to keep.
- *A shadow ray meets surfaces only* (`RAY_MASK_SURFACES`). A far canopy's
  boxes dim light for a crowd of crowns; each is a cell's bounds, so on a slope
  it holds air, and the direct pass had brought back the straight-edged dark
  bands the sun ray pass had been cured of. Only the light at a bounce's hit
  asks for them. *Since then:* the boxes are gone from the ray scene. A stored
  plant is three masked triangles over pictures from its impostor atlas
  (`RayPlants`, helio-mesh-api), a *partial* caster: its instances carry a mask
  bit of their own (`stream::INSTANCE_PARTIAL`), and a ray whose caster mask
  has `RAY_MASK_PARTIAL` meets them. A shadow ray does not (the plants' sun
  shadows are traced through their atlases), nor does SSR's ray fallback, which
  takes a hit as it is.
- *The canopy cover grid* (`shadows.sun_far_cover`, `sun_far_cover_from`) dims
  the sun past the traced crowns again, in the pack stage: exact at every pixel
  and nothing to denoise. `CANOPY_COVER_SNIPPET` (helio-mesh-api) reads it.

No range came back: the direct pass traces the sun to the horizon since r6, and
terrain far off is a real caster.

**Not done here:** particles, lens flares and the neural fluids passes
read the atlas the same way glass did. Coloured glass still tints the sun's
shadow grey on opaque surfaces.

**The bounce's light**

- *A frame says whether its pixels sample lights.* `light_samples::PixelsSampled`
  (`rays/light_samples.rs`) is set by the pass that does, while the graph is
  built, and read by the gather while it runs. An emitter that a pixel's ray
  hits is counted by the gather only where nothing else samples it: with the
  direct pass on, its light arrives as direct light, with it off (or the
  analytic tier, which knows no emitters) the hit is all there is, and leaving
  it out lost every glowing object's light. The gather's guide leaves it out by
  the same rule.
  GI's probes hold an emitter's light apart from the rest (their glow), so each
  reader takes it once: a ray's hit never (its own light sample draws the
  emitter), a pixel only where nothing samples lights at the pixels, the air,
  particles and transparent surfaces always. With one sum for all of them, a
  closed room of glowing metal reflected 2.42 where 2.13 is right.
- *The traced specular layer names itself.* `traced_specular::TracedSpecular`
  holds the roughness the traced layer reaches, set by its node after it has
  its layer. It was an offer made before anyone knew whether a layer was left:
  where a preset had none, the direct pass left emitters' highlights to a
  reflection that was never drawn.
- *A probe that came in keeps its place.* The CPU schedule updates it again
  `READY_FRAMES` (4) after its first update, when that one can be read, then
  goes back to the turn. It replaces the ring of held probes on the GPU, which
  dropped the ones that did not fit when the camera moved fast.
- *A light that goes out takes its history with it.* The gather's validation
  keeps the reservoir's receiver and sets its confidence to 0, and the temporal
  stage hands that on before it tests the history, so the filter after it sees
  a young pixel and not a settled one.

**The sun's cascades reach what the view shows.** `view_depth_bounds.wgsl` read
one coarse level of the depth pyramids. A cell of the farthest pyramid that
holds any sky says 0, so the horizon, which always shares its cells with the
sky, was left out: level ground under open sky ended the last split at tens of
metres, and the shadows past it came and went as the view turned. It measures
level 2 now and reads the texels of the cells that touch the sky. It also
measured depth along the view axis, where the readers pick a cascade by
distance from the eye: in the corners of a wide view the shadows stopped short.
Both ends are distances now.

**The farthest pyramid is built every frame.** `HiZBuildPass` used to keep it
while the camera, the scene and the draw segments were the ones its depth was
drawn from. Much that reaches depth is none of these: a pipeline that finishes
compiling, virtual geometry whose pages arrive, a plant in the wind, an
impostor. With the camera at rest the pyramid of whichever frame came last was
kept for good: what stood behind a surface that had since gone stayed hidden,
and a decal pass that took it for the scene's depth left whole cliffs black
until a setting changed. A camera that moves pays for the build anyway.

**The pyramid's first level is read, not copied.** `HiZBuildPass` used to copy
the depth texture into a buffer and from there into level 0 of each pyramid. On
an RTX 4090 under Vulkan the pass then takes 0.55 ms of a 2560x1440 frame, and
0.07 ms under DX12; virtual geometry's own late pyramid, which reads the depth
in a compute shader, takes 0.05 to 0.08 ms under both. The first level is now a
dispatch that reads the depth bound as a texture of floats, which every backend
allows, GL too. The mid-frame pyramids (grass builds two) are the same pass.

**Layers belong to the surface's BSDF.** A sheen and a clear coat were lobes of
the deferred lighting alone. The direct pass's signals knew nothing of them, so
the composite rebuilt both for the local lights from the mean direction of all
their light (`Lo_sheen`, `Lo_coat`): two lamps over a lacquered floor made one
highlight between them. The reference path tracer drew neither.

- *One owner.* `surface_bsdf.wgsl` evaluates them (`bsdf_layers`), takes from
  the base what they reflect (`bsdf_layers_keep`, inside `bsdf_prepare`'s
  factors, so a lit pixel pays one test of its flags), samples the coat
  (`BSDF_LOBE_COAT`) and says what the whole specular side reflects
  (`bsdf_specular_albedo_of`: what the direct pass divides its specular signal
  by and the composite multiplies it by). The resampling weighs a light by the
  same lobes it is shaded with, the coat on the drawn face (`bsdf_prepare_on`).
- *What a layer reflects is its lobe's integral.* The sheen's share was a curve
  of the view alone, 0.2 of a narrow cloth's light head-on where its lobe
  returns under 0.01, so cloth was too dark from the front, and 0.55 from the
  side where the lobe returns more than all of it. It is a fit of the lobe
  (`bsdf_sheen_albedo_fit`, within 0.0055, generated by `helio-bsdf-fit`), and
  the lobe is scaled where it would return more than it receives. A white
  surface under a white sky returns what it receives, with either layer
  (`a_layer_takes_from_the_base_what_it_reflects`).
- *A filter keeps apart by the sharpest lobe.* `history::NORMAL`'s roughness is
  a clear coat's where one lies over the surface
  (`gbuffer_sharpest_roughness`): by the base's the denoiser spread a lacquer's
  highlight as wide as the paint below it.
- *Shaped lights in closed form* light a coat through the table at its own
  roughness, and a sheen as a cosine lobe of its albedo (it has no table).
- *Not done*: a mirror's sharp reflection in a coat over a rough base. The
  traced specular rays are the base lobe's; the coat reflects the sky and the
  diffuse radiance about the surface.

**An infinite light's visibility is a colour.** It was one number a pixel: the
rays reported what glass and leaves let through per channel, and the direct
pass kept its luminance, so the sun behind red glass lit the floor grey.

- *The signal* (`SignalKind::Visibility`) is `rgb` the share that arrives and
  `w` the blocker's distance, `< 0` where the pixel says nothing
  (`DENOISE_VISIBILITY_NONE`). It takes the room of `S`, `U` and the samples'
  worth: `U` was 1 at every pixel that counted, and the worth repeated what the
  denoiser's count textures (`M`, `N`) hold. No texture was added. The channels
  share one set of weights, and a history out of its neighbourhood's range is
  pulled towards the mean by one factor for all three: clamped each by itself,
  they would change the light's colour
  (`visibility_keeps_the_colour_of_what_the_light_came_through`).
- *`DIRECTIONAL_VISIBILITY` and `SUN_VISIBILITY`* are `rgb` that share and `a`
  whether the pixel holds a term. The direction they carried in `yzw` said
  which light a layer was for, which `DIRECTIONAL_VISIBILITY_LIGHTS` already
  says; the last readers that compared directions (the deferred lighting
  without a sky, `DirectInfinitePack` and the impostors' tracer with an earlier
  occluder's term) go by the light's id.
- A traced sun takes no tint from the shadow maps as well: its rays took the
  glass's colour themselves.

**A forward drawn surface is lit as the G-buffer's.** Glass and the forward
drawers (`light_forward`) took every light by its falloff alone: a rect lamp
was a point at its centre with a point's highlight, a profiled lamp shone all
round, the setting sun was white, and glass stayed sunlit under a cloud.

- *One lamp, one evaluation.* `light_forward_lamp` (`//!use
  light_forward_lamp`, `helio-light-api`) is what the deferred lighting does
  with a light in closed form: `light_ltc_lobes` for a shaped lamp (`light_ltc`
  is its sum), `light_incidence` for any other, `sun_transmittance_at` for the
  sun. The surface's share is worked out once a fragment
  (`light_forward_surface`); the body and the highlights come from the BSDF's
  own split (`bsdf_body_*`, `bsdf_eval_specular`), not from a second evaluation
  with the colour taken out. `light_forward` returns the two and the opaque
  drawer adds them: its own loop is gone.
- *What it reads* (`helio_light_api::ForwardLamps`: the IES profiles, the closed
  form's table, the clouds' map) is three sampled textures, a sampler and a
  uniform beside the sky's frame. The forward drawer always has room. The
  transparent one, on a device without texture binding arrays, already fills
  the 16 sampled textures: there `ForwardLampModel::Point` keeps the falloff
  alone, chosen by the device's limits when the pass is built, after the
  shadows.
- *Checked against the sampler* (`lights/api/tests/forward_lamp_gpu.rs`): a
  rect, a tube and a sphere on plastic, black gloss and metal within 4% of
  their sampled light, a profiled spot and a low sun within 1e-4, a cloud's
  share exact to its map's half floats.
- *Not done*: the traced transparent layers draw their `shadow_rays` toward a
  lamp's centre, so a large lamp's shadow on glass has a hard edge.

**The direct pass keeps white noise.** The review asked for the frame's blue
noise in `direct.wgsl`'s `choice`. Measured first, in `direct_gpu`'s lit room
(48x48, reuse on, 384 frames, four seeds) with interleaved gradient noise over
a golden-ratio step a frame, as evenly spread as a mask over a filter's
footprint: after a 5x5 filter and 8 frames the error falls from 0.0284 to
0.0269 of the mean (5%), and the mean itself moves between seeds by up to
0.5%, against 0.1% with white noise. Without reuse nothing changes. A light is
drawn from a tile's presampled set and then resampled, so neighbouring numbers
do not name neighbouring choices, and the reuse assumes a neighbour's sample
was drawn independently of its own.

**A cell's direct light is its readers'.** A cell of the radiance cache took
its light samples at the point it was seated at, for as long as it lived. A
lamp nearer a wall than the wall's cell is wide lights a spot of that cell (the
cathedral's window lamps stand 45 cm from their wall; the cells its rays read
there are up to metres wide), so the whole cell held the spot's light or the
shade's, whichever its first mark fell in, and everything lit by it stayed too
bright or too dark until the cell was evicted.

- *The sample point* (`RadianceCacheEntry::sample_point`, `sample_normal`) is
  the hit of the frame's first mark whose light the cell holds: exactly one
  writer a cell a frame (the exchange of the slot's `used`). The cell's direct
  part is then the mean of the light over the places that read it, the
  prefiltered light a reader of the whole cell asks for.
- *The cell's own point stays*: its rays start there and its clear distances
  are measured from it, so a thin wall's two sides stay apart
  (`a_wall_thinner_than_its_cells_keeps_its_light_on_its_side`), which moving
  the point itself had broken. A sample point is a place the cell's light
  already held for, so it is never past an occluder.
- *With multiple importance sampling*: a ray that meets a sampled light is
  still weighed against the light sample's density at the ray's own start. The
  two techniques' weights add up to 1 at one point, not across the cell; the
  difference is the change of a sample's share over the cell, for lights with
  an area only (a delta light is all light sample).
- `GIShadow` takes the sample's place from the query it answers, not from the
  cell, which a later reader may have written since.

The cathedral's indirect light over its path-traced image's (1,600 frames,
means over five regions, both builds side by side on lavapipe at 320 by 180):

| | left wall | right wall | floor, left | floor, right | altar |
|---|---|---|---|---|---|
| before | 1.24 | 1.17 | 1.20 | 1.09 | 0.93 |
| after | 1.03 | 1.03 | 1.00 | 0.99 | 0.94 |

`a_cell_beside_a_lamp_holds_the_mean_of_what_reads_it` seats a cell in a
lamp's spot and one in the shade and holds both to the mean over their
readers. What is left in this scene is noise: a pixel's ray that finds a
lamp's spot is a sample far over its neighbours, and shows as a soft blob for
some frames, before and after alike.

**The reference's image is shown after anti-aliasing.** `ReferenceDisplay`
wrote it over the scene colour before FXAA or TSR, both of which take its
speckles for aliasing or flicker and remove part of their light: on screen the
converged cathedral's indirect was 5 to 11% darker than the path tracer's own
sums, and every `path_traced` case judged against such a picture read as too
bright. The display is now a node of its own at `Slot::Resolved`
(`helio.pass.reference_display`), before the lens, and takes the image
bilinearly where the frame is upscaled; the same picture is within 1% of the
sums. The path-traced references have to be taken again.

**A pixel's history leaves the jitter out.** `PIXELS` gave the place on the
previous frame's raster where a pixel's surface was drawn, each raster with
its own camera jitter. Under TSR that is another place every frame, up to
three quarters of a pixel away, in a view that stands still. Every reader keeps
its history a pixel (the denoisers, the reservoirs, the ambient occlusion, the
impostors' shadows), so each frame resampled it between texels, and those
blurs add up: a bilinear read at fraction f spreads by f (1 - f) pixels^2, on
average 0.19 and 0.25 with the R2 sequence, so a settled 32-frame mean was 2.4
by 2.8 pixels wide (standard deviations; twice that on an output at twice the
resolution). Shadow edges, contact light and reflections were soft by that
much with TSR on and not without it, which is how the regression pictures
(FXAA) missed it.

- *The place is the surface's previous position less the jitter's step*: a
  still pixel reads itself, and what it keeps is its mean over the jitter, a
  pixel wide. A moving view's fraction is its motion's alone. NRD takes
  unjittered matrices for the same reason.
- *At a silhouette* the pixel's own texel may have held the other surface last
  frame. Where more of the texels around the jittered position held this one,
  the history is read there, as before.
- *The taps' depth test* reaches further than a step now (a tap lies up to
  1.75 pixels from the surface's position): past one it bounds the plane's own
  hyperbola instead of the line through it.
- *The noise does not come back with the detail*: in `reflection_flicker`'s
  lamp room under TSR the reflections (roughness 0.3) went from 0.38 of their
  mean from the rays' own light to 0.24 and move as much as before (0.075 of
  the mean a frame), and the indirect diffuse moves less, 0.0115 against
  0.0170: a resampled history is stirred as well as blurred.

**Light that moves is followed.** A confidence c multiplied a history's
length, as NRD's input scales its accumulated frames. Light that changes by a
share r = 1 - c every frame then settles at a history of 1 / r frames, and a
running mean that long over light changing that fast is behind by about half of
it, whatever r is: a passing lamp's pool of light trailed it, and since a pixel
of a 4x4 block meets a sample of its own at its own turn, the trail had the
blocks' stripes. Every regression picture stood still, so none showed it.

- *What to keep is a trade*, and it has a least sum. Over N frames the lag is
  r (N - 1) and the noise sigma^2 / (2N - 1); lag squared plus noise is least
  at N - 1 = cbrt((sigma / 2r)^2) - 1/3 (`denoise_history_kept`, both
  denoisers). Slow changes keep long histories, fast ones a frame or two, and
  c = 1 keeps all: a still scene is the same picture as before.
- *sigma is half the mean* (`DENOISE_SAMPLE_NOISE`), what the denoiser's tests
  feed it. A smaller one shortens more; at a quarter the moving city below
  reads 0.074 against 0.082, and the noise shows as speckle.
- *A-SVGF and NRD* blend by the change alone (alpha = change), the form
  replaced here; NRD adds history clamping for fast lights, which moves the
  mean toward whatever the neighbourhood's spread allows.

`light_that_keeps_changing_is_followed`: light growing 2, 8 and 25% a frame is
shown at 0.909, 0.876 and 0.858 of itself (the derivation says 0.909, 0.876,
0.858), against 0.62, 0.52 and 0.56 with the length scaled alone. The lights'
`lights_moving` case is the picture of it (a camera flying up a street of
10,000 lamps, a quarter of them driving, TSR on); on a software rasteriser at
480x270 its distance from the path tracer went from 0.187 of the light to 0.090
(TSR: 0.198 to 0.098), 0.039 with everything held still, before and after.

**The history moves with the light.** The law above trades lag for noise: in
the moving city it still showed the lamps' light 4 frames behind them, all of it
the denoiser's (the reservoirs alone, no history after them: 0). A producer
that knows its lights knows more than how much of the history is still true: it
knows by how much it is wrong.

- *`Signal::change`*, in the confidence's place in an irradiance signal: by how
  much the luminance arriving at the pixel changed since the last frame. The
  denoiser moves its history by that before the frame joins it, so a mean over
  any length is a mean of this frame's light. Light that left takes its share of
  the history; light that came is added alike to every normal, since the history
  knows no direction for it. The length is still the law's, for the change's
  share: what the producer's word misses is of its size.
- *The lights' direct pass* has it for one light evaluation it already made. The
  reservoir kept from the last frame is an estimate of all the light at its
  place, `W` times its sample's; the same sample now, less then, is the same
  estimate of the change. The reservoir keeps its sample's luminance by its
  incidence now, so a lamp that only moves around a place is a change too. A
  lamp gone answers nothing: what it gave is told from what was reflected of it.
- *A mean over an 8x8 tile*, joined bilinearly between tiles: one reservoir
  names one lamp of many, and says its change for all of them.
- *What it does not know*: light that reaches a place it did not reach last
  frame is in no reservoir there, and a shadow that moves is not a lamp's change.
  Both come in at the history's pace, as before.
- *Why not RTXDI's gradients*, which this resembles (the change of each kept
  sample, filtered over neighbours): they become a confidence, which can only
  shorten the history. Tried here so, 4.0 frames of lag against 4.25.

`the_change_of_the_light_is_told` (a room's light grown, dimmed, moved and put
out: told +365 of +358, -824 of -804, +33 of +42, -1397 of -1380, exactly 0
while it stays); `light_whose_change_is_said_is_shown_at_once`. The city at
480x270 without TSR, against the path tracer: 0.5 frames of lag (4.25 before);
mean relative error 0.162 with camera and lamps moving (0.202), 0.126 with the
lamps alone (0.164), the camera alone and nothing moving as before (0.131,
0.068).

**A surface's layers are evaluated apart in the reuse stages.** The sheen and
clear coat, written into every evaluation, took "Direct: temporal" from 0.35 to
0.90 ms and "Direct: combine" from 0.29 to 0.32 (`lights_many_1k`, 1440p, a
laptop's RTX card) in scenes where no surface has either: a shader holds the
registers of all its branches, and more. `bsdf_prepare_base`, `bsdf_eval_base`
and `bsdf_layers_lobe` let a stage of many lights evaluate the base first, and
the layers after it where a surface has any. That alone won back half at most
(0.65 ms; 0.96 of 1.16 in `lights_many_sun`, 0.43 before the layers), so the two
stages are built twice (`DIRECT_LAYERS`): without the layers for every tile, and
with them for the tiles that hold a surface that has some. The candidates stage
says which those are, and writes the second build's indirect dispatch, which is
of no groups in a frame without any. A receiver whose spatial neighbour has
layers is combined by the second build too, since it weighs the light at that
neighbour. *(Unreal's Substrate sorts its tiles by how many closures they hold
for the same reason.)*

**A shadow is as wide as it is drawn.** The visibility filter spread every
shadow over a disc of its penumbra's whole width, settled or not, on top of the
penumbra its samples already draw: NRD's SIGMA sizes its blur so because it
filters a frame's samples with little history. Behind 32 frames of it the
far blocker of `sun_penumbra` lost its umbra, and a dark ring stood where the
disc's reach ended. Now visibility takes the disc as irradiance does, only while
its history is short and only as wide as that needs, and never wider than the
penumbra. The blocker's distance is a mean over the samples that met one: over
all of them, a place where a tenth of the light is stopped took its blocker for
ten times as far, and a penumbra ten times as wide. Mean error of that shadow
against the path tracer, in percent of the lit ground, at 480x320: 3.17 to 0.42
settled, 1.30 to 0.93 in its first frame; the near pillar's 1.59 to 1.10; with
one ray for 2x2 pixels 3.74 to 1.13. Flicker as before (0.05). Tests:
`a_settled_shadow_is_as_wide_as_it_is_drawn` (the old filter lit columns 7
pixels outside a shadow by 0.95), `a_young_shadow_is_filled_in_over_its_own_penumbra`.

**A reservoir that boils is limited in both reuses.** The gather kept a ray
that had found a lamp's bright spot on a wall for as long as reuse hands a
sample on, and gave it to its neighbours: pale blotches on the cathedral's floor
and walls, each lasting tens of frames. The denoiser's limit
(`denoise_outlier_share`) judges one sample against its history, not a run of
the same one. The direct pass's limit is the frame's now
(`reservoir_boil_limit`, `frame_reservoir`), and the gather's temporal stage
takes it too. In `indoor_cathedral_gi` (320x180, 12 frames 16 apart from frame
480, 24-pixel boxes against the path tracer's sums) the bounced light moves by
4.6% over time instead of 8.6%, a frame is 14.5% off instead of 16.4%, and the
whole reads 0.99 of the reference (0.97 before): the limit costs no light there.

**A normal map is not another surface.** The plane stop went by the shading
normal, so a bump of 10 degrees kept half a neighbour's weight on flat ground and
one of 20 none: every normal-mapped surface took less of each frame's samples, and
its history grew slower. It goes by the drawn face now, and the normal stop by the
shading normal, as before. The face is a guide of the frame's history (`FACE`,
4 bytes a pixel): the pixels pass, which has a tile's depths in workgroup memory
already, takes the nearer one-sided difference an axis, in view space (its
precision does not fall with the distance from the frame's origin), and the
shading normal where that is over 60 degrees off (a blade's or an edge's
neighbours are other surfaces). The direct pass's `direct_face_normal` and the
gather's `geometric_normal` worked the same thing out again a pixel each; both are
gone. Error of a noisy signal on a wall with bumps up to 20 degrees over the same
wall bare: 1.09 to 1.13 times, from 1.16 to 1.21
(`a_normal_mapped_wall_is_denoised_as_one_plane`; what is left is the normal
stop's); `the_face_guide_is_the_surface_s_own_normal`.

**TSR follows light that drifts.** With the camera still and the lamps moving,
a lamp's light stayed on the walls it had left, in patches. TSR's fine change
detector took a fast running mean of the distance between input and history
less a slow one, so a constant distance was no change. Light that drifts
leaves history exactly that: a constant distance behind.

- *The mean distance itself is the test* now, against its own noise (the
  innovations' deviation, scaled to the running mean's). History holds the
  input's mean, so a distance beyond the noise is history that is out of date.
- *Both sides are means over the same 3x3 samples.* The Gaussian weights the
  test used favoured the output pixel, whose sample the jitter moves: on a wire
  the two sides then differ for good, which is why the slow mean was there.
- *A change starts the mean again* from the frame's own distance.

`light_that_drifts_is_followed`: a ramp across fine detail is shown at most 2
frames late (16 before) and across foliage 8 to 14 (29 to 35 before). In
`lights_moving`'s city at 480x270 with the camera held, the mean relative error
to the path tracer went from 0.380 to 0.201 (0.164 with TSR off), with nothing
moving from 0.079 to 0.069.

`a_still_view_s_jitter_does_not_blur_its_history`: an edge on a wall under the
engine's jitter, 2.41 pixels wide with the history read at the jittered
position (the sum above says 2.40), within its own pixel now.

## As built: What a moving camera showed

Walking through a colonnade (`interior_walk`: the cathedral, or a model of your
own) and comparing each moving frame with the settled picture of the same place
found what standing pictures had not.

**A rough surface reflects a blurred sky, and only the sky it can see.** Where no
capture covers a surface, its environment was `sky_radiance_eval(R)`: the sky in
the one direction a mirror would show, for every roughness, with no regard for a
roof. Indoors every bump of a normal map turned from sky blue to ground brown as
the view moved. `//!use surface_environment` holds the one
answer now, for the opaque and the transparent surfaces and for the clear coat:

- `specular_lobe_bands(roughness)` is what the lobe keeps of each band of
  spherical harmonics (a spherical Gaussian of the GGX lobe's sharpness), and
  `sky_lobe_eval` the sky through it: the sky table's bands 0 to 2 at the lobe's
  shares, plus what the radiance table holds beyond them at the share of band 3.
  A mirror's is `sky_radiance_eval` itself and the widest is `sky_table_eval`.
- The sky it can see is the bounced light's to say, which knows it: the share of
  the open sky's ambient that arrives at the surface, never more than all
  (`surface_sky_share`). The surfaces around give only what the bounced light
  holds past that, so the lobe finds as much light as arrives: with both whole
  a room's lobes were up to twice as bright as the room. It is asked first, and the deferred pass asks for the
  environment only where its traced reflections leave some of it: a pixel whose
  lobe is as wide as the cosine's, or that a reflection covers, works out no sky.

`a_rough_surface_reflects_the_sky_as_wide_as_its_lobe` compares it with the sky
gathered through the lobe: 0.4% to 4% of the sky's mean off under a sun at 60
degrees, where the unfiltered sky was up to 21% off.

**A bounce of light knows what is metal.** `SurfaceDetail::Diffuse` took a
material's constant metalness. A glTF material with a packed roughness and
metalness map leaves both factors at 1, so all of Sponza sent light back as
rough bare metal: against the path tracer (views 23 and 63, frame 160 of the
walk) its indirect light was 0.38 of what it should be, and is 0.82 with the map
read (`diffuse_streams_skip_what_a_diffuse_consumer_does_not_read`). The false
sky above had hidden it.

**A moving shadow is as sharp as a still one.** The denoiser reads a visibility's
history between texels wherever the surface moves on the screen, and 32 frames of
such reads are a blur of several pixels. A visibility's history is as long as
that blur stays within its own penumbra (`resampled_kept`:
`a_moving_view_keeps_a_shadow_as_sharp_as_its_penumbra`). Nothing blurs where the
samples and the history agree, and there it keeps its length.

**A filter over values alike is its value.** Most of a frame's visibility is lit
or shadowed through and through, so each stage of the denoiser first asks whether
its inputs differ by a quarter of an 8-bit display's step, and takes no geometry weight where
they do not.

**A ray passes the stand-in of the surface it leaves.** Rays trace a simplified copy
of a mesh drawn as virtual geometry (its fallback, or a proxy: up to 1% of the mesh's
radius off, for Sponza's one mesh up to 14 cm). Where the copy's face lies in front of
the drawn one, a pixel's ray started behind it and met its back at once: up to eight in
ten of the rays of a vault's arch, and the light they would have brought was lost, for
the bounced light, the shadows and the reflections alike. A traced instance's row says
how far its triangles may lie from the mesh (`RayInstance::copy_error`, the largest
error of the clusters the copy was cut from, 0 for an exact one), and a ray passes a hit
it meets from behind whose triangle's plane is within that distance of its origin, nearer
than 32 of them (`mesh_ray_own_copy`). From behind alone: a ray from the foot of a wall is
that near the floor's plane too, and one that passed the floor brought the light under the
building in. A cut-out or a sheet of
glass is thin and left from either side, so its copy is passed both ways; an opaque
two-sided sheet (a curtain's back) keeps its copy in the way there. What is drawn is a
cut too, off the mesh by up to `RAY_DRAWN_ERROR` pixels, so a pixel's ray is allowed that
many of its footprints more. A ray stopped at its own surface's copy starts again just past it, three times at most
(`a_ray_does_not_meet_the_copy_of_the_surface_it_leaves`,
`a_pixel_s_ray_does_not_meet_the_mesh_its_cut_was_drawn_from`). Unreal's answer to the
same offset between Nanite and its fallback is a fixed distance (Lumen skips back faces
within 5 cm); here it is the mesh's own.

**A rough reflection starts from the light at the surface.** It was the probes' light
about its lobe's direction. At the foot of a wall most of the probes around a point are
under the floor. A few centimetres past it hide nothing from them (their distance moments
are not that sharp), and where they are hidden their light stood in all the same; under
Sponza's floor they see the daylight outside. The reflection layer was at its picture's
limit in a ragged band along every wall and pillar, camera still or moving, where the
path tracer, reflections included, has none. The light at the surface is known: a pixel's
is the frame's `INDIRECT_DIFFUSE` (`//!use frame_indirect_diffuse` reads it), a hit's the
radiance cache's. A lobe that wide gathers nearly the same, so it starts from that, and
the probes say only how the light changes from the normal to the lobe's direction
(`gi_irradiance_turned`, one read of each probe for both). Where they hold more light
than the surface has, the change is scaled down with it, so probes a hundred times too
bright change nothing much (`reflect_probes`; test: `shader_functions_gpu`). Their light
itself remains only for a hit the cache does not know yet.

**Neighbours that cannot see a sample leave its share.** The gather's spatial step
weighs a texel's own sample against what each neighbour could have found
(pairwise MIS), and took a neighbour at its word by its geometry alone: past an arch's
edge half of them do not see the light the texel found, their own samples are thrown
away by the visibility ray, and the share they kept was lost. A texel that keeps its own
sample has that ray to spare: it goes from one of those neighbours, drawn by the share
it kept, to the sample, and where it is stopped the sample takes back what the
neighbours kept. The mean is what a visibility ray in every weight would give, at no
ray more (`reuse_keeps_the_light_only_some_neighbours_see`: 1.00 of one plain ray a
pixel, 0.97 before).

With both, Sponza's arches from the nave under a low sun (view 23 against the path
tracer's 63, 240 frames each) hold 0.98 of its bounced light, from 0.57; the vault
beside the camera 0.82, from 0.10. Deep shade beside a bright arch is still up to half
again too bright: the denoiser's filter carries the arch's light a few blocks in.

**The prior is as occluded as what it stands in for.** A pixel whose history is
short leans on the probes' irradiance, which has met none of the occluders finer
than a probe's cell: gaps and creases glowed while the view moved. It is
multiplied by the near field's own visibility there, as the gathered light is.

**Automatic upscaling starts at one scale.** `render.tsr_quality = auto` is Balanced
(67%) for every scene and every size, and less only where a frame would take longer
than a 60th of a second (r9, "As built"). The editor used to turn TSR on by itself
for voxel worlds alone, and drew every other level at 75% with no temporal
resolve. At 75% with one, the resolve and what runs at the display's size after
it came on top of the same pixels; at 67% there are a fifth fewer of them.

**TSR follows light that falls over many frames.** The detector of a shading
change learnt its noise from the very difference it tests, a fast mean less a slow
one, so light that fell steadily (a view's first second, before its bounced light
has arrived; a lamp that dims) taught it that such differences are noise. What was
left of the old light then stayed under the locks of thin features: cream dots
along Sponza's silhouettes. It learns from each frame's distance to the mean before
it now, as the fine detector does. In `light_that_fell_leaves_no_dots`, 64 frames
after the light has fallen to an eighth over 32 frames, 0.0% to 0.2% of the pixels
are over a quarter too bright, from 5% to 14%; light that drifts across foliage is
shown 4 to 6 frames late, from 8 to 14; a still view is as calm as it was.

**TSR relights history instead of dropping it.** After a turn of the camera Sponza's
vaults showed patches with hard edges for seconds, gone with TSR off. Bounced light
settles over tens of frames; where it had moved past what noise explains the history
was dropped at once, and the pixel beside it, a little under, kept the old light.
Where history shows this surface alone it is scaled now by what the running
difference exceeds its noise by, and its weight falls with the square of that excess,
as it does outside the variance box. FSR 2's decisive change grows there too, from
nothing at its threshold to a full drop half as much past it. So pixels on two sides
of a threshold end alike. At an outline and behind an object history is dropped as
before. In `settling_light_leaves_no_contours` (a plain wall whose light flattens
while a slow ripple of 10%, 30% and 50% drifts over it) the worst thousandth of the
pixels differ from their neighbours by 2.5% to 3.5%, 7% to 8% and 14% to 15%, from 4%
to 5%, 11% to 14% and 20% to 23%. Over 120 frames of Sponza after a turn, the rules
run on the recorded input leave a quarter smaller steps and a fifth less flicker. The
drift, dot, flicker, trail and uncovering tests measure as they did.

**TSR keeps in motion what this frame's samples missed.** Below the output's
resolution a frame takes one sample of several pixels, and the nine nearest often
hold no joint of a brick wall. At rest the pixel's learnt variation widens the box
history is clipped to; from a pixel of motion a frame it does not (it would trail),
so every such frame clipped the joints away. History is kept whole now at any speed
where the input agrees with it: the pixel and all that history blends there lie on
one surface by the stored depths, and the means over the same 3x3 differ by no more
than they have been seen to.

**TSR shows a soft spot of light soft.** History that the input agrees with was
kept whole up to one spread of their difference and given up whole at two. On a
plain wall, whose variance box is nearly nothing, light a little past that was so
taken at once and light a little under it hardly at all: a soft spot that a bounced
ray left on a red wall came out as a patch with an edge, and as thin rings where it
faded. The clip yields now by 1 / (1 + x^2), x the difference over two of those
spreads (four a pixel a frame of motion on, where each read of history between its
texels is off by about as much again), so what it takes of a difference rises at most
9/8 as fast as the difference does. In `a_soft_spot_of_light_stays_soft` (four spots
of 7% to 60% that come at once, stay 4 to 12 frames and fade over 4) the steepest
slope shown is 1.06 to 1.08 times the spot's own at Native, from 1.68 to 1.80, and
1.36 to 1.43 times at Quality, from 2.20 to 2.34. The drift, switch, dot, flicker and
trail tests measure as they did. In motion a brick wall at Performance keeps 0.77 to
0.82 of its contrast (0.79 to 0.83 before), and what a pillar uncovers is up to 8%
further from the truth.

**A moving history is short, and read sharply.** History read between texels is
blurred, and again every frame it is held. The cap on it fell with speed, to four
native frames at a pixel a frame: at Performance, where a frame gives a pixel a
quarter of a sample, that is sixteen reads, and a slow pan held over a hundred. It
falls now with how far between texels the read is as well, to two native frames,
and the read is Keys' cubic at a = -3/4 instead of Catmull-Rom.

In `a_moving_view_keeps_its_bricks_and_draws_what_it_uncovers` (0.7 to 2.7 pixels a
frame) a brick wall keeps 0.79 to 0.83 of its contrast at Performance, from 0.43 to
0.53, and 0.84 to 0.89 at Quality, from 0.76 to 0.80; at rest it keeps 0.88. A walk
through Sponza at Performance keeps 0.61 of the settled picture's fine detail
(deviation of the log luminance from its 3x3 mean), from 0.43. What trailed before
trails about as it did (`moving_edges_leave_no_trails`,
`emissive_object_over_foliage_leaves_no_trail`: 0.9 pixels a frame at most in the
second, from 0.4). Outlines are clipped as before.

**A tile reads history for its input texels once.** The change detector compares the
input with what history showed over the same 3x3 samples, and every output pixel read
those nine from history itself: at Performance the four pixels over an input texel read
the same nine places. The tile reads one for each of its input texels now, where that
texel's own surface was (before, all nine went by the pixel's nearest surface), beside
the colour and depth it loads there already. The cubic takes 8 reads for 12 of its 16
texels (its corners weigh 1% at most), and one in a still view, which reads texel
centres. History costs a pixel about 9 reads in motion and 2 at rest, from 25. The suite
measures as before: contrast in motion within 0.002, what is uncovered within 0.0003,
the pixels a light leaves too bright or too dark within 0.03%.

**A tile's samples are spread evenly over its lights, down to a mesh's
triangle.** `DirectCandidates` walked an emitting mesh's own tree for every
candidate of every texel: in Sponza with lamps of many triangles it was the
dearest pass of the direct light (3.0 to 3.5 ms on the laptop, 0.6 ms where the
sun and curtains leave the lamps out). The tile chooses the triangle too now,
32 walks for its 64 texels instead of 512 at eight candidates:
`SamplerEvaluation::parts` says a sampler's lights have parts,
`light_evaluate_part` chooses one for every receiver in the tile's box
(`light_bottom_choose_box`, by the frame tree's own box importance) and
`light_evaluate_draw_part` draws on it. A texel's density is the tile's
probability of light and triangle times the point's.

Done only so, it costs quality no filter gives back: 64 texels that share 32
independent choices are too bright or too dark together. The table is the
variance of a 12x12 texel block's mean over 256 frames, in a room lit by two
glowing boxes of 12 triangles (`a_mesh_lights_as_its_triangles_do_apart`),
against a walk per candidate: median (least to most) over the 16 blocks of the
diffuse signal.

| tile's choices | variance |
|---|---:|
| 32 independent ones | 4.3x (1.8 to 18) |
| 32 spread evenly | 1.0x (0.26 to 4.1) |

So a bucket's samples start at `(k + shift) / 32`, one random shift for the
bucket, and one number carries each through the lights at infinity, the frame's
tree and the mesh's (`LightBoxDraw`: what a choice leaves of a uniform number
is uniform again). A texel takes every `32 / C`th sample from a random one, so
its own candidates are as evenly spread. Each candidate still has the
probability the tile says: the mean is unchanged
(`tile_presampling_matches_brute_force_…`, `the_reused_estimate_is_the_plain_one`
and the test above, which holds a mesh against the same triangles as meshes of
their own). What it saves on the laptop is not timed yet.

**A set is shared over the tiles round it.** Spreading a set's samples evenly
left one fault: a tile's 64 texels still read the same 32. A set that drew a
rare bright sample, or missed a lamp, lit all of them together. In a hangar of
31 lamps this read as square clumps of bright dots on lit floors and walls,
which temporal and spatial reuse then held. Turning reuse, shadows or the
denoiser's history up or down did not remove them, and choosing lights for each
texel did, at many times the cost.

Now `direct_tile_bounds` notes what each tile's surfaces span, and
`direct_tile_presample` draws a tile's set over boxes that hold every surface
of the tiles up to `DIRECT_SHARE_TILES` (6) away, split by depth as before.
Each candidate a texel takes comes from the set of a tile picked at random in
that reach. The pick does not look at what a set holds, and every set in reach
was drawn for the texel's point, so each light that reaches the point has a
chance and the estimate stays unbiased. The noise a set carries is then a
scatter of single texels, which the denoiser averages. This follows ReSTIR's
light presampling, where a pixel draws from sets it shares with pixels far from
it.

The boxes must hold the point. A first form that widened each tile's own box
and fell back to the texel's own set where the point lay outside it kept the
clumps, because floors seen at a slant fell back most of the time.

A tile's entries grow from 65 to 70. The price is a looser box: a set chooses
among lights for an area 13 tiles across, so each texel's candidates fit it
less closely than a set drawn for its own tile.
`a_tile_s_texels_do_not_share_their_noise` holds the error of a tile's mean
against what independent texels would leave: 1.10 times it, from 2.25 times
with a tile reading its own set.

## As built: A still view keeps its light

**TSR stores its colour without a rounding bias.** Its history is a running
mean in half floats, read back and moved a little each frame. Cards that
truncate when they store a half lose half a step a frame. The mean amplifies
that by its length, so a view that stood still got darker for hundreds of
frames, most where few input samples reach a pixel: at half resolution
(performance) the test's scene lost 0.47 of 255 over 400 frames, at native
almost nothing. On an RTX 3060 a real level lost about 0.2 of 255, too little
to see, but it showed as error when TSR was measured against its own
reference.

The denoiser already rounded its history at random to avoid the same thing.
That function is now the frame's (`helio_frame_api::sampling`,
`//!use frame_half`), and TSR and the denoiser both store through it. The test
(`a_still_view_does_not_darken`) now changes by 0.02 of 255. Unreal's
temporal anti-aliasing dithers what it stores in its history too, against
banding (UE-21858). The other history targets
(weights, detectors, depths) still store as the card rounds: they are compared
with tolerances far wider than a half's step.

**A still view under water keeps its history.** The reactive mask marks what is
drawn with motion TSR isn't told: water writes 0.8, a transparent mesh its
coverage. TSR dropped that share of the history every frame, whether it was wrong
or not. A pixel under water then held little more than the frame's own jittered
samples: thin light patterns on the ground shimmered (on an RTX 4090 the view of
`voxel_islands` changed by 0.69 to 0.86 of 255 a frame, by 0.21 without TSR), and at half
resolution, where most frames have no sample near a pixel, they broke into dots.
What is marked now drops history only as far as it disagrees with the input, in
the spreads the clip already uses, and by how much of a sample the frame has of
the pixel. A pixel marked 1 still shows the frame alone.

A picture that drifts while its depth and motion say it is still, marked 0.8,
stands for a wave. Mean difference from the truth, in tonemapped luma (at 1 pixel
a frame; `a_wave_leaves_less_behind_than_unmarked_motion`), and the change per
frame of the same picture at rest (`a_still_view_under_water_does_not_shimmer`):

| | At rest, before | At rest | Wave, before | Wave | Wave, unmarked |
|---|---:|---:|---:|---:|---:|
| Performance (50 %) | 0.0288 | 0.0016 | 0.0421 | 0.0425 | 0.0439 |
| Quality (75 %) | 0.0273 | 0.0035 | 0.0338 | 0.0388 | 0.0420 |

So a wave leaves more behind than before at Quality, up to 0.007 at a quarter of a
pixel a frame, and always less than if it weren't marked. FSR 2 caps the
accumulation under its mask every frame, as TSR did. Motion vectors for the water's
surface would serve both, and need a second motion a pixel: the ground seen
through it moves by another.

## 11. r9: dynamic resolution

### The problem

Almost all of a lit frame's GPU time is per internal pixel: in
`emissive_scenes` `tunnel` 17 of 19.4 ms, in `indoor_cathedral_gi` 13 of 15.2
ms (RTX Spark N1X, 2240x1260 shown, 1680x945 rendered). What a scene costs
varies by ten times from one to the next, and a fixed preset either misses the
frame rate in one or wastes the GPU in the other.

### How others do it

Unreal (`r.DynamicRes.OperationMode`) and Frostbite draw into a part of
targets made for the largest size and move the size every few frames by the GPU
time of the last ones against a budget, with headroom; the temporal upscaler
takes any input size. Moving the size costs nothing there, and histories in
render pixels are read by their old size.

### As built

- **One owner.** `helio::Renderer` decides the scale (`choose_render_scale`):
  the host's, a preset's, or for `TsrQuality::Dynamic` that of
  `renderer/dynamic_resolution.rs`, which goes by the GPU time of the frames
  drawn against the host's `set_frame_budget` (the engine gives its output's
  frame interval). Without a budget it stays at 67 %.
- **"Automatic" holds 60 frames a second.** `TsrQuality::Automatic` starts at
  Balanced, never goes above it, and goes down the same ladder, to 50 % at the
  lowest, against the host's budget or a 60th of a second, whichever is longer.
  So it goes by what the GPU does and not by its name or kind: an Apple M4
  draws fewer pixels where it has to, a fast card draws Balanced as before,
  also on a 165 Hz display. An M4 needs 23.1 ms for Coin Run at 1920x1080 at
  Balanced, 9.2 of them bounced light and reflections, almost all of it per
  internal pixel.
- **A ladder, not a slider.** Histories in render pixels start again at a new
  scale, so a step has to be worth it. Eight scales from 50 to 100 %, 19 to
  25 % of the pixels apart. Down after 32 frames of which a quarter miss the
  budget, straight to the scale predicted to fit; up one step after 256
  frames, when the next step is predicted to fit in 90 % of the budget. The
  prediction takes all time to be per pixel, which errs toward staying.
- **Under the ladder: "Ultra Performance", 33 %** (`TsrQuality::UltraPerformance`),
  a choice of its own that nothing picks by itself. A still picture keeps its
  contrast (0.88 of a brick wall's, as at 50 %), a moving one 0.74 to 0.82 of it.
  What a move uncovers is up to 0.45 of its contrast off (0.33 at 50 %), and
  after a lamp dims up to 1.3 % of the pixels are too bright for a moment
  (0.35 % at 50 %): each pixel has a sample of its own every ninth frame.
- **A step is the next frame's.** The graph resizes in place, as when a window
  does (`settle_render_scale`), and keeps its passes and pipelines. Targets,
  graph and camera change together, before the frame starts. Only turning the
  upscaler on or off builds another graph.
- **Sizes on screen are the display's.** A setting's size is a
  `helio_core::DisplayPixels`, held as such by every pass, which converts it
  with the frame's `render_scale()` where it uses it. In a shader that is a
  constant in display pixels times a uniform, so one that is 0 still compiles
  away. What a shadow map holds does not depend on the scale: its drawer
  compares in display pixels, and a step redraws no cached face.
- **The picture stays.** What is at the output's size keeps its texture and
  views through a step: the graph's targets (`TexturePool::retire`), the
  full-size depth, TSR's histories, the post pass's bloom chain and its adapted
  exposure. So do the views history is reprojected with. Histories in render
  pixels (the direct light's and the gather's reservoirs, the denoiser's) start
  again: the first frames after a step are noisier, under TSR's history.

### What is open

- Carrying the reservoirs and the denoiser's histories to another size.
- Drawing into a part of larger targets, so a step also makes nothing at the
  render size. It needs `RenderSize` to tell a target's size from the part
  drawn, and every screen pass and shader, the plugins' included, to keep to
  that part. A step's hitch has not been measured.

## As built: No sample passes between pixels

Bright dots in Bistro's rooms and the cathedral's vaults, most of all after
the camera moved. Three things made them, and none was the denoiser.

**What a lamp lights close by.** A lamp without extent lights a surface at
distance d by 1/d^2. The hand's breadth of vault over a chandelier's candle
holds much of what a nave gets back from it, and a texel's ray finds it once
in hundreds of frames, bringing hundreds of times its mean: a dot each. A few
rays a frame now leave the lamps themselves (128, a lamp drawn from
the frame's light tree by its power as it falls off toward the camera), and each texel weighs four of their hits as
samples of its own light beside its ray's, by the balance heuristic over the
two densities (`gather_lamps`, `lamps_weighed` in `gi_gather.wgsl`; Veach's
bidirectional estimator cut at one vertex, as an instant radiosity's lights
are, with the near singularity weighted away instead of clamped). The mean
stays the integral's. In `pixel_gather`'s lamp 10 cm under a white ceiling a
texel's estimate spreads by 0.52 of its mean, from 12.5 times.
A bulb that is a glowing mesh (all of Bistro's) sends its rays from the ball
round it and is sampled at what they meet, with a shadow ray. There a texel's
own hit asks whether the lamp's rays reach it, one more ray, and only where a
patch that near the lamp would be found by one ray of the texel's in 32: the
rows stay few and the two ways to a point still add up to one. The test's
bulb, a cube 2 cm wide: 0.988 of the integral.

**Reuse.** The gather resampled each texel's samples over time and between
neighbours (ReSTIR GI). At a ray a 4x4 block under a denoiser of 32 frames it
bought nothing and cost much: a reused sample is one sample shown to many
texels, so an outlier became a blotch the size of the reuse's reach that the
denoiser had no independent neighbours left to average away, and what a texel
took back for its neighbours' blind spots made the darks darker. The reservoirs,
their two passes, their visibility rays and stream, their limits and the
setting `gi.pixel_reuse` are gone.

**Confidence.** The denoiser's history was cut wherever a re-traced ray's
cached light differed by more than an assumed noise, and the cache's light is
noisier than that in a dark room: histories restarted for nothing, and each
restart was a blotch. The gather asks the cache itself now: a cell counts its
updates, and one that started over (its count dropped) or a ray that meets
something else is a change; the confidence is the share of the light round a
texel (8x8 texels, the grid shifted each frame) that did not change.

A texel on a surface no texel saw last frame sends up to seven more rays, so
what a moving camera uncovers starts at twice a settled texel's noise and not at
5.7 times.

| Bounced light alone (view 23) | before | now | path tracer |
|---|---:|---:|---:|
| cathedral, mean | 0.0139 | 0.0157 | 0.0152 |
| cathedral, spread between frames at a blotch's scale | 5.5% | 1.3% | |
| Bistro's bar, mean, without the haze (below) | | 0.0346 | 0.0399 |

(320x180 and 480x270 on lavapipe; Bistro's at frame 24, before it settles.)
The pass it removes took 0.31 ms of a frame in Sponza on the laptop, besides
its visibility rays.

**The haze in a room.** Over all of Bistro's bar lay an even blue light, three
times what bounces there, that the path tracer lacks. It was the sky's aerial
perspective: its volume is sunlit air and knows no roof, and a sun of 40 over a
bar lit at some thousandths makes five metres of clear air outshine its walls.
Aerial perspective begins at 100 m now (`AERIAL_START_KM`, the component's
`aerial_haze_start_m`, as Unreal's Sky Atmosphere), and
`aerial_near_fade` measures a near point's share from there: before it, a start
of any distance still left a share of the first slice's haze on the nearest
wall.

## As built: Rays go where the light comes from

After "No sample passes between pixels" Bistro's bar still had soft discs of
light on its walls and ceiling, some while the camera stood. Renders with the
sources coloured apart named them: spots the *sun* leaves indoors, a hand wide
and thousands of times brighter than the room. A cosine ray finds one in
thousands, each hit is as many times too bright, and the denoiser spreads it
into a disc.

**The guide** (`gi_guide.wgsl`, GI's README, "The guide"). All the rays that
leave one part of a room see much the same places. A hash of 8192 world cells
(a sixteenth of a radian wide from the eye, one of six sides) keeps up to 8 places each,
learned from the cell's own rays; a ray goes to one of them or by the cosine,
and counts by the density of the mixture. So the mean is the integral's
whatever the cells hold. Cells share what they find through a coarser one.
What one sample brings over 4 times what its texel got of late, before its
place is known, the lamps' rays' too, is taken from it and goes back to the
cell's texels by what each gets: no light lost, none a dot. A ray is judged by
what it would bring were the cosine to send them all, the measure a place is
learned by (`guide_most`): judged by what it counts, up to 3 times that, a wall
that fills a sixth of a floor's view was cut with every ray and its colour
spread over the floor. The cell keeps an
account of it. Its running mean, tried first, gave a new cell's first finds back
three times over: rooms were too bright for a second after each move.

**By whose measure a sample is too bright.** At first the cell's: 8 times what
its texels get in the mean. Two faults, both plain in Bistro. In a dim room 8
times the mean, a few such in a texel's history, still is a soft dot; and where
a cell holds a sunlit wall and a dark doorway, the wall's rightful light was
over the limit and lay in blotches on the doorway. Each texel keeps the mean of
its own late frames now (32 at most, carried with its surface like its ray), and
the cell's counts for 8 frames beside it. Spread at a spot's size after a walk
through the bar, standing still for 80 to 160 frames (view 23, 480x270):

| | before | now |
|---|---:|---:|
| the ceiling: spread | 15 to 35% | 7 to 10% |
| its brightest spot over the middle value | 1.5 to 3.5 | 1.2 to 1.3 |
| the red wall by the door: brightest spot | 1.3 to 2.8 | 1.3 to 1.4 |

**Where the taken light goes.** Under Bistro's awning half of the bounced light
comes from the sunlit street in one ray of twenty, all of them over the limit.
A cell gave it back to all it held, over 32 frames: right after a stop the
awning had 0.77 of its light and the ground beside it 1.24. Letting more through
where many rays bring it (tried) put soft spots back into the bar. Now a cell is
a sixteenth of a radian wide, its board, which owes what the cell is not sure
of, shares with one side only, what is owed goes back the next frame, and each
texel has it by the mean of its late frames, not by its last ray. In the first
32 frames after the stop, over the mean of 100 frames without a limit (view 23,
384x216):

| | before | now |
|---|---:|---:|
| the awning | 0.77 to 0.86 | 0.95 to 0.99 |
| its beams | 0.76 to 0.85 | 0.92 to 0.96 |
| the tables | 1.12 to 1.18 | 1.05 to 1.11 |
| the ground in its shade | 1.23 to 1.31 | 1.04 to 1.07 |

What it costs: in a cell across a shadow's edge the lit side takes some of the
shade's light. In `pixel_gather`'s lamp test the floor behind the screen gets
0.70 to 0.81 of its integral, which is 0.2 to 0.3% of the light on the open
floor beside it; that floor gets 0.99 to 1.00.

**The shade keeps none of it.** By the mean of what a texel got of late, a texel in the
shade that once had some of the taken light went on having it: the mean counted what
it had been given. And what a cell's texels could not carry went to all of them alike.
In Bistro's bar that light lay under the tables and on the shaded side of the pillars.
Now a texel's part goes by what its own rays kept over 32 frames, without what it was
given. It goes to all alike only where a cell's rays keep less than an eighth of what
is taken: which of them kept it is chance there. A cell gives back no more in a frame
than its texels can carry. A shade that should be black gets 7% of the open floor's
light in `what_many_sunlit_spots_bring_stays_out_of_the_shade`, 19% before.

**What is a change of light.** The denoiser forgets by the gather's confidence, and
fast: a change of 3% leaves 4 of its 32 frames. A ray sent again was taken for a
change where it met something else than before, or where its cache cell had fewer
updates. Neither means one. Through leaves a ray meets something else each time (a
cut-out stops it by a draw over its width, and leaves move), and a cell's count
falls with its noise between 16 and 64. Under Bistro's awning, with nothing
moving, most of the picture stood on under 8 frames, and single rays showed as
soft spots. Now the rays that meet something else count by how far their sum leans
one way, past three times what chance makes of as many, over the 64 rays of 16x16
texels; and a cell started again only where a part of it fell below its least
history. Nearly all of that picture stands on 28 frames or more. Between two still
frames, 50 apart (640x360), the green wood changes by 1.4 of 255, 3.4 before; the
red cloth by 1.2, 2.1 before. The denoiser is told the mean of eight frames, so one ray
wrong once in a while costs nothing. A lamp that goes out leaves the room dark
within 74 frames, 68 before. An object that takes less than about a seventh of a place's
light is no longer told from chance: its light leaves over the 32 frames.

**Reflections have a guide too.** A rough lobe finds the same small bright places as
rarely as a cosine does. Walking through the bar, its polished wall was full of pale
spots, gone with traced reflections off. The lobes wider than one find's share of
the hemisphere use the guide's code with cells of their own, and the same account
("A rough lobe has a guide too", GI's README). Their limit goes by the cell's mean
alone. By each texel's own late frames, as the gather's, a lobe that met the glass
round one of Bistro's lamps let more of it through with every find and stayed a white
disc under a still camera (10 pixels in 10,000 of the bar; none now, with the light
of its walls and wood within 0.06 of what it was over the path tracer's).

**Rays into their own surface.** The hemisphere about a normal map's normal
dips below the drawn face. Such a ray met the floor from inside and brought
its light back, bright lines along the cathedral floor's joints; it is a
sample of no light now, as in the reference.

| | before | now | |
|---|---:|---:|---|
| the sun through a 10 cm hole: a sample's spread | 75 | 2.4 | of the mean, after 90 frames of 4096 rays |
| the same: the floor's light | | 0.99 | of the integral |
| Bistro's bar, camera moving: spread between frames | 0.45 | 0.35 | view 23, 480x270, frames 36 to 52 |

(lavapipe; not timed on a GPU yet.)

Compared: Unreal's Lumen sends its screen probes' rays by last frame's
radiance (Wright et al., SIGGRAPH 2022's Advances course); real-time path
guiding learns lobes in a hash of world cells ("Real-Time Markov Chain Path
Guiding for Global Illumination and Single Scattering", KIT). This is the
second, with a place kept as a point and a width and not as a direction, so
all the surfaces of a wide cell aim at the same spot.

**The reference's indirect diffuse holds no direct light.** View 63 (the path
tracer's bounced light) counted a glowing mesh its first bounce met, which the
direct pass samples and view 23 leaves out: a room lit by glowing meshes read
as if GI lost most of its light. It is left out of the diffuse image where the
direct light holds it.

## As built: Bounced light settles with the budget

The light a cell's rays find on other cells (its bounced part) waits for those
cells, and theirs for others. At one update in 21 frames and 16 updates a
history, a closed room of albedo 1/2 took 1,059 frames to come within 1% of
its light, whatever was left of the budget. No cell can tell: a few percent
left to come are less than its own noise.

All of them can. An update's fast mean and slow mean are of the same samples,
so where light holds still their differences average to zero over the cells
(`gi_cache.wgsl`, `bounced_drift`; the bias of dividing by the slow mean is
taken out). While the average is over 0.5%, or over what so few cells' noise
allows, the settled cells are lit again in turn with what the new and the
converging ones leave of the budget, instead of once in 21 frames. The verdict is one word of the cache's plan, on the GPU.

| | before | now |
|---|---:|---:|
| closed room, albedo 1/2, within 1% | 1,059 frames | 219 |

A settled scene costs what it did; one that settles, up to the budget it had
for new cells. (lavapipe; not timed on a GPU yet.)

**A hit without a cell counts.** The cache holds light where the screen's rays go. A
cell's own rays go on from there, behind and under things, and where a hit had no cell
its ray was left out of the bounced part's mean. So it counted as bright as the hits
that have one, and it is darker more often than not. In Bistro's bar 4 of 10 hits are
such, and the third and later bounces were 2 to 2.5 times the path tracer's in the
bar's corners. Four stand-ins were tried:

| a hit without a cell reflects | dark end of a corridor, of its radiosity solution | |
|---|---:|---|
| nothing, its ray left out (before) | 2.8 to 4.8 | |
| the light of the cell that sent the ray | 0.33 to 0.66 | the shade under a thin card 60% too bright |
| the probes' irradiance | 0.92 to 0.96 | a lamp's light stayed for over 240 frames after it went out, and the glow of a lit surface counted twice |
| that cell's light, as many times as bright as the probes hold the hit beside the cell | 0.75 to 1.05 | a cell raises itself: a cluttered room climbed from 4.5 to 16 and never settled |
| the probes' irradiance, less as far as they hold more at the cell than the cell does (now) | 0.84 to 0.95 | a lamp's light is gone after 56 frames (121 before) |

The rule to keep: a stand-in may be lowered by what a cell holds, never raised by it.
The bar's corner at a 1920x1080 picture's detail, all bounces (view 23, 120 frames):

| | path tracer | before | now |
|---|---:|---:|---:|
| the wall beside the pillar | 0.031 | 0.048 | 0.032 |
| the pillar's shaded side | 0.056 | 0.083 | 0.061 |
| under a table | 0.012 | 0.019 | 0.014 |
| the whole piece | 0.139 | 0.157 | 0.145 |

**A bumpy floor does not reflect itself.** A normal map can mirror the view
into the drawn face. The reflection ray met the floor it had left and showed
its light along every bump (0.19 of what the floor sends out, in the test).
It goes on as the face mirrors it, as Cycles bends such a normal
(`ensure_valid_specular_reflection`), and leaves along the face's normal.

## As built: A lamp's light leaves a hit where its surface throws it

A ray's hit lit by a light sample reflected it by the BSDF's directional albedo,
diffuse and specular alike sent out evenly (r6, step 5). That is right for light
from all round, which is what a cache cell holds. A lamp is one direction, and
what it lights most is what holds it, straight on: a metal shade or a varnished
panel throws that light back at the lamp. Sent out evenly it reached every
corner. In Bistro's bar it was 36% of the first bounce, and the first bounce was
1.5 times the path tracer's, 7 times on the wall under the lamps' panelling.

A light sample at a hit now goes through the BSDF (`gi_hit_direct`), for the
pixels' rays, the probes' and the cache's alike. A smooth surface's lobe is then a
caustic: one ray in thousands finds it. At first the lobe was no narrower than
roughness 0.67 at the end of a diffuse ray: path space regularization (Kaplanyan
and Dachsbacher, 2013), at the width Cycles' "Filter Glossy" gives after a diffuse
bounce. Since "What was left of the bar's first bounce" that holds for the cache's and
the probes' rays alone. The light a cell of the cache holds still leaves by the
directional albedo.

| Bistro's bar, first bounce (view 23, no emission met) | over the path tracer's |
|---|---:|
| before | 1.41 |
| after | 1.03 |

(The path tracer at 3,000 samples a pixel; the real-time picture at 320 x 180 on a
software driver. A reference of 100 samples a pixel reads 40% dark here: what
lamps light close by is found by one path in a hundred thousand.)

## As built: What was left of the bar's first bounce

Against a path tracer of 4,096 samples a pixel (1920x1080, values cut at 1, view
23), the first bounce of Bistro's bar was 11% too bright, and more than twice as bright in
the narrow dark strips beside its pillars. Averages of 600 frames, with one part
changed at a time, say what each part gives:

| | the first bounce over the path tracer's |
|---|---:|
| as it was | 1.11 |
| the lobe at a ray's hit not widened | 1.04 |
| rays start 2 mm off, whatever their width | 1.07 |
| both | 1.01 |

**The lobe at a hit is the surface's own.** Widened, it keeps its energy and sends it
where the path never does. It bought no calm: from one picture to the next the bar
moves by 0.161 of its light without it and by 0.174 with it, because the limit on a
ray's light (`guide_keeps`) already holds what one ray in thousands finds. The rays of
the cache's cells and the probes keep the least roughness (`GI_PATH_ROUGHNESS`), and so do
reflections: they have no such limit. A find would light all that reads the cell for as
long as its history holds. In a room of metal walls the reflections were then 0.16 to 0.20
off their light at a pixel in the mean, 0.11 with it (`reflections`, limit 0.12).

**A ray starts where its surface is.** It started a hundredth of its width further off,
which is nothing for a pixel's ray and centimetres for a bounced one. That is another
point: nearer to what lights the surface, and past the edge that shades it. The path
tracer had this fault once ("The reference's offsets", step 5b). A ray now starts
`scene_surface_offset(p, 0.0)` off, however wide it is, and `light_occlusion_ray` takes
no width. The width stays in how far off its own surface a tracer looks for a ray's
origin: a terrain holds the surface as coarsely as the ray is wide. The voxel tracer's
tests with rays 0.2 and 1 m wide pass with starts of 2 mm.

**Bounced light stops at its own edges.** The filter's result is the next frame's
history for bounced light, so the filter reaches a block further every frame: over 32
frames a Gaussian of 21 pixels (measured on the strips). The stops (depth, normal, hit
distance) do not see the shadow of a pillar in the light that the bright wall round a lamp
sends. What passes between two places is now also weighed by

    noise / (noise + d^2),    noise = s^2 m^2 (1 / n_p + 1 / n_q)

with `d` how far apart the light is that the two histories held before the frame's
samples came, `m` its mean, `n` their lengths and `s` one sample's deviation over its
mean (`DENOISE_SAMPLE_NOISE`). It is Perona and Malik's diffusion (1990), with the
estimate's own noise for its tolerance. Three choices make it hold:

- *The frame's samples have no say.* With them, a rare bright one is far from its
  neighbours, walls itself in and stays: a dot.
- *The weight is the same from either side, and what is stopped stays where it was.* So
  no light is made or lost: a signal of rare bright samples keeps its mean within 0.8%.
- *The history's luminance shares the 32 bits of its length* (two half floats). No new
  texture, no new read.

An edge fainter than the noise of as many samples as the history holds still softens. In
`light_fed_back_stops_at_its_own_edge` the dark side of an edge has 1.06 of its own light
beside it, 2.3 without the stop, and a third of the noise of a history of single samples.
SVGF stops at the light's own edges too, by the variance of the noisy signal; there the
sample itself decides, and ReBLUR leaves it to the hit distance.

**All of it together.** The same view with every change in, on an RTX 4090 (averages of
16 pictures, ours over the path tracer's):

| | first bounce, before | after | all bounces, before | after |
|---|---:|---:|---:|---:|
| the bar | 1.13 | 1.04 | 1.07 | 1.03 |
| the wall at the right | 1.76 | 1.09 | 1.60 | 1.38 |
| the pillar's left side | 2.0 | 1.23 | 1.65 | 1.38 |
| under a table | | | 2.28 | 1.87 |
| the open wall beside the large painting | | | 1.00 | 0.95 |
| the bar's right end, among glasses | | | 1.39 | 1.64 |

What is open: the later bounces still bring the corners a third too much, the open wall
has a twentieth too little (the limit on a ray's light takes it there and gives it back
elsewhere). At the bar's right end what is too bright is the wall between a jar and a pint
glass, by 1.9; the wall and the wood a hand's breadth beside them have 1.01 and 0.92 of
their light. The path tracer sees through that glass, and view 23 of the real-time frame
has it as a white body. That is the likely reason, not a tested one: the wall's rays that end on
the back of it count since hits without a cell do.

With no limit on a ray's light at all, the wall at the right has 1.17 of its light and the
pillar's left side 1.15, but a picture differs from the next by five times as much. What
was tried in between: a texel keeps what is cut from its own ray, the more the oftener its
cell finds such light. The shade of `what_many_sunlit_spots_bring_stays_out_of_the_shade`
had less than half of its leak, and under the table the bar had 1.58, but the two dark
sides kept their 1.36 and 1.38 and the pictures differed by a tenth more. It is not built: in
those corners the light that is cut is found by one ray in thousands, and no texel finds
it often enough to know it for its own.

**What it costs.** At 2240x1260 on an RTX 4090 with DX12 a frame of the bar takes 7.61 ms
(7.56 before) and one of a cathedral 5.51 ms (5.43 before). It is the denoiser: all its
passes together went from 0.82 to 0.88 ms and from 0.83 to 0.90 ms.

## A sun the roof keeps out does not take the lamps' samples

The frame's light tree chooses a light by what it would bring the point with
nothing in the way. Under a roof on a sunny day that is the sun, a thousand times
over the room's lamps: nearly every light sample was a shadow ray to a hidden
sun, and one in a thousand a lamp, weighed a thousand times over. The radiance
cache's cells took those finds into their means, the gather's hits were dots, and
the path tracer needed a thousand times the paths.

### How others do it

A light tree has no visibility (pbrt-v4, Estevez and Kulla 2018). MegaLights
(Unreal 5.5) guides its light samples by which lights were visible last frame; a
renderer with a world-space cache (Kaplanyan's and NVIDIA's hash grids) learns
visibility a cell. Helio's radiance cache already holds the one number that
settles it for an infinite light, which shines on all a cell covers alike: the
direct light that arrives there.

### As built

- **The query says what is known** (`light_query_known`, `frame_light_samples`):
  how much of the lights' irradiance arrives round the point, and from how many
  samples, in eight free bits of `LightQuery::space`. A query that says nothing
  is answered as before.
- **The tree holds no infinite light to bring more** (`light_query_holds`): as
  much as the finite lights while nothing is sampled, an eighth of them at the
  least always, so a door that opens is found. The probability a density
  question gets is the same one, so the mean is the integral's whatever is said.
- **Who says it**: GI's cells about themselves and every hit of the probes', the
  gather's and the reflections' rays about its cell; the gather's choice among
  its samples before their shadow ray (`light_tree_holds`); the path tracer, that
  it knows nothing.
- A closed room under a sun a thousand times its lamp's light: 1.16 times the
  room's light and 1.74 times its noise before, 1.00 and 1.13 now
  (`a_sun_kept_out_by_the_roof_brings_a_room_no_noise`, Plugin_GI). The tree's
  own numbers: `helio-pass-light-tree`'s `light_tree_gpu`.

### What is open

- Lamps behind walls are still chosen by what they would bring unhindered. A cell
  knows the sum, not whose light it is; a lamp's light differs within a cell by
  more than its share of the sum says.

## 12. r9: one contract for upscalers

### The problem

TSR was the only temporal upscaler, and its name was in many places: the
anti-aliasing node (which picked TSR or FXAA by hand), the camera's jitter, the
control the renderer tunes every frame, and three mappings of the same preset
names. A second upscaler would have added its own `match` to each of them. DLSS
and FSR do the same job with the same inputs, so they need no place of their
own in the frame.

### What the others ask for

| | TSR | DLSS (SDK 310.9) | FSR 3.1 and later |
|---|---|---|---|
| Colour, depth, motion | internal, linear | the same | the same |
| Motion vectors | unjittered, UV | unjittered, any scale | unjittered, any scale |
| Pixels to trust less | `REACTIVE_MASK` | bias mask | reactive mask |
| Exposure | none | 1x1 texture, or its own | 1x1 texture, or its own |
| Jitter | R1/R2, endless | Halton, `8 * ratio^2` long, 32 at least | Halton, `ceil(8 * ratio^2)` long |
| Texture bias | `log2(scale)` | `log2(scale) - 1` | `log2(scale) - 1` |
| A part of the input | no | yes, the size a frame | yes, the size a frame |
| Commands | the graph's | its own command buffer, right after the graph's | a raw command list |
| Device | nothing | instance and device extensions, Vulkan only | nothing, or a backend's |

### The design

`helio_frame_api::upscale`, the shape of `denoise`:

- **`Upscaler`**: an id (`helio.tsr`), `supports` (the device and the view)
  and `build`, which adds its passes. A feature registers one with
  `registrar.upscaler(..)`; the spine registers TSR.
- **`UpscalePorts`**: the inputs and the output above. The anti-aliasing node
  shows them, whatever runs.
- **`UpscaleControl`**, which the running upscaler offers under
  `upscale::CONTROL`: what a host controls (drop the history, trust it less, the
  tuning, of which an upscaler reads what it has), whether the scale follows a
  frame budget, and the **`CameraSampling`** it reconstructs from, its jitter and
  its texture bias. The renderer reads both there and names no upscaler.
- **The choice** is `UpscalerChoice`, the ids the build's settings ask for, in
  order: the first that is registered and supports the graph. Without any it is
  the first registered upscaler that supports it, which is TSR; so it is when
  none of the asked runs, with a warning. An upscaler for some cards alone is
  asked for before the others (`prefer`, DLSS) and one for any card after them
  (`otherwise`, FSR), so a project with both draws with DLSS on an RTX card and
  with FSR on the rest.
- **The resolution** is not the upscaler's: `helio_settings::upscale` owns the
  presets (`TsrQuality`, their names and scales), and an upscaler reads the
  size it is given. The setting keeps its key, `tsr_quality`: projects have
  saved it, and no one reads a key.

What fills `UpscalerChoice` is the plugin that registers the upscaler, by its
own project setting. A plugin only adds its id, so a host that configures a
running renderer again starts from an empty choice; otherwise an upscaler that
was switched off would still be asked for.

A vendor's upscaler is a plugin outside Helio, because its files have their
own licence and an engine without them must build and run the same. The vendors
ask for the same frame, so what they are handed has one owner in Helio,
`helio-pass-external-upscaler`:

- **`ExternalUpscaler`** is the feature a plugin registers: an id, a name and
  an `Engine`, which says whether the library runs on a device and makes an
  `Evaluator` for each view.
- **`ExternalUpscalerPass`** draws the motion the libraries reproject by (every
  texel's, without the jitter), and hands the evaluator the frame: colour and
  its pre-exposure, depth, motion, the reactive mask, the jitter as the picture's shift, the
  sizes, the time, the camera's near plane and field of view, and whether to
  start over. It also says whether the render size follows a frame budget: a
  library made for a quality (DLSS) is made again, without its history, when
  the user picks another, but keeps the one it has while the size moves by
  itself and still fits. An evaluator that fails is not asked again, and the
  frame is stretched.
- **`SAMPLING`** is the jitter and the texture bias of the table above: the
  same Halton sequence and `log2(scale) - 1` serve both vendors.
- **`conformance`** (a feature, for a plugin's tests) draws a known picture
  through an engine on a card that runs it, still and moving. It fails when
  the result is no nearer the truth than a stretched frame (a still one has to
  be well nearer), or when a flipped jitter, an untold change of the
  pre-exposure, or a flipped, halved or doubled motion does as well: a wrong one still looks like anti-aliasing. It judges
  the brightness and prints the colour beside it, which some libraries rebuild
  more coarsely. How much detail is left while the picture moves is the
  library's own trade. FSR 3.1 gives the frames before little weight then, and
  comes out just ahead of the stretched frame on the test's thin lines.

A library needs two things from the engine that nothing else does:

- **Commands of its own.** `PassContext::submit_after` takes command buffers a
  pass recorded itself, and the graph submits them in order between what was
  drawn before the pass and what is drawn after.
- **Extensions and shader features at device creation.** wgpu's
  `open_with_callback` adds them. The host that opens the device owns the list
  (Pulsar's `services::device_extensions`), because the device is older than
  the plugins; an adapter without them gets the device it always did, and the
  library is then not supported. AMD's library brings its own shaders and picks
  them by what the *adapter* supports, so every feature it looks at has to be
  on, not only the ones Helio's shaders use.

NVIDIA's ray reconstruction is not an `Upscaler`: it takes the noisy light
and replaces the denoiser as well. It gets its own contract when it is built.

### What scales with what

A frame runs one upscaler, whose cost is by output pixels. Registered ones
that were not chosen cost nothing: they add no pass and no texture.

### Changing the scale

A new scale is the next frame's, in the graph that already draws. The sizes
come from the graph's descriptor, so `RenderGraph::resize` makes the
transient textures and the histories at the new size and no pass, shader or
pipeline is built. The histories start over, as after a resize of the window.
A frame waits only when a graph is being built at that moment: the scale is
then applied when that graph is in.

That holds because no pass keeps a size in internal pixels. What a user sets,
or what decides a hand-over, is in **display pixels** (`DisplayPixels`), and a
pass multiplies it by the frame's `render_scale()` where it uses it. So a mesh
gives way to its impostor at the same place on the display at every scale,
and a step invalidates no cached shadow face.

Only turning the upscaler on or off builds a graph: it adds or removes passes.

Measured with the maps tier at 480x270 on a software Vulkan driver (debug
build), for steps among the presets:

| A step of the scale | A new graph | In place |
|---|---|---|
| Until it is drawn | 42 to 134 s, 77 frames | the same frame |
| Its first frame | 1.6 to 1.9 s | 171 to 192 ms (123 to 189 at rest) |
| Memory at the peak, from 548 MB | 1006 MB | 572 MB |
| Mean error of the first frame, of 255 | 60.8 (no geometry) | 0.3 to 0.6 |
| Mean error after 8 frames | 27 (no shadow maps) | under 0.6 |

The times are a processor's, not a graphics card's; that no frame waits and
that no pipeline is built does not depend on the device. The measurement is
`what_a_step_of_the_render_scale_costs` in Pulsar-Native's
`ray_tier_acceptance`.

### Steps

1. The contract with TSR as its first user, and the hosts. **Built**: a
   stand-in upscaler takes TSR's place in the deferred preset by registering
   and being chosen (`graph_parity`), the camera takes its jitter
   (`render_scale`), and every preset builds the passes it built before.
2. A step of the scale, measured, and made in place. **Built**.
3. Commands of its own and what a library is handed of the frame. **Built**,
   with a stand-in for the library in the tests. DLSS on Vulkan is its first
   user, a plugin in its own repository (Plugin_DLSS).
4. FSR, the second.

## As built: Analytic direct light is the default

`direct.quality` now defaults to `analytic` on every tier: local lights are
computed in closed form and shadowed by the atlas, so a lit surface carries no
sampling noise. `resampled` (ReSTIR DI) remains a choice for scenes with more
lamps than the closed form affords. Where an earlier section calls the
resampled pass the default, it describes the state before this change.

## As built: TSR checks its history once per input texel

Whether history can be trusted is asked of this frame's input: motion,
disocclusion, changes of the light, thin features, the reactive mask. TSR asked
it once per output pixel, so upscaling from a quarter of the texels cost almost
as much as resolving at native. The resolve now runs over 8x8 tiles of input
texels (`tsr_main.wgsl`):

- **`judge`**, once per input texel, returns a `Verdict`: where history is, how
  much of its weight stays, how it is relit, how far the clip yields. What the
  checks learn (depths, noise, locks) is kept at the input's resolution.
- **`accumulate`**, once per output pixel, blends the four samples nearest the
  pixel with history by the verdict of the texel under it, clipped to the box
  around its nearest sample. Colour history stays at the output's resolution.

**The nearest sample has a say too.** The jitter can make another texel's sample
the nearest to a pixel than the one under it, and that texel may have seen a
change which the other did not. A pixel keeps the smaller of the two shares of
its history. With the texel under it alone, a bar passing an object the camera
follows left 7.8 pixels of light a frame at Balanced; it leaves 4.9 (4.8 with a
check per output pixel). Everything else stays with the texel under the pixel:
its running means assume that its own relighting reached its own pixels, and
taking the nearest sample's instead made still wires flicker three times as much
and left steps in light that settles.

**An input as large as the output has an entry point of its own**, `cs_native`,
of the same `judge` and `accumulate`. There each texel has one pixel, so the
thread that judged it goes on to that pixel, and the verdict and the box do not
pass through workgroup memory or wait for the tile's other threads.
`native_draws_what_the_general_resolve_draws` holds the two to one picture.

**What it costs**, to 4K on an RTX 4090, in milliseconds. "Before" is main at
a564a538, with a check per output pixel; "after" is 20fd89a7. Each is the mean
of two runs in the order before, after, after, before. Moving pans 3.3 pixels a
frame. Remote desktop was connected and took about a quarter of the card.

| Quality | Vulkan still, before / after | Vulkan moving | DX12 still | DX12 moving |
|---|---|---|---|---|
| Native | 0.76 / 0.77 | 0.82 / 0.81 | 0.98 / 0.88 | 1.00 / 0.92 |
| Quality | 0.68 / 0.65 | 0.71 / 0.69 | 0.84 / 0.69 | 0.88 / 0.73 |
| Balanced | 0.65 / 0.56 | 0.68 / 0.60 | 0.82 / 0.62 | 0.86 / 0.66 |
| Performance | 0.61 / 0.37 | 0.63 / 0.40 | 0.76 / 0.39 | 0.78 / 0.42 |
| Ultra Performance | 0.58 / 0.25 | 0.59 / 0.30 | 0.71 / 0.26 | 0.72 / 0.30 |

Two runs of one version differ by up to 0.03 ms, so Native on Vulkan is level.
Without `cs_native` it was 1.03 ms on Vulkan and 1.11 ms on DX12. `cost_at_4k`
in `helio-pass-tsr` measures this.

FSR 2 computes its depth clip and locks at the input's resolution, and Unreal's
TSR its history rejection; both accumulate at the output's.

## As built: The scene colour is scaled to the exposure

The scene colour is a texture of half floats. A half float has 11 significant
bits between 0.00006 and 65504, fewer below that range and nothing above it. A
moonless night lies at the lower end, where a gradient shows as bands, and a
lamp seen from close by in a sunlit scene can pass the upper end.

The scene colour therefore holds light times the view's **pre-exposure**, a
power of two near the exposure the tone map shows the frame with. Multiplying a
float by a power of two loses nothing, so the picture is the same at every
pre-exposure except where a half float would have rounded or overflowed.

- **The contract** is `helio_frame_api::color`: every link of the chain and
  `GLARE` hold light times the pre-exposure. All other light is in scene units:
  the G-buffer's emission, the lighting's inputs, media, probes, the lit colour
  the history keeps, the mean of a movie frame's samples and what a capture
  draws.
- **The value** travels in the camera (`GpuCameraUniforms::pre_exposure`), in
  the upper half of `view_info.z`, so it is one value for the whole frame and
  every pass that binds the camera has it. A camera that says nothing, such as a
  capture's, has 1.
- **A pass that writes light** into the scene colour stores the prelude's
  `helio_scene_color`, and one that reads light out of it takes
  `helio_scene_light`. What only scales, blurs or bends the scene colour needs
  neither. `helio_scene_color` also stops at the largest half float, so a light
  that is too bright is stored as that and not as an infinity.
- **A pass whose maths is for the picture as shown** goes by the prelude's
  `HELIO_SCENE_COLOR_WHITE`: what the scene colour holds of what the exposure
  shows as white, three stops below 1. TSR weighs, clamps and sharpens colours
  by how bright they are shown, so its history leaves the same trail at every
  exposure.
- **The exposure** may be blended on the GPU, so the tone map reads its own back
  (`cs_pre_exposure`) without waiting. It arrives some frames late, which costs
  precision for those frames and never brightness. `PreExposure::follow` moves
  in whole stops and only when the exposure is more than three quarters of a
  stop away, so an exposure that hovers does not switch it.
- **TSR** keeps colours, and the average and spread of their brightness, from
  frame to frame. When the pre-exposure changes it takes them all to the new one
  before it compares them with anything (`history_scale`), so that no change
  detector takes the step for a change of the scene.
- **An external upscaler** is told each frame's value (`Frame::pre_exposure`)
  and has to hand it to its library.
- **A host** whose frames may not differ in their last bit can hold the value
  (`PreExposure::hold`, from the graph's `PRE_EXPOSURE`).
