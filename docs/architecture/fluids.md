# Fluids: one conserved state for water, air and smoke

Status: design, started 2026-12-05. Nothing in this document is built yet.
The architecture of `layered-rewrite.md` and `plugin-migration.md` stays:
Helio knows no object kind, kinds are plugins, kinds meet at frame contracts.
This document is the design of the fluid system on top of it, the order the
work follows, and (as phases land) what each phase built.

Goal: water, air, clouds, smoke and fire as one simulated state that

- scales from a poured bucket to a planet of 6371 km radius,
- conserves what it simulates, exactly,
- is the same data whether it is simulated or authored,
- gameplay can read and change through component methods and events,
- each world type can draw its own way (a smooth surface in a mesh world,
  cells in a voxel world),
- looks as good as the best shipped water and clouds.

Rules that hold in every phase:

- **One path.** An authored pool, a painted cloud cover and a fog volume are
  the same representation as a simulated river, a storm and a smoke plume.
  A fluid is *static* (its definition is constant), *kinematic* (its
  definition moves with time and is not solved) or *dynamic* (a solver steps
  it), as a rigid body is. Renderers and gameplay read one state and cannot
  tell which it is.
- **The authoritative state is exact.** Amounts are integers and move
  between cells as integer fluxes. What leaves a cell enters its neighbour,
  so a world's total of every substance changes only where a source, a sink
  or a reaction says so. The kernels use no floats, as the voxel field's do
  not (`plugins/vendor/voxel/feature/README.md`, "Never introduce floats
  into a field"), so the state is the same on every machine.
- **A fluid at rest costs nothing.** Work and memory follow what is moving
  or was changed, never the size of the world.
- **Detail is presentation.** Waves shorter than a cell, cloud billows and
  smoke turbulence are drawn from the authoritative state and carry no mass.
  Gameplay never depends on them.
- **Every phase is checked against an analytic case**, as rendering is
  checked against the reference path tracer: a lake at rest, a dam break,
  communicating vessels, the Williamson sphere tests, a mass ledger. A
  design is reasoned from the code and the equations first and validated
  once on top.

## 1. Where it starts

Read on Pulsar-Native `main` b294ae6d6 and Helio `main` 705350e0.

| Area | What exists | What it cannot do |
|---|---|---|
| Water (`plugins/vendor/water`) | A four-cascade FFT ocean (`ocean_fft.rs`), a ripple stencil per volume (`interaction.wgsl`: `v = (v + (avg - h) * spring) * damping`), surface optics, area-ratio caustics, a planar reflection view, an authored shore map | Water is not a quantity: no depth, flow, flooding or draining. Only volume row 0 is drawn (`draw_indexed(.., 0..1)` in `feature/src/lib.rs`); caustics, shafts and spray read row 0 too. Every site assumes a horizontal plane (surface grid, reflection plane, caustics, underwater test, queries, shore map), so it cannot follow a sphere. The ripple grid is solved on a 30 m tile and sampled stretched over the volume's bounds. |
| Water and gameplay | `WaterVolumeComponent` has no methods (`#[world_component] impl WaterVolumeComponent {}`). Queries, the shore map, the rest height, the spectrum, drops and spray are setters on `WaterSimPass` that only examples call | Gameplay cannot ask for depth, flow or "is this point under water". No buoyancy exists. Nothing calls `set_ocean_rest_height`, so the planar reflection mirrors about Y = 0 whatever the volume's height. |
| Clouds (`plugins/vendor/sky`) | Noise density (`clouds_common.wgsl`) from the atmosphere row, three noise volumes and a procedural planet weather cube (512 a face, `cloud_planet_weather.wgsl`); a quarter-resolution temporal trace; Beer shadow maps published as the frame's sun transmittance | Density reads no state, so nothing can add or remove cloud. One layer and a cirrus sheet, one atmosphere, the first enabled row. The weather cube is private to the sky plugin: no contract lets another producer write it. |
| Fog and smoke (`plugins/vendor/fog`) | Global and local media rows integrated in a froxel grid; "smoke" is a noise mode with a fixed drift | No simulation. No sky or GI light on media. |
| Media contracts (`helio-frame-api`) | `media` (one froxel grid) and `sun_transmittance` (one map, one light) each hold a single `Option`: the last publisher wins | Clouds, fog and the underwater medium are three renderers composed in a fixed order. Fog shadows nothing, media get no GI, ray streams carry no media, the reference path tracer has none. |
| Wind | `WindComponent` in the foliage plugin: one vector a level, read by foliage and water. Clouds have their own `cloud_wind`, fog smoke a constant, cables a per-component vector, physics an analytic `ForceFieldComponent` | No wind field, and five owners of wind. |
| Particles (`plugins/vendor/particles`) | Gravity-only unlit sprites | No wind, drag, collision or lighting. |
| Terrain water data | The voxel planet maps bake oceans, lakes, river segments, discharge and climate (`plugins/vendor/voxel/world/src/planet_maps.rs`) | Nothing in the water or sky plugins reads them. |
| Physics | Rapier on its own service thread with a fixed-step accumulator (`physics_plugin/src/sim.rs`) | `physics_api` holds only skeletal-rig data: another plugin cannot apply a force or read a body's shape. |
| Engine | A fixed 1/60 s tick (`pulsar_core::TickMode`), class systems, `helio-tasks` services, component methods and events (`ComponentEventRegistration`), ticket queries (`voxel/world/src/queries.rs`) | "The engine has no gameplay networking layer" (`.agents/ANIMATION.md`). A Helio feature's simulation runs once a renderer at its frame rate and not at all in a headless session. |

The structural faults:

- The only fluid simulation lives inside a renderer, so it differs per
  viewport, stops when no window draws and is invisible to gameplay.
- Three media systems and five winds, none of them a shared state.
- No fluid is a conserved quantity.
- Simulated and authored fluids would be different systems if simulation
  were added beside what exists.

## 2. How others do it

### Water

| Who | What | Limits |
|---|---|---|
| Unreal Water, Unity HDRP water, Crest | Spectral or Gerstner waves, flow maps, splines; Crest and Niagara add a local shallow-water patch | Water is not a quantity. Gameplay queries evaluate the wave function on the CPU. Nothing floods or drains. |
| Chentanez and Müller, SCA 2010 | Staggered shallow water with particles where the heightfield fails; 0.75 to 2.19 ms a step on a GTX 480 | Overshoot reduction and solid coupling do not conserve volume; the authors propose a global correction. |
| Jeschke and Wojtan, SIGGRAPH 2023 | Bulk flow (Stelling and Duinmeijer's conservative staggered scheme) plus FFT Airy waves carried by the flow; exact volume by construction; 512², 1 m cells, about 100 fps on a laptop RTX 2080 | Flicker at the wet and dry threshold near steep walls; splitting not proven stable. The best published real-time surface. |
| Flood codes (Kurganov and Petrova 2007, Audusse 2004, TRITON, SERGHEI, LISFLOOD-FP) | Well-balanced, positivity-preserving finite volumes; only wet cells processed | About twice a staggered scheme's cost, no dispersion. The source of the lake-at-rest property. |
| Dwarf Fortress, Oxygen Not Included, Timberborn, Noita | One amount a cell, moved to neighbours by level difference, on the CPU, authoritative for gameplay | Small 2D or layered worlds, rule-based pressure, low visual quality. Each is a pipe-model shallow-water scheme with a quantised display. |
| Space Engineers 2 (announced) | 3D cells holding mass and velocity "at planetary scale", simulation decoupled from the frame | No solver detail published. |
| Bruneton, Neyret and Holzschuch 2010 | Ocean detail moved from geometry to normals to a BRDF with distance, to orbit | The published answer for a globe. |

### Weather and clouds

| Who | What | Limits |
|---|---|---|
| Nubis (Horizon), Frostbite, Unreal volumetric clouds | A 2D weather map or authored voxels near the player, noise detail, Beer shadows | No conserved state. Nubis³ ships dense compressed bricks with a density-scale channel that keeps cover consistent across detail levels; Guerrilla rejected sparse formats for their indirection cost. |
| Microsoft Flight Simulator | Forecast data streamed from a server drives cloud layer parameters | The weather is not simulated in the game. |
| Stormscapes, Weatherscapes, Cyclogenesis, Thunderscapes (SIGGRAPH Asia 2020 to TOG 2025) | Navier-Stokes with moist thermodynamics and Kessler-type microphysics on a regional grid | Offline to interactive: Thunderscapes reports 0.48 s a step at 450 x 301 x 450 on an RTX A6000. Uniform grids, no planet. |
| Vimont et al., Eurographics 2020 | A stack of 2D layers with exchange between them, upsampled to clouds by type | Layers placed by hand; the domain ends abruptly. |
| Climate cores (FV3, ICON, Held and Suarez 1994) | Flux-form finite volumes on the cubed sphere conserve mass and tracers exactly; standard tests exist | Built for supercomputers at full physics. At a few layers and coarse cells the cell count is under a million. |
| Learned emulators (NeuralGCM, ACE2) | Cheap a simulated day | Trained on Earth, no water conservation, gameplay forcing is out of distribution. Not used. |

No shipped game found simulates conserving weather.

### Gas, and gameplay on fluids

| Who | What | Limits |
|---|---|---|
| NVIDIA Flow, EmberGen, Dunn (GDC 2015) | Sparse bricks allocated where there is smoke: a 1024³ virtual domain in 6.0 ms and 138 MB on a GTX 980, against 64.7 ms and 2160 MB for a full 384³ | Cosmetic: the GPU state is not what gameplay reads. |
| HOME-LBM (SIGGRAPH Asia 2023) | Moment-encoded lattice Boltzmann, real time at 196³ on an RTX 4090 | Time step tied to the Mach limit; more memory a cell. |
| Flow-map methods (2023 to 2025) | Best vorticity preservation | Seconds a step. Not real time. |
| Counter-Strike 2 | Smoke that fills the space and is cut by bullets | Valve published no method; the flood-fill description comes from recreations. |
| Breath of the Wild (GDC 2017), Oxygen Not Included, Divinity: Original Sin 2 | Substances and rules as data tables: elements, materials, transitions, reactions | The designs where designers add substances and interactions without engine code. |
| Barotrauma, Space Engineers, Factorio 2.0 | Rooms, hulls and pipe segments as a graph of volumes joined by openings | The cheap form of a fluid far from the player or inside a machine. |
| Unreal Niagara Data Channels | A bridge between game code and GPU simulations, a tick late | Readback latency for gameplay checks. |

No published scheme replicates a simulated gas or liquid in multiplayer.
What the evidence supports is an authoritative coarse state with local
cosmetic detail.

### What this says

Engines with the best-looking fluids keep them cosmetic and on the GPU.
Games with fluid gameplay keep an authoritative cell state on the CPU and
look simple. Nobody ships both, and nobody ships either at planet scale
with conservation. The design below is the second kind's state at the
first kind's presentation, in a hierarchy that reaches a planet.

## 3. The design

### 3.1 Two tiers

| | Authoritative tier | Presentation tier |
|---|---|---|
| Holds | Amounts of each substance, heat, momentum, at gameplay resolution | Sub-cell detail: waves, billows, turbulence, foam, spray |
| Arithmetic | Integer, exact, the same on every machine | Float, GPU |
| Runs | In the world: a `helio-tasks` service stepped by a class system at the tick's fixed delta, as physics is. With or without a renderer | In each renderer, at its frame rate |
| Read by | Gameplay, physics, saves, a future network layer, and the presentation tier | The eye |
| Owner | The fluids plugin | Each presenting kind: water, sky, fog, voxel |

The presentation tier is constrained by the authoritative tier: a
presenter's fine field averages to the authoritative amounts over each
authoritative cell, and its fine motion follows the authoritative momentum.
A presenter may add nothing gameplay can observe.

Queries are synchronous. The authoritative state is on the CPU, so
`depth_at`, `amount_in` and `submerged` return in the call, with the state
of the last completed step. This removes the readback ring water has today
and the latency Niagara's bridge has.

Because the kernels are integer, a WGSL mirror computes the same bits. A
later phase may run the authoritative kernels on a world-owned compute
context where one exists, checked the way `engine::verify_field` checks the
voxel field. The CPU path stays the definition.

### 3.2 Substances

A project's substance table is data (an asset): water, vapour, cloud water,
smoke, steam, dust, and whatever a game adds (lava, oil, fuel, a toxic gas).

| A substance has | For |
|---|---|
| Phase behaviour (liquid, gas, aerosol), density, viscosity class, diffusion, decay | The solvers |
| Heat capacity, transitions at temperature or pressure thresholds (water to vapour, vapour to cloud water, cloud water to rain) | Thermodynamics |
| Reactions: `A + B (+ heat) -> C + energy` at a rate | Combustion, chemistry, anything a designer writes |
| Optics: extinction, albedo, phase, emission by temperature, refractive index, foam | Presenters |
| Tags (free-form: `breathable`, `toxic`, `flammable`) | Gameplay rules |

A cell holds amounts for a few substance slots, a palette mapping its tile's
slots to table entries (as voxel pages map materials), and heat. A new
substance or reaction is a table row. No engine code names a substance.

### 3.3 Three discretisations of one state

Fluid lives in *domains*. A domain uses the discretisation that fits its
shape. All three hold the same things (amounts, heat, momentum where
resolved) and exchange them as integer fluxes.

| Discretisation | Shape | Used for | Kernel |
|---|---|---|---|
| **Columns** | Sparse tiles of columns over a chart (a plane, a cube-sphere face). A column is a short list of segments: floor, ceiling, amounts, horizontal momentum | Liquids under gravity (seas, lakes, rivers, a flooded floor, water in a cave under an overhang). The layered atmosphere (segments are its layers) | A conservative staggered shallow-water scheme (Stelling and Duinmeijer's, the bulk solver of Jeschke and Wojtan 2023) in integer flux form, with hydrostatic reconstruction so a lake at rest produces zero flux |
| **Cells** | Sparse bricks in a local frame, which may ride a moving coordinate space | Gases at room scale (smoke, fire, breathable air, pressure), and liquid where columns fail | A weakly compressible finite-volume scheme: pressure from amount and temperature, flux by pressure difference, buoyancy and wind, an outflow limit so no cell gives more than it holds |
| **Graph** | Nodes with a volume and a level, joined by links with a conductance | Ocean basins, lakes and river reaches far from anyone. Tanks, pipes, rooms and hulls joined by openings | Flux by head or pressure difference along each link |

A chart is the small contract between a column domain and the world: where
a column is, its metric terms, its neighbours across a seam, which way is
down. A flat level has one plane chart. A planet has six gnomonic faces,
the faces the voxel planet and the weather cube already use. Nothing above
the chart knows which it is.

Columns with segments are what makes one representation serve every world:
a heightfield lake is one segment a column; a flooded cave is a second
segment under a ceiling; a voxel world's water is the same segments with
floors and ceilings on voxel steps.

### 3.4 One path: definition, state, activity

Every domain has a *definition*: a function that gives its rest state
anywhere, at any level of detail, on the CPU and the GPU. A pool's
definition is "this substance up to this level inside this shape". An
ocean's is "sea level". A fog volume's is its authored medium. A planet's
weather definition is the procedural weather the sky plugin generates
today.

State is stored only where it differs from the definition: sparse tiles
that exist because something moved or was changed there. When a tile's
state returns to its definition within a threshold and its fluxes stay zero
for a number of steps, the tile sleeps and is freed. A sleeping or absent
tile reads as its definition.

| Kind | What changes it | Cost |
|---|---|---|
| Static | Nothing | None |
| Kinematic | Its definition, as a function of time (drifting procedural weather, an animated tide level) | Evaluating the definition where it is read |
| Dynamic | A solver, on its awake tiles; the definition is the initial state and the boundary forcing | Awake tiles only |

Static and kinematic fluids need no step, so they show in the editor
without a play session. A level's fluids can be made dynamic one domain at
a time, and a dynamic domain with nothing happening costs what a static one
does.

### 3.5 Scale: the hierarchy and its hand-overs

| Scale | Authoritative form | Resolution | Stepped |
|---|---|---|---|
| Planet | Graph of basins, lakes and reaches from the terrain's drainage; the atmosphere as a few layers of columns on the cube sphere | Tens of km | Every several ticks, a slice a tick |
| Region around each interest | Column tiles in nested levels, coarser with distance; later a 3D cell nest for convection | Metres to km | By level: fine levels every tick, coarse levels less often |
| Local | Column tiles at the finest level, cell bricks | 0.25 to 2 m, set by the game | Every tick while awake |

An *interest* is a registered point that asks for detail: a player, a
camera, a probe that requests it. Resolution follows interests, on a server
as on a client.

Hand-overs conserve exactly because they are defined on amounts:

- **Materialise.** When an interest nears a graph node, the tiles it covers
  are filled from the node's level and the node keeps the remainder.
- **Fold back.** When tiles are asleep and match the node's rest state, their
  amounts return to the node and the tiles are freed.
- **Between levels.** A coarse cell's amount is the sum of its children's.
  Refinement distributes with a deterministic remainder.
- **Between discretisations.** A reach delivers its discharge as inflow at
  a tile edge; a tile's outflow at a domain edge enters the node or the
  cells beyond it.

A terrain kind describes its drainage through a contract the fluids api
owns (basins, spill points, reaches, sea level). The voxel planet maps
already hold this. A mesh world gets it from authored bodies or a
priority-flood bake of its heightfield (Barnes, Lehman and Mulla 2014).

### 3.6 Solids

The fluids api owns the question, as water's api owns its terrain seam
today: "which of these columns or cells are solid, and where are floor and
ceiling". A kind with geometry answers it for a region at a resolution:
the voxel world from `Planet::solid`, meshes from their registered
triangles (`ContentGeometryRegistration`), conservatively voxelised and
cached a tile. An edit or a moved body invalidates the tiles it touched,
which wakes them. Water displaced by a new solid is redistributed to
conserve its amount. No fluid code names a kind.

This replaces `WaterTerrainProvider::elevation_y`, which is a height over a
plane and returns a wrong depth on a sphere.

### 3.7 Gameplay

Components and their methods are the whole API. The editor calls the
methods scripts call.

| Component | What it does |
|---|---|
| `FluidBody` | An authored fluid: a shape, a substance, a level or an amount, and whether it is static, kinematic or dynamic. A pool, a lake, a fog volume, a room's air |
| `FluidSource` | Adds or removes a substance at a rate inside a shape, with a temperature. A spring, a drain, a pump, a chimney, a harvester. It counts what it moved, exactly, so an inventory can be built on it |
| `FluidProbe` | Reads a point or a region: amounts by substance, depth, submerged share, temperature, pressure, velocity. Fires events when a threshold is crossed (`flooded`, `drained`, `substance_above`, `ignited`) |
| `FluidForce` | Pushes fluid: a fan, an impulse, an explosion |
| `FluidLink` | A graph link game code opens and closes: a valve, a door, a breach |
| `Buoyant` (on a physics body) | The body feels buoyancy, drag and wind from the fluid it is in, and displaces it |

World methods cover the same without a component: `sample(point)`,
`amount_in(region, substance)`, `add`, `remove`, `push`, `heat`. All read
the last completed step and return in the call.

Reactions and transitions come from the substance table and publish events
through `ComponentEventRegistration`, so a designer wires "smoke above 5 %
at a sensor", "this room lost its air" or "water reached the generator"
without code. Tags let game rules ask "is anything `toxic` here" without
naming a substance.

Physics coupling needs a contract in `physics_api` that does not exist:
external force sources and a body's submerged samples. That is a decision
for the physics plugin and is listed under phase f6.

### 3.8 Presentation

Presenters read the fluids api's field contract: tiles and bricks uploaded
where they changed, WGSL samplers, and the definition's evaluator.

| Presenter | Owner | Draws |
|---|---|---|
| Smooth liquid surface | Water plugin | The column level plus kinematic wave detail: its FFT cascades parameterised by the local wind and depth, on a patch tangent to the chart. Its optics, caustics, foam and planar reflection stay, the reflection plane taken from the patch |
| Cells | Voxel plugin | The same columns and cells as voxels: a fill level a cell, wave detail sampled at cell centres and stepped to the voxel size. Lit as its voxels are |
| Clouds | Sky plugin | Cloud water from the atmosphere domain, up-resolved by its noise with a density scale that keeps cover; its trace and lighting stay |
| Near media | Fog plugin | Gas substances in a froxel grid: smoke, dust, haze, steam |
| Debug | Fluids plugin | Tiles, bricks, sleep state, fluxes, the ledger |

A domain names how it is presented as data (`smooth`, `cells`). A presenter
registers for a presentation; the fluids plugin names no presenter. The
sky's `CloudRepresentation::Voxels`, which quantises its density to a
planet-fixed lattice, is the precedent for a look chosen by the reader.

Helio gains two kind-agnostic contracts, both with stand-ins:

- **Media sources.** `helio_frame_api::media` holds one publisher's froxel
  grid today. It becomes a list of sources, each an evaluator of extinction,
  albedo, phase and emission at a point with bounds, composed by the frame
  as the direct-light work composes light samplers into a snippet a
  consumer's kernel calls (`rendering.md`, r6 step 6). One composed medium
  feeds the froxel integrator, the cloud trace, a transmittance map a
  light (replacing the one-light `sun_transmittance`), and a transmittance
  query on ray streams, so media shadow each other, take GI from the probes
  and appear to the reference path tracer.
- **Air.** Wind, temperature and humidity at a point, published by the
  fluids feature from the atmosphere domain; calm air when absent. Foliage,
  water's wave spectrum, clouds, particles and cables read it. The foliage
  plugin's `WindComponent`, `cloud_wind`, the fog's `SMOKE_DRIFT` and the
  cables' private wind go.

### 3.9 Where it lives

A new plugin, `pulsar.fluids` (`plugins/vendor/fluids`, its own repository
as every plugin).

| Crate | Holds |
|---|---|
| `fluids_plugin` (root) | Every registration |
| `helio-fluid-api` | The field contract (keys, row and tile ABIs, WGSL samplers), the CPU query types, the solids and drainage contracts |
| `fluids_sim` | Substances, tiles, bricks, the graph, the kernels, the ledger. Pure integer Rust with no engine dependency, so it builds and tests alone in seconds and runs in a headless session |
| `fluids_component` | The components, their methods and events, the service that steps the world |
| `helio-pass-fluids` | The feature: uploads of changed tiles, the air contract's publisher, debug views |
| `fluids_editor`, `fluids-examples` | Editor entries; standalone hosts |

It cannot live lower: Helio defines no components and knows no kind. It
cannot live in the water, sky or fog plugins: the state is one coupled
system (evaporation, cloud, rain, river, sea), and splitting it would need
a contract for every exchange term. Those plugins keep what is theirs, how
a fluid looks.

### 3.10 What scales with what

| Cost | Scales with | Does not scale with |
|---|---|---|
| Authoritative step | Awake tiles and bricks, by their level's rate | World size, authored fluid at rest, renderers |
| Memory | Tiles and bricks that differ from their definition | Ocean area, atmosphere volume |
| Upload to a renderer | Tiles changed since its last frame | Tiles that exist |
| Presentation | Screen size and the presenter's quality setting | The authoritative state's size |
| Planet atmosphere | Faces x cells x layers (under a million at 128 a face and 8 layers), a slice a tick | Interests |
| Queries | The cells a query covers | Anything else |

Budgets to measure in f1 before anything is built on them (targets, not
results): a core steps at least 50 million column-steps a second; a level
with 100,000 awake columns at 60 Hz uses under a tenth of a core; a
sleeping level's step is a few list checks.

### 3.11 Risks

| Risk | What decides it |
|---|---|
| An integer shallow-water kernel that is stable, well balanced and accurate enough | f1's first step: the kernel alone against the lake, dam-break and vessel cases. If it cannot meet them the design changes here, before anything depends on it |
| The presentation tier drifting from the authoritative tier, or the constraint flattening its detail | Each presenter's gate compares cell averages of what it draws with the authoritative amounts |
| A large awake set (a wave crossing a continent) | Coarser levels far from interests; level rates; the GPU mirror in f6 |
| A coarse planet atmosphere that makes no weather | Held and Suarez and Galewsky as acceptance tests; parameterised convection; the kinematic definition stays as the alternative |
| Overlap with the direct-light work (r6), which changes the water plugin and touches sky and fog | f1 is new code only. Phases that edit those plugins start after r6 merges |
| Scope | Each phase ships something usable alone |

## 4. The order

Each phase is a branch `fluids/f<N>-<slug>`, the same name in every
repository it touches, one PR a repository.

| Phase | What | Why here |
|---|---|---|
| f0 | This document | |
| f1 | The core: substances, tiles, definitions and sleep, the column kernel for liquids on a plane chart, solids, the service, the components and their methods, a debug presenter | Proves exact conservation, one path and the gameplay API on the simplest fluid. New code only |
| f2 | Liquid presentation: the water plugin draws fluid surfaces; the voxel plugin draws cells. The ripple solver, the pass setters and the row-0 paths go | Makes f1 visible at full quality. After r6 |
| f3 | The graph and world-scale water: the drainage contract, basins and reaches, materialise and fold back, the cube-sphere chart, the ocean on the globe to orbit | Planet scale for the fluid f1 and f2 made |
| f4 | Air: the atmosphere domain, the air contract, wind's one owner, cloud water into the sky's clouds, evaporation and rain closing the water cycle with f3 | Needs the chart and the hydrology |
| f5 | Gas cells and media: smoke, fire, pressure and rooms; reactions; media sources in Helio; fog volumes as fluid bodies | Needs air as its boundary and r6's composed snippets |
| f6 | Coupling and detail: buoyancy and bodies as boundaries (`physics_api`), particles where columns break, dispersive waves and a convective cloud nest in the presentation tier, the GPU mirror of the authoritative kernels | Refinements over a complete state |

An earlier draft put air first because everything reads wind. The audits
changed that: the column solver is the smallest proof of the two tiers, the
water system is the most broken, and a calm-air stand-in serves until f4.

### f1 in steps

Each step is one agent's work, in order, each ending in its gate.

| Step | Build | Gate |
|---|---|---|
| 1 | Plugin skeleton. Units: a derivation of the integer amount, heat and momentum units and widths, from the finest cell and the largest reservoir. The substance table and its asset | Layout and table tests; `just arch`; `one_owner` |
| 2 | The column kernel alone in `fluids_sim`: flux form, hydrostatic reconstruction, wetting and drying, outflow limit, segments | A lake at rest over rough ground: zero flux, bit for bit, for 10,000 steps. Dam break against Ritter's and Stoker's solutions at three resolutions. Two basins joined under a wall equalise. The total is the same integer after every step. Steps a second a core, measured |
| 3 | Tiles, definitions, sleep and wake, levels and their rates | A static body costs no step. A disturbed lake wakes only the tiles the disturbance reaches and sleeps again. The total is unchanged across refinement, coarsening, sleep and free |
| 4 | The solids contract and its first two answers (voxel, meshes); edits wake and displace | Digging through a dam drains the lake at the rate the opening allows; filling a pit under water raises the level by the displaced amount |
| 5 | The service and tick system; `FluidBody`, `FluidSource`, `FluidProbe`, `FluidForce`; world methods; events | A headless session steps the same state as a windowed one. Probe events fire at the step the threshold is crossed. A source's count equals the ledger's change |
| 6 | The feature: changed-tile uploads and the debug presenter; an example level; docs | Real frames of the example; upload size follows changed tiles; pass lists unchanged with the plugin disabled |

### Step 3 as designed

Designed after the kernel's gates, not built. It waits for the kernel's
tile layout and for the graph's storage relation.

| Question | Decision | Why |
|---|---|---|
| What is a definition (section 3.4) at column scale | A graph node: a storage relation and a level. A static body is a node nothing changes. A kinematic one is a node whose level is a function of time, booked in the ledger as a reservoir. A dynamic one is a node with an amount | One mechanism for "the authored pool", "the ocean" and "what is not materialised". Materialise takes from the node and fold back returns to it, so sections 3.4 and 3.5 are the same hand-over |
| What a node holds | The conserved quantities a segment holds: the mass of each substance and the energy, as wide integers in the mass and energy quanta (the exchange form the tiles already read and write, `Cell`). The amount its storage relation reads is the volume of the liquid parts. A node is well mixed: materialise gives every column the node's composition and temperature, with each part split by largest remainder so the parts sum exactly, and fold back adds what the columns hold, whatever class their tiles became. Graph links carry amounts only until f3 gives them the kernel's component rule (each part moved at the link's fraction, with its own remainder); until then a link between two nodes whose contents differ is refused | A node that held only a volume could not take back a pond something was poured into, and the totals of mass by substance and of energy would not survive a round trip. Carrying the same quantities at every tier is what makes the hand-over a pure move |
| Order of building | First nodes with contents and the hand-over when columns cover a node whole (step 3b). Then the boundary link below, which serves both a node covered in part and a level boundary (step 3c) | A node covered in part and a coarse segment beside fine ones are the same case: a segment whose head comes from a storage relation, beside columns |
| The link between columns and a node or a coarser segment | A general link (the kernel's indexed links, as caves use) owned by the fine tile: one fine face wide, its far end the node or coarse segment, whose head and rise come from its storage relation. It steps with the fine tile, in the fine level's units. The tile writes only its own buffers: what the link moves into or out of the far end leaves the step as a delivery in base units and is applied after the level's step, an integer sum, so the order of tiles does not matter. The outflow limit on the far end is against its true amount, over all its links. The far end has no link of its own on that face | Integer flux crosses, so the total stays exact, and neither side keeps a copy of the other's state. Applying deliveries after the step keeps a tile's step a pure function of its window, which exact skipping and thread independence rest on |
| When is a tile not stepped | When its last step changed nothing and none of its inputs changed since: its neighbours' border columns, sources, solids, hand-overs. The step is a pure function of those, so skipping is bit-identical to stepping | Exact, and it needs no threshold. A static body and a lake at rest cost no step |
| The slow tail | Not a scheduling policy (decided after step 3a built one, see section 5). The friction law gets a settle drag: `c' = c* / (1 + kappa |c_old| + lambda)`, with `lambda` nonzero only while the link is moving, slower than a speed setting (what a presenter cannot show) and not driven: not accelerated in its direction of motion by gravity and advection on this step. The rate is a setting too. Residual motion (coasting, the decelerating half of an oscillation) then decays exponentially, link by link, down to the kernel's rest rule; a flow the head drives, from rest or as a steady slow river, never takes the drag; the state is an exact fixed point and exact skipping applies. Both settings belong to the set, are off in the simulation crate, and are chosen by the plugin's service | Chezy friction alone decays an oscillation as `1 / n`: two basins took 54 simulated minutes to reach exact rest. The drag is local and deterministic, needs no threshold on a tile, and a far field of ripples under the speed dies within a distance the rate sets, so it stays asleep beside a moving region. Linear drag at every speed was considered and rejected: at a rate that settles a lake in seconds it exceeds Chezy's at river speeds and would slow rivers. The drag on every slow link, driven or not, was built first and rejected by its own measurements: a flow from rest settled at `g S / rate` wherever that is under the speed setting, so lowland slopes never started to flow. A tile-level policy that forces sleep holds a state that is not a fixed point, so it needs islands and held regions, and a region wakes as a whole while anything beside it moves. A viscous substance's own linear friction (`3 nu u / h^2`) is a different, physical term and comes with the first viscous substance |
| Thin films | A retention depth: an opening whose upwind depth, counted with the amount in transit, is at or under it carries nothing and its link is at rest, keeping its remainders. Above it the law is unchanged. A setting of the set, zero in the simulation crate (then the law is today's, bit for bit); the plugin's service sets it, and a solid surface may give its own with the solids contract | Every flood model has this threshold (LISFLOOD-FP's depth threshold, HEC-RAS's wet and dry tolerance), and it is physical: a surface holds a film by roughness and surface tension. Without it a film a few units deep never rests: its units are owed in fractions to several links and lanes, none completes one, and its tiles never sleep. Keeping the remainders, where the dry rule clears them, is what makes the retained state a fixed point: clearing would give the film its head back and start it again. The settle drag does not cover this, since gravity drives a film |
| Coarse levels and shores | A coarse segment carries a storage relation built from the floors of the level below it (subgrid bathymetry: Casulli 2009; the unit catchments of CaMa-Flood). Its level is then the level its children would have | With a prism, a coarse shore cell holds the wrong amount for its level, and each refinement near a shore would start a wave as the view moves. Hiding that with a blend would be a patch. The relation is the graph node's, one owner |
| Which level owns an area | The finest one present. A level boundary is a set of links between a coarse segment and the fine segments beside it; integer flux crosses it | No double state, and the total stays exact |
| Rates | Each level steps at a power-of-two rate chosen from its awake tiles' depth and speed (the kernel's step policy). Rates nest and are synchronous, never staggered in phase; neighbouring levels are at most one rate apart; a rate drops at once and rises one step at a time on an aligned step (what the graph tier measured: a staggered phase biased depths, ungraded rates gave a limit cycle). A tick is a fixed sequence of level steps, the coarse step first and then the finer steps of its interval, each a pure function of the state before it. A rate change rescales the Courant velocities by a shift | Deterministic for any thread count; deep water or a fast flow costs substeps only on its level |
| Non-uniform column areas (a cube-sphere face, f3) | Decided in f3. A storage relation is also how a column whose area is not the unit area gets its head | The same mechanism, so f3 does not add a second one |

### What later phases delete

| Phase | Goes |
|---|---|
| f2 | `water/feature/src/simulation.rs`, `interaction.wgsl` and the sim textures; every setter on `WaterSimPass`; `surface_query.rs`'s pass API and `WaterSurfaceQueryConsumer`; the row-0 draw and its readers; the dead row fields; `GpuWaterVolume::default_*`; `WATER_WORLD_PERIOD`; the authored shore map as an input (the shore fields are derived from the fluid's depth); the voxel plugin's copy of the swash model and its string keys; the legacy `PhysicsComponent` water hitboxes; `meshes/examples/rapier_salva.rs` and its salva dependency |
| f3 | `WaterTerrainProvider`; the flat surface grid and its 60 km skirt; the Y-up assumptions listed in section 1 |
| f4 | `WindComponent` in the foliage plugin and water's wind join; `cloud_wind`; the sky's first-row and first-light selections where the atmosphere domain replaces them; the weather cube as a private resource |
| f5 | The single-publisher `media` and `sun_transmittance`; the fog's smoke noise mode and `SMOKE_DRIFT`; `GlobalFogComponent` and `LocalFogVolumeComponent` as their own rows (they become fluid bodies, with a migration); the underwater pass's private medium; fog's `set_active` and `FogUniforms` |

## 5. As built

### f1 step 2: the column kernel (before step 1)

The kernel was the design's first risk (section 3.11), so it was built
first, alone, in the `fluids_sim` crate (pure integer Rust, no dependency,
no float token in the library; a test checks that). Its derivation is the
crate's `KERNEL.md`, its units `UNITS.md`. The plugin repository does not
exist yet, so the crate is not in a PR.

**What it is.** A staggered scheme: amounts on segments, velocities on the
links between them.

| Piece | As built |
|---|---|
| Units | Heights `i32` in steps of 2^-14 m. One amount unit is 2^-18 m^3 at every level, so hand-overs between levels move integers. Amounts `i64`, totals `i128`. A link's velocity is its Courant number in Q60 |
| Step | Five phases (heads, momentum, raw flux, outflow limit, apply). Each is a pure function of the arrays the phase before it wrote, and every reduction is an integer sum, so the visiting order and the thread count cannot change a bit |
| Balance | Hydrostatic reconstruction against each link's floor (Audusse 2004): a lake at rest over any bed, with dry islands, has zero force on every link, exactly |
| Advection | Momentum conservative on the staggered grid (Stelling and Duinmeijer 2003), as a convex combination of neighbour velocities, so shock speeds are right and no new extremum appears |
| Flux | `depth x velocity` truncated to an integer, the fraction carried on the link. Each segment counts the fractions on its links as amount in transit when its head is computed. Without that the heads see a one-unit error a step on every face, and a basin's energy grew 60 % in 2,000 steps |
| Drying | An outflow limiter scales a segment's outgoing fluxes so it gives at most what it holds. Amounts cannot go negative at any step size |
| Rest | Integer amounts cannot always be level. A face stops when no one-unit transfer across it lowers the potential energy and its kinetic energy is under that of one unit. Every total has a rest state; the slope it can leave is one unit a face (0.24 mm a metre at 0.25 m cells) |
| Segments | A full segment under a ceiling is a Preissmann slot: its head rises `K` a unit above capacity, with `K = floor(1 / (4 G H))`, the stiffest slot the explicit step can carry. Confined and open flow are the same code |
| Step policy | The caller picks substeps so `(|u| + sqrt(g h)) dt / dx <= 1/2`; velocities are clamped to a Courant number of 1/2 |

**Gates** (run again in review, release build, same numbers as the build
reported):

| Gate | Result |
|---|---|
| Lake at rest: rough bed, dry islands, submerged caves, a reservoir edge, at levels 0 and 3 | Every flux zero after each of 10,000 steps, state bit-identical |
| Ledger | The total equals the initial total plus what reservoirs booked, after every step of every test |
| Dam break, wet bed (Stoker), cells of 1, 0.5 and 0.25 m | L1 error 0.581, 0.406, 0.244 m^2 over a 100 m channel; order 0.63 (a monotone first-order scheme is bound between 1/2 and 1); shock speed within 0.023 m/s of 3.105 |
| Dam break, dry bed (Ritter), same cells | L1 0.743, 0.514, 0.335 m^2; order 0.58; the front at 0.25 m cells within 0.02 m after 4 s |
| Sloshing basin | The period matches the scheme's own dispersion relation to 5.7e-5 and the analytic period to 3.8e-5; the amplitude after 8 periods is 0.2496 of 0.25 m. A 1 cm seiche (164 units) runs 3.8e-4 long, from the rest rule at its turning points |
| Order independence | Reversed, shuffled and tile orders and 2, 3 and 4 threads: identical bits for 400 steps of a scene that reaches wetting, drying, caves, a reservoir, friction and the outflow limiter (130 segment-steps) |
| Two basins under a wall | The passage fills and pressurises; the basins come to rest 13 units apart (0.8 mm) against a derived bound of 399; the level matches the one the total gives. A sealed chamber keeps its total for 20,000 steps |
| Throughput, one core, 512 x 512 columns | **Fails.** 4.7 million column-steps a second moving, 5.4 at rest, 1.9 with caves, against a target of 50. Measured while another build held the machine, so a lower bound |

**What this decides.**

- The first risk in section 3.11 is settled for one level on a plane: an
  integer kernel is conservative, well balanced, order independent and
  first-order accurate.
- The throughput target is not met and the design keeps it. The scheme
  needs a few multiplies and one division a link. Read from the code (not
  yet profiled), the cost is in the layout: seven passes over a general
  link graph through index tables, 128-bit intermediates on every path (a
  128-bit division in the friction term on every moving link), and scratch
  arrays sized without regard to cache. The next piece of work starts with
  a profile and is the tile layout step 3 needs
  anyway: columns with one open segment stored densely with positional
  neighbours, the phases fused over a tile, arithmetic at the width the
  bounds allow, and the per-link arithmetic defined once for both the dense
  links and the links of multi-segment columns.
- Exact rest comes late: the two basins took 201,471 steps (28 minutes of
  simulated time) to stop. Quadratic bed friction decays a seiche as
  `1/t`, so the tail is long. Step 3's sleep cannot wait for it. A tile sleeps when
  its energy is under a threshold a presenter cannot show, and the
  amounts it holds stay as they are.

**Limits, by construction.** A slot cannot hold a head below its crown, so
a siphon does not run. A pressure change crosses a confined region at
`dx / (2 dt)`, not at the speed of sound. Friction is Chezy; Manning's
depth dependence comes with substances.

**Not verified.** Throughput on a quiet machine. Coarse levels in a running
hierarchy (only the level constants and a lake at rest at level 3 are
tested). Dam breaks in two dimensions. The cost of mirroring Q60 arithmetic
on a GPU without 64-bit integers.

### f1 step 1, the simulation half: substances and heat

Built in `fluids_sim` beside the kernel (`SUBSTANCES.md` is the
derivation), on branch `fluids/f1-substances` of Plugin_Fluids. The asset,
the plugin's root crate and the wiring into the kernel's tile step are not
built.

| Piece | As built |
|---|---|
| Mass | The conserved quantity across substances, in quanta of 2^-18 g. One unit of a liquid is the kernel's 2^-18 m^3 and weighs its density in g/m^3 quanta, so the kernel keeps unit heights for any liquid. One unit of a gas is 2^-18 m^3 at a reference state, so a gas amount is proportional to moles and pressure is one sum over a cell's slots. An aerosol's unit is authored |
| Fractions | A conversion that does not divide leaves its fraction of a unit in the cell's slot. It is mass and the ledger counts it |
| Energy | An integer count of quanta of 2^-18 mJ, chosen so an energy in J/kg and a heat capacity in mJ/(kg K) enter with no rounding. Temperature is a view: energy over the cell's heat capacity |
| Energies of rows | Each substance has an energy content per kg. A transition's latent heat and a reaction's heat are differences of those, so no cycle of rows can create energy. A row may state its energy; validation refuses a mismatch |
| Table | Authored in integer units (g/m^3, mK, mJ/(kg K), J/kg, rates in parts per 2^24 a second). Validation refuses, with the row and the reason, unbalanced masses, unknown names, cycles that run without energy, and rates past one e-fold a tick. Tags are interned to bits of one `u128` |
| Cell | Four slots of 16 bytes inline (substance id, fraction, amount), an energy, and an extension for a fifth substance: nothing is merged or dropped. Substance ids are global `u16`s, not a tile palette: a palette would save a tenth of a slot and add a remap at every tile edge |
| Uniform tile | A tile of one substance at one temperature stores nothing a cell; its mass and energy follow from the kernel's amounts exactly |
| Transport | Given a segment's limited outgoing fluxes, a controlled rounding (Bacharach 1966; Cox 1987) of the proportional split: each packet carries exactly its flux, each substance is within one unit of its share, and no slot gives more than it holds. Energy leaves by heat capacity |
| Transitions, reactions | Transitions by the enthalpy method: the energy past the threshold sets how much converts. Reactions first order in the first reactant, capped by the others, with the rate's fraction carried |

**Gates** (run again in review, release, same numbers):

| Gate | Result |
|---|---|
| Mass and energy ledgers | Exact after each of 6,000 random operations (transport, diffusion, processes, sources, heat, boundary temperatures). No slot negative |
| Transport | 231,498 shares each within one unit of proportional. A uniform mixture under random fluxes deviates 8.6e-6 against a derived bound of 2.3e-2. A tracer front's centroid is at 111.0524 cells against 111.0527. Orders and threads give the same bits |
| Heating through boiling | Within 1 mK of `T0 + t P / (m c)`. The temperature holds at the threshold. Boiling takes 269,056 steps against `m L / P` = 269,055.3. The vapour's mass is the water's, exactly |
| Reaction | Proportions exact; energy released is units reacted times the row's energy, exactly; the fuel follows `m0 (1 - k dt)^t` within 0.86 quanta; it stops at the limiting reactant |
| Validation, widths | Eleven classes of bad row refused. Earth's ocean is 2^99 mass quanta and 2^119 energy quanta in `i128` ledgers |

**What review sends back.**

- A dilute substance does not move in a slow flow. The split's rounding is
  not carried, so a substance whose share of a flux is under one unit waits
  in its cell. A trace of dye or toxin in a creeping flow would stay
  behind. The time integral of each substance's outflow has to be exact to
  a unit, as the kernel's flux is.
- Cost. A uniform tile costs nothing, but one substance with its own
  temperature in each cell, which is any water whose heat matters, costs
  389 ns a cell-step against the kernel's target of 20, and four slots cost
  1,492 (measured on a loaded machine, not profiled). The cell is an
  array-of-structures with a heap pointer; the kernel's tiles need storage
  classes (uniform, one substance with heat, mixed) as arrays.

**Not verified.** The wiring into the kernel's tile step (tests drive a
ring of cells). The fifth-slot extension at scale. Flow energy is outside
the energy ledger: friction heating and the kinetic and potential energy of
the flow are not counted (water falling 100 m would warm 0.23 K).

### f1 step 2, second round: tiles

Built on branch `fluids/f1-kernel-tiles` of Plugin_Fluids (`KERNEL.md`
sections 8 and 9). Not merged: one gate fails and the throughput target is
not met.

| Piece | As built |
|---|---|
| Tiles | 32 x 32 columns. A tile's step is a pure function of the old state of the tile and of the columns within 3 of it. It gathers that into a window (38 x 38, 192 KiB, sized to a 256 KiB L2), runs the phases on shrinking regions, and writes only its own columns. A value near an edge is computed by each tile that needs it, from the same old state, so every copy has the same bits. The halo costs 16 % more link work |
| Dense and general | A column with one open segment is dense: plain arrays, neighbours by position. Any other column (several segments, a ceiling, a reservoir) is general, in index tables in the same tile. Both run through the same functions in `kernel.rs` |
| Head in one place | `kernel::head`, and the head change per unit added or removed (`Side::rise`, `Side::fall`), which the rest rule and the slot use. A storage relation enters there |
| Arithmetic | The 128-bit divisions are gone (a reciprocal from a table and two Newton steps, always from below, so advection stays a convex combination and friction never reverses a flow). Stored state is still `i64`; gravity, flux and outflow products are still `i128` |
| Summary | Each tile reports whether any flux moved, its largest speed and a kinetic energy measure, for step 3 |
| Deleted | The single-array `Columns` path and its exact reciprocal |

**Gates** (run again in review, release): 1, 3, 4 and 5 pass with the same
numbers; gate 5 now also covers tiles of 4, 7, 16, 32 and 40 columns in
listed, reversed and shuffled orders on 1 to 4 threads, bit for bit. A new
test covers floors below the datum, where the first kernel overflowed in
debug builds. The basins of gate 6 rest 7 units apart (bound 399).

**Gate 6's sealed chamber fails.** It reaches rest at step 20,883, past the
test's 20,000 steps (it was 16,868). A ring of four links between full
segments passes one unit around; each move leaves the potential energy
unchanged, so only friction ends it, and quadratic friction decays as
`1/t`. The arithmetic change moved the rounding by 2^-28 and the run took
another path. The 20,000 was never derived. The gate has to assert rest by
a time derived from the friction law, not by a number that happened to
hold.

**Throughput** (five interleaved rounds against the first kernel, pinned to
one core, machine loaded, so the ratio is the result):

| Scene | First kernel, M column-steps/s | Tiles | Ratio |
|---|---|---|---|
| Moving, 1 thread | 3.5 | 5.1 | 1.47 |
| At rest, 1 thread | 5.3 | 8.7 | 1.66 |
| Every link moving, 1 thread | 1.9 | 2.4 | 1.26 |
| Caves, 1 thread | 1.6 | 1.2 | 0.67 |
| Moving, 4 threads | 9.2 | 16.9 | 1.62 |

The target is 50. The layout was not the main cost: momentum and flux take
61 ns a column at rest and 227 with every link moving. The cause is the
units. One amount unit at every level makes a level's head unit
`delta / 4^L`, so heads reach 2^62, the gravity constant a unit of head
falls by 16 a level (2^-18 at level 0, 2^-86 at level 17),
velocities need Q60, and every product is 128 bits. That cannot be
vectorised and has no practical mirror on a GPU without 64-bit integers.

**Decision: level units and a 32-bit hot path.** At level `L` the kernel
counts amounts in units of one `delta` of depth over a level-`L` cell
(`4^L` base units), so floors, heads and amounts are `i32` counts of
`delta` at every level (131 km of range), velocities are Courant numbers in
`i32`, and no product on the common path passes 64 bits. A column keeps the
part of its amount under one level unit as a remainder that the ledger
counts and hand-overs between levels move, so a coarse column's amount is
still the sum of its children's, exactly. Levels step at rates that follow
their cell size (step 3), which keeps the gravity constant in range at
every level.

### f3, started early: the graph, the storage relation, drainage

Built in `fluids_sim` on branch `fluids/f3-graph` of Plugin_Fluids
(`GRAPH.md` is the derivation). It needed no engine build, so it ran while
f1 waited. Not merged, and nothing here is wired to tiles or to a terrain
kind.

| Piece | As built |
|---|---|
| Storage relation (`storage.rs`) | Level from amount and amount from level, piecewise linear with integer areas, exact and monotone. A parent's relation is the sum of its children's, exactly. A prism is the one-piece case; a closed body adds a crown with a slot. Its rest rule compares the centre height of the moving unit on each side, which is the kernel's rule for full segments. One owner, two users: graph nodes, and coarse column segments in step 3 |
| Link law | Local inertial (Bates, Horritt and Fewtrell 2010; CaMa-Flood): gravity, semi-implicit Manning friction that can only shrink a discharge, no advection. Chosen over level-pool routing, kinematic and diffusive waves, the dynamic wave and implicit network solves as the cheapest law with backwater, reversal, lakes and pressurised pipes that is explicit, local and exact in integers. Supercritical flow is its limit, and that is where columns take over |
| Controls | A weir or sill is a link's floor, an orifice or culvert its ceiling, a valve its opening, which gameplay sets |
| Rates | Each link steps at the largest power-of-two multiple of the base step its stiffness and its nodes' areas allow. Rates are synchronous and nested. A link delivers at the finest rate of its moving neighbours and steps at most one level coarser than them (the grading rule of local time stepping). A link too stiff for the base step has its gravity scaled down: slower than physical, same steady state |
| A slice a tick | A step is a sequence of maps over items, so it can be cut into slices of any size with identical bits |
| Activity | A calendar of moving links. A change to a node's amount wakes its resting links. A resting link's law reads only its two nodes' amounts, so skipping it is exact |
| Drainage builder | Priority-flood (Barnes 2014) over an abstract cell complex: fill, receivers, accumulation, lakes with their storage relations and spill links, the depression hierarchy, reaches, the sea. Deterministic. An edit rebuilds only the cells and nodes whose fill, receiver or accumulation changed, and the result equals a full build with the total unchanged |
| Hand-overs | `materialise`, `fold_back`, a reach's discharge into a tile edge and an edge's outflow into a node, as pure functions |

**Gates** (all pass in review's release run; the numbers are the build's):

| Gate | Result |
|---|---|
| Rest | 120 nodes of five storage kinds, 306 links, every link forced awake for 10,000 steps: zero flux, bit-identical |
| Two tanks and a pipe | Frictionless period 33.6311 s against the scheme's 33.6296; amplitude inside its derived bounds |
| River | Manning's normal depth held within 5e-7 m; outflow equals inflow to 1e-7 over 6 h; the kinematic front within 0.85 % of its celerity; the backwater curve behind a weir within its bound at every reach |
| Lake | Holds every unit until the spill, then sits at the weir head within 2e-10 m |
| Drainage | A tilted plane, a crater with its exact volume, nested depressions, a notch, 20 random edits: each incremental result equals a full build |
| Order, threads, slices | 3,000 nodes, 8,387 links: sequential, shuffled, 2 to 4 threads and slices of 1, 7 and 100 give the same bits |
| Edits while running | Split, merge, add and remove with the ledger held |

**Scale** (one core, loaded machine): 2^20 reaches at 209 bytes a node and
115 a link. A law step costs about 2 microseconds. A planet's network
averages 128 law steps a base step at the rates its reaches take, about
0.25 ms a tick; a day at rest costs 1 ms. Drainage builds 3 to 5 x 10^5
cells a second; digging a 5 x 5 pit on a 1024^2 terrain took 280 ms,
because accumulation changes all the way to the sea.

**For f3 proper.** The law step is `i128` and slow for the same reason the
kernel was. Reaches are prisms with no floodplain. The builder is
sequential and has not run on a cube-sphere. An edit should not rebuild
reaches whose accumulation changed by an amount that changes nothing.
Stability with mixed rates is gated, not proven. Exact rest takes
simulated hours (29 in one case), so the graph needs step 3's policy for
the slow tail as tiles do.

### Substances, second round, and the decision it leads to

Built on `fluids/f1-substances` (commit `6e79f6d`). Review read the report
and the derivation and did not rerun this round's gates, because the part
that changed is the part the decision below replaces.

**What the round did.** A dilute substance now moves with the flow: each
slot carries a rounding remainder per link, and a dye at 1.2e-4 of the
mixture in a flux of 3 units a step advances 11.2 cells against an exact
11.0 over 60,000 steps. Storage became tile classes held as arrays:
uniform (nothing a segment), one substance with heat (28 to 32 bytes), mixed
(248 bytes).

**What it costs** (pinned to one core, machine 29 to 62 % loaded):

| Class | ns a segment-step |
|---|---|
| Uniform | 0 |
| One substance with heat, one temperature | 47 |
| One substance with heat, varying | 91 |
| Mixed, 1 slot | 425 |
| Mixed, 2 slots | 1,122 |
| Mixed, 4 slots | 2,161 |

**Why this formulation is rejected.** It keeps the kernel's flux `F` as the
authority and splits it among the substances afterwards. The split must
then round a slots-by-links matrix so that every packet sums to `F`, every
slot's shares sum to what it gives, and nothing is over-drawn. That needs a
controlled rounding, remainders that outlive their slot as zero-mass ghost
rows, evictions when a cell is full, and a fallback for the case where no
valid rounding exists, which the build could not prove never happens. A
slot costs about 520 ns. Every gas cell of f5 is a mixed cell, so this
cannot be the path.

**Decision: components, not a split.** Each conserved quantity of a segment
(each substance's amount, its energy) is moved by the kernel's own flux,
limit and apply phases, with the same link velocity and its own carried
remainder: `X_s = a_s x phi + r_s`, where `phi` is the fraction of the
segment the link carries this step. A segment's volume is the sum of its
liquid amounts; the total flux is the sum of the component fluxes, not an
input they must add up to. No matrix is rounded, nothing is coupled, a
dilute substance moves because its remainder is carried, and a slot costs
one multiply a link. A single-substance tile is the one-component case,
which is the kernel as it is. This lands in the kernel after its
32-bit round.

**Kept from the substances work:** the units (mass and energy quanta), the
table and its validation, energy content per substance, the enthalpy
method for transitions, the reaction law, the views, the tile classes as a
storage idea. **Goes:** `transport.rs`'s split, ghost rows, evictions and
the relaxation fallback.

### f1 step 2, third round: level units and the 32-bit path

Built on `fluids/f1-kernel-tiles` (commits `67ae145`, `9598ba8`); `UNITS.md`
and `KERNEL.md` section 9 are rewritten for it.

| Quantity | As built |
|---|---|
| Heights, amounts | `i32`. A height is a count of `delta`; an amount at level `L` is a count of level units (`4^L` base units), up to 131 km of depth |
| Remainder | The part of a column's amount under one level unit, in base units, per column above level 0. The step never touches it. `levels.rs` holds the hand-overs (`split`, `join`, `add` with its carry, `coarsen`, `refine`), exact in base units |
| Step | A level steps with `dt = 2^L / (60 n)`, so `dt / dx = 1 / (15 n)` and the gravity constant is the same at every level |
| Velocity | A Q62 accumulator in `i64`, so a force of 2^-16 `delta` of head still registers at 4,096 substeps. Its high word, Q30, is what the flux, friction and the rest rule read |
| Products | None wider than 64 bits on the step's path; most are 32 x 32. One reciprocal serves advection and friction when they share a denominator |
| Window | 104 bytes a column (was 136); the tile stays 32 x 32 |
| GPU mirror | Every product has the shape a 32-bit GPU computes; the 64-bit stored values become pairs of `u32` with carries |

**The chamber gate.** Its bound is now derived: with Chezy friction an
oscillation's amplitude obeys `dA/dn = -(4 / 3 pi) kappa A^2`, so every face
is under the rest rule's threshold by `N = 3 pi / (4 kappa c_th)` steps.
No state rests never, and the rule did not change. The chamber rests at
19,056 steps and the basins at 198,665. The bound is loose (about 2,000
times the measured step), because it leaves out advection and the wider
bands of full segments, so it proves rest and does not predict its time.

**Gates** (run again in review, release; the build reports debug too): all
pass. The dam-break errors moved in the fourth digit (Stoker 0.58182,
0.40650, 0.24356; orders unchanged at 0.628 and 0.575). The sloshing
period at the resolution limit is 4.3e-4 off the scheme's (was 3.8e-4,
budget 8.2e-3). Gate 5 holds over 31 runs. New tests cover the widths at
levels 0 and 17, the hand-overs, and the remainders.

**Throughput** (five interleaved rounds, pinned, machine 39 to 65 %
loaded; M column-steps/s):

| Scene | First kernel | Tiles | Level units |
|---|---|---|---|
| Moving, 1 thread | 4.9 | 6.8 | 11.4 |
| Every link moving, 1 thread | 2.6 | 3.9 | 7.6 |
| Caves, 1 thread | 1.9 | 1.8 | 2.7 |
| Moving, 4 threads | 8.7 | 15.8 | 21.9 |
| Every link moving, 4 threads | 6.4 | 10.4 | 18.2 |

The target of 50 on one core is not met. Momentum and flux are now 70 % of
a step and bound by instruction count: about 115 cycles a link. The
compiler does not vectorise that loop. Since every product is 32 x 32, a
four-lane AVX2 momentum is the next step in speed, with a test that it
gives the scalar path's bits. It comes after the momentum function stops
changing (friction, below).

**A defect found: friction freezes coarse levels.** Friction is explicit
and clamped so it cannot reverse a flow. At a coarse level the friction
factor per Courant number is large (200 at level 17 in one metre of
water), the decrement exceeds the velocity, and the clamp sets it to zero
every step: a cave that should fill never does. The fix is the
semi-implicit form the graph already uses, `c / (1 + kappa |c|)`, which is
stable at any depth and keeps the steady flow. The test for it asserts
level 0 only until that lands.


### f1 step 2, fourth round: components in the kernel, semi-implicit friction

Built on `fluids/f1-core` of the plugin (commits `d5b7324` to `240cff4`),
which merges the kernel and the substances lines. `SUBSTANCES.md` is
rewritten for it; `KERNEL.md` section 7 holds the friction law.

**Components.** Every conserved quantity of a segment is a lane the
kernel's phases C to E move: each substance's amount, and the energy.

| Part | As built |
|---|---|
| The fraction a link moves | `phi = x0 / V` (Q30), `x0` the kernel's share of the upwind segment and `V` its liquid volume. Exactly the transport velocity when the opening's floor is the segment's floor and nothing is in transit; otherwise one reciprocal an upwind segment, shared by its links |
| A lane's flux | `X_s = a_s phi + r_s`, `F_s = trunc(X_s)`, its own remainder a link. Limited against its own amount and applied by the kernel's functions |
| Volume | The sum of the liquid lanes. A link's volume flux is the sum of their fluxes. Gases and aerosols in a column are carried and are not in the volume |
| Energy | `E = eps V + rho` plus a part the step does not touch. `eps F` leaves with the volume, exactly; `rho` is a lane at the same fraction. A segment at one temperature moves no division |
| Storage | Four tile classes: Empty, Uniform (one liquid at one energy: nothing beyond the kernel's arrays), Heat (one liquid, energy a segment: 40 bytes a dense segment), Mixed (`40 + 16 p` bytes with `p` lanes, 24 a lane above level 0). The class follows the contents after every step; a class change moves the same integers between arrays |
| Ids | Global `u16` substance ids, ascending in a tile's lane list. No tile palette |
| One liquid | A window of one liquid at one energy runs the kernel's dense step, with no component code in it |

**A lane's remainder when its last unit leaves.** The remainder on the
link belongs to the units that crossed. On the next step it passes to the
next link along the same axis, when that link moves the same way out of
the segment the units entered. Without this a dilute substance left a
leftover on every link it crossed and moved at a quarter of the flow's
speed; with it the total of the remainders is kept and the substance's
centre advances by `phi` a step to within the remainders on the links
ahead of it. The rule follows the axis, so a remainder at a corner of the
flow stays where it is and clears when both ends of its link are empty of
the substance: progress of under one unit is lost there, never mass. The
plugin's document does not yet say this; it is added in the next round.

**Friction** is now semi-implicit (Bates, Horritt and Fewtrell 2010):
`c' = c* / (1 + kappa |c_old|)`, in integers of at most 64 bits, with the
coefficient from each substance's row (a mixture's is the volume-weighted
mean, a link's the mean of its two segments'). It cannot reverse a flow,
and its fixed point is the Chezy steady state at any depth. The level-17
cave that never filled now fills and pressurises. The steady velocity is
within a bound derived from the run's integers at levels 0, 8 and 17
(1.8e-6, 1.3e-8 and 6.8e-9 measured against 2.6e-6, 2.8e-8 and 1.0e-8).
With it the chamber rests at 11,657 steps and the basins at 195,051.

**Gates** (run again in review, release and debug): all pass.

| Gate | Result |
|---|---|
| Frictionless scenes against the kernel before components | The same 22 state hashes as `9598ba8`. Review recomputed them on that commit in a separate checkout |
| Order independence with components (gate 5, mixed scene) | 9 runs of 300 steps identical bits, every class present |
| Ledgers | Volume, mass and energy exact after every step and edit |
| Water and dye 1:1 | Equal in every segment after every step |
| A gas tracer in a uniform flow | Within 2.0 units of exact upwind, against a derived bound of 52 |
| Dilute tracers (1 to 50 units) | Lag 0.28 to 1.0 cells, against derived bounds of 0.52 to 2.0 |
| A warm inflow into a cold basin | 305,137.684 mK against an exact 305,137.687 |
| Boiling, a reaction | 16,816 steps against 16,815.96 predicted; within 0.86 quanta against a bound of 2 |

**Cost** (five interleaved rounds against the kept executable of
`9598ba8`, pinned, the machine 22 to 69 % loaded at one thread; ns a
column-step, medians):

| Scene | Before | Now |
|---|---|---|
| One liquid, moving front, 1 thread | 74.9 | 89.3 |
| One liquid, every link moving, 1 thread | 123.5 | 152.6 |
| One liquid, at rest; caves, 1 thread | 83.5; 353.5 | 82.5; 353.8 |
| Heat (one liquid, a temperature a segment), 1 thread | | 541.8 |
| Mixed, 2 lanes and the energy, 1 thread | | 666.7 |
| Mixed, 4 lanes and the energy, 1 thread | | 855.1 |

Two things are not good enough.

- **One liquid is 16 to 23 % slower where links move.** The build
  attributes it to the semi-implicit law's second reciprocal (of `1 +
  tau`), from reading the code, not from a frictionless A/B. The vector
  momentum round measures it and chooses the form: while `tau` is under
  2^-8 the factor `tau / (1 + tau)` is `tau - tau^2 + tau^3` to within one
  count of Q32, with no reciprocal.
- **The component path has a fixed cost of about three dense steps.** A
  Heat tile costs 381 ns a column-step in the profile against 124 for the
  same waves as one liquid at one temperature, and each further lane adds
  about 50. The lanes are cheap; the path around them is not: its links
  read their neighbours by index where the dense step reads them by
  position, and the step allocates vectors on every call. Any water with
  a temperature field is a Heat tile, so this path is the common one. The
  next round gives it the dense step's positional form and takes the
  allocations out; the expected cost is the dense step plus the lanes'
  share of phases C to E.

**Not built: diffusion.** Lanes that round on their own send unequal
volumes across a link, which would move a lake at rest. The way to add it
is one joint rounding of a link's lanes against a zero sum. No gate of
this phase needs it.

**Not verified:** that the remainder hand-on always finds its giving link
inside the halo of 3 for links that are not on the grid (segment links in
caves). Review traced it for grid links; the mixed gate 5 scene has caves
and passes at tile sizes 4 to 32.

**Deleted:** the split-and-round transport, its ghost rows, evictions and
relaxation fallback (`transport.rs`, `round.rs`, the old `tile.rs`); the
explicit friction law; the wide-arithmetic helpers nothing calls.

### f1 step 2, fifth round: the component path, and what friction costs

Built on `fluids/f1-core` (commits `a036b29` to `fa40363`). No result
changed: state hashes of the component path were recorded first, at
`240cff4`, and every scene keeps them.

| Part | As built |
|---|---|
| Layout | `tiles.rs` (3,100 lines) is now `sim/src/tiles/`: the window, the dense step, the component step, classes and settle, scheduling, the edit and read APIs, construction |
| The component step | The dense step's positional form: grid links read their neighbours by position, the lanes are the inner loop, patches and segment links keep the index path. It gathers only the lanes its window holds |
| Allocation | A warm step allocates nothing, dense or component (`tests/allocations.rs`, a counting allocator). The one case that does is a lane list growing when a substance first enters a tile; the capacity stays |
| The remainder hand-on off the grid | Derived for patches and segment links: a hand-on can change a written value only when the downwind segment is within one column of the tile, and every link touching such a segment is computed in each window. A dye through cave links across tile edges gives the same bits at tile sizes 4, 7 and 32 |
| The float check | `tests/no_floats.rs` walks every file under `src/` (22, 10 of them in `tiles/`) and asserts it read the tile modules. After the split it had been scanning the top level only |

**Cost** (the machine was 60 to 100 % loaded by another build throughout,
so the firm numbers are thread cycle counts; ns are the earlier quiet
profile scaled by them):

| Scene | Before, ns a column-step | Expected | Now | Now / before, cycles |
|---|---|---|---|---|
| Heat | 381 | 240 | about 330 | 0.86 |
| Mixed, 2 lanes | 481 | 290 | about 400 | 0.82 |
| Mixed, 4 lanes | 583 | 395 | about 520 | 0.90 |

The estimate was the dense step plus 51 ns a quantity plus 15 fixed. The
positional form did remove the index tables (the part of the link phases
that does not depend on lanes fell to the dense step's). The gap is in
three places the profile names: a lane's flux costs 26 ns a link where 14
was assumed (three reads, three branches and two writes through checked
slices, link by link); the hand-on sweeps every link of the window once
more; and the energy does a 128-bit multiply a moving link and a 128-bit
division a segment whose inflow came at another temperature, where the
values fit 64 bits. A Heat tile is still 2.7 dense steps. The next round
on this path makes the lane loop run over row slices, builds the hand-on
list in the flux phase, and takes the energy to 64-bit arithmetic.

**Friction, measured** (cycles a column-step, every link moving, five
interleaved rounds):

| Build | Cycles |
|---|---|
| Before components, explicit friction | 496 |
| Before components, no friction | 486 |
| Now, semi-implicit friction | 677 |
| Now, no friction | 447 |
| Now, with `tau` in place of `tau / (1 + tau)` (a timing probe; wrong results) | 537 |

Without friction the step is no slower than before components. The
semi-implicit law is 54 % of a moving step, and the reciprocal of `1 +
tau` is 140 of its 230 cycles, in each link's dependent chain. So the
momentum round's first change is the reciprocal-free form while `tau` is
small, before any vector work.

**A dilute substance around a bend.** The hand-on follows the axis, so
where a trace's tail turns a corner the remainder on that link stays
behind. A trace of `A` units lags by at most `n / A` cells a bend, `n` the
links where its tail turns. It is bounded for one bend and adds up over
bends, so a trace of a few units in a vortex trails the water that carries
it; no mass is lost. The rule that would remove it (hand the remainder to
the downwind segment's outgoing link that moves the most of the
component, on any axis) keeps order independence and the halo. Not built:
the lag is under a cell for anything but a trace of a few units.

**Found while measuring:** compiles went through sccache, and scratch
copies of the crate built into the same target directory reused each
other's output; one test run picked up a probe build. Scratch copies now
get their own target directory and builds run with the wrapper off.

### f1 step 2, sixth round: the component step in rows

Three changes to the component step, none of which changes a result:
every recorded state hash is the same. `SUBSTANCES.md` section 9.3 has
the tables.

| Change | As built |
|---|---|
| The step's energy in 64 bits | A link's volume flux is at most its source's volume, and a segment's `eps V` is at most 2^62 energy level units, so `eps F` is a 64-bit product. A segment's net can pass 64 bits (four sources of 2^62 each) and stays a 128-bit sum. The new energy is checked in `[0, 2^62]` and split by one 64-bit division. A Uniform tile's segments are checked as they enter a component window, since edits change their amounts at one `eps` |
| The hand-on visits possible givers only | The flux phase records a link and lane whose old remainder is nonzero and whose upwind segment holds none of the lane. The hand-on tests the rest for those, instead of sweeping every link and lane |
| Lanes as rows | The flux phase computes a row's per-link values once (velocity, share, fraction, upwind side), then each lane's flux over the row without branches. Outflows, limits, nets and the apply run a lane over row slices; a segment's nets are gathered from its four links instead of scattered to both ends. Patches and general links keep the scalar path. Each row form has a test that holds it to the scalar form on the same inputs, and the 64-bit energy one against a 128-bit form at and around 2^62 |

Cycles a column-step on one pinned thread, five interleaved rounds:

| Scene | Before | Energy | + hand-on | + rows | Expected | Rows against hand-on, paired |
|---|---|---|---|---|---|---|
| Waves (dense, unchanged code) | 650 | 646 | 630 | 618 | | 0.98 (0.90 to 1.08) |
| Heat | 2230 | 2107 | 2048 | 1480 | 1450 | 0.72 (0.61 to 0.93) |
| Mixed, 2 substances | 2647 | 2633 | 2491 | 1815 | 1836 | 0.73 (0.63 to 0.99) |
| Mixed, 4 substances | 3588 | 3523 | 2962 | 2291 | 2492 | 0.70 (0.65 to 0.98) |

A Heat tile now costs 2.4 dense steps (3.4 before this round on the same
run). The largest gains are in the limit and apply phases, where the
link-major form scattered every lane's net. The flux, outflow, net and
apply loops are packed on the SSE2 baseline; the limit (a division) and
the 128-bit energy gather are scalar.

**A measurement that compared a build with itself.** The round's first
cycle runs showed the row form no faster, and slower on mixed tiles. The
build script extracted each commit with `git archive`, which gives files
their commit time, into a target directory the copies shared; cargo then
kept the library already built. The profile builds, which patch the
library, disagreed with the cycle builds, and two commits built back to
back gave identical code. The script now touches the copy and cleans the
package before each build, and the numbers above are from builds made
that way. A comparison executable is trusted only when it is shown to
differ from its baseline.

**Not verified:** more than one thread, wall-clock time, runs longer
than 50 steps, and vectorisation on targets other than the SSE2
baseline.

### f1 step 3a: exact tile skipping

Built on `fluids/f1-skip`, merged into `fluids/f1-core`. `KERNEL.md`
section 10 holds the argument.

| Part | As built |
|---|---|
| The rule | A tile's step is a pure function of its window: the tile and its eight neighbours before the step. When no tile of a window changed in the last step and nothing was written to any of them since, the tile is not stepped, and it holds the state stepping would give |
| Changed | Exact: the tile's state differs after the step in any bit (amounts, velocities, flux remainders, fluxes, class, every lane and energy array, process remainders), or its base remainders differ, or a flux moved, or a reservoir or a process booked something, or a segment's outflow was limited. With processes the comparison runs after the process pass |
| The queue | The set keeps the tiles the next step visits: the windows of the tiles that changed or were edited. Building it costs in proportion to those tiles. A step of a world with nothing awake visits no tile |
| Writes | Every write between steps goes through one function, `edit_tile`, which queues the tile's window. A test steps every edit entry point against a set with skipping off |
| Start | A new set queues every tile that holds anything; one step shows which are at rest. A change of the level's constants or the table queues them again |

| Gate | Expected | Measured |
|---|---|---|
| Same bits as stepping every tile | Equal state hash after every step | Gate 5's two scenes, a dam break, a sloshing basin and the two basins run to exact rest (196,000 steps), at tile sizes 4, 7 and 32, four schedules each |
| Rest costs nothing | One step of each tile, then none | Every scene, Heat tiles included: zero tile steps for 10,000 steps |
| Cost follows what is awake | A world with 16 times the tiles steps the same tiles | The same translated tiles for all 67 steps before the disturbance reaches an edge |
| Wake reaches only where the signal can | After `k` steps, the stepped tiles lie within one tile of the columns within `3 k` of the edit | Held every step; asleep again after 4,511 steps |
| Ledger through sleep, wake and edits | The total equals initial plus booked after every step | Held |

A moving dam break steps 76 of 256 tiles a step, 41 ns a column-step over
the whole grid against 92 with every tile stepped. Where every tile moves,
detecting change costs nothing measurable: the comparison stops at the
first differing byte.

**A quiesce policy was built and removed.** The step 3 design put a
tile-level policy on top for the slow tail: under a head and a speed
threshold for a number of steps, zero the velocities and skip the tile.
What building it showed:

- As specified it never slept, and when only the quiesced tile was held
  the ledger broke, because its neighbours had been stepped against
  velocities that were then zeroed.
- Holding the whole window, 21 tiles were stepped on every step after an
  edit, for ever.
- It slept only with islands (a region quiesces together and is held
  together). A region then wakes as a whole while anything beside it
  moves: in a connected body with one lasting disturbance nothing stays
  asleep, which is the case the policy was for.
- Its head threshold had to exceed the stiffest pressurised segment's
  static band, 5 to 7 cm in the test scenes.

The common cause: a quiesced state is not a fixed point of the step, so
it can only be held by force. The slow tail is therefore the friction
law's (the settle drag in the step 3 table), and no scheduling policy
puts a moving tile to sleep.

**Not verified:** throughput on more than one thread with skipping; a
scene that reaches a limited segment whose state does not change (the
condition is tested on the comparison itself).

### f1 step 3b: definitions as graph nodes, the whole-node hand-over

The graph tier (built early as f3's proof) is merged onto the current
line, and a node now holds what a segment holds. `GRAPH.md` sections 2a,
4a and 11.

| Part | As built |
|---|---|
| A node's contents | The tiles' exchange form: the mass of each substance and the sensible energy. The contents are the one authority; the amount the storage relation reads and the node's fluid kind (nothing, one liquid at one energy a unit, or anything else) are derived from them and cannot be set on their own. The volume rule is the tiles' (`Lanes::liquid_units`) |
| Kinds of definition | Dynamic: a node that links, sources, edits and hand-overs change; one nothing changes costs no step. Held: restored to the contents it was built with after any step that changed it, the difference booked. Level: its amount follows an integer function of the step, the change booked at the node's composition and temperature |
| Materialise | The columns must cover the node's region exactly and hold nothing. Each column's share is in proportion to its exact volume below the node's exact level; the liquid volume is shared first, then each liquid over what is left of every column's volume, carried substances with the volumes, the energy by heat capacity. Every share comes from one largest-remainder rule (`handover::apportion`, which refinement between levels now calls too), so every mass and the energy sum to the node's. The node is marked materialised and holds nothing; its relation stays as the region's geometry |
| Fold back | Only columns at rest: every link touching them has no velocity, flux or remainder, so no kinetic energy is lost. What the columns hold adds to the node, whatever class their tiles became, and the tiles become Empty |
| Links | A link moves fluid only between nodes that hold one liquid at the same energy a unit, or into an empty node. Any other pair is refused with a stated message until f3 gives links the kernel's component rule |
| The ledger | The graph books volume, mass and energy with the tile set's ledger type; a hand-over books the same integers on both sides, so the world's total does not move |
| Refused | A partial cover, a column that is a reservoir, a held or level node or one fed by a source being materialised, a node whose links are not at rest, removing a node into a level node |

| Gate | Expected | Measured |
|---|---|---|
| Round trip, levels 0, 8 and 17, five kinds of contents, amounts under one level unit included | The node bit for bit; one liquid at one energy stays Uniform | Equal; 8 Uniform tiles, all Empty after fold back |
| Conservation through a change (pour a second substance and heat, step to rest, fold back) | The node's masses and energy equal before plus booked | Equal at rest after 96,684 steps |
| A static world | 10,000 ticks visit no node, link or tile | (0, 0, 0) |
| A level node | Its level is the function's value after every step; booked volume, mass and energy equal the change | Exact for 3,000 steps |
| Materialise at rest | Heads differ by at most one unit, which the kernel's rest rule holds | 428 columns, no bit changed in 1,000 steps |

A fix the hand-over needed in the tile classes: a tile of one liquid at
one energy a unit, written through the edit API above level 0, was
classed Heat, because the test read the energy's parts and not its
value. Recorded state hashes are unchanged.

**A film that never rests.** Found by this step's conservation gate on
partly dry ground. A column held 2 units (1 of water, 1 of a second
liquid) above a lake, with three wet links leaving it. Its links'
remainders already owed nearly all of it: gravity and the share read the
head with the amount in transit, 349 parts in 65,536 of a unit, not the
2-unit depth. The owed fractions are spread over three links and two
lanes, none can reach a whole unit, so no unit ever leaves. Once the
share is under the volume the lanes' fraction rounds to zero, the
remainders stop, gravity balances friction at a small velocity, and the
static rule, which reads the integer heads, never applies. The links
move for ever, carry nothing and keep four tiles awake.
`tests/thin_film_drain.rs` reproduces ten steps of every link bit for
bit. The kernel's claim that every state comes to rest is false for this
state. The rule that ends it is decided in the step 3 table (retention)
and is the momentum round's.

**Not verified:** a node handed over into a region with a reservoir
(refused), graph links with a materialised end (they rest), whether
films of one unit drain (only the 2-unit one was traced).

### f1 step 3a', the momentum round: the factor without a reciprocal, the settle drag

`KERNEL.md` sections 3, 7 and 10; costs in `SUBSTANCES.md` 9.4 and 9.5.

| Part | As built |
|---|---|
| Friction's factor | `W = x / (1 + x)` is formed from the series `x - x^2 + x^3 - x^4` (three truncated products) while `x < 2^-7`, and from the reciprocal above. One law, two evaluations; the series' error is folded into the friction bound, which is smaller at level 0 (1.30e-6 against 2.59e-6) and unchanged at levels 8 and 17. The 22 recorded hashes of scenes with friction were re-recorded; the 22 frictionless ones did not change |
| The settle drag | `lambda = Lambda` while the link moves, is under the settle speed and is not driven (`c*`, the velocity after gravity, advection and the clamp, has the old velocity's sign and a larger magnitude). The test is exact on the stored integers and symmetric under negation. Two settings of the tile set (`Settle { speed_um_s, rate }`), converted per level beside the other constants, off in the crate; off is the law without it, bit for bit |
| What the drag keeps | Every steady state of the law without it: at a steady state friction removed at least one count, so the link is driven. A channel from rest on slopes of 1e-4 to 1.46e-3 and a steady river under the settle speed have the same bits with the drag on and off, at levels 0, 8 and 17 |
| What the drag gives up | Motion that decelerates under the settle speed: a standing wave loses energy at about half the rate of a drag on every step; a current with no head decays as `(1 + Lambda)^-k`; a wave faster than the settle speed loses `4 R u_s^3 / (3 A^3 omega)` of its energy a period. At coarse levels `Lambda` passes one (a step is minutes long) and a swell under the settle speed is cut on its first decelerating step |

| Gate | Expected | Measured |
|---|---|---|
| Two basins to exact rest | By the bound `N1 + N2` (friction down to the settle speed, then the mode's map with the switch) | Step 34,922 with the drag, 213,744 without |
| A frictionless seiche, which never rests without the drag | `N2` = 5,074 | Step 3,704 |
| Coasting | `c0 / (1 + tau + Lambda)^k` within the factor's error interval | Inside it every step, rest at the exact law's step |
| A lasting source in worlds of 256 and 1,024 columns | Awake tiles within 69.5 columns of the source, the same tiles in both worlds | At most 30 tiles, the same in both; up to 82 without the drag |
| Skipping, lake at rest, mirror symmetry, order and threads, with the drag on | As without it | The same bits |

Cost, in cycles a column-step with every link moving: the reciprocal
path 82, the series 40, so the series saves about 42 (measured 41 to
54). The expectation of 110 used a figure for the reciprocal measured on
an older, slower build. The drag's cost, off and on, is inside the noise
of the runs (medians 0.98 to 1.02).

**Not verified:** which other work overlaps the reciprocal's latency (no
profile was read); the drag's settings for a real world (the plugin's
service chooses them).

### f1 step 1, the plugin half: the plugin and the substance table asset

Built in a Pulsar worktree on `fluids/f1-core` with the plugin as the
submodule `plugins/vendor/fluids`.

| Part | As built |
|---|---|
| Descriptor and root | `pulsar.fluids`, root crate `fluids_plugin`, the one place that registers. No contract provided or required yet |
| Crates | `fluids_sim` as a workspace member, unchanged in what it depends on (an optional `serde` feature for the table's rows); `fluids_component`, which owns the table's file format, the union of files and the findings. No api, feature or editor crate until they have content |
| The file | `<name>.substances.toml`: TOML as Pulsar's other hand-written data, integers in the authored units, a `version` key and a migration chain tied to it at compile time. An unknown key, section or version is refused |
| A project's table | The union of every substance file of the project and of enabled plugins' folders, in sorted path order, rows in file order, compiled once. A substance's id is its position, so a saved state stores the names in id order and remaps on load (to build with persistence) |
| The shipped table | Water, water vapour, dry air and smoke, with boiling and condensing, each value with its source. Served read-only from the plugin's folder. It adds to the project's files; a project that wants its own copies it and turns off the project setting that includes it |
| Errors | The table compiler says which rows an error is about (`RowRef`); the component maps a row to its file. Every error is a finding naming the files and the row, recomputed when a substance file, the plugin set or the setting changes |

Gates passed in the workspace: the table, findings and integration tests,
`fluids_sim`'s suite, the installed-set and contract tests, `one_owner`,
the layer gate, fmt and clippy.

**`fluids_sim` alone.** Cargo does not allow a workspace root under a
workspace member's directory, and the plugin's root crate is a member, so
`fluids_sim` stays a member of Pulsar's workspace. In a plain clone of
the plugin's repository `cd sim && cargo test` fails, because the root
manifest above it names a workspace that is not there. The standalone
build is a clone that leaves the root `Cargo.toml` out of the working
tree (a sparse checkout; the plugin's README has the commands). The
merged line's suite ran that way: 88 tests in release, 76 in debug. A
standalone build from a plain clone needs the simulation crate in a
repository of its own; not decided.

**Ice is not shipped.** The simulation has liquid, gas and aerosol
phases. As a carried aerosol, ice is not in the liquid volume, so a pond
that froze would lose its head, where floating ice displaces its own mass
of water. Whether ice is a carried solid counted in the head by displaced
mass or a solid handed to the solids contract is decided with step 4.

**Not verified:** the running editor (findings in the Problems panel, a
substance file opening in the TOML editor, reload on save), the plugin
built as its own library, and packing: nothing loads the table when a
game starts yet (step 5 calls the component's loader), and a project's
own substance files are probably not packed, since the packer cooks what
levels reach.
