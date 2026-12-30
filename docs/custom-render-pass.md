# Writing a render pass and putting it in a frame

The Rust blocks here are compiled with the crates (`cargo test --doc -p helio-presets`), so they stay true.
What the graph does with the ports, and why it works this way, is in [typed-bindings.md](architecture/typed-bindings.md).

## 1. Where the pass goes

| You want | Do this |
|---|---|
| to draw or read an object kind | write the pass in that kind's plugin (its `feature` crate in Pulsar-Native, `plugins/vendor/<kind>/`), never in Helio |
| an effect no kind owns, in the shipped pipelines | write a `helio-pass-*` crate under `crates/passes/3d/`, with a feature that registers its node (section 4) |
| a pipeline of your own | build a `RenderGraph` and give it to `RendererBuilder` (section 5) |

A pass crate needs `helio-core`, `wgpu`, and `helio-frame-api` for the frame's contracts. Add `helio-feature-api` for its node.
Keep the shader beside the code and load it with `helio_core::include_wgsl!`: it can then be edited while the app runs ([shader-hot-reload.md](shader-hot-reload.md)).

## 2. A whole pass

This one multiplies the scene colour by a tint. It reads the latest link of the scene colour chain and writes the next one.

```rust
use helio_core::graph::ports::{Access, Io, Port, PortDecl, Ports, Texture};
use helio_core::{DescriptorContext, PassContext, RenderFrameStorage, RenderPass, Result};
use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{color, FrameNode, Slot};

/// What the pass reads and writes: one handle for each port.
#[derive(Clone, Copy)]
pub struct TintPorts {
    input: Port<Texture>,
    output: Port<Texture>,
}

impl Ports for TintPorts {
    fn declare(io: &mut Io) -> Self {
        let input = io.read("input", color::SCENE_COLOR);
        let output = io.write("output", color::SCENE_COLOR, Access::ColorAttachment);
        // With the node disabled, readers of `output` get `input`.
        io.bypass(input, output);
        Self { input, output }
    }
}

const SHADER: &str = r#"
@group(0) @binding(0) var scene: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let color = textureLoad(scene, vec2<i32>(at.xy), 0);
    return vec4<f32>(color.rgb * vec3<f32>(1.0, 0.9, 0.8), color.a);
}
"#;

pub struct TintPass {
    decls: Vec<PortDecl>,
    io: TintPorts,
    pipeline: wgpu::RenderPipeline,
    /// The bind group and the view it was made for.
    bound: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

impl TintPass {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let (decls, io) = TintPorts::declared(Vec::new());
        let shader = helio_core::shader::module(device, "Tint", SHADER);
        let pipeline = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Tint"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(format.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        Self { decls, io, pipeline, bound: None }
    }
}

impl RenderPass for TintPass {
    fn name(&self) -> &'static str {
        "Tint"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    // The graph begins this render pass, and may fuse it with its neighbours'.
    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let color_attachments =
            storage.retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: ctx.ports.view(self.io.output),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Tint"),
            color_attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        use helio_core::PortReads;

        let input = ctx.view(self.io.input);
        if self.bound.as_ref().is_none_or(|(view, _)| *view != input) {
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Tint"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&input),
                }],
            });
            self.bound = Some((input, group));
        }
        let Some((_, group)) = &self.bound else {
            return Ok(());
        };
        let mut pass = ctx.render_cmds().expect("the pass returned a descriptor");
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.bound = None;
    }
}

/// The node that puts the pass in a pipeline.
pub struct TintFeature;

impl Feature for TintFeature {
    fn id(&self) -> &'static str {
        "example.tint"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.node(
            pass_node("tint", "Tint", "Passes: Example", "Tints the scene colour.", |build| {
                let pass = TintPass::new(build.env.device, build.env.scene_format());
                build.graph.add_pass(Box::new(pass));
                Ok(())
            })
            .with_ports::<TintPorts>()
            .in_slot(Slot::Media, 100)
            .main_only(),
        );
    }
}
```

The working passes to compare with: `crates/passes/3d/helio-pass-fxaa` (this shape), `helio-pass-hiz` (a texture with mips and a published resource), and `crates/helio-core/tests/pass_recipe.rs` (scene rows, optional inputs, offered values, run on a no-op device).

A shader stage binds at most 29 buffers on a Mac, uniform and storage buffers of all its groups together (`helio_core::METAL_STAGE_BUFFERS`), and at most 96 sampled textures and 16 samplers; a pipeline with more is refused there. Kernels that share a shader but not all its buffers get a layout each. A test finds this on any PC when it asks for its device with `helio::with_metal_stage_limits`.

## 3. Ports

A **contract** names a column and says what is in it: a texture's format and size, a buffer's row layout, a Rust type.
It is a `const` in the crate that owns the data: the frame's are in `helio-frame-api`, a kind's in its api crate.
A pass declares a port for each contract it uses, and the handles are how it reads them. No name is looked up while a frame runs.

| Declare with `Io::` | For |
|---|---|
| `read` | an input. With no producer, a texture or buffer reads as an empty stand-in, and the graph warns |
| `optional` | the same, silently |
| `maybe` | an input the pass branches on: `ctx.try_view`, `try_buffer` and `try_value` give `None` without a producer |
| `previous` | last frame's value |
| `write` | a texture the graph allocates |
| `draw` | drawing over an attachment. It starts cleared when nothing wrote it |
| `contribute` | one of several writers of a texture. The first that runs clears it (`ctx.load_op`) |
| `publish` | a texture, buffer or value the pass makes itself, given out with `ctx.publish_view`, `publish_buffer`, `publish_value` or in `RenderPass::publish` |
| `modify` | reading and writing one column |
| `forward` | an output that may be the input's own view this frame (`ctx.forward`) |
| `list`, `entry` | a contract that many nodes each make one entry of, and one node's entry |
| `offer` | a control or stats handle, set once in `RenderPass::offer`. A host reads it with `graph.offered(CONTRACT)` |
| `scene` | a SceneDB buffer, by its `BufferContract<Row>`. `ctx.rows` and `ctx.buffer` give it |
| `payload` | CPU data the host set (`Renderer::set_scene_payloads`) |
| `host`, `host_maybe` | an input the renderer sets every frame |
| `host_target`, `host_write` | drawing into the output or the frame's depth (`helio_core::host::TARGET`, `DEPTH`) |

Order comes from the wiring. An input takes the value of the latest earlier writer.
A **chain** contract (`Contract::chain`, as `color::SCENE_COLOR`) is an image that passes replace in turn: each output is a new link, and each input reads the latest link before it.
The order of post effects is therefore the order of their nodes. A graph file can wire them another way.

An input takes a column only at its own format and size. An input sampled by UV calls `io.any_extent()` right after its declaration to take any size.
The graph allocates 2D textures and 2D arrays. A cube or a 3D texture is the pass's own, given out with `publish`.

## 4. Join the shipped pipelines

A feature's node names a place, and every preset puts it there:

- `in_slot(Slot::.., order)` for a pass at a point in the frame. The slots are documented in `helio-frame-api/src/phase.rs`.
- `drawer(Phase::.., order)` for drawing into attachments the frame owns.

`with_ports` makes the pass's ports the node's pins. `main_only` leaves the node out of secondary views (captures), and `once_per_frame` runs it once and lets the views read its output.
A host adds the feature with `Preset::with_features`; in Pulsar, the plugin's root crate registers it (the README, section 3).

## 5. Build a graph of your own

```rust
use helio::{PassBuildContext, RendererBuilder, RendererConfig, SceneDbHandle};
use helio_core::{RenderGraph, RenderPass};

fn graph(ctx: PassBuildContext<'_>, passes: Vec<Box<dyn RenderPass>>) -> RenderGraph {
    let mut graph = if ctx.owns_device {
        RenderGraph::new(ctx.device, ctx.queue)
    } else {
        RenderGraph::new_with_external_device(ctx.device, ctx.queue)
    };
    for pass in passes {
        graph.add_pass(pass);
    }
    // Wires the ports, allocates the textures and schedules the passes.
    graph.lock_sized(ctx.config.render_size());
    graph
}

fn builder(
    config: RendererConfig,
    scene_db: SceneDbHandle,
    passes: Vec<Box<dyn RenderPass>>,
) -> RendererBuilder {
    RendererBuilder::new(config, scene_db)
        .with_pass_build_context(Box::new(move |ctx| graph(ctx, passes)))
}
```

`crates/examples/simple_graph.rs` is a complete one-pass program.

- Add every pass before `lock` (or `lock_sized`). `add_pass` on a locked graph panics. `add_pass_live` is for a pass that only exists later (a finished bake): it schedules the graph again.
- `graph.validate_dependencies()` says which required input has no producer, and `graph.stand_ins()` which inputs read a stand-in.
- The closure runs once. Such a graph has no rebuilder, so `Renderer::request_graph_rebuild` does nothing to it unless you give one with `Renderer::set_rebuilder`.

## 6. What a pass does in a frame

| Method | Use it for |
|---|---|
| `prepare` | small uploads, with `ctx.write_buffer` and `ctx.write_texture` |
| `render_pass_descriptor` | the attachments of a graphics pass. The graph begins it, and `execute` records through `ctx.render_cmds()` |
| `execute` | recording. Without a descriptor, open passes with `ctx.begin_render_pass` or `begin_compute_pass`; copies and clears go through `ctx.graphics_cmds()` |
| `on_resize` | what depends on the size: `size.internal` is what the scene renders at, `size.output` what is presented |
| `is_member`, `on_leave` | work that depends on what the scene holds (below) |
| `inherit_persistent_state` | keeping history or streamed data when the graph is rebuilt. Return `true` only if it moved, and keep no view of the old graph's textures |
| `prewarm`, `prewarmed` | starting the compiles of pipelines made on demand (`compile::Variants`) before a new graph takes over |
| `declare_frame_demands` | asking for another pass's optional output. The producer checks `ctx.demanded(port)` |

Three rules keep a pass cheap:

- **Reuse GPU objects.** Make pipelines when the pass is made, through `helio_core::shader`, or off the frame with `helio_core::compile::Compiling`. Keep a bind group until a view or buffer in it changes.
- **Never walk the scene on the CPU.** Bind its rows and let the GPU do the work.
- **`ctx.compute_cmds()` runs before all graphics work of the frame**, wherever the pass is in the graph. Compute that reads this frame's graphics output uses `ctx.begin_graphics_compute_pass`.

### A small network in a shader

Some functions are too costly to compute in a frame, for example light scattered hundreds of times inside a cloud. A **small network** can stand in for one: a few hundred numbers fitted to the true values. `helio-network-fit` is the one place that trains, writes and evaluates such networks. (The smoke's in Neural Fluids was trained by its own program before the crate existed, and only its numbers were moved.) A plugin that wants one does four things:

1. Put the code that makes the network's inputs in a WGSL snippet. The frame and the training use the same snippet, so the two cannot drift apart.
2. Write a generator, for example an ignored test, that computes the true values offline. It pushes them into `Examples`, each with the scene it is from, and calls `fit`. The scenes that `held_out` names are never trained on, and the error on them is the one to trust.
3. Save what `Network::wgsl` gives as a `.wgsl` file, declare it with `wgsl_snippet!` and call the function it holds. It needs no binding, buffer or upload.
4. Add a test that compares the network with the true values. `Network::read` takes the network back from the file.

A network is right for a smooth function of about four to twelve numbers. For fewer inputs, use a texture. Do not use a network where a formula or a few more samples give the answer.

### Scene membership

The graph asks every pass `is_member(&mut SceneContent)` once a frame. A pass that answers `false` is dormant: it is not prepared or executed and holds no graph textures. It is still told about resizes, debug modes and editor mode.
A pass for decals or water answers `scene.holds_rows("key")`, which is whether a SceneDB buffer has a live row. The answer comes from a readback that never waits, so a pass joins a frame or two after its content appears.
Allocate content resources in the first `prepare`, and free them in `on_leave`.

### Resizing and rebuilding

A window resize or a new render scale keeps the graph: its textures are reallocated in place and every pass gets `on_resize`.
A configuration change builds a new graph from the rebuilder. Passes hand over their state with `inherit_persistent_state`, and the passes that were running start as members.
