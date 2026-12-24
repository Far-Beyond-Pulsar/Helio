# Editing shaders while the app runs

Save a `.wgsl` file of the engine and every open renderer draws with it, a few
seconds later on a debug build, without a stall. On by default (feature
`shader-hot-reload`, native only); it does something only on a machine that has
the engine's sources. `HELIO_SHADER_HOT_RELOAD=0` turns it off,
`HELIO_SHADER_ROOT` says where the sources are when they are not where the
binary was built, `HELIO_SHADER_FROM_DISK=1` starts from the files on disk
instead of the text built in.

## What happens

1. **Find** (`helio_core::shader::hot`). Every shader goes through
   `helio_core::shader::module`, which remembers its text. A file handed over
   whole (`include_wgsl!`) names itself; a text put together in Rust (a mesh
   drawer's template, material and libraries, a kernel after its constants) is
   searched for the files in it (`hot::composed`). No pass declares anything.
2. **Check**. A saved file is put into every shader that has it and checked
   with naga. An error is logged with the file's own line, and the old shader
   stays. An edit goes into a composed shader like a patch: only what changed,
   where the lines around it are, all of it or none.
3. **Build** (`Renderer::poll_shader_reload`). The graph is built again off
   the frame thread while the old one draws. It takes over every module and
   pipeline the edit leaves as it is (`shader::reuse`), so only the edited
   shaders compile. Pipelines a pass makes when a frame first asks for them
   (a material's, `compile::Variants`) compile before the new graph goes in
   (`RenderPass::prewarm`): what is on the screen stays on it.
4. **Swap**. The passes the edit changes replace the old ones and the rest
   keep their state, where the graph's `SwapPolicy` vouches for them; otherwise
   the whole graph is replaced. A shader the GPU refuses is rolled back.

`Renderer::shader_reload_status` has the outcome: the last error, what was
swapped, how many pipelines were compiled, and the edited files nothing drawn
uses yet.

## What still needs more than a save

- The scene's joins (`SceneDerivation`: the rows of meshes, lights, water and
  so on) are built with the renderer and not with its graph: their edits show
  when the view is opened again. The log says so.
- Lines Rust rewrites before the shader is built (a hook's marker, a constant
  it fills in), WGSL written in a Rust string, and a file changed since the
  binary was built, need a build.
- A new binding or a changed row layout needs its Rust side built too.

Pulsar-Native's `installed_plugins --test shader_reload` edits every shader
file the default pipeline draws with and fails with the name of any whose edit
goes nowhere, so a shader built past `shader::module` does not go unnoticed.
