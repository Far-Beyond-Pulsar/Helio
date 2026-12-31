//! What changes a surface after its own drawer shaped it, in a frame that
//! lights surfaces as it draws them ([`Phase::Forward`](crate::Phase)): a
//! decal's paint, the snow or the wet on the ground.
//!
//! With a G-buffer such a kind writes over the finished targets. A forward
//! drawer keeps no surface to write over, so there the kind hands its shader to
//! every drawer: [`SurfaceChange`] is a WGSL function from a surface to a
//! surface and the buffers it reads, and the lights' own function runs all of
//! them before it lights (`//!use surface_changes`). A drawer adds nothing
//! itself, so a decal lies on a mesh and on a leaf alike.
//!
//! The kind registers its change ([`RegisterSurfaceChange`]) and places a node
//! before the forward phase that fills the buffers and publishes them
//! ([`SURFACE_CHANGES`]). That node stands in for the kind's G-buffer node
//! (`NodeDescriptor::stands_in_for`), which keeps to what the frame still
//! draws through the G-buffer ([`crate::surface_route`]).
//!
//! A change costs every pixel that is drawn one read of its header, and what
//! it does there where it has something to change.

use std::sync::Arc;

use helio_core::graph::ports::{Contract, Value};
use helio_core::shader::ShaderSnippet;
use helio_feature_api::{BuildEnv, FeatureRegistrar, NodeRegistry};

/// A read-only storage buffer a change's WGSL reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChangeBuffer {
    /// Its name in the WGSL.
    pub name: &'static str,
    /// Its type there (`array<GpuDecal>`).
    pub ty: &'static str,
}

/// A change of drawn surfaces (module docs).
#[derive(Clone, Copy)]
pub struct SurfaceChange {
    /// Its WGSL function is `surface_change_<id>(s: SurfaceData, world_pos:
    /// vec3<f32>, frag_xy: vec2<f32>) -> SurfaceData`. It runs after a
    /// `discard`, so it takes no derivatives.
    pub id: &'static str,
    /// Lower ones run first.
    pub order: i32,
    /// The kind of the node that fills its buffers before the forward phase.
    pub node: &'static str,
    /// The kind of the G-buffer node that makes the same change there.
    pub gbuffer_node: &'static str,
    /// The WGSL: the function and what it needs beside the surface's own
    /// contract (`//!use frame_surface`), the drawer's `cameras` and the scene
    /// texture table's reads. Its markers are not looked at.
    pub wgsl: &'static [ShaderSnippet],
    /// What it reads, in the order it is published. A buffer of zeros must
    /// mean that there is nothing to change.
    pub buffers: &'static [ChangeBuffer],
}

impl std::fmt::Debug for SurfaceChange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SurfaceChange({})", self.id)
    }
}

/// The buffers of this frame's changes: each node that has something to change
/// adds its own (`Io::contribute`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChangeBuffers(Vec<(&'static str, Vec<wgpu::Buffer>)>);

impl ChangeBuffers {
    /// With the buffers of the change `id`, in [`SurfaceChange::buffers`]' order.
    pub fn with(mut self, id: &'static str, buffers: Vec<wgpu::Buffer>) -> Self {
        self.0.retain(|(known, _)| *known != id);
        self.0.push((id, buffers));
        self
    }

    /// Those of `id`, when it has something to change this frame.
    pub fn of(&self, id: &str) -> Option<&[wgpu::Buffer]> {
        let found = self.0.iter().find(|(known, _)| *known == id);
        found.map(|(_, buffers)| buffers.as_slice())
    }
}

/// [`ChangeBuffers`] of the frame.
pub const SURFACE_CHANGES: Contract<Value<ChangeBuffers>> =
    Contract::<Value<ChangeBuffers>>::value("surface_changes", "helio.surface_changes")
        .with_blank();

/// What a feature registers a change through.
pub trait RegisterSurfaceChange {
    fn surface_change(&mut self, change: SurfaceChange);
}

impl RegisterSurfaceChange for FeatureRegistrar<'_> {
    fn surface_change(&mut self, change: SurfaceChange) {
        self.provide(change);
    }
}

/// The changes the surface shaders of a graph run, in order: a setting the
/// frame's setup supplies.
#[derive(Clone, Debug, Default)]
pub struct SurfaceChanges(Arc<[SurfaceChange]>);

/// Storage buffers a device gives a fragment stage at least for the drawers of
/// a graph to run changes: they and their light take up to 14, and all of them
/// run the same changes or a decal would end where a leaf begins.
const STORAGE_BUFFERS: u32 = 20;

impl SurfaceChanges {
    /// Marker of [`Self::snippet`].
    pub const MARKER: &str = "//!use surface_changes";

    /// Every change `registry`'s features registered.
    pub fn registered(registry: &NodeRegistry) -> Self {
        Self::ordered(registry.provided::<SurfaceChange>().copied().collect())
    }

    /// The changes the graph being built runs in its surface shaders.
    pub fn of(env: &BuildEnv<'_>) -> Self {
        env.setting::<Self>().cloned().unwrap_or_default()
    }

    fn ordered(mut changes: Vec<SurfaceChange>) -> Self {
        changes.sort_by_key(|change| change.order);
        Self(changes.into())
    }

    /// Those whose node the graph being built holds, on a device whose surface
    /// shaders have room for them: the others keep to the G-buffer.
    pub(crate) fn held(&self, env: &BuildEnv<'_>) -> Self {
        let limits = env.device.limits();
        // Their textures come by handle from the scene's one table.
        let by_handle = env
            .device
            .features()
            .contains(helio_core::TEXTURE_BINDING_ARRAYS);
        if !by_handle || limits.max_storage_buffers_per_shader_stage < STORAGE_BUFFERS {
            return Self::default();
        }
        let held = self.0.iter().filter(|change| env.plans(change.node));
        Self::ordered(held.copied().collect())
    }

    pub fn iter(&self) -> impl Iterator<Item = &SurfaceChange> {
        self.0.iter()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether a surface shader of the graph runs the change `id`.
    pub fn runs(&self, id: &str) -> bool {
        self.0.iter().any(|change| change.id == id)
    }

    /// Whether one of them is what the G-buffer node of `kind` does there.
    pub(crate) fn of_gbuffer_node(&self, kind: &str) -> bool {
        self.0.iter().any(|change| change.gbuffer_node == kind)
    }

    /// The storage buffers they add to a fragment stage.
    pub fn buffer_count(&self) -> u32 {
        self.0
            .iter()
            .map(|change| change.buffers.len() as u32)
            .sum()
    }

    /// This frame's buffers in binding order: `nothing` (zeros) for those of a
    /// change that has nothing to change.
    pub fn bound(&self, frame: &ChangeBuffers, nothing: &wgpu::Buffer) -> Vec<wgpu::Buffer> {
        let of = |change: &SurfaceChange| match frame.of(change.id) {
            Some(buffers) => {
                assert_eq!(buffers.len(), change.buffers.len(), "{}", change.id);
                buffers.to_vec()
            }
            None => vec![nothing.clone(); change.buffers.len()],
        };
        self.0.iter().flat_map(of).collect()
    }

    /// `surface_changes(s, world_pos, frag_xy)`: every change, one after
    /// another, their buffers at `first` of `group` and up. With none, the
    /// surface as it is.
    pub fn snippet(&self, group: u32, first: u32) -> ShaderSnippet {
        let mut text = String::new();
        let mut calls = String::new();
        let mut binding = first;
        for change in self.iter() {
            for part in change.wgsl {
                text.push_str(part.source);
                text.push('\n');
            }
            for ChangeBuffer { name, ty } in change.buffers {
                text.push_str(&format!(
                    "@group({group}) @binding({binding}) var<storage, read> {name}: {ty};\n"
                ));
                binding += 1;
            }
            calls.push_str(&format!(
                "    s = surface_change_{}(s, world_pos, frag_xy);\n",
                change.id
            ));
        }
        text.push_str(&format!(
            "fn surface_changes(surface: SurfaceData, world_pos: vec3<f32>, frag_xy: vec2<f32>) -> SurfaceData {{
    var s = surface;
{calls}    return s;
}}
"
        ));
        ShaderSnippet::new(Self::MARKER, crate::static_name(&text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WGSL: &[ShaderSnippet] = &[ShaderSnippet::new(
        "//!use none",
        "// the change's own text",
    )];

    const fn change(id: &'static str, order: i32, node: &'static str) -> SurfaceChange {
        SurfaceChange {
            id,
            order,
            node,
            gbuffer_node: "over",
            wgsl: WGSL,
            buffers: &[
                ChangeBuffer {
                    name: "rows",
                    ty: "array<u32>",
                },
                ChangeBuffer {
                    name: "tiles",
                    ty: "array<u32>",
                },
            ],
        }
    }

    #[test]
    fn changes_run_in_order_with_their_buffers_after_each_other() {
        let changes =
            SurfaceChanges::ordered(vec![change("snow", 20, "a"), change("paint", 10, "b")]);
        assert_eq!(changes.buffer_count(), 4);
        assert!(changes.runs("snow") && !changes.runs("mud"));
        let text = changes.snippet(3, 23).source;
        let at = |part: &str| text.find(part).unwrap_or_else(|| panic!("{part}: {text}"));
        assert!(at("surface_change_paint(") < at("surface_change_snow("));
        for binding in 23..27 {
            at(&format!("@group(3) @binding({binding})"));
        }
        let none = SurfaceChanges::default().snippet(3, 23).source;
        assert!(!none.contains("@binding") && none.contains("fn surface_changes("));
    }

    #[test]
    fn a_change_with_nothing_to_do_reads_zeros() {
        crate::test_env::with_env(|env| {
            let buffer = |size| {
                env.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            };
            let (nothing, rows, tiles) = (buffer(256), buffer(64), buffer(32));
            let changes =
                SurfaceChanges::ordered(vec![change("paint", 0, "a"), change("snow", 1, "b")]);
            let frame = ChangeBuffers::default().with("snow", vec![rows.clone(), tiles.clone()]);
            assert_eq!(
                changes.bound(&frame, &nothing),
                [nothing.clone(), nothing, rows, tiles]
            );
        });
    }
}
