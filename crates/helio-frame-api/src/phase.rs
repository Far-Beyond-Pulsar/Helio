//! The frame's extension points: slots, and the draw phases kinds register
//! drawers into.
//!
//! How others do it, and why this shape: Bevy's `core_pipeline` owns the
//! phases (opaque, alpha mask, transparent, shadow) and their views; a plugin
//! queues phase items per view, and one phase node draws them all in one
//! render pass. Unity SRP injects renderer features at named events. Here a
//! **drawer** is a node whose passes draw into a phase's attachments; a phase
//! is a place in the preset graph with an attachment contract and three
//! ordered stages:
//!
//! 1. **before**: compute a drawer needs done before any of the phase's
//!    render passes (foliage placement, GI's ray generation). Kept out of the
//!    drawers, because a compute pass between two render passes that share
//!    attachments breaks the graph's subpass fusion.
//! 2. **open**: the drawer that begins the phase by clearing its
//!    attachments (the mesh G-buffer pass). A phase with drawers but no
//!    opener is an error, never a frame of last frame's pixels.
//! 3. **draw**: every other drawer, loading the attachments. Adjacent
//!    drawers whose attachments match exactly fuse into one render pass
//!    (`RenderGraph`'s subpass chains), which is Bevy's one-pass-per-phase
//!    without a central draw loop: each kind keeps its own pass, culling and
//!    pipelines.
//!
//! The contract is checked when a drawer builds: every attachment of its
//! phase a drawer's pass declares must have the phase's format, so a drawer
//! cannot silently break fusion or write a G-buffer layout of its own.

use std::sync::Arc;

use helio_core::graph::ports::{ColumnType, Contract, Direction, Format, Texture, TextureType};
use helio_core::RenderGraph;
use helio_feature_api::{BuildEnv, ExtensionPoint, NodeDescriptor};

use crate::{gbuffer, surface_route};

/// Where in the frame a feature's node runs, outside the draw phases. A
/// preset places the nodes registered at each slot there (by order, then
/// kind), so a feature joins the pipeline without the preset naming it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Slot {
    /// First in the frame, before the shadow views: per-frame tables
    /// everything after reads (an object kind's batches, first; the
    /// atmosphere's tables).
    Prepare,
    /// After the background is cleared, before the lights are binned:
    /// visibility against the frame's depth pyramid. The spine builds the
    /// pyramid at order 0 (from the depth the last frame left); a kind's
    /// culling prepares its arguments before it (negative orders) and tests
    /// against it after (positive orders).
    Visibility,
    /// After the G-buffer phase, before decals: what reads the complete
    /// G-buffer, and GI's tracers. In a forward graph before the forward phase,
    /// whose surfaces read the probes' light as they are drawn: a node here must
    /// do without this frame's depth there.
    Geometry,
    /// After the opaque geometry and what reads the complete G-buffer, before
    /// the lighting inputs: low-resolution re-draws of what is visible, for
    /// whatever measures the scene from the surfaces' own shaders (a kind's
    /// texture feedback pass: which mip each texture is read at). A kind that
    /// draws with materials registers its pass here beside its shading
    /// drawer; the frame's depth is final and nothing here writes the frame.
    Feedback,
    /// After decals, before the lighting model: what lighting reads that is
    /// not the G-buffer (indirect diffuse and specular, the sun's
    /// visibility, transmission).
    LightingInputs,
    /// After the scene is lit, before the overlays, media and transparency:
    /// resolves that write the lit colour and keep the pixels they do not
    /// touch (the sky's composite).
    Lighting,
    /// After the scene colour is lit and overlaid, before transparency:
    /// participating media composited over it (fog), and the post settings
    /// media and the tone map read.
    Media,
    /// After anti-aliasing, before the tone map: effects on the resolved
    /// scene-linear colour (the camera's lens).
    Resolved,
    /// A 2D world drawn straight into the final image through the host's
    /// orthographic camera, no scene lighting: only presets that draw a canvas
    /// run it (the 2D preset), so no 3D frame ever clears or draws here.
    /// Whatever draws a canvas clears the image itself.
    Canvas,
    /// After the tone map, over the final image: debug views, 2D overlays.
    Display,
    /// After everything drawn over the final image: consumers of the
    /// finished frame (captures, readbacks).
    Output,
}

impl Slot {
    pub const ALL: [Slot; 11] = [
        Slot::Prepare,
        Slot::Visibility,
        Slot::Geometry,
        Slot::Feedback,
        Slot::LightingInputs,
        Slot::Lighting,
        Slot::Media,
        Slot::Resolved,
        Slot::Canvas,
        Slot::Display,
        Slot::Output,
    ];

    /// A stage over the finished scene (media, the resolved image, the final
    /// image): a secondary view goes without it
    /// (`NodeDescriptor::main_only`).
    pub fn is_screen_stage(self) -> bool {
        matches!(
            self,
            Slot::Media | Slot::Resolved | Slot::Canvas | Slot::Display | Slot::Output
        )
    }

    pub fn point(self) -> ExtensionPoint {
        ExtensionPoint(match self {
            Slot::Prepare => "slot.prepare",
            Slot::Visibility => "slot.visibility",
            Slot::Geometry => "slot.geometry",
            Slot::Feedback => "slot.feedback",
            Slot::LightingInputs => "slot.lighting_inputs",
            Slot::Lighting => "slot.lighting",
            Slot::Media => "slot.media",
            Slot::Resolved => "slot.resolved",
            Slot::Canvas => "slot.canvas",
            Slot::Display => "slot.display",
            Slot::Output => "slot.output",
        })
    }
}

/// A draw phase: a place in the frame where every kind that has something to
/// draw there draws, into attachments the frame owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Phase {
    /// Depth into the shadow views (the shadow atlas faces).
    ShadowCasters,
    /// Depth only, before the G-buffer (no preset runs it yet).
    DepthPrepass,
    /// Opaque surfaces into the G-buffer and the scene depth.
    GBuffer,
    /// Lit opaque surfaces straight into the scene colour, with their motion
    /// ([`crate::forward`]), after what the frame still draws through the
    /// G-buffer ([`crate::surface_route`]).
    Forward,
    /// Alpha-blended surfaces over the scene colour, depth-tested.
    Transparent,
    /// Over the lit scene colour, depth-tested, before media: light
    /// sprites, glows, editor gizmos.
    Overlay,
    /// The editor's selected geometry, depth only, into its own target
    /// ([`crate::selection::MASK_DEPTH`]), unjittered: what the selection
    /// outline is drawn from. Its drawers draw nothing outside the editor.
    SelectionMask,
}

/// Which views a phase is drawn for. A graph is built for one camera (stereo
/// eyes are layers of it), so a phase's drawer list is per view: the camera's
/// phases draw for it, the shadow casters for every shadow face the lights'
/// shadow views pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseViews {
    Camera,
    ShadowFaces,
}

/// One attachment of a phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attachment {
    pub name: &'static str,
    pub ty: ColumnType,
}

const fn attachment(contract: Contract<Texture>) -> Attachment {
    Attachment {
        name: contract.name,
        ty: contract.ty,
    }
}

const GBUFFER_ATTACHMENTS: [Attachment; 9] = [
    attachment(gbuffer::ALBEDO),
    attachment(gbuffer::NORMAL),
    attachment(gbuffer::ORM),
    attachment(gbuffer::EMISSIVE),
    attachment(gbuffer::SURFACE),
    attachment(gbuffer::LOBES),
    attachment(gbuffer::SPECULAR),
    attachment(gbuffer::VELOCITY),
    attachment(gbuffer::DEPTH),
];

impl Phase {
    pub const ALL: [Phase; 7] = [
        Phase::ShadowCasters,
        Phase::DepthPrepass,
        Phase::GBuffer,
        Phase::Forward,
        Phase::Transparent,
        Phase::Overlay,
        Phase::SelectionMask,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Phase::ShadowCasters => "shadow_casters",
            Phase::DepthPrepass => "depth_prepass",
            Phase::GBuffer => "gbuffer",
            Phase::Forward => "forward",
            Phase::Transparent => "transparent",
            Phase::Overlay => "overlay",
            Phase::SelectionMask => "selection_mask",
        }
    }

    pub fn views(self) -> PhaseViews {
        match self {
            Phase::ShadowCasters => PhaseViews::ShadowFaces,
            _ => PhaseViews::Camera,
        }
    }

    /// The attachments the phase's drawers write, with the formats every
    /// drawer must declare them in. The colour phases draw into the scene
    /// colour current where they run ([`crate::color`]); its format is
    /// checked, its name is the chain's.
    pub fn attachments(self) -> &'static [Attachment] {
        const SHADOW: [Attachment; 1] = [Attachment {
            name: "shadow_atlas",
            ty: ColumnType::Texture(TextureType::internal(wgpu::TextureFormat::Depth32Float)),
        }];
        const DEPTH: [Attachment; 1] = [attachment(gbuffer::DEPTH)];
        const COLOUR: [Attachment; 1] = [attachment(crate::color::SCENE_COLOR)];
        const FORWARD: [Attachment; 3] = [
            attachment(crate::color::SCENE_COLOR),
            attachment(gbuffer::VELOCITY),
            attachment(gbuffer::DEPTH),
        ];
        const SELECTION: [Attachment; 1] = [attachment(crate::selection::MASK_DEPTH)];
        match self {
            Phase::ShadowCasters => &SHADOW,
            Phase::DepthPrepass => &DEPTH,
            Phase::GBuffer => &GBUFFER_ATTACHMENTS,
            Phase::Forward => &FORWARD,
            Phase::Overlay => &COLOUR,
            Phase::Transparent => &[],
            Phase::SelectionMask => &SELECTION,
        }
    }

    /// Compute run before the phase's render passes.
    pub fn before(self) -> ExtensionPoint {
        ExtensionPoint(match self {
            Phase::ShadowCasters => "phase.shadow_casters.before",
            Phase::DepthPrepass => "phase.depth_prepass.before",
            Phase::GBuffer => "phase.gbuffer.before",
            Phase::Forward => "phase.forward.before",
            Phase::Transparent => "phase.transparent.before",
            Phase::Overlay => "phase.overlay.before",
            Phase::SelectionMask => "phase.selection_mask.before",
        })
    }

    /// The drawer that clears the attachments.
    pub fn open(self) -> ExtensionPoint {
        ExtensionPoint(match self {
            Phase::ShadowCasters => "phase.shadow_casters.open",
            Phase::DepthPrepass => "phase.depth_prepass.open",
            Phase::GBuffer => "phase.gbuffer.open",
            Phase::Forward => "phase.forward.open",
            Phase::Transparent => "phase.transparent.open",
            Phase::Overlay => "phase.overlay.open",
            Phase::SelectionMask => "phase.selection_mask.open",
        })
    }

    /// Drawers that load the attachments.
    pub fn draw(self) -> ExtensionPoint {
        ExtensionPoint(match self {
            Phase::ShadowCasters => "phase.shadow_casters.draw",
            Phase::DepthPrepass => "phase.depth_prepass.draw",
            Phase::GBuffer => "phase.gbuffer.draw",
            Phase::Forward => "phase.forward.draw",
            Phase::Transparent => "phase.transparent.draw",
            Phase::Overlay => "phase.overlay.draw",
            Phase::SelectionMask => "phase.selection_mask.draw",
        })
    }

    /// A phase over the lit scene (overlays, transparency): a secondary view
    /// stops before it, so a capture holds no reflection of what draws there.
    pub fn is_screen_stage(self) -> bool {
        matches!(
            self,
            Phase::Transparent | Phase::Overlay | Phase::SelectionMask
        )
    }

    /// Whether only an editor runs the phase: its openers, drawers and the
    /// compute before it are editor-only nodes
    /// (`NodeDescriptor::editor_only`).
    pub fn editor_only(self) -> bool {
        matches!(self, Phase::SelectionMask)
    }

    /// Whether the phase's attachments start cleared by someone else (the
    /// colour phases draw over the lit or background colour), so it needs no
    /// opener.
    pub fn needs_opener(self) -> bool {
        matches!(
            self,
            Phase::ShadowCasters | Phase::DepthPrepass | Phase::GBuffer | Phase::SelectionMask
        )
    }
}

/// The phases a graph runs: a setting a preset supplies, so a drawer can tell
/// what else the frame has.
#[derive(Clone, Debug, Default)]
pub struct PhaseList(pub Vec<Phase>);

impl PhaseList {
    pub fn runs(&self, phase: Phase) -> bool {
        self.0.contains(&phase)
    }
}

/// The phases the graph being built runs (none when its builder says nothing).
pub fn phase_settings(env: &BuildEnv<'_>) -> PhaseList {
    env.setting::<PhaseList>().cloned().unwrap_or_default()
}

/// Placing a node in the frame.
pub trait FrameNode: Sized {
    /// Joins preset graphs at `slot`, `order` among the slot's nodes.
    fn in_slot(self, slot: Slot, order: i32) -> Self;
    /// Draws into `phase`, loading its attachments; checked against the
    /// phase's attachment contract when it builds.
    fn drawer(self, phase: Phase, order: i32) -> Self;
    /// Opens `phase`: clears its attachments, then draws.
    fn opens(self, phase: Phase, order: i32) -> Self;
    /// Compute run before `phase`'s render passes.
    fn before_phase(self, phase: Phase, order: i32) -> Self;
    /// Its passes only work on what the frame has in its G-buffer and draw
    /// nothing themselves: a frame that lights surfaces as it draws them has
    /// them only where a kind draws into the G-buffer
    /// ([`crate::surface_route`]). Call it after the node's place is given.
    fn over_the_gbuffer(self) -> Self;
}

impl FrameNode for NodeDescriptor {
    fn in_slot(self, slot: Slot, order: i32) -> Self {
        let node = surface_route::routed(self.at(slot.point(), order));
        if slot.is_screen_stage() {
            node.main_only()
        } else {
            node
        }
    }

    fn drawer(self, phase: Phase, order: i32) -> Self {
        of_phase(drawing(self.at(phase.draw(), order), phase), phase)
            .with_check(contract_check(phase))
    }

    fn opens(self, phase: Phase, order: i32) -> Self {
        of_phase(drawing(self.at(phase.open(), order), phase), phase)
            .with_check(contract_check(phase))
    }

    fn before_phase(self, phase: Phase, order: i32) -> Self {
        let node = self.at(phase.before(), order);
        let node = match phase {
            Phase::Forward => surface_route::routed(node),
            _ => node,
        };
        of_phase(node, phase)
    }

    fn over_the_gbuffer(self) -> Self {
        surface_route::over_the_gbuffer(self)
    }
}

/// `node`, which draws in `phase`, with what a forward frame makes of it.
fn drawing(node: NodeDescriptor, phase: Phase) -> NodeDescriptor {
    match phase {
        Phase::GBuffer => surface_route::routed_drawer(node),
        Phase::Forward => surface_route::routed(node),
        _ => node,
    }
}

/// `node` as a member of `phase`: editor-only where the phase is, and left out
/// of secondary views where the phase draws over the finished scene.
fn of_phase(node: NodeDescriptor, phase: Phase) -> NodeDescriptor {
    if phase.editor_only() {
        node.editor_only()
    } else if phase.is_screen_stage() {
        node.main_only()
    } else {
        node
    }
}

/// Checks that the passes a drawer of `phase` added declare the phase's
/// attachments in its formats.
fn contract_check(phase: Phase) -> helio_feature_api::CheckFn {
    Arc::new(move |env, graph, passes| check_attachments(phase, env, graph, passes))
}

fn check_attachments(
    phase: Phase,
    env: &BuildEnv<'_>,
    graph: &RenderGraph,
    passes: std::ops::Range<usize>,
) -> Result<(), String> {
    let scene = env.scene_format();
    for (name, ports) in graph.nodes().drain(passes) {
        for port in ports.iter().filter(|p| p.direction != Direction::Input) {
            let Some(attachment) = phase.attachments().iter().find(|a| a.name == port.column)
            else {
                continue;
            };
            if format(port.ty.ty, scene) != format(attachment.ty, scene) {
                return Err(format!(
                    "drawer pass `{name}` of phase `{}` writes `{}` as {}; the phase's contract is {}",
                    phase.name(),
                    port.column,
                    port.ty.ty,
                    attachment.ty
                ));
            }
        }
    }
    Ok(())
}

/// The texture format `ty` has in a graph of scene colour format `scene`.
fn format(ty: ColumnType, scene: wgpu::TextureFormat) -> Option<wgpu::TextureFormat> {
    match ty {
        ColumnType::Texture(t) => match t.format {
            Format::Exact(format) => Some(format),
            Format::SceneColor => Some(scene),
            Format::Target => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_point_is_distinct() {
        let mut points: Vec<&str> = Phase::ALL
            .iter()
            .flat_map(|p| [p.before().0, p.open().0, p.draw().0])
            .chain(Slot::ALL.map(|s| s.point().0))
            .collect();
        let count = points.len();
        points.sort_unstable();
        points.dedup();
        assert_eq!(points.len(), count);
    }

    #[test]
    fn screen_stages_are_left_out_of_views() {
        use helio_core::graph::ports::ViewPolicy;
        let node = || NodeDescriptor::new("n", "N", "Test", "", |_| Ok(()));
        for slot in Slot::ALL {
            let want = if slot.is_screen_stage() {
                ViewPolicy::MainOnly
            } else {
                ViewPolicy::PerView
            };
            assert_eq!(node().in_slot(slot, 0).view_policy(), want, "{slot:?}");
        }
        assert_eq!(
            node().drawer(Phase::Overlay, 0).view_policy(),
            ViewPolicy::MainOnly
        );
        assert_eq!(
            node().opens(Phase::GBuffer, 0).view_policy(),
            ViewPolicy::PerView
        );
        assert_eq!(
            node()
                .once_per_frame()
                .in_slot(Slot::Display, 0)
                .view_policy(),
            ViewPolicy::Shared
        );
    }

    #[test]
    fn the_gbuffer_contract_lists_the_layout() {
        let names: Vec<_> = Phase::GBuffer
            .attachments()
            .iter()
            .map(|a| a.name)
            .collect();
        assert!(names.contains(&gbuffer::ALBEDO.name) && names.contains(&gbuffer::DEPTH.name));
        assert_eq!(names.len(), 9);
    }
}
