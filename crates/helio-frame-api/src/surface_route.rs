//! How a frame that lights surfaces as it draws them ([`Phase::Forward`]) holds
//! the kinds that only know the G-buffer.
//!
//! A forward frame runs the G-buffer phase too, before the forward one, for the
//! drawers that have no forward version: they draw into the G-buffer, the
//! lighting model's node at its own point
//! ([`crate::lighting::LightingModel::point`]) lights what they drew, and the
//! forward drawers go on over the same colour, motion and depth. None of it is
//! scheduled in a frame where no such drawer has something to draw
//! (`RenderPass::is_member`), and then its textures do not exist.
//!
//! What a frame draws through the G-buffer follows from what its passes declare:
//!
//! - a drawer that writes the depth draws surfaces of its own, and only those
//!   take the G-buffer's way;
//! - a drawer that writes G-buffer targets and not the depth changes surfaces
//!   others drew (decals, wet ground), so while it is a member **every** opaque
//!   surface goes through the G-buffer: a forward node that says which G-buffer
//!   nodes it draws instead of (`NodeDescriptor::stands_in_for`) leaves the
//!   frame to them. A kind that hands its change to the surfaces' own shaders
//!   ([`crate::surface_change`]) does not count: its G-buffer node changes
//!   only what is in the G-buffer anyway.
//!
//! A pass that does not say when it has nothing to draw counts as drawing.
//! A graph with no forward phase holds none of this ([`SurfaceRoute`] is not
//! set) and is as it would be without this module.

use std::sync::Arc;

use helio_core::graph::ports::Direction;
use helio_core::graph::MemberGroup;
use helio_core::{MemberGate, RenderGraph};
use helio_feature_api::{BuildEnv, NodeDescriptor, NodeRegistry};

use crate::gbuffer;
use crate::phase::Phase;
use crate::surface_change::SurfaceChanges;

/// Which forward nodes draw instead of which G-buffer nodes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StandIns(Vec<(String, Vec<String>)>);

impl StandIns {
    /// What `registry`'s nodes say (`NodeDescriptor::stands_in_for`).
    pub fn of(registry: &NodeRegistry) -> Self {
        let nodes = registry.list();
        let named = nodes.iter().filter(|node| !node.stood_in_for().is_empty());
        Self(
            named
                .map(|node| (node.kind.clone(), node.stood_in_for().to_vec()))
                .collect(),
        )
    }

    /// Whether a forward node draws what the node of `kind` draws.
    pub fn replaces(&self, kind: &str) -> bool {
        self.0
            .iter()
            .any(|(_, kinds)| kinds.iter().any(|k| k == kind))
    }
}

/// The state of a forward frame's G-buffer part (module docs): a setting the
/// frame's setup supplies to the graphs that have both.
#[derive(Clone)]
pub struct SurfaceRoute {
    /// The stand-ins the graph holds.
    stand_ins: StandIns,
    /// The changes the surfaces' own shaders make.
    in_shaders: SurfaceChanges,
    /// The passes that put anything into the G-buffer.
    drawn: MemberGroup,
    /// Those of them that change what others drew.
    changed: MemberGroup,
}

impl SurfaceRoute {
    /// The route of `graph`, built with `env`, over the stand-ins it holds and
    /// those of `changes` its surface shaders can run.
    pub fn new(
        graph: &mut RenderGraph,
        env: &BuildEnv<'_>,
        stand_ins: &StandIns,
        changes: &SurfaceChanges,
    ) -> Self {
        let in_shaders = changes.held(env);
        // A change no shader makes keeps to its G-buffer node: nothing stands in.
        let made = |kind: &String| {
            changes.iter().all(|c| c.gbuffer_node != kind) || in_shaders.of_gbuffer_node(kind)
        };
        let held = stand_ins
            .0
            .iter()
            .filter(|(kind, instead_of)| env.plans(kind) && instead_of.iter().all(made));
        Self {
            stand_ins: StandIns(held.cloned().collect()),
            in_shaders,
            drawn: graph.member_group(),
            changed: graph.member_group(),
        }
    }

    /// The changes the graph's surface shaders make ([`SurfaceChanges::of`]).
    pub fn in_shaders(&self) -> &SurfaceChanges {
        &self.in_shaders
    }

    /// Whether the G-buffer node of `kind` makes a change the surfaces' own
    /// shaders make too.
    fn made_in_shaders(&self, kind: &str) -> bool {
        self.in_shaders.of_gbuffer_node(kind)
    }

    /// The passes that put something into this frame's G-buffer, by name, and
    /// whether any of them changes what others drew, so that every surface goes
    /// through it.
    pub fn through_gbuffer(&self) -> (Vec<&'static str>, bool) {
        (self.drawn.names(), self.changed.is_active())
    }

    /// When the passes of the node of `kind` are members: a stand-in while
    /// nothing changes the surfaces it draws, what it stands in for while
    /// something does. A change the shaders make is made in the G-buffer too
    /// where something is drawn there. Any other node as its passes say.
    fn gate(&self, kind: &str) -> Option<MemberGate> {
        let changed = self.changed.clone();
        if self.made_in_shaders(kind) {
            let drawn = self.drawn.clone();
            return Some(Arc::new(move || drawn.is_active()));
        }
        if self.stand_ins.0.iter().any(|(own, _)| own == kind) {
            Some(Arc::new(move || !changed.is_active()))
        } else if self.stand_ins.replaces(kind) {
            Some(Arc::new(move || changed.is_active()))
        } else {
            None
        }
    }

    /// Tells what the passes at `added` put into the G-buffer.
    fn count(&self, graph: &RenderGraph, added: std::ops::Range<usize>) {
        let nodes = graph.nodes();
        for (index, (_, ports)) in nodes.iter().enumerate() {
            if !added.contains(&index) {
                continue;
            }
            let mut written = ports.iter().filter(|p| p.direction != Direction::Input);
            let writes = |column: &str| {
                let phase = Phase::GBuffer.attachments();
                phase.iter().any(|target| target.name == column)
            };
            if written
                .clone()
                .any(|port| port.column == gbuffer::DEPTH.name)
            {
                self.drawn.count(index);
            } else if written.any(|port| writes(port.column)) {
                self.drawn.count(index);
                self.changed.count(index);
            }
        }
    }
}

/// `node` with the membership its place in a forward frame gives it.
pub(crate) fn routed(node: NodeDescriptor) -> NodeDescriptor {
    let kind = node.kind.clone();
    node.with_follower_gate(Arc::new(move |env| {
        env.setting::<SurfaceRoute>()
            .and_then(|route| route.gate(&kind))
    }))
}

/// [`routed`], for a drawer of the G-buffer phase: its passes count.
pub(crate) fn routed_drawer(node: NodeDescriptor) -> NodeDescriptor {
    let kind = node.kind.clone();
    routed(node).with_check(Arc::new(move |env, graph, added| {
        if let Some(route) = env.setting::<SurfaceRoute>() {
            if !route.made_in_shaders(&kind) {
                route.count(graph, added);
            }
        }
        Ok(())
    }))
}

/// `node`'s passes only work on what the frame has in its G-buffer: in a
/// forward frame they are members where something draws there.
pub(crate) fn over_the_gbuffer(node: NodeDescriptor) -> NodeDescriptor {
    node.with_follower_gate(Arc::new(|env| {
        let drawn = env.setting::<SurfaceRoute>()?.drawn.clone();
        Some(Arc::new(move || drawn.is_active()))
    }))
    .draws_no_kind()
}
