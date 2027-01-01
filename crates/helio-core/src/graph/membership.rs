//! Which passes a frame runs: the graph follows the scene.
//!
//! A graph is built from every pass a pipeline can use, but a scene uses few
//! of them: a voxel planet has no water simulation, portals, decals or sprites,
//! and nothing asks for the performance overlay. Each pass says whether it has
//! work ([`RenderPass::is_member`](crate::RenderPass::is_member)); the graph
//! asks every pass once per frame and schedules only the members. A pass that
//! leaves is kept (its configuration and persistent state stay) but is not
//! prepared, executed or given graph textures until it joins again, and it
//! allocates its content resources only while it is a member.
//!
//! Scene content is SceneDB rows. Hosts register component columns up front,
//! so a buffer's presence says nothing; [`SceneContent::holds_rows`] reads the
//! rows back whenever SceneDB reports new contents and answers whether any row
//! is live. One reader per buffer key serves every pass that asks.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Whether the passes added under it are members (see
/// [`RenderGraph::set_member_gate`](crate::graph::RenderGraph::set_member_gate)):
/// a consumer that runs only on request (a debug view, a test's readback)
/// gates its own passes and the passes it brings in through contracts (each
/// kind's tracer passes for its ray streams, the samplers' passes for its
/// light batches), so none of them is scheduled while it is off. Asked once
/// a frame, before [`RenderPass::is_member`](crate::RenderPass::is_member),
/// which a closed gate skips.
pub type MemberGate = Arc<dyn Fn() -> bool + Send + Sync>;

/// The gate of passes a graph holds once for whoever asks for them (the
/// sampling masks, the history, the light tree): open while any asker's is.
/// Under the gate of the one that happened to ask first, they would go
/// dormant for the others with it.
#[derive(Clone, Default)]
pub struct SharedGate {
    /// The gates the askers were built under (`None`: always open).
    askers: Arc<Mutex<Vec<Option<MemberGate>>>>,
}

impl SharedGate {
    /// Counts what is being built in `graph` among the askers.
    pub fn ask(&self, graph: &crate::graph::RenderGraph) {
        self.askers.lock().unwrap().push(graph.member_gate());
    }

    /// Open while any asker's gate is, those that ask later included.
    pub fn gate(&self) -> MemberGate {
        let askers = self.askers.clone();
        Arc::new(move || {
            askers
                .lock()
                .unwrap()
                .iter()
                .any(|gate| gate.as_ref().is_none_or(|open| open()))
        })
    }
}

/// Whether any of some passes is a member of the frame: what another pass's
/// membership follows (a clear and a resolve that only matter where one of them
/// draws). Made by [`RenderGraph::member_group`](crate::graph::RenderGraph::member_group);
/// read by a gate set with
/// [`RenderGraph::set_follower_gate`](crate::graph::RenderGraph::set_follower_gate).
#[derive(Clone, Default)]
pub struct MemberGroup(Arc<GroupState>);

#[derive(Default)]
struct GroupState {
    /// The passes in it, by their index as the graph is built.
    passes: Mutex<Vec<usize>>,
    active: AtomicBool,
    /// The names of those in this frame.
    names: Mutex<Vec<&'static str>>,
}

impl MemberGroup {
    /// Counts the pass at `index` of the graph being built.
    pub fn count(&self, index: usize) {
        self.0.passes.lock().unwrap().push(index);
    }

    /// Whether the pass at `index` is in it.
    pub(crate) fn counts(&self, index: usize) -> bool {
        self.0.passes.lock().unwrap().contains(&index)
    }

    /// Whether a pass in it is a member of this frame.
    pub fn is_active(&self) -> bool {
        self.0.active.load(Ordering::Relaxed)
    }

    /// The names of the passes in it that are members of this frame.
    pub fn names(&self) -> Vec<&'static str> {
        self.0.names.lock().unwrap().clone()
    }

    /// `members`: this frame's members by build-order index, with their names.
    pub(crate) fn settle(&self, members: &HashMap<usize, &'static str>) {
        let passes = self.0.passes.lock().unwrap();
        let mut names = self.0.names.lock().unwrap();
        names.clear();
        names.extend(passes.iter().filter_map(|index| members.get(index)));
        self.0.active.store(!names.is_empty(), Ordering::Relaxed);
    }
}

use crate::{BufferKey, SceneBufferLiveness, SceneBufferProjection};

/// The graph's two resolutions. `internal` is what the scene renders at (and
/// `PassContext::width`/`height`); `output` is what the frame is presented
/// at. They differ when temporal upscaling renders below the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderSize {
    pub internal: [u32; 2],
    pub output: [u32; 2],
}

impl RenderSize {
    /// Both resolutions `width` x `height`.
    pub fn uniform(width: u32, height: u32) -> Self {
        let size = [width.max(1), height.max(1)];
        Self {
            internal: size,
            output: size,
        }
    }

    pub fn new(internal: [u32; 2], output: [u32; 2]) -> Self {
        Self {
            internal: internal.map(|v| v.max(1)),
            output: output.map(|v| v.max(1)),
        }
    }

    /// The share of the display's resolution the scene renders at.
    pub fn scale(&self) -> f32 {
        self.internal[1] as f32 / self.output[1] as f32
    }
}

/// A size on screen in the display's pixels, as a person gives it: the same on
/// the display at whatever resolution frames render. A pass converts it with
/// the frame's scale (`PrepareContext::render_scale`) where it uses it, so a
/// new scale needs no new graph; the type keeps it from being read as render
/// pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct DisplayPixels(pub f32);

impl DisplayPixels {
    /// This size in the pixels of a frame rendered at `render_scale`.
    pub fn at(self, render_scale: f32) -> f32 {
        self.0 * render_scale
    }
}

/// Whether a SceneDB buffer holds live rows, answered without waiting.
#[derive(Default)]
struct RowReader {
    liveness: SceneBufferLiveness,
    /// The frame the reader was last updated in.
    updated: Option<u64>,
}

/// What a pass may ask about the scene when deciding whether it is a member
/// of the frame (see [`RenderPass::is_member`](crate::RenderPass::is_member)).
pub struct SceneContent<'a> {
    device: Option<&'a wgpu::Device>,
    queue: Option<&'a wgpu::Queue>,
    scene_buffers: Option<&'a SceneBufferProjection>,
    readers: &'a mut HashMap<&'static str, RowReader>,
    frame: u64,
}

impl SceneContent<'_> {
    /// Whether SceneDB buffer `key` holds any live row (any non-zero byte;
    /// removed rows are zeroed).
    ///
    /// Answers from the latest readback: a buffer whose contents changed is
    /// read again in the background and keeps its previous answer until the
    /// new one arrives (a frame or two), and a buffer not yet read counts as
    /// empty. So content that appears in an empty scene joins its passes a
    /// frame or two later, and a pass with content never blinks out while its
    /// rows are re-read. False while the scene has no such buffer, and before
    /// the first frame (no scene yet).
    pub fn holds_rows(&mut self, key: &'static str) -> bool {
        let (Some(device), Some(queue), Some(buffers)) =
            (self.device, self.queue, self.scene_buffers)
        else {
            return false;
        };
        let Some(handle) = buffers.get(BufferKey::of(key)) else {
            return false;
        };
        let reader = self.readers.entry(key).or_default();
        if reader.updated != Some(self.frame) {
            reader.updated = Some(self.frame);
            reader.liveness.update(device, queue, Some(handle));
        }
        reader
            .liveness
            .answer(handle)
            .or_else(|| reader.liveness.last_answer())
            .unwrap_or(false)
    }

    /// The scene's GPU buffers, when there is a scene.
    pub fn scene_buffers(&self) -> Option<&SceneBufferProjection> {
        self.scene_buffers
    }
}

/// The graph-owned readers [`SceneContent`] answers from.
#[derive(Default)]
pub(crate) struct SceneRows {
    readers: HashMap<&'static str, RowReader>,
}

impl SceneRows {
    /// A view of the scene for frame `frame`; `None` buffers (graph lock,
    /// before any frame) make every content question answer "none".
    pub(crate) fn content<'a>(
        &'a mut self,
        device: Option<&'a wgpu::Device>,
        queue: Option<&'a wgpu::Queue>,
        scene_buffers: Option<&'a SceneBufferProjection>,
        frame: u64,
    ) -> SceneContent<'a> {
        SceneContent {
            device,
            queue,
            scene_buffers,
            readers: &mut self.readers,
            frame,
        }
    }
}
