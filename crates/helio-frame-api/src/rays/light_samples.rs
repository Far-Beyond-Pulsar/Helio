//! Direct light at a point: how anything in the frame asks every kind of
//! light for a sample, without knowing a kind (the counterpart of
//! [`super::stream`] for lights).
//!
//! A **consumer** (GI's probe hits, a radiance cache's update, the
//! reference path tracer's next-event estimation, a reflection's hit)
//! declares a [`LightBatch`]: a batch of points ([`LightQuery`] rows, 32
//! bytes: a frame-space position, the footprint width it stands for, its
//! normal, two uniform numbers for where on a light and one for the choice,
//! its coordinate space) and a [`StreamHeader`](super::stream::StreamHeader)
//! for their count, and calls [`sample`].
//!
//! **The frame chooses the light.** Every kind of light registers a
//! [`LightSampler`]: it publishes its lights as **records** ([`LightRecord`],
//! 48 bytes, frame space: bounds, an orientation cone, power, range, its
//! stable id), the frame keeps **one light tree** over every sampler's
//! records (the [`LightTree`] a pass crate registers: Helio's
//! `helio-pass-light-tree`), and for each query the tree chooses one record
//! by importance with a probability it can state again later
//! (`light_tree_choose`, `light_tree_probability`, `//!use
//! frame_light_tree`). The sampler that published the chosen record
//! **evaluates** it: a point on the light drawn with the query's position
//! numbers, its radiance over the whole choice's probability
//! ([`LightSample`], 32 bytes). A sampler also answers **density questions**
//! ([`LightPdfQuery`]) for rays that met one of its lights: the density the
//! frame's choice would have given that direction, which a consumer weighs
//! its BSDF sample against (multiple importance sampling).
//!
//! **What the tree cannot see.** It weighs lights by what they would bring
//! unhindered: under a roof it chooses the sun nearly always, for nothing, and a
//! lamp of the room so seldom that the lamp counts a thousand times over when it
//! does. A consumer that knows how much of the lights' light arrives round the
//! point (a cache's mean over its own samples, or that it has none yet) says so
//! (`light_query_known`); no infinite light is then held to bring more. The
//! choice's probability holds it too, so the estimate stays unbiased whatever is
//! said, and a density question about the same point has to say the same.
//!
//! The consumer then turns each sample into an occlusion-stream ray toward
//! the light (`light_sample_dir`, `light_sample_distance`, from the point in
//! its space) and weights what gets through by its own BSDF:
//! `bsdf * cos * light_sample_radiance(s) * visibility`.
//! `light_sample_pdf(s)` is the direction's solid-angle density, the tree's
//! choice included; 0 marks a delta light (point, spot, a directional light
//! without a disc), which a BSDF sample cannot hit.
//!
//! **Two levels.** A record may stand for many lights (`RECORD_INSTANCE`:
//! an emitting mesh instance, whose triangles are lights). Its sampler keeps
//! a **bottom-level tree** over them in the object's own space, built by the
//! frame's tree from records the sampler writes ([`BottomBuild`]: the same
//! builder, nodes and importance), and descends it itself with the frame's
//! code (`//!use frame_light_bottom`), each node taken to the frame by the
//! instance's transform. A choice's probability is the top record's times
//! the bottom tree's, both walkable later. The top record moves with the
//! instance; the bottom tree is built once a shape.
//!
//! **Multiple importance sampling.** A consumer whose BSDF-sampled rays may
//! meet a sampled light weighs what they meet against its light technique
//! at the point they left: it asks a [`LightPdfBatch`] about those hits
//! ([`pdf`]), and the sampler owning each hit answers the density its light
//! technique gives that direction (0: not sampled, weight 1). [`pdf`]
//! returns which samplers' lights the stream can meet at all; a light sample
//! of any other sampler takes weight 1.
//!
//! Why the frame chooses and not each sampler: a choice made inside each
//! sampler and merged across samplers by a reservoir has a probability no
//! later ray can recompute, so nothing can weigh a BSDF sample that meets a
//! sampled light; and a choice per kind cannot rank a lamp against an
//! emitter. One tree over every kind's records ranks them all, at any
//! distance (it has no extent: nothing is centred on the eye), at O(log N) a
//! choice, and states its probability for any record.
//!
//! **Points on lights.** A sample names its point in the light's own
//! coordinates (`LightSample::point`, the sampler's encoding: a rect's or
//! disk's place on its face, a sphere's direction from its centre, a tube's
//! place along and around it, a sun's place in its disc, an emitter's
//! triangle and barycentrics; nothing for a delta light), so the same word
//! names the same point from any receiver and follows the light as it moves
//! or turns. The sampler encodes the point it drew and evaluates at the
//! decoded point: the word is exactly what was evaluated. A consumer that
//! keeps a sample (a reservoir, across frames or neighbours) asks for it
//! again with an **"at" query** ([`QUERY_AT`]): the tree draws nothing (its
//! choice pass writes the light and the probability its choice gives that
//! light's record at the query's point), and the sampler answers in the
//! light's own measure: `radiance` is what a unit of that measure (area on a
//! surface, solid angle of a sun's disc, the point of a delta light) sends
//! the receiver, the same function at every receiver, so a reservoir's
//! weight kept in that measure needs no Jacobian when reused; `pdf` keeps
//! the draw's solid-angle meaning for multiple importance sampling.
//!
//! Cost scales with the points asked for times the tree's depth (one choice
//! a point), plus one evaluation a point by the sampler of the chosen
//! record; records cost only where they change, and the tree is rebuilt only
//! when a light appears where the tree has no place for it (refitted where
//! lights moved, went out or came back, shifted on a frame-origin move).

use helio_core::graph::ports::{Access, Buffer, Contract, Io, Layout, Opt, Port, PortDecl};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use helio_core::shader::ShaderSnippet;
use helio_core::{PassContext, PortReads, RenderPass};
use helio_feature_api::{BuildEnv, FeatureRegistrar, NodeBuild};

use super::stream::{header_buffer, Stream};

/// Marker opting a shader into [`SNIPPET`] (with `frame_ray_stream`, whose
/// packings it uses, and `frame_hash`, its choices' hash:
/// [`crate::sampling::HASH_SNIPPET`]).
pub const MARKER: &str = "//!use frame_light_samples";
/// The rows' WGSL (`shaders/light_samples.wgsl`): `LightQuery`,
/// `LightSample`, `LightPdfQuery`, the queries' helpers
/// (`light_query_point`, `light_query_uniform`,
/// `light_query_position_uniforms`, `light_query_sees_space`,
/// `light_query_faces`), the light ids (`light_id`, `light_id_sampler`,
/// `light_id_local`), the "at" queries (`light_query_at`, `light_query_is_at`,
/// `light_query_at_light`, `light_query_at_point`), a sampler's answers
/// (`light_sample_of`, `light_sample_at`) and a
/// consumer's reads (`light_sample_found`, `light_sample_dir`,
/// `light_sample_distance`, `light_sample_radiance`, `light_sample_pdf`,
/// `light_sample_point`).
pub const SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(MARKER, "../shaders/light_samples.wgsl");

/// Marker opting a shader into [`RECORDS_SNIPPET`] (with `frame_ray_stream`
/// and `frame_light_samples`).
pub const RECORDS_MARKER: &str = "//!use frame_light_records";
/// The records' and nodes' WGSL (`shaders/light_records.wgsl`):
/// `LightRecord`, `LightTreeNode`, `LightTreeInfo`, the record flags,
/// `light_record_cones`
/// (a cone pair packed conservatively), `light_record_info`,
/// `light_tree_leaf`, `light_tree_union` (two nodes' bound), and
/// `light_tree_importance`: the importance a point gives a node, pure, for
/// the tree's build and any bottom-level tree.
pub const RECORDS_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(RECORDS_MARKER, "../shaders/light_records.wgsl");

/// Marker opting a shader into [`TREE_SNIPPET`] (with `frame_ray_stream`,
/// `frame_hash`, `frame_light_samples` and `frame_light_records`).
pub const TREE_MARKER: &str = "//!use frame_light_tree";
/// The choice over the frame's tree (`shaders/light_tree.wgsl`):
/// `light_tree_choose`, `light_tree_probability`,
/// `light_tree_record`. The reader binds [`LIGHT_TREE_NODES`],
/// [`LIGHT_TREE_LEAVES`] and [`LIGHT_TREE_INFO`] as `light_tree_nodes`,
/// `light_tree_leaves` and `light_tree_info`.
pub const TREE_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(TREE_MARKER, "../shaders/light_tree.wgsl");

/// Marker opting a shader into [`BOTTOM_SNIPPET`] (with `frame_ray_stream`,
/// `frame_hash`, `frame_light_samples` and `frame_light_records`).
pub const BOTTOM_MARKER: &str = "//!use frame_light_bottom";
/// A bottom-level tree, chosen from and walked (`shaders/light_bottom.wgsl`):
/// `light_bottom_choose`, `light_bottom_probability`, a node taken to the
/// frame by its tree's object-to-frame transform (`light_bottom_in_frame`).
/// The reader binds the sampler's bottom nodes and leaves as
/// `light_bottom_nodes` and `light_bottom_leaves`.
pub const BOTTOM_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(BOTTOM_MARKER, "../shaders/light_bottom.wgsl");

/// The tree's nodes ([`LightTreeNode`] rows), as its pass publishes them.
pub const LIGHT_TREE_NODES: Contract<Buffer> = rows(
    "light_tree_nodes",
    "helio.light_tree_node",
    LightTreeNode::BYTES,
);
/// Each record slot's leaf node (`u32`, `LIGHT_TREE_NONE`: not in the
/// tree).
pub const LIGHT_TREE_LEAVES: Contract<Buffer> = rows("light_tree_leaves", "helio.u32", 4);
/// The tree's counts ([`LightTreeInfo`]).
pub const LIGHT_TREE_INFO: Contract<Buffer> = rows(
    "light_tree_info",
    "helio.light_tree_info",
    LightTreeInfo::BYTES,
);

/// Samplers a frame can hold: a light id names its sampler in four bits,
/// from 1 (0 names no light).
pub const MAX_SAMPLERS: usize = 15;

/// `LightQuery::space` bit: the point is lit from every side.
pub const QUERY_ANY_SIDE: u32 = 0x8000_0000;
/// `LightQuery::space` bit: an "at" query (`light_query_at`): no choice is
/// drawn; `pick` names a light (a light id) and `random` a point on it (a
/// sample's `point`), and the light's sampler answers in the light's own
/// measure (module docs, "Points on lights").
pub const QUERY_AT: u32 = 0x4000_0000;
/// `LightQuery::space` bit: skip infinite records flagged with
/// [`RECORD_DIRECT_INFINITE`] during light-tree selection (`direct`'s
/// budgeted infinite lights are sampled directly instead of through ReSTIR).
pub const QUERY_NO_DIRECT_INFINITE: u32 = 0x2000_0000;
/// `LightQuery::space` bit: only what lights that never move give the point (a
/// bake's question). The choice among lights is as any query's; a sampler
/// answers one that chose a light which may move with no light.
pub const QUERY_FIXED_LIGHTS: u32 = 0x1000_0000;
/// `LightQuery::space` bit: a point whose light goes on to other surfaces (a hit
/// of global illumination's rays); a light may be authored to bounce more or less
/// than it lights.
pub const QUERY_BOUNCED: u32 = 0x0800_0000;

/// How far a directional light is (`LightSample::distance`).
pub const SAMPLE_FAR: f32 = 1e30;

/// `LightRecord::info` flags (`light_records.wgsl`'s `LIGHT_RECORD_*`).
pub const RECORD_DELTA: u32 = 1;
pub const RECORD_TWO_SIDED: u32 = 2;
pub const RECORD_INFINITE: u32 = 4;
pub const RECORD_INSTANCE: u32 = 8;
/// Infinite light handled directly by the direct pass's infinite-light
/// budget (skipped in light-tree importance when [`QUERY_NO_DIRECT_INFINITE`]
/// is set on `LightQuery::space`, kept for GI/reflections/unbudgeted queries).
pub const RECORD_DIRECT_INFINITE: u32 = 16;

/// Words before a sampler's changed records in its changes buffer
/// ([`LightRecords::changes`]): how many changed, then zeros.
pub const CHANGES_HEADER_WORDS: u32 = 4;

/// `LightQuery` (see the WGSL), 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightQuery {
    pub position: [f32; 3],
    /// The footprint the point stands for (metres across).
    pub width: f32,
    /// The side it is lit from (`pack_unit`).
    pub normal: u32,
    /// Two uniform numbers for where on a light, 16 bits each (low first).
    pub random: u32,
    /// A uniform number for the choice among lights (an "at" query: the
    /// light id).
    pub pick: u32,
    /// Bits 0..16 its coordinate space (`SceneRay::space`'s encoding), bit
    /// 31 [`QUERY_ANY_SIDE`], bit 30 [`QUERY_AT`], bit 29
    /// [`QUERY_NO_DIRECT_INFINITE`], bit 27 [`QUERY_BOUNCED`].
    pub space: u32,
}

impl LightQuery {
    pub const BYTES: u64 = std::mem::size_of::<Self>() as u64;
}

/// `LightSample` (see the WGSL), 32 bytes. A cleared row (zeros) holds no
/// sample.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightSample {
    /// Incident radiance over the whole choice's probability (an "at"
    /// answer: in the light's own measure, no probability divided out).
    pub radiance: [f32; 3],
    pub distance: f32,
    /// Toward the light (`pack_unit`).
    pub dir: u32,
    /// Solid-angle density, the tree's choice included (0: a delta light).
    pub pdf: f32,
    /// The point on the light in the light's own coordinates (its sampler's
    /// encoding; the same from every receiver).
    pub point: u32,
    /// The sampler's number (from 1) in bits 28..32, its own stable id of
    /// the light below; 0: no sample.
    pub light: u32,
}

impl LightSample {
    pub const BYTES: u64 = std::mem::size_of::<Self>() as u64;

    /// `light_sample_found`.
    pub fn found(&self) -> bool {
        self.light != 0
    }

    /// The sampler that gave the sample.
    pub fn sampler(&self) -> SamplerId {
        SamplerId(self.light >> 28)
    }
}

/// `LightRecord` (see `light_records.wgsl`), 48 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightRecord {
    pub lo: [f32; 3],
    pub power: f32,
    pub hi: [f32; 3],
    pub range: f32,
    pub axis: u32,
    pub cones: u32,
    pub light: u32,
    pub info: u32,
}

impl LightRecord {
    pub const BYTES: u64 = std::mem::size_of::<Self>() as u64;
}

/// `LightTreeNode` (see `light_records.wgsl`), 64 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightTreeNode {
    pub lo: [f32; 3],
    pub power: f32,
    pub hi: [f32; 3],
    pub range: f32,
    pub axis: u32,
    pub cones: u32,
    pub first: u32,
    pub second: u32,
    pub parent: u32,
    pub info: u32,
    pub spaces: [u32; 2],
}

impl LightTreeNode {
    pub const BYTES: u64 = std::mem::size_of::<Self>() as u64;
    /// `second`'s bit of a leaf.
    pub const LEAF: u32 = 0x8000_0000;
    /// No node (`parent` of a root).
    pub const NONE: u32 = u32::MAX;
}

/// `LightTreeInfo` (see `light_records.wgsl`), 112 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightTreeInfo {
    pub finite: u32,
    pub infinite: u32,
    pub root: u32,
    pub leaf_base: u32,
    pub records: u32,
    pub builds: u32,
    pub refits: u32,
    pub shifts: u32,
    pub depth: u32,
    pub set_changes: u32,
    pub updates: u32,
    pub _pad: u32,
    /// Sampler number s's first record slot is `bases[s]`.
    pub bases: [u32; 16],
}

impl LightTreeInfo {
    pub const BYTES: u64 = std::mem::size_of::<Self>() as u64;
}

/// `LightPdfQuery` (see the WGSL), 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightPdfQuery {
    pub position: [f32; 3],
    pub width: f32,
    pub normal: u32,
    pub space: u32,
    /// The row of the batch's stream ([`LightPdfBatch::stream`]) whose
    /// nearest hit the ray met.
    pub row: u32,
    pub _pad: u32,
}

/// The smallest step of a bottom-level tree's first record slot
/// ([`BottomBuild::record_base`]): its records, and its leaves' map, start
/// on a storage binding's alignment (256 bytes: 64 four-byte words).
pub const BOTTOM_RECORD_ALIGN: u32 = 64;
/// The smallest step of a bottom-level tree's first node
/// ([`BottomBuild::node_base`]; 4 nodes of 64 bytes are 256).
pub const BOTTOM_NODE_ALIGN: u32 = 4;
/// Bytes between two bottom-level trees' [`LightTreeInfo`]s.
pub const BOTTOM_INFO_STRIDE: u64 = 256;

/// A bottom-level tree a sampler asks the frame's tree to build over records
/// it wrote (an emitting mesh's triangles, in the mesh's own space): the
/// frame's one builder, the same nodes, the same importance and the same
/// probability walk as the frame's tree (`//!use frame_light_bottom`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BottomBuild {
    /// Its [`LightRecord`]s: `count` rows from this slot of
    /// [`BottomBuffers::records`] (a multiple of [`BOTTOM_RECORD_ALIGN`]);
    /// each record's leaf goes to the same slot of [`BottomBuffers::leaves`].
    pub record_base: u32,
    pub count: u32,
    /// Its nodes: `2 * count` from this node of [`BottomBuffers::nodes`] (a
    /// multiple of [`BOTTOM_NODE_ALIGN`]), internal ones first, the leaves
    /// from `count` on (the frame tree's layout, node numbers relative to
    /// `node_base`).
    pub node_base: u32,
    /// Its [`LightTreeInfo`] (`root`, `leaf_base`, `finite`) at this index
    /// of [`BottomBuffers::infos`] ([`BOTTOM_INFO_STRIDE`] apart).
    pub info: u32,
}

/// The buffers a sampler's bottom-level trees live in.
#[derive(Clone, Debug)]
pub struct BottomBuffers {
    pub records: wgpu::Buffer,
    pub nodes: wgpu::Buffer,
    pub leaves: wgpu::Buffer,
    pub infos: wgpu::Buffer,
}

/// The bottom-level trees a sampler asks for this frame ([`LightRecords::bottoms`]):
/// written in its records pass's `prepare`, taken by the tree's, built in
/// the tree's pass after the sampler's records pass wrote their records.
#[derive(Debug, Default)]
pub struct BottomBuilds {
    pub buffers: Option<BottomBuffers>,
    pub builds: Vec<BottomBuild>,
}

/// A pass's ports of one [`LightBatch`].
#[derive(Clone, Copy, Debug)]
pub struct LightBatchPorts {
    pub header: Port<Buffer>,
    pub queries: Port<Buffer>,
    pub samples: Port<Buffer>,
}

impl LightPdfQuery {
    pub const BYTES: u64 = std::mem::size_of::<Self>() as u64;
}

/// A batch of points a consumer asks for direct light at each frame (module
/// docs). Its buffers are graph resources under these names; the consumer
/// owns them ([`LightBatchBuffers`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LightBatch {
    pub name: &'static str,
    /// The most points it holds.
    pub capacity: u32,
    /// Whether its consumer's shadow rays cross media ([`Self::through_media`]).
    pub media: bool,
    /// `StreamHeader`, one: the dispatch over the points (groups of
    /// [`super::stream::GROUP`]) and their count.
    pub header: &'static str,
    /// [`LightQuery`] rows.
    pub queries: &'static str,
    /// [`LightSample`] rows, one a query.
    pub samples: &'static str,
}

impl LightBatch {
    pub fn header_contract(&self) -> Contract<Buffer> {
        rows(
            self.header,
            "helio.ray_header",
            super::stream::StreamHeader::BYTES,
        )
    }

    pub fn queries_contract(&self) -> Contract<Buffer> {
        rows(self.queries, "helio.light_query", LightQuery::BYTES)
    }

    pub fn samples_contract(&self) -> Contract<Buffer> {
        rows(self.samples, "helio.light_sample", LightSample::BYTES)
    }

    /// The ports of the pass that makes and publishes the buffers.
    pub fn declare_owner(&self, io: &mut Io) -> LightBatchPorts {
        LightBatchPorts {
            header: {
                let c = self.header_contract();
                io.publish(c.name, c)
            },
            queries: {
                let c = self.queries_contract();
                io.publish(c.name, c)
            },
            samples: {
                let c = self.samples_contract();
                io.publish(c.name, c)
            },
        }
    }

    /// The ports of a pass that reads them.
    pub fn declare_reader(&self, io: &mut Io) -> LightBatchPorts {
        LightBatchPorts {
            header: {
                let c = self.header_contract();
                io.read(c.name, c)
            },
            queries: {
                let c = self.queries_contract();
                io.read(c.name, c)
            },
            samples: {
                let c = self.samples_contract();
                io.read(c.name, c)
            },
        }
    }

    /// The ports of a pass that answers the queries.
    pub fn declare_answerer(&self, io: &mut Io) -> LightBatchPorts {
        LightBatchPorts {
            header: {
                let c = self.header_contract();
                io.read(c.name, c)
            },
            queries: {
                let c = self.queries_contract();
                io.read(c.name, c)
            },
            samples: {
                let c = self.samples_contract();
                io.modify(c.name, c, Access::StorageReadWrite)
            },
        }
    }

    /// The batch `name` (unique in a graph: its resources are
    /// `<name>_light_header`, `<name>_light_queries`,
    /// `<name>_light_samples`).
    pub fn new(name: &'static str, capacity: u32) -> Self {
        let resource = |suffix: &str| crate::static_name(&format!("{name}_{suffix}"));
        Self {
            name,
            capacity,
            media: false,
            header: resource("light_header"),
            queries: resource("light_queries"),
            samples: resource("light_samples"),
        }
    }

    /// A batch whose consumer sends its shadow rays through the media
    /// ([`Stream::through_media`]): what a medium takes of a light stops
    /// those rays, so the samples hold none of the media's published shadow
    /// ([`LightEvaluation::through_media`]).
    pub fn through_media(mut self) -> Self {
        self.media = true;
        self
    }
}

/// A batch's buffers, made by its consumer, which writes the header and the
/// queries and publishes them ([`Self::publish`]). The samples hold what an
/// earlier frame, or another batch, left: what answers the batch ([`sample`])
/// writes every row the header counts, and a consumer reads no other: the frame's rows ([`Self::of_frame`]) or its own
/// ([`Self::new`]), as a ray stream's
/// ([`StreamBuffers`](super::stream::StreamBuffers)).
pub struct LightBatchBuffers {
    pub header: wgpu::Buffer,
    pub queries: wgpu::Buffer,
    pub samples: wgpu::Buffer,
}

impl LightBatchBuffers {
    /// Row buffers for this frame, up to `batch`'s capacity
    /// ([`helio_core::PassContext::lease_buffer`]); `header` is the consumer's
    /// own ([`header_buffer`](super::stream::header_buffer)).
    pub fn of_frame(
        ctx: &helio_core::PassContext<'_>,
        batch: &LightBatch,
        ports: &LightBatchPorts,
        header: &wgpu::Buffer,
    ) -> Self {
        let rows = u64::from(batch.capacity.max(1));
        let lease = |port, label, bytes| ctx.lease_buffer(port, label, rows * bytes);
        Self {
            header: header.clone(),
            queries: lease(ports.queries, "Light queries", LightQuery::BYTES),
            samples: lease(ports.samples, "Light samples", LightSample::BYTES),
        }
    }

    pub fn new(device: &wgpu::Device, batch: &LightBatch) -> Self {
        let rows = u64::from(batch.capacity.max(1));
        let buffer = |what: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{} {what}", batch.name)),
                size,
                usage: usage | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            header: header_buffer(device, &format!("{} light header", batch.name)),
            queries: buffer(
                "light queries",
                rows * LightQuery::BYTES,
                wgpu::BufferUsages::empty(),
            ),
            samples: buffer(
                "light samples",
                rows * LightSample::BYTES,
                wgpu::BufferUsages::COPY_SRC,
            ),
        }
    }

    /// Publishes the buffers on the ports that declared them.
    pub fn publish(&self, ports: &LightBatchPorts, io: &mut helio_core::PassIo<'_>) {
        io.publish_buffer(ports.header, &self.header);
        io.publish_buffer(ports.queries, &self.queries);
        io.publish_buffer(ports.samples, &self.samples);
    }
}

/// A pass's ports of one [`LightPdfBatch`].
#[derive(Clone, Copy, Debug)]
pub struct LightPdfBatchPorts {
    pub header: Port<Buffer>,
    pub queries: Port<Buffer>,
    pub densities: Port<Buffer>,
    pub radiances: Port<Buffer>,
}

/// A batch of density questions ([`LightPdfQuery`] rows) a consumer asks
/// about the nearest hits of one of its streams (`stream`): for each, the
/// density with which the light technique at the point the ray left would
/// have drawn the ray's direction. Its densities (`f32` a query), cleared to
/// 0 by the consumer, are written by the sampler whose tracer owns each hit
/// (it reads the hit's row, payload and distance from the stream).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LightPdfBatch {
    pub name: &'static str,
    pub capacity: u32,
    /// The nearest-hit stream whose rows the queries name.
    pub stream: Stream,
    /// `StreamHeader`, one.
    pub header: &'static str,
    /// [`LightPdfQuery`] rows.
    pub queries: &'static str,
    /// `f32` densities, one a query.
    pub densities: &'static str,
    /// `vec4<f32>` sampler radiances, one a query (`.xyz` radiance, `.w > 0`
    /// where a sampler owns the hit light's emission).
    pub radiances: &'static str,
}

impl LightPdfBatch {
    pub fn header_contract(&self) -> Contract<Buffer> {
        rows(
            self.header,
            "helio.ray_header",
            super::stream::StreamHeader::BYTES,
        )
    }

    pub fn queries_contract(&self) -> Contract<Buffer> {
        rows(self.queries, "helio.light_pdf_query", LightPdfQuery::BYTES)
    }

    pub fn densities_contract(&self) -> Contract<Buffer> {
        rows(self.densities, "helio.light_density", DENSITY_BYTES)
    }

    pub fn radiances_contract(&self) -> Contract<Buffer> {
        rows(self.radiances, "helio.light_radiance", RADIANCE_BYTES)
    }

    /// The ports of the pass that makes and publishes the buffers.
    pub fn declare_owner(&self, io: &mut Io) -> LightPdfBatchPorts {
        LightPdfBatchPorts {
            header: {
                let c = self.header_contract();
                io.publish(c.name, c)
            },
            queries: {
                let c = self.queries_contract();
                io.publish(c.name, c)
            },
            densities: {
                let c = self.densities_contract();
                io.publish(c.name, c)
            },
            radiances: {
                let c = self.radiances_contract();
                io.publish(c.name, c)
            },
        }
    }

    /// The ports of a pass that reads them.
    pub fn declare_reader(&self, io: &mut Io) -> LightPdfBatchPorts {
        LightPdfBatchPorts {
            header: {
                let c = self.header_contract();
                io.read(c.name, c)
            },
            queries: {
                let c = self.queries_contract();
                io.read(c.name, c)
            },
            densities: {
                let c = self.densities_contract();
                io.read(c.name, c)
            },
            radiances: {
                let c = self.radiances_contract();
                io.read(c.name, c)
            },
        }
    }

    /// The ports of a pass that answers the queries.
    pub fn declare_answerer(&self, io: &mut Io) -> LightPdfBatchPorts {
        LightPdfBatchPorts {
            header: {
                let c = self.header_contract();
                io.read(c.name, c)
            },
            queries: {
                let c = self.queries_contract();
                io.read(c.name, c)
            },
            densities: {
                let c = self.densities_contract();
                io.modify(c.name, c, Access::StorageReadWrite)
            },
            radiances: {
                let c = self.radiances_contract();
                io.modify(c.name, c, Access::StorageReadWrite)
            },
        }
    }

    /// The batch `name` about `stream`'s hits (its resources
    /// `<name>_pdf_header`, `<name>_pdf_queries`, `<name>_pdf_densities`,
    /// `<name>_pdf_radiances`).
    pub fn new(name: &'static str, capacity: u32, stream: Stream) -> Self {
        let resource = |suffix: &str| crate::static_name(&format!("{name}_{suffix}"));
        Self {
            name,
            capacity,
            stream,
            header: resource("pdf_header"),
            queries: resource("pdf_queries"),
            densities: resource("pdf_densities"),
            radiances: resource("pdf_radiances"),
        }
    }
}

/// Bytes of a density (an `f32`) and of a sampler radiance (a `vec4<f32>`).
const DENSITY_BYTES: u64 = 4;
const RADIANCE_BYTES: u64 = 16;

/// A density batch's buffers, made by its consumer, which writes the header
/// and the queries, clears the densities and radiances each frame
/// ([`Self::clear`]) and publishes them ([`Self::publish`]): the frame's rows
/// ([`Self::of_frame`]) or its own ([`Self::new`]), as a ray stream's
/// ([`StreamBuffers`](super::stream::StreamBuffers)).
pub struct LightPdfBatchBuffers {
    /// The queries the rows are for: the buffers may be larger.
    rows: u64,
    pub header: wgpu::Buffer,
    pub queries: wgpu::Buffer,
    pub densities: wgpu::Buffer,
    pub radiances: wgpu::Buffer,
}

impl LightPdfBatchBuffers {
    /// Row buffers for this frame, up to `batch`'s capacity
    /// ([`helio_core::PassContext::lease_buffer`]); `header` is the consumer's
    /// own ([`header_buffer`](super::stream::header_buffer)).
    pub fn of_frame(
        ctx: &helio_core::PassContext<'_>,
        batch: &LightPdfBatch,
        ports: &LightPdfBatchPorts,
        header: &wgpu::Buffer,
    ) -> Self {
        let rows = u64::from(batch.capacity.max(1));
        let lease = |port, label, bytes| ctx.lease_buffer(port, label, rows * bytes);
        Self {
            rows,
            header: header.clone(),
            queries: lease(ports.queries, "Light density queries", LightPdfQuery::BYTES),
            densities: lease(ports.densities, "Light densities", DENSITY_BYTES),
            radiances: lease(ports.radiances, "Light density radiances", RADIANCE_BYTES),
        }
    }

    pub fn new(device: &wgpu::Device, batch: &LightPdfBatch) -> Self {
        let rows = u64::from(batch.capacity.max(1));
        let buffer = |what: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{} {what}", batch.name)),
                size,
                usage: usage | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            rows,
            header: header_buffer(device, &format!("{} pdf header", batch.name)),
            queries: buffer(
                "pdf queries",
                rows * LightPdfQuery::BYTES,
                wgpu::BufferUsages::empty(),
            ),
            densities: buffer(
                "pdf densities",
                rows * DENSITY_BYTES,
                wgpu::BufferUsages::COPY_SRC,
            ),
            radiances: buffer(
                "pdf radiances",
                rows * RADIANCE_BYTES,
                wgpu::BufferUsages::COPY_SRC,
            ),
        }
    }

    /// Clears the densities and radiances: no hit met a sampled light.
    pub fn clear(&self, cmds: &mut helio_core::CommandRecorder<'_>) {
        cmds.clear_buffer(&self.densities, 0, Some(self.rows * DENSITY_BYTES));
        cmds.clear_buffer(&self.radiances, 0, Some(self.rows * RADIANCE_BYTES));
    }

    /// Publishes the buffers on the ports that declared them.
    pub fn publish(&self, ports: &LightPdfBatchPorts, io: &mut helio_core::PassIo<'_>) {
        io.publish_buffer(ports.header, &self.header);
        io.publish_buffer(ports.queries, &self.queries);
        io.publish_buffer(ports.densities, &self.densities);
        io.publish_buffer(ports.radiances, &self.radiances);
    }
}

/// A sampler's number in the light ids it writes (bits 28..32): 1 and up,
/// in registration order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SamplerId(pub u32);

/// What a sampler's records pass tells the tree each frame (written in its
/// `prepare`, read in the tree's).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecordsFrame {
    /// Record slots its records buffer holds (its stable ids are below).
    pub capacity: u32,
    /// Whether it writes its records this frame (its changes buffer then
    /// names what changed).
    pub written: bool,
    /// Bumped whenever its records buffer is made anew (its contents then
    /// start from nothing: the tree takes every record again).
    pub generation: u64,
}

/// Where a sampler publishes its records for the tree (names the frame
/// gives it) and what it tells the tree each frame.
#[derive(Clone, Debug)]
pub struct LightRecords {
    /// [`LightRecord`] rows, `capacity` of them, at its stable ids.
    pub records: &'static str,
    /// `u32` words: [`CHANGES_HEADER_WORDS`] (how many records changed this
    /// frame, then zeros), then the changed records' stable ids.
    pub changes: &'static str,
    pub frame: Arc<Mutex<RecordsFrame>>,
    /// The bottom-level trees it asks the frame's tree to build this frame
    /// ([`BottomBuilds`]; none for a sampler whose records are its lights).
    pub bottoms: Arc<Mutex<BottomBuilds>>,
}

impl LightRecords {
    pub fn records_contract(&self) -> Contract<Buffer> {
        rows(self.records, "helio.light_record", LightRecord::BYTES)
    }

    pub fn changes_contract(&self) -> Contract<Buffer> {
        rows(self.changes, "helio.u32", 4)
    }

    /// The names sampler `id` publishes under.
    pub fn of(id: SamplerId) -> Self {
        Self {
            records: crate::static_name(&format!("light_records_{}", id.0)),
            changes: crate::static_name(&format!("light_record_changes_{}", id.0)),
            frame: Arc::default(),
            bottoms: Arc::default(),
        }
    }
}

const fn rows(name: &'static str, id: &'static str, stride: u64) -> Contract<Buffer> {
    Contract::buffer(name, Layout { id, stride })
}

/// Marker opting a consumer compute shader into the frame's composed light
/// evaluation group (`LightEvaluation::snippet` / `LightEvaluation::resolve`).
pub const EVALUATE_MARKER: &str = "//!use frame_light_evaluate";

/// Adds a sampler's records pass to the graph being built (once a graph).
pub type RecordsBuild = Arc<
    dyn Fn(&mut NodeBuild<'_, '_>, &LightRecords, SamplerId) -> Result<(), String> + Send + Sync,
>;
/// Adds a sampler's optional post-pass over a [`LightBatch`] (for example,
/// resolving exact textured emission for rows naming this sampler).
pub type SamplerBuild =
    Arc<dyn Fn(&mut NodeBuild<'_, '_>, &LightBatch, SamplerId) -> Result<(), String> + Send + Sync>;
/// Adds a sampler's density answers for one batch, if the batch's stream
/// can meet its lights (its tracer answers that stream): `Ok(true)` when it
/// answers, `Ok(false)` when no ray of that stream can meet one of its
/// lights (then it adds nothing).
pub type PdfBuild = Arc<
    dyn Fn(&mut NodeBuild<'_, '_>, &LightPdfBatch, SamplerId) -> Result<bool, String> + Send + Sync,
>;

/// One GPU resource a [`LightSampler`]'s evaluation WGSL reads inside the
/// frame's composed evaluation bind group (`//!use frame_light_evaluate`).
#[derive(Clone, Copy, Debug)]
pub struct SamplerBinding {
    /// Diagnostic label (for example, `"lights"`).
    pub name: &'static str,
    /// WGSL module-scope binding declaration without attributes (for example,
    /// `"var<storage, read> lights: array<GpuLight>"`).
    pub wgsl: &'static str,
    /// Binding layout type for compute shader stage visibility.
    pub ty: wgpu::BindingType,
}

/// Per-graph runtime binder produced by [`SamplerEvaluation::make_binder`]:
/// declares graph dependencies, updates any frame state in `prepare`, and
/// provides the sampler's bind group entries starting at `first_binding`.
pub trait SamplerBinder: Send + Sync {
    /// Declares what [`Self::bind`] reads (graph columns optional where the
    /// pass that makes them may be dormant, and scene columns) into the
    /// consuming pass's ports, keeping the handles.
    fn declare(&mut self, _io: &mut Io) {}

    /// The consumer's shadow rays cross the media
    /// ([`LightEvaluation::through_media`]): from here on the sampler's lights
    /// arrive as if there were none. A sampler that reads no published shadow
    /// of the media has nothing to do.
    fn through_media(&mut self) {}

    /// Updates any per-frame CPU-prepared uniform/state before `bind`.
    fn prepare(&mut self, _ctx: &helio_core::PrepareContext<'_>) {}

    /// Returns one [`wgpu::BindGroupEntry`] per declared [`SamplerBinding`] in
    /// order, starting at `first_binding`, falling back to stand-ins when scene
    /// content is absent.
    fn bind<'a>(
        &'a mut self,
        ctx: &'a helio_core::PassContext<'_>,
        first_binding: u32,
    ) -> Vec<wgpu::BindGroupEntry<'a>>;
}

/// Constructs a [`SamplerBinder`] for one graph build.
pub type BinderMake =
    Arc<dyn Fn(&mut BuildEnv<'_>, SamplerId) -> Box<dyn SamplerBinder> + Send + Sync>;

/// How a [`LightSampler`] exposes its light evaluation functions
/// (`<prefix>_draw`, `<prefix>_at`, `<prefix>_density`) directly inside
/// consumer compute kernels via `//!use frame_light_evaluate`.
#[derive(Clone)]
pub struct SamplerEvaluation {
    /// Function prefix: `<prefix>_draw(q, light)`, `<prefix>_at(q, light, point)`,
    /// `<prefix>_density(q, light, point)`.
    pub prefix: &'static str,
    /// Whether a light of this sampler has parts a consumer can choose once
    /// for many receivers (an emitting mesh's triangles). `source` then also
    /// defines `<prefix>_part(b: LightTreeBox, space_flags, draw, light) ->
    /// LightPart`, one part for every receiver in a box, and
    /// `<prefix>_draw_part(q, light, part)`, `<prefix>_draw` on that part
    /// alone: its density and radiance are the part's, without the
    /// probability it was chosen with.
    pub parts: bool,
    /// WGSL source defining `<prefix>_draw`, `<prefix>_at`, `<prefix>_density`
    /// using the binding names declared in `bindings` (without `@group`/`@binding`
    /// attributes, which [`evaluation`] assigns).
    pub source: &'static str,
    /// Additional snippets referenced by `source` (collected transitively by
    /// [`LightEvaluation::resolve`]).
    pub snippets: &'static [ShaderSnippet],
    /// Bindings appended to the frame's composed bind group in registration order.
    pub bindings: &'static [SamplerBinding],
    /// Creates the per-graph binder for this sampler.
    pub make_binder: BinderMake,
}

/// A kind of light's answer to the frame's light contract (module docs).
#[derive(Clone)]
pub struct LightSampler {
    /// The kind, for diagnostics (`lights`).
    pub name: &'static str,
    /// Whether it publishes lights in this graph. `false`: it adds no pass,
    /// and its lights are not in the tree.
    pub supported: Arc<dyn Fn(&BuildEnv<'_>) -> bool + Send + Sync>,
    /// Adds the pass writing its [`LightRecord`]s under the given names
    /// (module docs, [`LightRecords`]): in its `prepare` it sets the frame's
    /// [`RecordsFrame`]; each frame its records may have changed it writes
    /// every record at its stable id (frame space; power 0: no light),
    /// compares each with what the buffer held (moved by the frame's origin
    /// move, if any) and lists what changed. Frames nothing changed it
    /// records nothing.
    pub records: RecordsBuild,
    /// Composable evaluation WGSL + bindings callable inside any consumer
    /// compute kernel via `//!use frame_light_evaluate`.
    pub evaluation: SamplerEvaluation,
    /// Optional post-pass over a [`LightBatch`] for batch consumers that need
    /// work outside inline evaluation (for example, exact textured emission
    /// resolved by a ray-trace / hit-program stream for rows naming this sampler).
    pub resolve: Option<SamplerBuild>,
    /// Adds the pass answering density questions for the rays its tracer's
    /// hits own (`None`: no ray meets its lights): for each query whose
    /// stream row's nearest hit is on one of its lights, the density
    /// `light_tree_probability` of that light's record at the query's point
    /// times the density of the point on the light its evaluation would
    /// draw, as a solid angle.
    pub pdf: Option<PdfBuild>,
    /// Whether normal geometry rays (`Stream::meets_lights == false`, such as
    /// GI reflection rays) still hit this sampler's lights as scene geometry
    /// (`true` for emissive meshes, `false` for analytic lights).
    pub met_by_surface_rays: bool,
    /// Whether the scene holds any of its lights (asked once a frame, as a
    /// pass's membership is): a consumer whose points only lights light (the
    /// lights' direct pass) is dormant while no sampler holds one
    /// ([`content`]).
    pub content: ContentFn,
}

/// Whether the scene holds any of a sampler's lights ([`LightSampler::content`]).
pub type ContentFn = Arc<dyn Fn(&mut helio_core::SceneContent<'_>) -> bool + Send + Sync>;

/// Adds the tree's build to the graph (once a graph, after every sampler's
/// records pass), given every answering sampler's records.
pub type TreeBuild = Arc<
    dyn Fn(&mut NodeBuild<'_, '_>, &[(SamplerId, LightRecords)]) -> Result<(), String>
        + Send
        + Sync,
>;
/// Adds the frame's batch evaluation pass (`LightSamplePass`) over
/// `//!use frame_light_evaluate` for one [`LightBatch`].
pub type ChooseBuild =
    Arc<dyn Fn(&mut NodeBuild<'_, '_>, &LightBatch) -> Result<(), String> + Send + Sync>;

/// The frame's light tree, as the pass crate that builds it registers it.
#[derive(Clone)]
pub struct LightTree {
    pub build: TreeBuild,
    pub batch: ChooseBuild,
}

/// Shader binding counts per compute stage, checked against `device.limits()`
/// when building a pipeline that binds [`LightEvaluation`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderResourceCounts {
    pub bind_groups: u32,
    pub storage_buffers: u32,
    pub uniform_buffers: u32,
    pub sampled_textures: u32,
    pub storage_textures: u32,
    pub samplers: u32,
}

struct BoundSampler {
    first_binding: u32,
    bindings_len: u32,
    snippets: &'static [ShaderSnippet],
    binder: Box<dyn SamplerBinder>,
}

/// Composed light-evaluation bind group and WGSL snippet (`//!use frame_light_evaluate`)
/// for a consumer compute pass at a specific `@group(group)` index.
pub struct LightEvaluation {
    group: u32,
    layout: wgpu::BindGroupLayout,
    snippet: ShaderSnippet,
    total_bindings: usize,
    frame_uniform: wgpu::Buffer,
    empty_nodes: wgpu::Buffer,
    empty_leaves: wgpu::Buffer,
    empty_info: wgpu::Buffer,
    samplers: Vec<BoundSampler>,
    cache: helio_core::gpu_cache::GpuCache,
    last_frame: Option<u64>,
    last_bg: Option<(
        u64,
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::BindGroup,
    )>,
    counts: ShaderResourceCounts,
    /// The tree's ports, once declared.
    tree: Option<[Opt<Buffer>; 3]>,
}

#[repr(C)]
#[derive(Clone, Copy, Zeroable, Pod)]
struct LightEvaluateFrame {
    eye: [f32; 4],
}

fn has_marker(text: &str, marker: &str) -> bool {
    let mut rest = text;
    while let Some(at) = rest.find(marker) {
        let end = at + marker.len();
        let whole = !rest[end..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if whole {
            return true;
        }
        rest = &rest[end..];
    }
    false
}

fn push_unique_snippet(out: &mut Vec<ShaderSnippet>, snippet: ShaderSnippet) {
    if !out.iter().any(|s| s.marker == snippet.marker) {
        out.push(snippet);
    }
}

fn intern_evaluation_wgsl(
    group: u32,
    samplers: &[(SamplerId, &'static str, &SamplerEvaluation)],
) -> &'static str {
    use std::collections::HashMap;
    use std::fmt::Write as _;
    use std::sync::OnceLock;

    #[derive(Hash, PartialEq, Eq)]
    struct BindingKey {
        name: &'static str,
        wgsl: &'static str,
        ty: wgpu::BindingType,
    }

    #[derive(Hash, PartialEq, Eq)]
    struct SamplerKey {
        id: u32,
        name: &'static str,
        prefix: &'static str,
        parts: bool,
        source: &'static str,
        bindings: Vec<BindingKey>,
    }

    #[derive(Hash, PartialEq, Eq)]
    struct Key {
        group: u32,
        samplers: Vec<SamplerKey>,
    }

    static CACHE: OnceLock<Mutex<HashMap<Key, &'static str>>> = OnceLock::new();
    let key = Key {
        group,
        samplers: samplers
            .iter()
            .map(|(id, name, eval)| SamplerKey {
                id: id.0,
                name,
                prefix: eval.prefix,
                parts: eval.parts,
                source: eval.source,
                bindings: eval
                    .bindings
                    .iter()
                    .map(|b| BindingKey {
                        name: b.name,
                        wgsl: b.wgsl,
                        ty: b.ty,
                    })
                    .collect(),
            })
            .collect(),
    };
    let mut cache = CACHE.get_or_init(Default::default).lock().unwrap();
    if let Some(&wgsl) = cache.get(&key) {
        return wgsl;
    }

    let mut text = String::new();
    let _ = writeln!(text, "//!use frame_ray_stream");
    let _ = writeln!(text, "//!use frame_hash");
    let _ = writeln!(text, "//!use frame_light_samples");
    let _ = writeln!(text, "//!use frame_light_records");
    let _ = writeln!(text, "//!use frame_light_tree");
    let _ = writeln!(text, "struct LightEvaluateFrame {{ eye: vec4<f32>, }}");
    let _ = writeln!(
        text,
        "@group({group}) @binding(0) var<storage, read> light_tree_nodes: array<LightTreeNode>;"
    );
    let _ = writeln!(
        text,
        "@group({group}) @binding(1) var<storage, read> light_tree_leaves: array<u32>;"
    );
    let _ = writeln!(
        text,
        "@group({group}) @binding(2) var<storage, read> light_tree_info: LightTreeInfo;"
    );
    let _ = writeln!(
        text,
        "@group({group}) @binding(3) var<uniform> light_evaluate_frame: LightEvaluateFrame;"
    );
    let _ = writeln!(
        text,
        "fn light_evaluate_eye() -> vec3<f32> {{ return light_evaluate_frame.eye.xyz; }}"
    );

    let mut binding = 4u32;
    for (_, _, eval) in samplers {
        for b in eval.bindings {
            let _ = writeln!(text, "@group({group}) @binding({binding}) {};", b.wgsl);
            binding += 1;
        }
    }
    for (_, _, eval) in samplers {
        text.push_str(eval.source);
        if !eval.source.ends_with('\n') {
            text.push('\n');
        }
    }

    let _ = writeln!(
        text,
        "fn light_evaluate_draw(q: LightQuery, light: u32) -> LightDraw {{"
    );
    let _ = writeln!(text, "    switch light_id_sampler(light) {{");
    for (id, _, eval) in samplers {
        let _ = writeln!(
            text,
            "        case {}u: {{ return {}_draw(q, light); }}",
            id.0, eval.prefix
        );
    }
    let _ = writeln!(text, "        default: {{ return light_draw_none(); }}");
    let _ = writeln!(text, "    }}");
    let _ = writeln!(text, "}}");

    // One part of a light for a box of receivers, and a draw on it: a light
    // without parts is its only one.
    let _ = writeln!(
        text,
        "fn light_evaluate_part(b: LightTreeBox, space_flags: u32, draw: ptr<function, LightBoxDraw>, light: u32) -> LightPart {{"
    );
    let _ = writeln!(text, "    switch light_id_sampler(light) {{");
    for (id, _, eval) in samplers.iter().filter(|(_, _, eval)| eval.parts) {
        let _ = writeln!(
            text,
            "        case {}u: {{ return {}_part(b, space_flags, draw, light); }}",
            id.0, eval.prefix
        );
    }
    let _ = writeln!(text, "        default: {{ return LightPart(0u, 1.0); }}");
    let _ = writeln!(text, "    }}");
    let _ = writeln!(text, "}}");
    let _ = writeln!(
        text,
        "fn light_evaluate_draw_part(q: LightQuery, light: u32, part: u32) -> LightDraw {{"
    );
    let _ = writeln!(text, "    switch light_id_sampler(light) {{");
    for (id, _, eval) in samplers.iter().filter(|(_, _, eval)| eval.parts) {
        let _ = writeln!(
            text,
            "        case {}u: {{ return {}_draw_part(q, light, part); }}",
            id.0, eval.prefix
        );
    }
    let _ = writeln!(
        text,
        "        default: {{ return light_evaluate_draw(q, light); }}"
    );
    let _ = writeln!(text, "    }}");
    let _ = writeln!(text, "}}");

    let _ = writeln!(
        text,
        "fn light_evaluate_at(q: LightQuery, light: u32, point: u32) -> LightDraw {{"
    );
    let _ = writeln!(text, "    let sampler = light_id_sampler(light);");
    let _ = writeln!(
        text,
        "    if sampler == 0u || sampler > 15u {{ return light_draw_none(); }}"
    );
    let _ = writeln!(
        text,
        "    let record = light_tree_record(sampler, light_id_local(light));"
    );
    let _ = writeln!(
        text,
        "    if record >= light_tree_info.records {{ return light_draw_none(); }}"
    );
    let _ = writeln!(text, "    let leaf = light_tree_leaves[record];");
    let _ = writeln!(
        text,
        "    if leaf == LIGHT_TREE_NONE || light_tree_nodes[leaf].first != light {{ return light_draw_none(); }}"
    );
    let _ = writeln!(text, "    switch sampler {{");
    for (id, _, eval) in samplers {
        let _ = writeln!(
            text,
            "        case {}u: {{ return {}_at(q, light, point); }}",
            id.0, eval.prefix
        );
    }
    let _ = writeln!(text, "        default: {{ return light_draw_none(); }}");
    let _ = writeln!(text, "    }}");
    let _ = writeln!(text, "}}");

    let _ = writeln!(
        text,
        "fn light_evaluate_density(q: LightQuery, light: u32, point: u32) -> f32 {{"
    );
    let _ = writeln!(text, "    let sampler = light_id_sampler(light);");
    let _ = writeln!(
        text,
        "    if sampler == 0u || sampler > 15u {{ return 0.0; }}"
    );
    let _ = writeln!(
        text,
        "    let record = light_tree_record(sampler, light_id_local(light));"
    );
    let _ = writeln!(
        text,
        "    if record >= light_tree_info.records {{ return 0.0; }}"
    );
    let _ = writeln!(text, "    let leaf = light_tree_leaves[record];");
    let _ = writeln!(
        text,
        "    if leaf == LIGHT_TREE_NONE || light_tree_nodes[leaf].first != light {{ return 0.0; }}"
    );
    let _ = writeln!(text, "    switch sampler {{");
    for (id, _, eval) in samplers {
        let _ = writeln!(
            text,
            "        case {}u: {{ return {}_density(q, light, point); }}",
            id.0, eval.prefix
        );
    }
    let _ = writeln!(text, "        default: {{ return 0.0; }}");
    let _ = writeln!(text, "    }}");
    let _ = writeln!(text, "}}");

    let _ = writeln!(
        text,
        "fn light_evaluate_sample(q: LightQuery) -> LightSample {{"
    );
    let _ = writeln!(text, "    if light_query_is_at(q) {{");
    let _ = writeln!(text, "        let light = light_query_at_light(q);");
    let _ = writeln!(text, "        let point = light_query_at_point(q);");
    let _ = writeln!(text, "        let d = light_evaluate_at(q, light, point);");
    let _ = writeln!(
        text,
        "        if !any(d.radiance > vec3<f32>(0.0)) {{ return LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u); }}"
    );
    let _ = writeln!(
        text,
        "        return light_sample_at(q, d.radiance, d.dir, d.distance);"
    );
    let _ = writeln!(text, "    }}");
    let _ = writeln!(text, "    let c = light_tree_choose(q);");
    let _ = writeln!(
        text,
        "    if c.light == 0u || !(c.probability > 0.0) {{ return LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u); }}"
    );
    let _ = writeln!(text, "    let d = light_evaluate_draw(q, c.light);");
    let _ = writeln!(
        text,
        "    return light_sample_of(c.light, c.probability, d.radiance, d.dir, d.distance, d.density, d.point);"
    );
    let _ = writeln!(text, "}}");

    let leaked: &'static str = Box::leak(text.into_boxed_str());
    cache.insert(key, leaked);
    leaked
}

fn resolve_composed(
    source: &str,
    own: &[ShaderSnippet],
    eval_snippet: ShaderSnippet,
    extra_snippets: &[&'static [ShaderSnippet]],
) -> String {
    let mut all = Vec::new();
    for &s in own {
        push_unique_snippet(&mut all, s);
    }
    push_unique_snippet(&mut all, super::stream::SNIPPET);
    push_unique_snippet(&mut all, super::stream::SURFACE_SNIPPET);
    push_unique_snippet(&mut all, crate::sampling::HASH_SNIPPET);
    push_unique_snippet(&mut all, SNIPPET);
    push_unique_snippet(&mut all, RECORDS_SNIPPET);
    push_unique_snippet(&mut all, TREE_SNIPPET);
    push_unique_snippet(&mut all, BOTTOM_SNIPPET);
    for snippets in extra_snippets {
        for &s in *snippets {
            push_unique_snippet(&mut all, s);
        }
    }
    push_unique_snippet(&mut all, eval_snippet);

    let mut seed = source.to_owned();
    loop {
        let mut extra = String::new();
        for s in &all {
            if has_marker(&seed, s.marker) {
                for line in s.source.lines() {
                    let t = line.trim_start();
                    if t.starts_with("//!use ") && !has_marker(&seed, t) && !has_marker(&extra, t) {
                        extra.push_str(t);
                        extra.push('\n');
                    }
                }
            }
        }
        if extra.is_empty() {
            break;
        }
        seed = format!("{extra}{seed}");
    }
    helio_core::shader::resolve_with(&seed, &all).into_owned()
}

/// Composes `//!use frame_light_evaluate` for CPU shader validation tests
/// without requiring a GPU device (`naga` / `reflect_entry`).
pub fn resolve_evaluation_for_test(
    group: u32,
    samplers: &[(SamplerId, &'static str, &SamplerEvaluation)],
    source: &str,
    own: &[ShaderSnippet],
) -> String {
    let wgsl = intern_evaluation_wgsl(group, samplers);
    let eval_snippet = ShaderSnippet::new(EVALUATE_MARKER, wgsl);
    let extra: Vec<&'static [ShaderSnippet]> =
        samplers.iter().map(|(_, _, e)| e.snippets).collect();
    resolve_composed(source, own, eval_snippet, &extra)
}

impl LightEvaluation {
    /// The `@group(group)` index this evaluation's bindings occupy.
    pub fn group(&self) -> u32 {
        self.group
    }

    /// The bind group layout for `@group(group)`.
    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// The interned `//!use frame_light_evaluate` snippet.
    pub fn snippet(&self) -> ShaderSnippet {
        self.snippet
    }

    /// Resource counts contributed by this group alone.
    pub fn counts(&self) -> ShaderResourceCounts {
        self.counts
    }

    /// Validates `self.counts + consumer` against `device.limits()` at
    /// pipeline build time so limits are never exceeded at dispatch.
    pub fn check_limits(
        &self,
        device: &wgpu::Device,
        consumer: ShaderResourceCounts,
    ) -> Result<(), String> {
        let limits = device.limits();
        let bind_groups = consumer.bind_groups.max(self.group + 1);
        let storage = self.counts.storage_buffers + consumer.storage_buffers;
        let uniform = self.counts.uniform_buffers + consumer.uniform_buffers;
        let sampled = self.counts.sampled_textures + consumer.sampled_textures;
        let storage_tex = self.counts.storage_textures + consumer.storage_textures;
        let samplers = self.counts.samplers + consumer.samplers;
        let mut exceeded = Vec::new();
        if bind_groups > limits.max_bind_groups {
            exceeded.push(format!(
                "bind_groups {bind_groups} > {}",
                limits.max_bind_groups
            ));
        }
        if storage > limits.max_storage_buffers_per_shader_stage {
            exceeded.push(format!(
                "storage_buffers {storage} > {}",
                limits.max_storage_buffers_per_shader_stage
            ));
        }
        if uniform > limits.max_uniform_buffers_per_shader_stage {
            exceeded.push(format!(
                "uniform_buffers {uniform} > {}",
                limits.max_uniform_buffers_per_shader_stage
            ));
        }
        if sampled > limits.max_sampled_textures_per_shader_stage {
            exceeded.push(format!(
                "sampled_textures {sampled} > {}",
                limits.max_sampled_textures_per_shader_stage
            ));
        }
        if storage_tex > limits.max_storage_textures_per_shader_stage {
            exceeded.push(format!(
                "storage_textures {storage_tex} > {}",
                limits.max_storage_textures_per_shader_stage
            ));
        }
        if samplers > limits.max_samplers_per_shader_stage {
            exceeded.push(format!(
                "samplers {samplers} > {}",
                limits.max_samplers_per_shader_stage
            ));
        }
        if exceeded.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "light evaluation + consumer exceeds device limits: {}",
                exceeded.join(", ")
            ))
        }
    }

    /// Declares the tree and what every sampler's evaluation reads into the
    /// consuming pass's ports. Once, before [`Self::bind_group`].
    pub fn declare(&mut self, io: &mut Io) {
        self.tree = Some(
            [LIGHT_TREE_NODES, LIGHT_TREE_LEAVES, LIGHT_TREE_INFO].map(|c| io.maybe(c.name, c)),
        );
        for sampler in &mut self.samplers {
            sampler.binder.declare(io);
        }
    }

    /// For a consumer whose shadow rays cross the media: its lights arrive
    /// undimmed by what the media publish of their shadow, which the rays
    /// find themselves.
    pub fn through_media(mut self) -> Self {
        for sampler in &mut self.samplers {
            sampler.binder.through_media();
        }
        self
    }

    /// Updates the frame uniform (`eye`) and each sampler binder.
    pub fn prepare(&mut self, ctx: &helio_core::PrepareContext<'_>) {
        let eye = ctx.camera_data.position_near;
        let frame = LightEvaluateFrame {
            eye: [eye[0], eye[1], eye[2], 0.0],
        };
        helio_core::upload::write_buffer(
            ctx.queue,
            &self.frame_uniform,
            0,
            bytemuck::bytes_of(&frame),
        );
        self.last_bg = None;
        for sampler in &mut self.samplers {
            sampler.binder.prepare(ctx);
        }
    }

    /// Builds or fetches from cache the bind group for `@group(self.group)`.
    pub fn bind_group(&mut self, ctx: &helio_core::PassContext<'_>) -> wgpu::BindGroup {
        let read = ctx.ports.read();
        let [nodes, leaves, info] = self.tree.expect("declared before it is bound");
        let nodes = read.try_buffer(nodes).unwrap_or(&self.empty_nodes);
        let leaves = read.try_buffer(leaves).unwrap_or(&self.empty_leaves);
        let info = read.try_buffer(info).unwrap_or(&self.empty_info);
        if let Some((frame, ref ln, ref ll, ref li, ref bg)) = self.last_bg {
            if frame == ctx.frame_num && ln == nodes && ll == leaves && li == info {
                return bg.clone();
            }
        }
        if self.last_frame != Some(ctx.frame_num) {
            self.cache.end_frame();
            self.last_frame = Some(ctx.frame_num);
        }
        let mut entries = Vec::with_capacity(self.total_bindings);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: nodes.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 1,
            resource: leaves.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: info.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 3,
            resource: self.frame_uniform.as_entire_binding(),
        });
        for sampler in &mut self.samplers {
            let bound = sampler.binder.bind(ctx, sampler.first_binding);
            debug_assert_eq!(bound.len(), sampler.bindings_len as usize);
            entries.extend(bound);
        }
        let bg = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Light evaluation"),
                layout: &self.layout,
                entries: &entries,
            },
        );
        self.last_bg = Some((
            ctx.frame_num,
            nodes.clone(),
            leaves.clone(),
            info.clone(),
            bg.clone(),
        ));
        bg
    }

    /// Expands `source` with `own` snippets, `frame_light_evaluate`, and all
    /// transitive `//!use` markers reachable from active snippets.
    pub fn resolve(&self, source: &str, own: &[ShaderSnippet]) -> String {
        let extra: Vec<&'static [ShaderSnippet]> =
            self.samplers.iter().map(|s| s.snippets).collect();
        resolve_composed(source, own, self.snippet, &extra)
    }
}

/// Composes [`LightEvaluation`] for all supported light samplers in this graph
/// at bind group `group`. Returns `None` when [`sampled`] is 0 (no consumer
/// should build anything).
pub fn evaluation(env: &mut BuildEnv<'_>, group: u32) -> Option<LightEvaluation> {
    let samplers = supported(env);
    if samplers.is_empty() {
        return None;
    }

    let pairs: Vec<(SamplerId, &'static str, &SamplerEvaluation)> = samplers
        .iter()
        .map(|(id, s)| (*id, s.name, &s.evaluation))
        .collect();
    let wgsl = intern_evaluation_wgsl(group, &pairs);
    let snippet = ShaderSnippet::new(EVALUATE_MARKER, wgsl);

    let storage_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let uniform_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };

    let mut layout_entries = vec![
        storage_entry(0),
        storage_entry(1),
        storage_entry(2),
        uniform_entry(3),
    ];
    let mut counts = ShaderResourceCounts {
        bind_groups: 1,
        storage_buffers: 3,
        uniform_buffers: 1,
        sampled_textures: 0,
        storage_textures: 0,
        samplers: 0,
    };

    let mut next_binding = 4u32;
    let mut bound_samplers = Vec::with_capacity(samplers.len());

    for (id, sampler) in &samplers {
        let first_binding = next_binding;
        for b in sampler.evaluation.bindings {
            layout_entries.push(wgpu::BindGroupLayoutEntry {
                binding: next_binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: b.ty,
                count: None,
            });
            match b.ty {
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { .. },
                    ..
                } => counts.storage_buffers += 1,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    ..
                } => counts.uniform_buffers += 1,
                wgpu::BindingType::Texture { .. } => counts.sampled_textures += 1,
                wgpu::BindingType::StorageTexture { .. } => counts.storage_textures += 1,
                wgpu::BindingType::Sampler(_) => counts.samplers += 1,
                _ => {}
            }
            next_binding += 1;
        }
        let binder = (sampler.evaluation.make_binder)(env, *id);
        bound_samplers.push(BoundSampler {
            first_binding,
            bindings_len: sampler.evaluation.bindings.len() as u32,
            snippets: sampler.evaluation.snippets,
            binder,
        });
    }

    let layout = env
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Light evaluation"),
            entries: &layout_entries,
        });

    let zero_buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
        env.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let frame_uniform = zero_buffer(
        "Light evaluation frame",
        std::mem::size_of::<LightEvaluateFrame>() as u64,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    );
    let empty_nodes = zero_buffer(
        "Light evaluation empty nodes",
        LightTreeNode::BYTES,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    let empty_leaves = zero_buffer(
        "Light evaluation empty leaves",
        4,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    env.queue
        .write_buffer(&empty_leaves, 0, bytemuck::bytes_of(&u32::MAX));
    let empty_info = zero_buffer(
        "Light evaluation empty info",
        LightTreeInfo::BYTES,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );

    Some(LightEvaluation {
        group,
        layout,
        snippet,
        total_bindings: next_binding as usize,
        frame_uniform,
        empty_nodes,
        empty_leaves,
        empty_info,
        samplers: bound_samplers,
        cache: helio_core::gpu_cache::GpuCache::new(),
        last_frame: None,
        last_bg: None,
        counts,
        tree: None,
    })
}

#[derive(Default)]
struct Samplers(Vec<LightSampler>);

/// This graph's tree: its builder, whether its passes were added, the
/// records the samplers publish, and the member gates of the batches that
/// use it (`None`: always a member). The records and the tree are members
/// while any batch's passes can be: a consumer that runs only on request
/// (the reference) does not keep them for the others, nor do the others
/// drop them from under it.
#[derive(Default)]
struct Tree {
    tree: Option<LightTree>,
    added: bool,
    users: helio_core::SharedGate,
}

/// What a feature registers its kind's light sampler through.
pub trait RegisterLightSampler {
    /// Registers `sampler` for every graph built with this feature.
    fn light_sampler(&mut self, sampler: LightSampler);
}

impl RegisterLightSampler for FeatureRegistrar<'_> {
    fn light_sampler(&mut self, sampler: LightSampler) {
        self.prepare(Arc::new(move |env| offer(env, sampler.clone())));
    }
}

/// What the frame's light tree registers through.
pub trait RegisterLightTree {
    /// Registers `tree` for every graph built with this feature.
    fn light_tree(&mut self, tree: LightTree);
}

impl RegisterLightTree for FeatureRegistrar<'_> {
    fn light_tree(&mut self, tree: LightTree) {
        self.prepare(Arc::new(move |env| offer_tree(env, tree.clone())));
    }
}

/// Offers `sampler` to the graph being built ([`RegisterLightSampler`] does
/// it for a feature; a test or a host without features calls it directly).
///
/// # Panics
///
/// Past [`MAX_SAMPLERS`] samplers.
pub fn offer(env: &mut BuildEnv<'_>, sampler: LightSampler) {
    let samplers = &mut env.shared(Samplers::default).0;
    assert!(
        samplers.len() < MAX_SAMPLERS,
        "a frame holds at most {MAX_SAMPLERS} light samplers"
    );
    samplers.push(sampler);
}

/// Offers the frame's light tree to the graph being built
/// ([`RegisterLightTree`] does it for a feature).
///
/// # Panics
///
/// When a graph is offered two trees: the choice has one owner.
pub fn offer_tree(env: &mut BuildEnv<'_>, tree: LightTree) {
    let state = env.shared(Tree::default);
    assert!(state.tree.is_none(), "a frame has one light tree");
    state.tree = Some(tree);
}

/// The samplers that can run in this graph, each with its id.
fn supported(env: &mut BuildEnv<'_>) -> Vec<(SamplerId, LightSampler)> {
    let samplers = env.shared(Samplers::default).0.clone();
    samplers
        .into_iter()
        .enumerate()
        .filter(|(_, sampler)| (sampler.supported)(env))
        .map(|(index, sampler)| (SamplerId(index as u32 + 1), sampler))
        .collect()
}

/// How many samplers would answer a batch in this graph: a consumer whose
/// points no light kind samples builds nothing for its direct light.
pub fn sampled(env: &mut BuildEnv<'_>) -> usize {
    supported(env).len()
}

/// The number the sampler registered as `name` has in this graph (the light
/// ids its records carry; `None`: not registered, or unsupported here): how
/// a kind's other passes (its tracer's densities) name its lights.
pub fn id_of(env: &mut BuildEnv<'_>, name: &str) -> Option<SamplerId> {
    supported(env)
        .into_iter()
        .find(|(_, sampler)| sampler.name == name)
        .map(|(id, _)| id)
}

/// Whether the scene holds any light a batch in this graph could be answered
/// with: any answering sampler's [`LightSampler::content`]. A consumer that
/// asks for light only where there is some (the lights' direct pass) makes its
/// first pass's membership of it.
pub fn content(env: &mut BuildEnv<'_>) -> ContentFn {
    let samplers: Vec<ContentFn> = supported(env)
        .into_iter()
        .map(|(_, sampler)| sampler.content)
        .collect();
    Arc::new(move |scene| samplers.iter().any(|holds| holds(scene)))
}

/// Like [`content`], excluding the sampler named `exclude` (e.g. so a direct
/// light consumer can combine local-only presence for the `"lights"` sampler
/// with every other sampler's content check without counting directional-only
/// `LIGHT_LIST` tables).
pub fn content_excluding(env: &mut BuildEnv<'_>, exclude: &str) -> ContentFn {
    let samplers: Vec<ContentFn> = supported(env)
        .into_iter()
        .filter(|(_, sampler)| sampler.name != exclude)
        .map(|(_, sampler)| sampler.content)
        .collect();
    Arc::new(move |scene| samplers.iter().any(|holds| holds(scene)))
}

/// Whether a pass of this graph asks for the frame's lights at the view's own
/// pixels ([`sample`]), so the lights a ray from such a pixel can meet are
/// already in the pixel's direct light. A consumer whose rays gather indirect
/// light leaves a met light's emission out only then: without such a pass
/// (the direct light off, or evaluated in closed form, which has no emitting
/// meshes) what its rays meet is the only way that light reaches the pixel.
///
/// Shared through [`pixels_sampled`]; read it while the frame runs, as the
/// pass that says so may build after its readers.
#[derive(Clone, Debug, Default)]
pub struct PixelsSampled(Arc<std::sync::OnceLock<()>>);

impl PixelsSampled {
    /// The graph samples the frame's lights at the view's pixels.
    pub fn set(&self) {
        let _ = self.0.set(());
    }

    pub fn get(&self) -> bool {
        self.0.get().is_some()
    }
}

/// This graph's [`PixelsSampled`].
pub fn pixels_sampled(env: &mut BuildEnv<'_>) -> PixelsSampled {
    env.shared(PixelsSampled::default).clone()
}

/// The names of the samplers that would answer a batch in this graph.
pub fn sampler_names(env: &mut BuildEnv<'_>) -> Vec<&'static str> {
    supported(env)
        .into_iter()
        .map(|(_, sampler)| sampler.name)
        .collect()
}

/// Adds the frame's light tree to the graph being built, once a graph (with
/// every answering sampler's records pass before it), for passes that read
/// the tree: a batch's choice ([`sample`] calls it) or a tracer that walks
/// the tree's nodes (the lights' tracer). The tree and the records are
/// members while any of their users' passes can be. Returns whether any
/// sampler answers (false: nothing added).
///
/// # Errors
///
/// When samplers answer but no light tree was offered (a host that builds
/// no frame features), or a pass fails to build.
pub fn tree(build: &mut NodeBuild<'_, '_>) -> Result<bool, String> {
    build.hidden(|build| add_tree(build))
}

/// [`tree`]'s passes: the requesting node's pins are not theirs.
fn add_tree(build: &mut NodeBuild<'_, '_>) -> Result<bool, String> {
    let samplers = supported(build.env);
    if samplers.is_empty() {
        return Ok(false);
    }
    let state = build.env.shared(Tree::default);
    let Some(tree) = state.tree.clone() else {
        return Err("the frame has no light tree".to_string());
    };
    let users = state.users.clone();
    users.ask(build.graph);
    if !std::mem::replace(&mut state.added, true) {
        build.for_askers(&users, |build| {
            let mut published = Vec::with_capacity(samplers.len());
            for (id, sampler) in &samplers {
                let records = LightRecords::of(*id);
                (sampler.records)(build, &records, *id)
                    .map_err(|error| format!("{}'s light records: {error}", sampler.name))?;
                published.push((*id, records));
            }
            (tree.build)(build, &published).map_err(|e| format!("the light tree: {e}"))
        })?;
    }
    Ok(true)
}

/// Adds what answers `batch`, after the consumer's pass that wrote its
/// queries and before whatever reads the samples:
/// the frame's tree ([`tree`], the first time), the frame's batch evaluation
/// pass ([`LightTree::batch`]), and every sampler's optional [`LightSampler::resolve`]
/// post-pass. Every row the batch's header counts holds its answer then, no
/// light where there is none: where no sampler answers, one pass that writes
/// that. Returns how many samplers answer.
///
/// # Errors
///
/// When samplers answer but no light tree was offered (a host that builds
/// no frame features), or a pass fails to build.
pub fn sample(build: &mut NodeBuild<'_, '_>, batch: &LightBatch) -> Result<usize, String> {
    build.hidden(|build| add_sample(build, batch))
}

/// The answer to a batch in a graph without lights: none.
struct NoSamples {
    decls: Vec<PortDecl>,
    samples: Port<Buffer>,
}

impl NoSamples {
    fn new(batch: &LightBatch) -> Self {
        let mut io = Io::default();
        let samples = batch.declare_answerer(&mut io).samples;
        Self {
            decls: io.into_ports(),
            samples,
        }
    }
}

impl RenderPass for NoSamples {
    fn name(&self) -> &'static str {
        "LightSamplesNone"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let samples = ctx.buffer(self.samples);
        ctx.graphics_cmds().clear_buffer(&samples, 0, None);
        Ok(())
    }
}

/// [`sample`]'s passes: the requesting node's pins are not theirs.
fn add_sample(build: &mut NodeBuild<'_, '_>, batch: &LightBatch) -> Result<usize, String> {
    let samplers = supported(build.env);
    if samplers.is_empty() {
        build.graph.add_pass(Box::new(NoSamples::new(batch)));
        return Ok(0);
    }
    tree(build).map_err(|error| format!("`{}` asks for light samples: {error}", batch.name))?;
    let state = build.env.shared(Tree::default);
    let tree = state.tree.clone().expect("offered: `tree` checked");
    (tree.batch)(build, batch)
        .map_err(|error| format!("the light tree's batch for `{}`: {error}", batch.name))?;
    for (id, sampler) in &samplers {
        if let Some(resolve) = &sampler.resolve {
            resolve(build, batch, *id).map_err(|error| {
                format!("{}'s resolve of `{}`: {error}", sampler.name, batch.name)
            })?;
        }
    }
    Ok(samplers.len())
}

/// Adds every answering sampler's density answers for `batch` (after the
/// consumer wrote its questions and cleared its densities, and after its
/// stream was traced; after the tree's build, which a batch of light samples
/// added earlier in the graph). Returns the samplers whose lights the
/// batch's stream can meet, a bit a sampler number (bit `s` for sampler
/// `s`, `light_sample_met` in WGSL): the multiple importance sampling of a
/// consumer weighs its light sample of any other sampler's light by 1, since
/// no ray of its stream can find that light.
///
/// # Errors
///
/// When a pass fails to build.
pub fn pdf(build: &mut NodeBuild<'_, '_>, batch: &LightPdfBatch) -> Result<u32, String> {
    build.hidden(|build| add_pdf(build, batch))
}

/// [`pdf`]'s passes: the requesting node's pins are not theirs.
fn add_pdf(build: &mut NodeBuild<'_, '_>, batch: &LightPdfBatch) -> Result<u32, String> {
    let samplers = supported(build.env);
    if samplers.iter().any(|(_, sampler)| sampler.pdf.is_some()) {
        tree(build)
            .map_err(|error| format!("`{}` asks for light densities: {error}", batch.name))?;
    }
    let mut met = 0u32;
    for (id, sampler) in &samplers {
        if let Some(pdf) = &sampler.pdf {
            let answers = pdf(build, batch, *id).map_err(|error| {
                format!("{}'s densities of `{}`: {error}", sampler.name, batch.name)
            })?;
            if answers {
                met |= 1 << id.0;
            }
        }
    }
    Ok(met)
}

/// Bitmask of supported samplers whose lights normal surface rays
/// (`Stream::meets_lights == false`) hit directly (`LightSampler::met_by_surface_rays`),
/// matching `light_sample_met(s, mask)` in WGSL.
pub fn surface_met_samplers(env: &mut BuildEnv<'_>) -> u32 {
    let mut mask = 0u32;
    for (id, sampler) in supported(env) {
        if sampler.met_by_surface_rays {
            mask |= 1 << id.0;
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_have_their_contract_sizes() {
        assert_eq!(LightQuery::BYTES, 32);
        assert_eq!(LightSample::BYTES, 32);
        assert_eq!(LightRecord::BYTES, 48);
        assert_eq!(LightTreeNode::BYTES, 64);
        assert_eq!(LightTreeInfo::BYTES, 112);
        assert_eq!(LightPdfQuery::BYTES, 32);
    }

    #[test]
    fn a_batch_names_its_resources() {
        let batch = LightBatch::new("test_points", 64);
        assert_eq!(batch.header, "test_points_light_header");
        assert_eq!(batch.queries, "test_points_light_queries");
        assert_eq!(batch.samples, "test_points_light_samples");
        assert_eq!(LightBatch::new("test_points", 64), batch);
        let stream = super::super::stream::Stream::new(
            "test_rays",
            super::super::stream::RayClass::Nearest,
            8,
        );
        let pdfs = LightPdfBatch::new("test_rays", 8, stream);
        assert_eq!(pdfs.densities, "test_rays_pdf_densities");
        assert_eq!(pdfs.radiances, "test_rays_pdf_radiances");
        assert_eq!(pdfs.stream, stream);
        let records = LightRecords::of(SamplerId(3));
        assert_eq!(records.records, "light_records_3");
        assert_eq!(records.changes, "light_record_changes_3");
    }

    /// A cleared row holds no sample; a light id names its sampler.
    #[test]
    fn a_sample_names_its_sampler() {
        assert!(!LightSample::default().found());
        let s = LightSample {
            light: (2 << 28) | 7,
            ..Default::default()
        };
        assert!(s.found());
        assert_eq!(s.sampler(), SamplerId(2));
    }

    struct EmptyBinder;
    impl SamplerBinder for EmptyBinder {
        fn bind<'a>(
            &'a mut self,
            _ctx: &'a helio_core::PassContext<'_>,
            _first_binding: u32,
        ) -> Vec<wgpu::BindGroupEntry<'a>> {
            Vec::new()
        }
    }

    fn test_sampler(name: &'static str, supported: bool) -> LightSampler {
        LightSampler {
            name,
            supported: Arc::new(move |_| supported),
            records: Arc::new(|_, _, _| Ok(())),
            evaluation: SamplerEvaluation {
                prefix: name,
                parts: false,
                source: match name {
                    "first" => {
                        "fn first_draw(q: LightQuery, light: u32) -> LightDraw { return light_draw_none(); }\n\
                         fn first_at(q: LightQuery, light: u32, point: u32) -> LightDraw { return light_draw_none(); }\n\
                         fn first_density(q: LightQuery, light: u32, point: u32) -> f32 { return 0.0; }\n"
                    }
                    "third" => {
                        "//!use test_extra_helper\n\
                         fn third_draw(q: LightQuery, light: u32) -> LightDraw { return helper_draw(); }\n\
                         fn third_at(q: LightQuery, light: u32, point: u32) -> LightDraw { return helper_draw(); }\n\
                         fn third_density(q: LightQuery, light: u32, point: u32) -> f32 { return 0.0; }\n"
                    }
                    _ => {
                        "fn absent_draw(q: LightQuery, light: u32) -> LightDraw { return light_draw_none(); }\n\
                         fn absent_at(q: LightQuery, light: u32, point: u32) -> LightDraw { return light_draw_none(); }\n\
                         fn absent_density(q: LightQuery, light: u32, point: u32) -> f32 { return 0.0; }\n"
                    }
                },
                snippets: match name {
                    "third" => {
                        const EXTRA: &[ShaderSnippet] = &[ShaderSnippet::new(
                            "//!use test_extra_helper",
                            "fn helper_draw() -> LightDraw { return light_draw_none(); }",
                        )];
                        EXTRA
                    }
                    _ => &[],
                },
                bindings: &[],
                make_binder: Arc::new(|_, _| Box::new(EmptyBinder)),
            },
            resolve: None,
            pdf: None,
            met_by_surface_rays: false,
            content: Arc::new(move |_| supported),
        }
    }

    #[test]
    fn samplers_register_in_order_and_unsupported_ones_drop_out() {
        crate::test_env::with_env(|env| {
            assert_eq!(sampled(env), 0);
            assert!(evaluation(env, 1).is_none());
            offer(env, test_sampler("first", true));
            offer(env, test_sampler("absent", false));
            offer(env, test_sampler("third", true));
            assert_eq!(sampled(env), 2);
            assert_eq!(sampler_names(env), vec!["first", "third"]);
            // Ids keep registration order (the unsupported one's is unused).
            let ids: Vec<_> = supported(env).into_iter().map(|(id, _)| id).collect();
            assert_eq!(ids, vec![SamplerId(1), SamplerId(3)]);
        });
    }

    /// Composed evaluation shaders validate with naga at the requested group
    /// number, resolve transitive snippets, and reflect exact group/bindings.
    #[test]
    fn evaluation_composes_literal_group_and_transitive_snippets() {
        crate::test_env::with_env(|env| {
            offer(env, test_sampler("first", true));
            offer(env, test_sampler("absent", false));
            offer(env, test_sampler("third", true));

            let eval = evaluation(env, 2).expect("2 supported samplers");
            let consumer = "\
                //!use frame_light_evaluate\n\
                @group(0) @binding(0) var<storage, read_write> out_buf: array<LightSample>;\n\
                @compute @workgroup_size(1)\n\
                fn main() {\n\
                    let eye = light_evaluate_eye();\n\
                    let q = LightQuery(eye, 0.0, 0u, 0u, 0u, 0u);\n\
                    out_buf[0] = light_evaluate_sample(q);\n\
                }\n";
            let resolved = eval.resolve(consumer, &[]);
            assert!(!resolved.contains("absent_draw"));
            assert!(resolved.contains("@group(2) @binding(0)"));
            assert!(resolved.contains("@group(2) @binding(3)"));
            let reflected = helio_core::shader::reflection::reflect_entry(&resolved, "main")
                .expect("naga + reflect_entry");
            let group2: Vec<u32> = reflected
                .iter()
                .filter(|b| b.group == 2)
                .map(|b| b.binding)
                .collect();
            assert_eq!(group2, vec![0, 1, 2, 3]);
            assert!(reflected.iter().any(|b| b.group == 0 && b.binding == 0));

            // Baseline device (8 storage buffers/stage): 3 tree + 4 consumer fits, 3 + 6 fails.
            assert!(eval
                .check_limits(
                    env.device,
                    ShaderResourceCounts {
                        bind_groups: 3,
                        storage_buffers: 4,
                        ..Default::default()
                    },
                )
                .is_ok());
            let err = eval
                .check_limits(
                    env.device,
                    ShaderResourceCounts {
                        bind_groups: 3,
                        storage_buffers: 6,
                        ..Default::default()
                    },
                )
                .unwrap_err();
            assert!(err.contains("storage_buffers 9 > 8"), "{err}");
        });
    }

    /// The frame's choice has one owner.
    #[test]
    #[should_panic(expected = "one light tree")]
    fn a_frame_has_one_tree() {
        crate::test_env::with_env(|env| {
            let tree = LightTree {
                build: Arc::new(|_, _| Ok(())),
                batch: Arc::new(|_, _| Ok(())),
            };
            offer_tree(env, tree.clone());
            offer_tree(env, tree);
        });
    }
}
