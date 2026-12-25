//! Render graphs as data.
//!
//! A [`GraphAsset`] is nodes, the execution wires that order them and, per
//! port, the column (a buffer identified by name and type) it is bound to.
//! Each node is a [`NodeDescriptor`] from a [`NodeRegistry`] that adds passes
//! to a Helio `RenderGraph`; its pins are the ports those passes declare.
//! [`GraphAssetPipeline`] compiles an asset on demand and implements
//! [`helio::IntoGraph`], so a renderer can be built from one like from any
//! other pipeline.
//!
//! This crate knows no pass. Registries are filled by the crates that own the
//! passes (`helio-presets` registers Helio's), plus the core resource
//! nodes in [`core_nodes`].

mod asset;
mod compile;
pub mod core_nodes;
mod editor_only;
pub mod layout;
mod migrate;
pub mod resources;
pub mod sections;
pub mod v2;
mod validate;
mod wiring;

pub use asset::{
    Connection, GraphAsset, GraphComment, GraphSection, GraphZipTie, GraphZipTieEdge, NodeInstance,
    Params, PinRef, SectionPort, EXTENSION, FORMAT_VERSION, SECTION_ENTRY, SECTION_EXIT,
    SECTION_PREFIX,
};
pub use compile::build_env;
pub use compile::{compile, compile_view, GraphAssetPipeline, MakeAsset};
pub use editor_only::without_editor_only;
pub use layout::{auto_layout, LANE_PREFIX};
pub use migrate::migrate_v1;
pub use validate::{validate, Diagnostic, Plan, Severity, Validation};
pub use wiring::{wire, wiring, write_records, Wiring};
// A graph document is made of node types: they are part of this crate's API.
pub use helio_feature_api::{
    BuildEnv, BuildFn, CheckFn, ExtensionPoint, FinishFn, FrameDesc, MarkerFn, NodeBuild,
    NodeDescriptor, NodeRegistry, ParamDesc, ParamType, PrepareFn, SceneColorFormat,
};

/// A registry holding the core nodes ([`core_nodes`]): the frame's start and
/// end and the resource nodes. Features add theirs to it.
pub fn core_registry() -> NodeRegistry {
    let mut registry = NodeRegistry::new();
    core_nodes::register(&mut registry);
    registry
}
