//! The contract between Helio and its rendering features.
//!
//! A [`Feature`] registers node types ([`NodeDescriptor`]) that build its
//! passes into a render graph, and declares the buffer contracts those passes
//! read. Node builds get a [`BuildEnv`]: frame facts plus typed settings the
//! graph's builder supplies. This crate depends on `helio-core` only, so a
//! feature (or an engine plugin carrying one) does not link the renderer.

mod feature;
mod registry;
mod settings;

pub use feature::{ContractUse, Feature, FeatureRegistrar, FeatureSet};
pub use registry::{
    missing, param_values, pass_kind, pass_node, ray_queries_supported, BuildEnv, BuildFn, CheckFn,
    ExtensionPoint, FinishFn, FrameDesc, GateFn, HardwareRayQueries, MarkerFn, NodeBuild,
    NodeDescriptor, NodeRegistry, ParamDesc, ParamType, Params, PlannedNodes, PrepareFn, Presenter,
    SceneColorFormat, DEFAULT_SCENE_FORMAT,
};
pub use settings::FeatureSettings;

pub use helio_core::graph::ports::ViewPolicy;
