//! Typed pass bindings (`docs/architecture/typed-bindings.md`): column and
//! port types ([`ty`]), the pass `declare` API ([`io`]) and the binding table
//! with its checks ([`bind`]). Pure data: no device, no pass, no kind.

mod bind;
mod io;
mod ty;

#[cfg(test)]
mod tests;

pub use bind::{
    accesses, apply_bypass, bind_defaults, can_do_without, check, needs_clear, retained, run_set,
    split_names, view_bindings, BindError, BindErrorKind, Binding, Bindings, Column, ColumnId,
    Node, RunSet, Source, StandIn, StandInReport, ViewGraph, ViewPolicy,
};
pub use io::{
    Blank, BoxedValue, Buffer, Contract, Direction, Io, Opt, ParamDecl, ParamValue, Port, PortDecl,
    Ports, Texture, Value,
};
pub use ty::{
    Access, ColumnType, Extent, Format, Layers, Layout, Mismatch, PortType, Tag, TextureType,
};
