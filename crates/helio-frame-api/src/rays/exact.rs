//! Streams and light batches whose consumer keeps what they find and compares
//! against it (the reference path tracer): a kind answering one shades every
//! hit with that hit's own material, never with a stand-in while a program
//! compiles or after it failed. Where it cannot, it says so for the stream
//! ([`super::stream::Answers::short`]), so the consumer adds nothing, and
//! reports why.
//!
//! Named by header resource (`Stream::header`, `LightBatch::header`), one set
//! a graph. A consumer declares ([`require`]) before it asks the kinds to
//! trace or sample; a kind asks ([`required`]) as it builds its passes.

use helio_feature_api::BuildEnv;

#[derive(Default)]
struct ExactRays(Vec<&'static str>);

/// Declares that the rays of the stream or batch with header `header` are
/// answered with exact surfaces only.
pub fn require(env: &mut BuildEnv<'_>, header: &'static str) {
    let all = &mut env.shared(ExactRays::default).0;
    if !all.contains(&header) {
        all.push(header);
    }
}

/// Whether `header`'s consumer declared [`require`] in the graph being built.
pub fn required(env: &mut BuildEnv<'_>, header: &str) -> bool {
    env.shared(ExactRays::default)
        .0
        .iter()
        .any(|h| *h == header)
}
