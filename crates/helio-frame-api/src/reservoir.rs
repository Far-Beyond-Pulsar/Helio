//! The frame's resampling: one owner of how reservoirs of samples are
//! combined across frames and neighbours (`docs/architecture/rendering.md`,
//! section 8, part 5). A consumer (the lights' direct pass, GI's gather)
//! owns what its sample is and its target function; [`SNIPPET`] owns the
//! combine (generalised RIS streamed into a `ReservoirCombine`), pairwise
//! MIS weights with the domains' worth as confidence, the samples' worth M
//! and its cap, and how a reservoir keeps its receiver (at the frame's
//! precision, from the eye). The WGSL's header is the contract.

use helio_core::shader::ShaderSnippet;

/// Marker opting a shader into [`SNIPPET`] (with
/// `rays::stream::MARKER`, whose unit packing it reads).
pub const MARKER: &str = "//!use frame_reservoir";
/// `shaders/frame_reservoir.wgsl`: `reservoir_combine`, `reservoir_add`,
/// `reservoir_weight`, `reservoir_m`, `reservoir_pair_share`,
/// `reservoir_pairwise`, `reservoir_m_bits`, `reservoir_m_of`,
/// `reservoir_from_eye`, `reservoir_normal_word`, `reservoir_normal`.
pub const SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(MARKER, "shaders/frame_reservoir.wgsl");

/// The units of a reservoir's M: 16ths of a sample (WGSL
/// `RESERVOIR_M_UNITS`), 16 bits, so a cap is at most 4095.
pub const M_UNITS: f32 = 16.0;

#[cfg(test)]
mod tests {
    #[test]
    fn the_m_units_are_the_snippet_s() {
        let text = include_str!("shaders/frame_reservoir.wgsl");
        assert!(text.contains(&format!(
            "const RESERVOIR_M_UNITS: f32 = {:.1};",
            super::M_UNITS
        )));
    }
}
