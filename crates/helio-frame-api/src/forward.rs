//! What every drawer of [`crate::Phase::Forward`] writes: the scene colour,
//! lit, and the motion of what it drew, over the frame's depth.
//!
//! The counterpart of [`crate::gbuffer`] for a pipeline without a G-buffer.
//! There a drawer writes its surface to eight targets and a lighting model
//! lights them later; here it lights the surface itself (the lights' own
//! contract, in their api crate) and writes 16 bytes a pixel. The motion is
//! the G-buffer's own column in the G-buffer's own encoding
//! ([`crate::gbuffer::MOTION_SNIPPET`]), so the temporal upscaler and motion
//! blur read either pipeline alike.

use helio_core::graph::ports::{Contract, Io, Port, Texture};

use crate::color::SCENE_COLOR;
use crate::gbuffer::{VELOCITY, VELOCITY_FORMAT};

/// Every target a drawer of [`crate::Phase::Forward`] binds, in fragment
/// location order.
pub const TARGETS: [Contract<Texture>; 2] = [SCENE_COLOR, VELOCITY];

/// A drawer's ports: every target, drawn over. The background cleared the
/// colour; the first drawer of a frame clears the motion.
#[derive(Clone, Copy, Debug)]
pub struct ForwardTargets {
    pub color: Port<Texture>,
    pub velocity: Port<Texture>,
}

impl ForwardTargets {
    pub fn declare(io: &mut Io) -> Self {
        Self {
            color: io.draw("color", SCENE_COLOR),
            velocity: io.draw(VELOCITY.name, VELOCITY),
        }
    }

    /// In [`TARGETS`]' order.
    pub fn ports(&self) -> [Port<Texture>; 2] {
        [self.color, self.velocity]
    }
}

/// A drawer's pipeline colour targets for [`TARGETS`] in a graph whose scene
/// colour is `scene_color` (`BuildEnv::scene_format`): no blending, all
/// channels written.
pub fn color_targets(scene_color: wgpu::TextureFormat) -> [Option<wgpu::ColorTargetState>; 2] {
    [scene_color, VELOCITY_FORMAT].map(|format| {
        Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })
    })
}

/// Marker opting a shader into [`OUTPUT_SNIPPET`].
pub const OUTPUT_MARKER: &str = "//!use forward_output";
/// `ForwardOutput` (the fragment outputs for [`TARGETS`]) and
/// `forward_output(radiance, motion)`, which fills it: every forward drawer's
/// fragment returns one, so the layout has one owner.
pub const OUTPUT_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(OUTPUT_MARKER, "shaders/forward_output.wgsl");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drawer_writes_what_its_phase_attaches() {
        let attached: Vec<_> = crate::Phase::Forward
            .attachments()
            .iter()
            .map(|a| (a.name, a.ty))
            .collect();
        for target in TARGETS {
            assert!(attached.contains(&(target.name, target.ty)));
        }
        let depth = crate::gbuffer::DEPTH;
        assert!(attached.contains(&(depth.name, depth.ty)));
        assert_eq!(attached.len(), TARGETS.len() + 1);
        assert_eq!(
            color_targets(wgpu::TextureFormat::Rgba16Float).len(),
            TARGETS.len()
        );
    }
}
