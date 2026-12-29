//! The wind near the ground, one for everything that is blown: grass, leaves,
//! smoke, dust, cables, what lies loose. A gust is a place in it, tens of
//! metres wide, that travels: it bends one plant after another as it passes,
//! and takes the smoke there along in the same moment.
//!
//! - What owns a level's wind says what it is in [`LEVEL`], one [`WindRow`],
//!   and needs to say it again only when it changes, or now and then so that
//!   the picture keeps to the game's own reckoning.
//! - The publisher ([`RegisterWind::wind`]) makes [`FRAME`] of it each frame:
//!   where the gusts are now, how far they went since the frame before, and
//!   how far the wind has taken the air in all. What drifts moves by that way
//!   and never by the wind times a clock, which would throw it about each time
//!   the wind changes.
//! - A reader asks while its graph builds ([`request`]), declares [`FRAME`]
//!   optional and calls `wind_at` or `wind_air` of [`SNIPPET`] with a place.
//!   Without a wind it reads zeros: still air.
//!
//! The field is arithmetic, not a texture, so any stage of any shader can
//! read it with the one buffer, it repeats nowhere, and a game reckons the
//! same air on the CPU. It is as fine a million kilometres from the world's
//! origin as at it: whole cells are integers.
//!
//! No side names another, and any may be missing.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Buffer, Contract, Layout};
use helio_core::shader::ShaderSnippet;
use helio_core::BufferContract;
use helio_feature_api::{BuildEnv, FeatureRegistrar, NodeBuild};

/// Marker opting a shader into [`SNIPPET`].
pub const MARKER: &str = "//!use frame_wind";
/// `FrameWind`, `wind_at` and `wind_air` (`shaders/wind.wgsl`).
pub const SNIPPET: ShaderSnippet = helio_core::wgsl_snippet!(MARKER, "shaders/wind.wgsl");
/// Marker opting a shader into [`RESOLVE_SNIPPET`].
pub const RESOLVE_MARKER: &str = "//!use frame_wind_resolve";
/// `WindRow`, [`WindFrame`] and `wind_frame`, which makes a `FrameWind` of
/// them, for what writes one (`shaders/wind_resolve.wgsl`). Needs [`SNIPPET`].
pub const RESOLVE_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!(RESOLVE_MARKER, "shaders/wind_resolve.wgsl");

/// What the owner of a level's wind says of it: its first row.
pub const LEVEL: BufferContract<WindRow> = BufferContract::new("level_wind");
/// The frame's wind: one `FrameWind`, a uniform or a storage buffer.
pub const FRAME: Contract<Buffer> = Contract::buffer(
    "frame_wind",
    Layout {
        id: "helio.frame_wind",
        stride: FRAME_BYTES,
    },
);
/// Bytes of a `FrameWind`.
pub const FRAME_BYTES: u64 = 128;
/// Where a `FrameWind` has how far the wind has taken the air (m, a `vec3f`),
/// for a pass that copies it to its own uniforms. The wind (m/s) is at 0.
pub const BLOWN_AT: u64 = 112;

/// What is said of a wind.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WindRow {
    /// The wind between the gusts, m/s in the world's axes.
    pub velocity: [f32; 3],
    /// What the strongest gust adds, as a share of it.
    pub gusts: f32,
    /// Where the gusts go, m/s.
    pub travel: [f32; 3],
    /// Metres between two of them, in whole metres; 0: there are none.
    pub size: f32,
    /// How far they had gone when this was said, m.
    pub carried: [f32; 3],
    /// Which word this is: a new one puts the gusts where it says, and the
    /// frame's clock carries them on from there. 0: nobody reckons where they
    /// are, and they go by the frame's clock alone.
    pub epoch: u32,
    /// How far the wind had taken the air when this was said, m.
    pub blown: [f32; 3],
    pub _pad: f32,
}

/// What a frame's wind is made for, for what writes one.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WindFrame {
    origin: [i32; 3],
    time: f32,
    origin_part: [f32; 3],
    passed: f32,
}

impl WindFrame {
    /// The frame whose origin is `origin`, at `time`, `passed` seconds after
    /// the one before.
    pub fn new(origin: glam::DVec3, time: f32, passed: f32) -> Self {
        let whole = origin.floor();
        // Past two million kilometres the metres wrap: the gusts are others
        // there, not coarser.
        let wrapped = |metres: f64| metres as i64 as i32;
        Self {
            origin: [wrapped(whole.x), wrapped(whole.y), wrapped(whole.z)],
            time,
            origin_part: (origin - whole).as_vec3().to_array(),
            passed: passed.max(0.0),
        }
    }
}

/// Adds the pass that writes [`FRAME`].
pub type WindPublisher = Arc<dyn Fn(&mut NodeBuild<'_, '_>) -> Result<(), String> + Send + Sync>;

#[derive(Default)]
struct State {
    publisher: Option<WindPublisher>,
    askers: helio_core::SharedGate,
    built: bool,
}

/// What a feature offers the frame's wind through.
pub trait RegisterWind {
    /// Registers who writes [`FRAME`], for every graph built with this
    /// feature.
    fn wind(&mut self, publisher: WindPublisher);
}

impl RegisterWind for FeatureRegistrar<'_> {
    fn wind(&mut self, publisher: WindPublisher) {
        self.prepare(Arc::new(move |env| offer(env, publisher.clone())));
    }
}

/// Offers `publisher` to the graph being built ([`RegisterWind`] does it for a
/// feature; a test or a host without features calls it directly).
///
/// # Panics
///
/// When a graph is offered two publishers: the frame has one wind.
pub fn offer(env: &mut BuildEnv<'_>, publisher: WindPublisher) {
    let state = env.shared(State::default);
    assert!(
        state.publisher.is_none(),
        "the frame's wind has one publisher"
    );
    state.publisher = Some(publisher);
}

/// Asks for the wind at this point of the graph being built; call it before
/// adding the pass that reads it. Returns whether anybody publishes it.
pub fn request(build: &mut NodeBuild<'_, '_>) -> Result<bool, String> {
    build.hidden(|build| {
        let state = build.env.shared(State::default);
        let Some(publisher) = state.publisher.clone() else {
            return Ok(false);
        };
        let askers = state.askers.clone();
        askers.ask(build.graph);
        if !std::mem::replace(&mut state.built, true) {
            build
                .for_askers(&askers, |build| publisher(build))
                .map_err(|e| format!("the frame's wind: {e}"))?;
        }
        Ok(true)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_have_the_shaders_layout() {
        assert_eq!(std::mem::size_of::<WindRow>(), 64);
        assert_eq!(std::mem::offset_of!(WindRow, travel), 16);
        assert_eq!(std::mem::offset_of!(WindRow, carried), 32);
        assert_eq!(std::mem::offset_of!(WindRow, blown), 48);
        assert_eq!(std::mem::size_of::<WindFrame>(), 32);
        assert_eq!(std::mem::offset_of!(WindFrame, origin_part), 16);
    }

    #[test]
    fn a_place_keeps_its_part_of_a_metre_far_out() {
        let frame = WindFrame::new(glam::DVec3::new(-6.4e6 - 0.25, 0.5, 3.0e12), 0.0, 0.0);
        assert_eq!(frame.origin[0], -6_400_001);
        assert_eq!(frame.origin_part[..2], [0.75, 0.5]);
    }
}
