//! What lies open to the sky round the eye, one for everything that comes
//! from above: rain and snow, the haze that they make, what gets wet or white.
//!
//! The publisher ([`RegisterShelter::shelter`]) keeps a square of columns,
//! [`REACH`] metres wide with the eye in the middle, and of each how high the
//! first thing is that something falling straight down meets. It asks the
//! scene's rays ([`crate::rays::stream`]), so a roof, a tree, a bridge and the
//! ceiling of a cave all count, whatever kind they are.
//!
//! - A reader asks while its graph builds ([`request`], or [`request_while`] when
//!   it needs the map in some frames only), declares [`FRAME`]
//!   and [`MAP`] optional and calls `shelter_over` or `shelter_open` of
//!   [`SNIPPET`] with a place. Outside of the map, and where nobody makes one,
//!   all is open. While the first one of a place is being made, all of it is
//!   sheltered: rain begins a moment late, and never in a house.
//! - [`UP`] says which way is up at the eye, for a level that is not flat.
//!
//! The rays are the same few in every frame ([`PARTS`] frames make a map), so
//! it costs the same however much there is in the scene, and it follows what
//! moves that much later.
//!
//! A second map, [`Level::Far`], is eight times as wide and as coarse, for what
//! one still sees out there: the floor of a hall across the road is dry. Who
//! wants both asks for both, and `shelter_open_far` reads the near one where it
//! reaches.
//!
//! No side names another, and any may be missing.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Vec3};
use helio_core::graph::ports::{Buffer, Contract, Extent, Layout, Texture, TextureType};
use helio_core::shader::ShaderSnippet;
use helio_core::PayloadContract;
use helio_feature_api::{BuildEnv, FeatureRegistrar, NodeBuild};

/// Marker opting a shader into [`SNIPPET`].
pub const MARKER: &str = "//!use frame_shelter";
/// `FrameShelter`, `shelter_over` and `shelter_open` (`shaders/shelter.wgsl`).
pub const SNIPPET: ShaderSnippet = helio_core::wgsl_snippet!(MARKER, "shaders/shelter.wgsl");

/// Columns along each side of the map (`SHELTER_SIDE`).
pub const SIDE: u32 = 256;
/// Metres from one column to the next.
pub const STEP: f64 = 0.25;
/// Metres along each side of the map.
pub const REACH: f64 = SIDE as f64 * STEP;
/// Frames in which each column is asked once.
pub const PARTS: u32 = 16;

/// Which of the two maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// [`FRAME`] and [`MAP`], [`REACH`] metres wide.
    Near,
    /// [`FAR_FRAME`] and [`FAR_MAP`], [`FAR_REACH`] metres wide.
    Far,
}

/// Metres from one column of the far map to the next, and along its sides.
pub const FAR_STEP: f64 = 2.0;
pub const FAR_REACH: f64 = SIDE as f64 * FAR_STEP;

/// Which way is up at the eye, a unit vector in the world's axes. +Y where no
/// host says so.
pub const UP: PayloadContract<DVec3> = PayloadContract::new("helio.shelter.up");

/// Where the map is: one [`ShelterFrame`], a uniform buffer.
pub const FRAME: Contract<Buffer> = Contract::buffer(
    "frame_shelter",
    Layout {
        id: "helio.frame_shelter",
        stride: size_of::<ShelterFrame>() as u64,
    },
);
/// How high the first thing is in each column, in metres over the map's
/// middle; [`NOTHING`] where there is none.
pub const MAP: Contract<Texture> = Contract::texture(
    "frame_shelter_map",
    TextureType::internal(FORMAT).extent(Extent::Absolute(SIDE, SIDE)),
);
/// [`FRAME`] and [`MAP`] of the far map.
pub const FAR_FRAME: Contract<Buffer> = Contract::buffer(
    "frame_shelter_far",
    Layout {
        id: "helio.frame_shelter",
        stride: size_of::<ShelterFrame>() as u64,
    },
);
pub const FAR_MAP: Contract<Texture> = Contract::texture(
    "frame_shelter_far_map",
    TextureType::internal(FORMAT).extent(Extent::Absolute(SIDE, SIDE)),
);
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// The height of a column that nothing is in.
pub const NOTHING: f32 = -1.0e6;

/// `FrameShelter` (`shaders/shelter.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ShelterFrame {
    /// From the frame's space to the map's columns: the dot product with a
    /// place, and w added, is the column along each side.
    pub ways: [[f32; 4]; 2],
    /// The same for the height over the map's middle.
    pub up: [f32; 4],
    /// 1 where there is a map.
    pub known: f32,
    /// 1 where there is none yet and one is being made.
    pub waits: f32,
    pub _pad: [f32; 2],
}

/// Where a map is in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    /// The middle of the map, at the eye's height.
    pub middle: DVec3,
    /// The unit vectors along its sides, and up.
    pub ways: [DVec3; 2],
    pub up: DVec3,
    /// Metres from one column to the next.
    pub step: f64,
}

impl Place {
    /// The map of `level` round `eye`. Its columns are where those of any other
    /// one with the same `up` are, so an edge stays where it is as the eye moves.
    pub fn round(eye: DVec3, up: DVec3, level: Level) -> Self {
        let step = level.step();
        let up = up.try_normalize().unwrap_or(DVec3::Y);
        let across = if up.x.abs() < 0.8 { DVec3::X } else { DVec3::Z };
        let first = (across - up * across.dot(up)).normalize();
        let ways = [first, up.cross(first)];
        let onto_a_column =
            |way: DVec3| way * ((eye.dot(way) / step).round() * step - eye.dot(way));
        Self {
            middle: eye + onto_a_column(ways[0]) + onto_a_column(ways[1]),
            ways,
            up,
            step,
        }
    }

    /// What the shaders read of it in a frame at `origin`.
    pub fn frame(&self, origin: DVec3) -> ShelterFrame {
        let from = origin - self.middle;
        let row = |way: DVec3, scale: f64, add: f64| {
            let at = (from.dot(way) * scale + add) as f32;
            (way * scale).as_vec3().extend(at).to_array()
        };
        let half = f64::from(SIDE) * 0.5;
        ShelterFrame {
            ways: self.ways.map(|way| row(way, 1.0 / self.step, half)),
            up: row(self.up, 1.0, 0.0),
            known: 1.0,
            waits: 0.0,
            _pad: [0.0; 2],
        }
    }

    /// The same while the map is being made.
    pub fn frame_to_come(&self, origin: DVec3) -> ShelterFrame {
        ShelterFrame {
            known: 0.0,
            waits: 1.0,
            ..self.frame(origin)
        }
    }

    /// The first column's middle in a frame at `origin`, and the way from a
    /// column to the next along each side.
    pub fn columns(&self, origin: DVec3) -> (Vec3, [Vec3; 2]) {
        let first = 0.5 - f64::from(SIDE) * 0.5;
        let ways = self.ways.map(|way| way * self.step);
        let begin = self.middle + (ways[0] + ways[1]) * first - origin;
        (begin.as_vec3(), ways.map(|way| way.as_vec3()))
    }
}

/// Adds the passes that make the map of a level and its frame. Says whether
/// anything answers its rays: without, it adds none.
pub type ShelterPublisher =
    Arc<dyn Fn(&mut NodeBuild<'_, '_>, Level) -> Result<bool, String> + Send + Sync>;

#[derive(Default)]
struct State {
    publisher: Option<ShelterPublisher>,
    levels: [Asked; 2],
}

#[derive(Default)]
struct Asked {
    askers: helio_core::SharedGate,
    /// Whether the passes are there, once they were asked for.
    built: Option<bool>,
}

/// What a feature offers the frame's shelter through.
pub trait RegisterShelter {
    /// Registers who makes the maps, for every graph built with this feature.
    fn shelter(&mut self, publisher: ShelterPublisher);
}

impl RegisterShelter for FeatureRegistrar<'_> {
    fn shelter(&mut self, publisher: ShelterPublisher) {
        self.prepare(Arc::new(move |env| offer(env, publisher.clone())));
    }
}

/// Offers `publisher` to the graph being built ([`RegisterShelter`] does it
/// for a feature; a test or a host without features calls it directly).
///
/// # Panics
///
/// When a graph is offered two publishers: the frame has one map.
pub fn offer(env: &mut BuildEnv<'_>, publisher: ShelterPublisher) {
    let state = env.shared(State::default);
    assert!(
        state.publisher.is_none(),
        "the frame's shelter has one publisher"
    );
    state.publisher = Some(publisher);
}

impl Level {
    /// Metres from one column to the next.
    pub const fn step(self) -> f64 {
        match self {
            Self::Near => STEP,
            Self::Far => FAR_STEP,
        }
    }

    /// Metres along each side.
    pub const fn reach(self) -> f64 {
        SIDE as f64 * self.step()
    }

    pub const fn frame(self) -> Contract<Buffer> {
        match self {
            Self::Near => FRAME,
            Self::Far => FAR_FRAME,
        }
    }

    pub const fn map(self) -> Contract<Texture> {
        match self {
            Self::Near => MAP,
            Self::Far => FAR_MAP,
        }
    }

    /// Asks for the map at this point of the graph being built; call it before
    /// adding the pass that reads it. Returns whether there will be one.
    pub fn request(self, build: &mut NodeBuild<'_, '_>) -> Result<bool, String> {
        build.hidden(|build| {
            let state = build.env.shared(State::default);
            let Some(publisher) = state.publisher.clone() else {
                return Ok(false);
            };
            let asked = &state.levels[self as usize];
            let (askers, built) = (asked.askers.clone(), asked.built);
            askers.ask(build.graph);
            if let Some(built) = built {
                return Ok(built);
            }
            let built = build
                .for_askers(&askers, |build| publisher(build, self))
                .map_err(|e| format!("the frame's shelter: {e}"))?;
            build.env.shared(State::default).levels[self as usize].built = Some(built);
            Ok(built)
        })
    }

    /// [`Self::request`], for a reader that needs the map only in some frames:
    /// those in which it set `asks`. In the others nothing is asked for it.
    ///
    /// A reader that sets it as it joins a frame can be too late for that one:
    /// where this said that there will be a map and its frame is not written, the
    /// next frame has it.
    pub fn request_while(
        self,
        build: &mut NodeBuild<'_, '_>,
        asks: Arc<AtomicBool>,
    ) -> Result<bool, String> {
        let outer = build.graph.member_gate();
        let within = outer.clone();
        build.graph.set_member_gate(Some(Arc::new(move || {
            asks.load(Ordering::Relaxed) && within.as_ref().is_none_or(|open| open())
        })));
        let asked = self.request(build);
        build.graph.set_member_gate(outer);
        asked
    }
}

/// [`Level::request`] of the near map.
pub fn request(build: &mut NodeBuild<'_, '_>) -> Result<bool, String> {
    Level::Near.request(build)
}

/// [`Level::request_while`] of the near map.
pub fn request_while(build: &mut NodeBuild<'_, '_>, asks: Arc<AtomicBool>) -> Result<bool, String> {
    Level::Near.request_while(build, asks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_have_the_shaders_layout() {
        assert_eq!(std::mem::size_of::<ShelterFrame>(), 64);
        assert_eq!(std::mem::offset_of!(ShelterFrame, up), 32);
        assert_eq!(std::mem::offset_of!(ShelterFrame, known), 48);
    }

    fn column(frame: &ShelterFrame, p: Vec3) -> [f32; 3] {
        [frame.ways[0], frame.ways[1], frame.up].map(|row| glam::Vec4::from(row).dot(p.extend(1.0)))
    }

    /// On a planet's far side as on flat ground: a column's middle is the
    /// column, and heights are along up.
    #[test]
    fn a_column_is_where_its_ray_comes_down() {
        for (eye, up) in [
            (DVec3::new(3.1, 1.7, -2.4), DVec3::Y),
            (DVec3::new(-6.4e6, 2.5, 0.3), DVec3::NEG_X),
            (DVec3::splat(3.7e6), DVec3::ONE),
        ] {
            let origin = eye + DVec3::new(40.0, -7.0, 12.0);
            let places = [Level::Near, Level::Far].map(|level| Place::round(eye, up, level));
            for place in places {
                let (first, ways) = place.columns(origin);
                let frame = place.frame(origin);
                let up = place.up.as_vec3();
                for (i, j, height) in [(0, 0, 0.0), (200, 3, 12.0), (255, 255, -40.0)] {
                    let p = first + ways[0] * i as f32 + ways[1] * j as f32 + up * height;
                    let [x, y, h] = column(&frame, p);
                    assert!((x - i as f32 - 0.5).abs() < 0.01, "{x} {i}");
                    assert!((y - j as f32 - 0.5).abs() < 0.01, "{y} {j}");
                    assert!((h - height).abs() < 0.01, "{h} {height}");
                }
                // The eye is in the middle.
                let [x, y, h] = column(&frame, (eye - origin).as_vec3());
                let half = SIDE as f32 * 0.5;
                assert!((x - half).abs() < 0.6 && (y - half).abs() < 0.6 && h.abs() < 0.01);
            }
        }
    }

    #[test]
    fn an_edge_stays_where_it_is_as_the_eye_moves() {
        let p = Vec3::new(4.06, 2.0, -3.3);
        let cell = |eye: DVec3| {
            let frame = Place::round(eye, DVec3::Y, Level::Near).frame(DVec3::ZERO);
            let [x, y, _] = column(&frame, p);
            [x.fract(), y.fract()]
        };
        let at = cell(DVec3::ZERO);
        for i in 0..40 {
            let moved = cell(DVec3::new(f64::from(i) * 0.137, 1.0, f64::from(i) * -0.071));
            assert!(moved.iter().zip(&at).all(|(a, b)| (a - b).abs() < 1.0e-3));
        }
    }
}
