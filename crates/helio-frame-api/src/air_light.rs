//! The light that reaches a point of the air from all sides: what a
//! participating medium (fog, smoke) scatters besides the lights it tests one
//! by one. The sky's, its ground's and what the scene bounces, as the mean
//! radiance over all directions, so a medium lights by it with
//! `albedo * extinction * air_light` whatever its phase function is (exactly
//! so where that light is even).
//!
//! One coarse volume over the view frustum ([`VOLUME`], [`SIZE`] cells: this
//! light is smooth, and every medium's fine steps read it with one filtered
//! fetch). Its X and Y are the unjittered screen; its Z is the media grid's
//! mapping (`crate::media`) out to [`FAR`] metres.
//!
//! - A medium asks while its graph builds ([`request`], naming the scene
//!   buffers it lives in) and samples the volume with [`SNIPPET`]'s
//!   `air_light_at`. The first request adds the passes; with no live row in
//!   any asking medium's buffers they do not run.
//! - The publisher ([`RegisterAirLight::air_light`]) fills the volume from
//!   the frame's sky, or its ambient light without one.
//! - What knows the light of the scene around a point better than the sky
//!   does (GI's probes) offers a source ([`RegisterAirLight::air_light_source`]):
//!   a volume of the same cells, `rgb` the mean radiance and `a` how much of
//!   the point it answers for. The publisher mixes the sky towards it by `a`.
//!   The first source that builds in a graph is the one used.
//!
//! No side names another, and any may be missing: without a publisher
//! [`request`] answers `None`; a reader declares [`VOLUME`] optional.

use std::sync::{Arc, Mutex};

use helio_core::graph::ports::{Contract, Extent, Layers, Texture, TextureType};
use helio_core::shader::ShaderSnippet;
use helio_feature_api::{BuildEnv, FeatureRegistrar, NodeBuild};

/// Marker opting a shader into [`SNIPPET`] (with the prelude and
/// `crate::media::MARKER`).
pub const MARKER: &str = "//!use frame_air_light";
/// `AIR_LIGHT_FAR`, `air_light_cell` and `air_light_at`
/// (`shaders/air_light.wgsl`).
pub const SNIPPET: ShaderSnippet = helio_core::wgsl_snippet!(MARKER, "shaders/air_light.wgsl");

/// Graph key of the volume ([`FORMAT`], [`SIZE`]): `rgb` the mean radiance.
pub const VOLUME: Contract<Texture> = {
    let mut ty = TextureType::internal(wgpu::TextureFormat::Rgba16Float)
        .extent(Extent::Absolute(SIZE[0], SIZE[1]));
    ty.dim = wgpu::TextureViewDimension::D3;
    ty.layers = Layers::Setting("air_light");
    Contract::texture("air_light", ty)
};
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Its cells, and every source's.
pub const SIZE: [u32; 3] = [48, 27, 32];
/// The view depth its last cell ends at, metres (`AIR_LIGHT_FAR`).
pub const FAR: f32 = 4096.0;

/// The scene buffers of every medium that asked, for the passes' membership
/// (a graph's media ask one after another, after the passes are built).
#[derive(Clone, Default)]
pub struct Readers(Arc<Mutex<Vec<&'static str>>>);

impl Readers {
    fn add(&self, rows: &[&'static str]) {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        for row in rows {
            if !all.contains(row) {
                all.push(row);
            }
        }
    }

    /// Whether any reader has a live row, and so this frame needs the volume.
    pub fn live(&self, scene: &mut helio_core::graph::SceneContent<'_>) -> bool {
        // Every buffer is asked: a reader answers only while it is asked.
        self.rows()
            .iter()
            .fold(false, |live, key| scene.holds_rows(key) | live)
    }

    /// The buffers asked for so far.
    pub fn rows(&self) -> Vec<&'static str> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// Adds the pass that fills [`VOLUME`], mixed towards the source's volume if
/// there is one.
pub type AirLightPublisher = Arc<
    dyn Fn(&mut NodeBuild<'_, '_>, &Readers, Option<Contract<Texture>>) -> Result<(), String>
        + Send
        + Sync,
>;

/// Adds a source's pass and names its volume, or `None` where it builds none
/// in this graph.
pub type AirLightSource = Arc<
    dyn Fn(&mut NodeBuild<'_, '_>, &Readers) -> Result<Option<Contract<Texture>>, String>
        + Send
        + Sync,
>;

#[derive(Default)]
struct State {
    publisher: Option<AirLightPublisher>,
    sources: Vec<AirLightSource>,
    readers: Readers,
    askers: helio_core::SharedGate,
    built: bool,
}

/// What a feature takes part in the air's light through.
pub trait RegisterAirLight {
    /// Registers who fills [`VOLUME`], for every graph built with this
    /// feature.
    fn air_light(&mut self, publisher: AirLightPublisher);
    /// Registers a source.
    fn air_light_source(&mut self, source: AirLightSource);
}

impl RegisterAirLight for FeatureRegistrar<'_> {
    fn air_light(&mut self, publisher: AirLightPublisher) {
        self.prepare(Arc::new(move |env| offer(env, publisher.clone())));
    }

    fn air_light_source(&mut self, source: AirLightSource) {
        self.prepare(Arc::new(move |env| offer_source(env, source.clone())));
    }
}

/// Offers `publisher` to the graph being built ([`RegisterAirLight`] does it
/// for a feature; a test or a host without features calls it directly).
///
/// # Panics
///
/// When a graph is offered two publishers: the volume has one owner.
pub fn offer(env: &mut BuildEnv<'_>, publisher: AirLightPublisher) {
    let state = env.shared(State::default);
    assert!(
        state.publisher.is_none(),
        "the air's light has one publisher"
    );
    state.publisher = Some(publisher);
}

/// Offers `source` to the graph being built (see [`offer`]).
pub fn offer_source(env: &mut BuildEnv<'_>, source: AirLightSource) {
    env.shared(State::default).sources.push(source);
}

/// Asks for the air's light at this point of the graph being built, for a
/// medium that lives in the scene buffers `rows`; call it before adding the
/// pass that reads it. Returns the volume's key ([`VOLUME`]), or `None` when
/// nobody publishes it.
pub fn request(
    build: &mut NodeBuild<'_, '_>,
    rows: &[&'static str],
) -> Result<Option<Contract<Texture>>, String> {
    build.hidden(|build| add_request(build, rows))
}

/// [`request`]'s passes: the requesting node's pins are not theirs.
fn add_request(
    build: &mut NodeBuild<'_, '_>,
    rows: &[&'static str],
) -> Result<Option<Contract<Texture>>, String> {
    let state = build.env.shared(State::default);
    let Some(publisher) = state.publisher.clone() else {
        return Ok(None);
    };
    state.readers.add(rows);
    let askers = state.askers.clone();
    askers.ask(build.graph);
    if std::mem::replace(&mut state.built, true) {
        return Ok(Some(VOLUME));
    }
    let (sources, readers) = (state.sources.clone(), state.readers.clone());
    build.for_askers(&askers, |build| {
        let mut volume = None;
        for source in &sources {
            if volume.is_none() {
                volume = source(build, &readers)
                    .map_err(|e| format!("a source of the air's light: {e}"))?;
            }
        }
        publisher(build, &readers, volume).map_err(|e| format!("the air's light: {e}"))
    })?;
    Ok(Some(VOLUME))
}

/// A volume of [`SIZE`] for a publisher or a source to write.
pub fn volume(device: &wgpu::Device, label: &str) -> wgpu::TextureView {
    create(device, label, SIZE, wgpu::TextureUsages::STORAGE_BINDING)
}

fn create(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 3],
    usage: wgpu::TextureUsages,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: size[2],
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: FORMAT,
            usage: usage | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_and_the_contract_agree_on_the_reach() {
        let source = include_str!("shaders/air_light.wgsl");
        assert!(source.contains(&format!("const AIR_LIGHT_FAR: f32 = {FAR:.1};")));
    }

    #[test]
    fn readers_are_counted_once() {
        let readers = Readers::default();
        readers.add(&["fog", "smoke"]);
        readers.clone().add(&["smoke"]);
        assert_eq!(readers.rows(), ["fog", "smoke"]);
    }
}
