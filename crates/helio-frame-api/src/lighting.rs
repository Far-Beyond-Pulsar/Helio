//! What a lighting model reads that is not the G-buffer: generic contracts,
//! never named after the kind that publishes them, each read optionally so
//! the graph binds a blank when nothing publishes it.
//!
//! | Contract | Form | Published today by | Stand-in |
//! |---|---|---|---|
//! | [`INDIRECT_DIFFUSE`] | buffer, 2 words a pixel | GI (its pixels' gather, or its probes' resolve), then a bake's lightmaps | sky/ambient only |
//! | [`indirect_occlusion`] | metres, offered at build | GI (its pixels' rays' start off a surface; its probes: twice their spacing) | none: a kind keeps its own reach |
//! | [`indirect_occlusion::TEXTURE`] | rgba8 texture, internal res: visibility and bent normal | the ambient occlusion pass (`helio-pass-gtao`) | unoccluded |
//! | [`indirect_occlusion::FAR`] | rgba16f texture, internal res: far visibility and the light its occluders return | a canopy's sky occlusion (the meshes' rays) | unoccluded, nothing returned |
//! | [`INDIRECT_SPECULAR_LAYERS`] | rgba16f textures, straight alpha, any resolution | SSR (half res), planar reflections | no layer |
//! | [`ENVIRONMENT_PROBES`] + [`ENVIRONMENT_CUBES`] | probe rows + cube array | reflection captures, bake | sky cube only |
//! | [`SUN_VISIBILITY`] / [`DIRECTIONAL_VISIBILITY`] | rgba16f (`SUN_VISIBILITY` 2D, [`DIRECTIONAL_VISIBILITY`] 2D array + [`DIRECTIONAL_VISIBILITY_LIGHTS`]), full res | clouds / direct infinite lights | fully visible |
//! | [`sun_transmittance`] | world-space maps along the sun + frame | clouds, smoke | fully lit |
//! | [`TRANSMISSION`] | rgba16f, internal res | water caustics | nothing added |
//! | [`sky`] | sky frame (medium, suns), sky irradiance table, sky radiance table | the sky | no sky |
//! | [`VIEW_REMAPS`] | `mat4` per remap chain + G-buffer tag | what draws through remaps (the portals' chains) | no remap |
//!
//! A lighting model binds every contract it uses, the stand-in where it is
//! absent; a publisher writes it at [`crate::Slot::LightingInputs`] (or
//! before the G-buffer when it needs no G-buffer). Neither side knows the
//! other. The lights themselves (their list, shadows, the directional
//! light) are not frame contracts: they are the lights' own, and what reads
//! them reads the lights' api.
//!
//! The model is a plugin's too: it registers a [`LightingModel`] (an id, its
//! passes at its point, what it reads), a preset chooses one by id, and the
//! spine's unlit stand-in ([`model::UNLIT`]) is the model used when the
//! chosen id is not registered.

use helio_core::graph::ports::{
    Buffer, Contract, Extent, Layers, Layout, Texture, TextureType, Value,
};
use helio_feature_api::{BuildEnv, ExtensionPoint, FeatureRegistrar, NodeRegistry};

const fn internal(name: &'static str, format: wgpu::TextureFormat) -> Contract<Texture> {
    Contract::texture(name, TextureType::internal(format))
}

const fn words(name: &'static str, id: &'static str, stride: u64) -> Contract<Buffer> {
    Contract::buffer(name, Layout { id, stride })
}

/// The ids of the lighting models Helio's own presets choose, and of the
/// stand-in that replaces a chosen model nobody registered.
pub mod model {
    /// The spine's stand-in: the G-buffer drawn unlit (registered by the
    /// spine; used when the chosen model is absent).
    pub const UNLIT: &str = "unlit";
    /// A full-screen pass over the G-buffer.
    pub const DEFERRED: &str = "deferred";
    /// The forward phase's drawers light what they draw; nothing resolves a
    /// G-buffer.
    pub const FORWARD: &str = "forward";
}

/// How a lighting model turns geometry into lit colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shading {
    /// The G-buffer phase draws surfaces and the model's nodes at its point
    /// resolve it.
    GBuffer,
    /// The forward phase's drawers light what they draw; nothing resolves a
    /// G-buffer.
    Forward,
}

/// The anti-aliasing a pipeline ends its scene-linear chain with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Antialiasing {
    /// TSR when the renderer's config asks for it, FXAA otherwise.
    TemporalOrFxaa,
    /// TSR when the renderer's config asks for it, none otherwise.
    TemporalOrNone,
    /// FXAA, never TSR.
    Fxaa,
}

/// A pipeline a lighting model brings next to Helio's shipped ones: the
/// model it chooses, an anti-aliasing and the entry a host lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ModelPipeline {
    /// The pipeline's id in a host's registry.
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    /// The lighting model it chooses.
    pub model: &'static str,
    pub aa: Antialiasing,
}

/// A lighting model, as the plugin that brings it registers it
/// ([`RegisterLightingModel::lighting_model`]): its id, where its passes join
/// the graph, and what it reads of the frame. A preset names the id.
#[derive(Clone, Debug)]
pub struct LightingModel {
    /// The id a preset chooses it by.
    pub id: &'static str,
    /// How it shades.
    pub shading: Shading,
    /// Where its passes are placed (the nodes the registrar placed there with
    /// [`helio_feature_api::NodeDescriptor::at`]). A forward model's drawers
    /// light as they draw: its nodes here light what the kinds with no forward
    /// version drew into the G-buffer ([`crate::surface_route`]). With none,
    /// the frame goes without those kinds.
    pub point: Option<ExtensionPoint>,
    /// How it takes the indirect-specular layers.
    pub specular_layers: SpecularLayers,
    /// Where the frame's lighting inputs run relative to it.
    pub inputs_order: InputsOrder,
    /// Whether it leaves transparency to the reactive mask a temporal
    /// resolve reads (it does not light what draws after it).
    pub reactive_transparency: bool,
    /// Pipelines it brings.
    pub pipelines: Vec<ModelPipeline>,
}

impl LightingModel {
    /// A model of `id` that shades `shading`, with no point of its own, the
    /// layers read before it and no pipelines of its own.
    pub fn new(id: &'static str, shading: Shading) -> Self {
        Self {
            id,
            shading,
            point: None,
            specular_layers: SpecularLayers::Read,
            inputs_order: InputsOrder::BeforeLighting,
            reactive_transparency: false,
            pipelines: Vec::new(),
        }
    }

    /// The model's passes are placed at `point`.
    pub fn at(mut self, point: ExtensionPoint) -> Self {
        self.point = Some(point);
        self
    }

    /// How the model takes the indirect-specular layers.
    pub fn with_specular_layers(mut self, layers: SpecularLayers) -> Self {
        self.specular_layers = layers;
        self
    }

    /// Where the frame's lighting inputs run relative to the model.
    pub fn with_inputs_order(mut self, order: InputsOrder) -> Self {
        self.inputs_order = order;
        self
    }

    /// The model leaves transparency to the reactive mask TSR reads.
    pub fn with_reactive_transparency(mut self) -> Self {
        self.reactive_transparency = true;
        self
    }

    /// The model brings `pipeline`.
    ///
    /// # Panics
    ///
    /// When `pipeline` chooses another model.
    pub fn with_pipeline(mut self, pipeline: ModelPipeline) -> Self {
        assert_eq!(
            pipeline.model, self.id,
            "pipeline `{}` chooses another model",
            pipeline.id
        );
        self.pipelines.push(pipeline);
        self
    }
}

/// What a feature registers a lighting model through.
pub trait RegisterLightingModel {
    /// Registers `model`; a later one with the same id replaces the earlier.
    fn lighting_model(&mut self, model: LightingModel);
}

impl RegisterLightingModel for FeatureRegistrar<'_> {
    fn lighting_model(&mut self, model: LightingModel) {
        self.provide(model);
    }
}

/// Every registered lighting model, one per id (the latest registration), in
/// the order their ids were first registered.
pub fn registered_models(registry: &NodeRegistry) -> Vec<&LightingModel> {
    let mut models: Vec<&LightingModel> = Vec::new();
    for model in registry.provided::<LightingModel>() {
        match models.iter_mut().find(|known| known.id == model.id) {
            Some(known) => *known = model,
            None => models.push(model),
        }
    }
    models
}

/// The registered lighting model `id`, if any.
pub fn registered_model<'r>(registry: &'r NodeRegistry, id: &str) -> Option<&'r LightingModel> {
    registry
        .provided::<LightingModel>()
        .filter(|model| model.id == id)
        .last()
}

/// The lighting model a preset that chose `id` gets: the registered one, or
/// the spine's unlit stand-in when nothing registered `id` (the plugin that
/// brings it is absent), so a host without it still shows its surfaces.
///
/// # Panics
///
/// When the spine's stand-in is not registered either (a registry without
/// the spine builds no graph).
pub fn resolve_model<'r>(registry: &'r NodeRegistry, id: &str) -> &'r LightingModel {
    registered_model(registry, id)
        .or_else(|| registered_model(registry, model::UNLIT))
        .expect("the spine registers the unlit lighting model")
}

/// The id of the lighting model a graph resolves its G-buffer with: a
/// setting its preset supplies (the resolved model, see [`resolve_model`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LightingModelId(pub &'static str);

/// The graph's [`LightingModelId`], when its preset said.
pub fn lighting_model(env: &BuildEnv<'_>) -> Option<&'static str> {
    env.setting::<LightingModelId>().map(|id| id.0)
}

/// What a host asks of whichever lighting model is installed (a graph's
/// builder sets it; Helio's presets from their renderer config).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LightingSettings {
    /// The lighting's debug view (0: none).
    pub debug_mode: u32,
    /// Environment-cubemap indirect specular.
    pub environment_reflections: bool,
}

impl Default for LightingSettings {
    fn default() -> Self {
        Self {
            debug_mode: 0,
            environment_reflections: true,
        }
    }
}

/// The graph's [`LightingSettings`].
pub fn lighting_settings(env: &BuildEnv<'_>) -> LightingSettings {
    env.setting::<LightingSettings>()
        .copied()
        .unwrap_or_default()
}

/// Indirect diffuse irradiance at each pixel: a storage buffer of
/// `vec2<u32>` per internal-resolution pixel, row-major,
/// `x = pack2x16float(r, g)`, `y = pack2x16float(b, weight)`, `rgb` the
/// irradiance over pi (the radiance a white Lambertian surface reflects).
/// The lighting mixes its own ambient towards `rgb * albedo` by `weight`.
/// Absent (or one element long): the lighting's own ambient alone.
///
/// Publishers run at [`crate::Slot::LightingInputs`] in order; a later one
/// refines the buffer an earlier one published in place (a bake's lightmaps
/// over the GI probes, on the surfaces it baked) and publishes its own only
/// where none was.
pub const INDIRECT_DIFFUSE: Contract<Buffer> =
    words("indirect_diffuse", "helio.indirect_diffuse", 8);

/// Marker opting a shader into [`INDIRECT_DIFFUSE_SNIPPET`].
pub const INDIRECT_DIFFUSE_MARKER: &str = "//!use frame_indirect_diffuse";
/// `indirect_diffuse_unpack(e)`: a pixel's element of [`INDIRECT_DIFFUSE`].
pub const INDIRECT_DIFFUSE_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(INDIRECT_DIFFUSE_MARKER, "shaders/indirect_diffuse.wgsl");

/// The smallest distance (metres) at which the graph's [`INDIRECT_DIFFUSE`]
/// resolves occlusion: an occluder nearer a surface than this is lost in how
/// the indirect diffuse samples the scene (world-space probes blur what lies
/// within about two of their spacings), one farther away is in it.
///
/// A kind that lights its own surfaces adds the occlusion nearer than this
/// itself (its own short rays, or a screen-space term) and leaves the rest to
/// the indirect diffuse, so no occluder darkens a surface twice and none is
/// missed between the two. With no indirect diffuse in the graph there is no
/// distance, and such a kind keeps the reach of its own.
///
/// The publishers are the features that publish [`INDIRECT_DIFFUSE`]. Their
/// node may build after a consumer's (the indirect diffuse runs at
/// [`crate::Slot::LightingInputs`], a surface's drawer in the G-buffer phase
/// before it), so a publisher does not publish at its build: it offers
/// ([`OfferIndirectOcclusion`](crate::lighting::indirect_occlusion::OfferIndirectOcclusion))
/// an [`IndirectOcclusionOffer`](crate::lighting::indirect_occlusion::IndirectOcclusionOffer),
/// evaluated when a consumer asks
/// ([`distance`](crate::lighting::indirect_occlusion::distance)), which
/// answers `None` where it will not build in this graph. With several publishers the smallest distance holds: the
/// finest indirect diffuse decides where the kind's own term may stop. The
/// world-space probes offer about twice their spacing (metres); GI's
/// per-pixel gather offers where its rays start off the surface (millimetres),
/// and a kind's own term then shrinks to its contact shadows. A publisher that
/// traces from the pixels and moves its estimate between them by occlusion
/// divides the material occlusion of a surface whose occlusion is its own
/// (`gbuffer_own_occlusion`) out of what it resolves (the lighting multiplies
/// that in itself), so that term is never counted twice whatever reach the
/// kind keeps.
pub mod indirect_occlusion {
    use std::sync::Arc;

    use helio_core::graph::ports::{Contract, Texture};
    use helio_feature_api::{BuildEnv, FeatureRegistrar};

    /// What a screen-space term adds for the occlusion nearer than
    /// [`distance`] (the module docs): a texture at the internal resolution,
    /// published at [`crate::Slot::LightingInputs`] by the ambient
    /// occlusion pass, that a lighting model multiplies the indirect diffuse
    /// and the indirect specular by (`shaders/indirect_occlusion.wgsl`:
    /// `r` the cosine-weighted visibility of the hemisphere, `gb` the bent
    /// normal, octahedral). A reader declares the read optional and binds a
    /// stand-in that reads as nothing occluded
    /// (`indirect_occlusion_none`) where no pass wrote it. The screen-space
    /// term never holds a surface whose occlusion is its own
    /// (`gbuffer_own_occlusion`). Occlusion farther than its reach is
    /// [`FAR`]'s.
    pub const TEXTURE: Contract<Texture> = super::internal("indirect_occlusion", FORMAT);
    pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    /// The occlusion farther than the screen-space term reaches, where no
    /// indirect diffuse resolves it (a forest's crowns over the ground under
    /// them), and the light those occluders return: a texture at the internal
    /// resolution, published at [`crate::Slot::LightingInputs`]
    /// (`shaders/indirect_occlusion.wgsl`, `indirect_occlusion_far_texel`):
    /// `a` the cosine-weighted share of the sky the far occluders leave open,
    /// `rgb` the irradiance / pi they send to the surface instead (light they
    /// scatter: a lit canopy's undersides), in the units of the sky's
    /// ambient (`surface_ambient`).
    ///
    /// A lighting model multiplies the sky's light (diffuse and specular) by
    /// `a` alongside [`TEXTURE`]'s visibility, and adds `rgb` times the
    /// surface's diffuse reflectance, occluded by [`TEXTURE`] alone: the
    /// returned light is explicit, so the multi-bounce estimate (which stands
    /// for near occluders' light from the receiver's albedo) does not count
    /// it again. A reader declares the read optional and binds a stand-in
    /// that reads as nothing occluded and nothing returned
    /// (`indirect_occlusion_far_load`). One publisher writes whole texels.
    pub const FAR: Contract<Texture> = super::internal("indirect_occlusion_far", FAR_FORMAT);
    pub const FAR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

    /// Marker opting a shader into [`SNIPPET`].
    pub const MARKER: &str = "//!use frame_indirect_occlusion";
    /// How a [`TEXTURE`] texel is written and read
    /// (`shaders/indirect_occlusion.wgsl`): `indirect_occlusion_texel` and
    /// `indirect_occlusion_decode`, the multi-bounce diffuse visibility
    /// (`indirect_occlusion_diffuse`, Jimenez et al. 2016) and the specular
    /// occlusion from the visibility, the bent normal and the roughness
    /// (`indirect_specular_occlusion`: the cone-cone intersection of the
    /// same paper).
    pub const SNIPPET: helio_core::shader::ShaderSnippet =
        helio_core::wgsl_snippet!(MARKER, "shaders/indirect_occlusion.wgsl");

    /// What a publisher offers: the distance (metres) at which its indirect
    /// diffuse resolves occlusion in the graph being built, or `None` where
    /// it builds none there.
    pub type IndirectOcclusionOffer = Arc<dyn Fn(&mut BuildEnv<'_>) -> Option<f32> + Send + Sync>;

    #[derive(Default)]
    struct Offers(Vec<IndirectOcclusionOffer>);

    /// What a feature that publishes the indirect diffuse offers its
    /// distance through.
    pub trait OfferIndirectOcclusion {
        /// Offers `offer` to every graph built with this feature.
        fn indirect_occlusion(&mut self, offer: IndirectOcclusionOffer);
    }

    impl OfferIndirectOcclusion for FeatureRegistrar<'_> {
        fn indirect_occlusion(&mut self, offer: IndirectOcclusionOffer) {
            self.prepare(Arc::new(move |env| self::offer(env, offer.clone())));
        }
    }

    /// Offers `offer` to the graph being built
    /// ([`OfferIndirectOcclusion`] does it for a feature; a test or a host
    /// without features calls it directly).
    pub fn offer(env: &mut BuildEnv<'_>, offer: IndirectOcclusionOffer) {
        env.shared(Offers::default).0.push(offer);
    }

    /// The smallest distance (metres) at which the graph's indirect diffuse
    /// resolves occlusion (the module docs), or `None` when
    /// nothing in this graph publishes an indirect diffuse.
    pub fn distance(env: &mut BuildEnv<'_>) -> Option<f32> {
        let offers = env.shared(Offers::default).0.clone();
        offers
            .iter()
            .filter_map(|offer| offer(env))
            .filter(|d| d.is_finite() && *d >= 0.0)
            .reduce(f32::min)
    }
}

/// The indirect-specular layer that traces what the smoothest surfaces
/// reflect (e.g. GI's traced reflections), as the graph's other passes need to
/// know it: surfaces smoother than its roughness have the lights their
/// specular rays meet in that layer (`share = 1 - smoothstep(limit *
/// BLEND_FROM, limit, roughness)`), so direct light scales the specular light
/// of such a light by `1 - share`.
pub mod traced_specular {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, OnceLock};

    use helio_feature_api::BuildEnv;

    /// Share of the traced roughness limit where probes/direct lighting start
    /// taking over (mirrors `REFLECT_BLEND_FROM` in `gi_reflect.wgsl`).
    pub const BLEND_FROM: f32 = 0.75;

    /// The widest roughness this graph's traced layer traces. Its publisher
    /// states it once the layer is built, never before (another publisher may
    /// have taken the last layer), so a reader keeps this and reads it while
    /// the frame runs.
    #[derive(Clone, Debug, Default)]
    pub struct TracedSpecular(Arc<OnceLock<f32>>, Arc<AtomicBool>);

    impl TracedSpecular {
        /// The graph has a layer tracing up to `roughness`.
        pub fn set(&self, roughness: f32) {
            let _ = self.0.set(roughness);
        }

        /// The traced layer, the last claimed, goes under the others instead
        /// of over them: its misses may be geometry it cannot see
        /// ([`crate::rays::stream::geometry_unseen`]), which the screen's own
        /// reflections do see.
        pub fn set_under(&self) {
            self.1.store(true, Ordering::Relaxed);
        }

        /// Whether [`Self::set_under`] was called for this graph.
        pub fn under(&self) -> bool {
            self.1.load(Ordering::Relaxed)
        }

        /// The roughness, or 0 where no layer is traced.
        pub fn roughness(&self) -> f32 {
            self.0
                .get()
                .copied()
                .filter(|r| r.is_finite())
                .map_or(0.0, |r| r.max(0.0))
        }
    }

    /// This graph's [`TracedSpecular`].
    pub fn of(env: &mut BuildEnv<'_>) -> TracedSpecular {
        env.shared(TracedSpecular::default).clone()
    }
}

/// Screen-space indirect specular layers, composited over the environment
/// probes in wiring order: a list of `Rgba16Float` textures, each at whatever
/// resolution its publisher traces (SSR: half the internal resolution), `rgb`
/// the reflected radiance before Fresnel and `a` its coverage. A reader takes
/// a layer at a lighting pixel with [`INDIRECT_SPECULAR_SNIPPET`]'s
/// `indirect_specular_at` (never a `textureLoad` at the pixel, which reads a
/// smaller layer at the wrong place) and composites it as
/// `spec * (1 - a) + rgb * F`. A publisher takes a place with
/// [`claim_specular_layer`] when it builds, adds its layer with `Io::entry`,
/// a reader takes them with `Io::list`: publishers placed later win where
/// they cover.
pub const INDIRECT_SPECULAR_LAYERS: Contract<Texture> =
    internal("indirect_specular", wgpu::TextureFormat::Rgba16Float);
/// The most layers a reader composites.
pub const MAX_SPECULAR_LAYERS: usize = 2;

/// Indirect-specular layers claimed by the nodes built so far.
struct ClaimedLayers(usize);

/// Takes one of the [`MAX_SPECULAR_LAYERS`] for a publisher building now.
/// `false`: none is left, and it should not trace what nothing would read.
pub fn claim_specular_layer(env: &mut BuildEnv<'_>) -> bool {
    let claimed = env.shared(|| ClaimedLayers(0));
    let free = claimed.0 < MAX_SPECULAR_LAYERS;
    claimed.0 += usize::from(free);
    free
}

/// Marker opting a shader into [`INDIRECT_SPECULAR_SNIPPET`].
pub const INDIRECT_SPECULAR_MARKER: &str = "//!use frame_indirect_specular";
/// `indirect_specular_at(layer, uv)`: an [`INDIRECT_SPECULAR_LAYERS`] layer
/// at a lighting pixel whatever its resolution (premultiplied bilinear).
pub const INDIRECT_SPECULAR_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(INDIRECT_SPECULAR_MARKER, "shaders/indirect_specular.wgsl");

/// The environment's parallax probes: SceneDB rows (`ReflectionCaptureRow`
/// layout) each naming a layer of [`ENVIRONMENT_CUBES`]. The base the
/// specular layers composite over.
pub const ENVIRONMENT_PROBES: Contract<Buffer> =
    words("environment_probes", "helio.environment_probe", 112);
/// The probes' prefiltered cube array (graph resource) and its sampler.
pub const ENVIRONMENT_CUBES: Contract<Texture> = {
    let mut ty = TextureType::internal(wgpu::TextureFormat::Rgba16Float);
    ty.extent = Extent::Owned("environment_cubes");
    ty.dim = wgpu::TextureViewDimension::CubeArray;
    ty.layers = Layers::Setting("environment_cubes");
    Contract::texture("environment_cubes", ty)
};
pub const ENVIRONMENT_CUBES_SAMPLER: Contract<Value<wgpu::Sampler>> =
    Contract::<Value<wgpu::Sampler>>::value(
        "environment_cubes_sampler",
        "helio.environment_cubes_sampler",
    );

/// The sun's visibility at each pixel (full resolution, `Rgba16Float`: `rgb`
/// the share of its light that arrives, `a` 1 where the frame has a sun, 0:
/// no term): occluders' and media's together. The sun is the light the sky
/// frame names ([`sky`]). Absent: the occluders' [`DIRECTIONAL_VISIBILITY`],
/// else the sun is unoccluded.
pub const SUN_VISIBILITY: Contract<Texture> =
    internal("sun_visibility", wgpu::TextureFormat::Rgba16Float);
/// The occluders' part of the budgeted infinite lights' visibility
/// (`texture_2d_array<f32>`, `Rgba16Float`, internal/full resolution): layer
/// `i` holds `rgb` = the share of the light that arrives, per channel (what
/// stands in the way may be coloured glass), `a` = 1 (0: no term, the light
/// counts as unoccluded). Layers are ordered by irradiance bound descending
/// (layer `0` is the brightest), and which light each is for is
/// [`DIRECTIONAL_VISIBILITY_LIGHTS`]'s to say.
pub const DIRECTIONAL_VISIBILITY: Contract<Texture> = {
    let mut ty = TextureType::internal(wgpu::TextureFormat::Rgba16Float);
    ty.dim = wgpu::TextureViewDimension::D2Array;
    ty.layers = Layers::Setting("directional_visibility");
    // A chain: each kind of occluder multiplies the term before it.
    Contract::texture("directional_visibility", ty).chain()
};
/// Light IDs parallel to [`DIRECTIONAL_VISIBILITY`]'s layers: a storage
/// buffer `[count, 0, 0, 0, id_0, id_1, ...]` (`u32` words; header word `0`
/// is the active layer count, followed by 3 padding words, then one
/// `LightSample::light` ID per active layer). Consumers match their light's
/// ID (`id != 0 && light_id_local(id) == row`).
pub const DIRECTIONAL_VISIBILITY_LIGHTS: Contract<Buffer> = words(
    "directional_visibility_lights",
    "helio.directional_visibility_lights",
    4,
)
.chain();
/// Maximum number of layers in [`DIRECTIONAL_VISIBILITY`] and IDs in
/// [`DIRECTIONAL_VISIBILITY_LIGHTS`].
pub const DIRECTIONAL_VISIBILITY_MAX_LIGHTS: usize = 32;
/// Byte size of the full [`DIRECTIONAL_VISIBILITY_LIGHTS`] buffer (`[u32; 4]`
/// header + [`DIRECTIONAL_VISIBILITY_MAX_LIGHTS`] IDs).
pub const DIRECTIONAL_VISIBILITY_LIGHTS_BYTES: u64 =
    (4 + DIRECTIONAL_VISIBILITY_MAX_LIGHTS) as u64 * 4;

/// Radiance media add at a surface (light focused through water: caustics),
/// at each internal-resolution pixel: `Rgba16Float`, `rgb` added to the
/// lighting's indirect term. Absent: nothing added.
pub const TRANSMISSION: Contract<Texture> = internal("transmission", TRANSMISSION_FORMAT);
pub const TRANSMISSION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// View remaps: per remap, the rigid matrix taking a point of the space a
/// surface was drawn in back to its content's own space (a portal chain's
/// drawn-to-content map). A pixel holds remap `r`'s content when its G-buffer
/// surface tag says so (the prelude's `gbuffer_remap_tag` and
/// `gbuffer_remap_of`), and the lighting shades it there, with the lights of
/// its own world. Published under this name, a uniform buffer of
/// [`VIEW_REMAP_CHAINS`] `mat4x4<f32>`, by the feature that draws through
/// remaps (the portals' chains); absent, nothing is tagged and readers bind a
/// stand-in. Bound as a uniform (fragment stages are at their storage-buffer
/// limit), so its size is the 64 KiB uniform binding limit.
pub const VIEW_REMAPS: Contract<Buffer> =
    words("view_remaps", "helio.view_remaps", 64).with_blank_size(VIEW_REMAPS_BYTES);
/// Remaps [`VIEW_REMAPS`] holds (a surface tag carries up to the prelude's
/// `GBUFFER_MAX_REMAP`).
pub const VIEW_REMAP_CHAINS: u64 = 1024;
pub const VIEW_REMAPS_BYTES: u64 = VIEW_REMAP_CHAINS * 64;
/// Content-space slot for each [`VIEW_REMAPS`] entry. Slots are packed four
/// per uniform vector. Slot zero is the unpartitioned world.
pub const VIEW_REMAP_SPACES: Contract<Buffer> =
    words("view_remap_spaces", "helio.view_remap_spaces", 4);
pub const VIEW_REMAP_SPACES_BYTES: u64 = VIEW_REMAP_CHAINS * 4;

/// The sky: what lights a surface from the air above it and what the air
/// takes from the sun on its way, as other kinds read it: the participating
/// medium (Rayleigh, Mie, ozone; aerial perspective, terrain and water read
/// it), the sky's radiance (the sky-view LUT from the eye, the radiance
/// table anywhere, the irradiance table and the eye's irradiance)
/// and the suns (the lights' directional lights, packed). Published by the
/// sky plugin, which keeps what only it draws (clouds, stars, a panorama) in
/// a block of its own; read by lighting, GI, fog, water, terrain.
pub mod sky {
    use helio_core::graph::ports::{Buffer, Contract, Extent, Layers, Texture, TextureType};

    const fn volume(name: &'static str, width: u32, height: u32) -> Contract<Texture> {
        let mut ty = TextureType::internal(wgpu::TextureFormat::Rgba16Float)
            .extent(Extent::Absolute(width, height));
        ty.dim = wgpu::TextureViewDimension::D3;
        ty.layers = Layers::Setting(name);
        Contract::texture(name, ty)
    }

    /// Graph key of the per-frame sky buffer (`SkyFrame` in `frame_sky.wgsl`).
    pub const SKY_FRAME: Contract<Buffer> =
        super::words("sky_frame", "helio.sky_frame", SKY_FRAME_BYTES);
    /// Graph key of the sky-view LUT: the sky's radiance seen from the eye,
    /// by direction (`sky_view_uv`: the full circle of azimuths about the
    /// first sun, its rows by `sky_zenith_v`).
    pub const SKY_VIEW: Contract<Texture> = Contract::texture(
        "sky_view",
        TextureType::internal(wgpu::TextureFormat::Rgba16Float)
            .extent(Extent::Absolute(SKY_VIEW_SIZE[0], SKY_VIEW_SIZE[1])),
    );
    /// The sky-view LUT's texels (`SKY_VIEW_SIZE` in `frame_sky.wgsl`).
    pub const SKY_VIEW_SIZE: [u32; 2] = [256, 216];
    /// Graph key of the aerial-perspective volume: the air between the eye
    /// and a surface, a `texture_3d` (rgba16float, `AERIAL_SLICES` cubed in
    /// `frame_sky.wgsl`) over the main view's screen (uv) and the distance
    /// (`aerial_slice`): rgb the light the air scatters toward the eye, a its
    /// mean transmittance. The lit opaque scene takes it in the sky's
    /// composite; a surface drawn after it (water, a transparent surface)
    /// applies it itself (`aerial_perspective_at` in `frame_sky.wgsl`, its
    /// reach `sky_aerial_reach` of the sky frame), so it is as hazed as the
    /// ground behind it. Absent without a sky.
    pub const SKY_AERIAL: Contract<Texture> = {
        let mut ty = TextureType::internal(wgpu::TextureFormat::Rgba16Float);
        ty.dim = wgpu::TextureViewDimension::D3;
        ty.layers = Layers::Setting("sky_aerial");
        ty.extent = Extent::Owned("sky_aerial");
        Contract::texture("sky_aerial", ty)
    };
    /// Graph key of the aerial-perspective volume's transmittance per
    /// channel: the same `texture_3d` layout as [`SKY_AERIAL`], rgb the
    /// share of each channel of a surface's light that reaches the eye
    /// (`aerial_transmittance_at` in `frame_sky.wgsl`). [`SKY_AERIAL`]'s
    /// alpha is their mean, for consumers that can only scale by one number;
    /// far land seen through the air needs the three (the air takes blue
    /// first: at 30 km about 0.76, 0.62 and 0.36 against a mean of 0.58).
    pub const SKY_AERIAL_TRANSMITTANCE: Contract<Texture> = {
        let mut ty = TextureType::internal(wgpu::TextureFormat::Rgba16Float);
        ty.dim = wgpu::TextureViewDimension::D3;
        ty.layers = Layers::Setting("sky_aerial");
        ty.extent = Extent::Owned("sky_aerial_transmittance");
        Contract::texture("sky_aerial_transmittance", ty)
    };
    /// Bytes of `SkyFrame`. The buffer is usable as a uniform as well
    /// as storage: consumers already at the per-stage storage-buffer limit
    /// (the deferred lighting pass) bind it as a uniform.
    pub const SKY_FRAME_BYTES: u64 = 2016;
    /// Byte offset of `SkyFrame.cover_sky`, which the sky's cloud capture
    /// writes (nine `vec4<f32>`).
    pub const SKY_FRAME_COVER_OFFSET: u64 = 1872;
    /// Graph key of the sky's irradiance table (`SKY_TABLE_*` in
    /// `frame_sky.wgsl`): the sky over a surface anywhere in the air, by its
    /// altitude and sun angle, as low-order harmonics of irradiance. Usable
    /// as a uniform. Irradiance only: a ray takes the sky along its
    /// direction from [`SKY_RADIANCE`].
    pub const SKY_TABLE: Contract<Buffer> =
        super::words("sky_table", "helio.sky_table", SKY_TABLE_BYTES);
    /// Entries of the sky tables: 16 altitudes by 40 sun cosines (six vec4s
    /// each in the irradiance table: 60 KiB, within a uniform binding).
    pub const SKY_TABLE_ENTRIES: u64 = 16 * 40;
    pub const SKY_TABLE_BYTES: u64 = SKY_TABLE_ENTRIES * 6 * 16;

    /// Marker opting a shader into the frame's sky WGSL.
    pub const SKY_MARKER: &str = "//!use frame_sky";

    /// The frame's sky WGSL (`SkyFrame`, `SkyMedium`, the LUT
    /// parameterisations, transmittance and integration) as a snippet: any
    /// pass reading the published [`SKY_FRAME`] opts in with [`SKY_MARKER`].
    pub const SKY_SNIPPET: helio_core::shader::ShaderSnippet =
        helio_core::wgsl_snippet!(SKY_MARKER, "shaders/frame_sky.wgsl");

    /// Marker opting a shader into [`SKY_TABLE_SNIPPET`].
    pub const SKY_TABLE_MARKER: &str = "//!use sky_table";

    /// The sky over a surface anywhere in the air from the published sky
    /// table (`sky_table_eval`); with [`SKY_SNIPPET`], for a shader binding
    /// the frame as `sky_frame` and the table as `sky_table`. It reads both
    /// through those bindings: a frame
    /// passed by value would be copied whole into per-invocation memory on
    /// every call, since its directional lights are indexed at run time.
    pub const SKY_TABLE_SNIPPET: helio_core::shader::ShaderSnippet =
        helio_core::wgsl_snippet!(SKY_TABLE_MARKER, "shaders/sky_table.wgsl");

    /// Marker opting a shader into [`SURFACE_AMBIENT_SNIPPET`].
    pub const SURFACE_AMBIENT_MARKER: &str = "//!use surface_ambient";

    /// The ambient light on a surface (`surface_ambient`): the sky's table
    /// with an atmosphere, else the environment's ambient hemisphere. With
    /// [`SKY_SNIPPET`] and [`SKY_TABLE_SNIPPET`] and their two bindings.
    pub const SURFACE_AMBIENT_SNIPPET: helio_core::shader::ShaderSnippet =
        helio_core::wgsl_snippet!(SURFACE_AMBIENT_MARKER, "shaders/surface_ambient.wgsl");

    /// Graph key of the sky's radiance table (`SKY_RADIANCE_*` in
    /// `frame_sky.wgsl`, a texture view): the sky's radiance by direction
    /// anywhere in the air, by altitude and sun angle, for a unit sun. What
    /// a ray that meets nothing takes; from the eye it is the sky the sky
    /// pass draws, to the table's resolution.
    pub const SKY_RADIANCE: Contract<Texture> =
        volume("sky_radiance", SKY_RADIANCE_SIZE[0], SKY_RADIANCE_SIZE[1]);
    /// The radiance table's texels: an azimuth by zenith map an entry of
    /// [`SKY_TABLE_ENTRIES`], the entries as slices.
    pub const SKY_RADIANCE_SIZE: [u32; 3] = [32, 64, SKY_TABLE_ENTRIES as u32];
    pub const SKY_RADIANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

    /// Marker opting a shader into [`SKY_RADIANCE_SNIPPET`].
    pub const SKY_RADIANCE_MARKER: &str = "//!use sky_radiance";

    /// The sky's radiance along a direction from anywhere
    /// (`sky_radiance_eval`); with [`SKY_SNIPPET`], for a shader binding the
    /// frame as `sky_frame`, the table as `sky_radiance` and
    /// [`sky_radiance_sampler`] as `sky_radiance_sampler`.
    pub const SKY_RADIANCE_SNIPPET: helio_core::shader::ShaderSnippet =
        helio_core::wgsl_snippet!(SKY_RADIANCE_MARKER, "shaders/sky_radiance.wgsl");

    /// Marker opting a shader into [`SURFACE_ENVIRONMENT_SNIPPET`].
    pub const SURFACE_ENVIRONMENT_MARKER: &str = "//!use surface_environment";

    /// What a surface's specular lobe finds where no traced or captured
    /// reflection answers: the sky through the lobe (`surface_sky`), as far as
    /// the bounced light says it reaches the surface (`surface_sky_share`). With
    /// [`SKY_SNIPPET`], [`SKY_TABLE_SNIPPET`], [`SKY_RADIANCE_SNIPPET`],
    /// [`SURFACE_AMBIENT_SNIPPET`] and their bindings.
    pub const SURFACE_ENVIRONMENT_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
        SURFACE_ENVIRONMENT_MARKER,
        "shaders/surface_environment.wgsl"
    );

    /// The sampler `sky_radiance_eval` reads the table with: linear, clamped
    /// (an entry's map ends at the sun's azimuth and its opposite, the
    /// zenith and the nadir).
    pub fn sky_radiance_sampler(device: &wgpu::Device) -> wgpu::Sampler {
        device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Sky radiance"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        })
    }
}

pub mod sun_transmittance;

/// How the graph's lighting model takes the indirect-specular layers: a
/// setting its preset supplies (absent: [`SpecularLayers::Read`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpecularLayers {
    /// The lighting composites them itself (deferred): publishers run at
    /// [`crate::Slot::LightingInputs`].
    #[default]
    Read,
    /// The lighting does not read them (a light-field model): publishers run after it, at
    /// [`crate::Slot::Lighting`], and add their layer to the lit colour.
    CompositedAfter,
    /// No screen-space layers (forward): publishers build nothing.
    None,
}

/// The graph's [`SpecularLayers`].
pub fn specular_layers(env: &BuildEnv<'_>) -> SpecularLayers {
    env.setting::<SpecularLayers>().copied().unwrap_or_default()
}

/// Where the graph's [`crate::Slot::LightingInputs`] runs relative to its
/// lighting model: a setting its preset supplies (absent:
/// [`InputsOrder::BeforeLighting`]). Either way the slot runs once the depth
/// is complete.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InputsOrder {
    /// Before the lighting, which reads what the slot publishes (deferred,
    /// a light-field model).
    #[default]
    BeforeLighting,
    /// After a draw phase that lit the scene (forward): only what draws
    /// later reads the slot's results, so a publisher whose one reader is
    /// the lighting (indirect diffuse, transmission) builds nothing, while
    /// one with other readers (clouds seen from the camera, for the sky's
    /// composite) still builds.
    AfterLighting,
}

/// The graph's [`InputsOrder`].
pub fn inputs_order(env: &BuildEnv<'_>) -> InputsOrder {
    env.setting::<InputsOrder>().copied().unwrap_or_default()
}

/// The lighting's own ambient light where nothing better (the sky, indirect
/// diffuse) covers a surface: a colour and an intensity (a renderer
/// config's `features`; the renderer publishes it in the frame's
/// `RenderEnvironment`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmbientLight {
    pub color: [f32; 3],
    pub intensity: f32,
}

impl Default for AmbientLight {
    fn default() -> Self {
        Self {
            color: [0.05, 0.05, 0.08],
            intensity: 1.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::indirect_occlusion::{distance, offer, IndirectOcclusionOffer};
    use crate::test_env::with_env;

    fn fixed(metres: Option<f32>) -> IndirectOcclusionOffer {
        Arc::new(move |_| metres)
    }

    #[test]
    fn no_publisher_is_no_distance() {
        with_env(|env| assert_eq!(distance(env), None));
    }

    #[test]
    fn one_publisher_gives_its_distance() {
        with_env(|env| {
            offer(env, fixed(Some(2.0)));
            assert_eq!(distance(env), Some(2.0));
        });
    }

    #[test]
    fn the_finest_of_two_publishers_holds() {
        with_env(|env| {
            offer(env, fixed(Some(2.0)));
            offer(env, fixed(Some(0.05)));
            assert_eq!(distance(env), Some(0.05));
        });
    }

    #[test]
    fn a_publisher_that_will_not_build_offers_nothing() {
        with_env(|env| {
            offer(env, fixed(None));
            assert_eq!(distance(env), None);
            // An offer sees the graph being built (its settings), when the
            // consumer asks.
            #[derive(Clone, Copy)]
            struct Builds(bool);
            offer(
                env,
                Arc::new(|env| env.setting::<Builds>().filter(|b| b.0).map(|_| 4.0)),
            );
            assert_eq!(distance(env), None);
            env.insert_setting(Builds(true));
            assert_eq!(distance(env), Some(4.0));
        });
    }
}
