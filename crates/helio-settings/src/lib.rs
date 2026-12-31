//! Helio's tunable settings, described for hosts.
//!
//! Every setting a host can change (the renderer's graph and quality, the
//! voxel worlds' residency) is listed here once, with its label, page,
//! kind, range and default, so an editor or a config file exposes all of
//! them without wiring each by hand: a host builds its UI from [`GROUPS`],
//! hands the values back through [`Group::resolve`], and the crate that owns
//! a setting reads it from the [`Resolved`] values (`helio::RendererConfig::
//! with_settings`, the voxel pass's `ResidencyConfig::from_settings`).
//!
//! The defaults are the engine's: each owning crate tests that resolving
//! nothing gives its `Default`.

use std::borrow::Cow;

mod host;
mod upgrade;
pub mod upscale;

pub use host::{Fixed, Follows, HostValues, Place, CUSTOM};
pub use upgrade::{pinned, upgrade, Stored, Upgrade, Was, WasUnit};

/// A setting's value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Bool(bool),
    /// Integers too ([`Kind::Integer`]).
    Number(f64),
    /// A [`Kind::Choice`]'s value.
    Text(Cow<'static, str>),
    /// Linear RGBA.
    Color([f32; 4]),
}

impl Value {
    pub fn bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn number(&self) -> Option<f64> {
        match self {
            Value::Number(n) => Some(*n),
            _ => None,
        }
    }

    /// A number where 0 means "the engine's choice" (`None`).
    pub fn optional(&self) -> Option<Option<f64>> {
        self.number().map(|n| Some(n).filter(|n| *n > 0.0))
    }

    pub fn text(&self) -> Option<&str> {
        match self {
            Value::Text(t) => Some(t),
            _ => None,
        }
    }

    pub fn color(&self) -> Option<[f32; 4]> {
        match self {
            Value::Color(c) => Some(*c),
            _ => None,
        }
    }
}

/// One option of a [`Kind::Choice`].
#[derive(Clone, Copy, Debug)]
pub struct Choice {
    pub value: &'static str,
    pub label: &'static str,
}

pub const fn choice(value: &'static str, label: &'static str) -> Choice {
    Choice { value, label }
}

/// What a setting holds, and so the widget that edits it.
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    Toggle,
    Number { min: f64, max: f64, step: f64 },
    Integer { min: i64, max: i64 },
    Choice(&'static [Choice]),
    Color,
}

/// When a change takes effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Applies {
    /// The next frame.
    Live,
    /// When the renderer's graph is rebuilt (its passes and their GPU
    /// allocations depend on it).
    Rebuild,
    /// At once in part; the renderer rebuilds its graph itself for the rest
    /// (whether frames go through an upscaler: a pass of the graph).
    LiveThenRebuild,
    /// When the application starts again.
    Restart,
}

/// What a number counts, where its label alone would leave that open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// Pixels of the output, whatever resolution frames render at. The passes
    /// hold them as `helio_core::DisplayPixels` and convert them with the
    /// frame's scale.
    DisplayPixels,
    Metres,
}

impl Unit {
    /// The unit in words, for a host's UI.
    pub fn label(self) -> &'static str {
        match self {
            Unit::DisplayPixels => "display pixels",
            Unit::Metres => "metres",
        }
    }
}

/// One setting.
#[derive(Clone, Debug)]
pub struct Setting {
    pub key: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    /// The page within the group (Quality, Shadows, ...).
    pub page: &'static str,
    pub kind: Kind,
    pub default: Value,
    pub applies: Applies,
    /// Few people need it: a host shows it apart from the others.
    pub advanced: bool,
    pub unit: Option<Unit>,
    /// It does something only while a setting of the same group has one of
    /// these values (joined by `|`).
    pub enabled_when: Option<(&'static str, &'static str)>,
    /// The choice that gives it its value ([`HostValues`]).
    pub follows: Option<Follows>,
    /// The key it replaced ([`upgrade`]).
    pub was: Option<Was>,
}

/// Settings one owner reads. Its [`Group::key`] is its identity: a group
/// declared as a `const` (a contract crate keeps no statics) has no one
/// address.
#[derive(Debug)]
pub struct Group {
    /// Stable id (a config namespace's owner).
    pub key: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub settings: &'static [Setting],
}

/// Helio's own groups, in the order a UI lists them. Features of object
/// kinds Helio does not know describe their own (a voxel world's
/// residency), and the engines that load them list them too.
pub static GROUPS: &[&Group] = &[&RENDERER, &AMBIENT_OCCLUSION, &DENOISE];

impl Group {
    pub fn setting(&self, key: &str) -> Option<&'static Setting> {
        self.settings.iter().find(|s| s.key == key)
    }

    /// The group's values: the host's where `lookup` has a valid one for
    /// the setting's kind (numbers clamped into range), the default
    /// otherwise.
    pub fn resolve(&'static self, lookup: impl Fn(&str) -> Option<Value>) -> Resolved {
        let values = self
            .settings
            .iter()
            .map(|s| {
                lookup(s.key)
                    .and_then(|v| s.accept(v))
                    .unwrap_or_else(|| s.default.clone())
            })
            .collect();
        Resolved {
            group: self,
            values,
        }
    }

    /// The defaults.
    pub fn defaults(&'static self) -> Resolved {
        self.resolve(|_| None)
    }

    /// A run's choices for this group's settings, given as text (an
    /// environment variable, a command line): `(key, value)` for every
    /// setting `choice` names, the value as the setting holds it. A text the
    /// setting does not take panics: a run that names a choice gets that
    /// choice or does not start. The owner of the settings applies them over
    /// a host's values.
    pub fn choices(
        &'static self,
        choice: impl Fn(&str) -> Option<String>,
    ) -> Vec<(&'static str, Value)> {
        self.settings
            .iter()
            .filter_map(|s| {
                let text = choice(s.key)?;
                let value = s
                    .accept(Value::Text(Cow::Owned(text.clone())))
                    .unwrap_or_else(|| panic!("{}.{}: no choice `{text}`", self.key, s.key));
                Some((s.key, value))
            })
            .collect()
    }
}

impl Setting {
    /// `value` as this setting holds it, or `None` if it cannot.
    pub fn accept(&self, value: Value) -> Option<Value> {
        match (self.kind, value) {
            (Kind::Toggle, Value::Bool(b)) => Some(Value::Bool(b)),
            // Hosts that store toggles as numbers (0 off, anything else on).
            (Kind::Toggle, Value::Number(n)) if n.is_finite() => Some(Value::Bool(n != 0.0)),
            // And as text: `true`, `false`, or such a number.
            (Kind::Toggle, Value::Text(t)) => match t.trim() {
                "true" => Some(Value::Bool(true)),
                "false" => Some(Value::Bool(false)),
                number => self.accept(Value::Number(number.parse().ok()?)),
            },
            (Kind::Number { min, max, .. }, Value::Number(n)) if n.is_finite() => {
                Some(Value::Number(n.clamp(min, max)))
            }
            (Kind::Integer { min, max }, Value::Number(n)) if n.is_finite() => {
                Some(Value::Number(n.round().clamp(min as f64, max as f64)))
            }
            // Hosts that store numbers as text (dropdowns of sizes).
            (Kind::Integer { .. } | Kind::Number { .. }, Value::Text(t)) => {
                self.accept(Value::Number(t.trim().parse().ok()?))
            }
            (Kind::Choice(options), Value::Text(t)) => options
                .iter()
                .find(|o| o.value == t)
                .map(|o| Value::Text(Cow::Borrowed(o.value))),
            (Kind::Color, Value::Color(c)) if c.iter().all(|x| x.is_finite()) => {
                Some(Value::Color(c))
            }
            _ => None,
        }
    }
}

/// A group's values, one per setting.
#[derive(Clone, Debug)]
pub struct Resolved {
    group: &'static Group,
    values: Vec<Value>,
}

impl PartialEq for Resolved {
    fn eq(&self, other: &Self) -> bool {
        self.group.key == other.group.key && self.values == other.values
    }
}

impl Resolved {
    pub(crate) fn new(group: &'static Group, values: Vec<Value>) -> Self {
        Self { group, values }
    }

    pub fn group(&self) -> &'static Group {
        self.group
    }

    pub fn get(&self, key: &str) -> &Value {
        let i = self
            .group
            .settings
            .iter()
            .position(|s| s.key == key)
            .unwrap_or_else(|| panic!("no setting `{key}` in {}", self.group.key));
        &self.values[i]
    }

    pub fn bool(&self, key: &str) -> bool {
        let value = self.get(key);
        value
            .bool()
            .unwrap_or_else(|| panic!("`{key}` is {value:?}, not a toggle"))
    }

    pub fn number(&self, key: &str) -> f64 {
        let value = self.get(key);
        value
            .number()
            .unwrap_or_else(|| panic!("`{key}` is {value:?}, not a number"))
    }

    /// A number where 0 means "the engine's choice".
    pub fn optional(&self, key: &str) -> Option<f64> {
        let value = self.get(key);
        value
            .optional()
            .unwrap_or_else(|| panic!("`{key}` is {value:?}, not a number"))
    }

    pub fn text(&self, key: &str) -> &str {
        let value = self.get(key);
        value
            .text()
            .unwrap_or_else(|| panic!("`{key}` is {value:?}, not a choice"))
    }

    pub fn color(&self, key: &str) -> [f32; 4] {
        let value = self.get(key);
        value
            .color()
            .unwrap_or_else(|| panic!("`{key}` is {value:?}, not a color"))
    }

    /// Whether the values a rebuild reads are the same in both: if not, the
    /// host rebuilds the renderer for `self`.
    pub fn same_graph(&self, other: &Resolved) -> bool {
        self.group.key == other.group.key && self.rebuild_changes(other).next().is_none()
    }

    /// The keys of the settings that differ and rebuild the renderer
    /// ([`Applies::Rebuild`]): what a host names when it says why it rebuilt.
    pub fn rebuild_changes<'a>(&'a self, other: &'a Resolved) -> impl Iterator<Item = &'static str> + 'a {
        self.group
            .settings
            .iter()
            .zip(self.values.iter().zip(&other.values))
            .filter(|(s, (a, b))| s.applies == Applies::Rebuild && a != b)
            .map(|(s, _)| s.key)
    }
}

/// A setting of `kind` that rebuilds the renderer; the functions below give it
/// the rest.
const fn setting(
    key: &'static str,
    label: &'static str,
    page: &'static str,
    kind: Kind,
    default: Value,
    description: &'static str,
) -> Setting {
    Setting {
        key,
        label,
        description,
        page,
        kind,
        default,
        applies: Applies::Rebuild,
        advanced: false,
        unit: None,
        enabled_when: None,
        follows: None,
        was: None,
    }
}

pub const fn toggle(
    key: &'static str,
    label: &'static str,
    page: &'static str,
    default: bool,
    description: &'static str,
) -> Setting {
    setting(key, label, page, Kind::Toggle, Value::Bool(default), description)
}

/// A linear RGBA colour.
pub const fn color(
    key: &'static str,
    label: &'static str,
    page: &'static str,
    default: [f32; 4],
    description: &'static str,
) -> Setting {
    setting(key, label, page, Kind::Color, Value::Color(default), description)
}

#[allow(clippy::too_many_arguments)]
pub const fn number(
    key: &'static str,
    label: &'static str,
    page: &'static str,
    (min, max, step): (f64, f64, f64),
    default: f64,
    description: &'static str,
) -> Setting {
    setting(key, label, page, Kind::Number { min, max, step }, Value::Number(default), description)
}

pub const fn integer(
    key: &'static str,
    label: &'static str,
    page: &'static str,
    (min, max): (i64, i64),
    default: i64,
    description: &'static str,
) -> Setting {
    setting(key, label, page, Kind::Integer { min, max }, Value::Number(default as f64), description)
}

pub const fn pick(
    key: &'static str,
    label: &'static str,
    page: &'static str,
    options: &'static [Choice],
    default: &'static str,
    description: &'static str,
) -> Setting {
    setting(key, label, page, Kind::Choice(options), Value::Text(Cow::Borrowed(default)), description)
}

pub const fn live(mut setting: Setting) -> Setting {
    setting.applies = Applies::Live;
    setting
}

pub const fn live_then_rebuild(mut setting: Setting) -> Setting {
    setting.applies = Applies::LiveThenRebuild;
    setting
}

pub const fn after_restart(mut setting: Setting) -> Setting {
    setting.applies = Applies::Restart;
    setting
}

/// Shown apart from the settings most people need.
pub const fn advanced(mut setting: Setting) -> Setting {
    setting.advanced = true;
    setting
}

/// A size on the display ([`Unit::DisplayPixels`]).
pub const fn display_pixels(mut setting: Setting) -> Setting {
    setting.unit = Some(Unit::DisplayPixels);
    setting
}

pub const fn metres(mut setting: Setting) -> Setting {
    setting.unit = Some(Unit::Metres);
    setting
}

/// Does something only while the group's `key` is one of `values` (joined by `|`).
pub const fn only_when(key: &'static str, values: &'static str, mut setting: Setting) -> Setting {
    setting.enabled_when = Some((key, values));
    setting
}

/// Takes its value from the choice `follows` names.
pub const fn following(follows: Follows, mut setting: Setting) -> Setting {
    setting.follows = Some(follows);
    setting
}

/// Replaces `key`, which older projects store in `unit`.
pub const fn replaces(key: &'static str, unit: WasUnit, mut setting: Setting) -> Setting {
    setting.was = Some(Was { key, unit });
    setting
}

/// The key of the quality preset in the renderer's group: one choice over the
/// settings of every group that follow it ([`quality_preset!`]). Its
/// [`CUSTOM`] option, the default, leaves every setting its own value.
pub const QUALITY_PRESET: &str = "quality_preset";

/// The [`Follows`] of a setting the quality preset decides: what it is under
/// Low, Medium, High and Ultra, as `Text`, `Number` or `Bool` values.
#[macro_export]
macro_rules! quality_preset {
    ($kind:ident: $low:expr, $medium:expr, $high:expr, $ultra:expr) => {
        $crate::Follows {
            group: "rendering",
            key: $crate::QUALITY_PRESET,
            values: &[
                ("low", $crate::Fixed::$kind($low)),
                ("medium", $crate::Fixed::$kind($medium)),
                ("high", $crate::Fixed::$kind($high)),
                ("ultra", $crate::Fixed::$kind($ultra)),
            ],
        }
    };
}

/// The choices of `tsr_quality` under which the upscaler runs.
const UPSCALING: &str = "auto|dynamic|ultra_performance|performance|balanced|quality|native";

/// The renderer: its graph (`helio::RendererConfig`) and its quality.
pub static RENDERER: Group = Group {
    key: "rendering",
    title: "Rendering",
    description: "Renderer quality, effects and budgets",
    settings: &[
        live(pick(
            QUALITY_PRESET,
            "Quality Preset",
            "Quality",
            &[
                choice("low", "Low"),
                choice("medium", "Medium"),
                choice("high", "High"),
                choice("ultra", "Ultra"),
                choice(CUSTOM, "Custom (own values)"),
            ],
            CUSTOM,
            "Sets the quality settings of the renderer and of every plugin's features together. \
             Low is for phones and old graphics cards, Ultra for strong ones. Changing one of \
             those settings by hand turns this to Custom, where each keeps its own value",
        )),
        following(quality_preset!(Text: "performance", "balanced", "quality", "native"), live_then_rebuild(pick(
            "tsr_quality",
            "Upscaling",
            "Quality",
            &[
                choice("auto", "Automatic"),
                choice("off", "Off"),
                choice("dynamic", "Dynamic (50 to 100 %)"),
                choice("ultra_performance", "Ultra Performance (33 %)"),
                choice("performance", "Performance (50 %)"),
                choice("balanced", "Balanced (67 %)"),
                choice("quality", "Quality (75 %)"),
                choice("native", "Native (100 %)"),
            ],
            "auto",
            "Draw each frame smaller than the display and rebuild the full picture from the last \
             frames. A lower percentage is much faster, and softer while things move. Native draws \
             every pixel and only smooths edges. Automatic is Balanced, and goes down to as little \
             as 50 % where the graphics card would draw fewer than 60 frames a second. Dynamic picks \
             the percentage while it runs, so the graphics card keeps up with the display. Off uses \
             Render Scale instead, with noisier light. Sizes given in display pixels stay the same \
             on screen at every choice",
        ))),
        only_when("tsr_quality", "off", live(number(
            "render_scale",
            "Render Scale",
            "Quality",
            (0.25, 1.0, 0.05),
            0.75,
            "The share of the display's width and height drawn while Upscaling is off, stretched to \
             fit. 0.75 draws about half the pixels; lower is faster and blurrier. Unused while \
             Upscaling is on",
        ))),
        advanced(only_when("tsr_quality", UPSCALING, live(number(
            "upscale_texture_sharpening",
            "Texture Sharpening",
            "Upscaling",
            (0.0, 2.0, 0.05),
            1.0,
            "How much finer textures are read when frames are drawn small. 1 keeps the detail the \
             display's resolution would show, 0 reads them as blurry as the small frame. Above 1 is \
             sharper still and can shimmer while moving. Costs a little texture memory traffic",
        )))),
        advanced(only_when("tsr_quality", UPSCALING, live(number(
            "upscale_history_frames",
            "History Length (Still)",
            "Upscaling",
            (8.0, 128.0, 1.0),
            64.0,
            "How many frames build up the picture where nothing moves. More is smoother and more \
             detailed; fewer reacts sooner to a changed light. No cost either way",
        )))),
        advanced(only_when("tsr_quality", UPSCALING, live(number(
            "upscale_moving_history_frames",
            "History Length (Moving)",
            "Upscaling",
            (1.0, 32.0, 1.0),
            2.0,
            "How many frames build up the picture where things move. More is calmer in motion, but \
             blurs fine detail and can leave trails; fewer is sharper and noisier. No cost either way",
        )))),
        advanced(only_when("tsr_quality", UPSCALING, live(number(
            "upscale_filter_width",
            "Reconstruction Filter Width",
            "Upscaling",
            (0.25, 0.8, 0.01),
            0.4,
            "How wide, in display pixels, each drawn sample is spread over the picture. Narrower is \
             sharper and shows more jagged edges, wider is softer. No cost either way",
        )))),
        advanced(only_when("tsr_quality", UPSCALING, live(number(
            "upscale_sharpening",
            "Upscaling Sharpening",
            "Upscaling",
            (0.0, 1.0, 0.05),
            1.0,
            "How much the resolved picture is sharpened: 1 the full amount, 0 none. No cost either \
             way",
        )))),
        live(number(
            "camera_fov_y_degrees",
            "Viewport Field of View",
            "Quality",
            (20.0, 120.0, 1.0),
            45.0,
            "Vertical field of view of the editor's level viewport, in degrees (a game's cameras have their own). \
             60 matches the forest reference implementations",
        )),
        pick(
            "render_mode",
            "Render Mode",
            "Quality",
            &[
                choice("deferred", "Deferred"),
                choice("forward_opaque", "Forward Opaque"),
                choice("forward_only", "Forward Only"),
            ],
            "deferred",
            "Renderer path",
        ),
        following(quality_preset!(Text: "low", "medium", "high", "ultra"), pick(
            "motion_blur_quality",
            "Motion Blur Quality",
            "Quality",
            &[
                choice("off", "Off"),
                choice("low", "Low"),
                choice("medium", "Medium"),
                choice("high", "High"),
                choice("ultra", "Ultra"),
            ],
            "high",
            "Samples along each pixel's motion where a camera has motion blur on: up to 6, 10, 
             16 or 32. Off removes it for every camera",
        )),
        toggle(
            "environment_reflections",
            "Environment Reflections",
            "Reflections",
            true,
            "Environment cubemap specular, the base reflection layer (metals are black without it)",
        ),
        toggle(
            "screen_space_reflections",
            "Screen Space Reflections",
            "Reflections",
            false,
            "Screen-space reflections",
        ),
        toggle(
            "planar_reflections",
            "Planar Reflections",
            "Reflections",
            false,
            "Render authored planar reflection surfaces",
        ),
        following(quality_preset!(Number: 1.0, 1.0, 2.0, 3.0), integer(
            "capture_depth",
            "Capture Depth",
            "Reflections",
            (1, 4),
            2,
            "How deep captures nest (a water reflection, a mirror): 2 lets a reflection show              another; past it a surface shows its fallback",
        )),
        integer(
            "max_captures",
            "Captures per Frame",
            "Reflections",
            (1, 64),
            16,
            "The most captures a frame renders, all depths together; each renders the scene              again",
        ),
        color(
            "background_color",
            "Background Color",
            "Output",
            [0.0, 0.0, 0.0, 1.0],
            "Colour behind the scene where no sky is drawn",
        ),
        pick(
            "perf_overlay",
            "Performance Overlay",
            "Advanced",
            &[
                choice("disabled", "Off"),
                choice("pass_overdraw", "Pass Overdraw"),
                choice("shader_complexity", "Shader Complexity"),
                choice("tile_light_count", "Tile Light Count"),
                choice("pass_output", "Pass Output"),
            ],
            "disabled",
            "Overlay drawn over the image",
        ),
        live(toggle(
            "gpu_pass_stepping",
            "GPU Pass Stepping (Slow Diagnostic)",
            "Advanced",
            false,
            "For GPU timeouts and driver resets only: submits and waits for every render pass \
             on its own and names the slow ones in the log. A frame then takes far longer than \
             its passes add up to, so frame rate and GPU time are not the scene's. Turn it off \
             when done",
        )),
        live(toggle(
            "split_gpu_submissions",
            "Split GPU Submissions",
            "Advanced",
            false,
            "Send each frame to the GPU pass by pass, without waiting, instead of all at once. For \
             scenes so heavy that the system resets the graphics driver (very many separate cut-out \
             objects): the frame stays as slow and looks the same, but no single piece of work is as \
             long. Costs some CPU time",
        )),
        live(integer(
            "encode_workers",
            "Encoder Finish Threads",
            "CPU Frame",
            (1, 16),
            8,
            "Threads that finish the frame's command encoders while the render thread records, \
             never more than the cores less one. The image does not depend on it",
        )),
        live(integer(
            "finish_segment_budget_us",
            "Encoder Segment Budget (microseconds)",
            "CPU Frame",
            (0, 5000),
            100,
            "Pass recording time after which the graphics encoder is cut into a new segment to \
             finish on another thread; 0 cuts at every pass. The image does not depend on it",
        )),
        live(toggle(
            "skip_unchanged_work",
            "Skip Unchanged Work",
            "CPU Frame",
            true,
            "Reuse resolved project settings and per-renderer content state while nothing they are \
             made of changed",
        )),
        live(integer(
            "frames_in_flight",
            "Frames in Flight",
            "CPU Frame",
            (1, 3),
            2,
            "Frames of one renderer the GPU may still be working on when the next starts. 3 can \
             hide an uneven frame and adds a frame of latency; 1 is the least latency",
        )),
    ],
};

/// Ambient occlusion: the screen-space term that darkens the indirect light
/// of creases, contacts and clumps finer than the indirect diffuse resolves
/// (`helio-pass-gtao`).
pub static AMBIENT_OCCLUSION: Group = Group {
    key: "ambient_occlusion",
    title: "Ambient Occlusion",
    description: "Screen-space occlusion of the indirect light (horizon-based, at half resolution)",
    settings: &[
        following(quality_preset!(Text: "low", "medium", "high", "ultra"), pick(
            "quality",
            "Quality",
            "Quality",
            &[
                choice("off", "Off"),
                choice("low", "Low"),
                choice("medium", "Medium"),
                choice("high", "High"),
                choice("ultra", "Ultra"),
            ],
            "medium",
            "Slices and steps of the horizon search a frame: 1x4, 2x6, 3x8 or 4x12 (the temporal \
             filter accumulates the rest). Off builds no pass",
        )),
        number(
            "radius",
            "Radius",
            "Quality",
            (0.1, 4.0, 0.05),
            0.5,
            "How far from a surface (metres) a surface occludes it. Capped by what the indirect \
             diffuse already resolves, so no occluder darkens a surface twice",
        ),
        number(
            "intensity",
            "Intensity",
            "Quality",
            (0.0, 2.0, 0.05),
            1.0,
            "The exponent of the visibility: 1 is the horizon integral as it is, 0 none, more darker",
        ),
    ],
};

/// The frame's denoiser (`helio-pass-denoise`): the sun's visibility, the
/// indirect diffuse and the traced reflections go through it.
pub static DENOISE: Group = Group {
    key: "denoise",
    title: "Denoiser",
    description: "The frame's denoiser: temporal accumulation through the frame's history, a wide \
                  reconstruction where history is short, a spatial stage stopped by geometry",
    settings: &[
        number(
            "max_history",
            "Denoiser History",
            "Denoiser",
            (4.0, 128.0, 1.0),
            32.0,
            "The most frames of history a pixel keeps: more is less noise, and more lag where the \
             light changes without its producer saying so",
        ),
        following(quality_preset!(Number: 1.0, 1.0, 2.0, 2.0), integer(
            "visibility_passes",
            "Shadow Filter Passes",
            "Denoiser",
            (1, 2),
            2,
            "How often a traced shadow's penumbra is filtered across the screen a frame: 1 saves \
             the second pass and leaves more grain in soft shadows (GPU time: the scope \
             `Denoise <signal>: spatial` of the shadows' signal)",
        )),
        number(
            "reflection_roughness",
            "Reflection Filter Roughness Limit",
            "Denoiser",
            (0.1, 1.0, 0.05),
            1.0,
            "The roughest surface whose traced reflection is filtered; rougher ones show the GI \
             probes' light. At the Reflection Roughness Limit or above it nothing that shows is \
             lost but the light a neighbour past the limit lent (GPU time: `DenoiseRadiance`)",
        ),
    ],
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_runs_choices_are_text_the_settings_take() {
        static GROUP: Group = Group {
            key: "test",
            title: "",
            description: "",
            settings: &[
                live(toggle("on", "", "", true, "")),
                live(integer("count", "", "", (0, 100), 4, "")),
                live(pick("mode", "", "", &[choice("a", "A"), choice("b", "B")], "a", "")),
            ],
        };
        let chosen = GROUP.choices(|key| match key {
            "on" => Some("false".into()),
            "count" => Some("250".into()),
            "mode" => Some("b".into()),
            _ => None,
        });
        assert_eq!(
            chosen,
            vec![
                ("on", Value::Bool(false)),
                ("count", Value::Number(100.0)),
                ("mode", Value::Text(Cow::Borrowed("b"))),
            ]
        );
        assert_eq!(
            GROUP.choices(|key| (key == "on").then(|| "1".into())),
            vec![("on", Value::Bool(true))]
        );
        assert!(GROUP.choices(|_| None).is_empty());
        let refused =
            std::panic::catch_unwind(|| GROUP.choices(|key| (key == "mode").then(|| "c".into())));
        assert!(refused.is_err());
    }

    #[test]
    fn defaults_are_accepted_by_their_settings() {
        for group in GROUPS {
            for s in group.settings {
                assert_eq!(
                    s.accept(s.default.clone()).as_ref(),
                    Some(&s.default),
                    "{}.{}",
                    group.key,
                    s.key
                );
            }
            let keys: std::collections::HashSet<_> = group.settings.iter().map(|s| s.key).collect();
            assert_eq!(
                keys.len(),
                group.settings.len(),
                "duplicate key in {}",
                group.key
            );
        }
    }

    #[test]
    fn host_values_are_clamped_parsed_or_dropped() {
        let r = RENDERER.resolve(|key| match key {
            "render_scale" => Some(Value::Number(4.0)),
            "render_mode" => Some(Value::Text("bogus".into())),
            "planar_reflections" => Some(Value::Number(1.0)),
            _ => None,
        });
        assert_eq!(r.number("render_scale"), 1.0);
        assert_eq!(r.text("render_mode"), "deferred");
        assert!(r.bool("planar_reflections"));
    }

    /// The upscaling's sharpening is all of it unless turned down, and turns
    /// down to none.
    #[test]
    fn the_upscaling_sharpening_defaults_to_all_and_reaches_none() {
        assert_eq!(RENDERER.defaults().number("upscale_sharpening"), 1.0);
        let off = RENDERER.resolve(|key| (key == "upscale_sharpening").then_some(Value::Number(-1.0)));
        assert_eq!(off.number("upscale_sharpening"), 0.0);
    }

    #[test]
    fn live_settings_do_not_rebuild() {
        let a = RENDERER.defaults();
        let b = RENDERER.resolve(|key| (key == "render_scale").then_some(Value::Number(0.5)));
        let c = RENDERER.resolve(|key| (key == "planar_reflections").then_some(Value::Bool(true)));
        assert!(a.same_graph(&b));
        assert!(!a.same_graph(&c));
    }

    #[test]
    fn a_rebuild_names_the_settings_that_caused_it() {
        let a = RENDERER.defaults();
        let both = RENDERER.resolve(|key| match key {
            "render_scale" => Some(Value::Number(0.5)),
            "planar_reflections" => Some(Value::Bool(true)),
            _ => None,
        });
        assert_eq!(a.rebuild_changes(&both).collect::<Vec<_>>(), ["planar_reflections"]);
        assert_eq!(a.rebuild_changes(&a).count(), 0);
    }
}
