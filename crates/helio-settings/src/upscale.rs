//! The share of the display's resolution frames render at, by the upscaling
//! settings of [`RENDERER`](crate::RENDERER).

use std::time::Duration;

use crate::Resolved;

/// The upscaling presets, the choices of `tsr_quality` under which frames
/// resolve temporally: the share of the display's resolution they render at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TsrQuality {
    /// [`Self::Balanced`] on any scene and at any size. Where that would miss
    /// 60 frames a second ([`Self::AUTOMATIC_FRAME`]) the renderer goes down,
    /// to half at the lowest, whatever the GPU is called: a small chip draws
    /// fewer pixels, and a fast one never gives any up for a faster display.
    Automatic,
    /// A third of the resolution on each axis: a ninth of the pixels. For a
    /// large display, or a frame rate the GPU does not reach otherwise: what a
    /// move uncovers takes longest to sharpen.
    UltraPerformance,
    /// Half the resolution on each axis: a quarter of the pixels.
    Performance,
    /// Two thirds.
    Balanced,
    /// Three quarters.
    #[default]
    Quality,
    /// The display's: the resolve only anti-aliases.
    Native,
    /// Between half and all of it, as the renderer moves it to keep the GPU
    /// within the host's frame budget (`helio::Renderer::set_frame_budget`).
    Dynamic,
}

impl TsrQuality {
    /// The frame [`Self::Automatic`] gives up pixels for: a 60th of a second.
    /// A display that wants its frames sooner does not make it.
    pub const AUTOMATIC_FRAME: Duration = Duration::from_nanos(1_000_000_000 / 60);

    pub const ALL: [Self; 7] = [
        Self::Automatic,
        Self::UltraPerformance,
        Self::Performance,
        Self::Balanced,
        Self::Quality,
        Self::Native,
        Self::Dynamic,
    ];

    /// Its value of `tsr_quality`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Automatic => "auto",
            Self::UltraPerformance => "ultra_performance",
            Self::Performance => "performance",
            Self::Balanced => "balanced",
            Self::Quality => "quality",
            Self::Native => "native",
            Self::Dynamic => "dynamic",
        }
    }

    /// The preset `rendering` (the values of [`RENDERER`](crate::RENDERER))
    /// asks for: `None` when frames do not resolve temporally.
    pub fn of(rendering: &Resolved) -> Option<Self> {
        match rendering.text("tsr_quality") {
            "off" => None,
            name => Some(
                Self::ALL
                    .into_iter()
                    .find(|quality| quality.name() == name)
                    .unwrap_or(Self::Automatic),
            ),
        }
    }

    /// The render scale (render width over output width); for
    /// [`Self::Automatic`] and [`Self::Dynamic`], the one it starts at.
    pub const fn render_scale(self) -> f32 {
        match self {
            Self::UltraPerformance => 1.0 / 3.0,
            Self::Performance => 0.50,
            Self::Balanced | Self::Automatic | Self::Dynamic => 0.67,
            Self::Quality => 0.75,
            Self::Native => 1.0,
        }
    }
}

/// What `rendering` (the values of [`RENDERER`](crate::RENDERER)) renders at:
/// under `auto` and `dynamic`, what it starts at.
pub fn render_scale(rendering: &Resolved) -> f32 {
    TsrQuality::of(rendering).map_or(
        rendering.number("render_scale") as f32,
        TsrQuality::render_scale,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every choice the setting offers is a preset by its own name, "off"
    /// apart.
    #[test]
    fn every_choice_of_the_setting_is_a_preset() {
        let quality =
            |choice: &'static str| {
                TsrQuality::of(&crate::RENDERER.resolve(|key| {
                    (key == "tsr_quality").then(|| crate::Value::Text(choice.into()))
                }))
            };
        assert_eq!(quality("off"), None);
        let setting = crate::RENDERER
            .settings
            .iter()
            .find(|setting| setting.key == "tsr_quality")
            .expect("the upscaling setting");
        let crate::Kind::Choice(choices) = setting.kind else {
            panic!("the upscaling setting is a choice");
        };
        let choices: Vec<_> = choices.iter().map(|choice| choice.value).collect();
        for preset in TsrQuality::ALL {
            assert_eq!(quality(preset.name()), Some(preset));
            assert!(choices.contains(&preset.name()), "{preset:?}");
        }
        assert_eq!(choices.len(), TsrQuality::ALL.len() + 1);
    }
}
