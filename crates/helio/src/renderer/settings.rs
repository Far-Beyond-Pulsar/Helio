//! The renderer's host settings ([`helio_settings::RENDERER`]) read into a
//! [`RendererConfig`].

use helio_settings::Resolved;

use super::{PerfOverlayMode, RenderMode, RendererConfig};

impl RendererConfig {
    /// The config with a host's [`helio_settings::RENDERER`] values. The
    /// temporal preset is the host's to apply ([`TsrQuality::of`](super::TsrQuality::of)): this sets
    /// the render scale it uses while TSR is off.
    pub fn with_settings(mut self, settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &helio_settings::RENDERER));
        let f = |key| settings.number(key) as f32;
        self.render_scale = f("render_scale").clamp(0.25, 1.0);
        self.render_mode = match settings.text("render_mode") {
            "forward_opaque" => RenderMode::ForwardOpaque,
            "forward_only" => RenderMode::ForwardOnly,
            _ => RenderMode::Deferred,
        };
        self.motion_blur = helio_pass_postprocess::MotionBlurQuality {
            max_samples: match settings.text("motion_blur_quality") {
                "off" => 0,
                "low" => 6,
                "medium" => 10,
                "ultra" => 32,
                _ => 16,
            },
        };
        self.enable_environment_reflections = settings.bool("environment_reflections");
        self.enable_ssr = settings.bool("screen_space_reflections");
        self.enable_planar_reflections = settings.bool("planar_reflections");
        self.views = helio_core::ViewBudget {
            max_depth: settings.number("capture_depth") as u32,
            max_views: settings.number("max_captures") as u32,
        };
        self.background_color = settings.color("background_color");
        self.perf_overlay_mode = match settings.text("perf_overlay") {
            "pass_overdraw" => PerfOverlayMode::PassOverdraw,
            "shader_complexity" => PerfOverlayMode::ShaderComplexity,
            "tile_light_count" => PerfOverlayMode::TileLightCount,
            "pass_output" => PerfOverlayMode::PassOutput,
            _ => PerfOverlayMode::Disabled,
        };
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_settings_are_the_default_config() {
        let config = || RendererConfig::new(640, 360, wgpu::TextureFormat::Rgba8Unorm);
        let configured = config().with_settings(&helio_settings::RENDERER.defaults());
        assert_eq!(format!("{configured:?}"), format!("{:?}", config()));
    }

    #[test]
    fn every_choice_maps() {
        for setting in helio_settings::RENDERER.settings {
            let helio_settings::Kind::Choice(options) = setting.kind else {
                continue;
            };
            for option in options {
                let settings = helio_settings::RENDERER.resolve(|key| {
                    (key == setting.key).then(|| helio_settings::Value::Text(option.value.into()))
                });
                assert_eq!(settings.text(setting.key), option.value);
                // Only the default option may land on the default config.
                let configured = RendererConfig::new(8, 8, wgpu::TextureFormat::Rgba8Unorm)
                    .with_settings(&settings);
                let default = RendererConfig::new(8, 8, wgpu::TextureFormat::Rgba8Unorm);
                let is_default =
                    setting.default == helio_settings::Value::Text(option.value.into());
                let unchanged = format!("{configured:?}") == format!("{default:?}");
                // `tsr_quality` is applied by the host, not the config, and
                // the quality preset by the settings that follow it.
                if !["tsr_quality", helio_settings::QUALITY_PRESET].contains(&setting.key) {
                    assert_eq!(unchanged, is_default, "{} = {}", setting.key, option.value);
                }
            }
        }
    }
}
