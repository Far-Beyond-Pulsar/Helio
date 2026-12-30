//! The status screen's design tokens: the neutral surfaces of the editor's
//! default dark theme, with red kept for what failed and blue for progress.
//! Colours are sRGB, as designed; the shader converts for an sRGB target.

use crate::content::Severity;

/// `#rrggbb` and an alpha, as the four floats the shader takes.
pub const fn rgba(hex: u32, alpha: f32) -> [f32; 4] {
    [
        ((hex >> 16) & 0xff) as f32 / 255.0,
        ((hex >> 8) & 0xff) as f32 / 255.0,
        (hex & 0xff) as f32 / 255.0,
        alpha,
    ]
}

/// The field around the card; the alpha is how dark the vignette gets.
pub const VOID: [f32; 4] = rgba(0x0a0a0a, 0.35);
/// The contact shadow under the card.
pub const SHADOW: [f32; 4] = rgba(0x000000, 0.45);
/// The card's surface.
pub const PANEL: [f32; 4] = rgba(0x171717, 1.0);
/// The card's 1px border.
pub const EDGE: [f32; 4] = rgba(0x2e2e2e, 1.0);
/// The inset rim light on the card's top edge.
pub const RIM: [f32; 4] = rgba(0xffffff, 0.04);
/// The line along the top of a failure's card; none otherwise.
pub const ACCENT_ALERT: [f32; 4] = rgba(0xef4444, 1.0);
pub const ACCENT_NONE: [f32; 4] = rgba(0xef4444, 0.0);
/// The border of a code chip in the hint.
pub const CHIP_BORDER: [f32; 4] = rgba(0x404040, 1.0);
/// The fill of a code chip in a detail, and in the hint.
pub const CHIP_FILL: [f32; 4] = rgba(0x262626, 1.0);
pub const CHIP_FILL_HINT: [f32; 4] = rgba(0x262626, 1.0);
/// The rule after the section label, and the divider over the hint.
pub const RULE_FADE: [f32; 4] = rgba(0x404040, 1.0);
pub const RULE: [f32; 4] = rgba(0x262626, 1.0);
/// The progress bar's track and fill.
pub const TRACK: [f32; 4] = rgba(0x2e2e2e, 1.0);
pub const FILL: [f32; 4] = rgba(0x3b82f6, 1.0);

/// What a player sees while the pipeline builds: the field, the bar's track and
/// the bar. Opaque, as this pass blends in display space and an interface
/// drawn to an sRGB target in linear: 14% and 90% white look like this there.
pub const PLAYER_FIELD: [f32; 4] = rgba(0x050506, 1.0);
pub const PLAYER_TRACK: [f32; 4] = rgba(0x6a6a6a, 1.0);
pub const PLAYER_BAR: [f32; 4] = rgba(0xf3f3f3, 1.0);

pub const INK: [f32; 4] = rgba(0xe5e5e5, 1.0);
pub const INK_SOFT: [f32; 4] = rgba(0xa3a3a3, 1.0);
pub const INK_DIM: [f32; 4] = rgba(0x808080, 1.0);
pub const TITLE: [f32; 4] = rgba(0xfafafa, 1.0);
pub const ERR: [f32; 4] = rgba(0xef4444, 1.0);
pub const WARN: [f32; 4] = rgba(0xeab308, 1.0);
pub const NOTE: [f32; 4] = rgba(0x8a8a8a, 1.0);

/// The icon: the alert ring and mark, and the idle dashed ring and dash.
pub const ICON_RING_ALERT: [f32; 4] = rgba(0xef4444, 1.0);
pub const ICON_INK_ALERT: [f32; 4] = rgba(0xef4444, 1.0);
pub const ICON_RING_IDLE: [f32; 4] = rgba(0x737373, 1.0);
pub const ICON_INK_IDLE: [f32; 4] = rgba(0xa3a3a3, 1.0);

/// The colour of a detail's severity mark.
pub const fn severity(severity: Severity) -> [f32; 4] {
    match severity {
        Severity::Error => ERR,
        Severity::Warning => WARN,
        Severity::Note => NOTE,
    }
}
