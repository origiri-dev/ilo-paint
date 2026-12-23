//! The installer's binding to `origiri-appearance` and the theme it shows.

use origiri_theme::{Accent, BorderWidth, Look, Mode, ThemeSettings};

use crate::Tokens;

origiri_appearance::bind_tokens!(pub Theme = Tokens);

/// The installer's theme state, shown on its window.
pub type Appearance = origiri_appearance::Appearance<Theme>;

/// Configures the Slint winit backend before the window is created, so a
/// window material can show through it.
pub fn configure_backend() {
    let _ = slint::BackendSelector::new()
        .with_winit_window_attributes_hook(origiri_appearance::window_attributes)
        .select();
}

/// The platform's own look, following the system's mode and accent,
/// without borders.
pub fn native() -> ThemeSettings {
    ThemeSettings {
        look: Look::Native,
        mode: Mode::System,
        accent: Accent::System,
        border_width: Some(BorderWidth::Disabled),
        ..ThemeSettings::default()
    }
}
