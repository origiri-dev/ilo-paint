//! The installer's binding to `origiri-appearance` and the theme it shows.

use origiri_theme::{Accent, BorderWidth, Look, ThemeSettings};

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

/// What the system shows, with its accent, without borders.
pub fn native() -> ThemeSettings {
    ThemeSettings {
        look: Look::System,
        accent: Accent::System,
        border_width: Some(BorderWidth::Disabled),
        ..ThemeSettings::default()
    }
}
