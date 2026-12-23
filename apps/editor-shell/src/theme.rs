//! IloPaint's binding to `origiri-appearance` and the theme it shows.

use origiri_theme::{Accent, Look, Mode, ThemeSettings};

use crate::Tokens;

origiri_appearance::bind_tokens!(pub Theme = Tokens);

/// IloPaint's theme state, shown on its windows.
pub type Appearance = origiri_appearance::Appearance<Theme>;

/// The platform's own look, following the system's mode and accent.
pub fn native() -> ThemeSettings {
    ThemeSettings {
        look: Look::Native,
        mode: Mode::System,
        accent: Accent::System,
        ..ThemeSettings::default()
    }
}
