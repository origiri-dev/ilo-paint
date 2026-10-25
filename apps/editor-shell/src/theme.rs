//! Native OS theme resolution and live-watch glue between `origiri-theme`
//! and Slint's shared `Tokens` global (`@origiri/tokens.slint`).

use origiri_theme::os::{ColorScheme, OsTheme, Watch};
use origiri_theme::{ResolvedTheme, Rgba, ThemeSettings};
use slint::{Color, ComponentHandle};

use crate::{AppWindow, Tokens};

fn to_slint_color(rgba: Rgba) -> Color {
    Color::from_argb_u8(rgba.a, rgba.r, rgba.g, rgba.b)
}

/// Builds `ThemeSettings` that follow the current OS appearance (dark/light
/// preference, system accent color, and full desktop palette when available).
pub fn settings_from_os(os: &OsTheme) -> ThemeSettings {
    let variant = match os.color_scheme {
        ColorScheme::Dark => "dark",
        ColorScheme::Light => "light",
    };
    ThemeSettings {
        variant: variant.to_string(),
        accent: os.accent,
        preset_override: os.full_palette,
        ..ThemeSettings::default()
    }
}

/// Pushes a resolved `origiri-theme` onto the window's `Tokens` global.
pub fn apply_resolved(app: &AppWindow, theme: &ResolvedTheme) {
    let tokens = app.global::<Tokens>();

    origiri::push_color_tokens!(&tokens, theme.colors, to_slint_color);

    tokens.set_corner_radius(theme.shape.corner_radius_px);
    tokens.set_border_width(theme.shape.border_width_px);

    tokens.set_spacing_small(theme.spacing.small_px);
    tokens.set_spacing_medium(theme.spacing.medium_px);
    tokens.set_spacing_large(theme.spacing.large_px);

    tokens.set_anim_very_short(theme.animation.very_short_ms);
    tokens.set_anim_short(theme.animation.short_ms);
    tokens.set_anim_long(theme.animation.long_ms);
    tokens.set_anim_very_long(theme.animation.very_long_ms);
}

/// Resolves `settings` and applies them to the window.
pub fn apply_settings(app: &AppWindow, settings: &ThemeSettings) {
    apply_resolved(app, &origiri_theme::resolve(settings));
}

/// Detects the current OS appearance and applies it as the Native theme.
pub fn apply_native(app: &AppWindow) {
    let os = origiri_theme::os::detect();
    apply_settings(app, &settings_from_os(&os));
}

/// Starts watching OS appearance changes and reapplies the Native theme on the
/// Slint event loop while the returned `Watch` handle is kept alive.
pub fn watch_native(app: &AppWindow) -> Option<Watch> {
    let app_weak = app.as_weak();
    match origiri_theme::os::watch(move |os| {
        let weak = app_weak.clone();
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = weak.upgrade() {
                apply_settings(&app, &settings_from_os(&os));
            }
        });
    }) {
        Ok(watch) => Some(watch),
        Err(err) => {
            eprintln!("[laminis] OS theme watcher unavailable ({err})");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use origiri_theme::palette::RgbColor;

    #[test]
    fn settings_from_os_maps_scheme_and_accent() {
        let dark = OsTheme {
            color_scheme: ColorScheme::Dark,
            accent: Some(RgbColor::new(0x33, 0x99, 0xff)),
            full_palette: None,
        };
        let dark_settings = settings_from_os(&dark);
        assert_eq!(dark_settings.variant, "dark");
        assert_eq!(dark_settings.accent, dark.accent);

        let light = OsTheme {
            color_scheme: ColorScheme::Light,
            accent: None,
            full_palette: None,
        };
        let light_settings = settings_from_os(&light);
        assert_eq!(light_settings.variant, "light");
        assert_eq!(light_settings.accent, None);
    }
}
