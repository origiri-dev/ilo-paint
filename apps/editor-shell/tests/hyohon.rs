//! Specimen suite for `laminis-editor-shell` via `origiri-hyohon`.
//!
//! - `HYOHON_UPDATE=1` updates golden frames in `tests/specimens/`.
//! - `HYOHON_UPDATE_BASELINE=1` updates `tests/hyohon.baseline`.

use std::path::PathBuf;

use origiri::NamedColorToken;
use origiri_hyohon::{Condition, Hyohon, Interaction, Matrix, Scale, Stage, Value, observe};
use origiri_theme::ThemeSettings;
use slint::{Brush, Color};

struct OrigiriTheme {
    variant: &'static str,
}

impl OrigiriTheme {
    fn light_and_dark() -> [OrigiriTheme; 2] {
        [
            OrigiriTheme { variant: "dark" },
            OrigiriTheme { variant: "light" },
        ]
    }
}

impl Condition for OrigiriTheme {
    fn label(&self) -> String {
        self.variant.to_string()
    }

    fn prepare(&self, stage: &mut Stage) -> Result<(), String> {
        let settings = ThemeSettings {
            variant: self.variant.to_string(),
            ..ThemeSettings::default()
        };
        let resolved = origiri_theme::resolve(&settings);
        let to_color = |rgba: origiri_theme::Rgba| {
            Color::from_argb_u8(rgba.a, rgba.r, rgba.g, rgba.b)
        };
        let brush = |rgba| Value::Brush(Brush::SolidColor(to_color(rgba)));
        for (name, token) in origiri::color_tokens_by_name!(resolved.colors) {
            let value = match token {
                NamedColorToken::Color(rgba) => brush(rgba),
                NamedColorToken::Ground(colors) => Value::Struct(
                    colors
                        .into_iter()
                        .map(|(field, rgba)| (field, brush(rgba)))
                        .collect(),
                ),
            };
            stage.set_global("Tokens", &name, value)?;
        }
        stage.set_global(
            "Tokens",
            "corner-radius",
            Value::Number(f64::from(resolved.shape.corner_radius_px)),
        )?;
        stage.set_global(
            "Tokens",
            "border-width",
            Value::Number(f64::from(resolved.shape.border_width_px)),
        )?;
        stage.set_global(
            "Tokens",
            "spacing-small",
            Value::Number(f64::from(resolved.spacing.small_px)),
        )?;
        stage.set_global(
            "Tokens",
            "spacing-medium",
            Value::Number(f64::from(resolved.spacing.medium_px)),
        )?;
        stage.set_global(
            "Tokens",
            "spacing-large",
            Value::Number(f64::from(resolved.spacing.large_px)),
        )?;
        Ok(())
    }
}

#[test]
fn shell_specimens() {
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    let library_paths = origiri_build::library_paths();

    Hyohon::new(workspace_root)
        .library_paths(library_paths)
        .specimens("apps/editor-shell/specimens")
        .conditions(
            Matrix::new()
                .axis(OrigiriTheme::light_and_dark())
                .axis(Scale::of([1.0, 1.5])),
        )
        .probes(Interaction::all())
        .observe_all(observe::Standard::default())
        .golden(
            "apps/editor-shell/tests/specimens",
            env!("CARGO_TARGET_TMPDIR"),
        )
        .baseline("apps/editor-shell/tests/hyohon.baseline")
        .run()
        .assert_clean();
}
