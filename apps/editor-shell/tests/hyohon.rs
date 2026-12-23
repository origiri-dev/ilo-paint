//! Specimen suite for `laminis-editor-shell` via `origiri-hyohon`.
//!
//! - `HYOHON_UPDATE=1` updates golden frames in `tests/specimens/`.
//! - `HYOHON_UPDATE_BASELINE=1` updates `tests/hyohon.baseline`.

use std::path::PathBuf;

use origiri_appearance::NamedToken;
use origiri_hyohon::{Condition, Hyohon, Interaction, Matrix, Scale, Stage, Value, observe};
use origiri_theme::{Environment, Mode, ThemeSettings};
use slint::{Brush, Color};

/// The default Origiri look in one mode, pushed onto the specimen's exported
/// `Tokens`.
struct OrigiriTheme {
    mode: Mode,
}

impl OrigiriTheme {
    fn light_and_dark() -> [OrigiriTheme; 2] {
        [
            OrigiriTheme { mode: Mode::Dark },
            OrigiriTheme { mode: Mode::Light },
        ]
    }
}

impl Condition for OrigiriTheme {
    /// Names the golden files (`@dark`, `@light`).
    fn label(&self) -> String {
        match self.mode {
            Mode::Dark => "dark",
            Mode::Light => "light",
            Mode::System => "system",
        }
        .to_string()
    }

    fn prepare(&self, stage: &mut Stage) -> Result<(), String> {
        let settings = ThemeSettings {
            mode: self.mode,
            ..ThemeSettings::default()
        };
        let resolved = origiri_theme::resolve(&settings, &Environment::default());
        for (name, token) in origiri_appearance::named_tokens(&resolved) {
            stage.set_global("Tokens", &name, token_value(token))?;
        }
        Ok(())
    }
}

/// A named token as the value a specimen stage takes.
fn token_value(token: NamedToken) -> Value {
    let brush = |rgba: origiri_theme::Rgba| {
        Value::Brush(Brush::SolidColor(Color::from_argb_u8(
            rgba.a, rgba.r, rgba.g, rgba.b,
        )))
    };
    match token {
        NamedToken::Color(rgba) => brush(rgba),
        NamedToken::Ground(colors) => Value::Struct(
            colors
                .into_iter()
                .map(|(field, rgba)| (field, brush(rgba)))
                .collect(),
        ),
        NamedToken::Number(value) => Value::Number(value),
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
