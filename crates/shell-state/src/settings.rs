//! What the user chose for IloPaint as a whole, kept in `settings.json`.

use std::path::Path;

use origiri_settings::ThemeChoice;
use serde::{Deserialize, Serialize};

/// What a new canvas is like unless the user says otherwise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NewCanvas {
    pub width: u32,
    pub height: u32,
    pub dpi: u32,
    /// Tags of laminis' `CanvasBackground`, `BlendSpace` and `Precision`.
    pub background: String,
    pub blend_space: String,
    pub precision: String,
}

impl Default for NewCanvas {
    fn default() -> Self {
        Self {
            width: 2048,
            height: 2048,
            dpi: 350,
            background: "white".into(),
            blend_space: "srgb".into(),
            precision: "u8".into(),
        }
    }
}

/// How a grid of colors is laid out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorGridLayout {
    /// "columns" or "size": which of the two below decides.
    pub by: String,
    /// How many colors are side by side.
    pub columns: u32,
    /// How large a color is at least, in pixels.
    pub size: u32,
}

impl Default for ColorGridLayout {
    fn default() -> Self {
        Self {
            by: "size".into(),
            columns: 8,
            size: 24,
        }
    }
}

impl ColorGridLayout {
    fn in_range(mut self) -> Self {
        if self.by != "columns" {
            self.by = "size".into();
        }
        self.columns = self.columns.clamp(1, 32);
        self.size = self.size.clamp(12, 96);
        self
    }
}

/// IloPaint's settings. What a file leaves out is the default, and so is
/// every number out of its range.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub theme: ThemeChoice,
    pub new_canvas: NewCanvas,
    /// How often unsaved work is kept for recovery after a crash.
    pub autosave_minutes: u32,
    pub palette_grid: ColorGridLayout,
    pub history_grid: ColorGridLayout,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            theme: ThemeChoice::default(),
            new_canvas: NewCanvas::default(),
            autosave_minutes: 1,
            palette_grid: ColorGridLayout::default(),
            history_grid: ColorGridLayout::default(),
        }
    }
}

impl Settings {
    /// The settings stored at `path`; the defaults where there are none.
    pub fn load_from_file(path: &Path) -> Self {
        let stored = std::fs::read_to_string(path).ok();
        let settings: Self = stored
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
        settings.in_range()
    }

    pub fn save_to_file(&self, path: &Path) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        std::fs::write(path, json)
    }

    /// With every number brought into the range it can have.
    pub fn in_range(mut self) -> Self {
        let canvas = &mut self.new_canvas;
        canvas.width = canvas.width.clamp(256, 8192);
        canvas.height = canvas.height.clamp(256, 8192);
        canvas.dpi = canvas.dpi.clamp(72, 600);
        self.autosave_minutes = self.autosave_minutes.clamp(1, 60);
        self.palette_grid = self.palette_grid.in_range();
        self.history_grid = self.history_grid.in_range();
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_survive_a_file_and_a_broken_one_means_the_defaults() {
        let path = std::env::temp_dir().join(format!("ilo-settings-{}.json", std::process::id()));
        let mut settings = Settings::default();
        settings.theme.fixed = "blender/dark".into();
        settings.new_canvas.precision = "f16".into();
        settings.autosave_minutes = 5;
        settings.history_grid = ColorGridLayout { by: "columns".into(), columns: 6, size: 40 };
        settings.save_to_file(&path).unwrap();
        assert_eq!(Settings::load_from_file(&path), settings);

        std::fs::write(&path, r#"{ "new_canvas": { "width": 1 }, "autosave_minutes": 0, "palette_grid": { "by": "x", "columns": 0 } }"#).unwrap();
        let read = Settings::load_from_file(&path);
        assert_eq!((read.new_canvas.width, read.new_canvas.height), (256, 2048));
        assert_eq!(read.autosave_minutes, 1);
        assert_eq!((read.palette_grid.by.as_str(), read.palette_grid.columns), ("size", 1));

        std::fs::write(&path, "not json").unwrap();
        assert_eq!(Settings::load_from_file(&path), Settings::default());
        std::fs::remove_file(&path).unwrap();
    }
}
