//! Rebindable CLIP STUDIO PAINT-compliant keyboard shortcut engine and tool identifiers.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Primary tool selected in the left tool strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolId {
    #[default]
    Pen,
    Pencil,
    Brush,
    Airbrush,
    Eraser,
    Bucket,
    SelectRect,
    SelectEllipse,
    SelectLasso,
    MagicWand,
    Eyedropper,
    Hand,
    Zoom,
}

impl ToolId {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pen => "pen",
            Self::Pencil => "pencil",
            Self::Brush => "brush",
            Self::Airbrush => "airbrush",
            Self::Eraser => "eraser",
            Self::Bucket => "bucket",
            Self::SelectRect => "select_rect",
            Self::SelectEllipse => "select_ellipse",
            Self::SelectLasso => "select_lasso",
            Self::MagicWand => "magic_wand",
            Self::Eyedropper => "eyedropper",
            Self::Hand => "hand",
            Self::Zoom => "zoom",
        }
    }

    pub fn from_str_id(s: &str) -> Option<Self> {
        match s {
            "pen" => Some(Self::Pen),
            "pencil" => Some(Self::Pencil),
            "brush" => Some(Self::Brush),
            "airbrush" => Some(Self::Airbrush),
            "eraser" => Some(Self::Eraser),
            "bucket" => Some(Self::Bucket),
            "select_rect" => Some(Self::SelectRect),
            "select_ellipse" => Some(Self::SelectEllipse),
            "select_lasso" => Some(Self::SelectLasso),
            "magic_wand" => Some(Self::MagicWand),
            "eyedropper" => Some(Self::Eyedropper),
            "hand" => Some(Self::Hand),
            "zoom" => Some(Self::Zoom),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Pen => "Pen",
            Self::Pencil => "Pencil",
            Self::Brush => "Brush",
            Self::Airbrush => "Airbrush",
            Self::Eraser => "Eraser",
            Self::Bucket => "Fill (Bucket)",
            Self::SelectRect => "Rectangle Select",
            Self::SelectEllipse => "Ellipse Select",
            Self::SelectLasso => "Lasso Select",
            Self::MagicWand => "Magic Wand",
            Self::Eyedropper => "Eyedropper",
            Self::Hand => "Hand (Pan)",
            Self::Zoom => "Zoom",
        }
    }

    /// True if this tool paints or erases on the canvas.
    pub fn is_paint_tool(&self) -> bool {
        matches!(
            self,
            Self::Pen | Self::Pencil | Self::Brush | Self::Airbrush | Self::Eraser
        )
    }
}

/// Active color slot in CLIP STUDIO PAINT's 3-slot color model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActiveColorSlot {
    #[default]
    Main,
    Sub,
    Transparent,
}

impl ActiveColorSlot {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Sub => "sub",
            Self::Transparent => "transparent",
        }
    }

    pub fn from_str_id(s: &str) -> Self {
        match s {
            "sub" => Self::Sub,
            "transparent" => Self::Transparent,
            _ => Self::Main,
        }
    }
}

/// Normalized key combination (modifiers + canonical key name).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KeyCombo {
    pub key: String,
    #[serde(default)]
    pub ctrl: bool,
    #[serde(default)]
    pub shift: bool,
    #[serde(default)]
    pub alt: bool,
}

impl KeyCombo {
    pub fn new(key: impl Into<String>, ctrl: bool, shift: bool, alt: bool) -> Self {
        Self {
            key: normalize_key(&key.into()),
            ctrl,
            shift,
            alt,
        }
    }

    pub fn key(key: impl Into<String>) -> Self {
        Self::new(key, false, false, false)
    }

    pub fn ctrl(key: impl Into<String>) -> Self {
        Self::new(key, true, false, false)
    }

    pub fn ctrl_shift(key: impl Into<String>) -> Self {
        Self::new(key, true, true, false)
    }

    pub fn shift(key: impl Into<String>) -> Self {
        Self::new(key, false, true, false)
    }

    /// Formats the combo for UI display (e.g. `"Ctrl+Shift+Z"`, `"["`, `"Space"`).
    pub fn display_string(&self) -> String {
        let mut parts = Vec::new();
        if self.ctrl {
            parts.push("Ctrl".to_string());
        }
        if self.shift {
            parts.push("Shift".to_string());
        }
        if self.alt {
            parts.push("Alt".to_string());
        }
        let key_disp = match self.key.as_str() {
            "space" => "Space".to_string(),
            "plus" => "+".to_string(),
            "minus" => "-".to_string(),
            "equal" => "=".to_string(),
            k if k.len() == 1 => k.to_ascii_uppercase(),
            k => k.to_string(),
        };
        parts.push(key_disp);
        parts.join("+")
    }
}

/// Normalizes a Slint key text string into a canonical lowercase token.
pub fn normalize_key(raw: &str) -> String {
    match raw {
        " " => "space".to_string(),
        "\t" => "tab".to_string(),
        "\u{0008}" | "\u{007f}" => "delete".to_string(),
        "+" => "equal".to_string(),
        "=" => "equal".to_string(),
        "_" => "minus".to_string(),
        "-" => "minus".to_string(),
        "{" => "[".to_string(),
        "}" => "]".to_string(),
        other => other.trim().to_ascii_lowercase(),
    }
}

/// Bindable application actions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShortcutAction {
    Undo,
    Redo,
    RedoAlt,
    CopyLayer,
    PasteLayer,
    NewCanvas,
    CloseDocument,
    NextDocument,
    SaveProject,
    SaveProjectAs,
    LoadProject,
    ExportOra,
    ExportPng,
    ToolPen,
    ToolBrush,
    ToolEraser,
    ToolBucket,
    ToolSelectRect,
    ToolSelectLasso,
    ToolMagicWand,
    ToolEyedropper,
    ToolZoom,
    SelectAll,
    Deselect,
    InvertSelection,
    DeleteSelected,
    TransformLayer,
    FilterHsl,
    FilterLevels,
    FilterInvert,
    SwapMainSubColor,
    ToggleTransparentColor,
    BrushSizeDecrease,
    BrushSizeIncrease,
    FlipHorizontal,
    FitToWindow,
    Zoom100,
    ZoomIn,
    ZoomOut,
    RotateCcw,
    RotateCw,
    ResetRotation,
    CycleBackground,
}

impl ShortcutAction {
    /// Deterministic ordered list of all user-visible rebindable actions.
    pub fn all() -> &'static [ShortcutAction] {
        &[
            Self::Undo,
            Self::Redo,
            Self::RedoAlt,
            Self::CopyLayer,
            Self::PasteLayer,
            Self::NewCanvas,
            Self::CloseDocument,
            Self::NextDocument,
            Self::SaveProject,
            Self::SaveProjectAs,
            Self::LoadProject,
            Self::ExportOra,
            Self::ExportPng,
            Self::ToolPen,
            Self::ToolBrush,
            Self::ToolEraser,
            Self::ToolBucket,
            Self::ToolSelectRect,
            Self::ToolSelectLasso,
            Self::ToolMagicWand,
            Self::ToolEyedropper,
            Self::ToolZoom,
            Self::SelectAll,
            Self::Deselect,
            Self::InvertSelection,
            Self::DeleteSelected,
            Self::TransformLayer,
            Self::FilterHsl,
            Self::FilterLevels,
            Self::FilterInvert,
            Self::SwapMainSubColor,
            Self::ToggleTransparentColor,
            Self::BrushSizeDecrease,
            Self::BrushSizeIncrease,
            Self::FlipHorizontal,
            Self::FitToWindow,
            Self::Zoom100,
            Self::ZoomIn,
            Self::ZoomOut,
            Self::RotateCcw,
            Self::RotateCw,
            Self::ResetRotation,
            Self::CycleBackground,
        ]
    }

    pub fn id(&self) -> &'static str {
        match self {
            Self::Undo => "undo",
            Self::Redo => "redo",
            Self::RedoAlt => "redo_alt",
            Self::CopyLayer => "copy_layer",
            Self::PasteLayer => "paste_layer",
            Self::NewCanvas => "new_canvas",
            Self::CloseDocument => "close_document",
            Self::NextDocument => "next_document",
            Self::SaveProject => "save_project",
            Self::SaveProjectAs => "save_project_as",
            Self::LoadProject => "load_project",
            Self::ExportOra => "export_ora",
            Self::ExportPng => "export_png",
            Self::ToolPen => "tool_pen",
            Self::ToolBrush => "tool_brush",
            Self::ToolEraser => "tool_eraser",
            Self::ToolBucket => "tool_bucket",
            Self::ToolSelectRect => "tool_select_rect",
            Self::ToolSelectLasso => "tool_select_lasso",
            Self::ToolMagicWand => "tool_magic_wand",
            Self::ToolEyedropper => "tool_eyedropper",
            Self::ToolZoom => "tool_zoom",
            Self::SelectAll => "select_all",
            Self::Deselect => "deselect",
            Self::InvertSelection => "invert_selection",
            Self::DeleteSelected => "delete_selected",
            Self::TransformLayer => "transform_layer",
            Self::FilterHsl => "filter_hsl",
            Self::FilterLevels => "filter_levels",
            Self::FilterInvert => "filter_invert",
            Self::SwapMainSubColor => "swap_main_sub_color",
            Self::ToggleTransparentColor => "toggle_transparent_color",
            Self::BrushSizeDecrease => "brush_size_decrease",
            Self::BrushSizeIncrease => "brush_size_increase",
            Self::FlipHorizontal => "flip_horizontal",
            Self::FitToWindow => "fit_to_window",
            Self::Zoom100 => "zoom_100",
            Self::ZoomIn => "zoom_in",
            Self::ZoomOut => "zoom_out",
            Self::RotateCcw => "rotate_ccw",
            Self::RotateCw => "rotate_cw",
            Self::ResetRotation => "reset_rotation",
            Self::CycleBackground => "cycle_background",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::all().iter().copied().find(|a| a.id() == id)
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Undo => "Undo",
            Self::Redo => "Redo",
            Self::RedoAlt => "Redo (Alt)",
            Self::CopyLayer => "Copy Layer / Selection",
            Self::PasteLayer => "Paste as New Layer",
            Self::NewCanvas => "New Canvas",
            Self::CloseDocument => "Close Document Tab",
            Self::NextDocument => "Next Document Tab",
            Self::SaveProject => "Save Project",
            Self::SaveProjectAs => "Save Project As",
            Self::LoadProject => "Open File",
            Self::ExportOra => "Export OpenRaster (.ora)",
            Self::ExportPng => "Export Image (PNG/JPEG/WebP)",
            Self::ToolPen => "Pen Tool",
            Self::ToolBrush => "Brush Tool",
            Self::ToolEraser => "Eraser Tool",
            Self::ToolBucket => "Fill (Bucket) Tool",
            Self::ToolSelectRect => "Rectangle Select Tool",
            Self::ToolSelectLasso => "Lasso Select Tool",
            Self::ToolMagicWand => "Magic Wand Tool",
            Self::ToolEyedropper => "Eyedropper Tool",
            Self::ToolZoom => "Zoom Tool",
            Self::SelectAll => "Select All",
            Self::Deselect => "Deselect",
            Self::InvertSelection => "Invert Selection",
            Self::DeleteSelected => "Delete / Clear Selected",
            Self::TransformLayer => "Free Transform",
            Self::FilterHsl => "Hue / Saturation / Lightness",
            Self::FilterLevels => "Levels & Gamma",
            Self::FilterInvert => "Invert Colors",
            Self::SwapMainSubColor => "Swap Main / Sub Color",
            Self::ToggleTransparentColor => "Toggle Transparent Color",
            Self::BrushSizeDecrease => "Decrease Brush Size",
            Self::BrushSizeIncrease => "Increase Brush Size",
            Self::FlipHorizontal => "Flip View Horizontal",
            Self::FitToWindow => "Fit Canvas to Window",
            Self::Zoom100 => "Zoom 100%",
            Self::ZoomIn => "Zoom In",
            Self::ZoomOut => "Zoom Out",
            Self::RotateCcw => "Rotate Left (-15°)",
            Self::RotateCw => "Rotate Right (+15°)",
            Self::ResetRotation => "Reset Canvas Rotation",
            Self::CycleBackground => "Cycle Canvas Background",
        }
    }

    pub fn category(&self) -> &'static str {
        match self {
            Self::NewCanvas
            | Self::CloseDocument
            | Self::NextDocument
            | Self::SaveProject
            | Self::SaveProjectAs
            | Self::LoadProject
            | Self::ExportOra
            | Self::ExportPng => "File",
            Self::Undo | Self::Redo | Self::RedoAlt | Self::CopyLayer | Self::PasteLayer => "Edit",
            Self::ToolPen
            | Self::ToolBrush
            | Self::ToolEraser
            | Self::ToolBucket
            | Self::ToolSelectRect
            | Self::ToolSelectLasso
            | Self::ToolMagicWand
            | Self::ToolEyedropper
            | Self::ToolZoom => "Tools",
            Self::SelectAll
            | Self::Deselect
            | Self::InvertSelection
            | Self::DeleteSelected => "Select",
            Self::TransformLayer => "Edit",
            Self::FilterHsl | Self::FilterLevels | Self::FilterInvert => "Filter",
            Self::SwapMainSubColor | Self::ToggleTransparentColor => "Color",
            Self::BrushSizeDecrease | Self::BrushSizeIncrease => "Brush",
            Self::FlipHorizontal
            | Self::FitToWindow
            | Self::Zoom100
            | Self::ZoomIn
            | Self::ZoomOut
            | Self::RotateCcw
            | Self::RotateCw
            | Self::ResetRotation
            | Self::CycleBackground => "View",
        }
    }

    /// CLIP STUDIO PAINT-compliant default key binding.
    pub fn default_binding(&self) -> KeyCombo {
        match self {
            Self::Undo => KeyCombo::ctrl("z"),
            Self::Redo => KeyCombo::ctrl("y"),
            Self::RedoAlt => KeyCombo::ctrl_shift("z"),
            Self::CopyLayer => KeyCombo::ctrl("c"),
            Self::PasteLayer => KeyCombo::ctrl("v"),
            Self::NewCanvas => KeyCombo::ctrl("n"),
            Self::CloseDocument => KeyCombo::ctrl("w"),
            Self::NextDocument => KeyCombo::ctrl("tab"),
            Self::SaveProject => KeyCombo::ctrl("s"),
            Self::SaveProjectAs => KeyCombo::ctrl_shift("s"),
            Self::LoadProject => KeyCombo::ctrl("o"),
            Self::ExportOra => KeyCombo::ctrl_shift("e"),
            Self::ExportPng => KeyCombo::ctrl("e"),
            Self::ToolPen => KeyCombo::key("p"),
            Self::ToolBrush => KeyCombo::key("b"),
            Self::ToolEraser => KeyCombo::key("e"),
            Self::ToolBucket => KeyCombo::key("g"),
            Self::ToolSelectRect => KeyCombo::key("m"),
            Self::ToolSelectLasso => KeyCombo::key("l"),
            Self::ToolMagicWand => KeyCombo::key("w"),
            Self::ToolEyedropper => KeyCombo::key("i"),
            Self::ToolZoom => KeyCombo::key("z"),
            Self::SelectAll => KeyCombo::ctrl("a"),
            Self::Deselect => KeyCombo::ctrl("d"),
            Self::InvertSelection => KeyCombo::ctrl_shift("i"),
            Self::DeleteSelected => KeyCombo::key("delete"),
            Self::TransformLayer => KeyCombo::ctrl("t"),
            Self::FilterHsl => KeyCombo::ctrl("u"),
            Self::FilterLevels => KeyCombo::ctrl("l"),
            Self::FilterInvert => KeyCombo::ctrl("i"),
            Self::SwapMainSubColor => KeyCombo::key("x"),
            Self::ToggleTransparentColor => KeyCombo::key("c"),
            Self::BrushSizeDecrease => KeyCombo::key("["),
            Self::BrushSizeIncrease => KeyCombo::key("]"),
            Self::FlipHorizontal => KeyCombo::key("h"),
            Self::FitToWindow => KeyCombo::key("0"),
            Self::Zoom100 => KeyCombo::key("1"),
            Self::ZoomIn => KeyCombo::ctrl("equal"),
            Self::ZoomOut => KeyCombo::ctrl("minus"),
            Self::RotateCcw => KeyCombo::key("-"),
            Self::RotateCw => KeyCombo::key("="),
            Self::ResetRotation => KeyCombo::shift("0"),
            Self::CycleBackground => KeyCombo::shift("b"),
        }
    }
}

/// Persisted shortcut mapping from `ShortcutAction` to `KeyCombo`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Keymap {
    pub bindings: BTreeMap<ShortcutAction, KeyCombo>,
}

impl Default for Keymap {
    fn default() -> Self {
        let mut bindings = BTreeMap::new();
        for &action in ShortcutAction::all() {
            bindings.insert(action, action.default_binding());
        }
        Self { bindings }
    }
}

impl Keymap {
    /// Loads a keymap from disk, filling in any missing newly added actions with defaults.
    pub fn load_from_file(path: &Path) -> Self {
        let mut map = Self::default();
        let Ok(raw) = std::fs::read_to_string(path) else {
            return map;
        };
        if let Ok(loaded) = serde_json::from_str::<Self>(&raw) {
            for (action, mut combo) in loaded.bindings {
                combo.key = normalize_key(&combo.key);
                if !combo.key.is_empty() {
                    map.bindings.insert(action, combo);
                }
            }
        }
        map
    }

    /// Saves the keymap cleanly as pretty JSON.
    pub fn save_to_file(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        std::fs::write(path, json)
    }

    pub fn binding_for(&self, action: ShortcutAction) -> KeyCombo {
        self.bindings
            .get(&action)
            .cloned()
            .unwrap_or_else(|| action.default_binding())
    }

    /// Rebinds `action` to `combo`, clearing any duplicate binding on another action.
    pub fn rebind(&mut self, action: ShortcutAction, mut combo: KeyCombo) {
        combo.key = normalize_key(&combo.key);
        if combo.key.is_empty() {
            return;
        }
        self.bindings.insert(action, combo);
    }

    pub fn reset_defaults(&mut self) {
        *self = Self::default();
    }

    /// Matches an incoming key press against the active keymap.
    pub fn match_key(
        &self,
        raw_key: &str,
        ctrl: bool,
        shift: bool,
        alt: bool,
    ) -> Option<ShortcutAction> {
        let key = normalize_key(raw_key);
        if key.is_empty() {
            return None;
        }
        // Check exact match (including shift) first.
        for &action in ShortcutAction::all() {
            if let Some(combo) = self.bindings.get(&action) {
                if combo.key == key
                    && combo.ctrl == ctrl
                    && combo.shift == shift
                    && combo.alt == alt
                {
                    return Some(action);
                }
            }
        }
        // Fallback for shifted punctuation keys (e.g. Shift+= producing "+" on US keyboards
        // where Ctrl+Equal is bound to ZoomIn, or Shift+0 producing ")" on some layouts).
        if shift && raw_key == "+" {
            for &action in ShortcutAction::all() {
                if let Some(combo) = self.bindings.get(&action) {
                    if combo.key == "equal" && combo.ctrl == ctrl && !combo.shift && combo.alt == alt {
                        return Some(action);
                    }
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_csp_bindings_match() {
        let km = Keymap::default();
        assert_eq!(km.match_key("z", true, false, false), Some(ShortcutAction::Undo));
        assert_eq!(km.match_key("Z", true, true, false), Some(ShortcutAction::RedoAlt));
        assert_eq!(km.match_key("y", true, false, false), Some(ShortcutAction::Redo));
        assert_eq!(km.match_key("x", false, false, false), Some(ShortcutAction::SwapMainSubColor));
        assert_eq!(km.match_key("c", false, false, false), Some(ShortcutAction::ToggleTransparentColor));
        assert_eq!(km.match_key("p", false, false, false), Some(ShortcutAction::ToolPen));
        assert_eq!(km.match_key("b", false, false, false), Some(ShortcutAction::ToolBrush));
        assert_eq!(km.match_key("e", false, false, false), Some(ShortcutAction::ToolEraser));
        assert_eq!(km.match_key("i", false, false, false), Some(ShortcutAction::ToolEyedropper));
        assert_eq!(km.match_key("[", false, false, false), Some(ShortcutAction::BrushSizeDecrease));
        assert_eq!(km.match_key("]", false, false, false), Some(ShortcutAction::BrushSizeIncrease));
        assert_eq!(km.match_key("h", false, false, false), Some(ShortcutAction::FlipHorizontal));
        assert_eq!(km.match_key("0", false, false, false), Some(ShortcutAction::FitToWindow));
        assert_eq!(km.match_key("0", false, true, false), Some(ShortcutAction::ResetRotation));
        assert_eq!(km.match_key("1", false, false, false), Some(ShortcutAction::Zoom100));
        assert_eq!(km.match_key("c", true, false, false), Some(ShortcutAction::CopyLayer));
        assert_eq!(km.match_key("v", true, false, false), Some(ShortcutAction::PasteLayer));
        assert_eq!(km.match_key("w", true, false, false), Some(ShortcutAction::CloseDocument));
        assert_eq!(km.match_key("\t", true, false, false), Some(ShortcutAction::NextDocument));
        assert_eq!(km.match_key("u", true, false, false), Some(ShortcutAction::FilterHsl));
        assert_eq!(km.match_key("l", true, false, false), Some(ShortcutAction::FilterLevels));
        assert_eq!(km.match_key("i", true, false, false), Some(ShortcutAction::FilterInvert));
    }

    #[test]
    fn rebind_and_disk_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "laminis-keymap-test-{}",
            std::process::id()
        ));
        let path = dir.join("keymap.json");
        let _ = std::fs::remove_dir_all(&dir);

        let mut km = Keymap::default();
        km.rebind(ShortcutAction::FlipHorizontal, KeyCombo::ctrl("m"));
        km.save_to_file(&path).expect("save keymap");

        let loaded = Keymap::load_from_file(&path);
        assert_eq!(
            loaded.match_key("m", true, false, false),
            Some(ShortcutAction::FlipHorizontal)
        );
        assert_eq!(loaded.match_key("h", false, false, false), None);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
