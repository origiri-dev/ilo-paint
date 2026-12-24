//! Rebindable CLIP STUDIO PAINT-compliant keyboard shortcut engine and tool identifiers.

use std::collections::BTreeMap;
use std::path::Path;

use origiri_shortcuts::{
    ActionDef, ActionRegistry, InputSource, KeyStroke, Keymap as EngineKeymap, KeymapPreset,
    Modifiers, MouseButton, TriggerMode, WheelDirection, normalize_key_name,
};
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
    ShapeLine,
    ShapeRect,
    ShapeEllipse,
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
            Self::ShapeLine => "shape_line",
            Self::ShapeRect => "shape_rect",
            Self::ShapeEllipse => "shape_ellipse",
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
            "shape_line" => Some(Self::ShapeLine),
            "shape_rect" => Some(Self::ShapeRect),
            "shape_ellipse" => Some(Self::ShapeEllipse),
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
            Self::ShapeLine => "Line Shape",
            Self::ShapeRect => "Rectangle Shape",
            Self::ShapeEllipse => "Ellipse Shape",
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

/// Bindable application actions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShortcutAction {
    Undo,
    Redo,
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
    ToolShape,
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
    ToggleGrid,
    CycleSymmetry,
    CyclePerspective,
    CanvasPanHold,
    CanvasZoomHold,
    CanvasRotateHold,
    EyedropperHold,
    WheelZoomIn,
    WheelZoomOut,
    Settings,
}

impl ShortcutAction {
    /// Deterministic ordered list of all user-visible rebindable actions.
    pub fn all() -> &'static [ShortcutAction] {
        &[
            Self::Undo,
            Self::Redo,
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
            Self::ToolShape,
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
            Self::ToggleGrid,
            Self::CycleSymmetry,
            Self::CyclePerspective,
            Self::CanvasPanHold,
            Self::CanvasZoomHold,
            Self::CanvasRotateHold,
            Self::EyedropperHold,
            Self::WheelZoomIn,
            Self::WheelZoomOut,
            Self::Settings,
        ]
    }

    pub fn id(&self) -> &'static str {
        match self {
            Self::Settings => "settings",
            Self::Undo => "undo",
            Self::Redo => "redo",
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
            Self::ToolShape => "tool_shape",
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
            Self::ToggleGrid => "toggle_grid",
            Self::CycleSymmetry => "cycle_symmetry",
            Self::CyclePerspective => "cycle_perspective",
            Self::CanvasPanHold => "canvas_pan_hold",
            Self::CanvasZoomHold => "canvas_zoom_hold",
            Self::CanvasRotateHold => "canvas_rotate_hold",
            Self::EyedropperHold => "eyedropper_hold",
            Self::WheelZoomIn => "wheel_zoom_in",
            Self::WheelZoomOut => "wheel_zoom_out",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::all().iter().copied().find(|a| a.id() == id)
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Settings => "Settings...",
            Self::Undo => "Undo",
            Self::Redo => "Redo",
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
            Self::ToolShape => "Shape Tool (Cycle Line / Rect / Ellipse)",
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
            Self::ToggleGrid => "Toggle Pixel Grid",
            Self::CycleSymmetry => "Cycle Symmetry Ruler",
            Self::CyclePerspective => "Cycle Perspective Ruler",
            Self::CanvasPanHold => "Pan Canvas (Hold)",
            Self::CanvasZoomHold => "Zoom Canvas (Hold)",
            Self::CanvasRotateHold => "Rotate Canvas (Hold)",
            Self::EyedropperHold => "Temporary Eyedropper (Hold)",
            Self::WheelZoomIn => "Zoom In (Wheel)",
            Self::WheelZoomOut => "Zoom Out (Wheel)",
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
            Self::Undo | Self::Redo | Self::CopyLayer | Self::PasteLayer | Self::Settings => "Edit",
            Self::ToolPen
            | Self::ToolBrush
            | Self::ToolEraser
            | Self::ToolBucket
            | Self::ToolShape
            | Self::ToolSelectRect
            | Self::ToolSelectLasso
            | Self::ToolMagicWand
            | Self::ToolEyedropper
            | Self::ToolZoom => "Tools",
            Self::SelectAll | Self::Deselect | Self::InvertSelection | Self::DeleteSelected => {
                "Select"
            }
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
            | Self::CycleBackground
            | Self::ToggleGrid
            | Self::CycleSymmetry
            | Self::CyclePerspective
            | Self::CanvasPanHold
            | Self::CanvasZoomHold
            | Self::CanvasRotateHold
            | Self::WheelZoomIn
            | Self::WheelZoomOut => "View",
            Self::EyedropperHold => "Tools",
        }
    }

    /// CLIP STUDIO PAINT-compliant default key binding.
    pub fn default_binding(&self) -> KeyStroke {
        let key = |k: &str| KeyStroke::new(Modifiers::default(), k);
        let ctrl = |k: &str| KeyStroke::new(Modifiers::new(true, false, false, false), k);
        let ctrl_shift = |k: &str| KeyStroke::new(Modifiers::new(true, true, false, false), k);
        let shift = |k: &str| KeyStroke::new(Modifiers::new(false, true, false, false), k);

        match self {
            Self::Settings => ctrl(","),
            Self::Undo => ctrl("z"),
            Self::Redo => ctrl("y"),
            Self::CopyLayer => ctrl("c"),
            Self::PasteLayer => ctrl("v"),
            Self::NewCanvas => ctrl("n"),
            Self::CloseDocument => ctrl("w"),
            Self::NextDocument => ctrl("tab"),
            Self::SaveProject => ctrl("s"),
            Self::SaveProjectAs => ctrl_shift("s"),
            Self::LoadProject => ctrl("o"),
            Self::ExportOra => ctrl_shift("e"),
            Self::ExportPng => ctrl("e"),
            Self::ToolPen => key("p"),
            Self::ToolBrush => key("b"),
            Self::ToolEraser => key("e"),
            Self::ToolBucket => key("g"),
            Self::ToolShape => key("u"),
            Self::ToolSelectRect => key("m"),
            Self::ToolSelectLasso => key("l"),
            Self::ToolMagicWand => key("w"),
            Self::ToolEyedropper => key("i"),
            Self::ToolZoom => key("z"),
            Self::SelectAll => ctrl("a"),
            Self::Deselect => ctrl("d"),
            Self::InvertSelection => ctrl_shift("i"),
            Self::DeleteSelected => key("delete"),
            Self::TransformLayer => ctrl("t"),
            Self::FilterHsl => ctrl("u"),
            Self::FilterLevels => ctrl("l"),
            Self::FilterInvert => ctrl("i"),
            Self::SwapMainSubColor => key("x"),
            Self::ToggleTransparentColor => key("c"),
            Self::BrushSizeDecrease => key("["),
            Self::BrushSizeIncrease => key("]"),
            Self::FlipHorizontal => key("h"),
            Self::FitToWindow => key("0"),
            Self::Zoom100 => key("1"),
            Self::ZoomIn => ctrl("equal"),
            Self::ZoomOut => ctrl("minus"),
            Self::RotateCcw => key("-"),
            Self::RotateCw => key("="),
            Self::ResetRotation => shift("0"),
            Self::CycleBackground => shift("b"),
            Self::ToggleGrid => ctrl("'"),
            Self::CycleSymmetry => shift("y"),
            Self::CyclePerspective => shift("p"),
            Self::CanvasPanHold => KeyStroke::hold_key(Modifiers::NONE, "space"),
            Self::CanvasZoomHold => KeyStroke::hold_key(Modifiers::CTRL, "space"),
            Self::CanvasRotateHold => KeyStroke::hold_key(Modifiers::SHIFT, "space"),
            Self::EyedropperHold => KeyStroke::hold_key(Modifiers::NONE, "alt"),
            Self::WheelZoomIn => KeyStroke::wheel(Modifiers::NONE, WheelDirection::Up),
            Self::WheelZoomOut => KeyStroke::wheel(Modifiers::NONE, WheelDirection::Down),
        }
    }

    /// Returns all default bindings for this action (including secondary mouse/wheel triggers).
    pub fn default_bindings(&self) -> Vec<KeyStroke> {
        match self {
            Self::Redo => vec![
                KeyStroke::ctrl("y"),
                KeyStroke::new(Modifiers::new(true, true, false, false), "z"),
            ],
            Self::CanvasPanHold => vec![
                KeyStroke::hold_key(Modifiers::NONE, "space"),
                KeyStroke::mouse(Modifiers::NONE, MouseButton::Middle, TriggerMode::Hold),
            ],
            _ => vec![self.default_binding()],
        }
    }
}

/// Builds the `ActionRegistry` for all Laminis shortcut actions.
pub fn laminis_action_registry() -> ActionRegistry {
    let defs = ShortcutAction::all()
        .iter()
        .map(|action| {
            ActionDef::new(
                action.id(),
                action.label(),
                action.category(),
                action.default_bindings(),
            )
        })
        .collect();
    ActionRegistry::new(defs).expect("Laminis action IDs must be unique")
}

/// Built-in application keymap presets (`CLIP STUDIO PAINT`, `Krita`, `Photoshop`).
pub fn laminis_keymap_presets() -> Vec<KeymapPreset> {
    let key = |k: &str| KeyStroke::plain(k);
    let ctrl = |k: &str| KeyStroke::ctrl(k);
    let ctrl_shift = |k: &str| KeyStroke::new(Modifiers::new(true, true, false, false), k);

    let mut krita = BTreeMap::new();
    krita.insert(
        ShortcutAction::Redo.id().into(),
        vec![ctrl_shift("z"), ctrl("y")],
    );
    krita.insert(ShortcutAction::ToolBrush.id().into(), vec![key("b")]);
    krita.insert(ShortcutAction::ToolPen.id().into(), vec![key("n")]);
    krita.insert(ShortcutAction::ToolEraser.id().into(), vec![key("e")]);
    krita.insert(ShortcutAction::ToolBucket.id().into(), vec![key("f")]);
    krita.insert(ShortcutAction::ToolEyedropper.id().into(), vec![key("p")]);
    krita.insert(ShortcutAction::ToolSelectRect.id().into(), vec![ctrl("r")]);
    krita.insert(ShortcutAction::ToolSelectLasso.id().into(), vec![key("j")]);
    krita.insert(ShortcutAction::Deselect.id().into(), vec![ctrl_shift("a")]);
    krita.insert(ShortcutAction::FlipHorizontal.id().into(), vec![key("m")]);
    krita.insert(
        ShortcutAction::FitToWindow.id().into(),
        vec![ctrl("0"), key("2")],
    );
    krita.insert(
        ShortcutAction::ZoomIn.id().into(),
        vec![ctrl("equal"), key("=")],
    );
    krita.insert(
        ShortcutAction::ZoomOut.id().into(),
        vec![ctrl("minus"), key("-")],
    );
    krita.insert(ShortcutAction::RotateCcw.id().into(), vec![key("4")]);
    krita.insert(ShortcutAction::RotateCw.id().into(), vec![key("6")]);
    krita.insert(ShortcutAction::ResetRotation.id().into(), vec![key("5")]);
    krita.insert(
        ShortcutAction::EyedropperHold.id().into(),
        vec![KeyStroke::hold_key(Modifiers::NONE, "ctrl")],
    );

    let mut ps = BTreeMap::new();
    ps.insert(
        ShortcutAction::Redo.id().into(),
        vec![ctrl_shift("z"), ctrl("y")],
    );
    ps.insert(ShortcutAction::ToolPen.id().into(), vec![key("p")]);
    ps.insert(ShortcutAction::ToolBrush.id().into(), vec![key("b")]);
    ps.insert(ShortcutAction::ToolEraser.id().into(), vec![key("e")]);
    ps.insert(ShortcutAction::ToolBucket.id().into(), vec![key("g")]);
    ps.insert(ShortcutAction::ToolEyedropper.id().into(), vec![key("i")]);
    ps.insert(ShortcutAction::ToolSelectRect.id().into(), vec![key("m")]);
    ps.insert(ShortcutAction::ToolSelectLasso.id().into(), vec![key("l")]);
    ps.insert(ShortcutAction::ToolMagicWand.id().into(), vec![key("w")]);
    ps.insert(ShortcutAction::Deselect.id().into(), vec![ctrl("d")]);
    ps.insert(ShortcutAction::FitToWindow.id().into(), vec![ctrl("0")]);
    ps.insert(ShortcutAction::Zoom100.id().into(), vec![ctrl("1")]);

    vec![
        KeymapPreset {
            id: "csp".to_string(),
            name: "CLIP STUDIO PAINT".to_string(),
            bindings: BTreeMap::new(),
        },
        KeymapPreset {
            id: "krita".to_string(),
            name: "Krita".to_string(),
            bindings: krita,
        },
        KeymapPreset {
            id: "photoshop".to_string(),
            name: "Photoshop".to_string(),
            bindings: ps,
        },
    ]
}

/// Persisted shortcut mapping backed by `origiri_shortcuts::Keymap`.
#[derive(Clone, Debug)]
pub struct Keymap {
    inner: EngineKeymap,
}

impl Default for Keymap {
    fn default() -> Self {
        Self {
            inner: EngineKeymap::with_presets(laminis_action_registry(), laminis_keymap_presets()),
        }
    }
}

impl Keymap {
    /// Loads a keymap from disk, filling in any missing newly added actions with defaults.
    pub fn load_from_file(path: &Path) -> Self {
        Self {
            inner: EngineKeymap::load_from_file_with_presets(
                laminis_action_registry(),
                laminis_keymap_presets(),
                path,
            ),
        }
    }

    /// Saves the keymap cleanly as pretty JSON.
    pub fn save_to_file(&self, path: &Path) -> std::io::Result<()> {
        self.inner
            .save_to_file(path)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
    }

    /// Returns a shared reference to the underlying `origiri_shortcuts::Keymap`.
    pub fn engine(&self) -> &EngineKeymap {
        &self.inner
    }

    /// Returns a mutable reference to the underlying `origiri_shortcuts::Keymap`.
    pub fn engine_mut(&mut self) -> &mut EngineKeymap {
        &mut self.inner
    }

    /// Returns the first binding formatted as display text, or empty if unbound.
    pub fn binding_label(&self, action: ShortcutAction) -> String {
        self.inner
            .bindings_for(action.id())
            .first()
            .map(|s| s.to_string())
            .unwrap_or_default()
    }

    /// Resets all bindings back to CLIP STUDIO PAINT defaults.
    pub fn reset_defaults(&mut self) {
        self.inner.reset_all();
    }

    /// Matches an incoming key press against the active keymap.
    pub fn match_key(
        &self,
        raw_key: &str,
        ctrl: bool,
        shift: bool,
        alt: bool,
    ) -> Option<ShortcutAction> {
        let key = normalize_key_name(raw_key);
        if key.is_empty() {
            return None;
        }
        let stroke = KeyStroke::new(Modifiers::new(ctrl, shift, alt, false), &key);
        if let Some(action) = self.inner.resolve(&stroke, &[]).first() {
            return ShortcutAction::from_id(&action.id);
        }
        // Fallback for shifted punctuation keys (e.g. Shift+= producing "+" on US keyboards
        // where Ctrl+Equal is bound to ZoomIn).
        if shift && raw_key == "+" {
            let fallback = KeyStroke::new(Modifiers::new(ctrl, false, alt, false), "equal");
            if let Some(action) = self.inner.resolve(&fallback, &[]).first() {
                return ShortcutAction::from_id(&action.id);
            }
        }
        None
    }

    /// Matches a spring-loaded hold key against the active keymap.
    pub fn match_hold_key(
        &self,
        raw_key: &str,
        ctrl: bool,
        shift: bool,
        alt: bool,
    ) -> Option<ShortcutAction> {
        let key = normalize_key_name(raw_key);
        if key.is_empty() {
            return None;
        }
        let stroke = KeyStroke::with_source(
            Modifiers::new(ctrl, shift, alt, false),
            InputSource::key(&key),
            TriggerMode::Hold,
        );
        self.inner
            .resolve(&stroke, &[])
            .first()
            .and_then(|action| ShortcutAction::from_id(&action.id))
    }

    /// Matches a mouse button (`"mouse:middle"` etc.) against Hold or Press bindings.
    pub fn match_mouse(
        &self,
        source_id: &str,
        ctrl: bool,
        shift: bool,
        alt: bool,
    ) -> Option<ShortcutAction> {
        let source = InputSource::from_token_id(source_id);
        let mods = Modifiers::new(ctrl, shift, alt, false);
        for mode in [TriggerMode::Hold, TriggerMode::Press] {
            let stroke = KeyStroke::with_source(mods, source.clone(), mode);
            if let Some(action) = self.inner.resolve(&stroke, &[]).first() {
                if let Some(act) = ShortcutAction::from_id(&action.id) {
                    return Some(act);
                }
            }
        }
        None
    }

    /// Matches a wheel direction (`"wheel:up"` / `"wheel:down"`) against the active keymap.
    pub fn match_wheel(
        &self,
        wheel_id: &str,
        ctrl: bool,
        shift: bool,
        alt: bool,
    ) -> Option<ShortcutAction> {
        let stroke = KeyStroke::with_source(
            Modifiers::new(ctrl, shift, alt, false),
            InputSource::from_token_id(wheel_id),
            TriggerMode::Press,
        );
        self.inner
            .resolve(&stroke, &[])
            .first()
            .and_then(|action| ShortcutAction::from_id(&action.id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_csp_bindings_match() {
        let km = Keymap::default();
        assert_eq!(
            km.match_key("z", true, false, false),
            Some(ShortcutAction::Undo)
        );
        assert_eq!(
            km.match_key("Z", true, true, false),
            Some(ShortcutAction::Redo)
        );
        assert_eq!(
            km.match_key("y", true, false, false),
            Some(ShortcutAction::Redo)
        );
        assert_eq!(
            km.match_key("x", false, false, false),
            Some(ShortcutAction::SwapMainSubColor)
        );
        assert_eq!(
            km.match_key("c", false, false, false),
            Some(ShortcutAction::ToggleTransparentColor)
        );
        assert_eq!(
            km.match_key("p", false, false, false),
            Some(ShortcutAction::ToolPen)
        );
        assert_eq!(
            km.match_key("b", false, false, false),
            Some(ShortcutAction::ToolBrush)
        );
        assert_eq!(
            km.match_key("e", false, false, false),
            Some(ShortcutAction::ToolEraser)
        );
        assert_eq!(
            km.match_key("i", false, false, false),
            Some(ShortcutAction::ToolEyedropper)
        );
        assert_eq!(
            km.match_key("[", false, false, false),
            Some(ShortcutAction::BrushSizeDecrease)
        );
        assert_eq!(
            km.match_key("]", false, false, false),
            Some(ShortcutAction::BrushSizeIncrease)
        );
        assert_eq!(
            km.match_key("h", false, false, false),
            Some(ShortcutAction::FlipHorizontal)
        );
        assert_eq!(
            km.match_key("0", false, false, false),
            Some(ShortcutAction::FitToWindow)
        );
        assert_eq!(
            km.match_key("0", false, true, false),
            Some(ShortcutAction::ResetRotation)
        );
        assert_eq!(
            km.match_key("1", false, false, false),
            Some(ShortcutAction::Zoom100)
        );
        assert_eq!(
            km.match_key("c", true, false, false),
            Some(ShortcutAction::CopyLayer)
        );
        assert_eq!(
            km.match_key("v", true, false, false),
            Some(ShortcutAction::PasteLayer)
        );
        assert_eq!(
            km.match_key("w", true, false, false),
            Some(ShortcutAction::CloseDocument)
        );
        assert_eq!(
            km.match_key("\t", true, false, false),
            Some(ShortcutAction::NextDocument)
        );
        assert_eq!(
            km.match_key("u", true, false, false),
            Some(ShortcutAction::FilterHsl)
        );
        assert_eq!(
            km.match_key("l", true, false, false),
            Some(ShortcutAction::FilterLevels)
        );
        assert_eq!(
            km.match_key("i", true, false, false),
            Some(ShortcutAction::FilterInvert)
        );
        assert_eq!(
            km.match_key("u", false, false, false),
            Some(ShortcutAction::ToolShape)
        );
        assert_eq!(
            km.match_key("'", true, false, false),
            Some(ShortcutAction::ToggleGrid)
        );
        assert_eq!(
            km.match_key("y", false, true, false),
            Some(ShortcutAction::CycleSymmetry)
        );
        assert_eq!(
            km.match_key("p", false, true, false),
            Some(ShortcutAction::CyclePerspective)
        );
    }

    #[test]
    fn rebind_and_disk_roundtrip() {
        let dir = std::env::temp_dir().join(format!("laminis-keymap-test-{}", std::process::id()));
        let path = dir.join("keymap.json");
        let _ = std::fs::remove_dir_all(&dir);

        let mut km = Keymap::default();
        km.engine_mut().set_bindings(
            ShortcutAction::FlipHorizontal.id(),
            vec![KeyStroke::new(
                Modifiers::new(true, false, false, false),
                "m",
            )],
        );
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
