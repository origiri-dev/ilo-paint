//! Pure shell state, pane layout, application paths, keymap, and event definitions for Laminis.

pub mod color_history;
pub mod keymap;
pub mod paths;
pub mod settings;

pub use color_history::ColorHistory;
pub use keymap::{ActiveColorSlot, Keymap, ShortcutAction, ToolId, laminis_action_registry};
pub use paths::AppPaths;
pub use settings::{NewCanvas, Settings};

use laminis_canvas::PixelFormat;
use std::path::PathBuf;

use glam::Vec2;
use laminis_brush::SmoothingMode;
use laminis_tablet::TabletEvent;
use origiri_panes::layout::Rect;
use origiri_panes::pane_tree::{GroupChild, PaneNode, SplitChild};
use origiri_panes::registry::{ViewDef, ViewRegistry};
use origiri_panes::workspace::Panes;

/// Events passed to the 2D canvas GPU engine.
#[derive(Debug, Clone)]
pub enum CanvasEvent {
    Resize {
        width: u32,
        height: u32,
    },
    StrokeStart {
        pos: Vec2,
        pressure: f32,
        tilt: Vec2,
        is_eraser: bool,
    },
    StrokeMove {
        pos: Vec2,
        pressure: f32,
        tilt: Vec2,
    },
    StrokeEnd {
        pos: Vec2,
    },
    CursorMove {
        pos: Vec2,
    },
    CursorLeave,
    Pan {
        delta: Vec2,
    },
    Zoom {
        delta: f32,
    },
    ZoomFactor {
        factor: f32,
    },
    SetZoom {
        zoom: f32,
    },
    Rotate {
        delta_rad: f32,
    },
    ResetRotation,
    ToggleFlipX,
    FitToViewport,
    ResetZoom100,
    NavigatorPanTo {
        norm_x: f32,
        norm_y: f32,
    },
    CycleBackground,
    SelectTool {
        tool: ToolId,
    },
    StepBrushSize {
        delta_diameter: f32,
    },
    SetActiveColor {
        color: [f32; 4],
    },
    SetColorSlot {
        slot: ActiveColorSlot,
    },
    SwapMainSubColor,
    ToggleTransparentColor,
    Undo,
    Redo,
    ChangeSize {
        radius: f32,
    },
    ChangeHardness {
        hardness: f32,
    },
    ChangeSpacing {
        spacing: f32,
    },
    ChangeAspectRatio {
        aspect_ratio: f32,
    },
    ToggleIsotropic {
        is_isotropic: bool,
    },
    ChangeSmudgeRate {
        smudge_rate: f32,
    },
    ChangeColorRate {
        color_rate: f32,
    },
    ChangeWetEdge {
        wet_edge: f32,
    },
    ChangeGrainDepth {
        grain_depth: f32,
    },
    ChangeCurvePreset {
        preset_name: String,
    },
    ToggleAirbrush {
        enabled: bool,
    },
    ChangeSmoother {
        mode: SmoothingMode,
    },
    SelectBrush {
        id: String,
    },
    CycleBrush,
    DuplicateBrush {
        id: String,
    },
    SaveActiveBrush,
    DeleteBrush {
        id: String,
    },
    ChangeTipKind {
        tip_id: String,
    },
    ChangeGrainKind {
        grain_id: String,
    },
    Eyedropper {
        pos: Vec2,
    },
    // Phase 5: Flood Fill, Selection Mask, & Transform
    FloodFill {
        pos: Vec2,
    },
    ChangeFillTolerance {
        tolerance: f32,
    },
    ChangeFillAreaScaling {
        px: i32,
    },
    ChangeFillGapClose {
        px: u32,
    },
    ChangeFillReference {
        reference: String,
    },
    ChangeSelectionMode {
        mode: String,
    },
    SelectRect {
        start: Vec2,
        end: Vec2,
        mode_override: Option<String>,
    },
    SelectEllipse {
        start: Vec2,
        end: Vec2,
        mode_override: Option<String>,
    },
    LassoStart {
        pos: Vec2,
        mode_override: Option<String>,
    },
    LassoPoint {
        pos: Vec2,
    },
    LassoEnd,
    MagicWand {
        pos: Vec2,
        mode_override: Option<String>,
    },
    SelectAll,
    Deselect,
    InvertSelection,
    DeleteSelected,
    TickMarchingAnts {
        dt: f32,
    },
    BeginTransform,
    TransformDragDelta {
        dx: f32,
        dy: f32,
        scale_delta: f32,
        rot_delta_rad: f32,
    },
    SetTransformParams {
        tx: f32,
        ty: f32,
        scale_x: f32,
        scale_y: f32,
        rotation_deg: f32,
    },
    TransformFlipH,
    TransformFlipV,
    TransformReset,
    CommitTransform,
    CancelTransform,
    BeginFilter {
        kind: String,
    },
    UpdateFilter {
        kind: String,
        p0: f32,
        p1: f32,
        p2: f32,
    },
    CommitFilter,
    CancelFilter,
    ApplyInstantFilter {
        kind: String,
    },
    ToggleGrid,
    SetGridSettings {
        spacing_px: f32,
        subdivisions: u32,
        snap: bool,
    },
    SetSymmetryMode {
        mode: String,
    },
    CycleSymmetryMode,
    SetSymmetryParams {
        center_x: f32,
        center_y: f32,
        radial_count: u32,
    },
    SetPerspectiveMode {
        mode: String,
    },
    CyclePerspectiveMode,
    SetPerspectiveParams {
        horizon_y: f32,
        vp1_x: f32,
        vp2_x: f32,
        snap: bool,
    },
    SetShapeFilled {
        filled: bool,
    },
    ShapePreviewUpdate {
        kind: String,
        start: Vec2,
        end: Vec2,
        shift_held: bool,
    },
    ShapeCommit {
        kind: String,
        start: Vec2,
        end: Vec2,
        shift_held: bool,
    },
    ShapeCancel,
    AddLayer,
    AddFolder,
    RemoveLayer {
        index: usize,
    },
    DuplicateLayer {
        index: usize,
    },
    MergeLayerDown {
        index: usize,
    },
    MergeVisibleLayers,
    ReorderLayer {
        from_index: usize,
        to_index: usize,
    },
    RenameLayer {
        index: usize,
        name: String,
    },
    ClearLayer {
        index: usize,
    },
    SelectLayer {
        index: usize,
    },
    ToggleLayerVisibility {
        index: usize,
    },
    CycleLayerBlendMode {
        index: usize,
    },
    SetLayerBlendMode {
        index: usize,
        mode_name: String,
    },
    ChangeLayerOpacity {
        index: usize,
        opacity: f32,
    },
    ToggleLayerAlphaLock {
        index: usize,
    },
    ToggleLayerClipToBelow {
        index: usize,
    },
    ToggleLayerReference {
        index: usize,
    },
    ToggleLayerLocked {
        index: usize,
    },
    ToggleFolderExpanded {
        index: usize,
    },
    NewDocument {
        width: u32,
        height: u32,
        dpi: u32,
        background: String,
        pixel_format: PixelFormat,
    },
    SelectDocument {
        index: usize,
    },
    CloseDocument {
        index: usize,
    },
    NextDocument,
    CopyLayerOrSelection,
    PasteAsNewLayer,
    SaveProjectToPath {
        path: PathBuf,
        quit_after: bool,
    },
    OpenFileFromPath {
        path: PathBuf,
        is_recovery: bool,
    },
    ImportImageLayer {
        path: PathBuf,
    },
    ExportImageToPath {
        path: PathBuf,
    },
    ExportOraToPath {
        path: PathBuf,
    },
    AutosaveToPath {
        path: PathBuf,
    },
}

/// Builds the default CLIP STUDIO PAINT-style 3-column 2D illustration workspace:
/// - Left column: Sub Tools (top) + Tool Property (bottom)
/// - Center column: Canvas (unobstructed drawing viewport)
/// - Right column: Color / Navigator tabs, Color Palette / Color History tabs,
///   Layers
pub fn build_pane_tree() -> PaneNode {
    PaneNode::Split {
        id: Some(1),
        orientation: "horizontal".into(),
        children: vec![
            SplitChild {
                size: 0.19,
                node: PaneNode::Split {
                    id: Some(2),
                    orientation: "vertical".into(),
                    children: vec![
                        SplitChild {
                            size: 0.44,
                            node: PaneNode::Pane {
                                id: 10,
                                title: "Sub Tools".into(),
                                view_type: "subtools".into(),
                                props: serde_json::json!({}),
                            },
                        },
                        SplitChild {
                            size: 0.56,
                            node: PaneNode::Pane {
                                id: 11,
                                title: "Tool Property".into(),
                                view_type: "tool-property".into(),
                                props: serde_json::json!({}),
                            },
                        },
                    ],
                },
            },
            SplitChild {
                size: 0.57,
                node: PaneNode::Pane {
                    id: 20,
                    title: "Canvas".into(),
                    view_type: "canvas".into(),
                    props: serde_json::json!({}),
                },
            },
            SplitChild {
                size: 0.24,
                node: PaneNode::Split {
                    id: Some(3),
                    orientation: "vertical".into(),
                    children: vec![
                        SplitChild {
                            size: 0.48,
                            node: PaneNode::Tabs {
                                id: 30,
                                current_index: 0,
                                children: vec![
                                    GroupChild {
                                        node: PaneNode::Pane {
                                            id: 31,
                                            title: "Color".into(),
                                            view_type: "color".into(),
                                            props: serde_json::json!({}),
                                        },
                                    },
                                    GroupChild {
                                        node: PaneNode::Pane {
                                            id: 32,
                                            title: "Navigator".into(),
                                            view_type: "navigator".into(),
                                            props: serde_json::json!({}),
                                        },
                                    },
                                ],
                            },
                        },
                        SplitChild {
                            size: 0.17,
                            node: PaneNode::Tabs {
                                id: 34,
                                current_index: 0,
                                children: vec![
                                    GroupChild {
                                        node: PaneNode::Pane {
                                            id: 35,
                                            title: "Color Palette".into(),
                                            view_type: "color-palette".into(),
                                            props: serde_json::json!({}),
                                        },
                                    },
                                    GroupChild {
                                        node: PaneNode::Pane {
                                            id: 36,
                                            title: "Color History".into(),
                                            view_type: "color-history".into(),
                                            props: serde_json::json!({}),
                                        },
                                    },
                                ],
                            },
                        },
                        SplitChild {
                            size: 0.35,
                            node: PaneNode::Pane {
                                id: 33,
                                title: "Layers".into(),
                                view_type: "layers".into(),
                                props: serde_json::json!({}),
                            },
                        },
                    ],
                },
            },
        ],
    }
}

/// The view that shows the settings.
pub const SETTINGS_VIEW: &str = "settings";

/// Registered view catalog for Laminis's dockable workspace.
/// `canvas` is pinned (`ViewDef::fixed`) so it cannot be switched away,
/// while tool/inspector panes are freely switchable.
pub fn laminis_view_registry() -> ViewRegistry {
    ViewRegistry::new(vec![
        ViewDef::fixed("canvas", "Canvas"),
        ViewDef::new("subtools", "Sub Tools"),
        ViewDef::new("tool-property", "Tool Property"),
        ViewDef::new("color", "Color"),
        ViewDef::new("color-palette", "Color Palette"),
        ViewDef::new("color-history", "Color History"),
        ViewDef::new("navigator", "Navigator"),
        ViewDef::new("layers", "Layers"),
        ViewDef::new(SETTINGS_VIEW, "Settings"),
    ])
    .expect("laminis view registry is valid")
}

/// The editor's panes, in their default layout.
pub fn default_panes() -> Panes {
    Panes::new(laminis_view_registry(), build_pane_tree())
}

/// Helper to convert a TabletEvent into a CanvasEvent if within canvas_rect.
pub fn process_tablet_event(
    tev: TabletEvent,
    rect: Rect,
    barrel1_pressed: bool,
    drawing: &mut bool,
) -> Option<CanvasEvent> {
    match tev {
        TabletEvent::Down { kind, pose, .. } => {
            let wx = pose.position.x;
            let wy = pose.position.y;
            if wx >= rect.x && wx <= rect.x + rect.w && wy >= rect.y && wy <= rect.y + rect.h {
                let local_pos = Vec2::new(wx - rect.x, wy - rect.y);
                if barrel1_pressed {
                    Some(CanvasEvent::Eyedropper { pos: local_pos })
                } else {
                    *drawing = true;
                    Some(CanvasEvent::StrokeStart {
                        pos: local_pos,
                        pressure: pose.pressure,
                        tilt: pose.tilt.unwrap_or(Vec2::ZERO),
                        is_eraser: kind.is_eraser(),
                    })
                }
            } else {
                None
            }
        }
        TabletEvent::Motion { pose, is_down, .. } => {
            if *drawing && is_down {
                let local_pos = Vec2::new(pose.position.x - rect.x, pose.position.y - rect.y);
                Some(CanvasEvent::StrokeMove {
                    pos: local_pos,
                    pressure: pose.pressure,
                    tilt: pose.tilt.unwrap_or(Vec2::ZERO),
                })
            } else {
                None
            }
        }
        TabletEvent::Up { pose, .. } => {
            if *drawing {
                *drawing = false;
                let local_pos = Vec2::new(pose.position.x - rect.x, pose.position.y - rect.y);
                Some(CanvasEvent::StrokeEnd { pos: local_pos })
            } else {
                None
            }
        }
        TabletEvent::ProximityOut { .. } => {
            if *drawing {
                *drawing = false;
                Some(CanvasEvent::StrokeEnd { pos: Vec2::ZERO })
            } else {
                None
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use origiri_panes::workspace::MAIN;

    use super::*;

    #[test]
    fn the_default_layout_has_the_canvas_and_its_panels() {
        let panes = default_panes();
        let cells = panes.cells(MAIN);
        for view in ["canvas", "subtools", "tool-property", "color", "color-palette", "layers"] {
            assert!(cells.iter().any(|c| c.view_type == view), "{view}");
        }
        assert!(panes.view_area("canvas").unwrap().w > 0.0);
    }

    #[test]
    fn the_pen_does_not_reach_a_canvas_out_of_sight() {
        let mut panes = default_panes();
        panes.open_view(SETTINGS_VIEW);
        assert_eq!(panes.view_area("canvas"), None);
    }
}
