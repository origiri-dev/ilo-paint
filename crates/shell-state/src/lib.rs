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
use std::path::{Path, PathBuf};

use glam::Vec2;
use laminis_brush::SmoothingMode;
use laminis_tablet::TabletEvent;
use origiri_panes::edit::DividerDragBaseline;
use origiri_panes::layout::{CellKind, LayoutMetrics, PaneRect, Rect, layout_tree};
use origiri_panes::pane_tree::{GroupChild, PaneNode, PaneTree, SplitChild};
use origiri_panes::registry::{ViewDef, ViewRegistry};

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

/// Description of a cell layout free of Slint types.
#[derive(Debug, Clone, PartialEq)]
pub struct CellInfo {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub z: i32,
    pub kind: &'static str,
    pub id: i32,
    pub child_id: i32,
    pub index: i32,
    pub extra: f32,
    pub view_type: String,
    pub title: String,
    pub active: bool,
}

pub fn kind_str(kind: CellKind) -> &'static str {
    match kind {
        CellKind::Content => "content",
        CellKind::TabLabel => "tab-label",
        CellKind::TabAdd => "tab-add",
        CellKind::DrawerRail => "drawer-rail",
        CellKind::Divider => "divider",
        CellKind::GroupFrame => "group-frame",
        CellKind::Leaf => "leaf",
        CellKind::Header => "header",
    }
}

pub fn to_cell_info(r: &PaneRect) -> CellInfo {
    CellInfo {
        x: r.rect.x,
        y: r.rect.y,
        width: r.rect.w,
        height: r.rect.h,
        z: r.z,
        kind: kind_str(r.kind),
        id: r.id,
        child_id: r.child_id,
        index: r.index,
        extra: r.extra,
        view_type: r.view_type.clone(),
        title: r.title.clone(),
        active: r.active,
    }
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

fn tree_contains_view(node: &PaneNode, target: &str) -> bool {
    match node {
        PaneNode::Pane { view_type, .. } => view_type == target,
        PaneNode::Split { children, .. } => {
            children.iter().any(|c| tree_contains_view(&c.node, target))
        }
        PaneNode::Tabs { children, .. } | PaneNode::Drawer { children, .. } => {
            children.iter().any(|c| tree_contains_view(&c.node, target))
        }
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

/// State machine for pane layout in Laminis editor.
pub struct PaneState {
    pub tree: PaneTree,
    pub registry: ViewRegistry,
    pub viewport: Rect,
    pub metrics: LayoutMetrics,
    pub maximized_leaf_id: Option<i32>,
    pub divider_drag: Option<DividerDragBaseline>,
}

impl Default for PaneState {
    fn default() -> Self {
        Self::new()
    }
}

impl PaneState {
    pub fn new() -> Self {
        Self {
            tree: PaneTree::new(Some(build_pane_tree())),
            registry: laminis_view_registry(),
            viewport: Rect {
                x: 0.0,
                y: 0.0,
                w: 1280.0,
                h: 720.0,
            },
            metrics: LayoutMetrics { grid_unit: 20.0 },
            maximized_leaf_id: None,
            divider_drag: None,
        }
    }

    /// Loads a persisted workspace layout JSON from disk, falling back to the
    /// default CSP dock layout if the file is missing, invalid, or contains unregistered views.
    pub fn load_from_file(path: &Path) -> Self {
        let mut state = Self::new();
        let Ok(raw) = std::fs::read_to_string(path) else {
            return state;
        };
        if let Ok(root) = serde_json::from_str::<PaneNode>(&raw) {
            if tree_contains_view(&root, "canvas") && state.registry.validate_tree(&root).is_ok() {
                state.tree = PaneTree::new(Some(root));
            }
        }
        state
    }

    /// Saves the current pane tree layout to disk as pretty JSON. Settings
    /// that fill the window are a visit, not part of the layout.
    pub fn save_to_file(&self, path: &Path) -> std::io::Result<()> {
        let mut tree = PaneTree::new(self.tree.root.clone());
        if let Some(id) = self.filling_settings() {
            tree.remove_standalone(id);
        }
        let Some(root) = tree.root.as_ref() else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(root)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        std::fs::write(path, json)
    }

    /// Restores the default 3-column CLIP STUDIO-style dock layout.
    pub fn reset_layout(&mut self) {
        self.tree = PaneTree::new(Some(build_pane_tree()));
        self.maximized_leaf_id = None;
        self.divider_drag = None;
    }

    /// Lays the panes out. `canvas_rect` is where the canvas is: nowhere (no
    /// point is in it) while another pane fills the window.
    pub fn compute_cells(&self, canvas_rect: &mut Rect) -> Vec<CellInfo> {
        *canvas_rect = Rect::new(0.0, 0.0, -1.0, -1.0);
        let Some(root) = self.tree.root.as_ref() else {
            return Vec::new();
        };
        let rects = layout_tree(
            root,
            self.viewport,
            &self.metrics,
            None,
            self.maximized_leaf_id,
        );
        for r in &rects {
            if r.kind == CellKind::Content && r.view_type == "canvas" {
                *canvas_rect = r.rect;
            }
        }
        rects
            .iter()
            .filter(|r| r.kind != CellKind::Leaf)
            .map(to_cell_info)
            .collect()
    }

    pub fn resize_viewport(&mut self, width: f32, height: f32) {
        self.viewport = Rect {
            x: 0.0,
            y: 0.0,
            w: width,
            h: height,
        };
    }

    pub fn select_tab(&mut self, group_id: i32, index: usize) {
        if let Some(root) = self.tree.root.as_mut() {
            if let Some(PaneNode::Tabs { current_index, .. }) = root.find_node_mut(group_id) {
                *current_index = index;
            }
        }
    }

    pub fn toggle_drawer(&mut self, drawer_id: i32) {
        self.tree.toggle_drawer_expanded(drawer_id);
    }

    pub fn convert_group(&mut self, group_id: i32) {
        self.tree.convert_group(group_id);
    }

    pub fn toggle_maximize(&mut self, leaf_id: i32) {
        self.maximized_leaf_id = if self.maximized_leaf_id == Some(leaf_id) {
            None
        } else {
            Some(leaf_id)
        };
    }

    pub fn start_resize_divider(&mut self, split_id: i32, index: usize) {
        self.divider_drag = self.tree.divider_baseline(split_id, index);
    }

    pub fn resize_divider(&mut self, split_id: i32, pair_px: f32, total_delta_px: f32) {
        let baseline = self.divider_drag.filter(|b| b.split_id == split_id);
        if let Some(baseline) = baseline {
            self.tree.resize_pair(baseline, pair_px, total_delta_px);
        }
    }

    pub fn end_resize_divider(&mut self) {
        self.divider_drag = None;
    }

    /// The settings pane, if it is all the window shows.
    pub fn filling_settings(&self) -> Option<i32> {
        let id = self.maximized_leaf_id?;
        let node = self.tree.root.as_ref()?.find(id)?;
        matches!(node, PaneNode::Pane { view_type, .. } if view_type == SETTINGS_VIEW).then_some(id)
    }

    /// Brings up the settings: where the layout has them, or else in a pane
    /// that fills the window until it is closed or restored into the layout.
    pub fn open_settings(&mut self) {
        let place = self.tree.root.as_ref().and_then(|root| find_view(root, SETTINGS_VIEW, None));
        match place {
            Some((id, group)) => {
                let shown = group.map_or(id, |(group, index)| {
                    self.select_tab(group, index);
                    group
                });
                if self.maximized_leaf_id != Some(shown) {
                    self.maximized_leaf_id = None;
                }
            }
            None => {
                self.maximized_leaf_id = self.tree.split_root("horizontal", false, SETTINGS_VIEW, "Settings");
            }
        }
    }

    /// Closes pane `pane`, a tab of `group` if it has one. A pinned view
    /// stays.
    pub fn close_pane(&mut self, pane: i32, group: Option<i32>) -> bool {
        let view = match self.tree.root.as_ref().and_then(|root| root.find(pane)) {
            Some(PaneNode::Pane { view_type, .. }) => view_type.clone(),
            _ => return false,
        };
        if self.registry.is_locked(&view) {
            return false;
        }
        let closed = match group {
            Some(group) => self.tree.close_tab(group, pane),
            None => self.tree.remove_standalone(pane),
        };
        if closed {
            self.tree.prune_empty_groups(&[]);
            let shown = self.maximized_leaf_id;
            let gone = shown.is_some_and(|id| self.tree.root.as_ref().is_none_or(|r| r.find(id).is_none()));
            if gone {
                self.maximized_leaf_id = None;
            }
        }
        closed
    }

    pub fn switch_pane_view(&mut self, pane_id: i32, new_view_id: &str) -> bool {
        self.registry
            .switch_pane_view(&mut self.tree, pane_id, new_view_id)
    }

    pub fn add_tab_view(&mut self, group_id: i32, view_id: &str) -> bool {
        let Some(def) = self.registry.get(view_id).filter(|v| v.switchable) else {
            return false;
        };
        self.tree.add_tab(group_id, &def.id, &def.title).is_some()
    }
}

/// The first pane that shows `view`: its id, and the group it is a tab of
/// with its place there.
fn find_view(node: &PaneNode, view: &str, group: Option<(i32, usize)>) -> Option<(i32, Option<(i32, usize)>)> {
    match node {
        PaneNode::Pane { id, view_type, .. } => (view_type == view).then_some((*id, group)),
        PaneNode::Split { children, .. } => children.iter().find_map(|c| find_view(&c.node, view, None)),
        PaneNode::Tabs { id, children, .. } | PaneNode::Drawer { id, children, .. } => children
            .iter()
            .enumerate()
            .find_map(|(i, c)| find_view(&c.node, view, Some((*id, i)))),
    }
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
    use super::*;

    #[test]
    fn test_pane_state_layout() {
        let state = PaneState::new();
        let mut canvas_rect = Rect::new(0.0, 0.0, 0.0, 0.0);
        let cells = state.compute_cells(&mut canvas_rect);
        assert!(!cells.is_empty());
        assert!(cells.iter().any(|c| c.view_type == "canvas"));
        assert!(cells.iter().any(|c| c.view_type == "subtools"));
        assert!(cells.iter().any(|c| c.view_type == "tool-property"));
        assert!(cells.iter().any(|c| c.view_type == "color"));
        assert!(cells.iter().any(|c| c.view_type == "color-palette"));
        assert!(cells.iter().any(|c| c.view_type == "layers"));
        assert!(!cells.iter().any(|c| c.view_type == "viewport"));
        assert!(canvas_rect.w > 0.0);
    }

    #[test]
    fn test_workspace_persistence_roundtrip() {
        let dir =
            std::env::temp_dir().join(format!("laminis-workspace-test-{}", std::process::id()));
        let path = dir.join("workspace.json");
        let _ = std::fs::remove_dir_all(&dir);

        let mut state = PaneState::new();
        state.select_tab(30, 1); // Switch Color/Navigator tab to Navigator
        state.save_to_file(&path).expect("save workspace");

        let loaded = PaneState::load_from_file(&path);
        let mut canvas_rect = Rect::new(0.0, 0.0, 0.0, 0.0);
        let cells = loaded.compute_cells(&mut canvas_rect);
        assert!(
            cells
                .iter()
                .any(|c| c.kind == "content" && c.view_type == "navigator")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn views(state: &PaneState) -> (Vec<String>, Rect) {
        let mut canvas = Rect::new(0.0, 0.0, 0.0, 0.0);
        let cells = state.compute_cells(&mut canvas);
        let shown = cells.into_iter().filter(|c| c.kind == "content").map(|c| c.view_type);
        (shown.collect(), canvas)
    }

    #[test]
    fn settings_fill_the_window_and_leave_the_layout_as_it_was() {
        let mut state = PaneState::new();
        let before = views(&state);
        assert!(before.1.w > 0.0);
        state.open_settings();
        let (shown, canvas) = views(&state);
        assert_eq!(shown, ["settings"]);
        assert!(canvas.w < 0.0, "the pen must not reach a canvas out of sight");

        let id = state.filling_settings().expect("filling");
        assert!(state.close_pane(id, None));
        let after = views(&state);
        assert_eq!(before.0, after.0);
        assert_eq!((before.1.x, before.1.w), (after.1.x, after.1.w));
    }

    #[test]
    fn an_added_tab_shows_the_picked_view() {
        let mut state = PaneState::new();
        assert!(state.add_tab_view(30, "layers"));
        let (shown, _) = views(&state);
        assert_eq!(shown.iter().filter(|v| *v == "layers").count(), 2, "{shown:?}");
    }

    #[test]
    fn the_canvas_does_not_close() {
        let mut state = PaneState::new();
        let cells = state.compute_cells(&mut Rect::new(0.0, 0.0, 0.0, 0.0));
        let id = cells.iter().find(|c| c.kind == "content" && c.view_type == "canvas").unwrap().id;
        assert!(!state.close_pane(id, None));
    }
}
