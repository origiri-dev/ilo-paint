//! Pure shell state, pane layout, and event definitions for Laminis editor.

use glam::Vec2;
use laminis_brush::SmoothingMode;
use laminis_brush::presets::BrushPreset;
use laminis_tablet::TabletEvent;
use origiri_panes::edit::DividerDragBaseline;
use origiri_panes::layout::{CellKind, LayoutMetrics, PaneRect, Rect, layout_tree};
use origiri_panes::pane_tree::{PaneNode, PaneTree, SplitChild};

pub const ORBIT_SENSITIVITY: f32 = 0.01;
pub const PAN_SENSITIVITY: f32 = 0.002;
pub const ZOOM_SENSITIVITY: f32 = 0.01;

/// Events passed to the 2D canvas GPU engine.
#[derive(Debug, Clone)]
pub enum CanvasEvent {
    Resize { width: u32, height: u32 },
    StrokeStart { pos: Vec2, pressure: f32, tilt: Vec2, is_eraser: bool },
    StrokeMove { pos: Vec2, pressure: f32, tilt: Vec2 },
    StrokeEnd { pos: Vec2 },
    Pan { delta: Vec2 },
    Zoom { delta: f32 },
    Undo,
    Redo,
    ChangeSize { radius: f32 },
    ChangeHardness { hardness: f32 },
    ChangeSpacing { spacing: f32 },
    ChangeAspectRatio { aspect_ratio: f32 },
    ToggleIsotropic { is_isotropic: bool },
    ChangeSmudgeRate { smudge_rate: f32 },
    ChangeColorRate { color_rate: f32 },
    ChangeWetEdge { wet_edge: f32 },
    ChangeGrainDepth { grain_depth: f32 },
    ChangeCurvePreset { preset_name: String },
    ToggleAirbrush { enabled: bool },
    ChangeSmoother { mode: SmoothingMode },
    ChangePreset { preset: BrushPreset },
    ChangeColor { color: [f32; 4] },
    Eyedropper { pos: Vec2 },
    AddLayer,
    RemoveLayer { index: usize },
    SelectLayer { index: usize },
    ToggleLayerVisibility { index: usize },
    CycleLayerBlendMode { index: usize },
    ChangeLayerOpacity { index: usize, opacity: f32 },
    ToggleLiveSync { enabled: bool },
    SaveProject,
    LoadProject,
    ExportOra,
    ExportGlb,
    ExportPng,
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

pub fn build_pane_tree() -> PaneNode {
    PaneNode::Split {
        id: Some(1),
        orientation: "horizontal".into(),
        children: vec![
            SplitChild {
                size: 0.60,
                node: PaneNode::Pane {
                    id: 2,
                    title: "2D Canvas".into(),
                    view_type: "canvas".into(),
                    props: serde_json::json!({}),
                },
            },
            SplitChild {
                size: 0.40,
                node: PaneNode::Split {
                    id: Some(3),
                    orientation: "vertical".into(),
                    children: vec![
                        SplitChild {
                            size: 0.60,
                            node: PaneNode::Pane {
                                id: 4,
                                title: "3D Viewport".into(),
                                view_type: "viewport".into(),
                                props: serde_json::json!({}),
                            },
                        },
                        SplitChild {
                            size: 0.40,
                            node: PaneNode::Pane {
                                id: 5,
                                title: "Sidebar".into(),
                                view_type: "sidebar".into(),
                                props: serde_json::json!({}),
                            },
                        },
                    ],
                },
            },
        ],
    }
}

/// State machine for pane layout in Laminis editor.
pub struct PaneState {
    pub tree: PaneTree,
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
            viewport: Rect { x: 0.0, y: 0.0, w: 960.0, h: 640.0 },
            metrics: LayoutMetrics { grid_unit: 20.0 },
            maximized_leaf_id: None,
            divider_drag: None,
        }
    }

    pub fn compute_cells(&self, canvas_rect: &mut Rect) -> Vec<CellInfo> {
        let Some(root) = self.tree.root.as_ref() else { return Vec::new() };
        let rects = layout_tree(root, self.viewport, &self.metrics, None, self.maximized_leaf_id);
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
        self.viewport = Rect { x: 0.0, y: 0.0, w: width, h: height };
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
        assert!(cells.iter().any(|c| c.title == "2D Canvas"));
        assert!(cells.iter().any(|c| c.title == "3D Viewport"));
        assert!(cells.iter().any(|c| c.title == "Sidebar"));
        assert!(canvas_rect.w > 0.0);
    }
}
