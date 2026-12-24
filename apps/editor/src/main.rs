#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Result;
use glam::Vec2;
mod settings;

use ilo_paint_shell::{
    AppSettings, AppWindow, BrushRow, KeyboardKey, LayerRow, MenuIcons, MenuShortcuts, PaneCell, ShortcutActionItem,
    ShortcutBindingItem, ShortcutCategoryGroup, ShortcutCategoryOption, ShortcutConflictInfo,
    ShortcutKeyGroupItem, Shortcuts, TabItem, picker_menu_entries, relayout_panes,
};
use ilo_paint_state::{
    ActiveColorSlot, ColorHistory, AppPaths, CanvasEvent, Keymap, NewCanvas, PaneState, Settings, ShortcutAction, ToolId,
};
use laminis_brush::{
    BezierCurve, BrushCategory, BrushLibrary, BrushTipKind, DynamicSetting, GrayscaleTexture,
    PaperGrainKind, SensorKind, SmoothingMode, StrokeInput, StrokePipeline, builtin_grain_textures,
    builtin_tip_textures,
};
use laminis_canvas::layer::{is_hidden_by_collapsed_ancestor, layer_depth};
use laminis_canvas::{
    BlendMode, BlendSpace, Canvas, CanvasBackground, FillReference, FillSettings, FilterKind, FilterParams,
    PerspectiveMode, PerspectiveStrokeLock, PixelFormat, Precision, SelectionMode, ShapeKind, ShapePreview,
    StrokeBlendMode, SymmetryMode, TransformParams, constrain_shape_end,
};
use laminis_tablet::{StylusButton, TabletEvent, TabletManager};
use origiri_panes::layout::Rect;
use origiri_shortcuts::{
    InputSource, KeyStroke, Modifiers, SearchFilter, SearchQuery, TriggerMode, is_modifier_only,
    normalize_key_name,
};
use origiri_viewport::ViewportBridge;
use slint::{ComponentHandle, Model, ModelRc, VecModel};

const NAV_THUMB_SIZE: u32 = 192;

fn filter_params_to_ui(p: FilterParams) -> (f32, f32, f32) {
    match p.kind {
        FilterKind::HueSaturation => (p.p0, p.p1 * 100.0, p.p2 * 100.0),
        FilterKind::BrightnessContrast => (p.p0 * 100.0, p.p1 * 100.0, 0.0),
        FilterKind::Levels => (p.p0 * 100.0, p.p1 * 100.0, p.p2),
        FilterKind::GaussianBlur => (p.p0, 0.0, 0.0),
        FilterKind::Sharpen => (p.p0, p.p1 * 100.0, 0.0),
        FilterKind::Invert | FilterKind::Grayscale => (0.0, 0.0, 0.0),
    }
}

fn filter_params_from_ui(kind: FilterKind, u0: f32, u1: f32, u2: f32) -> FilterParams {
    match kind {
        FilterKind::HueSaturation => FilterParams {
            kind,
            p0: u0.clamp(-180.0, 180.0),
            p1: (u1 / 100.0).clamp(-1.0, 1.0),
            p2: (u2 / 100.0).clamp(-1.0, 1.0),
        },
        FilterKind::BrightnessContrast => FilterParams {
            kind,
            p0: (u0 / 100.0).clamp(-1.0, 1.0),
            p1: (u1 / 100.0).clamp(-1.0, 1.0),
            p2: 0.0,
        },
        FilterKind::Levels => {
            let b = (u0 / 100.0).clamp(0.0, 0.95);
            let w = (u1 / 100.0).clamp(b + 0.02, 1.0);
            FilterParams {
                kind,
                p0: b,
                p1: w,
                p2: u2.clamp(0.2, 4.0),
            }
        }
        FilterKind::GaussianBlur => FilterParams {
            kind,
            p0: u0.clamp(0.0, 24.0),
            p1: 0.0,
            p2: 0.0,
        },
        FilterKind::Sharpen => FilterParams {
            kind,
            p0: u0.clamp(0.5, 8.0),
            p1: (u1 / 100.0).clamp(0.0, 3.0),
            p2: 0.0,
        },
        FilterKind::Invert | FilterKind::Grayscale => FilterParams::default_for(kind),
    }
}

struct DocumentTabEntry {
    id: u32,
    name: String,
    path: Option<PathBuf>,
    dirty: bool,
    autosave_needed: bool,
    transform_params: TransformParams,
    /// `None` for the currently active tab (whose `Canvas` lives in `CanvasGpu.canvas`).
    stored_canvas: Option<Canvas>,
}

#[derive(Clone)]
struct LayerClipboard {
    name: String,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

/// What `Canvas::reset_document` takes for a canvas like this.
fn new_canvas_args(canvas: &NewCanvas) -> (u32, u32, u32, CanvasBackground, PixelFormat) {
    let format = PixelFormat::new(
        BlendSpace::from_tag(&canvas.blend_space).unwrap_or_default(),
        Precision::from_tag(&canvas.precision).unwrap_or_default(),
    );
    let background = laminis_project::background_from_tag(&canvas.background);
    (canvas.width, canvas.height, canvas.dpi, background, format)
}

struct CanvasGpu {
    settings: Rc<RefCell<Settings>>,
    canvas: Canvas,
    documents: Vec<DocumentTabEntry>,
    active_doc_idx: usize,
    next_doc_id: u32,
    viewport_size: Vec2,
    shared_tips: Vec<GrayscaleTexture>,
    shared_grains: Vec<GrayscaleTexture>,
    clipboard: Option<LayerClipboard>,
    current_doc_path: Arc<Mutex<Option<PathBuf>>>,
    bridge: ViewportBridge,
    nav_bridge: ViewportBridge,
    pipeline: StrokePipeline,
    brush_library: BrushLibrary,
    active_brush_id: String,
    active_tool: ToolId,
    brushes_dir: Option<PathBuf>,
    recovery_path: Option<PathBuf>,
    main_color: [f32; 4],
    sub_color: [f32; 4],
    color_slot: ActiveColorSlot,
    last_paint_slot: ActiveColorSlot,
    color_history: ColorHistory,
    fill_settings: FillSettings,
    selection_mode: SelectionMode,
    lasso_points: Vec<Vec2>,
    lasso_mode: SelectionMode,
    transform_params: TransformParams,
    shape_filled: bool,
    perspective_lock: Option<PerspectiveStrokeLock>,
    document_dirty: bool,
    autosave_needed: bool,
    start_time: Instant,
    needs_redraw: bool,
    nav_dirty: bool,
    initialized: bool,
}

impl CanvasGpu {
    fn any_document_dirty(&self) -> bool {
        self.document_dirty
            || self
                .documents
                .iter()
                .enumerate()
                .any(|(i, d)| i != self.active_doc_idx && d.dirty)
    }

    fn is_single_pristine_blank(&self) -> bool {
        self.documents.len() == 1
            && !self.document_dirty
            && self.documents[0].path.is_none()
            && self.canvas.layers.len() == 1
            && self.canvas.layers[0].tiles.is_empty()
    }

    fn sync_current_doc_path(&self) {
        if let Ok(mut guard) = self.current_doc_path.lock() {
            *guard = self
                .documents
                .get(self.active_doc_idx)
                .and_then(|d| d.path.clone());
        }
    }

    fn push_document_tabs_ui(&self, app_weak: &slint::Weak<AppWindow>) {
        let tabs_data: Vec<(String, String, bool)> = self
            .documents
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let dirty = if i == self.active_doc_idx {
                    self.document_dirty
                } else {
                    d.dirty
                };
                (d.id.to_string(), d.name.clone(), dirty)
            })
            .collect();
        let active_idx = self.active_doc_idx as i32;
        let active_name = self
            .documents
            .get(self.active_doc_idx)
            .map(|d| d.name.clone())
            .unwrap_or_else(|| "Untitled".into());
        let active_dirty = self.document_dirty;
        let any_dirty = self.any_document_dirty();
        let app_weak = app_weak.clone();

        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = app_weak.upgrade() {
                let tabs: Vec<TabItem> = tabs_data
                    .into_iter()
                    .map(|(id, title, dirty)| TabItem {
                        id: id.into(),
                        title: title.into(),
                        icon: Default::default(),
                        has_icon: false,
                        badge: Default::default(),
                        dirty,
                        closable: false,
                    })
                    .collect();
                app.set_document_tabs(ModelRc::new(VecModel::from(tabs)));
                app.set_active_document_index(active_idx);
                app.set_document_name(active_name.into());
                app.set_document_dirty(active_dirty);
                app.set_any_document_dirty(any_dirty);
            }
        });
    }

    /// Pushes all document-specific state (tabs, dimensions, DPI, background, layers,
    /// selection, transform, viewport metrics) into the Slint UI.
    fn sync_active_document_ui(&self, app_weak: &slint::Weak<AppWindow>) {
        self.sync_current_doc_path();
        self.push_document_tabs_ui(app_weak);
        push_layer_ui(&self.canvas, app_weak);
        self.sync_view_metrics(app_weak);
        self.sync_selection_ui(app_weak);
        self.sync_transform_ui(app_weak);
        self.sync_filter_ui(app_weak);
        self.sync_guides_ui(app_weak);

        let w = self.canvas.width as i32;
        let h = self.canvas.height as i32;
        let d = self.canvas.dpi as i32;
        let bg_name = self.canvas.background.name();
        let app_weak = app_weak.clone();
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = app_weak.upgrade() {
                app.set_canvas_width_px(w);
                app.set_canvas_height_px(h);
                app.set_canvas_dpi(d);
                app.set_background_mode_name(bg_name.into());
            }
        });
    }

    /// Creates a new `Canvas` preloaded with the shared brush tip and paper grain arrays.
    fn create_fresh_canvas(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        dpi: u32,
        bg: CanvasBackground,
        pixel_format: PixelFormat,
    ) -> Canvas {
        let mut canvas = Canvas::new(
            device,
            width,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
            pixel_format,
        );
        canvas.dpi = dpi.clamp(72, 1200);
        canvas.background = bg;
        canvas.load_brush_textures(device, queue, &self.shared_tips, &self.shared_grains);
        canvas.transform.viewport_size = self.viewport_size;
        canvas.transform.fit_to_viewport();
        canvas
    }

    /// Switches active document tab in O(1) via `std::mem::replace`.
    fn switch_to_document(
        &mut self,
        index: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        app_weak: &slint::Weak<AppWindow>,
    ) {
        if index >= self.documents.len() || index == self.active_doc_idx {
            return;
        }
        let prev = self.active_doc_idx;
        self.documents[prev].dirty = self.document_dirty;
        self.documents[prev].autosave_needed = self.autosave_needed;
        self.documents[prev].transform_params = self.transform_params;

        let Some(next_canvas) = self.documents[index].stored_canvas.take() else {
            return;
        };
        let mut prev_canvas = std::mem::replace(&mut self.canvas, next_canvas);
        prev_canvas.offload_all_layers(device, queue);
        prev_canvas.trim_memory();
        self.documents[prev].stored_canvas = Some(prev_canvas);

        self.active_doc_idx = index;
        self.document_dirty = self.documents[index].dirty;
        self.autosave_needed = self.documents[index].autosave_needed;
        self.transform_params = self.documents[index].transform_params;
        self.canvas.transform.viewport_size = self.viewport_size;
        self.apply_active_brush_to_pipeline();
        self.sync_active_document_ui(app_weak);
        self.needs_redraw = true;
        self.nav_dirty = true;
    }

    /// Opens a brand-new tab with `new_canvas` and makes it active.
    fn push_and_activate_document(
        &mut self,
        new_canvas: Canvas,
        name: String,
        path: Option<PathBuf>,
        dirty: bool,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        app_weak: &slint::Weak<AppWindow>,
    ) {
        let prev = self.active_doc_idx;
        self.documents[prev].dirty = self.document_dirty;
        self.documents[prev].autosave_needed = self.autosave_needed;
        self.documents[prev].transform_params = self.transform_params;
        let mut prev_canvas = std::mem::replace(&mut self.canvas, new_canvas);
        prev_canvas.offload_all_layers(device, queue);
        prev_canvas.trim_memory();
        self.documents[prev].stored_canvas = Some(prev_canvas);

        let id = self.next_doc_id;
        self.next_doc_id += 1;
        self.documents.push(DocumentTabEntry {
            id,
            name,
            path,
            dirty,
            autosave_needed: dirty,
            transform_params: TransformParams::default(),
            stored_canvas: None,
        });
        self.active_doc_idx = self.documents.len() - 1;
        self.document_dirty = dirty;
        self.autosave_needed = dirty;
        self.transform_params = TransformParams::default();
        self.apply_active_brush_to_pipeline();
        self.sync_active_document_ui(app_weak);
        self.needs_redraw = true;
        self.nav_dirty = true;
    }

    /// Closes tab `index`. If it is the only open tab, resets it to a blank `Untitled` document.
    fn close_document(
        &mut self,
        index: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        app_weak: &slint::Weak<AppWindow>,
    ) {
        if index >= self.documents.len() {
            return;
        }
        if self.documents.len() == 1 {
            let (width, height, dpi, background, format) = new_canvas_args(&self.settings.borrow().new_canvas);
            self.canvas
                .reset_document(device, queue, width, height, dpi, background, format);
            self.documents[0].name = "Untitled".into();
            self.documents[0].path = None;
            self.documents[0].dirty = false;
            self.documents[0].autosave_needed = false;
            self.document_dirty = false;
            self.autosave_needed = false;
            self.transform_params = TransformParams::default();
            self.sync_active_document_ui(app_weak);
            self.needs_redraw = true;
            self.nav_dirty = true;
            return;
        }

        if index == self.active_doc_idx {
            self.documents.remove(index);
            let next_idx = index.min(self.documents.len() - 1);
            if let Some(next_canvas) = self.documents[next_idx].stored_canvas.take() {
                self.canvas = next_canvas;
            }
            self.active_doc_idx = next_idx;
            self.document_dirty = self.documents[next_idx].dirty;
            self.autosave_needed = self.documents[next_idx].autosave_needed;
            self.transform_params = self.documents[next_idx].transform_params;
            self.canvas.transform.viewport_size = self.viewport_size;
            self.apply_active_brush_to_pipeline();
            self.sync_active_document_ui(app_weak);
            self.needs_redraw = true;
            self.nav_dirty = true;
        } else {
            self.documents.remove(index);
            if index < self.active_doc_idx {
                self.active_doc_idx -= 1;
            }
            self.push_document_tabs_ui(app_weak);
        }
    }

    /// Copies the active raster layer (or strictly the pixels inside the active selection)
    /// into the cross-document clipboard cropped to its tight non-empty bounding box.
    fn copy_active_layer_or_selection(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<(u32, u32)> {
        let idx = self.canvas.active_layer_idx;
        if self.canvas.layers.get(idx)?.is_folder() {
            return None;
        }
        let layer_name = self.canvas.layers[idx].name.clone();
        let w = self.canvas.width;
        let h = self.canvas.height;
        let mut rgba = self.canvas.read_layer_pixels(idx, device, queue);
        if self.canvas.selection.active {
            for (i, &sv) in self.canvas.selection.data.iter().enumerate() {
                if sv < 128 {
                    let off = i * 4;
                    rgba[off..off + 4].fill(0);
                }
            }
        }

        let mut min_x = w;
        let mut min_y = h;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let mut found = false;
        for y in 0..h {
            let row = (y * w) as usize;
            for x in 0..w {
                if rgba[(row + x as usize) * 4 + 3] > 0 {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x + 1);
                    max_y = max_y.max(y + 1);
                    found = true;
                }
            }
        }
        if !found {
            return None;
        }

        let cw = max_x - min_x;
        let ch = max_y - min_y;
        let mut cropped = vec![0u8; (cw * ch * 4) as usize];
        for y in 0..ch {
            let src = (((min_y + y) * w + min_x) * 4) as usize;
            let dst = (y * cw * 4) as usize;
            let row_bytes = (cw * 4) as usize;
            cropped[dst..dst + row_bytes].copy_from_slice(&rgba[src..src + row_bytes]);
        }

        self.clipboard = Some(LayerClipboard {
            name: layer_name,
            width: cw,
            height: ch,
            rgba: cropped,
        });
        Some((cw, ch))
    }

    fn sync_selection_ui(&self, app_weak: &slint::Weak<AppWindow>) {
        let active = self.canvas.selection.active;
        let app_weak = app_weak.clone();
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = app_weak.upgrade() {
                app.set_selection_active(active);
            }
        });
    }

    fn sync_transform_ui(&self, app_weak: &slint::Weak<AppWindow>) {
        let active = self.canvas.is_transforming();
        let p = self.transform_params;
        let app_weak = app_weak.clone();
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = app_weak.upgrade() {
                app.set_transform_active(active);
                app.set_transform_tx(p.tx);
                app.set_transform_ty(p.ty);
                app.set_transform_scale_pct(p.scale_x.abs() * 100.0);
                app.set_transform_rot_deg(p.rotation.to_degrees());
            }
        });
    }

    fn sync_filter_ui(&self, app_weak: &slint::Weak<AppWindow>) {
        let active = self.canvas.active_filter_params();
        let app_weak = app_weak.clone();
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = app_weak.upgrade() {
                if let Some(params) = active {
                    let (u0, u1, u2) = filter_params_to_ui(params);
                    app.set_filter_kind(params.kind.as_str().into());
                    app.set_filter_title(params.kind.title().into());
                    app.set_filter_p0(u0);
                    app.set_filter_p1(u1);
                    app.set_filter_p2(u2);
                    app.set_filter_open(true);
                } else {
                    app.set_filter_open(false);
                }
            }
        });
    }

    fn sync_guides_ui(&self, app_weak: &slint::Weak<AppWindow>) {
        let g = self.canvas.guides;
        let shape_filled = self.shape_filled;
        let app_weak = app_weak.clone();
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = app_weak.upgrade() {
                app.set_grid_visible(g.grid.visible);
                app.set_grid_spacing(g.grid.spacing_px);
                app.set_grid_subdivisions(g.grid.subdivisions as f32);
                app.set_grid_snap(g.grid.snap);
                app.set_symmetry_mode(g.symmetry.mode.as_str().into());
                app.set_symmetry_center_x(g.symmetry.center.x * 100.0);
                app.set_symmetry_center_y(g.symmetry.center.y * 100.0);
                app.set_symmetry_radial_count(g.symmetry.radial_count as f32);
                app.set_perspective_mode(g.perspective.mode.as_str().into());
                app.set_perspective_horizon_y(g.perspective.horizon_y * 100.0);
                app.set_perspective_vp1_x(g.perspective.vp1_x * 100.0);
                app.set_perspective_vp2_x(g.perspective.vp2_x * 100.0);
                app.set_perspective_snap(g.perspective.snap_enabled);
                app.set_shape_filled(shape_filled);
            }
        });
    }

    fn effective_paint_color(&self) -> [f32; 4] {
        match self.color_slot {
            ActiveColorSlot::Sub => self.sub_color,
            ActiveColorSlot::Main | ActiveColorSlot::Transparent => self.main_color,
        }
    }

    fn sync_cursor_metrics(&mut self) {
        let s = self.pipeline.settings();
        self.canvas.cursor.radius_px = (s.radius * self.canvas.transform.zoom).max(2.0);
        self.canvas.cursor.aspect_ratio = s.aspect_ratio;
        self.canvas.cursor.rotation = self.canvas.transform.rotation;
    }

    fn active_brush_is_eraser(&self) -> bool {
        self.active_tool == ToolId::Eraser
            || self
                .brush_library
                .get(&self.active_brush_id)
                .is_some_and(|b| b.is_eraser)
    }

    fn apply_active_brush_to_pipeline(&mut self) {
        let Some(def) = self.brush_library.get(&self.active_brush_id).cloned() else {
            return;
        };
        let tip_idx = self.canvas.resolve_tip_index(&def.tip);
        let grain_idx = self.canvas.resolve_grain_index(&def.grain);
        let color = self.effective_paint_color();
        let runtime = def.to_runtime_settings(color, tip_idx, grain_idx);
        self.pipeline.set_settings(runtime);
        self.sync_cursor_metrics();
    }

    fn sync_view_metrics(&self, app_weak: &slint::Weak<AppWindow>) {
        let zoom_pct = self.canvas.transform.zoom * 100.0;
        let rot_deg = self
            .canvas
            .transform
            .rotation
            .to_degrees()
            .rem_euclid(360.0);
        let flipped = self.canvas.transform.flip_x;
        let nav_rect = self.canvas.navigator_viewport_rect();
        let app_weak = app_weak.clone();

        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = app_weak.upgrade() {
                app.set_zoom_percent(zoom_pct);
                app.set_rotation_deg(rot_deg);
                app.set_canvas_flipped_x(flipped);
                app.set_nav_rect_x(nav_rect[0]);
                app.set_nav_rect_y(nav_rect[1]);
                app.set_nav_rect_w(nav_rect[2]);
                app.set_nav_rect_h(nav_rect[3]);
            }
        });
    }

    fn push_color_ui(&self, app_weak: &slint::Weak<AppWindow>) {
        let main_c = rgba_to_slint(self.main_color);
        let sub_c = rgba_to_slint(self.sub_color);
        let cur_c = rgba_to_slint(self.effective_paint_color());
        let slot = self.color_slot.as_str();
        let transparent = self.color_slot == ActiveColorSlot::Transparent;
        let app_weak = app_weak.clone();

        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = app_weak.upgrade() {
                app.set_main_color(main_c);
                app.set_sub_color(sub_c);
                app.set_current_color(cur_c);
                app.set_active_color_slot(slot.into());
                app.set_transparent_color_active(transparent);
            }
        });
    }

    /// Records that the current color was painted with.
    fn remember_color(&mut self, app_weak: &slint::Weak<AppWindow>) {
        if !self.color_history.painted_with(self.effective_paint_color()) {
            return;
        }
        let colors: Vec<slint::Color> = self
            .color_history
            .colors()
            .iter()
            .map(|&[r, g, b, a]| slint::Color::from_argb_u8(a, r, g, b))
            .collect();
        let app_weak = app_weak.clone();

        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = app_weak.upgrade() {
                app.set_color_history(ModelRc::new(VecModel::from(colors)));
            }
        });
    }

    fn push_brush_ui(&self, app_weak: &slint::Weak<AppWindow>) {
        let rows = build_brush_rows(&self.brush_library, &self.active_brush_id);
        let active_id = self.active_brush_id.clone();
        let active_def = self.brush_library.get(&self.active_brush_id).cloned();
        let active_tool = self.active_tool.as_str();
        let app_weak = app_weak.clone();

        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = app_weak.upgrade() {
                app.set_brush_rows(ModelRc::new(VecModel::from(rows)));
                app.set_active_brush_id(active_id.into());
                app.set_active_tool(active_tool.into());
                if let Some(def) = active_def {
                    let s = &def.settings;
                    app.set_brush_preset_name(def.name.into());
                    app.set_brush_tip_id(def.tip.id_label().into());
                    app.set_brush_grain_id(def.grain.id_label().into());
                    app.set_brush_size(s.radius * 2.0);
                    app.set_brush_hardness(s.hardness);
                    app.set_brush_spacing(s.spacing_ratio);
                    app.set_brush_aspect_ratio(s.aspect_ratio);
                    app.set_brush_is_isotropic(s.is_isotropic);
                    app.set_brush_smudge_rate(s.smudge_rate);
                    app.set_brush_color_rate(s.color_rate);
                    app.set_brush_wet_edge(s.wet_edge);
                    app.set_brush_grain_depth(s.grain_depth);
                    app.set_brush_airbrush_enabled(s.airbrush_rate.is_some());
                    let smoother_name = match s.smoothing {
                        SmoothingMode::None => "None",
                        SmoothingMode::Weighted { .. } => "Weighted",
                        SmoothingMode::Stabilizer { .. } => "Stabilizer",
                    };
                    app.set_brush_smoother_name(smoother_name.into());
                }
            }
        });
    }

    fn tool_for_category(cat: BrushCategory, is_eraser: bool) -> ToolId {
        if is_eraser {
            return ToolId::Eraser;
        }
        match cat {
            BrushCategory::Pen => ToolId::Pen,
            BrushCategory::Pencil => ToolId::Pencil,
            BrushCategory::Airbrush => ToolId::Airbrush,
            BrushCategory::Paint | BrushCategory::Watercolor | BrushCategory::Custom => {
                ToolId::Brush
            }
            BrushCategory::Eraser => ToolId::Eraser,
        }
    }

    fn first_brush_for_tool(&self, tool: ToolId) -> Option<String> {
        let matches_tool = |b: &laminis_brush::BrushDefinition| match tool {
            ToolId::Pen => b.category == BrushCategory::Pen,
            ToolId::Pencil => b.category == BrushCategory::Pencil,
            ToolId::Brush => matches!(
                b.category,
                BrushCategory::Paint | BrushCategory::Watercolor | BrushCategory::Custom
            ),
            ToolId::Airbrush => b.category == BrushCategory::Airbrush,
            ToolId::Eraser => b.category == BrushCategory::Eraser || b.is_eraser,
            _ => false,
        };
        if !tool.is_paint_tool() {
            return None;
        }
        // Keep current brush if it already belongs to this tool category
        if let Some(cur) = self.brush_library.get(&self.active_brush_id) {
            if matches_tool(cur) {
                return Some(cur.id.clone());
            }
        }
        self.brush_library
            .all()
            .iter()
            .find(|b| matches_tool(b))
            .map(|b| b.id.clone())
    }
}

fn rgba_to_slint(c: [f32; 4]) -> slint::Color {
    slint::Color::from_argb_f32(c[3], c[0], c[1], c[2])
}

fn build_layer_rows(canvas: &Canvas) -> Vec<LayerRow> {
    // Display top-to-bottom (topmost painted layer at row 0, bottommost at the end).
    canvas
        .layers
        .iter()
        .enumerate()
        .rev()
        .filter(|&(i, _)| !is_hidden_by_collapsed_ancestor(&canvas.layers, i))
        .map(|(i, l)| LayerRow {
            id: l.id as i32,
            stack_index: i as i32,
            name: l.name.clone().into(),
            is_folder: l.is_folder(),
            expanded: l.is_expanded(),
            depth: layer_depth(&canvas.layers, i) as i32,
            visible: l.visible,
            opacity: l.opacity,
            blend_mode: l.blend_mode.name().into(),
            alpha_lock: l.alpha_lock,
            clip_to_below: l.clip_to_below,
            reference: l.reference,
            locked: l.locked,
            active: i == canvas.active_layer_idx,
        })
        .collect()
}

fn push_layer_ui(canvas: &Canvas, app_weak: &slint::Weak<AppWindow>) {
    let rows = build_layer_rows(canvas);
    let active_idx = canvas.active_layer_idx as i32;
    let active_info = canvas.layers.get(canvas.active_layer_idx).map(|l| {
        (
            l.name.clone(),
            l.opacity * 100.0,
            l.blend_mode.name().to_string(),
            l.visible,
            l.alpha_lock,
            l.clip_to_below,
            l.reference,
            l.locked,
            l.is_folder(),
        )
    });
    let app_weak = app_weak.clone();

    let _ = slint::invoke_from_event_loop(move || {
        if let Some(app) = app_weak.upgrade() {
            app.set_layer_rows(ModelRc::new(VecModel::from(rows)));
            app.set_active_layer_index(active_idx);
            if let Some((name, op, blend, visible, alpha_lock, clip, reference, locked, is_folder)) =
                active_info
            {
                app.set_active_layer_name(name.into());
                app.set_active_layer_opacity(op);
                app.set_active_layer_blend(blend.into());
                app.set_active_layer_visible(visible);
                app.set_active_layer_alpha_lock(alpha_lock);
                app.set_active_layer_clip(clip);
                app.set_active_layer_reference(reference);
                app.set_active_layer_locked(locked);
                app.set_active_layer_is_folder(is_folder);
            }
        }
    });
}

fn build_brush_rows(library: &BrushLibrary, active_id: &str) -> Vec<BrushRow> {
    library
        .all()
        .iter()
        .map(|b| BrushRow {
            id: b.id.clone().into(),
            name: b.name.clone().into(),
            category: b.category.name().into(),
            icon: b.icon.clone().into(),
            is_eraser: b.is_eraser,
            active: b.id == active_id,
        })
        .collect()
}

struct PendingConflict {
    action_id: String,
    binding_index: Option<usize>,
    stroke: KeyStroke,
}

#[derive(Default)]
struct ShortcutUiState {
    search_text: String,
    selected_categories: Vec<String>,
    filter_modified: bool,
    filter_conflicts: bool,
    filter_unbound: bool,
    search_stroke: Option<KeyStroke>,
    selected_action_id: String,
    editing_binding_index: Option<usize>,
    mod_ctrl: bool,
    mod_shift: bool,
    mod_alt: bool,
    capturing: bool,
    capture_ctrl: bool,
    capture_shift: bool,
    capture_alt: bool,
    capture_meta: bool,
    collapsed_categories: std::collections::BTreeSet<String>,
    pending_conflict: Option<PendingConflict>,
}

impl ShortcutUiState {
    fn search_query(&self) -> SearchQuery {
        let mut filters = Vec::new();
        if self.filter_modified {
            filters.push(SearchFilter::Modified);
        }
        if self.filter_conflicts {
            filters.push(SearchFilter::Conflicts);
        }
        if self.filter_unbound {
            filters.push(SearchFilter::Unbound);
        }
        SearchQuery {
            text: self.search_text.clone(),
            stroke: self.search_stroke.clone(),
            categories: self.selected_categories.clone(),
            filters,
        }
    }

    fn active_filter_count(&self) -> i32 {
        self.selected_categories.len() as i32
            + i32::from(self.filter_modified)
            + i32::from(self.filter_conflicts)
            + i32::from(self.filter_unbound)
    }
}

fn qmk_keycode_to_label_and_id(kc: &str) -> (&'static str, String) {
    match kc {
        "KC_ESC" => ("Esc", "escape".into()),
        "KC_MINS" => ("-", "minus".into()),
        "KC_EQL" => ("=", "equal".into()),
        "KC_BSPC" => ("Bksp", "backspace".into()),
        "KC_GRV" => ("`", "`".into()),
        "KC_TAB" => ("Tab", "tab".into()),
        "KC_LBRC" => ("[", "[".into()),
        "KC_RBRC" => ("]", "]".into()),
        "KC_BSLS" => ("\\", "\\".into()),
        "KC_DEL" => ("Del", "delete".into()),
        "KC_CAPS" => ("Caps", "capslock".into()),
        "KC_SCLN" => (";", ";".into()),
        "KC_QUOT" => ("'", "'".into()),
        "KC_ENT" => ("Enter", "return".into()),
        "KC_PGUP" => ("PgUp", "pageup".into()),
        "KC_LSFT" => ("Shift", "mod:shift".into()),
        "KC_COMM" => (",", ",".into()),
        "KC_DOT" => (".", ".".into()),
        "KC_SLSH" => ("/", "/".into()),
        "KC_RSFT" => ("Shift", "mod:shift".into()),
        "KC_UP" => ("Up", "up".into()),
        "KC_PGDN" => ("PgDn", "pagedown".into()),
        "KC_LCTL" => ("Ctrl", "mod:ctrl".into()),
        "KC_LGUI" => ("Super", "mod:meta".into()),
        "KC_LALT" => ("Alt", "mod:alt".into()),
        "KC_SPC" => ("Space", "space".into()),
        "KC_RALT" => ("Alt", "mod:alt".into()),
        "KC_RGUI" => ("Super", "mod:meta".into()),
        "KC_RCTL" => ("Ctrl", "mod:ctrl".into()),
        "KC_LEFT" => ("Left", "left".into()),
        "KC_DOWN" => ("Down", "down".into()),
        "KC_RGHT" => ("Right", "right".into()),
        other => {
            if let Some(rest) = other.strip_prefix("KC_") {
                if rest.len() == 1 {
                    let ch = rest.to_ascii_lowercase();
                    // Return static str by leaking at most 36 ASCII keys or matching:
                    let label = match rest {
                        "A" => "A",
                        "B" => "B",
                        "C" => "C",
                        "D" => "D",
                        "E" => "E",
                        "F" => "F",
                        "G" => "G",
                        "H" => "H",
                        "I" => "I",
                        "J" => "J",
                        "K" => "K",
                        "L" => "L",
                        "M" => "M",
                        "N" => "N",
                        "O" => "O",
                        "P" => "P",
                        "Q" => "Q",
                        "R" => "R",
                        "S" => "S",
                        "T" => "T",
                        "U" => "U",
                        "V" => "V",
                        "W" => "W",
                        "X" => "X",
                        "Y" => "Y",
                        "Z" => "Z",
                        "0" => "0",
                        "1" => "1",
                        "2" => "2",
                        "3" => "3",
                        "4" => "4",
                        "5" => "5",
                        "6" => "6",
                        "7" => "7",
                        "8" => "8",
                        "9" => "9",
                        _ => "",
                    };
                    if !label.is_empty() {
                        return (label, ch);
                    }
                }
            }
            ("", String::new())
        }
    }
}

fn build_keyboard_keys(keymap: &Keymap, state: &ShortcutUiState) -> (Vec<KeyboardKey>, f32, f32) {
    let Some(preset) = origiri_keyboard::find_builtin_preset("us_ansi") else {
        return (Vec::new(), 15.0, 5.0);
    };
    let Ok(layouts) = preset.parse_layouts() else {
        return (Vec::new(), 15.0, 5.0);
    };
    let Some(layout) = layouts.first() else {
        return (Vec::new(), 15.0, 5.0);
    };
    let keycodes: Vec<String> = preset
        .parse_keymap()
        .ok()
        .and_then(|km| km.base_layer().map(|l| l.to_vec()))
        .unwrap_or_default();

    let (active_ctrl, active_shift, active_alt, active_meta) = if state.capturing {
        (
            state.capture_ctrl,
            state.capture_shift,
            state.capture_alt,
            state.capture_meta,
        )
    } else {
        (state.mod_ctrl, state.mod_shift, state.mod_alt, false)
    };
    let mods = Modifiers::new(active_ctrl, active_shift, active_alt, active_meta);
    let highlighted_keys = keymap.engine().keys_for_modifiers(mods);
    let selected_key = if state.capturing {
        None
    } else {
        state.search_stroke.as_ref().and_then(|s| s.key_id())
    };

    let keys = layout
        .keys
        .iter()
        .enumerate()
        .map(|(idx, geom)| {
            let kc = keycodes.get(idx).map(|s| s.as_str()).unwrap_or("");
            let (label, id) = qmk_keycode_to_label_and_id(kc);
            let is_mod_selected = match id.as_str() {
                "mod:ctrl" => active_ctrl,
                "mod:shift" => active_shift,
                "mod:alt" => active_alt,
                "mod:meta" => active_meta,
                _ => false,
            };
            let selected = is_mod_selected || selected_key.is_some_and(|k| k == id);
            let highlighted = !id.starts_with("mod:") && highlighted_keys.contains_key(&id);
            let muted = !selected && !highlighted && !id.starts_with("mod:");
            KeyboardKey {
                id: id.into(),
                label: label.into(),
                sub_label: "".into(),
                x: geom.x,
                y: geom.y,
                w: geom.w,
                h: geom.h,
                selected,
                highlighted,
                muted,
            }
        })
        .collect();

    (keys, layout.width_u, layout.height_u)
}

fn refresh_shortcut_ui(app: &AppWindow, keymap: &Keymap, state: &ShortcutUiState) {
    let engine = keymap.engine();
    let query = state.search_query();

    // Category filter options
    let cat_options: Vec<ShortcutCategoryOption> = engine
        .registry()
        .categories()
        .into_iter()
        .map(|c| ShortcutCategoryOption {
            selected: state.selected_categories.iter().any(|sc| sc == c),
            label: slint::SharedString::from(c),
        })
        .collect();
    app.global::<Shortcuts>().set_category_options(ModelRc::new(VecModel::from(cat_options)));
    app.global::<Shortcuts>().set_active_filter_count(state.active_filter_count());

    // Action items
    let action_items: Vec<ShortcutActionItem> = engine
        .search(&query)
        .into_iter()
        .map(|entry| {
            let binding_items: Vec<ShortcutBindingItem> = entry
                .bindings
                .iter()
                .map(|stroke| {
                    let conflict = entry.conflicts.iter().any(|c| &c.stroke == stroke);
                    let tokens: Vec<slint::SharedString> = stroke
                        .to_tokens()
                        .into_iter()
                        .map(slint::SharedString::from)
                        .collect();
                    ShortcutBindingItem {
                        tokens: ModelRc::new(VecModel::from(tokens)),
                        label: stroke.to_string().into(),
                        conflict,
                    }
                })
                .collect();
            let default_label = entry
                .action
                .default_bindings
                .iter()
                .map(|b| b.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            ShortcutActionItem {
                id: entry.action.id.into(),
                label: entry.action.label.into(),
                category: entry.action.category.into(),
                description: entry.action.description.into(),
                context: entry.action.context.into(),
                default_label: default_label.into(),
                bindings: ModelRc::new(VecModel::from(binding_items)),
                is_modified: entry.is_modified,
                has_conflict: !entry.conflicts.is_empty(),
            }
        })
        .collect();

    // Update selected action detail if present
    if !state.selected_action_id.is_empty() {
        if let Some(sel) = action_items
            .iter()
            .find(|a| a.id.as_str() == state.selected_action_id)
            .cloned()
        {
            app.global::<Shortcuts>().set_selected_action(sel);
        } else if let Some(def) = engine.registry().get(&state.selected_action_id) {
            let default_label = def
                .default_bindings
                .iter()
                .map(|b| b.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            app.global::<Shortcuts>().set_selected_action(ShortcutActionItem {
                id: def.id.clone().into(),
                label: def.label.clone().into(),
                category: def.category.clone().into(),
                description: def.description.clone().into(),
                context: def.context.clone().into(),
                default_label: default_label.into(),
                bindings: ModelRc::default(),
                is_modified: engine.is_modified(&def.id),
                has_conflict: false,
            });
        }
    }
    let force_expand_sections =
        !state.search_text.trim().is_empty() || state.search_stroke.is_some();
    let category_groups: Vec<ShortcutCategoryGroup> = engine
        .registry()
        .categories()
        .into_iter()
        .filter_map(|cat| {
            let items: Vec<ShortcutActionItem> = action_items
                .iter()
                .filter(|item| item.category.as_str() == cat)
                .cloned()
                .collect();
            if items.is_empty() {
                return None;
            }
            let count = items.len() as i32;
            let expanded = force_expand_sections || !state.collapsed_categories.contains(cat);
            Some(ShortcutCategoryGroup {
                category: slint::SharedString::from(cat),
                expanded,
                count,
                items: ModelRc::new(VecModel::from(items)),
            })
        })
        .collect();
    app.global::<Shortcuts>().set_category_groups(ModelRc::new(VecModel::from(category_groups)));
    app.global::<Shortcuts>().set_action_items(ModelRc::new(VecModel::from(action_items)));

    // By-shortcut items
    let key_groups: Vec<ShortcutKeyGroupItem> = engine
        .by_shortcut(&query)
        .into_iter()
        .map(|row| {
            let tokens: Vec<slint::SharedString> = row
                .stroke
                .to_tokens()
                .into_iter()
                .map(slint::SharedString::from)
                .collect();
            let action_labels = row
                .actions
                .iter()
                .map(|d| d.label.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            ShortcutKeyGroupItem {
                stroke_label: row.stroke.to_string().into(),
                tokens: ModelRc::new(VecModel::from(tokens)),
                action_labels: action_labels.into(),
                has_conflict: row.has_conflict,
            }
        })
        .collect();
    app.global::<Shortcuts>().set_key_groups(ModelRc::new(VecModel::from(key_groups)));

    // Search key tokens
    let search_tokens: Vec<slint::SharedString> = state
        .search_stroke
        .as_ref()
        .map(|s| {
            s.to_tokens()
                .into_iter()
                .map(slint::SharedString::from)
                .collect()
        })
        .unwrap_or_default();
    app.global::<Shortcuts>().set_search_key_tokens(ModelRc::new(VecModel::from(search_tokens)));

    // Keyboard view keys (update in-place when length matches so Keycap instances are preserved)
    let (kb_keys, kb_w, kb_h) = build_keyboard_keys(keymap, state);
    let existing = app.global::<Shortcuts>().get_keyboard_keys();
    if let Some(vec_model) = existing.as_any().downcast_ref::<VecModel<KeyboardKey>>()
        && vec_model.row_count() == kb_keys.len()
    {
        for (i, item) in kb_keys.into_iter().enumerate() {
            vec_model.set_row_data(i, item);
        }
    } else {
        app.global::<Shortcuts>().set_keyboard_keys(ModelRc::new(VecModel::from(kb_keys)));
    }
    app.global::<Shortcuts>().set_keyboard_width_u(kb_w);
    app.global::<Shortcuts>().set_keyboard_height_u(kb_h);

    // Pending conflict banner
    let conflict_info = if let Some(ref pending) = state.pending_conflict {
        let action_id = &pending.action_id;
        let stroke = &pending.stroke;
        let action_label = engine
            .registry()
            .get(action_id)
            .map(|d| d.label.clone())
            .unwrap_or_else(|| action_id.clone());
        let conflicting = engine
            .find_conflicts(action_id, stroke)
            .into_iter()
            .map(|c| c.action_label)
            .collect::<Vec<_>>()
            .join(", ");
        let tokens: Vec<slint::SharedString> = stroke
            .to_tokens()
            .into_iter()
            .map(slint::SharedString::from)
            .collect();
        ShortcutConflictInfo {
            active: true,
            action_id: action_id.clone().into(),
            action_label: action_label.into(),
            stroke_label: stroke.to_string().into(),
            tokens: ModelRc::new(VecModel::from(tokens)),
            conflicting_labels: conflicting.into(),
        }
    } else {
        ShortcutConflictInfo {
            active: false,
            action_id: "".into(),
            action_label: "".into(),
            stroke_label: "".into(),
            tokens: ModelRc::default(),
            conflicting_labels: "".into(),
        }
    };
    app.global::<Shortcuts>().set_pending_conflict(conflict_info);

    // Preset selector state
    let preset_names: Vec<slint::SharedString> = engine
        .presets()
        .iter()
        .map(|p| slint::SharedString::from(p.name.as_str()))
        .collect();
    app.global::<Shortcuts>().set_preset_names(ModelRc::new(VecModel::from(preset_names)));
    app.global::<Shortcuts>().set_active_preset_name(engine.active_preset_name().unwrap_or("Default").into());
    app.global::<Shortcuts>().set_active_preset_is_custom(engine.active_preset_is_custom());

    // Sync menu bar shortcut badges with live Keymap
    let tokens_for = |action: ShortcutAction| -> ModelRc<slint::SharedString> {
        let vec: Vec<slint::SharedString> = engine
            .bindings_for(action.id())
            .first()
            .map(|s| {
                s.to_tokens()
                    .into_iter()
                    .map(slint::SharedString::from)
                    .collect()
            })
            .unwrap_or_default();
        ModelRc::new(VecModel::from(vec))
    };
    app.set_menu_shortcuts(MenuShortcuts {
        new_canvas: tokens_for(ShortcutAction::NewCanvas),
        open: tokens_for(ShortcutAction::LoadProject),
        close_tab: tokens_for(ShortcutAction::CloseDocument),
        save: tokens_for(ShortcutAction::SaveProject),
        save_as: tokens_for(ShortcutAction::SaveProjectAs),
        export_png: tokens_for(ShortcutAction::ExportPng),
        export_ora: tokens_for(ShortcutAction::ExportOra),
        undo: tokens_for(ShortcutAction::Undo),
        redo: tokens_for(ShortcutAction::Redo),
        copy: tokens_for(ShortcutAction::CopyLayer),
        paste: tokens_for(ShortcutAction::PasteLayer),
        transform: tokens_for(ShortcutAction::TransformLayer),
        delete_selected: tokens_for(ShortcutAction::DeleteSelected),
        settings: tokens_for(ShortcutAction::Settings),
        swap_color: tokens_for(ShortcutAction::SwapMainSubColor),
        transparent_color: tokens_for(ShortcutAction::ToggleTransparentColor),
        select_all: tokens_for(ShortcutAction::SelectAll),
        deselect: tokens_for(ShortcutAction::Deselect),
        invert_selection: tokens_for(ShortcutAction::InvertSelection),
        filter_hsl: tokens_for(ShortcutAction::FilterHsl),
        filter_levels: tokens_for(ShortcutAction::FilterLevels),
        filter_invert: tokens_for(ShortcutAction::FilterInvert),
        fit: tokens_for(ShortcutAction::FitToWindow),
        zoom_100: tokens_for(ShortcutAction::Zoom100),
        zoom_in: tokens_for(ShortcutAction::ZoomIn),
        zoom_out: tokens_for(ShortcutAction::ZoomOut),
        flip_x: tokens_for(ShortcutAction::FlipHorizontal),
        rotate_ccw: tokens_for(ShortcutAction::RotateCcw),
        rotate_cw: tokens_for(ShortcutAction::RotateCw),
        rotate_reset: tokens_for(ShortcutAction::ResetRotation),
        cycle_bg: tokens_for(ShortcutAction::CycleBackground),
        toggle_grid: tokens_for(ShortcutAction::ToggleGrid),
        cycle_symmetry: tokens_for(ShortcutAction::CycleSymmetry),
        cycle_perspective: tokens_for(ShortcutAction::CyclePerspective),
    });
}

fn main() -> Result<()> {
    let app_paths = AppPaths::resolve();
    if let Some(ref paths) = app_paths {
        if let Err(err) = paths.ensure_dirs() {
            eprintln!("[laminis] Failed to initialize user data directories: {err}");
        }
    }
    let brushes_dir = app_paths.as_ref().map(|p| p.brushes_dir());
    let workspace_path = app_paths.as_ref().map(|p| p.workspace_path());
    let keymap_path = app_paths.as_ref().map(|p| p.keymap_path());
    let settings_path = app_paths.as_ref().map(|p| p.settings_path());
    let settings = settings_path.as_deref().map(Settings::load_from_file).unwrap_or_default();
    let recovery_path = app_paths
        .as_ref()
        .map(|p| p.autosave_dir().join("recovery.laminis"));

    slint::BackendSelector::new()
        .require_wgpu_30(slint::wgpu_30::WGPUConfiguration::Automatic(
            ViewportBridge::recommended_wgpu_settings(),
        ))
        .with_winit_window_attributes_hook(origiri_appearance::window_attributes)
        .select()?;

    let app = AppWindow::new()?;
    let appearance = ilo_paint_shell::theme::Appearance::new(settings.theme.to_settings());
    appearance.attach(&app);
    let settings = Rc::new(RefCell::new(settings));

    let current_doc_path: Arc<Mutex<Option<PathBuf>>> = Arc::new(Mutex::new(None));
    let async_file_events: Arc<Mutex<Vec<CanvasEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let allow_close = Rc::new(Cell::new(false));

    // Check for crash recovery autosave snapshot on startup
    if let Some(ref rec) = recovery_path {
        if rec.exists() {
            app.set_recovery_open(true);
        }
    }

    let keymap = Rc::new(RefCell::new(
        keymap_path
            .as_deref()
            .map(Keymap::load_from_file)
            .unwrap_or_default(),
    ));
    let shortcut_ui = Rc::new(RefCell::new(ShortcutUiState::default()));
    refresh_shortcut_ui(&app, &keymap.borrow(), &shortcut_ui.borrow());

    let canvas_gpu: Rc<RefCell<Option<CanvasGpu>>> = Rc::new(RefCell::new(None));
    let canvas_events: Rc<RefCell<Vec<CanvasEvent>>> = Rc::new(RefCell::new(Vec::new()));
    let pane_origin: Rc<RefCell<(f32, f32)>> = Rc::new(RefCell::new((44.0, 64.0)));
    let canvas_rect: Rc<RefCell<Rect>> = Rc::new(RefCell::new(Rect {
        x: 44.0 + 250.0,
        y: 64.0,
        w: 760.0,
        h: 720.0,
    }));

    // Native pen tablet backend is initialized in RenderingSetup once the winit window exists.
    let tablet_manager = Rc::new(RefCell::new(TabletManager::new_fallback()));
    app.set_tablet_info("Tablet: Fallback".into());

    // Pen tablet polling timer (125 Hz)
    let _tablet_timer = slint::Timer::default();
    _tablet_timer.start(
        slint::TimerMode::Repeated,
        std::time::Duration::from_millis(8),
        {
            let tablet = tablet_manager.clone();
            let events = canvas_events.clone();
            let canvas_rect = canvas_rect.clone();
            let app_weak = app.as_weak();
            let mut tablet_drawing = false;

            move || {
                let mut mgr = tablet.borrow_mut();
                let Ok(tablet_events) = mgr.pump_events() else {
                    return;
                };
                if tablet_events.is_empty() {
                    return;
                }
                let rect = *canvas_rect.borrow();
                let mut ev_guard = events.borrow_mut();
                let mut needs_redraw = false;

                for tev in tablet_events {
                    match tev {
                        TabletEvent::Down { kind, pose, .. } => {
                            let wx = pose.position.x;
                            let wy = pose.position.y;
                            if wx >= rect.x
                                && wx <= rect.x + rect.w
                                && wy >= rect.y
                                && wy <= rect.y + rect.h
                            {
                                let local_pos = Vec2::new(wx - rect.x, wy - rect.y);
                                ev_guard.push(CanvasEvent::CursorMove { pos: local_pos });
                                if mgr.active_tool().is_some_and(|t| t.barrel1_pressed) {
                                    ev_guard.push(CanvasEvent::Eyedropper { pos: local_pos });
                                    needs_redraw = true;
                                } else {
                                    tablet_drawing = true;
                                    ev_guard.push(CanvasEvent::StrokeStart {
                                        pos: local_pos,
                                        pressure: pose.pressure,
                                        tilt: pose.tilt.unwrap_or(Vec2::ZERO),
                                        is_eraser: kind.is_eraser(),
                                    });
                                    needs_redraw = true;
                                }
                            }
                        }
                        TabletEvent::Motion { pose, is_down, .. } => {
                            let wx = pose.position.x;
                            let wy = pose.position.y;
                            if wx >= rect.x
                                && wx <= rect.x + rect.w
                                && wy >= rect.y
                                && wy <= rect.y + rect.h
                            {
                                let local_pos = Vec2::new(wx - rect.x, wy - rect.y);
                                ev_guard.push(CanvasEvent::CursorMove { pos: local_pos });
                                needs_redraw = true;
                                if tablet_drawing && is_down {
                                    ev_guard.push(CanvasEvent::StrokeMove {
                                        pos: local_pos,
                                        pressure: pose.pressure,
                                        tilt: pose.tilt.unwrap_or(Vec2::ZERO),
                                    });
                                }
                            }
                        }
                        TabletEvent::Up { pose, .. } => {
                            if tablet_drawing {
                                tablet_drawing = false;
                                let local_pos =
                                    Vec2::new(pose.position.x - rect.x, pose.position.y - rect.y);
                                ev_guard.push(CanvasEvent::StrokeEnd { pos: local_pos });
                                needs_redraw = true;
                            }
                        }
                        TabletEvent::Button {
                            button: StylusButton::Barrel1,
                            pressed: true,
                            ..
                        } => {
                            if let Some(pose) = mgr.last_pose() {
                                let wx = pose.position.x;
                                let wy = pose.position.y;
                                if wx >= rect.x
                                    && wx <= rect.x + rect.w
                                    && wy >= rect.y
                                    && wy <= rect.y + rect.h
                                {
                                    let local_pos = Vec2::new(wx - rect.x, wy - rect.y);
                                    ev_guard.push(CanvasEvent::Eyedropper { pos: local_pos });
                                    needs_redraw = true;
                                }
                            }
                        }
                        TabletEvent::ProximityOut { .. } => {
                            ev_guard.push(CanvasEvent::CursorLeave);
                            needs_redraw = true;
                            if tablet_drawing {
                                tablet_drawing = false;
                                ev_guard.push(CanvasEvent::StrokeEnd { pos: Vec2::ZERO });
                            }
                        }
                        _ => {}
                    }
                }

                if needs_redraw {
                    if let Some(app) = app_weak.upgrade() {
                        app.window().request_redraw();
                    }
                }
            }
        },
    );

    // Animated Marching Ants timer (12 Hz, completely idle when no selection is active)
    let _ants_timer = slint::Timer::default();
    _ants_timer.start(
        slint::TimerMode::Repeated,
        std::time::Duration::from_millis(80),
        {
            let events = canvas_events.clone();
            let app_weak = app.as_weak();
            move || {
                if let Some(app) = app_weak.upgrade() {
                    if app.get_selection_active() {
                        events
                            .borrow_mut()
                            .push(CanvasEvent::TickMarchingAnts { dt: 0.08 });
                        app.window().request_redraw();
                    }
                }
            }
        },
    );

    // Periodic atomic autosave timer, while the document has unsaved edits
    let minutes = |settings: &Settings| std::time::Duration::from_secs(60 * u64::from(settings.autosave_minutes));
    let autosave_timer = Rc::new(slint::Timer::default());
    if let Some(rec_path) = recovery_path.clone() {
        autosave_timer.start(
            slint::TimerMode::Repeated,
            minutes(&settings.borrow()),
            {
                let events = canvas_events.clone();
                let app_weak = app.as_weak();
                move || {
                    if let Some(app) = app_weak.upgrade() {
                        if app.get_document_dirty() {
                            events.borrow_mut().push(CanvasEvent::AutosaveToPath {
                                path: rec_path.clone(),
                            });
                            app.window().request_redraw();
                        }
                    }
                }
            },
        );
    }

    {
        let shown = Cell::new(settings.borrow().autosave_minutes);
        settings::attach(&app, &appearance, settings.clone(), settings_path, move |new| {
            // Setting the interval starts the wait again: only when it changed.
            if shown.replace(new.autosave_minutes) != new.autosave_minutes {
                autosave_timer.set_interval(minutes(new));
            }
        });
    }

    // Intercept window close if there are unsaved changes
    {
        let allow = allow_close.clone();
        let rec = recovery_path.clone();
        let aw = app.as_weak();
        app.window().on_close_requested(move || {
            if allow.get() {
                if let Some(ref p) = rec {
                    let _ = std::fs::remove_file(p);
                }
                return slint::CloseRequestResponse::HideWindow;
            }
            if let Some(app) = aw.upgrade() {
                if app.get_any_document_dirty() || app.get_document_dirty() {
                    app.set_unsaved_exit_open(true);
                    return slint::CloseRequestResponse::KeepWindowShown;
                }
            }
            if let Some(ref p) = rec {
                let _ = std::fs::remove_file(p);
            }
            slint::CloseRequestResponse::HideWindow
        });
    }

    // Load persisted workspace layout (or default CLIP STUDIO 3-column dock)
    let cells_model: Rc<VecModel<PaneCell>> = Rc::new(VecModel::default());
    let pane_state = Rc::new(RefCell::new(
        workspace_path
            .as_deref()
            .map(PaneState::load_from_file)
            .unwrap_or_default(),
    ));
    app.set_pane_cells(ModelRc::from(cells_model.clone()));
    let picker_items = picker_menu_entries(&pane_state.borrow().registry, &app.global::<MenuIcons>());
    app.set_pane_picker_items(ModelRc::new(VecModel::from(picker_items)));
    relayout_panes(
        &pane_state,
        *pane_origin.borrow(),
        &canvas_rect,
        &cells_model,
    );

    // GPU rendering notifier
    let notifier_canvas = canvas_gpu.clone();
    let notifier_events = canvas_events.clone();
    let notifier_async_events = async_file_events.clone();
    let notifier_app = app.as_weak();
    let notifier_tablet = tablet_manager.clone();
    let notifier_settings = settings.clone();
    let setup_brushes_dir = brushes_dir.clone();
    let setup_recovery_path = recovery_path.clone();
    let setup_doc_path = current_doc_path.clone();
    app.window().set_rendering_notifier(move |state, graphics_api| {
        let slint::GraphicsAPI::WGPU30 { device, queue, .. } = graphics_api else {
            return;
        };
        match state {
            slint::RenderingState::RenderingSetup => {
                if let Some(app) = notifier_app.upgrade() {
                    let window_handle = Arc::new(app.window().window_handle());
                    match TabletManager::new_from_window(&window_handle) {
                        Ok(mgr) => {
                            eprintln!("[laminis] Native pen tablet backend connected");
                            *notifier_tablet.borrow_mut() = mgr;
                            app.set_tablet_info("Tablet: Native".into());
                        }
                        Err(err) => {
                            eprintln!("[laminis] Native pen tablet unavailable ({err}), fallback active");
                            app.set_tablet_info("Tablet: Fallback".into());
                        }
                    }
                }
                let bridge = ViewportBridge::new(960, 640);
                let nav_bridge = ViewportBridge::new(NAV_THUMB_SIZE, NAV_THUMB_SIZE);
                let mut canvas = Canvas::new(
                    device,
                    2048,
                    2048,
                    wgpu::TextureFormat::Rgba8Unorm,
                    PixelFormat::default(),
                );
                let (width, height, dpi, background, format) = new_canvas_args(&notifier_settings.borrow().new_canvas);
                canvas.reset_document(device, queue, width, height, dpi, background, format);
                let tips = builtin_tip_textures();
                let grains = builtin_grain_textures();
                canvas.load_brush_textures(device, queue, &tips, &grains);

                let brush_library = setup_brushes_dir
                    .as_deref()
                    .map(BrushLibrary::load_from_dir)
                    .unwrap_or_else(BrushLibrary::with_defaults);
                let active_brush_id = brush_library
                    .all()
                    .first()
                    .map(|b| b.id.clone())
                    .unwrap_or_else(|| "g-pen".to_string());

                let mut created = CanvasGpu {
                    settings: notifier_settings.clone(),
                    canvas,
                    documents: vec![DocumentTabEntry {
                        id: 1,
                        name: "Untitled".into(),
                        path: None,
                        dirty: false,
                        autosave_needed: false,
                        transform_params: TransformParams::default(),
                        stored_canvas: None,
                    }],
                    active_doc_idx: 0,
                    next_doc_id: 2,
                    viewport_size: Vec2::new(960.0, 640.0),
                    shared_tips: tips,
                    shared_grains: grains,
                    clipboard: None,
                    current_doc_path: setup_doc_path.clone(),
                    bridge,
                    nav_bridge,
                    pipeline: StrokePipeline::default(),
                    brush_library,
                    active_brush_id,
                    active_tool: ToolId::Pen,
                    brushes_dir: setup_brushes_dir.clone(),
                    recovery_path: setup_recovery_path.clone(),
                    main_color: [0.12, 0.12, 0.15, 1.0],
                    sub_color: [1.0, 1.0, 1.0, 1.0],
                    color_slot: ActiveColorSlot::Main,
                    last_paint_slot: ActiveColorSlot::Main,
                    color_history: ColorHistory::default(),
                    fill_settings: FillSettings::default(),
                    selection_mode: SelectionMode::Replace,
                    lasso_points: Vec::new(),
                    lasso_mode: SelectionMode::Replace,
                    transform_params: TransformParams::default(),
                    shape_filled: false,
                    perspective_lock: None,
                    document_dirty: false,
                    autosave_needed: false,
                    start_time: Instant::now(),
                    needs_redraw: true,
                    nav_dirty: true,
                    initialized: false,
                };
                created.apply_active_brush_to_pipeline();
                created.push_brush_ui(&notifier_app);
                created.push_color_ui(&notifier_app);
                created.sync_active_document_ui(&notifier_app);

                if let Some(app) = notifier_app.upgrade() {
                    app.window().request_redraw();
                }
                *notifier_canvas.borrow_mut() = Some(created);
            }
            slint::RenderingState::BeforeRendering => {
                let mut canvas_guard = notifier_canvas.borrow_mut();
                if let Some(cg) = canvas_guard.as_mut() {
                    let mut events: Vec<CanvasEvent> = notifier_events.borrow_mut().drain(..).collect();
                    if let Ok(mut guard) = notifier_async_events.lock() {
                        events.extend(guard.drain(..));
                    }
                    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("Canvas Command Encoder"),
                    });
                    let mut did_paint = false;
                    let mut layers_changed = false;
                    let mut view_changed = false;
                    let mut mark_dirty = false;
                    let mut last_cursor_canvas: Option<Vec2> = None;

                    for ev in events {
                        match ev {
                            CanvasEvent::Resize { width, height } => {
                                cg.bridge.resize(width, height);
                                cg.viewport_size = Vec2::new(width as f32, height as f32);
                                cg.canvas.transform.viewport_size = cg.viewport_size;
                                if !cg.initialized {
                                    cg.canvas.transform.fit_to_viewport();
                                    cg.initialized = true;
                                }
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                                view_changed = true;
                            }
                            CanvasEvent::CursorMove { pos } => {
                                cg.canvas.cursor.screen_pos = pos;
                                cg.canvas.cursor.visible = cg.active_tool.is_paint_tool();
                                cg.sync_cursor_metrics();
                                last_cursor_canvas = Some(cg.canvas.transform.screen_to_canvas(pos));
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::CursorLeave => {
                                if cg.canvas.cursor.visible {
                                    cg.canvas.cursor.visible = false;
                                    cg.needs_redraw = true;
                                }
                            }
                            CanvasEvent::StrokeStart { pos, pressure, tilt, is_eraser } => {
                                if cg.canvas.is_filtering() {
                                    continue;
                                }
                                let erase = is_eraser
                                    || cg.active_brush_is_eraser()
                                    || cg.color_slot == ActiveColorSlot::Transparent;
                                cg.canvas.begin_stroke(if erase {
                                    StrokeBlendMode::Erase
                                } else {
                                    StrokeBlendMode::Normal
                                });

                                let mut settings = cg.pipeline.settings().clone();
                                settings.color = if erase {
                                    [1.0, 1.0, 1.0, 1.0]
                                } else {
                                    cg.effective_paint_color()
                                };
                                cg.pipeline.set_settings(settings);

                                let raw_pos = cg.canvas.transform.screen_to_canvas(pos);
                                let canvas_pos = cg.canvas.guides.grid.snap_point(raw_pos);
                                cg.perspective_lock = if cg.canvas.guides.perspective.is_snapping() {
                                    Some(PerspectiveStrokeLock::begin(canvas_pos))
                                } else {
                                    None
                                };
                                let input = StrokeInput::new(canvas_pos, pressure, cg.start_time.elapsed()).with_tilt(tilt);
                                let dabs = cg.pipeline.start(input);
                                let smudge_rate = cg.pipeline.settings().smudge_rate;
                                let color_rate = cg.pipeline.settings().color_rate;
                                // A brush that only smears puts no color down.
                                if !erase && color_rate > 0.0 {
                                    cg.remember_color(&notifier_app);
                                }
                                cg.canvas.render_dabs_with_smudge(device, queue, &mut encoder, &dabs, smudge_rate, color_rate);
                                cg.needs_redraw = true;
                                did_paint = true;
                            }
                            CanvasEvent::StrokeMove { pos, pressure, tilt } => {
                                if cg.canvas.is_filtering() {
                                    continue;
                                }
                                let raw_pos = cg.canvas.transform.screen_to_canvas(pos);
                                let mut canvas_pos = cg.canvas.guides.grid.snap_point(raw_pos);
                                if let Some(lock) = cg.perspective_lock.as_mut() {
                                    canvas_pos = lock.snap_point(
                                        canvas_pos,
                                        &cg.canvas.guides.perspective,
                                        cg.canvas.width as f32,
                                        cg.canvas.height as f32,
                                    );
                                }
                                let input = StrokeInput::new(canvas_pos, pressure, cg.start_time.elapsed()).with_tilt(tilt);
                                let dabs = cg.pipeline.push(input);
                                let smudge_rate = cg.pipeline.settings().smudge_rate;
                                let color_rate = cg.pipeline.settings().color_rate;
                                cg.canvas.render_dabs_with_smudge(device, queue, &mut encoder, &dabs, smudge_rate, color_rate);
                                cg.needs_redraw = true;
                                did_paint = true;
                            }
                            CanvasEvent::StrokeEnd { pos } => {
                                if cg.canvas.is_filtering() {
                                    continue;
                                }
                                let raw_pos = cg.canvas.transform.screen_to_canvas(pos);
                                let mut canvas_pos = cg.canvas.guides.grid.snap_point(raw_pos);
                                if let Some(mut lock) = cg.perspective_lock.take() {
                                    canvas_pos = lock.snap_point(
                                        canvas_pos,
                                        &cg.canvas.guides.perspective,
                                        cg.canvas.width as f32,
                                        cg.canvas.height as f32,
                                    );
                                }
                                let input = StrokeInput::new(canvas_pos, 0.0, cg.start_time.elapsed());
                                let dabs = cg.pipeline.finish(input);
                                let smudge_rate = cg.pipeline.settings().smudge_rate;
                                let color_rate = cg.pipeline.settings().color_rate;
                                cg.canvas.render_dabs_with_smudge(device, queue, &mut encoder, &dabs, smudge_rate, color_rate);
                                cg.canvas.commit_stroke(device, &mut encoder);
                                cg.needs_redraw = true;
                                cg.nav_dirty = true;
                                did_paint = true;
                                mark_dirty = true;
                            }
                            CanvasEvent::Pan { delta } => {
                                cg.canvas.transform.pan += delta;
                                cg.needs_redraw = true;
                                view_changed = true;
                            }
                            CanvasEvent::Zoom { delta } => {
                                let factor = if delta > 0.0 { 1.15 } else { 0.85 };
                                cg.canvas.transform.zoom = (cg.canvas.transform.zoom * factor).clamp(0.05, 32.0);
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                                view_changed = true;
                            }
                            CanvasEvent::ZoomFactor { factor } => {
                                cg.canvas.transform.zoom = (cg.canvas.transform.zoom * factor).clamp(0.05, 32.0);
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                                view_changed = true;
                            }
                            CanvasEvent::SetZoom { zoom } => {
                                cg.canvas.transform.zoom = zoom.clamp(0.05, 32.0);
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                                view_changed = true;
                            }
                            CanvasEvent::Rotate { delta_rad } => {
                                cg.canvas.transform.rotate_by(delta_rad);
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                                view_changed = true;
                            }
                            CanvasEvent::ResetRotation => {
                                cg.canvas.transform.reset_rotation();
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                                view_changed = true;
                            }
                            CanvasEvent::ToggleFlipX => {
                                cg.canvas.transform.toggle_flip_x();
                                cg.needs_redraw = true;
                                view_changed = true;
                            }
                            CanvasEvent::FitToViewport => {
                                cg.canvas.transform.fit_to_viewport();
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                                view_changed = true;
                            }
                            CanvasEvent::ResetZoom100 => {
                                cg.canvas.transform.reset_zoom_100();
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                                view_changed = true;
                            }
                            CanvasEvent::NavigatorPanTo { norm_x, norm_y } => {
                                cg.canvas.pan_to_normalized(norm_x, norm_y);
                                cg.needs_redraw = true;
                                view_changed = true;
                            }
                            CanvasEvent::CycleBackground => {
                                cg.canvas.background = match cg.canvas.background {
                                    CanvasBackground::White => CanvasBackground::Checkerboard,
                                    CanvasBackground::Checkerboard => CanvasBackground::Solid([0.16, 0.16, 0.18, 1.0]),
                                    CanvasBackground::Solid(_) => CanvasBackground::White,
                                };
                                let bg_name = cg.canvas.background.name();
                                let app_weak = notifier_app.clone();
                                let _ = slint::invoke_from_event_loop(move || {
                                    if let Some(app) = app_weak.upgrade() {
                                        app.set_background_mode_name(bg_name.into());
                                    }
                                });
                                cg.needs_redraw = true;
                                cg.nav_dirty = true;
                            }
                            CanvasEvent::SelectTool { tool } => {
                                cg.active_tool = tool;
                                if let Some(brush_id) = cg.first_brush_for_tool(tool) {
                                    cg.active_brush_id = brush_id;
                                    cg.apply_active_brush_to_pipeline();
                                }
                                cg.canvas.cursor.visible = cg.canvas.cursor.visible && tool.is_paint_tool();
                                cg.push_brush_ui(&notifier_app);
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::StepBrushSize { delta_diameter } => {
                                let cur_d = cg.pipeline.settings().radius * 2.0;
                                let next_d = (cur_d + delta_diameter).clamp(1.0, 250.0);
                                let next_r = next_d * 0.5;
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.settings.radius = next_r;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.radius = next_r;
                                cg.pipeline.set_settings(s);
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                                let app_weak = notifier_app.clone();
                                let _ = slint::invoke_from_event_loop(move || {
                                    if let Some(app) = app_weak.upgrade() {
                                        app.set_brush_size(next_d);
                                    }
                                });
                            }
                            CanvasEvent::SetActiveColor { color } => {
                                if cg.color_slot == ActiveColorSlot::Transparent {
                                    cg.color_slot = cg.last_paint_slot;
                                }
                                match cg.color_slot {
                                    ActiveColorSlot::Sub => cg.sub_color = color,
                                    ActiveColorSlot::Main | ActiveColorSlot::Transparent => {
                                        cg.main_color = color;
                                    }
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.color = color;
                                cg.pipeline.set_settings(s);
                                cg.push_color_ui(&notifier_app);
                            }
                            CanvasEvent::SetColorSlot { slot } => {
                                cg.color_slot = slot;
                                if slot != ActiveColorSlot::Transparent {
                                    cg.last_paint_slot = slot;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.color = cg.effective_paint_color();
                                cg.pipeline.set_settings(s);
                                cg.push_color_ui(&notifier_app);
                            }
                            CanvasEvent::SwapMainSubColor => {
                                std::mem::swap(&mut cg.main_color, &mut cg.sub_color);
                                if cg.color_slot == ActiveColorSlot::Transparent {
                                    cg.color_slot = cg.last_paint_slot;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.color = cg.effective_paint_color();
                                cg.pipeline.set_settings(s);
                                cg.push_color_ui(&notifier_app);
                            }
                            CanvasEvent::ToggleTransparentColor => {
                                if cg.color_slot == ActiveColorSlot::Transparent {
                                    cg.color_slot = cg.last_paint_slot;
                                } else {
                                    cg.last_paint_slot = cg.color_slot;
                                    cg.color_slot = ActiveColorSlot::Transparent;
                                }
                                cg.push_color_ui(&notifier_app);
                            }
                            CanvasEvent::Undo => {
                                if cg.canvas.undo() {
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                }
                            }
                            CanvasEvent::Redo => {
                                if cg.canvas.redo() {
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                }
                            }
                            CanvasEvent::SelectBrush { id } => {
                                if let Some(def) = cg.brush_library.get(&id).cloned() {
                                    cg.active_brush_id = id;
                                    cg.active_tool = CanvasGpu::tool_for_category(def.category, def.is_eraser);
                                    cg.apply_active_brush_to_pipeline();
                                    cg.push_brush_ui(&notifier_app);
                                    cg.needs_redraw = true;
                                }
                            }
                            CanvasEvent::CycleBrush => {
                                let all = cg.brush_library.all();
                                if !all.is_empty() {
                                    let idx = all
                                        .iter()
                                        .position(|b| b.id == cg.active_brush_id)
                                        .unwrap_or(0);
                                    let next = &all[(idx + 1) % all.len()];
                                    let next_id = next.id.clone();
                                    cg.active_tool = CanvasGpu::tool_for_category(next.category, next.is_eraser);
                                    cg.active_brush_id = next_id;
                                    cg.apply_active_brush_to_pipeline();
                                    cg.push_brush_ui(&notifier_app);
                                    cg.needs_redraw = true;
                                }
                            }
                            CanvasEvent::DuplicateBrush { id } => {
                                if let Some(new_id) = cg.brush_library.duplicate(&id).map(|b| b.id.clone()) {
                                    if let Some(ref dir) = cg.brushes_dir {
                                        let _ = cg.brush_library.save_brush(&new_id, dir);
                                    }
                                    cg.active_brush_id = new_id;
                                    cg.apply_active_brush_to_pipeline();
                                    cg.push_brush_ui(&notifier_app);
                                    set_status(&notifier_app, "Duplicated brush preset");
                                }
                            }
                            CanvasEvent::SaveActiveBrush => {
                                let status = if let Some(ref dir) = cg.brushes_dir {
                                    match cg.brush_library.save_brush(&cg.active_brush_id, dir) {
                                        Ok(()) => format!("Saved brush: {}", cg.active_brush_id),
                                        Err(e) => format!("Brush save failed: {e}"),
                                    }
                                } else {
                                    "Brush directory unavailable".into()
                                };
                                set_status(&notifier_app, status);
                            }
                            CanvasEvent::DeleteBrush { id } => {
                                if cg.brush_library.remove(&id) {
                                    if let Some(ref dir) = cg.brushes_dir {
                                        let _ = BrushLibrary::delete_brush_file(&id, dir);
                                    }
                                    if cg.active_brush_id == id {
                                        if let Some(first) = cg.brush_library.all().first() {
                                            cg.active_brush_id = first.id.clone();
                                        }
                                    }
                                    cg.apply_active_brush_to_pipeline();
                                    cg.push_brush_ui(&notifier_app);
                                }
                            }
                            CanvasEvent::ChangeTipKind { tip_id } => {
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.tip = BrushTipKind::from_id_label(&tip_id);
                                }
                                cg.apply_active_brush_to_pipeline();
                            }
                            CanvasEvent::ChangeGrainKind { grain_id } => {
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.grain = PaperGrainKind::from_id_label(&grain_id);
                                }
                                cg.apply_active_brush_to_pipeline();
                            }
                            CanvasEvent::ChangeSize { radius } => {
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.settings.radius = radius;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.radius = radius;
                                cg.pipeline.set_settings(s);
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::ChangeHardness { hardness } => {
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.settings.hardness = hardness;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.hardness = hardness;
                                cg.pipeline.set_settings(s);
                            }
                            CanvasEvent::ChangeSpacing { spacing } => {
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.settings.spacing_ratio = spacing;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.spacing_ratio = spacing;
                                cg.pipeline.set_settings(s);
                            }
                            CanvasEvent::ChangeAspectRatio { aspect_ratio } => {
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.settings.aspect_ratio = aspect_ratio;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.aspect_ratio = aspect_ratio;
                                cg.pipeline.set_settings(s);
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::ToggleIsotropic { is_isotropic } => {
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.settings.is_isotropic = is_isotropic;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.is_isotropic = is_isotropic;
                                cg.pipeline.set_settings(s);
                            }
                            CanvasEvent::ChangeSmudgeRate { smudge_rate } => {
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.settings.smudge_rate = smudge_rate;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.smudge_rate = smudge_rate;
                                cg.pipeline.set_settings(s);
                            }
                            CanvasEvent::ChangeColorRate { color_rate } => {
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.settings.color_rate = color_rate;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.color_rate = color_rate;
                                cg.pipeline.set_settings(s);
                            }
                            CanvasEvent::ChangeWetEdge { wet_edge } => {
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.settings.wet_edge = wet_edge;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.wet_edge = wet_edge;
                                cg.pipeline.set_settings(s);
                            }
                            CanvasEvent::ChangeGrainDepth { grain_depth } => {
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.settings.grain_depth = grain_depth;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.grain_depth = grain_depth;
                                cg.pipeline.set_settings(s);
                            }
                            CanvasEvent::ChangeCurvePreset { preset_name } => {
                                let curve = match preset_name.as_str() {
                                    "Ease In" => BezierCurve::ease_in(),
                                    "Ease Out" => BezierCurve::ease_out(),
                                    "S-Curve" => BezierCurve::smooth_s(),
                                    "Inverted" => BezierCurve::inverted(),
                                    _ => BezierCurve::linear(),
                                };
                                let dyn_setting = Some(DynamicSetting::single(SensorKind::Pressure, curve, 0.1));
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.settings.size_dynamic = dyn_setting.clone();
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.size_dynamic = dyn_setting;
                                cg.pipeline.set_settings(s);
                            }
                            CanvasEvent::ToggleAirbrush { enabled } => {
                                let rate = if enabled { Some(50.0) } else { None };
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.settings.airbrush_rate = rate;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.airbrush_rate = rate;
                                cg.pipeline.set_settings(s);
                            }
                            CanvasEvent::ChangeSmoother { mode } => {
                                if let Some(def) = cg.brush_library.get_mut(&cg.active_brush_id) {
                                    def.settings.smoothing = mode;
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.smoothing = mode;
                                cg.pipeline.set_settings(s);
                            }
                            CanvasEvent::Eyedropper { pos } => {
                                let canvas_pos = cg.canvas.transform.screen_to_canvas(pos);
                                let color = cg.canvas.sample_color_at(device, queue, canvas_pos);
                                if cg.color_slot == ActiveColorSlot::Transparent {
                                    cg.color_slot = cg.last_paint_slot;
                                }
                                match cg.color_slot {
                                    ActiveColorSlot::Sub => cg.sub_color = color,
                                    ActiveColorSlot::Main | ActiveColorSlot::Transparent => {
                                        cg.main_color = color;
                                    }
                                }
                                let mut s = cg.pipeline.settings().clone();
                                s.color = color;
                                cg.pipeline.set_settings(s);
                                cg.push_color_ui(&notifier_app);
                            }
                            CanvasEvent::FloodFill { pos } => {
                                let canvas_pos = cg.canvas.transform.screen_to_canvas(pos);
                                let fill_color = if cg.color_slot == ActiveColorSlot::Transparent {
                                    [0.0, 0.0, 0.0, 0.0]
                                } else {
                                    cg.effective_paint_color()
                                };
                                if cg.canvas.flood_fill(
                                    device,
                                    queue,
                                    canvas_pos,
                                    fill_color,
                                    &cg.fill_settings,
                                ) {
                                    if cg.color_slot != ActiveColorSlot::Transparent {
                                        cg.remember_color(&notifier_app);
                                    }
                                    let active_idx = cg.canvas.active_layer_idx;
                                    cg.canvas.prune_layer_tiles(active_idx, device, queue);
                                    cg.canvas.optimize_memory(device, queue);
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                }
                            }
                            CanvasEvent::ChangeFillTolerance { tolerance } => {
                                cg.fill_settings.tolerance = tolerance.clamp(0.0, 1.0);
                            }
                            CanvasEvent::ChangeFillAreaScaling { px } => {
                                cg.fill_settings.area_scaling = px.clamp(-6, 8);
                            }
                            CanvasEvent::ChangeFillGapClose { px } => {
                                cg.fill_settings.gap_close = px.min(8);
                            }
                            CanvasEvent::ChangeFillReference { reference } => {
                                cg.fill_settings.reference = FillReference::from_str_id(&reference);
                            }
                            CanvasEvent::ChangeSelectionMode { mode } => {
                                cg.selection_mode = SelectionMode::from_str_id(&mode);
                            }
                            CanvasEvent::SelectRect { start, end, mode_override } => {
                                let p0 = cg.canvas.transform.screen_to_canvas(start);
                                let p1 = cg.canvas.transform.screen_to_canvas(end);
                                let mode = mode_override
                                    .as_deref()
                                    .map(SelectionMode::from_str_id)
                                    .unwrap_or(cg.selection_mode);
                                cg.canvas.select_rect(device, queue, p0, p1, mode);
                                cg.sync_selection_ui(&notifier_app);
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::SelectEllipse { start, end, mode_override } => {
                                let p0 = cg.canvas.transform.screen_to_canvas(start);
                                let p1 = cg.canvas.transform.screen_to_canvas(end);
                                let mode = mode_override
                                    .as_deref()
                                    .map(SelectionMode::from_str_id)
                                    .unwrap_or(cg.selection_mode);
                                cg.canvas.select_ellipse(device, queue, p0, p1, mode);
                                cg.sync_selection_ui(&notifier_app);
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::LassoStart { pos, mode_override } => {
                                cg.lasso_points.clear();
                                cg.lasso_mode = mode_override
                                    .as_deref()
                                    .map(SelectionMode::from_str_id)
                                    .unwrap_or(cg.selection_mode);
                                let cpos = cg.canvas.transform.screen_to_canvas(pos);
                                cg.lasso_points.push(cpos);
                            }
                            CanvasEvent::LassoPoint { pos } => {
                                let cpos = cg.canvas.transform.screen_to_canvas(pos);
                                if cg.lasso_points.last().is_none_or(|p| p.distance_squared(cpos) >= 4.0) {
                                    cg.lasso_points.push(cpos);
                                }
                            }
                            CanvasEvent::LassoEnd => {
                                if cg.lasso_points.len() >= 3 {
                                    let pts = std::mem::take(&mut cg.lasso_points);
                                    cg.canvas.select_lasso(device, queue, &pts, cg.lasso_mode);
                                    cg.sync_selection_ui(&notifier_app);
                                    cg.needs_redraw = true;
                                } else {
                                    cg.lasso_points.clear();
                                }
                            }
                            CanvasEvent::MagicWand { pos, mode_override } => {
                                let cpos = cg.canvas.transform.screen_to_canvas(pos);
                                let mode = mode_override
                                    .as_deref()
                                    .map(SelectionMode::from_str_id)
                                    .unwrap_or(cg.selection_mode);
                                cg.canvas.select_magic_wand(
                                    device,
                                    queue,
                                    cpos,
                                    cg.fill_settings.tolerance,
                                    cg.fill_settings.reference,
                                    mode,
                                );
                                cg.sync_selection_ui(&notifier_app);
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::SelectAll => {
                                cg.canvas.select_all(device, queue);
                                cg.sync_selection_ui(&notifier_app);
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::Deselect => {
                                cg.canvas.deselect(device, queue);
                                cg.sync_selection_ui(&notifier_app);
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::InvertSelection => {
                                cg.canvas.invert_selection(device, queue);
                                cg.sync_selection_ui(&notifier_app);
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::DeleteSelected => {
                                if cg.canvas.clear_selected_pixels(device, queue) {
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                    set_status(&notifier_app, "Cleared selected pixels");
                                }
                            }
                            CanvasEvent::TickMarchingAnts { dt } => {
                                if cg.canvas.selection.active {
                                    cg.canvas.ants_time += dt;
                                    cg.needs_redraw = true;
                                }
                            }
                            CanvasEvent::BeginTransform => {
                                if cg.canvas.is_transforming() {
                                    cg.canvas.commit_transform();
                                    cg.transform_params = TransformParams::default();
                                    cg.sync_transform_ui(&notifier_app);
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    set_status(&notifier_app, "Transform applied");
                                } else if cg.canvas.begin_transform(device, queue) {
                                    cg.transform_params = TransformParams::default();
                                    cg.sync_transform_ui(&notifier_app);
                                    cg.canvas.cursor.visible = false;
                                    cg.needs_redraw = true;
                                    set_status(&notifier_app, "Transform mode: drag to move, scroll to scale, Shift+scroll to rotate (Enter=Apply, Esc=Cancel)");
                                } else {
                                    set_status(&notifier_app, "Nothing to transform on active layer");
                                }
                            }
                            CanvasEvent::TransformDragDelta { dx, dy, scale_delta, rot_delta_rad } => {
                                if cg.canvas.is_transforming() {
                                    // Convert screen drag delta to canvas pixel delta (respects zoom, rotation, flip)
                                    let p0 = cg.canvas.transform.screen_to_canvas(Vec2::ZERO);
                                    let p1 = cg.canvas.transform.screen_to_canvas(Vec2::new(dx, dy));
                                    let cd = p1 - p0;
                                    cg.transform_params.tx += cd.x;
                                    cg.transform_params.ty += cd.y;
                                    if scale_delta.abs() > 1e-5 {
                                        let sx_sign = cg.transform_params.scale_x.signum();
                                        let sy_sign = cg.transform_params.scale_y.signum();
                                        let next_s = (cg.transform_params.scale_x.abs() * (1.0 + scale_delta)).clamp(0.05, 8.0);
                                        cg.transform_params.scale_x = next_s * sx_sign;
                                        cg.transform_params.scale_y = next_s * sy_sign;
                                    }
                                    cg.transform_params.rotation += rot_delta_rad;
                                    cg.canvas.update_transform(device, queue, cg.transform_params);
                                    cg.sync_transform_ui(&notifier_app);
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                }
                            }
                            CanvasEvent::SetTransformParams { tx, ty, scale_x, scale_y, rotation_deg } => {
                                if cg.canvas.is_transforming() {
                                    let sx_sign = cg.transform_params.scale_x.signum();
                                    let sy_sign = cg.transform_params.scale_y.signum();
                                    cg.transform_params = TransformParams {
                                        tx,
                                        ty,
                                        scale_x: scale_x.abs().clamp(0.05, 8.0) * sx_sign,
                                        scale_y: scale_y.abs().clamp(0.05, 8.0) * sy_sign,
                                        rotation: rotation_deg.to_radians(),
                                    };
                                    cg.canvas.update_transform(device, queue, cg.transform_params);
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                }
                            }
                            CanvasEvent::TransformFlipH => {
                                if cg.canvas.is_transforming() {
                                    cg.transform_params.scale_x = -cg.transform_params.scale_x;
                                    cg.canvas.update_transform(device, queue, cg.transform_params);
                                    cg.sync_transform_ui(&notifier_app);
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                }
                            }
                            CanvasEvent::TransformFlipV => {
                                if cg.canvas.is_transforming() {
                                    cg.transform_params.scale_y = -cg.transform_params.scale_y;
                                    cg.canvas.update_transform(device, queue, cg.transform_params);
                                    cg.sync_transform_ui(&notifier_app);
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                }
                            }
                            CanvasEvent::TransformReset => {
                                if cg.canvas.is_transforming() {
                                    cg.transform_params = TransformParams::default();
                                    cg.canvas.update_transform(device, queue, cg.transform_params);
                                    cg.sync_transform_ui(&notifier_app);
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                }
                            }
                            CanvasEvent::CommitTransform => {
                                if cg.canvas.commit_transform() {
                                    cg.transform_params = TransformParams::default();
                                    cg.sync_transform_ui(&notifier_app);
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    set_status(&notifier_app, "Transform applied");
                                }
                            }
                            CanvasEvent::CancelTransform => {
                                if cg.canvas.cancel_transform() {
                                    cg.transform_params = TransformParams::default();
                                    cg.sync_transform_ui(&notifier_app);
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    set_status(&notifier_app, "Transform cancelled");
                                }
                            }
                            CanvasEvent::BeginFilter { kind } => {
                                if let Some(fk) = FilterKind::from_str_id(&kind) {
                                    if cg.canvas.is_filtering() {
                                        cg.canvas.cancel_filter();
                                    }
                                    if cg.canvas.begin_filter(device, queue, fk) {
                                        cg.sync_filter_ui(&notifier_app);
                                        cg.canvas.cursor.visible = false;
                                        cg.needs_redraw = true;
                                        cg.nav_dirty = true;
                                        set_status(
                                            &notifier_app,
                                            &format!(
                                                "Filter preview: {} (Enter=Apply, Esc=Cancel)",
                                                fk.title()
                                            ),
                                        );
                                    } else {
                                        cg.sync_filter_ui(&notifier_app);
                                        set_status(
                                            &notifier_app,
                                            "Cannot filter active layer (empty, locked, or transform active)",
                                        );
                                    }
                                }
                            }
                            CanvasEvent::UpdateFilter { kind, p0, p1, p2 } => {
                                if let Some(fk) = FilterKind::from_str_id(&kind) {
                                    let params = filter_params_from_ui(fk, p0, p1, p2);
                                    if cg.canvas.update_filter(device, queue, params) {
                                        cg.needs_redraw = true;
                                        cg.nav_dirty = true;
                                    }
                                }
                            }
                            CanvasEvent::CommitFilter => {
                                let title = cg
                                    .canvas
                                    .active_filter_params()
                                    .map(|p| p.kind.title())
                                    .unwrap_or("Filter");
                                if cg.canvas.commit_filter() {
                                    cg.sync_filter_ui(&notifier_app);
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    mark_dirty = true;
                                    set_status(&notifier_app, &format!("Applied filter: {title}"));
                                }
                            }
                            CanvasEvent::CancelFilter => {
                                if cg.canvas.cancel_filter() {
                                    cg.sync_filter_ui(&notifier_app);
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    set_status(&notifier_app, "Filter cancelled");
                                }
                            }
                            CanvasEvent::ApplyInstantFilter { kind } => {
                                if let Some(fk) = FilterKind::from_str_id(&kind) {
                                    if cg.canvas.is_filtering() {
                                        cg.canvas.cancel_filter();
                                        cg.sync_filter_ui(&notifier_app);
                                    }
                                    if cg.canvas.apply_instant_filter(device, queue, fk) {
                                        cg.needs_redraw = true;
                                        cg.nav_dirty = true;
                                        mark_dirty = true;
                                        set_status(&notifier_app, &format!("Applied: {}", fk.title()));
                                    } else {
                                        set_status(
                                            &notifier_app,
                                            "Cannot apply filter to active layer (empty or locked)",
                                        );
                                    }
                                }
                            }
                            CanvasEvent::ToggleGrid => {
                                cg.canvas.guides.grid.visible = !cg.canvas.guides.grid.visible;
                                cg.sync_guides_ui(&notifier_app);
                                cg.needs_redraw = true;
                                set_status(
                                    &notifier_app,
                                    if cg.canvas.guides.grid.visible {
                                        "Pixel Grid: On"
                                    } else {
                                        "Pixel Grid: Off"
                                    },
                                );
                            }
                            CanvasEvent::SetGridSettings { spacing_px, subdivisions, snap } => {
                                cg.canvas.guides.grid.spacing_px = spacing_px.clamp(8.0, 512.0);
                                cg.canvas.guides.grid.subdivisions = subdivisions.clamp(1, 8);
                                cg.canvas.guides.grid.snap = snap;
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::SetSymmetryMode { mode } => {
                                let m = SymmetryMode::from_str_id(&mode);
                                cg.canvas.guides.symmetry.mode = m;
                                cg.sync_guides_ui(&notifier_app);
                                cg.needs_redraw = true;
                                set_status(&notifier_app, &format!("Symmetry Ruler: {}", m.label()));
                            }
                            CanvasEvent::CycleSymmetryMode => {
                                let next = cg.canvas.guides.symmetry.mode.next();
                                cg.canvas.guides.symmetry.mode = next;
                                cg.sync_guides_ui(&notifier_app);
                                cg.needs_redraw = true;
                                set_status(&notifier_app, &format!("Symmetry Ruler: {}", next.label()));
                            }
                            CanvasEvent::SetSymmetryParams { center_x, center_y, radial_count } => {
                                cg.canvas.guides.symmetry.center =
                                    Vec2::new(center_x.clamp(0.05, 0.95), center_y.clamp(0.05, 0.95));
                                cg.canvas.guides.symmetry.radial_count = radial_count.clamp(2, 16);
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::SetPerspectiveMode { mode } => {
                                let prev = cg.canvas.guides.perspective.mode;
                                let next = PerspectiveMode::from_str_id(&mode);
                                cg.canvas.guides.perspective.mode = next;
                                if next == PerspectiveMode::OnePoint && prev == PerspectiveMode::Off {
                                    cg.canvas.guides.perspective.vp1_x = 0.5;
                                } else if next == PerspectiveMode::TwoPoint
                                    && (cg.canvas.guides.perspective.vp1_x - 0.5).abs() < 0.05
                                {
                                    cg.canvas.guides.perspective.vp1_x = 0.15;
                                    cg.canvas.guides.perspective.vp2_x = 0.85;
                                }
                                cg.sync_guides_ui(&notifier_app);
                                cg.needs_redraw = true;
                                set_status(
                                    &notifier_app,
                                    &format!("Perspective Ruler: {}", next.label()),
                                );
                            }
                            CanvasEvent::CyclePerspectiveMode => {
                                let prev = cg.canvas.guides.perspective.mode;
                                let next = prev.next();
                                cg.canvas.guides.perspective.mode = next;
                                if next == PerspectiveMode::OnePoint && prev == PerspectiveMode::Off {
                                    cg.canvas.guides.perspective.vp1_x = 0.5;
                                } else if next == PerspectiveMode::TwoPoint
                                    && (cg.canvas.guides.perspective.vp1_x - 0.5).abs() < 0.05
                                {
                                    cg.canvas.guides.perspective.vp1_x = 0.15;
                                    cg.canvas.guides.perspective.vp2_x = 0.85;
                                }
                                cg.sync_guides_ui(&notifier_app);
                                cg.needs_redraw = true;
                                set_status(
                                    &notifier_app,
                                    &format!("Perspective Ruler: {}", next.label()),
                                );
                            }
                            CanvasEvent::SetPerspectiveParams { horizon_y, vp1_x, vp2_x, snap } => {
                                cg.canvas.guides.perspective.horizon_y = horizon_y.clamp(0.05, 0.95);
                                cg.canvas.guides.perspective.vp1_x = vp1_x.clamp(-1.5, 2.5);
                                cg.canvas.guides.perspective.vp2_x = vp2_x.clamp(-1.5, 2.5);
                                cg.canvas.guides.perspective.snap_enabled = snap;
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::SetShapeFilled { filled } => {
                                cg.shape_filled = filled;
                                cg.sync_guides_ui(&notifier_app);
                            }
                            CanvasEvent::ShapePreviewUpdate { kind, start, end, shift_held } => {
                                if let Some(sk) = ShapeKind::from_str_id(&kind) {
                                    let c0 = cg.canvas.guides.grid.snap_point(
                                        cg.canvas.transform.screen_to_canvas(start),
                                    );
                                    let c1_raw = cg.canvas.guides.grid.snap_point(
                                        cg.canvas.transform.screen_to_canvas(end),
                                    );
                                    let c1 = constrain_shape_end(sk, c0, c1_raw, shift_held);
                                    cg.canvas.guides.shape_preview = ShapePreview {
                                        active: true,
                                        kind: sk,
                                        start: c0,
                                        end: c1,
                                        filled: cg.shape_filled && sk != ShapeKind::Line,
                                        stroke_width_px: cg.pipeline.settings().radius * 2.0,
                                    };
                                    cg.needs_redraw = true;
                                }
                            }
                            CanvasEvent::ShapeCommit { kind, start, end, shift_held } => {
                                cg.canvas.guides.shape_preview.active = false;
                                if let Some(sk) = ShapeKind::from_str_id(&kind) {
                                    let c0 = cg.canvas.guides.grid.snap_point(
                                        cg.canvas.transform.screen_to_canvas(start),
                                    );
                                    let c1_raw = cg.canvas.guides.grid.snap_point(
                                        cg.canvas.transform.screen_to_canvas(end),
                                    );
                                    let c1 = constrain_shape_end(sk, c0, c1_raw, shift_held);
                                    let erase = cg.color_slot == ActiveColorSlot::Transparent;
                                    let mut settings = cg.pipeline.settings().clone();
                                    settings.color = cg.effective_paint_color();
                                    if cg.canvas.draw_raster_shape(
                                        device,
                                        queue,
                                        sk,
                                        c0,
                                        c1,
                                        cg.shape_filled,
                                        &settings,
                                        erase,
                                    ) {
                                        if !erase {
                                            cg.remember_color(&notifier_app);
                                        }
                                        cg.nav_dirty = true;
                                        mark_dirty = true;
                                    }
                                    cg.needs_redraw = true;
                                }
                            }
                            CanvasEvent::ShapeCancel => {
                                cg.canvas.guides.shape_preview.active = false;
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::AddLayer => {
                                let name = format!("Layer {}", cg.canvas.layers.len() + 1);
                                cg.canvas.add_layer(device, &name);
                                cg.needs_redraw = true;
                                cg.nav_dirty = true;
                                did_paint = true;
                                layers_changed = true;
                            }
                            CanvasEvent::AddFolder => {
                                let folder_num = cg
                                    .canvas
                                    .layers
                                    .iter()
                                    .filter(|l| l.is_folder())
                                    .count()
                                    + 1;
                                cg.canvas.add_folder(&format!("Folder {folder_num}"));
                                layers_changed = true;
                            }
                            CanvasEvent::RemoveLayer { index } => {
                                if cg.canvas.remove_layer(index) {
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                    layers_changed = true;
                                }
                            }
                            CanvasEvent::DuplicateLayer { index } => {
                                if cg.canvas.duplicate_layer(index) {
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                    layers_changed = true;
                                    set_status(&notifier_app, "Layer duplicated");
                                }
                            }
                            CanvasEvent::MergeLayerDown { index } => {
                                if cg.canvas.merge_down(device, queue, index) {
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                    layers_changed = true;
                                    set_status(&notifier_app, "Merged layer down");
                                } else {
                                    set_status(&notifier_app, "Cannot merge down (select a raster layer above another unlocked raster layer)");
                                }
                            }
                            CanvasEvent::MergeVisibleLayers => {
                                cg.canvas.merge_visible(device, queue);
                                cg.needs_redraw = true;
                                cg.nav_dirty = true;
                                did_paint = true;
                                layers_changed = true;
                                set_status(&notifier_app, "Merged visible layers into new layer");
                            }
                            CanvasEvent::ReorderLayer { from_index, to_index } => {
                                if cg.canvas.reorder_layer(from_index, to_index) {
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                    layers_changed = true;
                                }
                            }
                            CanvasEvent::RenameLayer { index, name } => {
                                if cg.canvas.rename_layer(index, &name) {
                                    layers_changed = true;
                                }
                            }
                            CanvasEvent::ClearLayer { index } => {
                                if cg.canvas.clear_layer(index) {
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                    set_status(&notifier_app, "Cleared active layer");
                                }
                            }
                            CanvasEvent::SelectLayer { index } => {
                                cg.canvas.select_layer(index);
                                cg.needs_redraw = true;
                                layers_changed = true;
                            }
                            CanvasEvent::ToggleLayerVisibility { index } => {
                                if let Some(vis) = cg.canvas.layers.get(index).map(|l| !l.visible) {
                                    cg.canvas.set_layer_visibility(index, vis);
                                    if !vis {
                                        cg.canvas.optimize_memory(device, queue);
                                    }
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                    layers_changed = true;
                                }
                            }
                            CanvasEvent::CycleLayerBlendMode { index } => {
                                if let Some(cur) = cg.canvas.layers.get(index).map(|l| l.blend_mode) {
                                    cg.canvas.set_layer_blend_mode(index, cur.next());
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    did_paint = true;
                                    layers_changed = true;
                                }
                            }
                            CanvasEvent::SetLayerBlendMode { index, mode_name } => {
                                let Some(mode) = BlendMode::from_name(&mode_name) else {
                                    continue;
                                };
                                cg.canvas.set_layer_blend_mode(index, mode);
                                cg.needs_redraw = true;
                                cg.nav_dirty = true;
                                did_paint = true;
                                layers_changed = true;
                            }
                            CanvasEvent::ChangeLayerOpacity { index, opacity } => {
                                cg.canvas.set_layer_opacity(index, opacity);
                                cg.needs_redraw = true;
                                cg.nav_dirty = true;
                                did_paint = true;
                                layers_changed = true;
                            }
                            CanvasEvent::ToggleLayerAlphaLock { index } => {
                                cg.canvas.toggle_layer_alpha_lock(index);
                                layers_changed = true;
                            }
                            CanvasEvent::ToggleLayerClipToBelow { index } => {
                                cg.canvas.toggle_layer_clip_to_below(index);
                                cg.needs_redraw = true;
                                cg.nav_dirty = true;
                                did_paint = true;
                                layers_changed = true;
                            }
                            CanvasEvent::ToggleLayerReference { index } => {
                                cg.canvas.toggle_layer_reference(index);
                                layers_changed = true;
                            }
                            CanvasEvent::ToggleLayerLocked { index } => {
                                cg.canvas.toggle_layer_locked(index);
                                layers_changed = true;
                            }
                            CanvasEvent::ToggleFolderExpanded { index } => {
                                cg.canvas.toggle_folder_expanded(index);
                                layers_changed = true;
                            }
                            CanvasEvent::NewDocument { width, height, dpi, background, pixel_format } => {
                                let bg = laminis_project::background_from_tag(&background);
                                if cg.is_single_pristine_blank() {
                                    cg.canvas.reset_document(device, queue, width, height, dpi, bg, pixel_format);
                                    cg.documents[0].name = "Untitled".into();
                                    cg.documents[0].path = None;
                                    cg.transform_params = TransformParams::default();
                                    cg.document_dirty = false;
                                    cg.autosave_needed = false;
                                    cg.sync_cursor_metrics();
                                    cg.sync_active_document_ui(&notifier_app);
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                } else {
                                    let new_canvas = cg.create_fresh_canvas(device, queue, width, height, dpi, bg, pixel_format);
                                    let title = format!("Untitled {}", cg.next_doc_id);
                                    cg.push_and_activate_document(new_canvas, title, None, false, device, queue, &notifier_app);
                                }
                                set_status(&notifier_app, format!("New canvas: {width}×{height} px @ {dpi} DPI"));
                            }
                            CanvasEvent::SelectDocument { index } => {
                                cg.switch_to_document(index, device, queue, &notifier_app);
                            }
                            CanvasEvent::CloseDocument { index } => {
                                cg.close_document(index, device, queue, &notifier_app);
                            }
                            CanvasEvent::NextDocument => {
                                if cg.documents.len() > 1 {
                                    let next = (cg.active_doc_idx + 1) % cg.documents.len();
                                    cg.switch_to_document(next, device, queue, &notifier_app);
                                }
                            }
                            CanvasEvent::CopyLayerOrSelection => {
                                if let Some((cw, ch)) = cg.copy_active_layer_or_selection(device, queue) {
                                    set_status(&notifier_app, format!("Copied ({cw}×{ch} px) to clipboard"));
                                } else {
                                    set_status(&notifier_app, "Nothing to copy on active layer");
                                }
                            }
                            CanvasEvent::PasteAsNewLayer => {
                                if let Some(cb) = cg.clipboard.clone() {
                                    let name = format!("{} (Pasted)", cb.name);
                                    cg.canvas.import_image_as_layer(
                                        device,
                                        queue,
                                        &name,
                                        cb.width,
                                        cb.height,
                                        &cb.rgba,
                                    );
                                    cg.needs_redraw = true;
                                    cg.nav_dirty = true;
                                    layers_changed = true;
                                    mark_dirty = true;
                                    set_status(&notifier_app, format!("Pasted layer ({}×{} px)", cb.width, cb.height));
                                } else {
                                    set_status(&notifier_app, "Clipboard is empty");
                                }
                            }
                            CanvasEvent::SaveProjectToPath { path, quit_after } => {
                                let res = laminis_project::save_canvas(&mut cg.canvas, device, queue, &path);
                                match res {
                                    Ok(()) => {
                                        cg.document_dirty = false;
                                        cg.autosave_needed = false;
                                        if let Some(ref rec) = cg.recovery_path {
                                            let _ = std::fs::remove_file(rec);
                                        }
                                        let file_name = path
                                            .file_name()
                                            .map(|n| n.to_string_lossy().to_string())
                                            .unwrap_or_else(|| "project.laminis".into());
                                        if let Some(slot) = cg.documents.get_mut(cg.active_doc_idx) {
                                            slot.name = file_name;
                                            slot.path = Some(path.clone());
                                            slot.dirty = false;
                                            slot.autosave_needed = false;
                                        }
                                        cg.sync_current_doc_path();
                                        cg.push_document_tabs_ui(&notifier_app);
                                        let msg = format!("Saved: {}", path.display());
                                        let app_weak = notifier_app.clone();
                                        let _ = slint::invoke_from_event_loop(move || {
                                            if let Some(app) = app_weak.upgrade() {
                                                app.set_status_message(msg.into());
                                            }
                                            if quit_after {
                                                let _ = slint::quit_event_loop();
                                            }
                                        });
                                    }
                                    Err(err) => {
                                        set_status(&notifier_app, format!("Save failed: {err}"));
                                    }
                                }
                            }
                            CanvasEvent::OpenFileFromPath { path, is_recovery } => {
                                // If already open in another tab, just focus that tab
                                if !is_recovery {
                                    if let Some(existing_idx) = cg
                                        .documents
                                        .iter()
                                        .position(|d| d.path.as_ref() == Some(&path))
                                    {
                                        cg.switch_to_document(existing_idx, device, queue, &notifier_app);
                                        set_status(&notifier_app, format!("Switched to open tab: {}", path.display()));
                                        continue;
                                    }
                                }

                                let ext = path
                                    .extension()
                                    .and_then(|e| e.to_str())
                                    .map(|s| s.to_ascii_lowercase())
                                    .unwrap_or_default();

                                let open_in_new_tab = !is_recovery && !cg.is_single_pristine_blank();
                                let mut target_canvas = if open_in_new_tab {
                                    Some(cg.create_fresh_canvas(device, queue, 2048, 2048, 350, CanvasBackground::White, PixelFormat::default()))
                                } else {
                                    None
                                };
                                let canvas_ref = target_canvas.as_mut().unwrap_or(&mut cg.canvas);

                                let load_result: Result<String, String> = match ext.as_str() {
                                    "laminis" => laminis_project::load_canvas(
                                        canvas_ref,
                                        device,
                                        queue,
                                        &path,
                                    )
                                    .map(|()| format!("Loaded .laminis: {}", path.display()))
                                    .map_err(|e| format!("Load failed: {e}")),
                                    "ora" => laminis_project::load_ora(&path)
                                        .map(|doc| {
                                            canvas_ref.reset_document(
                                                device,
                                                queue,
                                                doc.width,
                                                doc.height,
                                                350,
                                                CanvasBackground::White,
                                                // What other programs made was mixed in sRGB.
                                                PixelFormat::default(),
                                            );
                                            laminis_project::load_ora_into_canvas(canvas_ref, &doc, device, queue);
                                            format!("Loaded .ora: {}", path.display())
                                        })
                                        .map_err(|e| format!("ORA load failed: {e}")),
                                    _ => laminis_project::load_image_file(&path)
                                        .map(|(w, h, rgba)| {
                                            canvas_ref.reset_document(
                                                device,
                                                queue,
                                                w,
                                                h,
                                                300,
                                                CanvasBackground::White,
                                                // What other programs made was mixed in sRGB.
                                                PixelFormat::default(),
                                            );
                                            canvas_ref.write_layer_pixels(0, device, queue, &rgba);
                                            format!("Opened image ({w}×{h}): {}", path.display())
                                        })
                                        .map_err(|e| format!("Image load failed: {e}")),
                                };

                                match load_result {
                                    Ok(status) => {
                                        let is_laminis = ext == "laminis" && !is_recovery;
                                        let doc_name = if is_recovery {
                                            "Recovered".to_string()
                                        } else {
                                            path.file_name()
                                                .map(|n| n.to_string_lossy().to_string())
                                                .unwrap_or_else(|| "Untitled".into())
                                        };
                                        let doc_path_opt = if is_laminis { Some(path.clone()) } else { None };
                                        if let Some(new_canvas) = target_canvas {
                                            cg.push_and_activate_document(
                                                new_canvas,
                                                doc_name,
                                                doc_path_opt,
                                                is_recovery,
                                                device,
                                                queue,
                                                &notifier_app,
                                            );
                                        } else {
                                            if let Some(slot) = cg.documents.get_mut(cg.active_doc_idx) {
                                                slot.name = doc_name;
                                                slot.path = doc_path_opt;
                                                slot.dirty = is_recovery;
                                                slot.autosave_needed = false;
                                            }
                                            cg.transform_params = TransformParams::default();
                                            cg.document_dirty = is_recovery;
                                            cg.autosave_needed = false;
                                            cg.sync_cursor_metrics();
                                            cg.sync_active_document_ui(&notifier_app);
                                            cg.needs_redraw = true;
                                            cg.nav_dirty = true;
                                        }
                                        set_status(&notifier_app, status);
                                    }
                                    Err(err) => set_status(&notifier_app, err),
                                }
                            }
                            CanvasEvent::ImportImageLayer { path } => {
                                match laminis_project::load_image_file(&path) {
                                    Ok((w, h, rgba)) => {
                                        let layer_name = path
                                            .file_stem()
                                            .map(|n| n.to_string_lossy().to_string())
                                            .unwrap_or_else(|| "Imported Image".into());
                                        cg.canvas.import_image_as_layer(
                                            device,
                                            queue,
                                            &layer_name,
                                            w,
                                            h,
                                            &rgba,
                                        );
                                        cg.needs_redraw = true;
                                        cg.nav_dirty = true;
                                        layers_changed = true;
                                        mark_dirty = true;
                                        set_status(&notifier_app, format!("Imported layer: {layer_name} ({w}×{h})"));
                                    }
                                    Err(err) => set_status(&notifier_app, format!("Import failed: {err}")),
                                }
                            }
                            CanvasEvent::ExportImageToPath { path } => {
                                let pixels = cg.canvas.export_preview_pixels(device, queue);
                                let bg_opt = match cg.canvas.background {
                                    CanvasBackground::White => Some([255, 255, 255, 255]),
                                    CanvasBackground::Checkerboard => None,
                                    CanvasBackground::Solid(c) => Some([
                                        (c[0] * 255.0) as u8,
                                        (c[1] * 255.0) as u8,
                                        (c[2] * 255.0) as u8,
                                        255,
                                    ]),
                                };
                                let opts = laminis_project::ImageExportOptions {
                                    background_color: bg_opt,
                                    blend_space: cg.canvas.pixel_format().blend_space,
                                };
                                match laminis_project::export_canvas_to_image_file(
                                    &path,
                                    &pixels,
                                    cg.canvas.width,
                                    cg.canvas.height,
                                    &opts,
                                ) {
                                    Ok(_) => set_status(&notifier_app, format!("Exported: {}", path.display())),
                                    Err(err) => set_status(&notifier_app, format!("Export failed: {err}")),
                                }
                            }
                            CanvasEvent::ExportOraToPath { path } => {
                                let doc = laminis_project::canvas_to_ora_document(&mut cg.canvas, device, queue);
                                match laminis_project::save_ora(&path, &doc) {
                                    Ok(()) => set_status(&notifier_app, format!("Exported ORA: {}", path.display())),
                                    Err(err) => set_status(&notifier_app, format!("Export ORA failed: {err}")),
                                }
                            }
                            CanvasEvent::AutosaveToPath { path } => {
                                if cg.autosave_needed {
                                    if laminis_project::save_canvas(&mut cg.canvas, device, queue, &path).is_ok() {
                                        cg.autosave_needed = false;
                                        set_status(&notifier_app, "Autosaved recovery snapshot");
                                    }
                                }
                            }
                        }
                    }

                    if mark_dirty || did_paint || layers_changed {
                        if did_paint || mark_dirty {
                            let was_dirty = cg.document_dirty;
                            cg.document_dirty = true;
                            cg.autosave_needed = true;
                            if let Some(slot) = cg.documents.get_mut(cg.active_doc_idx) {
                                slot.dirty = true;
                                slot.autosave_needed = true;
                            }
                            if !was_dirty {
                                cg.push_document_tabs_ui(&notifier_app);
                            }
                        }
                    }

                    if layers_changed {
                        push_layer_ui(&cg.canvas, &notifier_app);
                    }
                    if view_changed {
                        cg.sync_view_metrics(&notifier_app);
                    }
                    if let Some(cpos) = last_cursor_canvas {
                        let cx = cpos.x.round() as i32;
                        let cy = cpos.y.round() as i32;
                        let app_weak = notifier_app.clone();
                        let _ = slint::invoke_from_event_loop(move || {
                            if let Some(app) = app_weak.upgrade() {
                                app.set_cursor_canvas_x(cx);
                                app.set_cursor_canvas_y(cy);
                            }
                        });
                    }

                    if cg.needs_redraw || did_paint {
                        cg.needs_redraw = false;
                        let res: Result<()> = (|| {
                            let frame = cg.bridge.begin_frame(device);
                            let view = frame.view();
                            cg.canvas.composite(device, queue, &mut encoder, &view);
                            if let Some(image) = frame.submit(encoder, queue)? {
                                if let Some(app) = notifier_app.upgrade() {
                                    app.set_canvas_image(image);
                                }
                            }
                            Ok(())
                        })();
                        if let Err(err) = res {
                            eprintln!("laminis: canvas composite failed: {err:#}");
                        }
                    } else {
                        queue.submit([encoder.finish()]);
                    }

                    // Render live Navigator miniature in its own separate encoder submission
                    // (only when pixels, layers, or background changed — zero CPU readback!)
                    if cg.nav_dirty {
                        cg.nav_dirty = false;
                        let nav_res: Result<()> = (|| {
                            let nav_frame = cg.nav_bridge.begin_frame(device);
                            let nav_view = nav_frame.view();
                            let mut nav_enc =
                                device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                    label: Some("Navigator Thumbnail Encoder"),
                                });
                            cg.canvas.render_thumbnail(
                                device,
                                queue,
                                &mut nav_enc,
                                &nav_view,
                                NAV_THUMB_SIZE,
                                NAV_THUMB_SIZE,
                            );
                            if let Some(thumb) = nav_frame.submit(nav_enc, queue)? {
                                if let Some(app) = notifier_app.upgrade() {
                                    app.set_navigator_image(thumb);
                                }
                            }
                            Ok(())
                        })();
                        if let Err(err) = nav_res {
                            eprintln!("laminis: navigator thumbnail failed: {err:#}");
                        }
                    }
                }
            }
            _ => {}
        }
    })?;

    // --- Pane Layout & Workspace Persistence Callbacks ---
    {
        let st = pane_state.clone();
        let org = pane_origin.clone();
        let crect = canvas_rect.clone();
        let model = cells_model.clone();
        app.on_relayout(move |ox, oy, w, h| {
            *org.borrow_mut() = (ox, oy);
            st.borrow_mut().viewport = Rect {
                x: 0.0,
                y: 0.0,
                w,
                h,
            };
            relayout_panes(&st, (ox, oy), &crect, &model);
        });
    }

    {
        let st = pane_state.clone();
        let org = pane_origin.clone();
        let crect = canvas_rect.clone();
        let model = cells_model.clone();
        let ws = workspace_path.clone();
        app.on_select_pane_tab(move |group_id, idx| {
            st.borrow_mut().select_tab(group_id, idx.max(0) as usize);
            relayout_panes(&st, *org.borrow(), &crect, &model);
            if let Some(ref p) = ws {
                let _ = st.borrow().save_to_file(p);
            }
        });
    }

    {
        let st = pane_state.clone();
        let org = pane_origin.clone();
        let crect = canvas_rect.clone();
        let model = cells_model.clone();
        app.on_toggle_pane_drawer(move |drawer_id| {
            st.borrow_mut().toggle_drawer(drawer_id);
            relayout_panes(&st, *org.borrow(), &crect, &model);
        });
    }

    {
        let st = pane_state.clone();
        let org = pane_origin.clone();
        let crect = canvas_rect.clone();
        let model = cells_model.clone();
        app.on_convert_pane_group(move |group_id| {
            st.borrow_mut().convert_group(group_id);
            relayout_panes(&st, *org.borrow(), &crect, &model);
        });
    }

    // Shows the panes after one was opened, closed or maximized
    let show_panes: Rc<dyn Fn()> = {
        let st = pane_state.clone();
        let org = pane_origin.clone();
        let crect = canvas_rect.clone();
        let model = cells_model.clone();
        let aw = app.as_weak();
        Rc::new(move || {
            if let Some(app) = aw.upgrade() {
                let st = st.borrow();
                app.set_maximized_leaf_id(st.maximized_leaf_id.unwrap_or(-1));
                app.set_settings_fill(st.filling_settings().is_some());
            }
            relayout_panes(&st, *org.borrow(), &crect, &model);
        })
    };

    {
        let st = pane_state.clone();
        let show_panes = show_panes.clone();
        app.on_toggle_pane_maximize(move |leaf_id| {
            st.borrow_mut().toggle_maximize(leaf_id);
            show_panes();
        });
    }

    {
        let st = pane_state.clone();
        let show_panes = show_panes.clone();
        let aw = app.as_weak();
        app.on_settings_requested(move |section| {
            if let Some(app) = aw.upgrade()
                && !section.is_empty()
            {
                app.global::<AppSettings>().set_section(section);
            }
            st.borrow_mut().open_settings();
            show_panes();
        });
    }

    {
        let st = pane_state.clone();
        let aw = app.as_weak();
        app.on_settings_closed(move || {
            let filling = st.borrow().filling_settings();
            if let (Some(app), Some(id)) = (aw.upgrade(), filling) {
                app.invoke_close_pane(id, -1);
            }
        });
    }

    {
        let st = pane_state.clone();
        let ws = workspace_path.clone();
        let show_panes = show_panes.clone();
        let aw = app.as_weak();
        app.on_close_pane(move |pane, group| {
            if !st.borrow_mut().close_pane(pane, (group >= 0).then_some(group)) {
                return;
            }
            if let Some(app) = aw.upgrade() {
                settings::leave(&app);
            }
            show_panes();
            if let Some(ref p) = ws {
                let _ = st.borrow().save_to_file(p);
            }
        });
    }

    {
        let st = pane_state.clone();
        let org = pane_origin.clone();
        let crect = canvas_rect.clone();
        let model = cells_model.clone();
        let ws = workspace_path.clone();
        app.on_pane_picker_picked(move |kind, target_id, entry_id| {
            let changed = match kind.as_str() {
                "change-type" => st
                    .borrow_mut()
                    .switch_pane_view(target_id, entry_id.as_str()),
                "add-tab" => st.borrow_mut().add_tab_view(target_id, entry_id.as_str()),
                _ => false,
            };
            if changed {
                relayout_panes(&st, *org.borrow(), &crect, &model);
                if let Some(ref p) = ws {
                    let _ = st.borrow().save_to_file(p);
                }
            }
        });
    }

    {
        let st = pane_state.clone();
        app.on_resize_divider_start(move |split_id, index| {
            st.borrow_mut()
                .start_resize_divider(split_id, index.max(0) as usize);
        });
    }

    {
        let st = pane_state.clone();
        let org = pane_origin.clone();
        let crect = canvas_rect.clone();
        let model = cells_model.clone();
        app.on_resize_divider(move |split_id, _index, pair_px, delta_px| {
            st.borrow_mut().resize_divider(split_id, pair_px, delta_px);
            relayout_panes(&st, *org.borrow(), &crect, &model);
        });
    }

    {
        let st = pane_state.clone();
        let ws = workspace_path.clone();
        app.on_resize_divider_end(move || {
            st.borrow_mut().end_resize_divider();
            if let Some(ref p) = ws {
                let _ = st.borrow().save_to_file(p);
            }
        });
    }

    {
        let st = pane_state.clone();
        let org = pane_origin.clone();
        let crect = canvas_rect.clone();
        let model = cells_model.clone();
        let ws = workspace_path.clone();
        let aw = app.as_weak();
        app.on_workspace_reset_requested(move || {
            st.borrow_mut().reset_layout();
            relayout_panes(&st, *org.borrow(), &crect, &model);
            if let Some(ref p) = ws {
                let _ = st.borrow().save_to_file(p);
            }
            if let Some(app) = aw.upgrade() {
                app.set_maximized_leaf_id(-1);
                app.set_settings_fill(false);
                app.set_status_message("Workspace reset to default layout".into());
            }
        });
    }

    {
        let st = pane_state.clone();
        let ws = workspace_path.clone();
        let aw = app.as_weak();
        app.on_workspace_save_requested(move || {
            let msg = if let Some(ref p) = ws {
                match st.borrow().save_to_file(p) {
                    Ok(()) => "Workspace layout saved".to_string(),
                    Err(e) => format!("Workspace save failed: {e}"),
                }
            } else {
                "Workspace directory unavailable".to_string()
            };
            if let Some(app) = aw.upgrade() {
                app.set_status_message(msg.into());
            }
        });
    }

    // Helper macro to push a CanvasEvent and schedule redraw
    macro_rules! push_ev {
        ($events:expr, $app:expr, $ev:expr) => {{
            $events.borrow_mut().push($ev);
            if let Some(app) = $app.upgrade() {
                app.window().request_redraw();
            }
        }};
    }

    // --- Rebindable Keymap Callbacks ---
    let dispatch_action = {
        let ev = canvas_events.clone();
        let aw = app.as_weak();
        move |action: ShortcutAction| {
            // Route document/dialog shortcuts directly through UI callbacks (single source of truth)
            match action {
                ShortcutAction::Settings => {
                    if let Some(app) = aw.upgrade() {
                        app.invoke_settings_requested("".into());
                    }
                    return;
                }
                ShortcutAction::NewCanvas => {
                    if let Some(app) = aw.upgrade() {
                        app.set_new_canvas_open(true);
                    }
                    return;
                }
                ShortcutAction::SaveProject => {
                    if let Some(app) = aw.upgrade() {
                        app.invoke_project_save_requested();
                    }
                    return;
                }
                ShortcutAction::SaveProjectAs => {
                    if let Some(app) = aw.upgrade() {
                        app.invoke_project_save_as_requested();
                    }
                    return;
                }
                ShortcutAction::LoadProject => {
                    if let Some(app) = aw.upgrade() {
                        app.invoke_project_load_requested();
                    }
                    return;
                }
                ShortcutAction::ExportOra => {
                    if let Some(app) = aw.upgrade() {
                        app.invoke_export_ora_requested();
                    }
                    return;
                }
                ShortcutAction::ExportPng => {
                    if let Some(app) = aw.upgrade() {
                        app.invoke_export_png_requested();
                    }
                    return;
                }
                _ => {}
            }
            let mapped = match action {
                ShortcutAction::Undo => CanvasEvent::Undo,
                ShortcutAction::Redo => CanvasEvent::Redo,
                ShortcutAction::CopyLayer => CanvasEvent::CopyLayerOrSelection,
                ShortcutAction::PasteLayer => CanvasEvent::PasteAsNewLayer,
                ShortcutAction::CloseDocument => {
                    let active = aw
                        .upgrade()
                        .map(|a| a.get_active_document_index().max(0) as usize)
                        .unwrap_or(0);
                    CanvasEvent::CloseDocument { index: active }
                }
                ShortcutAction::NextDocument => CanvasEvent::NextDocument,
                ShortcutAction::NewCanvas
                | ShortcutAction::Settings
                | ShortcutAction::SaveProject
                | ShortcutAction::SaveProjectAs
                | ShortcutAction::LoadProject
                | ShortcutAction::ExportOra
                | ShortcutAction::ExportPng => unreachable!(),
                ShortcutAction::ToolPen => CanvasEvent::SelectTool { tool: ToolId::Pen },
                ShortcutAction::ToolBrush => CanvasEvent::SelectTool {
                    tool: ToolId::Brush,
                },
                ShortcutAction::ToolEraser => CanvasEvent::SelectTool {
                    tool: ToolId::Eraser,
                },
                ShortcutAction::ToolBucket => CanvasEvent::SelectTool {
                    tool: ToolId::Bucket,
                },
                ShortcutAction::ToolShape => {
                    let cur = aw
                        .upgrade()
                        .map(|a| a.get_active_tool().to_string())
                        .unwrap_or_default();
                    let next = match cur.as_str() {
                        "shape_line" => ToolId::ShapeRect,
                        "shape_rect" => ToolId::ShapeEllipse,
                        _ => ToolId::ShapeLine,
                    };
                    CanvasEvent::SelectTool { tool: next }
                }
                ShortcutAction::ToolSelectRect => CanvasEvent::SelectTool {
                    tool: ToolId::SelectRect,
                },
                ShortcutAction::ToolSelectLasso => CanvasEvent::SelectTool {
                    tool: ToolId::SelectLasso,
                },
                ShortcutAction::ToolMagicWand => CanvasEvent::SelectTool {
                    tool: ToolId::MagicWand,
                },
                ShortcutAction::ToolEyedropper => CanvasEvent::SelectTool {
                    tool: ToolId::Eyedropper,
                },
                ShortcutAction::ToolZoom => CanvasEvent::SelectTool { tool: ToolId::Zoom },
                ShortcutAction::SelectAll => CanvasEvent::SelectAll,
                ShortcutAction::Deselect => CanvasEvent::Deselect,
                ShortcutAction::InvertSelection => CanvasEvent::InvertSelection,
                ShortcutAction::DeleteSelected => CanvasEvent::DeleteSelected,
                ShortcutAction::TransformLayer => CanvasEvent::BeginTransform,
                ShortcutAction::FilterHsl => CanvasEvent::BeginFilter { kind: "hsl".into() },
                ShortcutAction::FilterLevels => CanvasEvent::BeginFilter {
                    kind: "levels".into(),
                },
                ShortcutAction::FilterInvert => CanvasEvent::ApplyInstantFilter {
                    kind: "invert".into(),
                },
                ShortcutAction::SwapMainSubColor => CanvasEvent::SwapMainSubColor,
                ShortcutAction::ToggleTransparentColor => CanvasEvent::ToggleTransparentColor,
                ShortcutAction::BrushSizeDecrease => CanvasEvent::StepBrushSize {
                    delta_diameter: -4.0,
                },
                ShortcutAction::BrushSizeIncrease => CanvasEvent::StepBrushSize {
                    delta_diameter: 4.0,
                },
                ShortcutAction::FlipHorizontal => CanvasEvent::ToggleFlipX,
                ShortcutAction::FitToWindow => CanvasEvent::FitToViewport,
                ShortcutAction::Zoom100 => CanvasEvent::ResetZoom100,
                ShortcutAction::ZoomIn | ShortcutAction::WheelZoomIn => {
                    CanvasEvent::ZoomFactor { factor: 1.25 }
                }
                ShortcutAction::ZoomOut | ShortcutAction::WheelZoomOut => {
                    CanvasEvent::ZoomFactor { factor: 0.8 }
                }
                ShortcutAction::RotateCcw => CanvasEvent::Rotate {
                    delta_rad: -0.2617994,
                },
                ShortcutAction::RotateCw => CanvasEvent::Rotate {
                    delta_rad: 0.2617994,
                },
                ShortcutAction::ResetRotation => CanvasEvent::ResetRotation,
                ShortcutAction::CycleBackground => CanvasEvent::CycleBackground,
                ShortcutAction::ToggleGrid => CanvasEvent::ToggleGrid,
                ShortcutAction::CycleSymmetry => CanvasEvent::CycleSymmetryMode,
                ShortcutAction::CyclePerspective => CanvasEvent::CyclePerspectiveMode,
                ShortcutAction::CanvasPanHold
                | ShortcutAction::CanvasZoomHold
                | ShortcutAction::CanvasRotateHold
                | ShortcutAction::EyedropperHold => return,
            };
            push_ev!(ev, aw, mapped);
        }
    };

    {
        let km = keymap.clone();
        let dispatch = dispatch_action.clone();
        app.on_shortcut_key_pressed(move |text, ctrl, shift, alt| {
            if let Some(action) = km.borrow().match_key(text.as_str(), ctrl, shift, alt) {
                dispatch(action);
            }
        });
    }

    let active_hold_key: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    {
        let km = keymap.clone();
        let hold_key = active_hold_key.clone();
        let aw = app.as_weak();
        app.on_shortcut_hold_key_pressed(move |text, ctrl, shift, alt| {
            let Some(action) = km.borrow().match_hold_key(text.as_str(), ctrl, shift, alt) else {
                return false;
            };
            let mode = match action {
                ShortcutAction::CanvasPanHold => "pan",
                ShortcutAction::CanvasZoomHold => "zoom",
                ShortcutAction::CanvasRotateHold => "rotate",
                ShortcutAction::EyedropperHold => "eyedropper",
                _ => return false,
            };
            *hold_key.borrow_mut() = Some(normalize_key_name(text.as_str()));
            if let Some(app) = aw.upgrade() {
                app.set_nav_hold_mode(mode.into());
                app.set_space_held(mode != "eyedropper");
            }
            true
        });
    }

    {
        let hold_key = active_hold_key.clone();
        let aw = app.as_weak();
        app.on_shortcut_hold_key_released(move |text| {
            let released = normalize_key_name(text.as_str());
            let should_clear = hold_key.borrow().as_ref().is_some_and(|k| k == &released);
            if should_clear {
                *hold_key.borrow_mut() = None;
                if let Some(app) = aw.upgrade() {
                    app.set_nav_hold_mode("".into());
                    app.set_space_held(false);
                }
            }
        });
    }

    {
        let km = keymap.clone();
        let dispatch = dispatch_action.clone();
        app.on_canvas_pointer_action(move |btn_id, ctrl, shift, alt| {
            let Some(action) = km.borrow().match_mouse(btn_id.as_str(), ctrl, shift, alt) else {
                return "".into();
            };
            match action {
                ShortcutAction::CanvasPanHold => "pan".into(),
                ShortcutAction::CanvasZoomHold => "zoom".into(),
                ShortcutAction::CanvasRotateHold => "rotate".into(),
                ShortcutAction::EyedropperHold => "eyedropper".into(),
                other => {
                    dispatch(other);
                    "".into()
                }
            }
        });
    }

    {
        let km = keymap.clone();
        let dispatch = dispatch_action.clone();
        let ev = canvas_events.clone();
        let aw = app.as_weak();
        app.on_canvas_wheel_action(move |wheel_id, ctrl, shift, alt, delta_y| {
            let Some(action) = km.borrow().match_wheel(wheel_id.as_str(), ctrl, shift, alt) else {
                return false;
            };
            match action {
                ShortcutAction::WheelZoomIn | ShortcutAction::WheelZoomOut => {
                    push_ev!(ev, aw, CanvasEvent::Zoom { delta: delta_y });
                    true
                }
                other => {
                    dispatch(other);
                    true
                }
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_search_text_changed(move |text| {
            sui.borrow_mut().search_text = text.to_string();
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_category_toggled(move |cat| {
            {
                let mut st = sui.borrow_mut();
                let cat_s = cat.to_string();
                if let Some(pos) = st.selected_categories.iter().position(|c| c == &cat_s) {
                    st.selected_categories.remove(pos);
                } else {
                    st.selected_categories.push(cat_s);
                }
            }
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_status_filters_changed(move |modified, conflicts, unbound| {
            {
                let mut st = sui.borrow_mut();
                st.filter_modified = modified;
                st.filter_conflicts = conflicts;
                st.filter_unbound = unbound;
            }
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_clear_filters(move || {
            {
                let mut st = sui.borrow_mut();
                st.selected_categories.clear();
                st.filter_modified = false;
                st.filter_conflicts = false;
                st.filter_unbound = false;
            }
            if let Some(app) = aw.upgrade() {
                app.global::<Shortcuts>().set_filter_modified(false);
                app.global::<Shortcuts>().set_filter_conflicts(false);
                app.global::<Shortcuts>().set_filter_unbound(false);
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_search_key_recorded(move |key, ctrl, shift, alt, meta| {
            let norm = normalize_key_name(key.as_str());
            if norm.is_empty() || is_modifier_only(&norm) {
                return;
            }
            sui.borrow_mut().search_stroke = Some(KeyStroke::new(
                Modifiers::new(ctrl, shift, alt, meta),
                &norm,
            ));
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_search_key_cleared(move || {
            sui.borrow_mut().search_stroke = None;
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_keyboard_modifiers_changed(move |ctrl, shift, alt| {
            {
                let mut st = sui.borrow_mut();
                st.mod_ctrl = ctrl;
                st.mod_shift = shift;
                st.mod_alt = alt;
            }
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_keyboard_key_clicked(move |key_id| {
            let id = key_id.as_str();
            if id.is_empty() {
                return;
            }
            let mut toggled_mod = false;
            {
                let mut st = sui.borrow_mut();
                match id {
                    "mod:ctrl" => {
                        st.mod_ctrl = !st.mod_ctrl;
                        toggled_mod = true;
                    }
                    "mod:shift" => {
                        st.mod_shift = !st.mod_shift;
                        toggled_mod = true;
                    }
                    "mod:alt" => {
                        st.mod_alt = !st.mod_alt;
                        toggled_mod = true;
                    }
                    _ => {
                        let mods = Modifiers::new(st.mod_ctrl, st.mod_shift, st.mod_alt, false);
                        let stroke = KeyStroke::new(mods, id);
                        if st.search_stroke.as_ref() == Some(&stroke) {
                            st.search_stroke = None;
                        } else {
                            st.search_stroke = Some(stroke);
                        }
                    }
                }
            }
            if let Some(app) = aw.upgrade() {
                if toggled_mod {
                    let st = sui.borrow();
                    app.global::<Shortcuts>().set_mod_ctrl(st.mod_ctrl);
                    app.global::<Shortcuts>().set_mod_shift(st.mod_shift);
                    app.global::<Shortcuts>().set_mod_alt(st.mod_alt);
                }
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_toggle_category_section(move |cat| {
            {
                let mut st = sui.borrow_mut();
                let cat_s = cat.to_string();
                if !st.collapsed_categories.remove(&cat_s) {
                    st.collapsed_categories.insert(cat_s);
                }
            }
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_capture_modifiers_changed(move |ctrl, shift, alt, meta| {
            {
                let mut st = sui.borrow_mut();
                st.capture_ctrl = ctrl;
                st.capture_shift = shift;
                st.capture_alt = alt;
                st.capture_meta = meta;
            }
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_select_action(move |action_id| {
            {
                let mut st = sui.borrow_mut();
                if st.selected_action_id == action_id.as_str() {
                    st.selected_action_id.clear();
                } else {
                    st.selected_action_id = action_id.to_string();
                }
            }
            if let Some(app) = aw.upgrade() {
                app.global::<Shortcuts>().set_selected_action_id(sui.borrow().selected_action_id.clone().into());
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_edit_binding(move |action_id, binding_idx| {
            if binding_idx < 0 {
                return;
            }
            let idx = binding_idx as usize;
            let (ctrl, shift, alt, meta, mode_str, label) = {
                let km_ref = km.borrow();
                let engine = km_ref.engine();
                let label = engine
                    .registry()
                    .get(action_id.as_str())
                    .map(|d| d.label.clone())
                    .unwrap_or_else(|| action_id.to_string());
                let stroke = engine.bindings_for(action_id.as_str()).get(idx).cloned();
                if let Some(s) = stroke {
                    (
                        s.modifiers.ctrl,
                        s.modifiers.shift,
                        s.modifiers.alt,
                        s.modifiers.meta,
                        s.mode.as_str().to_string(),
                        label,
                    )
                } else {
                    return;
                }
            };
            {
                let mut st = sui.borrow_mut();
                st.selected_action_id = action_id.to_string();
                st.capturing = true;
                st.editing_binding_index = Some(idx);
                st.capture_ctrl = ctrl;
                st.capture_shift = shift;
                st.capture_alt = alt;
                st.capture_meta = meta;
            }
            if let Some(app) = aw.upgrade() {
                app.global::<Shortcuts>().set_selected_action_id(action_id.clone());
                app.global::<Shortcuts>().set_editing_binding_index(binding_idx);
                app.global::<Shortcuts>().set_capture_trigger_mode(mode_str.into());
                app.global::<Shortcuts>().set_capturing_action_label(label.into());
                app.global::<Shortcuts>().set_capturing_action_id(action_id);
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let kp = keymap_path.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_update_binding_trigger(move |action_id, binding_idx, mode_str| {
            if binding_idx < 0 {
                return;
            }
            let idx = binding_idx as usize;
            let mode = TriggerMode::from_str_id(mode_str.as_str());
            let mut bindings = km
                .borrow()
                .engine()
                .bindings_for(action_id.as_str())
                .to_vec();
            let Some(mut stroke) = bindings.get(idx).cloned() else {
                return;
            };
            stroke.mode = mode;
            let has_conflicts = !km
                .borrow()
                .engine()
                .find_conflicts(action_id.as_str(), &stroke)
                .is_empty();
            if has_conflicts {
                sui.borrow_mut().pending_conflict = Some(PendingConflict {
                    action_id: action_id.to_string(),
                    binding_index: Some(idx),
                    stroke,
                });
            } else {
                bindings[idx] = stroke;
                km.borrow_mut()
                    .engine_mut()
                    .set_bindings(action_id.as_str(), bindings);
                if let Some(ref p) = kp {
                    let _ = km.borrow().save_to_file(p);
                }
                if let Some(app) = aw.upgrade() {
                    app.set_status_message("Trigger mode updated".into());
                }
            }
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_capture_started(move |action_id| {
            {
                let mut st = sui.borrow_mut();
                st.selected_action_id = action_id.to_string();
                st.capturing = true;
                st.editing_binding_index = None;
                st.capture_ctrl = false;
                st.capture_shift = false;
                st.capture_alt = false;
                st.capture_meta = false;
            }
            if let Some(app) = aw.upgrade() {
                let label = km
                    .borrow()
                    .engine()
                    .registry()
                    .get(action_id.as_str())
                    .map(|d| d.label.clone())
                    .unwrap_or_else(|| action_id.to_string());
                app.global::<Shortcuts>().set_selected_action_id(action_id.clone());
                app.global::<Shortcuts>().set_editing_binding_index(-1);
                app.global::<Shortcuts>().set_capture_trigger_mode("press".into());
                app.global::<Shortcuts>().set_capturing_action_label(label.into());
                app.global::<Shortcuts>().set_capturing_action_id(action_id);
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_capture_cancelled(move || {
            {
                let mut st = sui.borrow_mut();
                st.capturing = false;
                st.editing_binding_index = None;
            }
            if let Some(app) = aw.upgrade() {
                app.global::<Shortcuts>().set_capturing_action_id("".into());
                app.global::<Shortcuts>().set_capturing_action_label("".into());
                app.global::<Shortcuts>().set_editing_binding_index(-1);
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    {
        let km = keymap.clone();
        let kp = keymap_path.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_key_captured(
            move |action_id, binding_idx, key, ctrl, shift, alt, meta, mode_str| {
                let source = InputSource::from_token_id(key.as_str());
                if source.is_empty() {
                    return;
                }
                if let Some(k) = source.key_id()
                    && is_modifier_only(k)
                {
                    return;
                }
                let mode = TriggerMode::from_str_id(mode_str.as_str());
                let stroke =
                    KeyStroke::with_source(Modifiers::new(ctrl, shift, alt, meta), source, mode);
                let edit_idx = (binding_idx >= 0).then_some(binding_idx as usize);
                let has_conflicts = !km
                    .borrow()
                    .engine()
                    .find_conflicts(action_id.as_str(), &stroke)
                    .is_empty();
                if has_conflicts {
                    sui.borrow_mut().pending_conflict = Some(PendingConflict {
                        action_id: action_id.to_string(),
                        binding_index: edit_idx,
                        stroke,
                    });
                } else {
                    {
                        let mut km_mut = km.borrow_mut();
                        let engine = km_mut.engine_mut();
                        if let Some(idx) = edit_idx {
                            let mut bindings = engine.bindings_for(action_id.as_str()).to_vec();
                            if idx < bindings.len() {
                                bindings[idx] = stroke;
                                engine.set_bindings(action_id.as_str(), bindings);
                            } else {
                                engine.add_binding(action_id.as_str(), stroke);
                            }
                        } else {
                            engine.add_binding(action_id.as_str(), stroke);
                        }
                    }
                    if let Some(ref p) = kp {
                        let _ = km.borrow().save_to_file(p);
                    }
                    sui.borrow_mut().pending_conflict = None;
                    if let Some(app) = aw.upgrade() {
                        app.set_status_message("Shortcut updated".into());
                    }
                }
                {
                    let mut st = sui.borrow_mut();
                    st.capturing = false;
                    st.editing_binding_index = None;
                }
                if let Some(app) = aw.upgrade() {
                    app.global::<Shortcuts>().set_capturing_action_id("".into());
                    app.global::<Shortcuts>().set_capturing_action_label("".into());
                    app.global::<Shortcuts>().set_editing_binding_index(-1);
                    refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
                }
            },
        );
    }

    {
        let km = keymap.clone();
        let kp = keymap_path.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_remove_binding(move |action_id, index| {
            if index >= 0 {
                km.borrow_mut()
                    .engine_mut()
                    .remove_binding(action_id.as_str(), index as usize);
                if let Some(ref p) = kp {
                    let _ = km.borrow().save_to_file(p);
                }
            }
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
                app.set_status_message("Shortcut removed".into());
            }
        });
    }

    {
        let km = keymap.clone();
        let kp = keymap_path.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_reset_action(move |action_id| {
            km.borrow_mut()
                .engine_mut()
                .reset_action(action_id.as_str());
            if let Some(ref p) = kp {
                let _ = km.borrow().save_to_file(p);
            }
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
                app.set_status_message("Action shortcut reset".into());
            }
        });
    }

    {
        let km = keymap.clone();
        let kp = keymap_path.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_reset_defaults(move || {
            km.borrow_mut().reset_defaults();
            sui.borrow_mut().pending_conflict = None;
            if let Some(ref p) = kp {
                let _ = km.borrow().save_to_file(p);
            }
            if let Some(app) = aw.upgrade() {
                app.global::<Shortcuts>().set_capturing_action_id("".into());
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
                app.set_status_message("Shortcuts reset to CLIP STUDIO defaults".into());
            }
        });
    }

    {
        let km = keymap.clone();
        let kp = keymap_path.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_preset_selected(move |idx| {
            let selected = if idx >= 0 {
                let (id, name) = {
                    let km_ref = km.borrow();
                    km_ref
                        .engine()
                        .presets()
                        .get(idx as usize)
                        .map(|p| (p.id.clone(), p.name.clone()))
                        .unwrap_or_default()
                };
                if !id.is_empty() && km.borrow_mut().engine_mut().select_preset(&id) {
                    sui.borrow_mut().pending_conflict = None;
                    if let Some(ref p) = kp {
                        let _ = km.borrow().save_to_file(p);
                    }
                    Some(name)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
                if let Some(name) = selected {
                    app.set_status_message(format!("Keymap preset: {name}").into());
                }
            }
        });
    }

    {
        let km = keymap.clone();
        let kp = keymap_path.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_create_preset(move |name| {
            let created = km
                .borrow_mut()
                .engine_mut()
                .create_preset_from_current(name.as_str());
            if created.is_some() {
                sui.borrow_mut().pending_conflict = None;
                if let Some(ref p) = kp {
                    let _ = km.borrow().save_to_file(p);
                }
            }
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
                if created.is_some() {
                    app.set_status_message(format!("Created preset: {name}").into());
                }
            }
        });
    }

    {
        let km = keymap.clone();
        let kp = keymap_path.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_delete_preset(move || {
            let active_id = km.borrow().engine().active_preset_id().map(str::to_string);
            let deleted = active_id
                .as_deref()
                .is_some_and(|id| km.borrow_mut().engine_mut().delete_preset(id));
            if deleted {
                sui.borrow_mut().pending_conflict = None;
                if let Some(ref p) = kp {
                    let _ = km.borrow().save_to_file(p);
                }
            }
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
                if deleted {
                    app.set_status_message("Custom preset deleted".into());
                }
            }
        });
    }

    {
        let km = keymap.clone();
        let kp = keymap_path.clone();
        let sui = shortcut_ui.clone();
        let aw = app.as_weak();
        app.global::<Shortcuts>().on_resolve_conflict(move |mode| {
            let pending = sui.borrow_mut().pending_conflict.take();
            if let Some(PendingConflict {
                action_id,
                binding_index,
                stroke,
            }) = pending
            {
                match mode.as_str() {
                    "overwrite" => {
                        {
                            let mut km_mut = km.borrow_mut();
                            let engine = km_mut.engine_mut();
                            if let Some(idx) = binding_index {
                                let mut bindings = engine.bindings_for(&action_id).to_vec();
                                if idx < bindings.len() {
                                    bindings[idx] = stroke.clone();
                                    engine.set_bindings(&action_id, bindings);
                                }
                            }
                            engine.assign_and_unbind_conflicts(&action_id, stroke);
                        }
                        if let Some(ref p) = kp {
                            let _ = km.borrow().save_to_file(p);
                        }
                        if let Some(app) = aw.upgrade() {
                            app.set_status_message("Shortcut reassigned".into());
                        }
                    }
                    "keep-both" => {
                        {
                            let mut km_mut = km.borrow_mut();
                            let engine = km_mut.engine_mut();
                            if let Some(idx) = binding_index {
                                let mut bindings = engine.bindings_for(&action_id).to_vec();
                                if idx < bindings.len() {
                                    bindings[idx] = stroke;
                                    engine.set_bindings(&action_id, bindings);
                                } else {
                                    engine.add_binding(&action_id, stroke);
                                }
                            } else {
                                engine.add_binding(&action_id, stroke);
                            }
                        }
                        if let Some(ref p) = kp {
                            let _ = km.borrow().save_to_file(p);
                        }
                        if let Some(app) = aw.upgrade() {
                            app.set_status_message("Shortcut added (shared)".into());
                        }
                    }
                    _ => {}
                }
            }
            if let Some(app) = aw.upgrade() {
                refresh_shortcut_ui(&app, &km.borrow(), &sui.borrow());
            }
        });
    }

    // --- Canvas, Tool, Color, Brush, Layer & File Callbacks ---
    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_resized(move |w, h| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::Resize {
                width: (w as u32).max(1),
                height: (h as u32).max(1)
            }
        );
    });

    {
        let crect = canvas_rect.clone();
        app.on_canvas_bounds_changed(move |x, y, w, h| {
            *crect.borrow_mut() = Rect { x, y, w, h };
        });
    }

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_document_selected(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::SelectDocument {
                index: idx.max(0) as usize
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_document_closed(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::CloseDocument {
                index: idx.max(0) as usize
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_edit_copy_requested(move || {
        push_ev!(ev, aw, CanvasEvent::CopyLayerOrSelection);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_edit_paste_requested(move || {
        push_ev!(ev, aw, CanvasEvent::PasteAsNewLayer);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_cursor_moved(move |x, y| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::CursorMove {
                pos: Vec2::new(x, y)
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_cursor_left(move || {
        push_ev!(ev, aw, CanvasEvent::CursorLeave);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    let tm = tablet_manager.clone();
    app.on_canvas_stroke_start(move |x, y, pressure| {
        if tm.borrow().is_drawing() {
            return;
        }
        push_ev!(
            ev,
            aw,
            CanvasEvent::StrokeStart {
                pos: Vec2::new(x, y),
                pressure,
                tilt: Vec2::ZERO,
                is_eraser: false
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    let tm = tablet_manager.clone();
    app.on_canvas_stroke_move(move |x, y, pressure| {
        if tm.borrow().is_drawing() {
            return;
        }
        push_ev!(
            ev,
            aw,
            CanvasEvent::StrokeMove {
                pos: Vec2::new(x, y),
                pressure,
                tilt: Vec2::ZERO
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    let tm = tablet_manager.clone();
    app.on_canvas_stroke_end(move |x, y| {
        if tm.borrow().is_drawing() {
            return;
        }
        push_ev!(
            ev,
            aw,
            CanvasEvent::StrokeEnd {
                pos: Vec2::new(x, y)
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_eyedropper(move |x, y| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::Eyedropper {
                pos: Vec2::new(x, y)
            }
        );
    });

    // --- Phase 5: Flood Fill, Selection, & Transform Callbacks ---
    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_flood_fill(move |x, y| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::FloodFill {
                pos: Vec2::new(x, y)
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_select_rect(move |x0, y0, x1, y1, mode| {
        let mode_override = if mode.is_empty() {
            None
        } else {
            Some(mode.to_string())
        };
        push_ev!(
            ev,
            aw,
            CanvasEvent::SelectRect {
                start: Vec2::new(x0, y0),
                end: Vec2::new(x1, y1),
                mode_override,
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_select_ellipse(move |x0, y0, x1, y1, mode| {
        let mode_override = if mode.is_empty() {
            None
        } else {
            Some(mode.to_string())
        };
        push_ev!(
            ev,
            aw,
            CanvasEvent::SelectEllipse {
                start: Vec2::new(x0, y0),
                end: Vec2::new(x1, y1),
                mode_override,
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_lasso_start(move |x, y, mode| {
        let mode_override = if mode.is_empty() {
            None
        } else {
            Some(mode.to_string())
        };
        push_ev!(
            ev,
            aw,
            CanvasEvent::LassoStart {
                pos: Vec2::new(x, y),
                mode_override
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_lasso_point(move |x, y| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::LassoPoint {
                pos: Vec2::new(x, y)
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_lasso_end(move || {
        push_ev!(ev, aw, CanvasEvent::LassoEnd);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_magic_wand(move |x, y, mode| {
        let mode_override = if mode.is_empty() {
            None
        } else {
            Some(mode.to_string())
        };
        push_ev!(
            ev,
            aw,
            CanvasEvent::MagicWand {
                pos: Vec2::new(x, y),
                mode_override
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_fill_tolerance_changed(move |t| {
        push_ev!(ev, aw, CanvasEvent::ChangeFillTolerance { tolerance: t });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_fill_area_scaling_changed(move |px| {
        push_ev!(ev, aw, CanvasEvent::ChangeFillAreaScaling { px });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_fill_gap_close_changed(move |px| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ChangeFillGapClose {
                px: px.max(0) as u32
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_fill_reference_changed(move |reference| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ChangeFillReference {
                reference: reference.to_string()
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_selection_mode_changed(move |mode| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ChangeSelectionMode {
                mode: mode.to_string()
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_select_all_requested(move || {
        push_ev!(ev, aw, CanvasEvent::SelectAll);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_deselect_requested(move || {
        push_ev!(ev, aw, CanvasEvent::Deselect);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_invert_selection_requested(move || {
        push_ev!(ev, aw, CanvasEvent::InvertSelection);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_delete_selected_requested(move || {
        push_ev!(ev, aw, CanvasEvent::DeleteSelected);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_transform_begin_requested(move || {
        push_ev!(ev, aw, CanvasEvent::BeginTransform);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_transform_drag_delta(move |dx, dy, ds, dr| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::TransformDragDelta {
                dx,
                dy,
                scale_delta: ds,
                rot_delta_rad: dr,
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_transform_params_changed(move |tx, ty, sc, rot_deg| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::SetTransformParams {
                tx,
                ty,
                scale_x: sc,
                scale_y: sc,
                rotation_deg: rot_deg,
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_transform_flip_h_requested(move || {
        push_ev!(ev, aw, CanvasEvent::TransformFlipH);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_transform_flip_v_requested(move || {
        push_ev!(ev, aw, CanvasEvent::TransformFlipV);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_transform_reset_requested(move || {
        push_ev!(ev, aw, CanvasEvent::TransformReset);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_transform_commit_requested(move || {
        push_ev!(ev, aw, CanvasEvent::CommitTransform);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_transform_cancel_requested(move || {
        push_ev!(ev, aw, CanvasEvent::CancelTransform);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_filter_begin_requested(move |kind| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::BeginFilter {
                kind: kind.to_string()
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_filter_params_changed(move |kind, p0, p1, p2| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::UpdateFilter {
                kind: kind.to_string(),
                p0,
                p1,
                p2
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_filter_reset_requested(move || {
        if let Some(app) = aw.upgrade() {
            let kind_str = app.get_filter_kind().to_string();
            if let Some(fk) = FilterKind::from_str_id(&kind_str) {
                let def = FilterParams::default_for(fk);
                let (u0, u1, u2) = filter_params_to_ui(def);
                app.set_filter_p0(u0);
                app.set_filter_p1(u1);
                app.set_filter_p2(u2);
                push_ev!(
                    ev,
                    aw,
                    CanvasEvent::UpdateFilter {
                        kind: kind_str,
                        p0: u0,
                        p1: u1,
                        p2: u2
                    }
                );
            }
        }
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_filter_commit_requested(move || {
        push_ev!(ev, aw, CanvasEvent::CommitFilter);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_filter_cancel_requested(move || {
        push_ev!(ev, aw, CanvasEvent::CancelFilter);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_filter_instant_requested(move |kind| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ApplyInstantFilter {
                kind: kind.to_string()
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_grid_toggled(move || {
        push_ev!(ev, aw, CanvasEvent::ToggleGrid);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_grid_settings_changed(move |spacing_px, subdivisions, snap| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::SetGridSettings {
                spacing_px,
                subdivisions: subdivisions.max(1) as u32,
                snap,
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_symmetry_mode_changed(move |mode| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::SetSymmetryMode {
                mode: mode.to_string()
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_symmetry_cycle_requested(move || {
        push_ev!(ev, aw, CanvasEvent::CycleSymmetryMode);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_symmetry_params_changed(move |center_x, center_y, radial_count| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::SetSymmetryParams {
                center_x,
                center_y,
                radial_count: radial_count.max(2) as u32,
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_perspective_mode_changed(move |mode| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::SetPerspectiveMode {
                mode: mode.to_string()
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_perspective_cycle_requested(move || {
        push_ev!(ev, aw, CanvasEvent::CyclePerspectiveMode);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_perspective_params_changed(move |horizon_y, vp1_x, vp2_x, snap| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::SetPerspectiveParams {
                horizon_y,
                vp1_x,
                vp2_x,
                snap,
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_shape_filled_toggled(move |filled| {
        push_ev!(ev, aw, CanvasEvent::SetShapeFilled { filled });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_shape_preview(move |kind, x0, y0, x1, y1, shift_held| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ShapePreviewUpdate {
                kind: kind.to_string(),
                start: Vec2::new(x0, y0),
                end: Vec2::new(x1, y1),
                shift_held,
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_shape_commit(move |kind, x0, y0, x1, y1, shift_held| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ShapeCommit {
                kind: kind.to_string(),
                start: Vec2::new(x0, y0),
                end: Vec2::new(x1, y1),
                shift_held,
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_shape_cancel(move || {
        push_ev!(ev, aw, CanvasEvent::ShapeCancel);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_panned(move |dx, dy| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::Pan {
                delta: Vec2::new(dx, dy)
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_zoomed(move |delta| {
        push_ev!(ev, aw, CanvasEvent::Zoom { delta });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_zoom_factor(move |factor| {
        push_ev!(ev, aw, CanvasEvent::ZoomFactor { factor });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_zoom_percent_changed(move |pct| {
        push_ev!(ev, aw, CanvasEvent::SetZoom { zoom: pct / 100.0 });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_navigator_pan_to(move |nx, ny| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::NavigatorPanTo {
                norm_x: nx,
                norm_y: ny
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_rotated(move |delta_rad| {
        push_ev!(ev, aw, CanvasEvent::Rotate { delta_rad });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_rotation_reset(move || {
        push_ev!(ev, aw, CanvasEvent::ResetRotation);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_flip_x_toggled(move || {
        push_ev!(ev, aw, CanvasEvent::ToggleFlipX);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_fit_requested(move || {
        push_ev!(ev, aw, CanvasEvent::FitToViewport);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_zoom_100_requested(move || {
        push_ev!(ev, aw, CanvasEvent::ResetZoom100);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_background_cycled(move || {
        push_ev!(ev, aw, CanvasEvent::CycleBackground);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_undo(move || {
        push_ev!(ev, aw, CanvasEvent::Undo);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_redo(move || {
        push_ev!(ev, aw, CanvasEvent::Redo);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_tool_selected(move |tool_str| {
        if let Some(tool) = ToolId::from_str_id(tool_str.as_str()) {
            push_ev!(ev, aw, CanvasEvent::SelectTool { tool });
        }
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_color_selected(move |col| {
        let color = [
            col.red() as f32 / 255.0,
            col.green() as f32 / 255.0,
            col.blue() as f32 / 255.0,
            col.alpha() as f32 / 255.0,
        ];
        push_ev!(ev, aw, CanvasEvent::SetActiveColor { color });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_color_slot_selected(move |slot_str| {
        let slot = ActiveColorSlot::from_str_id(slot_str.as_str());
        push_ev!(ev, aw, CanvasEvent::SetColorSlot { slot });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_colors_swapped(move || {
        push_ev!(ev, aw, CanvasEvent::SwapMainSubColor);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_transparent_color_toggled(move || {
        push_ev!(ev, aw, CanvasEvent::ToggleTransparentColor);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_selected(move |id| {
        push_ev!(ev, aw, CanvasEvent::SelectBrush { id: id.to_string() });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_cycle_requested(move || {
        push_ev!(ev, aw, CanvasEvent::CycleBrush);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_duplicate_requested(move |id| {
        push_ev!(ev, aw, CanvasEvent::DuplicateBrush { id: id.to_string() });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_save_requested(move || {
        push_ev!(ev, aw, CanvasEvent::SaveActiveBrush);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_delete_requested(move |id| {
        push_ev!(ev, aw, CanvasEvent::DeleteBrush { id: id.to_string() });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_tip_changed(move |tip_id| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ChangeTipKind {
                tip_id: tip_id.to_string()
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_grain_changed(move |grain_id| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ChangeGrainKind {
                grain_id: grain_id.to_string()
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_size_changed(move |size| {
        push_ev!(ev, aw, CanvasEvent::ChangeSize { radius: size * 0.5 });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_smoother_changed(move |name| {
        let mode = match name.as_str() {
            "None" => SmoothingMode::None,
            "Weighted" => SmoothingMode::Weighted { factor: 0.35 },
            _ => SmoothingMode::Stabilizer {
                delay_radius: 18.0,
                smoothness: 0.8,
            },
        };
        push_ev!(ev, aw, CanvasEvent::ChangeSmoother { mode });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_hardness_changed(move |hardness| {
        push_ev!(ev, aw, CanvasEvent::ChangeHardness { hardness });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_spacing_changed(move |spacing| {
        push_ev!(ev, aw, CanvasEvent::ChangeSpacing { spacing });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_aspect_ratio_changed(move |aspect_ratio| {
        push_ev!(ev, aw, CanvasEvent::ChangeAspectRatio { aspect_ratio });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_isotropic_toggled(move |is_isotropic| {
        push_ev!(ev, aw, CanvasEvent::ToggleIsotropic { is_isotropic });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_smudge_rate_changed(move |smudge_rate| {
        push_ev!(ev, aw, CanvasEvent::ChangeSmudgeRate { smudge_rate });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_color_rate_changed(move |color_rate| {
        push_ev!(ev, aw, CanvasEvent::ChangeColorRate { color_rate });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_wet_edge_changed(move |wet_edge| {
        push_ev!(ev, aw, CanvasEvent::ChangeWetEdge { wet_edge });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_grain_depth_changed(move |grain_depth| {
        push_ev!(ev, aw, CanvasEvent::ChangeGrainDepth { grain_depth });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_curve_preset_changed(move |preset_name| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ChangeCurvePreset {
                preset_name: preset_name.to_string()
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_airbrush_toggled(move |enabled| {
        push_ev!(ev, aw, CanvasEvent::ToggleAirbrush { enabled });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_selected(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::SelectLayer {
                index: idx as usize
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_add_requested(move || {
        push_ev!(ev, aw, CanvasEvent::AddLayer);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_folder_add_requested(move || {
        push_ev!(ev, aw, CanvasEvent::AddFolder);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_remove_requested(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::RemoveLayer {
                index: idx as usize
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_duplicate_requested(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::DuplicateLayer {
                index: idx as usize
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_merge_down_requested(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::MergeLayerDown {
                index: idx as usize
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_merge_visible_requested(move || {
        push_ev!(ev, aw, CanvasEvent::MergeVisibleLayers);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_reordered(move |from, to| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ReorderLayer {
                from_index: from.max(0) as usize,
                to_index: to.max(0) as usize,
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_renamed(move |idx, name| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::RenameLayer {
                index: idx.max(0) as usize,
                name: name.to_string(),
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_clear_requested(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ClearLayer {
                index: idx.max(0) as usize
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_visibility_toggled(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ToggleLayerVisibility {
                index: idx as usize
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_blend_mode_cycle(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::CycleLayerBlendMode {
                index: idx as usize
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_blend_mode_changed(move |idx, mode_name| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::SetLayerBlendMode {
                index: idx.max(0) as usize,
                mode_name: mode_name.to_string(),
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_opacity_changed(move |idx, op| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ChangeLayerOpacity {
                index: idx as usize,
                opacity: op
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_alpha_lock_toggled(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ToggleLayerAlphaLock {
                index: idx.max(0) as usize
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_clip_toggled(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ToggleLayerClipToBelow {
                index: idx.max(0) as usize
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_reference_toggled(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ToggleLayerReference {
                index: idx.max(0) as usize
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_locked_toggled(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ToggleLayerLocked {
                index: idx.max(0) as usize
            }
        );
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_folder_toggled(move |idx| {
        push_ev!(
            ev,
            aw,
            CanvasEvent::ToggleFolderExpanded {
                index: idx.max(0) as usize
            }
        );
    });

    // --- Phase 6: New Canvas, Native File Dialogs (rfd), Recovery, & Unsaved Exit ---
    {
        let ev = canvas_events.clone();
        let doc_path = current_doc_path.clone();
        let aw = app.as_weak();
        app.on_new_canvas_created(move |w, h, dpi, bg, blend_space, precision| {
            if let Ok(mut guard) = doc_path.lock() {
                *guard = None;
            }
            push_ev!(
                ev,
                aw,
                CanvasEvent::NewDocument {
                    width: w.max(16) as u32,
                    height: h.max(16) as u32,
                    dpi: dpi.max(72) as u32,
                    background: bg.to_string(),
                    pixel_format: PixelFormat::new(
                        BlendSpace::from_tag(&blend_space).unwrap_or_default(),
                        Precision::from_tag(&precision).unwrap_or_default(),
                    ),
                }
            );
        });
    }

    let spawn_save_as_dialog = {
        let async_ev = async_file_events.clone();
        let doc_path = current_doc_path.clone();
        let aw = app.as_weak();
        move |quit_after: bool| {
            let async_ev = async_ev.clone();
            let doc_path = doc_path.clone();
            let aw = aw.clone();
            std::thread::spawn(move || {
                let picked = rfd::FileDialog::new()
                    .set_title("Save Laminis Project")
                    .set_file_name("artwork.laminis")
                    .add_filter("Laminis Project (*.laminis)", &["laminis"])
                    .save_file();
                if let Some(mut path) = picked {
                    if path.extension().is_none() {
                        path.set_extension("laminis");
                    }
                    if let Ok(mut guard) = doc_path.lock() {
                        *guard = Some(path.clone());
                    }
                    if let Ok(mut q) = async_ev.lock() {
                        q.push(CanvasEvent::SaveProjectToPath { path, quit_after });
                    }
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(app) = aw.upgrade() {
                            app.window().request_redraw();
                        }
                    });
                }
            });
        }
    };

    {
        let ev = canvas_events.clone();
        let doc_path = current_doc_path.clone();
        let aw = app.as_weak();
        let save_as = spawn_save_as_dialog.clone();
        app.on_project_save_requested(move || {
            let existing = doc_path.lock().ok().and_then(|g| g.clone());
            if let Some(path) = existing {
                push_ev!(
                    ev,
                    aw,
                    CanvasEvent::SaveProjectToPath {
                        path,
                        quit_after: false
                    }
                );
            } else {
                save_as(false);
            }
        });
    }

    {
        let save_as = spawn_save_as_dialog.clone();
        app.on_project_save_as_requested(move || {
            save_as(false);
        });
    }

    {
        let async_ev = async_file_events.clone();
        let doc_path = current_doc_path.clone();
        let aw = app.as_weak();
        app.on_project_load_requested(move || {
            let async_ev = async_ev.clone();
            let doc_path = doc_path.clone();
            let aw = aw.clone();
            std::thread::spawn(move || {
                let picked = rfd::FileDialog::new()
                    .set_title("Open Project or Image")
                    .add_filter(
                        "Supported Artwork (*.laminis, *.ora, *.png, *.jpg, *.webp)",
                        &["laminis", "ora", "png", "jpg", "jpeg", "webp"],
                    )
                    .add_filter("Laminis Project (*.laminis)", &["laminis"])
                    .add_filter("OpenRaster (*.ora)", &["ora"])
                    .add_filter(
                        "Images (*.png, *.jpg, *.webp)",
                        &["png", "jpg", "jpeg", "webp"],
                    )
                    .pick_file();
                if let Some(path) = picked {
                    let is_laminis = path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("laminis"));
                    if let Ok(mut guard) = doc_path.lock() {
                        *guard = if is_laminis { Some(path.clone()) } else { None };
                    }
                    if let Ok(mut q) = async_ev.lock() {
                        q.push(CanvasEvent::OpenFileFromPath {
                            path,
                            is_recovery: false,
                        });
                    }
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(app) = aw.upgrade() {
                            app.window().request_redraw();
                        }
                    });
                }
            });
        });
    }

    {
        let async_ev = async_file_events.clone();
        let aw = app.as_weak();
        app.on_import_image_layer_requested(move || {
            let async_ev = async_ev.clone();
            let aw = aw.clone();
            std::thread::spawn(move || {
                let picked = rfd::FileDialog::new()
                    .set_title("Import Image as Layer")
                    .add_filter(
                        "Images (*.png, *.jpg, *.webp)",
                        &["png", "jpg", "jpeg", "webp"],
                    )
                    .pick_file();
                if let Some(path) = picked {
                    if let Ok(mut q) = async_ev.lock() {
                        q.push(CanvasEvent::ImportImageLayer { path });
                    }
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(app) = aw.upgrade() {
                            app.window().request_redraw();
                        }
                    });
                }
            });
        });
    }

    {
        let async_ev = async_file_events.clone();
        let aw = app.as_weak();
        app.on_export_ora_requested(move || {
            let async_ev = async_ev.clone();
            let aw = aw.clone();
            std::thread::spawn(move || {
                let picked = rfd::FileDialog::new()
                    .set_title("Export OpenRaster (.ora)")
                    .set_file_name("artwork.ora")
                    .add_filter("OpenRaster (*.ora)", &["ora"])
                    .save_file();
                if let Some(mut path) = picked {
                    if path.extension().is_none() {
                        path.set_extension("ora");
                    }
                    if let Ok(mut q) = async_ev.lock() {
                        q.push(CanvasEvent::ExportOraToPath { path });
                    }
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(app) = aw.upgrade() {
                            app.window().request_redraw();
                        }
                    });
                }
            });
        });
    }

    {
        let async_ev = async_file_events.clone();
        let aw = app.as_weak();
        app.on_export_png_requested(move || {
            let async_ev = async_ev.clone();
            let aw = aw.clone();
            std::thread::spawn(move || {
                let picked = rfd::FileDialog::new()
                    .set_title("Export Image (PNG / JPEG / WebP)")
                    .set_file_name("artwork.png")
                    .add_filter("PNG Image (*.png)", &["png"])
                    .add_filter("JPEG Image (*.jpg, *.jpeg)", &["jpg", "jpeg"])
                    .add_filter("WebP Image (*.webp)", &["webp"])
                    .save_file();
                if let Some(mut path) = picked {
                    if path.extension().is_none() {
                        path.set_extension("png");
                    }
                    if let Ok(mut q) = async_ev.lock() {
                        q.push(CanvasEvent::ExportImageToPath { path });
                    }
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(app) = aw.upgrade() {
                            app.window().request_redraw();
                        }
                    });
                }
            });
        });
    }

    {
        let ev = canvas_events.clone();
        let rec = recovery_path.clone();
        let aw = app.as_weak();
        app.on_recovery_accepted(move || {
            if let Some(ref p) = rec {
                push_ev!(
                    ev,
                    aw,
                    CanvasEvent::OpenFileFromPath {
                        path: p.clone(),
                        is_recovery: true,
                    }
                );
            }
        });
    }

    {
        let rec = recovery_path.clone();
        app.on_recovery_discarded(move || {
            if let Some(ref p) = rec {
                let _ = std::fs::remove_file(p);
            }
        });
    }

    {
        let ev = canvas_events.clone();
        let doc_path = current_doc_path.clone();
        let allow = allow_close.clone();
        let aw = app.as_weak();
        let save_as = spawn_save_as_dialog;
        app.on_unsaved_save_and_quit(move || {
            allow.set(true);
            let existing = doc_path.lock().ok().and_then(|g| g.clone());
            if let Some(path) = existing {
                push_ev!(
                    ev,
                    aw,
                    CanvasEvent::SaveProjectToPath {
                        path,
                        quit_after: true
                    }
                );
            } else {
                save_as(true);
            }
        });
    }

    {
        let allow = allow_close.clone();
        let rec = recovery_path.clone();
        app.on_unsaved_discard_and_quit(move || {
            allow.set(true);
            if let Some(ref p) = rec {
                let _ = std::fs::remove_file(p);
            }
            let _ = slint::quit_event_loop();
        });
    }

    app.run()?;
    Ok(())
}

fn set_status(app_weak: &slint::Weak<AppWindow>, msg: impl Into<String>) {
    let text = msg.into();
    let app_weak = app_weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(app) = app_weak.upgrade() {
            app.set_status_message(text.into());
        }
    });
}
