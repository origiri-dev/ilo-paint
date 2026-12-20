#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use glam::Vec2;
use laminis_brush::{
    BezierCurve, BrushLibrary, BrushTipKind, DynamicSetting, PaperGrainKind, SensorKind,
    SmoothingMode, StrokeInput, StrokePipeline, builtin_grain_textures, builtin_tip_textures,
};
use laminis_canvas::layer::BlendMode;
use laminis_canvas::{Canvas, CanvasBackground, StrokeBlendMode};
use laminis_editor_shell::{AppWindow, BrushRow, LayerRow, PaneCell, relayout_panes};
use laminis_shell_state::{AppPaths, CanvasEvent, PaneState};
use laminis_tablet::{StylusButton, TabletEvent, TabletManager};
use origiri_panes::layout::Rect;
use origiri_viewport::ViewportBridge;
use slint::{ComponentHandle, ModelRc, VecModel};

struct CanvasGpu {
    canvas: Canvas,
    bridge: ViewportBridge,
    pipeline: StrokePipeline,
    brush_library: BrushLibrary,
    active_brush_id: String,
    brushes_dir: Option<PathBuf>,
    current_color: [f32; 4],
    transparent_color: bool,
    start_time: Instant,
    needs_redraw: bool,
    initialized: bool,
}

impl CanvasGpu {
    fn sync_cursor_metrics(&mut self) {
        let s = self.pipeline.settings();
        self.canvas.cursor.radius_px = (s.radius * self.canvas.transform.zoom).max(2.0);
        self.canvas.cursor.aspect_ratio = s.aspect_ratio;
        self.canvas.cursor.rotation = self.canvas.transform.rotation;
    }

    fn active_brush_is_eraser(&self) -> bool {
        self.brush_library
            .get(&self.active_brush_id)
            .is_some_and(|b| b.is_eraser)
    }

    /// Re-applies the active `BrushDefinition` into `StrokePipeline` with resolved GPU texture indices.
    fn apply_active_brush_to_pipeline(&mut self) {
        let Some(def) = self.brush_library.get(&self.active_brush_id).cloned() else {
            return;
        };
        let tip_idx = self.canvas.resolve_tip_index(&def.tip);
        let grain_idx = self.canvas.resolve_grain_index(&def.grain);
        let runtime = def.to_runtime_settings(self.current_color, tip_idx, grain_idx);
        self.pipeline.set_settings(runtime);
        self.sync_cursor_metrics();
    }

    /// Pushes the brush list and active brush settings into the Slint UI on the event loop.
    fn push_brush_ui(&self, app_weak: &slint::Weak<AppWindow>) {
        let rows = build_brush_rows(&self.brush_library, &self.active_brush_id);
        let active_id = self.active_brush_id.clone();
        let active_def = self.brush_library.get(&self.active_brush_id).cloned();
        let app_weak = app_weak.clone();

        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = app_weak.upgrade() {
                app.set_brush_rows(ModelRc::new(VecModel::from(rows)));
                app.set_active_brush_id(active_id.into());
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
}

fn build_layer_rows(canvas: &Canvas) -> Vec<LayerRow> {
    canvas
        .layers
        .iter()
        .enumerate()
        .map(|(i, l)| LayerRow {
            id: l.id as i32,
            name: l.name.clone().into(),
            visible: l.visible,
            opacity: l.opacity,
            blend_mode: l.blend_mode.name().into(),
            active: i == canvas.active_layer_idx,
        })
        .collect()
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

fn main() -> Result<()> {
    let app_paths = AppPaths::resolve();
    if let Some(ref paths) = app_paths {
        if let Err(err) = paths.ensure_dirs() {
            eprintln!("[laminis] Failed to initialize user data directories: {err}");
        }
    }
    let brushes_dir = app_paths.as_ref().map(|p| p.brushes_dir());

    slint::BackendSelector::new()
        .require_wgpu_30(slint::wgpu_30::WGPUConfiguration::Automatic(
            ViewportBridge::recommended_wgpu_settings(),
        ))
        .select()?;

    let app = AppWindow::new()?;
    laminis_editor_shell::theme::apply_native(&app);
    let _theme_watch = laminis_editor_shell::theme::watch_native(&app);

    let canvas_gpu: Rc<RefCell<Option<CanvasGpu>>> = Rc::new(RefCell::new(None));
    let canvas_events: Rc<RefCell<Vec<CanvasEvent>>> = Rc::new(RefCell::new(Vec::new()));
    let canvas_rect: Rc<RefCell<Rect>> = Rc::new(RefCell::new(Rect {
        x: 0.0,
        y: 0.0,
        w: 1280.0 * 0.72,
        h: 800.0,
    }));

    let window_handle = Arc::new(app.window().window_handle());
    let (tablet_manager, has_native) = match TabletManager::new_from_window(&window_handle) {
        Ok(mgr) => {
            eprintln!("[laminis] Native pen tablet backend connected");
            (Rc::new(RefCell::new(mgr)), true)
        }
        Err(err) => {
            eprintln!("[laminis] Native pen tablet unavailable ({err}), fallback active");
            (Rc::new(RefCell::new(TabletManager::new_fallback())), false)
        }
    };
    app.set_tablet_info(if has_native {
        "Tablet: Native".into()
    } else {
        "Tablet: Fallback".into()
    });

    let _tablet_timer = slint::Timer::default();
    _tablet_timer.start(slint::TimerMode::Repeated, std::time::Duration::from_millis(8), {
        let tablet = tablet_manager.clone();
        let events = canvas_events.clone();
        let canvas_rect = canvas_rect.clone();
        let app_weak = app.as_weak();
        let mut tablet_drawing = false;

        move || {
            let mut mgr = tablet.borrow_mut();
            let Ok(tablet_events) = mgr.pump_events() else { return };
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
                        if wx >= rect.x && wx <= rect.x + rect.w && wy >= rect.y && wy <= rect.y + rect.h {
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
                        if wx >= rect.x && wx <= rect.x + rect.w && wy >= rect.y && wy <= rect.y + rect.h {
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
                            let local_pos = Vec2::new(pose.position.x - rect.x, pose.position.y - rect.y);
                            ev_guard.push(CanvasEvent::StrokeEnd { pos: local_pos });
                            needs_redraw = true;
                        }
                    }
                    TabletEvent::Button { button: StylusButton::Barrel1, pressed: true, .. } => {
                        if let Some(pose) = mgr.last_pose() {
                            let wx = pose.position.x;
                            let wy = pose.position.y;
                            if wx >= rect.x && wx <= rect.x + rect.w && wy >= rect.y && wy <= rect.y + rect.h {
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
    });

    let cells_model: Rc<VecModel<PaneCell>> = Rc::new(VecModel::default());
    let pane_state = Rc::new(RefCell::new(PaneState::new()));
    app.set_pane_cells(ModelRc::from(cells_model.clone()));
    relayout_panes(&pane_state, &canvas_rect, &cells_model);

    let notifier_canvas = canvas_gpu.clone();
    let notifier_events = canvas_events.clone();
    let notifier_app = app.as_weak();
    let setup_brushes_dir = brushes_dir.clone();
    app.window().set_rendering_notifier(move |state, graphics_api| {
        let slint::GraphicsAPI::WGPU30 { device, queue, .. } = graphics_api else {
            return;
        };
        match state {
            slint::RenderingState::RenderingSetup => {
                let bridge = ViewportBridge::new(960, 640);
                let mut canvas = Canvas::new(device, 2048, 2048, wgpu::TextureFormat::Rgba8Unorm);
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
                    canvas,
                    bridge,
                    pipeline: StrokePipeline::default(),
                    brush_library,
                    active_brush_id,
                    brushes_dir: setup_brushes_dir.clone(),
                    current_color: [0.12, 0.12, 0.15, 1.0],
                    transparent_color: false,
                    start_time: Instant::now(),
                    needs_redraw: true,
                    initialized: false,
                };
                created.apply_active_brush_to_pipeline();
                created.push_brush_ui(&notifier_app);

                if let Some(app) = notifier_app.upgrade() {
                    app.set_layer_rows(ModelRc::new(VecModel::from(build_layer_rows(&created.canvas))));
                    app.set_active_layer_index(0);
                    app.set_background_mode_name(created.canvas.background.name().into());
                    app.window().request_redraw();
                }
                *notifier_canvas.borrow_mut() = Some(created);
            }
            slint::RenderingState::BeforeRendering => {
                let mut canvas_guard = notifier_canvas.borrow_mut();
                if let Some(cg) = canvas_guard.as_mut() {
                    let events: Vec<CanvasEvent> = notifier_events.borrow_mut().drain(..).collect();
                    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("Canvas Command Encoder"),
                    });
                    let mut did_paint = false;
                    let mut layers_changed = false;

                    for ev in events {
                        match ev {
                            CanvasEvent::Resize { width, height } => {
                                cg.bridge.resize(width, height);
                                cg.canvas.transform.viewport_size = Vec2::new(width as f32, height as f32);
                                if !cg.initialized {
                                    cg.canvas.transform.fit_to_viewport();
                                    cg.initialized = true;
                                }
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::CursorMove { pos } => {
                                cg.canvas.cursor.screen_pos = pos;
                                cg.canvas.cursor.visible = true;
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::CursorLeave => {
                                if cg.canvas.cursor.visible {
                                    cg.canvas.cursor.visible = false;
                                    cg.needs_redraw = true;
                                }
                            }
                            CanvasEvent::StrokeStart { pos, pressure, tilt, is_eraser } => {
                                let erase = is_eraser || cg.active_brush_is_eraser() || cg.transparent_color;
                                cg.canvas.begin_stroke(if erase {
                                    StrokeBlendMode::Erase
                                } else {
                                    StrokeBlendMode::Normal
                                });

                                let mut settings = cg.pipeline.settings().clone();
                                settings.color = if erase {
                                    [1.0, 1.0, 1.0, 1.0]
                                } else {
                                    cg.current_color
                                };
                                cg.pipeline.set_settings(settings);

                                let canvas_pos = cg.canvas.transform.screen_to_canvas(pos);
                                let input = StrokeInput::new(canvas_pos, pressure, cg.start_time.elapsed()).with_tilt(tilt);
                                let dabs = cg.pipeline.start(input);
                                let smudge_rate = cg.pipeline.settings().smudge_rate;
                                let color_rate = cg.pipeline.settings().color_rate;
                                cg.canvas.render_dabs_with_smudge(device, queue, &mut encoder, &dabs, smudge_rate, color_rate);
                                cg.needs_redraw = true;
                                did_paint = true;
                            }
                            CanvasEvent::StrokeMove { pos, pressure, tilt } => {
                                let canvas_pos = cg.canvas.transform.screen_to_canvas(pos);
                                let input = StrokeInput::new(canvas_pos, pressure, cg.start_time.elapsed()).with_tilt(tilt);
                                let dabs = cg.pipeline.push(input);
                                let smudge_rate = cg.pipeline.settings().smudge_rate;
                                let color_rate = cg.pipeline.settings().color_rate;
                                cg.canvas.render_dabs_with_smudge(device, queue, &mut encoder, &dabs, smudge_rate, color_rate);
                                cg.needs_redraw = true;
                                did_paint = true;
                            }
                            CanvasEvent::StrokeEnd { pos } => {
                                let canvas_pos = cg.canvas.transform.screen_to_canvas(pos);
                                let input = StrokeInput::new(canvas_pos, 0.0, cg.start_time.elapsed());
                                let dabs = cg.pipeline.finish(input);
                                let smudge_rate = cg.pipeline.settings().smudge_rate;
                                let color_rate = cg.pipeline.settings().color_rate;
                                cg.canvas.render_dabs_with_smudge(device, queue, &mut encoder, &dabs, smudge_rate, color_rate);
                                cg.canvas.commit_stroke(device, &mut encoder);
                                cg.needs_redraw = true;
                                did_paint = true;
                            }
                            CanvasEvent::Pan { delta } => {
                                cg.canvas.transform.pan += delta;
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::Zoom { delta } => {
                                let factor = if delta > 0.0 { 1.15 } else { 0.85 };
                                cg.canvas.transform.zoom = (cg.canvas.transform.zoom * factor).clamp(0.02, 50.0);
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::Rotate { delta_rad } => {
                                cg.canvas.transform.rotate_by(delta_rad);
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::ResetRotation => {
                                cg.canvas.transform.reset_rotation();
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::ToggleFlipX => {
                                cg.canvas.transform.toggle_flip_x();
                                let flipped = cg.canvas.transform.flip_x;
                                let app_weak = notifier_app.clone();
                                let _ = slint::invoke_from_event_loop(move || {
                                    if let Some(app) = app_weak.upgrade() {
                                        app.set_canvas_flipped_x(flipped);
                                    }
                                });
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::FitToViewport => {
                                cg.canvas.transform.fit_to_viewport();
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
                            }
                            CanvasEvent::ResetZoom100 => {
                                cg.canvas.transform.reset_zoom_100();
                                cg.sync_cursor_metrics();
                                cg.needs_redraw = true;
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
                            }
                            CanvasEvent::ToggleTransparentColor => {
                                cg.transparent_color = !cg.transparent_color;
                                let active = cg.transparent_color;
                                let app_weak = notifier_app.clone();
                                let _ = slint::invoke_from_event_loop(move || {
                                    if let Some(app) = app_weak.upgrade() {
                                        app.set_transparent_color_active(active);
                                    }
                                });
                            }
                            CanvasEvent::Undo => {
                                if cg.canvas.undo() {
                                    cg.needs_redraw = true;
                                    did_paint = true;
                                }
                            }
                            CanvasEvent::Redo => {
                                if cg.canvas.redo() {
                                    cg.needs_redraw = true;
                                    did_paint = true;
                                }
                            }
                            CanvasEvent::SelectBrush { id } => {
                                if cg.brush_library.get(&id).is_some() {
                                    cg.active_brush_id = id;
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
                                    let next_id = all[(idx + 1) % all.len()].id.clone();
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
                                    let app_weak = notifier_app.clone();
                                    let _ = slint::invoke_from_event_loop(move || {
                                        if let Some(app) = app_weak.upgrade() {
                                            app.set_status_message("Duplicated brush preset".into());
                                        }
                                    });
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
                                let app_weak = notifier_app.clone();
                                let _ = slint::invoke_from_event_loop(move || {
                                    if let Some(app) = app_weak.upgrade() {
                                        app.set_status_message(status.into());
                                    }
                                });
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
                            CanvasEvent::ChangeColor { color } => {
                                cg.current_color = color;
                                cg.transparent_color = false;
                                let mut s = cg.pipeline.settings().clone();
                                s.color = color;
                                cg.pipeline.set_settings(s);

                                let app_weak = notifier_app.clone();
                                let _ = slint::invoke_from_event_loop(move || {
                                    if let Some(app) = app_weak.upgrade() {
                                        app.set_transparent_color_active(false);
                                    }
                                });
                            }
                            CanvasEvent::Eyedropper { pos } => {
                                let canvas_pos = cg.canvas.transform.screen_to_canvas(pos);
                                let color = cg.canvas.sample_color_at(device, queue, canvas_pos);
                                cg.current_color = color;
                                cg.transparent_color = false;
                                let mut s = cg.pipeline.settings().clone();
                                s.color = color;
                                cg.pipeline.set_settings(s);

                                let app_weak = notifier_app.clone();
                                let slint_col = slint::Color::from_argb_f32(color[3], color[0], color[1], color[2]);
                                let _ = slint::invoke_from_event_loop(move || {
                                    if let Some(app) = app_weak.upgrade() {
                                        app.set_current_color(slint_col);
                                        app.set_transparent_color_active(false);
                                    }
                                });
                            }
                            CanvasEvent::AddLayer => {
                                let name = format!("Layer {}", cg.canvas.layers.len() + 1);
                                cg.canvas.add_layer(device, &name);
                                cg.needs_redraw = true;
                                did_paint = true;
                                layers_changed = true;
                            }
                            CanvasEvent::RemoveLayer { index } => {
                                if cg.canvas.remove_layer(index) {
                                    cg.needs_redraw = true;
                                    did_paint = true;
                                    layers_changed = true;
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
                                    cg.needs_redraw = true;
                                    did_paint = true;
                                    layers_changed = true;
                                }
                            }
                            CanvasEvent::CycleLayerBlendMode { index } => {
                                if let Some(cur) = cg.canvas.layers.get(index).map(|l| l.blend_mode) {
                                    let next = match cur {
                                        BlendMode::Normal => BlendMode::Multiply,
                                        BlendMode::Multiply => BlendMode::Screen,
                                        BlendMode::Screen => BlendMode::Add,
                                        BlendMode::Add => BlendMode::Overlay,
                                        BlendMode::Overlay => BlendMode::Normal,
                                    };
                                    cg.canvas.set_layer_blend_mode(index, next);
                                    cg.needs_redraw = true;
                                    did_paint = true;
                                    layers_changed = true;
                                }
                            }
                            CanvasEvent::ChangeLayerOpacity { index, opacity } => {
                                cg.canvas.set_layer_opacity(index, opacity);
                                cg.needs_redraw = true;
                                did_paint = true;
                                layers_changed = true;
                            }
                            CanvasEvent::SaveProject => {
                                let _ = std::fs::create_dir_all("exports");
                                let mut status = "Save failed".to_string();
                                let canvas_doc = laminis_project::canvas_to_ora_document(&mut cg.canvas, device, queue);
                                let preview = cg.canvas.export_preview_pixels(device, queue);
                                let project = laminis_project::LaminisProject::build_2d(
                                    canvas_doc,
                                    cg.canvas.active_layer_idx,
                                    Some(preview),
                                );
                                if let Ok(()) = laminis_project::save_project_to_file("exports/project.laminis", &project) {
                                    status = "Saved: exports/project.laminis".into();
                                }
                                let app_weak = notifier_app.clone();
                                let _ = slint::invoke_from_event_loop(move || {
                                    if let Some(app) = app_weak.upgrade() {
                                        app.set_status_message(status.into());
                                    }
                                });
                            }
                            CanvasEvent::LoadProject => {
                                let mut status = "Load failed".to_string();
                                if let Ok(project) = laminis_project::load_project_from_file("exports/project.laminis") {
                                    laminis_project::load_ora_into_canvas(&mut cg.canvas, &project.canvas_doc, device, queue);
                                    cg.canvas.active_layer_idx =
                                        project.manifest.canvas.active_layer_idx.min(cg.canvas.layers.len() - 1);
                                    layers_changed = true;
                                    did_paint = true;
                                    cg.needs_redraw = true;
                                    status = "Loaded: exports/project.laminis".into();
                                }
                                let app_weak = notifier_app.clone();
                                let _ = slint::invoke_from_event_loop(move || {
                                    if let Some(app) = app_weak.upgrade() {
                                        app.set_status_message(status.into());
                                    }
                                });
                            }
                            CanvasEvent::ExportOra => {
                                let _ = std::fs::create_dir_all("exports");
                                let mut status = "Export ORA failed".to_string();
                                let doc = laminis_project::canvas_to_ora_document(&mut cg.canvas, device, queue);
                                if let Ok(()) = laminis_project::save_ora("exports/canvas.ora", &doc) {
                                    status = "Exported: exports/canvas.ora".into();
                                }
                                let app_weak = notifier_app.clone();
                                let _ = slint::invoke_from_event_loop(move || {
                                    if let Some(app) = app_weak.upgrade() {
                                        app.set_status_message(status.into());
                                    }
                                });
                            }
                            CanvasEvent::ExportPng => {
                                let _ = std::fs::create_dir_all("exports");
                                let mut status = "Export PNG failed".to_string();
                                let pixels = cg.canvas.export_preview_pixels(device, queue);
                                let opts = laminis_project::ImageExportOptions::default();
                                if let Ok(()) = laminis_project::export_canvas_to_png_file(
                                    "exports/canvas.png",
                                    &pixels,
                                    cg.canvas.width,
                                    cg.canvas.height,
                                    &opts,
                                ) {
                                    status = "Exported: exports/canvas.png".into();
                                }
                                let app_weak = notifier_app.clone();
                                let _ = slint::invoke_from_event_loop(move || {
                                    if let Some(app) = app_weak.upgrade() {
                                        app.set_status_message(status.into());
                                    }
                                });
                            }
                        }
                    }

                    if layers_changed {
                        let rows = build_layer_rows(&cg.canvas);
                        let active_idx = cg.canvas.active_layer_idx as i32;
                        let app_weak = notifier_app.clone();
                        let _ = slint::invoke_from_event_loop(move || {
                            if let Some(app) = app_weak.upgrade() {
                                app.set_layer_rows(ModelRc::new(VecModel::from(rows)));
                                app.set_active_layer_index(active_idx);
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
                }
            }
            _ => {}
        }
    })?;

    let relayout_state = pane_state.clone();
    let relayout_canvas_rect = canvas_rect.clone();
    let relayout_cells_model = cells_model.clone();
    app.on_relayout(move |w, h| {
        relayout_state.borrow_mut().viewport = Rect { x: 0.0, y: 0.0, w, h };
        relayout_panes(&relayout_state, &relayout_canvas_rect, &relayout_cells_model);
    });

    let resize_start_state = pane_state.clone();
    app.on_resize_divider_start(move |split_id, index| {
        let mut st = resize_start_state.borrow_mut();
        st.divider_drag = st.tree.divider_baseline(split_id, index as usize);
    });

    let resize_state = pane_state.clone();
    let resize_canvas_rect = canvas_rect.clone();
    let resize_cells_model = cells_model.clone();
    app.on_resize_divider(move |split_id, _index, pair_px, delta_px| {
        {
            let mut st = resize_state.borrow_mut();
            let baseline = st.divider_drag.filter(|b| b.split_id == split_id);
            if let Some(baseline) = baseline {
                st.tree.resize_pair(baseline, pair_px, delta_px);
            }
        }
        relayout_panes(&resize_state, &resize_canvas_rect, &resize_cells_model);
    });

    let resize_end_state = pane_state.clone();
    app.on_resize_divider_end(move || {
        resize_end_state.borrow_mut().divider_drag = None;
    });

    // Helper macro to push a CanvasEvent and schedule redraw
    macro_rules! push_ev {
        ($events:expr, $app:expr, $ev:expr) => {{
            $events.borrow_mut().push($ev);
            if let Some(app) = $app.upgrade() {
                app.window().request_redraw();
            }
        }};
    }

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_resized(move |w, h| {
        push_ev!(ev, aw, CanvasEvent::Resize { width: (w as u32).max(1), height: (h as u32).max(1) });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_cursor_moved(move |x, y| {
        push_ev!(ev, aw, CanvasEvent::CursorMove { pos: Vec2::new(x, y) });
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
        if tm.borrow().is_drawing() { return; }
        push_ev!(ev, aw, CanvasEvent::StrokeStart { pos: Vec2::new(x, y), pressure, tilt: Vec2::ZERO, is_eraser: false });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    let tm = tablet_manager.clone();
    app.on_canvas_stroke_move(move |x, y, pressure| {
        if tm.borrow().is_drawing() { return; }
        push_ev!(ev, aw, CanvasEvent::StrokeMove { pos: Vec2::new(x, y), pressure, tilt: Vec2::ZERO });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    let tm = tablet_manager.clone();
    app.on_canvas_stroke_end(move |x, y| {
        if tm.borrow().is_drawing() { return; }
        push_ev!(ev, aw, CanvasEvent::StrokeEnd { pos: Vec2::new(x, y) });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_eyedropper(move |x, y| {
        push_ev!(ev, aw, CanvasEvent::Eyedropper { pos: Vec2::new(x, y) });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_panned(move |dx, dy| {
        push_ev!(ev, aw, CanvasEvent::Pan { delta: Vec2::new(dx, dy) });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_canvas_zoomed(move |delta| {
        push_ev!(ev, aw, CanvasEvent::Zoom { delta });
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
    app.on_transparent_color_toggled(move || {
        push_ev!(ev, aw, CanvasEvent::ToggleTransparentColor);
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

    // Data-driven brush library callbacks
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
        push_ev!(ev, aw, CanvasEvent::ChangeTipKind { tip_id: tip_id.to_string() });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_grain_changed(move |grain_id| {
        push_ev!(ev, aw, CanvasEvent::ChangeGrainKind { grain_id: grain_id.to_string() });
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
        push_ev!(ev, aw, CanvasEvent::ChangeCurvePreset { preset_name: preset_name.to_string() });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_brush_airbrush_toggled(move |enabled| {
        push_ev!(ev, aw, CanvasEvent::ToggleAirbrush { enabled });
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
        push_ev!(ev, aw, CanvasEvent::ChangeColor { color });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_selected(move |idx| {
        push_ev!(ev, aw, CanvasEvent::SelectLayer { index: idx as usize });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_add_requested(move || {
        push_ev!(ev, aw, CanvasEvent::AddLayer);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_remove_requested(move |idx| {
        push_ev!(ev, aw, CanvasEvent::RemoveLayer { index: idx as usize });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_visibility_toggled(move |idx| {
        push_ev!(ev, aw, CanvasEvent::ToggleLayerVisibility { index: idx as usize });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_blend_mode_cycle(move |idx| {
        push_ev!(ev, aw, CanvasEvent::CycleLayerBlendMode { index: idx as usize });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_layer_opacity_changed(move |idx, op| {
        push_ev!(ev, aw, CanvasEvent::ChangeLayerOpacity { index: idx as usize, opacity: op });
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_project_save_requested(move || {
        push_ev!(ev, aw, CanvasEvent::SaveProject);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_project_load_requested(move || {
        push_ev!(ev, aw, CanvasEvent::LoadProject);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_export_ora_requested(move || {
        push_ev!(ev, aw, CanvasEvent::ExportOra);
    });

    let ev = canvas_events.clone();
    let aw = app.as_weak();
    app.on_export_png_requested(move || {
        push_ev!(ev, aw, CanvasEvent::ExportPng);
    });

    app.run()?;
    Ok(())
}
