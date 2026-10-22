#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use glam::{Quat, Vec2, Vec3};
use origiri_panes::edit::DividerDragBaseline;
use origiri_panes::layout::{CellKind, LayoutMetrics, PaneRect, Rect, layout_tree};
use origiri_panes::pane_tree::{PaneNode, PaneTree, SplitChild};
use origiri_viewport::{ViewportBridge, VulkanContext};
use laminis_brush::presets::BrushPreset;
use laminis_brush::{BezierCurve, DynamicSetting, SensorKind, SmoothingMode, StrokeInput, StrokePipeline};
use laminis_canvas::Canvas;
use laminis_canvas::layer::BlendMode;
use laminis_core::{Material, Mesh, Texture, Transform};
use laminis_scene::{Camera, Entity, GizmoMode, Scene};
use laminis_tablet::{StylusButton, TabletEvent, TabletManager};
use laminis_viewport::Viewport;
use slint::{ComponentHandle, ModelRc, VecModel};

slint::include_modules!();

enum CanvasEvent {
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

struct CanvasGpu {
    canvas: Canvas,
    bridge: ViewportBridge,
    pipeline: StrokePipeline,
    current_color: [f32; 4],
    current_preset: BrushPreset,
    live_sync_enabled: bool,
    start_time: Instant,
    needs_redraw: bool,
    initialized: bool,
}

/// The entities `main.rs` needs to keep addressing by hand after
/// `build_demo_scene` returns -- just the two animated ones; selection now
/// comes from real ray-picking (`Scene::pick`), not a fixed cycle list.
struct DemoNodes {
    spin_cube: Entity,
    rig: Entity,
}

struct ViewportGpu {
    viewport: Viewport,
    bridge: ViewportBridge,
    scene: Scene,
    camera: Camera,
    nodes: DemoNodes,
    spin_cube_texture: Arc<Texture>,
    start: Instant,
    outliner_entities: Vec<Entity>,
    outliner_model: Rc<VecModel<OutlinerRow>>,
}

fn sync_outliner(scene: &mut Scene, entities: &mut Vec<Entity>, model: &Rc<VecModel<OutlinerRow>>) {
    let rows = scene.outliner_rows();
    entities.clear();
    let display_rows: Vec<OutlinerRow> = rows
        .into_iter()
        .map(|(entity, name, selected)| {
            entities.push(entity);
            OutlinerRow { name: name.into(), selected }
        })
        .collect();
    model.set_vec(display_rows);
}

struct PaneState {
    tree: PaneTree,
    viewport: Rect,
    metrics: LayoutMetrics,
    maximized_leaf_id: Option<i32>,
    cells_model: Rc<VecModel<PaneCell>>,
    divider_drag: Option<DividerDragBaseline>,
}

fn build_pane_tree() -> PaneNode {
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

fn kind_str(kind: CellKind) -> &'static str {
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

fn to_cell(r: &PaneRect) -> PaneCell {
    PaneCell {
        x: r.rect.x,
        y: r.rect.y,
        width: r.rect.w,
        height: r.rect.h,
        z: r.z,
        kind: kind_str(r.kind).into(),
        id: r.id,
        child_id: r.child_id,
        index: r.index,
        extra: r.extra,
        view_type: r.view_type.clone().into(),
        title: r.title.clone().into(),
        active: r.active,
        menus: ModelRc::default(),
    }
}

fn relayout_panes(state: &Rc<RefCell<PaneState>>, canvas_rect: &Rc<RefCell<Rect>>) {
    let st = state.borrow();
    let Some(root) = st.tree.root.as_ref() else { return };
    let rects = layout_tree(root, st.viewport, &st.metrics, None, st.maximized_leaf_id);
    for r in &rects {
        if r.kind == CellKind::Content && r.view_type == "canvas" {
            *canvas_rect.borrow_mut() = r.rect;
        }
    }
    let cells: Vec<PaneCell> = rects
        .iter()
        .filter(|r| r.kind != CellKind::Leaf)
        .map(to_cell)
        .collect();
    st.cells_model.set_vec(cells);
}

fn build_demo_scene() -> Result<(Scene, DemoNodes, Arc<Texture>)> {
    let mut scene = Scene::new();
    let cube_mesh = Arc::new(Mesh::cube());

    let spin_cube = scene.spawn("spin-cube");
    scene.set_mesh(spin_cube, cube_mesh.clone());
    scene.set_transform(spin_cube, Transform::from_translation(Vec3::new(-2.5, 0.0, 0.0)));

    let mut initial_pixels = vec![240u8; 2048 * 2048 * 4];
    for chunk in initial_pixels.chunks_exact_mut(4) {
        chunk[3] = 255;
    }
    let spin_cube_texture = Arc::new(Texture {
        width: 2048,
        height: 2048,
        pixels: initial_pixels,
    });
    scene.set_material(
        spin_cube,
        Material { texture: Some(spin_cube_texture.clone()), ..Default::default() },
    );

    let rig = scene.spawn("orbit-rig");

    let orbiter_a = scene.spawn_child(rig, "orbiter-a");
    scene.set_mesh(orbiter_a, cube_mesh.clone());
    scene.set_transform(
        orbiter_a,
        Transform {
            translation: Vec3::new(2.0, 0.0, 0.0),
            scale: Vec3::splat(0.5),
            ..Default::default()
        },
    );

    let orbiter_b = scene.spawn_child(rig, "orbiter-b");
    scene.set_mesh(orbiter_b, cube_mesh);
    scene.set_transform(
        orbiter_b,
        Transform {
            translation: Vec3::new(-2.0, 0.0, 0.0),
            scale: Vec3::splat(0.5),
            ..Default::default()
        },
    );

    let pyramid_mesh = Mesh::load_gltf(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/pyramid.gltf"))?;
    let pyramid = scene.spawn("pyramid");
    scene.set_mesh(pyramid, Arc::new(pyramid_mesh));
    scene.set_transform(pyramid, Transform::from_translation(Vec3::new(-2.5, -0.5, 0.5)));

    let nodes = DemoNodes { spin_cube, rig };
    Ok((scene, nodes, spin_cube_texture))
}

const ORBIT_SENSITIVITY: f32 = 0.01;
const PAN_SENSITIVITY: f32 = 0.002;
const ZOOM_SENSITIVITY: f32 = 0.01;

fn main() -> Result<()> {
    slint::BackendSelector::new()
        .require_wgpu_30(slint::wgpu_30::WGPUConfiguration::Automatic(
            ViewportBridge::recommended_wgpu_settings(),
        ))
        .select()?;

    let app = AppWindow::new()?;
    let gpu: Rc<RefCell<Option<ViewportGpu>>> = Rc::new(RefCell::new(None));
    let canvas_gpu: Rc<RefCell<Option<CanvasGpu>>> = Rc::new(RefCell::new(None));
    let canvas_events: Rc<RefCell<Vec<CanvasEvent>>> = Rc::new(RefCell::new(Vec::new()));
    let canvas_rect: Rc<RefCell<Rect>> = Rc::new(RefCell::new(Rect {
        x: 0.0,
        y: 0.0,
        w: 960.0 * 0.6,
        h: 640.0,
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
                            if mgr.active_tool().map_or(false, |t| t.barrel1_pressed) {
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
                        if tablet_drawing && is_down {
                            let local_pos = Vec2::new(pose.position.x - rect.x, pose.position.y - rect.y);
                            ev_guard.push(CanvasEvent::StrokeMove {
                                pos: local_pos,
                                pressure: pose.pressure,
                                tilt: pose.tilt.unwrap_or(Vec2::ZERO),
                            });
                            needs_redraw = true;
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
                        if tablet_drawing {
                            tablet_drawing = false;
                            ev_guard.push(CanvasEvent::StrokeEnd { pos: Vec2::ZERO });
                            needs_redraw = true;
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

    let pane_state = Rc::new(RefCell::new(PaneState {
        tree: PaneTree::new(Some(build_pane_tree())),
        viewport: Rect { x: 0.0, y: 0.0, w: 960.0, h: 640.0 },
        metrics: LayoutMetrics { grid_unit: 20.0 },
        maximized_leaf_id: None,
        cells_model: Rc::new(VecModel::default()),
        divider_drag: None,
    }));
    app.set_pane_cells(ModelRc::from(pane_state.borrow().cells_model.clone()));
    relayout_panes(&pane_state, &canvas_rect);

    let notifier_gpu = gpu.clone();
    let notifier_canvas = canvas_gpu.clone();
    let notifier_events = canvas_events.clone();
    let notifier_app = app.as_weak();
    app.window().set_rendering_notifier(move |state, graphics_api| {
        let slint::GraphicsAPI::WGPU30 { device, queue, .. } = graphics_api else {
            return;
        };
        match state {
            slint::RenderingState::RenderingSetup => {
                let result = (|| -> Result<ViewportGpu> {
                    let ctx = unsafe { VulkanContext::from_wgpu(device, queue) }?;
                    let viewport = unsafe { Viewport::new(&ctx) }?;
                    let mut bridge = ViewportBridge::new(960, 640);
                    bridge.ensure_texture(device)?;
                    let (mut scene, nodes, spin_cube_texture) = build_demo_scene()?;
                    let outliner_model = Rc::new(VecModel::default());
                    let mut outliner_entities = Vec::new();
                    sync_outliner(&mut scene, &mut outliner_entities, &outliner_model);
                    Ok(ViewportGpu {
                        viewport,
                        bridge,
                        scene,
                        camera: Camera::default(),
                        nodes,
                        spin_cube_texture,
                        start: Instant::now(),
                        outliner_entities,
                        outliner_model,
                    })
                })();
                match result {
                    Ok(created) => {
                        if let Some(app) = notifier_app.upgrade() {
                            if let Ok(image) = created.bridge.to_slint_image() {
                                app.set_viewport_image(image);
                            }
                            app.set_outliner_rows(ModelRc::from(created.outliner_model.clone()));
                        }
                        *notifier_gpu.borrow_mut() = Some(created);
                    }
                    Err(err) => eprintln!("laminis: viewport setup failed: {err:#}"),
                }

                // Initialize 2D Canvas engine
                let canvas_result = (|| -> Result<CanvasGpu> {
                    let mut bridge = ViewportBridge::new(960, 640);
                    bridge.ensure_texture(device)?;
                    let canvas = Canvas::new(device, 2048, 2048, wgpu::TextureFormat::Rgba8Unorm);
                    let preset = BrushPreset::HardRound;
                    let settings = preset.create_settings([0.12, 0.12, 0.15, 1.0], 16.0);
                    let pipeline = StrokePipeline::new(settings);
                    Ok(CanvasGpu {
                        canvas,
                        bridge,
                        pipeline,
                        current_color: [0.12, 0.12, 0.15, 1.0],
                        current_preset: preset,
                        live_sync_enabled: true,
                        start_time: Instant::now(),
                        needs_redraw: true,
                        initialized: false,
                    })
                })();
                match canvas_result {
                    Ok(created) => {
                        if let Some(app) = notifier_app.upgrade() {
                            if let Ok(image) = created.bridge.to_slint_image() {
                                app.set_canvas_image(image);
                            }
                            let rows: Vec<LayerRow> = created.canvas.layers.iter().enumerate().map(|(i, l)| LayerRow {
                                id: l.id as i32,
                                name: l.name.clone().into(),
                                visible: l.visible,
                                opacity: l.opacity,
                                blend_mode: l.blend_mode.name().into(),
                                active: i == created.canvas.active_layer_idx,
                            }).collect();
                            app.set_layer_rows(ModelRc::new(VecModel::from(rows)));
                            app.set_active_layer_index(0);
                        }
                        *notifier_canvas.borrow_mut() = Some(created);
                    }
                    Err(err) => eprintln!("laminis: canvas setup failed: {err:#}"),
                }
            }
            slint::RenderingState::BeforeRendering => {
                // 1. Render 3D Viewport
                {
                    let mut guard = notifier_gpu.borrow_mut();
                    if let Some(g) = guard.as_mut() {
                        let angle = g.start.elapsed().as_secs_f32();
                        if let Some(mut transform) = g.scene.transform(g.nodes.spin_cube) {
                            transform.rotation = Quat::from_rotation_y(angle) * Quat::from_rotation_x(angle * 0.6);
                            g.scene.set_transform(g.nodes.spin_cube, transform);
                        }
                        if let Some(mut transform) = g.scene.transform(g.nodes.rig) {
                            transform.rotation = Quat::from_rotation_y(angle * 0.8);
                            g.scene.set_transform(g.nodes.rig, transform);
                        }
                        g.scene.update();

                        let frame = (|| -> Result<bool> {
                            let (width, height) = (g.bridge.width(), g.bridge.height());
                            let (texture, recreated) = g.bridge.ensure_texture(device)?;
                            unsafe {
                                g.viewport.render_to_texture(
                                    device, queue, texture, width, height, &mut g.scene, &g.camera,
                                )
                            }?;
                            Ok(recreated)
                        })();
                        match frame {
                            Ok(true) => {
                                if let (Some(app), Ok(image)) =
                                    (notifier_app.upgrade(), g.bridge.to_slint_image())
                                {
                                    app.set_viewport_image(image);
                                }
                            }
                            Ok(false) => {}
                            Err(err) => eprintln!("laminis: frame render failed: {err:#}"),
                        }
                    }
                }

                // 2. Process 2D Canvas events & composite frame
                {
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
                                    cg.needs_redraw = true;
                                }
                                CanvasEvent::StrokeStart { pos, pressure, tilt, is_eraser } => {
                                    let mut settings = cg.pipeline.settings().clone();
                                    if is_eraser || cg.current_preset == BrushPreset::Eraser {
                                        settings.color = [1.0, 1.0, 1.0, 1.0];
                                    } else {
                                        settings.color = cg.current_color;
                                    }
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
                                    cg.needs_redraw = true;
                                }
                                CanvasEvent::Undo => {
                                    cg.canvas.undo(device, &mut encoder);
                                    cg.needs_redraw = true;
                                    did_paint = true;
                                }
                                CanvasEvent::Redo => {
                                    cg.canvas.redo(device, &mut encoder);
                                    cg.needs_redraw = true;
                                    did_paint = true;
                                }
                                CanvasEvent::ChangeSize { radius } => {
                                    let mut s = cg.pipeline.settings().clone();
                                    s.radius = radius;
                                    cg.pipeline.set_settings(s);
                                }
                                CanvasEvent::ChangeHardness { hardness } => {
                                    let mut s = cg.pipeline.settings().clone();
                                    s.hardness = hardness;
                                    cg.pipeline.set_settings(s);
                                }
                                CanvasEvent::ChangeSpacing { spacing } => {
                                    let mut s = cg.pipeline.settings().clone();
                                    s.spacing_ratio = spacing;
                                    cg.pipeline.set_settings(s);
                                }
                                CanvasEvent::ChangeAspectRatio { aspect_ratio } => {
                                    let mut s = cg.pipeline.settings().clone();
                                    s.aspect_ratio = aspect_ratio;
                                    cg.pipeline.set_settings(s);
                                }
                                CanvasEvent::ToggleIsotropic { is_isotropic } => {
                                    let mut s = cg.pipeline.settings().clone();
                                    s.is_isotropic = is_isotropic;
                                    cg.pipeline.set_settings(s);
                                }
                                CanvasEvent::ChangeSmudgeRate { smudge_rate } => {
                                    let mut s = cg.pipeline.settings().clone();
                                    s.smudge_rate = smudge_rate;
                                    cg.pipeline.set_settings(s);
                                }
                                CanvasEvent::ChangeColorRate { color_rate } => {
                                    let mut s = cg.pipeline.settings().clone();
                                    s.color_rate = color_rate;
                                    cg.pipeline.set_settings(s);
                                }
                                CanvasEvent::ChangeWetEdge { wet_edge } => {
                                    let mut s = cg.pipeline.settings().clone();
                                    s.wet_edge = wet_edge;
                                    cg.pipeline.set_settings(s);
                                }
                                CanvasEvent::ChangeGrainDepth { grain_depth } => {
                                    let mut s = cg.pipeline.settings().clone();
                                    s.grain_depth = grain_depth;
                                    cg.pipeline.set_settings(s);
                                }
                                CanvasEvent::ChangeCurvePreset { preset_name } => {
                                    let mut s = cg.pipeline.settings().clone();
                                    let curve = match preset_name.as_str() {
                                        "Ease In" => BezierCurve::ease_in(),
                                        "Ease Out" => BezierCurve::ease_out(),
                                        "S-Curve" => BezierCurve::smooth_s(),
                                        "Inverted" => BezierCurve::inverted(),
                                        _ => BezierCurve::linear(),
                                    };
                                    s.size_dynamic = Some(DynamicSetting::single(SensorKind::Pressure, curve, 0.1));
                                    cg.pipeline.set_settings(s);
                                }
                                CanvasEvent::ToggleAirbrush { enabled } => {
                                    let mut s = cg.pipeline.settings().clone();
                                    s.airbrush_rate = if enabled { Some(50.0) } else { None };
                                    cg.pipeline.set_settings(s);
                                }
                                CanvasEvent::ChangeSmoother { mode } => {
                                    let mut s = cg.pipeline.settings().clone();
                                    s.smoothing = mode;
                                    cg.pipeline.set_settings(s);
                                }
                                CanvasEvent::ChangePreset { preset } => {
                                    cg.current_preset = preset;
                                    let current_size = cg.pipeline.settings().radius;
                                    let s = preset.create_settings(cg.current_color, current_size);
                                    cg.pipeline.set_settings(s.clone());

                                    let app_weak = notifier_app.clone();
                                    let _ = slint::invoke_from_event_loop(move || {
                                        if let Some(app) = app_weak.upgrade() {
                                            app.set_brush_preset_name(preset.name().into());
                                            app.set_brush_hardness(s.hardness);
                                            app.set_brush_spacing(s.spacing_ratio);
                                            app.set_brush_aspect_ratio(s.aspect_ratio);
                                            app.set_brush_is_isotropic(s.is_isotropic);
                                            app.set_brush_smudge_rate(s.smudge_rate);
                                            app.set_brush_color_rate(s.color_rate);
                                            app.set_brush_wet_edge(s.wet_edge);
                                            app.set_brush_grain_depth(s.grain_depth);
                                            app.set_brush_airbrush_enabled(s.airbrush_rate.is_some());
                                        }
                                    });
                                }
                                CanvasEvent::ChangeColor { color } => {
                                    cg.current_color = color;
                                    let mut s = cg.pipeline.settings().clone();
                                    s.color = color;
                                    cg.pipeline.set_settings(s);
                                }
                                CanvasEvent::Eyedropper { pos } => {
                                    let canvas_pos = cg.canvas.transform.screen_to_canvas(pos);
                                    let color = cg.canvas.sample_color_at(device, queue, canvas_pos);
                                    cg.current_color = color;
                                    let mut s = cg.pipeline.settings().clone();
                                    s.color = color;
                                    cg.pipeline.set_settings(s);

                                    let app_weak = notifier_app.clone();
                                    let slint_col = slint::Color::from_argb_f32(color[3], color[0], color[1], color[2]);
                                    let _ = slint::invoke_from_event_loop(move || {
                                        if let Some(app) = app_weak.upgrade() {
                                            app.set_current_color(slint_col);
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
                                    if let Some(l) = cg.canvas.layers.get_mut(index) {
                                        l.visible = !l.visible;
                                        cg.needs_redraw = true;
                                        did_paint = true;
                                        layers_changed = true;
                                    }
                                }
                                CanvasEvent::CycleLayerBlendMode { index } => {
                                    if let Some(l) = cg.canvas.layers.get_mut(index) {
                                        let next = match l.blend_mode {
                                            BlendMode::Normal => BlendMode::Multiply,
                                            BlendMode::Multiply => BlendMode::Screen,
                                            BlendMode::Screen => BlendMode::Add,
                                            BlendMode::Add => BlendMode::Overlay,
                                            BlendMode::Overlay => BlendMode::Normal,
                                        };
                                        l.blend_mode = next;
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
                                CanvasEvent::ToggleLiveSync { enabled } => {
                                    cg.live_sync_enabled = enabled;
                                    if enabled {
                                        did_paint = true;
                                        cg.needs_redraw = true;
                                    }
                                }
                                CanvasEvent::SaveProject => {
                                    let _ = std::fs::create_dir_all("exports");
                                    let mut status = "Save failed".to_string();
                                    if let Ok(mut vp_guard) = notifier_gpu.try_borrow_mut() {
                                        if let Some(vp) = vp_guard.as_mut() {
                                            let canvas_doc = laminis_project::canvas_to_ora_document(&cg.canvas, device, queue);
                                            let preview = cg.canvas.export_preview_pixels(device, queue);
                                            let project = laminis_project::LaminisProject::build(
                                                &vp.camera,
                                                &mut vp.scene,
                                                canvas_doc,
                                                cg.canvas.active_layer_idx,
                                                Some(preview),
                                            );
                                            if let Ok(()) = laminis_project::save_project_to_file("exports/project.laminis", &project) {
                                                status = "Saved: exports/project.laminis".into();
                                            }
                                        }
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
                                        if let Ok(mut vp_guard) = notifier_gpu.try_borrow_mut() {
                                            if let Some(vp) = vp_guard.as_mut() {
                                                let (cam, _) = project.restore_scene(&mut vp.scene);
                                                vp.camera = cam;
                                                sync_outliner(&mut vp.scene, &mut vp.outliner_entities, &vp.outliner_model);
                                            }
                                        }
                                        laminis_project::load_ora_into_canvas(&mut cg.canvas, &project.canvas_doc, device, queue);
                                        cg.canvas.active_layer_idx = project.manifest.canvas.active_layer_idx.min(cg.canvas.layers.len() - 1);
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
                                    let doc = laminis_project::canvas_to_ora_document(&cg.canvas, device, queue);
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
                                CanvasEvent::ExportGlb => {
                                    let _ = std::fs::create_dir_all("exports");
                                    let mut status = "Export GLB failed".to_string();
                                    let pixels = cg.canvas.export_preview_pixels(device, queue);
                                    let cube_mesh = laminis_core::Mesh::cube();
                                    let opts = laminis_project::GltfExportOptions {
                                        mesh_name: "PaintedCube".into(),
                                        material_name: "PaintedMaterial".into(),
                                        metallic_factor: 0.1,
                                        roughness_factor: 0.8,
                                    };
                                    if let Ok(()) = laminis_project::export_mesh_to_glb_file(
                                        "exports/model.glb",
                                        &cube_mesh,
                                        Some((&pixels, cg.canvas.width, cg.canvas.height)),
                                        &opts,
                                    ) {
                                        status = "Exported: exports/model.glb".into();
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
                            let rows: Vec<LayerRow> = cg.canvas.layers.iter().enumerate().map(|(i, l)| LayerRow {
                                id: l.id as i32,
                                name: l.name.clone().into(),
                                visible: l.visible,
                                opacity: l.opacity,
                                blend_mode: l.blend_mode.name().into(),
                                active: i == cg.canvas.active_layer_idx,
                            }).collect();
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
                                let (tex, recreated) = cg.bridge.ensure_texture(device)?;
                                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                                cg.canvas.composite(device, queue, &mut encoder, &view);
                                queue.submit([encoder.finish()]);

                                if recreated || did_paint {
                                    if let (Some(app), Ok(image)) = (notifier_app.upgrade(), cg.bridge.to_slint_image()) {
                                        app.set_canvas_image(image);
                                    }
                                }

                                if did_paint && cg.live_sync_enabled {
                                    let preview_pixels = cg.canvas.export_preview_pixels(device, queue);
                                    let mut vguard = notifier_gpu.borrow_mut();
                                    if let Some(vg) = vguard.as_mut() {
                                        unsafe {
                                            let _ = vg.viewport.update_material_texture(
                                                &vg.spin_cube_texture,
                                                &preview_pixels,
                                                cg.canvas.width,
                                                cg.canvas.height,
                                            );
                                        }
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

                if let Some(app) = notifier_app.upgrade() {
                    app.window().request_redraw();
                }
            }
            _ => {}
        }
    })?;

    let resize_gpu = gpu.clone();
    app.on_viewport_resized(move |width, height| {
        if let Some(g) = resize_gpu.borrow_mut().as_mut() {
            g.bridge.resize(width as u32, height as u32);
        }
    });

    let orbit_gpu = gpu.clone();
    app.on_viewport_orbited(move |dx, dy| {
        if let Some(g) = orbit_gpu.borrow_mut().as_mut() {
            g.camera.orbit(-(dx as f32) * ORBIT_SENSITIVITY, dy as f32 * ORBIT_SENSITIVITY);
        }
    });

    let pan_gpu = gpu.clone();
    app.on_viewport_panned(move |dx, dy| {
        if let Some(g) = pan_gpu.borrow_mut().as_mut() {
            let scale = PAN_SENSITIVITY * g.camera.distance;
            g.camera.pan(-(dx as f32) * scale, dy as f32 * scale);
        }
    });

    let zoom_gpu = gpu.clone();
    app.on_viewport_zoomed(move |dy| {
        if let Some(g) = zoom_gpu.borrow_mut().as_mut() {
            g.camera.zoom(-(dy as f32) * ZOOM_SENSITIVITY);
        }
    });

    let relayout_state = pane_state.clone();
    let relayout_canvas_rect = canvas_rect.clone();
    app.on_relayout(move |w, h| {
        relayout_state.borrow_mut().viewport = Rect { x: 0.0, y: 0.0, w, h };
        relayout_panes(&relayout_state, &relayout_canvas_rect);
    });

    let resize_start_state = pane_state.clone();
    app.on_resize_divider_start(move |split_id, index| {
        let mut st = resize_start_state.borrow_mut();
        st.divider_drag = st.tree.divider_baseline(split_id, index as usize);
    });

    let resize_state = pane_state.clone();
    let resize_canvas_rect = canvas_rect.clone();
    app.on_resize_divider(move |_split_id, _index, extra, total_delta_px| {
        let mut st = resize_state.borrow_mut();
        if let Some(baseline) = st.divider_drag {
            st.tree.resize_pair(baseline, extra, total_delta_px);
        }
        drop(st);
        relayout_panes(&resize_state, &resize_canvas_rect);
    });

    let resize_end_state = pane_state.clone();
    app.on_resize_divider_end(move || {
        resize_end_state.borrow_mut().divider_drag = None;
    });

    let click_gpu = gpu.clone();
    app.on_viewport_clicked(move |x, y| {
        if let Some(g) = click_gpu.borrow_mut().as_mut() {
            let (width, height) = (g.bridge.width(), g.bridge.height());
            if width == 0 || height == 0 {
                return;
            }
            let ndc_x = (x as f32 / width as f32) * 2.0 - 1.0;
            let ndc_y = 1.0 - 2.0 * (y as f32 / height as f32);
            let aspect = width as f32 / height as f32;
            let hit = g.scene.pick(&g.camera, ndc_x, ndc_y, aspect);
            g.scene.select(hit);
            sync_outliner(&mut g.scene, &mut g.outliner_entities, &g.outliner_model);
        }
    });

    let gizmo_press_gpu = gpu.clone();
    app.on_viewport_pressed(move |x, y| {
        let mut gpu = gizmo_press_gpu.borrow_mut();
        let Some(g) = gpu.as_mut() else { return false };
        let (width, height) = (g.bridge.width(), g.bridge.height());
        if width == 0 || height == 0 {
            return false;
        }
        let ndc_x = (x as f32 / width as f32) * 2.0 - 1.0;
        let ndc_y = 1.0 - 2.0 * (y as f32 / height as f32);
        let aspect = width as f32 / height as f32;
        g.scene.try_begin_gizmo_drag(&g.camera, ndc_x, ndc_y, aspect)
    });

    let gizmo_drag_gpu = gpu.clone();
    app.on_viewport_dragged(move |x, y| {
        if let Some(g) = gizmo_drag_gpu.borrow_mut().as_mut() {
            let (width, height) = (g.bridge.width(), g.bridge.height());
            if width == 0 || height == 0 {
                return;
            }
            let ndc_x = (x as f32 / width as f32) * 2.0 - 1.0;
            let ndc_y = 1.0 - 2.0 * (y as f32 / height as f32);
            let aspect = width as f32 / height as f32;
            g.scene.update_gizmo_drag(&g.camera, ndc_x, ndc_y, aspect);
        }
    });

    let gizmo_release_gpu = gpu.clone();
    app.on_viewport_released(move || {
        if let Some(g) = gizmo_release_gpu.borrow_mut().as_mut() {
            g.scene.end_gizmo_drag();
        }
    });

    let gizmo_mode_gpu = gpu.clone();
    app.on_gizmo_mode_requested(move |mode| {
        let mut gpu = gizmo_mode_gpu.borrow_mut();
        let Some(g) = gpu.as_mut() else { return };
        let mode = match mode.as_str() {
            "translate" => GizmoMode::Translate,
            "rotate" => GizmoMode::Rotate,
            "scale" => GizmoMode::Scale,
            _ => return,
        };
        g.scene.set_gizmo_mode(mode);
    });

    let outliner_gpu = gpu.clone();
    app.on_outliner_row_clicked(move |index| {
        if let Some(g) = outliner_gpu.borrow_mut().as_mut() {
            if let Some(&entity) = g.outliner_entities.get(index as usize) {
                g.scene.select(Some(entity));
                sync_outliner(&mut g.scene, &mut g.outliner_entities, &g.outliner_model);
            }
        }
    });

    // 2D Canvas event listeners
    let ev_resize = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_canvas_resized(move |w, h| {
        ev_resize.borrow_mut().push(CanvasEvent::Resize {
            width: (w as u32).max(1),
            height: (h as u32).max(1),
        });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_start = canvas_events.clone();
    let app_weak = app.as_weak();
    let tablet_start = tablet_manager.clone();
    app.on_canvas_stroke_start(move |x, y, pressure| {
        if tablet_start.borrow().is_drawing() {
            return;
        }
        ev_start.borrow_mut().push(CanvasEvent::StrokeStart {
            pos: Vec2::new(x, y),
            pressure,
            tilt: Vec2::ZERO,
            is_eraser: false,
        });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_move = canvas_events.clone();
    let app_weak = app.as_weak();
    let tablet_move = tablet_manager.clone();
    app.on_canvas_stroke_move(move |x, y, pressure| {
        if tablet_move.borrow().is_drawing() {
            return;
        }
        ev_move.borrow_mut().push(CanvasEvent::StrokeMove {
            pos: Vec2::new(x, y),
            pressure,
            tilt: Vec2::ZERO,
        });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_end = canvas_events.clone();
    let app_weak = app.as_weak();
    let tablet_end = tablet_manager.clone();
    app.on_canvas_stroke_end(move |x, y| {
        if tablet_end.borrow().is_drawing() {
            return;
        }
        ev_end.borrow_mut().push(CanvasEvent::StrokeEnd {
            pos: Vec2::new(x, y),
        });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_eyedropper = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_canvas_eyedropper(move |x, y| {
        ev_eyedropper.borrow_mut().push(CanvasEvent::Eyedropper {
            pos: Vec2::new(x, y),
        });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_pan = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_canvas_panned(move |dx, dy| {
        ev_pan.borrow_mut().push(CanvasEvent::Pan {
            delta: Vec2::new(dx, dy),
        });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_zoom = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_canvas_zoomed(move |delta| {
        ev_zoom.borrow_mut().push(CanvasEvent::Zoom { delta });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_undo = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_canvas_undo(move || {
        ev_undo.borrow_mut().push(CanvasEvent::Undo);
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_redo = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_canvas_redo(move || {
        ev_redo.borrow_mut().push(CanvasEvent::Redo);
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_size = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_brush_size_changed(move |size| {
        ev_size.borrow_mut().push(CanvasEvent::ChangeSize {
            radius: (size as f32) * 0.5,
        });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_smoother = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_brush_smoother_changed(move |name| {
        let mode = match name.as_str() {
            "None" => SmoothingMode::None,
            "Weighted" => SmoothingMode::Weighted { factor: 0.35 },
            _ => SmoothingMode::Stabilizer {
                delay_radius: 18.0,
                smoothness: 0.8,
            },
        };
        ev_smoother.borrow_mut().push(CanvasEvent::ChangeSmoother { mode });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_preset = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_preset_selected(move |name| {
        let preset = match name.as_str() {
            "Soft Airbrush" => BrushPreset::SoftAirbrush,
            "Chalk / Pencil" | "Pencil" => BrushPreset::Pencil,
            "Calligraphy Chisel" | "Calligraphy" => BrushPreset::Calligraphy,
            "Watercolor Wet" | "Watercolor" => BrushPreset::Watercolor,
            "Oil Paint Smudge" | "OilSmudge" => BrushPreset::OilSmudge,
            "Eraser" => BrushPreset::Eraser,
            _ => BrushPreset::HardRound,
        };
        ev_preset.borrow_mut().push(CanvasEvent::ChangePreset { preset });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_brush_hardness_changed(move |hardness| {
        ev.borrow_mut().push(CanvasEvent::ChangeHardness { hardness });
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_brush_spacing_changed(move |spacing| {
        ev.borrow_mut().push(CanvasEvent::ChangeSpacing { spacing });
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_brush_aspect_ratio_changed(move |aspect_ratio| {
        ev.borrow_mut().push(CanvasEvent::ChangeAspectRatio { aspect_ratio });
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_brush_isotropic_toggled(move |is_isotropic| {
        ev.borrow_mut().push(CanvasEvent::ToggleIsotropic { is_isotropic });
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_brush_smudge_rate_changed(move |smudge_rate| {
        ev.borrow_mut().push(CanvasEvent::ChangeSmudgeRate { smudge_rate });
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_brush_color_rate_changed(move |color_rate| {
        ev.borrow_mut().push(CanvasEvent::ChangeColorRate { color_rate });
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_brush_wet_edge_changed(move |wet_edge| {
        ev.borrow_mut().push(CanvasEvent::ChangeWetEdge { wet_edge });
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_brush_grain_depth_changed(move |grain_depth| {
        ev.borrow_mut().push(CanvasEvent::ChangeGrainDepth { grain_depth });
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_brush_curve_preset_changed(move |preset_name| {
        ev.borrow_mut().push(CanvasEvent::ChangeCurvePreset { preset_name: preset_name.to_string() });
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_brush_airbrush_toggled(move |enabled| {
        ev.borrow_mut().push(CanvasEvent::ToggleAirbrush { enabled });
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev_color = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_color_selected(move |col| {
        let r = col.red() as f32 / 255.0;
        let g = col.green() as f32 / 255.0;
        let b = col.blue() as f32 / 255.0;
        let a = col.alpha() as f32 / 255.0;
        ev_color.borrow_mut().push(CanvasEvent::ChangeColor { color: [r, g, b, a] });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_sync = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_live_sync_toggled(move |enabled| {
        ev_sync.borrow_mut().push(CanvasEvent::ToggleLiveSync { enabled });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_layer_sel = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_layer_selected(move |idx| {
        ev_layer_sel.borrow_mut().push(CanvasEvent::SelectLayer { index: idx as usize });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_layer_add = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_layer_add_requested(move || {
        ev_layer_add.borrow_mut().push(CanvasEvent::AddLayer);
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_layer_rem = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_layer_remove_requested(move |idx| {
        ev_layer_rem.borrow_mut().push(CanvasEvent::RemoveLayer { index: idx as usize });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_layer_vis = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_layer_visibility_toggled(move |idx| {
        ev_layer_vis.borrow_mut().push(CanvasEvent::ToggleLayerVisibility { index: idx as usize });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_layer_blend = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_layer_blend_mode_cycle(move |idx| {
        ev_layer_blend.borrow_mut().push(CanvasEvent::CycleLayerBlendMode { index: idx as usize });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let ev_layer_op = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_layer_opacity_changed(move |idx, op| {
        ev_layer_op.borrow_mut().push(CanvasEvent::ChangeLayerOpacity { index: idx as usize, opacity: op });
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    // Project persistence & export callbacks
    let ev_save = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_project_save_requested(move || {
        ev_save.borrow_mut().push(CanvasEvent::SaveProject);
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev_load = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_project_load_requested(move || {
        ev_load.borrow_mut().push(CanvasEvent::LoadProject);
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev_ora = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_export_ora_requested(move || {
        ev_ora.borrow_mut().push(CanvasEvent::ExportOra);
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev_glb = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_export_glb_requested(move || {
        ev_glb.borrow_mut().push(CanvasEvent::ExportGlb);
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    let ev_png = canvas_events.clone();
    let app_weak = app.as_weak();
    app.on_export_png_requested(move || {
        ev_png.borrow_mut().push(CanvasEvent::ExportPng);
        if let Some(app) = app_weak.upgrade() { app.window().request_redraw(); }
    });

    app.run()?;
    Ok(())
}
