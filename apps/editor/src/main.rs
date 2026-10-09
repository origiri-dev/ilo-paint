use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use glam::{Quat, Vec3};
use origami_panes::edit::DividerDragBaseline;
use origami_panes::layout::{CellKind, LayoutMetrics, PaneRect, Rect, layout_tree};
use origami_panes::pane_tree::{PaneNode, PaneTree, SplitChild};
use origami_viewport::{ViewportBridge, VulkanContext};
use rafgra_core::{Material, Mesh, Texture, Transform};
use rafgra_scene::{Camera, Entity, GizmoMode, Scene};
use rafgra_viewport::Viewport;
use slint::{ComponentHandle, ModelRc, VecModel};

slint::include_modules!();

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
    start: Instant,
    /// Parallel to `outliner_model`'s rows -- row `i`'s entity, so a click
    /// on row `i` in the Slint list can look up what to select.
    outliner_entities: Vec<Entity>,
    outliner_model: Rc<VecModel<OutlinerRow>>,
}

/// Rebuilds the outliner's rows (and the `outliner_entities` lookup beside
/// them) from the scene's current state. Called right after whatever
/// changed the selection (a viewport pick, an outliner click) -- *not*
/// from inside `set_rendering_notifier`'s `BeforeRendering` callback, even
/// though that would be simpler: mutating a Slint model from inside the
/// renderer's own per-frame callback re-enters Skia's internals and
/// panics ("RefCell already mutably borrowed"), confirmed by hitting that
/// panic when this was first wired in there.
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

/// Docking-pane layout state (`origami-panes`), independent of the 3D/GPU
/// state above -- panes don't need device access, just the window size and
/// divider-drag input.
struct PaneState {
    tree: PaneTree,
    viewport: Rect,
    metrics: LayoutMetrics,
    maximized_leaf_id: Option<i32>,
    cells_model: Rc<VecModel<PaneCell>>,
    divider_drag: Option<DividerDragBaseline>,
}

/// A two-pane split: the 3D viewport (75%) and a sidebar placeholder
/// (25%) -- no tabs/drawers yet, so most of `PaneHost`'s callbacks never
/// fire and are left unconnected (a no-op, not an error).
fn build_pane_tree() -> PaneNode {
    PaneNode::Split {
        id: Some(1),
        orientation: "horizontal".into(),
        children: vec![
            SplitChild {
                size: 0.75,
                node: PaneNode::Pane {
                    id: 2,
                    title: "Viewport".into(),
                    view_type: "viewport".into(),
                    props: serde_json::json!({}),
                },
            },
            SplitChild {
                size: 0.25,
                node: PaneNode::Pane {
                    id: 3,
                    title: "Outliner".into(),
                    view_type: "sidebar".into(),
                    props: serde_json::json!({}),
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
        CellKind::Leaf => "leaf", // filtered out in relayout_panes -- never rendered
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

/// Recomputes pane rects from the current tree/viewport size and pushes
/// them into `cells_model` -- wholesale repopulation, not a diff (`orie`
/// diffs to avoid flicker; dragging a divider is rare next to the
/// continuous 3D animation loop already running, so this is simpler and
/// the flicker cost is likely not even visible. Revisit if it is.)
fn relayout_panes(state: &Rc<RefCell<PaneState>>) {
    let st = state.borrow();
    let Some(root) = st.tree.root.as_ref() else { return };
    let rects = layout_tree(root, st.viewport, &st.metrics, None, st.maximized_leaf_id);
    let cells: Vec<PaneCell> = rects
        .iter()
        .filter(|r| r.kind != CellKind::Leaf)
        .map(to_cell)
        .collect();
    st.cells_model.set_vec(cells);
}

/// One independent spinning cube (a root with no parent) plus an empty
/// "rig" root that itself spins, carrying two smaller cube children along
/// with it -- demonstrating both multiple independent objects and real
/// parent/child world-matrix propagation (the children visibly orbit the
/// rig as it rotates, not just spin in place) -- plus one static node
/// loaded from a glTF file, proving mesh file loading works.
fn build_demo_scene() -> Result<(Scene, DemoNodes)> {
    let mut scene = Scene::new();
    let cube_mesh = Arc::new(Mesh::cube());

    let spin_cube = scene.spawn("spin-cube");
    scene.set_mesh(spin_cube, cube_mesh.clone());
    scene.set_transform(spin_cube, Transform::from_translation(Vec3::new(-2.5, 0.0, 0.0)));
    // Overwrites the default Material `set_mesh` just inserted -- must
    // come after it. Loaded from an actual image file (not a procedural
    // pattern) as proof Texture::from_file works end-to-end.
    let spin_cube_texture =
        Texture::from_file(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/texture.png"))?;
    scene.set_material(
        spin_cube,
        Material { texture: Some(Arc::new(spin_cube_texture)), ..Default::default() },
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

    // Deliberately overlaps spin_cube's volume (same X, overlapping Y/Z) so
    // correct near/far occlusion between the two is something to actually
    // see, not just trust -- see the depth-buffer task's plan notes.
    let pyramid_mesh = Mesh::load_gltf(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/pyramid.gltf"))?;
    let pyramid = scene.spawn("pyramid");
    scene.set_mesh(pyramid, Arc::new(pyramid_mesh));
    scene.set_transform(pyramid, Transform::from_translation(Vec3::new(-2.5, -0.5, 0.5)));

    // orbiter_a/orbiter_b/pyramid don't need to be addressed by name again
    // after this -- they're reachable through the scene itself (outliner,
    // picking) now, not a fixed list `main.rs` has to keep in sync.
    let nodes = DemoNodes { spin_cube, rig };
    Ok((scene, nodes))
}

// Mouse-pixel-to-world sensitivity -- app-layer policy, not rafgra-core's concern.
const ORBIT_SENSITIVITY: f32 = 0.01; // radians per pixel
const PAN_SENSITIVITY: f32 = 0.002; // world units per pixel per unit of camera distance
const ZOOM_SENSITIVITY: f32 = 0.01; // world units per scroll unit

fn main() -> Result<()> {
    slint::BackendSelector::new()
        .require_wgpu_30(slint::wgpu_30::WGPUConfiguration::Automatic(
            ViewportBridge::recommended_wgpu_settings(),
        ))
        .select()?;

    let app = AppWindow::new()?;
    let gpu: Rc<RefCell<Option<ViewportGpu>>> = Rc::new(RefCell::new(None));

    let pane_state = Rc::new(RefCell::new(PaneState {
        tree: PaneTree::new(Some(build_pane_tree())),
        viewport: Rect { x: 0.0, y: 0.0, w: 960.0, h: 640.0 },
        metrics: LayoutMetrics { grid_unit: 20.0 },
        maximized_leaf_id: None,
        cells_model: Rc::new(VecModel::default()),
        divider_drag: None,
    }));
    app.set_pane_cells(ModelRc::from(pane_state.borrow().cells_model.clone()));
    relayout_panes(&pane_state);

    let notifier_gpu = gpu.clone();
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
                    let (mut scene, nodes) = build_demo_scene()?;
                    let outliner_model = Rc::new(VecModel::default());
                    let mut outliner_entities = Vec::new();
                    sync_outliner(&mut scene, &mut outliner_entities, &outliner_model);
                    Ok(ViewportGpu {
                        viewport,
                        bridge,
                        scene,
                        camera: Camera::default(),
                        nodes,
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
                    Err(err) => eprintln!("rafgra: viewport setup failed: {err:#}"),
                }
            }
            slint::RenderingState::BeforeRendering => {
                let mut guard = notifier_gpu.borrow_mut();
                let Some(g) = guard.as_mut() else { return };

                // Only the rotation is animated -- read the current
                // Transform first and amend just that field, rather than
                // overwriting the whole thing, so a gizmo-dragged
                // translation isn't stomped back every frame.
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
                    Err(err) => eprintln!("rafgra: frame render failed: {err:#}"),
                }
                drop(guard);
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
    app.on_relayout(move |w, h| {
        relayout_state.borrow_mut().viewport = Rect { x: 0.0, y: 0.0, w, h };
        relayout_panes(&relayout_state);
    });

    let resize_start_state = pane_state.clone();
    app.on_resize_divider_start(move |split_id, index| {
        let mut st = resize_start_state.borrow_mut();
        st.divider_drag = st.tree.divider_baseline(split_id, index as usize);
    });

    let resize_state = pane_state.clone();
    app.on_resize_divider(move |_split_id, _index, extra, total_delta_px| {
        let mut st = resize_state.borrow_mut();
        if let Some(baseline) = st.divider_drag {
            st.tree.resize_pair(baseline, extra, total_delta_px);
        }
        drop(st);
        relayout_panes(&resize_state);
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
            // Negated (not just the usual pixel->NDC mapping): there's a
            // vertical flip somewhere between the Vulkan-rendered texture
            // and its on-screen display (confirmed empirically -- without
            // this, picking is vertically mirrored relative to the cursor;
            // the demo pyramid's apex also renders pointing down instead
            // of up, a separate, independent symptom of the same
            // underlying flip -- see the plan notes for why that one isn't
            // fixed here). Root cause not pinned down; likely the same
            // thing the camera-controls task's orbit/pan sign flips were
            // also silently compensating for.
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
        let ndc_y = 1.0 - 2.0 * (y as f32 / height as f32); // see on_viewport_clicked's note on this flip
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

    app.run()?;
    Ok(())
}
