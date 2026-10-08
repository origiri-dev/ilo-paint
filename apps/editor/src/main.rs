use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use glam::{Quat, Vec3};
use origami_viewport::{ViewportBridge, VulkanContext};
use rafgra_core::{Camera, Entity, Mesh, Scene, Transform};
use rafgra_viewport::Viewport;
use slint::ComponentHandle;

slint::include_modules!();

/// The entities `main.rs` needs to keep addressing by hand after
/// `build_demo_scene` returns: the two animated ones, and every entity a
/// click can cycle selection through.
struct DemoNodes {
    spin_cube: Entity,
    rig: Entity,
    selectable: Vec<Entity>,
}

struct ViewportGpu {
    viewport: Viewport,
    bridge: ViewportBridge,
    scene: Scene,
    camera: Camera,
    nodes: DemoNodes,
    start: Instant,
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

    let nodes = DemoNodes {
        spin_cube,
        rig,
        selectable: vec![spin_cube, orbiter_a, orbiter_b, pyramid],
    };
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
                    let (scene, nodes) = build_demo_scene()?;
                    Ok(ViewportGpu {
                        viewport,
                        bridge,
                        scene,
                        camera: Camera::default(),
                        nodes,
                        start: Instant::now(),
                    })
                })();
                match result {
                    Ok(created) => {
                        if let (Some(app), Ok(image)) =
                            (notifier_app.upgrade(), created.bridge.to_slint_image())
                        {
                            app.set_viewport_image(image);
                        }
                        *notifier_gpu.borrow_mut() = Some(created);
                    }
                    Err(err) => eprintln!("rafgra: viewport setup failed: {err:#}"),
                }
            }
            slint::RenderingState::BeforeRendering => {
                let mut guard = notifier_gpu.borrow_mut();
                let Some(g) = guard.as_mut() else { return };

                let angle = g.start.elapsed().as_secs_f32();
                g.scene.set_transform(
                    g.nodes.spin_cube,
                    Transform {
                        translation: Vec3::new(-2.5, 0.0, 0.0),
                        rotation: Quat::from_rotation_y(angle) * Quat::from_rotation_x(angle * 0.6),
                        ..Default::default()
                    },
                );
                g.scene.set_transform(
                    g.nodes.rig,
                    Transform {
                        rotation: Quat::from_rotation_y(angle * 0.8),
                        ..Default::default()
                    },
                );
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
            g.camera
                .orbit(-(dx as f32) * ORBIT_SENSITIVITY, -(dy as f32) * ORBIT_SENSITIVITY);
        }
    });

    let pan_gpu = gpu.clone();
    app.on_viewport_panned(move |dx, dy| {
        if let Some(g) = pan_gpu.borrow_mut().as_mut() {
            let scale = PAN_SENSITIVITY * g.camera.distance;
            g.camera.pan(-(dx as f32) * scale, -(dy as f32) * scale);
        }
    });

    let zoom_gpu = gpu.clone();
    app.on_viewport_zoomed(move |dy| {
        if let Some(g) = zoom_gpu.borrow_mut().as_mut() {
            g.camera.zoom(-(dy as f32) * ZOOM_SENSITIVITY);
        }
    });

    let click_gpu = gpu.clone();
    app.on_viewport_clicked(move || {
        if let Some(g) = click_gpu.borrow_mut().as_mut() {
            let selectable = &g.nodes.selectable;
            let next = match g.scene.selected().and_then(|e| selectable.iter().position(|&s| s == e)) {
                Some(index) => selectable[(index + 1) % selectable.len()],
                None => selectable[0],
            };
            g.scene.select(Some(next));
        }
    });

    app.run()?;
    Ok(())
}
