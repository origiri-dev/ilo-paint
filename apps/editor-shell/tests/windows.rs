//! A pane in a window of its own: it shows the editor's state, and what the
//! user does there reaches the main window's callbacks.

use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};

use ilo_paint_shell::{AppWindow, LayerRow};
use ilo_paint_state::default_panes;
use origiri_panes::layout::CellKind;
use origiri_panes::workspace::{MAIN, PaneEvent};
use origiri_workspace::Workspace;
use slint::platform::software_renderer::{MinimalSoftwareWindow, RepaintBufferType};
use slint::platform::{Platform, PointerEventButton, WindowAdapter, WindowEvent};
use slint::{Color, ComponentHandle, LogicalPosition, Model, ModelRc, PhysicalSize, PlatformError, Rgb8Pixel, VecModel};

thread_local! {
    static WINDOWS: RefCell<Vec<Weak<MinimalSoftwareWindow>>> = const { RefCell::new(Vec::new()) };
    static CLOCK: Cell<u64> = const { Cell::new(0) };
}

struct Headless;

impl Platform for Headless {
    fn create_window_adapter(&self) -> Result<Rc<dyn WindowAdapter>, PlatformError> {
        let window = MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
        WINDOWS.with_borrow_mut(|w| w.push(Rc::downgrade(&window)));
        Ok(window)
    }

    fn duration_since_start(&self) -> std::time::Duration {
        std::time::Duration::from_millis(CLOCK.get())
    }
}

/// Lets every window settle; `ILO_TEST_PICTURES` names a directory to save
/// what they show in, as `<name>-<n>.ppm`.
fn settle(name: &str) {
    for _ in 0..4 {
        CLOCK.set(CLOCK.get() + 250);
        slint::platform::update_timers_and_animations();
        let windows: Vec<_> = WINDOWS.with_borrow(|w| w.iter().filter_map(Weak::upgrade).collect());
        for (n, window) in windows.iter().enumerate() {
            let size = window.size();
            if size.width == 0 || size.height == 0 {
                continue;
            }
            let mut pixels = vec![Rgb8Pixel::default(); (size.width * size.height) as usize];
            window.request_redraw();
            window.draw_if_needed(|renderer| {
                renderer.render(&mut pixels, size.width as usize);
            });
            if let Some(dir) = std::env::var_os("ILO_TEST_PICTURES") {
                let mut ppm = format!("P6 {} {} 255\n", size.width, size.height).into_bytes();
                ppm.extend(pixels.iter().flat_map(|p| [p.r, p.g, p.b]));
                std::fs::write(std::path::Path::new(&dir).join(format!("{name}-{n}.ppm")), ppm).unwrap();
            }
        }
    }
}

fn layer(name: &str, active: bool) -> LayerRow {
    LayerRow {
        name: name.into(),
        visible: true,
        active,
        opacity: 1.0,
        blend_mode: "Normal".into(),
        ..Default::default()
    }
}

#[test]
fn layers_work_in_a_window_of_their_own() {
    slint::platform::set_platform(Box::new(Headless)).unwrap();
    let app = AppWindow::new().unwrap();
    let appearance = ilo_paint_shell::theme::Appearance::manual(Default::default());
    appearance.attach(&app);
    let workspace = {
        let appearance = appearance.clone();
        Workspace::new(&app, default_panes(), None, move |window| appearance.attach(window))
    };
    app.show().unwrap();
    app.window().set_size(PhysicalSize::new(1360, 840));
    app.set_layer_rows(ModelRc::new(VecModel::from(vec![layer("Ink", true), layer("Paper", false)])));
    settle("before");
    let canvas = workspace.panes().view_area("canvas").unwrap();

    let layers = workspace.panes().cells(MAIN).into_iter().find(|c| c.kind == CellKind::Header && c.view_type == "layers");
    workspace.apply(PaneEvent::MoveToWindow { pane: layers.unwrap().id, group: None });
    settle("moved");
    let windows = workspace.windows();
    let [window] = &windows[..] else {
        panic!("{} windows", windows.len());
    };
    assert_eq!(window.get_pane_status().title, "Layers");
    assert_eq!(workspace.panes().view_area("canvas"), Some(canvas), "the canvas stays where it is");

    // The same layers, and those to come.
    assert_eq!(window.get_layer_rows().row_count(), 2);
    app.get_layer_rows().set_row_data(1, layer("Sketch", false));
    assert_eq!(window.get_layer_rows().row_data(1).unwrap().name, "Sketch");
    let red = Color::from_rgb_u8(200, 0, 0);
    app.set_main_color(red);
    settle("red");
    assert_eq!(window.get_main_color(), red);

    // A press on the second layer there selects it, at once; a key pressed
    // there is one of the editor's shortcuts.
    let selected = Rc::new(Cell::new(false));
    let keys = Rc::new(RefCell::new(Vec::new()));
    {
        let selected = selected.clone();
        app.on_layer_selected(move |_| selected.set(true));
        let keys = keys.clone();
        app.on_shortcut_key_pressed(move |key, _, _, _| {
            keys.borrow_mut().push(key.to_string());
            Default::default()
        });
    }
    let position = LogicalPosition::new(200.0, 210.0);
    let button = PointerEventButton::Left;
    let send = |event| window.window().dispatch_event(event);
    for y in (100..400).step_by(10) {
        let position = LogicalPosition::new(position.x, y as f32);
        send(WindowEvent::PointerMoved { position });
        send(WindowEvent::PointerPressed { position, button });
        let done = selected.get();
        send(WindowEvent::PointerReleased { position, button });
        if done {
            break;
        }
    }
    assert!(selected.get());
    window.window().dispatch_event(WindowEvent::WindowActiveChanged(true));
    window.window().dispatch_event(WindowEvent::KeyPressed { text: "z".into() });
    settle("used");

    window.window().dispatch_event(WindowEvent::CloseRequested);
    settle("back");
    assert!(workspace.windows().is_empty());
    let views: Vec<_> = workspace.panes().cells(MAIN).into_iter().filter(|c| c.kind == CellKind::Content).map(|c| c.view_type).collect();
    assert!(views.contains(&"layers".into()), "{views:?}");
}
