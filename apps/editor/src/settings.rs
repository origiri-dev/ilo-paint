//! The settings pane: shows IloPaint's [`Settings`], and applies and stores them
//! whenever the user changes one.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use ilo_paint_shell::theme::Appearance;
use ilo_paint_shell::{AppSettings, AppWindow, LookFamily, LookOption, SettingsColor, SettingsSearch, Shortcuts};
use ilo_paint_state::settings::ColorGridLayout;
use ilo_paint_state::Settings;
use origiri_settings::{ACCENT_SWATCHES, look_families};
use origiri_theme::palette::RgbColor;
use origiri_theme::{Environment, MaterialSupport, Platform};
use slint::{Color, ComponentHandle, ModelRc, VecModel};

fn color(c: RgbColor) -> Color {
    Color::from_rgb_u8(c.r, c.g, c.b)
}

fn hex(c: Color) -> String {
    RgbColor::new(c.red(), c.green(), c.blue()).to_hex()
}

/// Shows `settings` in the pane.
fn show(app: &AppWindow, appearance: &Appearance, settings: &Settings) {
    let ui = app.global::<AppSettings>();
    let theme = &settings.theme;
    let env = Environment {
        platform: Platform::current(),
        system: appearance.system(),
        materials: MaterialSupport::NONE,
    };
    ui.set_system_has_colors(env.has_own_colors());
    ui.set_look(theme.look.as_str().into());
    ui.set_look_fixed(theme.fixed.as_str().into());
    ui.set_look_light(theme.light.as_str().into());
    ui.set_look_dark(theme.dark.as_str().into());
    ui.set_accent(theme.accent.as_str().into());
    if let Some(accent) = RgbColor::from_hex(&theme.accent_color) {
        ui.set_accent_color(color(accent));
    }
    ui.set_corner_radius(theme.corner_radius.as_str().into());
    ui.set_border_width(theme.border_width.as_str().into());
    ui.set_animation(theme.animation.as_str().into());
    ui.set_spacing(theme.spacing.as_str().into());
    let canvas = &settings.new_canvas;
    ui.set_canvas_width(canvas.width as f32);
    ui.set_canvas_height(canvas.height as f32);
    ui.set_canvas_dpi(canvas.dpi as f32);
    ui.set_canvas_background(canvas.background.as_str().into());
    ui.set_canvas_precision(canvas.precision.as_str().into());
    ui.set_canvas_blend_space(canvas.blend_space.as_str().into());
    ui.set_autosave_minutes(settings.autosave_minutes as f32);
    let grid = &settings.palette_grid;
    ui.set_palette_by(grid.by.as_str().into());
    ui.set_palette_columns(grid.columns as f32);
    ui.set_palette_size(grid.size as f32);
    let grid = &settings.history_grid;
    ui.set_history_by(grid.by.as_str().into());
    ui.set_history_columns(grid.columns as f32);
    ui.set_history_size(grid.size as f32);
}

/// What the pane shows.
fn read(app: &AppWindow) -> Settings {
    let ui = app.global::<AppSettings>();
    let mut settings = Settings::default();
    let theme = &mut settings.theme;
    theme.look = ui.get_look().into();
    theme.fixed = ui.get_look_fixed().into();
    theme.light = ui.get_look_light().into();
    theme.dark = ui.get_look_dark().into();
    theme.accent = ui.get_accent().into();
    theme.accent_color = hex(ui.get_accent_color());
    theme.corner_radius = ui.get_corner_radius().into();
    theme.border_width = ui.get_border_width().into();
    theme.animation = ui.get_animation().into();
    theme.spacing = ui.get_spacing().into();
    let canvas = &mut settings.new_canvas;
    canvas.width = ui.get_canvas_width().round() as u32;
    canvas.height = ui.get_canvas_height().round() as u32;
    canvas.dpi = ui.get_canvas_dpi().round() as u32;
    canvas.background = ui.get_canvas_background().into();
    canvas.precision = ui.get_canvas_precision().into();
    canvas.blend_space = ui.get_canvas_blend_space().into();
    settings.autosave_minutes = ui.get_autosave_minutes().round() as u32;
    settings.palette_grid = ColorGridLayout {
        by: ui.get_palette_by().into(),
        columns: ui.get_palette_columns().round() as u32,
        size: ui.get_palette_size().round() as u32,
    };
    settings.history_grid = ColorGridLayout {
        by: ui.get_history_by().into(),
        columns: ui.get_history_columns().round() as u32,
        size: ui.get_history_size().round() as u32,
    };
    settings.in_range()
}

/// Connects the pane. `apply` gets the settings after every change, for what
/// is not the theme.
pub fn attach(
    app: &AppWindow,
    appearance: &Appearance,
    settings: Rc<RefCell<Settings>>,
    path: Option<PathBuf>,
    apply: impl Fn(&Settings) + 'static,
) {
    app.global::<SettingsSearch>()
        .on_matches(|words, text| origiri_settings::matches(&words, &text));
    let colors = app.global::<SettingsColor>();
    colors.on_format(|c| hex(c).into());
    colors.on_parse(|text, otherwise| RgbColor::from_hex(&text).map_or(otherwise, color));

    let ui = app.global::<AppSettings>();
    let swatches: Vec<Color> = ACCENT_SWATCHES.into_iter().map(color).collect();
    ui.set_accent_swatches(ModelRc::new(VecModel::from(swatches)));
    let families = look_families().into_iter().map(|family| {
        let looks = family.looks.into_iter().map(|look| LookOption {
            id: look.id.into(),
            name: look.name.into(),
            background: color(look.background),
            surface: color(look.surface),
            text: color(look.text),
            accent: color(look.accent),
            on_accent: color(look.on_accent),
        });
        LookFamily {
            name: family.name.into(),
            first: family.first as i32,
            looks: ModelRc::new(VecModel::from_iter(looks)),
        }
    });
    ui.set_look_families(ModelRc::new(VecModel::from_iter(families)));
    show(app, appearance, &settings.borrow());

    let weak = app.as_weak();
    let appearance = appearance.clone();
    ui.on_changed_by_user(move || {
        let Some(app) = weak.upgrade() else {
            return;
        };
        let new = read(&app);
        if *settings.borrow() == new {
            return;
        }
        if settings.borrow().theme != new.theme {
            appearance.set_settings(new.theme.to_settings());
        }
        apply(&new);
        if let Some(path) = &path
            && let Err(err) = new.save_to_file(path)
        {
            app.set_status_message(format!("Settings not saved: {err}").into());
        }
        *settings.borrow_mut() = new;
    });

    let weak = app.as_weak();
    ui.on_section_picked(move || {
        if let Some(app) = weak.upgrade() {
            leave(&app);
        }
    });
}

/// Ends what the user was in the middle of when they go elsewhere.
pub fn leave(app: &AppWindow) {
    let shortcuts = app.global::<Shortcuts>();
    if !shortcuts.get_capturing_action_id().is_empty() {
        shortcuts.invoke_capture_cancelled();
    }
    if shortcuts.get_pending_conflict().active {
        shortcuts.invoke_resolve_conflict("cancel".into());
    }
    app.global::<SettingsSearch>().set_text("".into());
}

#[cfg(test)]
mod tests {
    use ilo_paint_state::{SETTINGS_SIZE, SETTINGS_VIEW, default_panes};
    use origiri_workspace::Workspace;
    use origiri_theme::palette::presets::{SchemeVariant, origiri};
    use origiri_theme::{Accent, ColorScheme, Look};
    use slint::platform::software_renderer::{MinimalSoftwareWindow, RepaintBufferType};
    use slint::platform::{Platform, PointerEventButton, WindowAdapter, WindowEvent};
    use slint::{LogicalPosition, PhysicalSize, PlatformError, Rgb8Pixel};

    use super::*;

    /// The main window, and the settings' own.
    #[derive(Clone, Default)]
    struct Headless(Rc<RefCell<Vec<Rc<MinimalSoftwareWindow>>>>);

    impl Platform for Headless {
        fn create_window_adapter(&self) -> Result<Rc<dyn WindowAdapter>, PlatformError> {
            let window = MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
            self.0.borrow_mut().push(window.clone());
            Ok(window)
        }
    }

    const SIZE: (u32, u32) = (1280, 800);

    /// Lets the window settle; `ILO_TEST_PICTURES` names a directory to
    /// save what it shows in, as `<name>.ppm`.
    fn settle(window: &MinimalSoftwareWindow, name: &str) {
        let size = window.size();
        let mut pixels = vec![Rgb8Pixel::new(0, 0, 0); (size.width * size.height) as usize];
        for _ in 0..3 {
            slint::platform::update_timers_and_animations();
            window.request_redraw();
            window.draw_if_needed(|renderer| {
                renderer.render(&mut pixels, size.width as usize);
            });
        }
        if let Ok(dir) = std::env::var("ILO_TEST_PICTURES") {
            let mut ppm = format!("P6\n{} {}\n255\n", size.width, size.height).into_bytes();
            ppm.extend(pixels.iter().flat_map(|p| [p.r, p.g, p.b]));
            std::fs::write(format!("{dir}/{name}.ppm"), ppm).unwrap();
        }
    }

    fn click(window: &MinimalSoftwareWindow, x: f32, y: f32) {
        let position = LogicalPosition::new(x, y);
        let button = PointerEventButton::Left;
        window.window().dispatch_event(WindowEvent::PointerMoved { position });
        window.window().dispatch_event(WindowEvent::PointerPressed { position, button });
        window.window().dispatch_event(WindowEvent::PointerReleased { position, button });
    }

    #[test]
    fn a_change_in_the_pane_shows_applies_and_is_stored() {
        let windows = Headless::default();
        slint::platform::set_platform(Box::new(windows.clone())).unwrap();
        let app = AppWindow::new().unwrap();
        app.window().set_size(PhysicalSize::new(SIZE.0, SIZE.1));
        let workspace = Workspace::new(&app, default_panes(), None, |_| ());

        let path = std::env::temp_dir().join(format!("ilo-pane-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let appearance = Appearance::manual(Settings::default().theme.to_settings());
        appearance.attach(&app);
        let settings = Rc::new(RefCell::new(Settings::default()));
        let applied = Rc::new(RefCell::new(Vec::new()));
        {
            let applied = applied.clone();
            let apply = move |s: &Settings| applied.borrow_mut().push(s.autosave_minutes);
            attach(&app, &appearance, settings.clone(), Some(path.clone()), apply);
        }
        app.show().unwrap();
        workspace.open_view(SETTINGS_VIEW, SETTINGS_SIZE);
        let main = windows.0.borrow()[0].clone();
        settle(&main, "main");
        let window = windows.0.borrow()[1].clone();
        settle(&window, "settings");

        // The second choice of the theme, a fixed one, under the pane's header
        // and the heading.
        click(&window, 2.0 + 510.0, 34.0 + 62.0);
        settle(&window, "fixed");
        assert_eq!(settings.borrow().theme.look, "fixed");
        assert_eq!(appearance.settings().look, Look::Fixed(origiri(ColorScheme::Dark).into()));
        // The first picture under it.
        click(&window, 2.0 + 260.0, 34.0 + 160.0);
        settle(&window, "origiri");
        assert_eq!(settings.borrow().theme.fixed, "origiri/light");
        assert_eq!(Settings::load_from_file(&path), *settings.borrow());

        // What every other control reports.
        let ui = app.global::<AppSettings>();
        ui.set_look("light-dark".into());
        ui.set_look_dark("catppuccin/mocha".into());
        ui.set_accent("custom".into());
        ui.set_accent_color(Color::from_rgb_u8(0x10, 0xb9, 0x81));
        ui.set_corner_radius("large".into());
        ui.set_autosave_minutes(40.0);
        ui.set_canvas_precision("f16".into());
        ui.set_history_by("columns".into());
        ui.set_history_columns(6.0);
        ui.invoke_changed_by_user();
        settle(&window, "light");
        let theme = appearance.settings();
        assert_eq!(theme.look, Look::LightDark {
            light: origiri(ColorScheme::Light).into(),
            dark: SchemeVariant::from_id("catppuccin/mocha").unwrap().into(),
        });
        assert_eq!(theme.accent, Accent::Custom(RgbColor::new(0x10, 0xb9, 0x81)));
        assert_eq!(applied.borrow().last(), Some(&40));
        assert_eq!(Settings::load_from_file(&path), *settings.borrow());

        assert_eq!(settings.borrow().new_canvas.precision, "f16");
        assert_eq!((settings.borrow().history_grid.columns, settings.borrow().palette_grid.by.as_str()), (6, "size"));
        click(&window, 2.0 + 90.0, 34.0 + 88.0);
        assert_eq!(ui.get_section(), "canvas");
        settle(&window, "canvas");

        // Nothing changed: nothing is applied.
        let before = applied.borrow().len();
        ui.invoke_changed_by_user();
        assert_eq!(applied.borrow().len(), before);

        app.global::<SettingsSearch>().set_text("autosave".into());
        settle(&window, "search");
        app.global::<SettingsSearch>().set_text("nothing like it".into());
        settle(&window, "none");
        leave(&app);
        assert!(app.global::<SettingsSearch>().get_text().is_empty());
        // Escape closes them, and nothing is left of them.
        assert_eq!(workspace.windows().len(), 1);
        window.window().dispatch_event(WindowEvent::WindowActiveChanged(true));
        let text = slint::SharedString::from(slint::platform::Key::Escape);
        window.window().dispatch_event(WindowEvent::KeyPressed { text });
        settle(&main, "closed");
        assert!(workspace.windows().is_empty());
        assert!(!workspace.panes().has_view(SETTINGS_VIEW));
        std::fs::remove_file(&path).unwrap();
    }
}
