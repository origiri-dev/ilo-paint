//! Slint UI shell component and bindings for Laminis editor.

pub mod theme;

use slint::SharedString;

slint::include_modules!();
origiri_workspace::pane_window!(AppWindow, |window, view| window.global::<MenuIcons>().invoke_view(view.into()));

/// Builds `MenuEntry` items for `PaneHost.picker-items` from a `ViewRegistry`.
pub fn picker_menu_entries(
    registry: &origiri_panes::registry::ViewRegistry,
    icons: &MenuIcons,
) -> Vec<MenuEntry> {
    registry
        .switchable_views()
        .map(|v| {
            let icon = icons.invoke_view(v.id.as_str().into());
            MenuEntry {
                id: SharedString::from(v.id.as_str()),
                label: SharedString::from(v.title.as_str()),
                has_icon: icon.size().width > 0,
                icon,
                enabled: true,
                ..MenuEntry::default()
            }
        })
        .collect()
}
