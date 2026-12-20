//! Slint UI shell component and bindings for Laminis editor.

pub mod theme;

use std::cell::RefCell;
use std::rc::Rc;

use laminis_shell_state::{CellInfo, PaneState};
use origiri_panes::layout::Rect;
use slint::{ModelRc, SharedString, VecModel};

slint::include_modules!();

pub fn to_pane_cell(info: &CellInfo) -> PaneCell {
    PaneCell {
        x: info.x,
        y: info.y,
        width: info.width,
        height: info.height,
        z: info.z,
        kind: SharedString::from(info.kind),
        id: info.id,
        child_id: info.child_id,
        index: info.index,
        extra: info.extra,
        view_type: SharedString::from(info.view_type.as_str()),
        title: SharedString::from(info.title.as_str()),
        active: info.active,
        menus: ModelRc::default(),
    }
}

/// Recomputes pane cells and updates `canvas_rect` in **window coordinates**
/// (adding `pane_origin` so native pen-tablet input aligns pixel-accurately with the canvas pane).
pub fn relayout_panes(
    state: &Rc<RefCell<PaneState>>,
    pane_origin: (f32, f32),
    canvas_rect: &Rc<RefCell<Rect>>,
    cells_model: &Rc<VecModel<PaneCell>>,
) {
    let st = state.borrow();
    let mut c_rect = *canvas_rect.borrow();
    let cells_info = st.compute_cells(&mut c_rect);
    c_rect.x += pane_origin.0;
    c_rect.y += pane_origin.1;
    *canvas_rect.borrow_mut() = c_rect;
    drop(st);

    let cells: Vec<PaneCell> = cells_info.iter().map(to_pane_cell).collect();
    cells_model.set_vec(cells);
}
