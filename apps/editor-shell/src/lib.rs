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

pub fn relayout_panes(
    state: &Rc<RefCell<PaneState>>,
    canvas_rect: &Rc<RefCell<Rect>>,
    cells_model: &Rc<VecModel<PaneCell>>,
) {
    let st = state.borrow();
    let mut c_rect = *canvas_rect.borrow();
    let cells_info = st.compute_cells(&mut c_rect);
    *canvas_rect.borrow_mut() = c_rect;
    drop(st);

    let cells: Vec<PaneCell> = cells_info.iter().map(to_pane_cell).collect();
    cells_model.set_vec(cells);
}
