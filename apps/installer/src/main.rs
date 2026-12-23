//! `laminis-installer`: Slint + `origiri-installer` Windows installer wizard
//! embedding the headless WiX MSI and driving Windows Installer through
//! `origiri-installer-msi`.

#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

mod spec;
mod theme;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use origiri_installer::{
    Backend, Lang, MaintenanceChoice, Msg, NextAction, Plan, PreviewBackend, PreviewScenario,
    Session, builtin, slint_state,
};
use origiri_installer_msi::{MsiBackend, maybe_run_worker_from_env};
use slint::{CloseRequestResponse, ComponentHandle};

use crate::spec::{ilo_paint_msi_config, ilo_paint_spec};

slint::include_modules!();

mod embedded {
    include!(concat!(env!("OUT_DIR"), "/embedded_msi.rs"));
}

fn push_ui(window: &InstallerWindow, session: &Session, backend: &dyn Backend) {
    let vm = session.view_model_builtin(backend.folders());
    window.set_state(slint_state!(vm));
}

fn spawn_execution(
    window: &InstallerWindow,
    session_cell: &Arc<Mutex<Session>>,
    backend: &Arc<dyn Backend + Send + Sync>,
    plan: Plan,
) {
    let weak = window.as_weak();
    let session_cell = Arc::clone(session_cell);
    let backend = Arc::clone(backend);

    let (spec, installed) = {
        let Ok(guard) = session_cell.lock() else {
            return;
        };
        (guard.spec().clone(), guard.installed().cloned())
    };

    std::thread::spawn(move || {
        let result = backend.execute(&spec, &plan, installed.as_ref(), &mut |event| {
            let session_for_ev = Arc::clone(&session_cell);
            let backend_for_ev = Arc::clone(&backend);
            let _ = weak.upgrade_in_event_loop(move |w| {
                if let Ok(mut s) = session_for_ev.lock() {
                    let cat = builtin(s.lang());
                    s.apply_progress(event, cat);
                    push_ui(&w, &s, backend_for_ev.as_ref());
                }
            });
        });

        let data_outcomes = match (&plan, result.is_ok(), spec.user_data.as_ref()) {
            (Plan::Uninstall { data }, true, Some(user_data)) => {
                backend.remove_data(user_data, *data)
            }
            _ => Vec::new(),
        };

        let _ = weak.upgrade_in_event_loop(move |w| {
            if let Ok(mut s) = session_cell.lock() {
                s.complete(result, data_outcomes, None);
                push_ui(&w, &s, backend.as_ref());
            }
        });
    });
}

fn check_running(session: &Session, backend: &dyn Backend) -> Vec<String> {
    match &session.spec().running_guard {
        Some(guard) => backend.running_processes(guard, session.destination()),
        None => Vec::new(),
    }
}

fn main() -> Result<(), slint::PlatformError> {
    if let Some(code) = maybe_run_worker_from_env() {
        std::process::exit(code);
    }

    let spec = ilo_paint_spec();
    spec.validate()
        .expect("IloPaint InstallerSpec must be valid");
    let msi_config = ilo_paint_msi_config(embedded::EMBEDDED_MSI, embedded::EMBEDDED_PRODUCT_CODE);
    msi_config
        .validate(&spec)
        .expect("IloPaint MsiConfig must match InstallerSpec");

    let backend: Arc<dyn Backend + Send + Sync> = match PreviewScenario::from_env_or_non_windows() {
        Some(scenario) => Arc::new(PreviewBackend::new(scenario)),
        None => Arc::new(MsiBackend::new(msi_config)),
    };

    let detected = backend.detect(&spec);
    let lang = backend.ui_language();
    let session = Session::new(spec, detected, lang).with_auto_close(backend.can_close_running());

    theme::configure_backend();
    let window = InstallerWindow::new()?;
    let appearance = theme::Appearance::new(theme::native());
    appearance.attach(&window);

    push_ui(&window, &session, backend.as_ref());
    let session_cell = Arc::new(Mutex::new(session));

    {
        let weak = window.as_weak();
        let state = Arc::clone(&session_cell);
        let backend = Arc::clone(&backend);
        window.on_set_language(move |code| {
            if let Some(w) = weak.upgrade()
                && let Ok(mut s) = state.lock()
            {
                s.set_language(Lang::new(code.as_str()));
                push_ui(&w, &s, backend.as_ref());
            }
        });
    }

    {
        let weak = window.as_weak();
        let state = Arc::clone(&session_cell);
        let backend = Arc::clone(&backend);
        window.on_set_maintenance_choice(move |choice| {
            if let Some(w) = weak.upgrade()
                && let Ok(mut s) = state.lock()
            {
                s.set_maintenance(MaintenanceChoice::from_id(choice.as_str()));
                push_ui(&w, &s, backend.as_ref());
            }
        });
    }

    {
        let weak = window.as_weak();
        let state = Arc::clone(&session_cell);
        let backend = Arc::clone(&backend);
        window.on_component_toggled(move |id, enabled| {
            if let Some(w) = weak.upgrade()
                && let Ok(mut s) = state.lock()
            {
                s.toggle_component(id.as_str(), enabled);
                push_ui(&w, &s, backend.as_ref());
            }
        });
    }

    {
        let weak = window.as_weak();
        let state = Arc::clone(&session_cell);
        let backend = Arc::clone(&backend);
        window.on_group_toggled(move |id, expanded| {
            if let Some(w) = weak.upgrade()
                && let Ok(mut s) = state.lock()
            {
                s.set_group_expanded(id.as_str(), expanded);
                push_ui(&w, &s, backend.as_ref());
            }
        });
    }

    {
        let state = Arc::clone(&session_cell);
        window.on_install_dir_edited(move |val| {
            if let Ok(mut s) = state.lock() {
                s.set_destination(PathBuf::from(val.as_str()));
            }
        });
    }

    {
        let weak = window.as_weak();
        let state = Arc::clone(&session_cell);
        let backend = Arc::clone(&backend);
        window.on_browse_install_dir(move || {
            let Some(w) = weak.upgrade() else {
                return;
            };
            let (title, current_dest) = state
                .lock()
                .ok()
                .map(|s| {
                    (
                        builtin(s.lang()).text(&Msg::InstallFolder),
                        s.destination().to_path_buf(),
                    )
                })
                .unwrap_or_else(|| ("Install folder".into(), PathBuf::new()));

            let mut dialog = rfd::AsyncFileDialog::new()
                .set_title(title)
                .set_parent(&w.window().window_handle());
            if current_dest.is_dir() {
                dialog = dialog.set_directory(&current_dest);
            } else if let Some(parent) = current_dest.parent().filter(|p| Path::is_dir(p)) {
                dialog = dialog.set_directory(parent);
            }

            let weak_done = weak.clone();
            let state_done = Arc::clone(&state);
            let backend_done = Arc::clone(&backend);
            let _ = slint::spawn_local(async move {
                if let Some(picked) = dialog.pick_folder().await
                    && let Some(w) = weak_done.upgrade()
                    && let Ok(mut s) = state_done.lock()
                {
                    s.set_destination(picked.path().to_path_buf());
                    push_ui(&w, &s, backend_done.as_ref());
                }
            });
        });
    }

    {
        let weak = window.as_weak();
        let state = Arc::clone(&session_cell);
        let backend = Arc::clone(&backend);
        window.on_remove_user_data_toggled(move |remove| {
            if let Some(w) = weak.upgrade()
                && let Ok(mut s) = state.lock()
            {
                s.set_remove_user_data(remove);
                push_ui(&w, &s, backend.as_ref());
            }
        });
    }

    {
        let state = Arc::clone(&session_cell);
        window.on_launch_on_finish_toggled(move |launch| {
            if let Ok(mut s) = state.lock() {
                s.set_launch_on_finish(launch);
            }
        });
    }

    {
        let weak = window.as_weak();
        let state = Arc::clone(&session_cell);
        let backend = Arc::clone(&backend);
        window.on_go_back(move || {
            if let Some(w) = weak.upgrade()
                && let Ok(mut s) = state.lock()
            {
                s.go_back();
                push_ui(&w, &s, backend.as_ref());
            }
        });
    }

    let handle_advance = {
        let weak = window.as_weak();
        let state = Arc::clone(&session_cell);
        let backend = Arc::clone(&backend);
        move || {
            let Some(w) = weak.upgrade() else {
                return;
            };
            let action = {
                let Ok(mut s) = state.lock() else {
                    return;
                };
                let running = check_running(&s, backend.as_ref());
                let action = s.advance(running);
                if !matches!(action, NextAction::CloseWindow { .. }) {
                    push_ui(&w, &s, backend.as_ref());
                }
                action
            };

            match action {
                NextAction::Advanced | NextAction::BlockedByRunning => {}
                NextAction::Execute(plan) => {
                    spawn_execution(&w, &state, &backend, plan);
                }
                NextAction::CloseWindow { launch } => {
                    if let Some((dir, target)) = launch {
                        let _ = backend.launch(&dir, &target);
                    }
                    let _ = w.hide();
                }
            }
        }
    };

    window.on_go_next(handle_advance.clone());
    window.on_recheck_running(handle_advance);

    {
        let weak = window.as_weak();
        let state = Arc::clone(&session_cell);
        let backend = Arc::clone(&backend);
        window.on_close_running(move || {
            let Some(w) = weak.upgrade() else {
                return;
            };
            let plan = {
                let Ok(mut s) = state.lock() else {
                    return;
                };
                let remaining = match &s.spec().running_guard {
                    Some(guard) => backend.close_running(guard, s.destination()),
                    None => Vec::new(),
                };
                let plan = s.finish_close_attempt(remaining);
                push_ui(&w, &s, backend.as_ref());
                plan
            };
            if let Some(plan) = plan {
                spawn_execution(&w, &state, &backend, plan);
            }
        });
    }

    {
        let weak = window.as_weak();
        window.on_confirm_exit(move || {
            if let Some(w) = weak.upgrade()
                && !w.get_state().is_busy
            {
                let _ = w.hide();
            }
        });
    }

    {
        let weak = window.as_weak();
        let state = Arc::clone(&session_cell);
        window.window().on_close_requested(move || {
            let Some(w) = weak.upgrade() else {
                return CloseRequestResponse::HideWindow;
            };
            if w.get_state().is_busy {
                return CloseRequestResponse::KeepWindowShown;
            }
            let finished = state.lock().ok().is_some_and(|s| s.is_finished());
            if finished {
                CloseRequestResponse::HideWindow
            } else {
                w.invoke_request_cancel();
                CloseRequestResponse::KeepWindowShown
            }
        });
    }

    window.run()
}
