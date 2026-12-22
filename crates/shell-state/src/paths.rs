//! OS-standard application directories for user settings, brush presets,
//! workspace layouts, keymaps, and crash-recovery autosaves.
//!
//! Uses XDG Base Directories on Linux (`~/.config/laminis`,
//! `~/.local/share/laminis`, `~/.cache/laminis`) and standard AppData folders
//! on Windows (`%APPDATA%\origiri\laminis`, `%LOCALAPPDATA%\origiri\laminis`).

use std::fs;
use std::io;
use std::path::PathBuf;

use directories::ProjectDirs;

/// Resolved standard directory locations for Laminis user data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppPaths {
    pub config_dir: PathBuf,
    pub data_dir: PathBuf,
    pub cache_dir: PathBuf,
}

impl AppPaths {
    /// Resolves OS-standard directories for IloPaint.
    pub fn resolve() -> Option<Self> {
        let dirs = ProjectDirs::from("org", "origiri", "ilo-paint")?;
        Some(Self {
            config_dir: dirs.config_dir().to_path_buf(),
            data_dir: dirs.data_dir().to_path_buf(),
            cache_dir: dirs.cache_dir().to_path_buf(),
        })
    }

    /// Creates an `AppPaths` from explicit roots (useful for tests or overrides).
    pub fn from_roots(config_dir: PathBuf, data_dir: PathBuf, cache_dir: PathBuf) -> Self {
        Self {
            config_dir,
            data_dir,
            cache_dir,
        }
    }

    /// Directory storing user-created and customized brush preset definitions.
    pub fn brushes_dir(&self) -> PathBuf {
        self.data_dir.join("brushes")
    }

    /// Directory storing periodic autosave snapshots for crash recovery.
    pub fn autosave_dir(&self) -> PathBuf {
        self.cache_dir.join("autosave")
    }

    /// Path to general application settings JSON.
    pub fn settings_path(&self) -> PathBuf {
        self.config_dir.join("settings.json")
    }

    /// Path to saved pane/dock workspace layout JSON.
    pub fn workspace_path(&self) -> PathBuf {
        self.config_dir.join("workspace.json")
    }

    /// Path to custom keyboard shortcut bindings JSON.
    pub fn keymap_path(&self) -> PathBuf {
        self.config_dir.join("keymap.json")
    }

    /// Ensures all standard Laminis directories exist on disk.
    pub fn ensure_dirs(&self) -> io::Result<()> {
        for dir in [
            &self.config_dir,
            &self.data_dir,
            &self.brushes_dir(),
            &self.cache_dir,
            &self.autosave_dir(),
        ] {
            fs::create_dir_all(dir)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_returns_standard_paths() {
        let paths = AppPaths::resolve().expect("OS project dirs should resolve");
        assert!(paths.settings_path().ends_with("settings.json"));
        assert!(paths.workspace_path().ends_with("workspace.json"));
        assert!(paths.keymap_path().ends_with("keymap.json"));
        assert!(paths.brushes_dir().ends_with("brushes"));
        assert!(paths.autosave_dir().ends_with("autosave"));
    }

    #[test]
    fn ensure_dirs_creates_full_hierarchy() {
        let unique = format!(
            "laminis_paths_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(unique);
        let paths = AppPaths::from_roots(
            root.join("config"),
            root.join("data"),
            root.join("cache"),
        );

        paths.ensure_dirs().expect("ensure_dirs should succeed");
        assert!(paths.config_dir.is_dir());
        assert!(paths.data_dir.is_dir());
        assert!(paths.brushes_dir().is_dir());
        assert!(paths.cache_dir.is_dir());
        assert!(paths.autosave_dir().is_dir());

        let _ = fs::remove_dir_all(&root);
    }
}
