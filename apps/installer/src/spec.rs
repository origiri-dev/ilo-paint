//! Declarative [`InstallerSpec`] and [`MsiConfig`] for `ilo-paint-installer`.

use std::path::PathBuf;

use origiri_installer::{
    Component, DataLocation, DataRole, Destination, InstallerSpec, KnownFolder, Launch, License,
    RunningGuard, Text, UserData,
};
use origiri_installer_msi::MsiConfig;

pub const BUNDLED_VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn default_install_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("ProgramFiles")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"))
            .join("IloPaint")
    }
    #[cfg(not(target_os = "windows"))]
    {
        PathBuf::from(r"C:\Program Files\IloPaint")
    }
}

pub fn ilo_paint_spec() -> InstallerSpec {
    let mut spec = InstallerSpec::new(
        "IloPaint",
        BUNDLED_VERSION,
        Destination::Editable {
            default: default_install_dir(),
        },
    );
    spec.license = License {
        short: "Proprietary / Origiri".into(),
        detail: Text::en_ja(
            "IloPaint desktop studio built with Slint, Laminis, and Origiri.",
            "Slint・Laminis・Origiri で構築された IloPaint デスクトップスタジオ。",
        ),
    };
    spec.tagline = Text::en_ja(
        "GPU-first 2D paint studio powered by Laminis.",
        "Laminis エンジンで動作する GPU ファースト 2D ペイントスタジオ。",
    );
    spec.welcome_note = Some(Text::en_ja(
        "This wizard will install IloPaint on your PC. On the next step, you can choose the install folder, file associations, desktop shortcut, and system PATH option.",
        "このウィザードでは、お使いの PC に IloPaint をインストールします。次のステップでインストール先フォルダー、ファイル関連付け、デスクトップショートカット、PATH 追加を選択できます。",
    ));
    spec.uninstall_notes = vec![Text::en_ja(
        "Installed application binaries, shortcuts, and file association registrations will be removed.",
        "インストール済みの実行ファイル、ショートカット、ファイル関連付けの登録を解除・削除します。",
    )];

    spec.components.components = vec![
        Component::required("core", Text::en_ja("IloPaint Studio", "IloPaint 本体")).described(
            Text::en_ja(
                "Editor executable and Start Menu shortcut.",
                "エディター実行ファイルおよびスタートメニュー項目。",
            ),
        ),
        Component::optional(
            "file_associations",
            Text::en_ja(
                "File Associations (.laminis, .ora)",
                "ファイル関連付け (.laminis, .ora)",
            ),
            true,
        )
        .described(Text::en_ja(
            "Register IloPaint to open .laminis project files and .ora (OpenRaster) images.",
            ".laminis プロジェクトファイルおよび .ora（OpenRaster）画像を IloPaint で開けるように登録します。",
        )),
        Component::optional(
            "desktop_shortcut",
            Text::en_ja("Desktop Shortcut", "デスクトップショートカット"),
            false,
        )
        .described(Text::en_ja(
            "Create an IloPaint shortcut on the Desktop.",
            "デスクトップに IloPaint のショートカットを作成します。",
        )),
        Component::optional(
            "cli_path",
            Text::en_ja("Add to System PATH", "システム PATH に追加"),
            false,
        )
        .described(Text::en_ja(
            "Add the install folder to the system PATH so `ilo-paint` can be launched from any terminal.",
            "任意のターミナルから `ilo-paint` を起動できるよう、インストール先フォルダーをシステム環境変数 PATH に追加します。",
        )),
    ];

    // `directories::ProjectDirs::from("org", "origiri", "ilo-paint")` stores settings/brushes
    // under `%APPDATA%\origiri\ilo-paint` (Roaming) and autosave recovery caches under
    // `%LOCALAPPDATA%\origiri\ilo-paint` (Local). Removing `origiri\ilo-paint` in each root
    // cleans the entire app folder and prunes empty `origiri` parent directories safely.
    spec.user_data = Some(UserData::new(vec![
        DataLocation::new(
            KnownFolder::Roaming,
            PathBuf::from("origiri").join("ilo-paint"),
            DataRole::Settings,
            Text::en_ja(
                "settings, workspace layouts, keymaps, and custom brushes",
                "設定・ワークスペースレイアウト・キーマップ・カスタムブラシ",
            ),
        ),
        DataLocation::new(
            KnownFolder::Local,
            PathBuf::from("origiri").join("ilo-paint"),
            DataRole::Cache,
            Text::en_ja(
                "autosave recovery snapshots and temporary cache",
                "自動保存リカバリスナップショットおよび一時キャッシュ",
            ),
        ),
    ]));

    spec.running_guard = Some(RunningGuard {
        exe_names: vec!["ilo-paint.exe".into()],
    });

    spec.launch = Some(Launch {
        exe_name: "ilo-paint.exe".into(),
        requires: None,
        label: Text::en_ja("Open IloPaint when finished", "完了時に IloPaint を開く"),
        description: Text::en_ja(
            "Launch IloPaint after closing this wizard",
            "このウィザードを閉じたあと、IloPaint を起動します",
        ),
    });

    spec
}

pub fn ilo_paint_msi_config(
    msi_bytes: &'static [u8],
    bundled_product_code: Option<&str>,
) -> MsiConfig {
    MsiConfig::new("ilo-paint.msi", r"SOFTWARE\IloPaint")
        .embedded(msi_bytes, bundled_product_code)
        .feature("core", "Core")
        .feature("file_associations", "FileAssociations")
        .feature("desktop_shortcut", "DesktopShortcut")
        .feature("cli_path", "CliPath")
        .install_dir_property("INSTALLFOLDER")
        .pipe_prefix("ilo-paint-installer")
}

#[cfg(test)]
mod tests {
    use super::*;
    use origiri_installer::{
        DataPolicy, FixedFolders, Plan, RemoveStatus, Selection, remove_user_data,
    };
    use origiri_installer_msi::{MsiOperation, translate_plan};

    #[test]
    fn spec_and_msi_config_are_valid_and_bijective() {
        let spec = ilo_paint_spec();
        assert_eq!(spec.validate(), Ok(()));

        let msi = ilo_paint_msi_config(&[], Some("{00000000-0000-0000-0000-000000000001}"));
        assert_eq!(msi.validate(&spec), Ok(()));
    }

    #[test]
    fn default_selection_and_editable_install_dir_translate_to_msi() {
        let spec = ilo_paint_spec();
        let msi = ilo_paint_msi_config(&[], None);
        let sel = Selection::defaults(&spec.components);

        assert!(sel.contains("core"));
        assert!(sel.contains("file_associations"));
        assert!(!sel.contains("desktop_shortcut"));
        assert!(!sel.contains("cli_path"));

        let custom_dir = PathBuf::from(r"D:\Apps\IloPaint");
        let (op, props) = translate_plan(
            &msi,
            &Plan::Install {
                components: sel,
                destination: custom_dir.clone(),
            },
            None,
        );
        assert_eq!(
            op,
            MsiOperation::Install {
                addlocal: "Core,FileAssociations".into(),
            }
        );
        assert_eq!(
            props,
            vec![("INSTALLFOLDER".into(), custom_dir.display().to_string())]
        );
    }

    #[test]
    fn uninstall_data_policy_deletes_cache_and_prunes_empty_origiri_parents() {
        let spec = ilo_paint_spec();
        let user_data = spec.user_data.as_ref().expect("user_data configured");

        let temp_root = std::env::temp_dir().join(format!(
            "ilo-paint-installer-data-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp_root);
        let roaming = temp_root.join("Roaming");
        let local = temp_root.join("Local");
        let docs = temp_root.join("Documents");

        let roaming_data = roaming.join("origiri").join("ilo-paint").join("config");
        let local_cache = local.join("origiri").join("ilo-paint").join("cache");
        std::fs::create_dir_all(&roaming_data).unwrap();
        std::fs::create_dir_all(&local_cache).unwrap();
        std::fs::create_dir_all(&docs).unwrap();
        std::fs::write(roaming_data.join("settings.json"), b"{}").unwrap();
        std::fs::write(local_cache.join("recovery.laminis"), b"data").unwrap();

        let folders = FixedFolders {
            roaming: Some(roaming.clone()),
            local: Some(local.clone()),
            documents: Some(docs),
        };

        let keep_outcomes = remove_user_data(user_data, DataPolicy::Keep, &folders);
        assert_eq!(keep_outcomes.len(), 1);
        assert_eq!(keep_outcomes[0].status, RemoveStatus::Removed);
        assert!(!local.join("origiri").exists());
        assert!(roaming_data.join("settings.json").is_file());

        let sibling = roaming.join("origiri").join("other-app");
        std::fs::create_dir_all(&sibling).unwrap();

        let purge_outcomes = remove_user_data(user_data, DataPolicy::Purge, &folders);
        assert_eq!(purge_outcomes.len(), 2);
        assert_eq!(purge_outcomes[0].status, RemoveStatus::Removed);
        assert_eq!(purge_outcomes[1].status, RemoveStatus::Absent);
        assert!(!roaming.join("origiri").join("ilo-paint").exists());
        assert!(sibling.is_dir());

        let _ = std::fs::remove_dir_all(&temp_root);
    }
}
