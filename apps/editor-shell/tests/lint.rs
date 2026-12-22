//! Source-level Slint checks over `apps/editor-shell/ui` via `origiri-hyohon-lint`.
//! Suppress a specific finding with `// lint-allow: <reason>` on its line.

use std::path::PathBuf;

use origiri_hyohon_lint::{Lint, rules};

const UI_CONTROL_GLYPHS: [char; 13] = [
    '×', '✕', '✖', '‹', '›', '▾', '▸', '▼', '▲', '—', '□', '▢', '❐',
];

#[test]
fn slint_sources() {
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    Lint::new(workspace_root)
        .sources(["apps/editor-shell/ui"])
        .rule(
            rules::LengthLiterals::new(
                "spacing-tokens",
                [
                    "padding",
                    "padding-left",
                    "padding-right",
                    "padding-top",
                    "padding-bottom",
                    "spacing",
                ],
            )
            .hint("use `Tokens.spacing-*`"),
        )
        .rule(
            rules::LengthLiterals::new("border-width-tokens", ["border-width"])
                .hint("use `Tokens.border-width*` or `0px`")
                .declarations(false),
        )
        .rule(rules::FractionalPx)
        .rule(rules::RoundedCentering)
        .rule(rules::ParentSizeInPaddedLayout)
        .rule(
            rules::HorizontalLayoutCentering::default().fixed_widgets_in(
                ["BarStart", "BarCenter", "BarEnd", "ToolBar"],
                ["ActionButton"],
            ),
        )
        .rule(rules::ClippedTextElides)
        .rule(rules::CenteredTextHeight)
        .rule(rules::ForbiddenGlyphs::new(UI_CONTROL_GLYPHS))
        .rule(
            rules::ForbiddenProperties::new(
                "ground-colors",
                "Tokens",
                ["on-background", "on-surface", "on-raised"],
            )
            .hint("read a ground's colors through `Tokens.on(ground)`"),
        )
        .run()
        .assert_clean();
}
