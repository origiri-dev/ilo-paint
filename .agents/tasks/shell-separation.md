# Task: Separate Shell, Shell-State, Slint, and App in Laminis

- [ ] Step 1: Create `crates/laminis-shell-state` for pane layout, tool selection, layer state, and brush settings state
- [ ] Step 2: Create `apps/editor-shell` (`laminis-editor-shell`) with Slint UI definitions and code generation
- [ ] Step 3: Refactor `apps/editor` (`laminis-editor`) to be a thin binary entrypoint
- [ ] Step 4: Update workspace root `Cargo.toml` and documentation (`tmtroot/*.tmt`)
- [ ] Step 5: Verification (`cargo check`, `cargo test`, `just docs-check`, launch binary)
- [ ] Step 6: Code review and clean up
