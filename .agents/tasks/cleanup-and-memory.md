# Task: Cleanup `ilo-paint` & Optimize `laminis` Canvas Memory

## Steps
- [ ] Step 1: Remove temporary `diag_log` from `ilo-paint/apps/editor/src/main.rs`, verify `cargo check`, commit and push `ilo-paint`
- [ ] Step 2: Inspect `laminis/crates/canvas` (`HistoryManager`, `TilePool`, layer deletion, selection mask)
- [ ] Step 3: Implement safe, zero-stall GPU memory optimizations in `laminis/crates/canvas` (layer/history pruning, `TilePool::shrink` + reasonable pool cap, etc.)
- [ ] Step 4: Run `cargo test --workspace` in `laminis` and push
