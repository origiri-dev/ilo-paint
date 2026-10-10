<!-- Generated from tmtroot/readme.tmt. Edit that, then `tomet export .`. -->

# Laminis

A 3D scene editor with a GPU-first 2D paint engine, built with Rust, Slint, wgpu, and Origiri Frameworks.

## Overview

Laminis combines 3D scene creation with a high-performance, GPU-first 2D painting engine inspired by Krita.

## Workspace Layout

- `apps/editor` (`laminis-editor`) -- Desktop editor application shell built with Slint and Origiri Frameworks.
- `crates/brush` (`laminis-brush`) -- Krita-grade stroke pipeline, stabilizer, spline interpolator, and dynamics.
- `crates/canvas` (`laminis-canvas`) -- GPU-first 2D canvas, dab instancing renderer, scratch buffer, layer stack, and GPU undo.
- `crates/core` (`laminis-core`) -- Mesh/material/texture/transform data types and asset loading.
- `crates/scene` (`laminis-scene`) -- ECS scene graph, camera, and gizmo editing interaction.
- `crates/tablet` (`laminis-tablet`) -- Native pen tablet integration, pressure curves, tilt, and eraser support.
- `crates/viewport` (`laminis-viewport`) -- Hardware-accelerated Vulkan offscreen renderer using `ash` and Slint bridge.

## Building and Running

### Prerequisites

- Rust stable (2024 edition)
- Vulkan loader and development headers (`vulkan-headers`, `vulkan-loader`)
- Wayland / X11 graphics libraries (`libxkbcommon`, `fontconfig`)
- Or use Nix: `nix develop`

### Run Editor

```bash
cargo run -p laminis-editor
```

### Run Tests

```bash
cargo test --workspace
```

