<!-- Generated from tmtroot/readme.tmt. Edit that, then `tomet export .`. -->

# Rafgra

A 3D-first scene editor with 2D illustration tools layered on top, built with Rust, Slint, and Origami Frameworks.

## Overview

Rafgra treats 3D as the base space: scenes, assets, and the viewport come first. 2D illustration (painting, drawing, texture authoring) is planned as a feature layered on top of that 3D foundation, not a separate app. `/home/tefla/projects/test/YoluPainter` (2D canvas + 3D-model/material painting) is a reference for that later layer.

## Workspace Layout

- `apps/editor` (`rafgra-editor`) -- Desktop editor application shell built with Slint and Origami Frameworks.
- `crates/core` (`rafgra-core`) -- Mesh/material/texture/transform data types and asset loading.
- `crates/scene` (`rafgra-scene`) -- ECS scene graph, camera, and gizmo editing interaction.
- `crates/viewport` (`rafgra-viewport`) -- Hardware-accelerated Vulkan offscreen renderer using `ash` and Slint bridge.

## Building and Running

### Prerequisites

- Rust stable (2024 edition)
- Vulkan loader and development headers (`vulkan-headers`, `vulkan-loader`)
- Wayland / X11 graphics libraries (`libxkbcommon`, `fontconfig`)
- Or use Nix: `nix develop`

### Run Editor

```bash
cargo run -p rafgra-editor
```

### Run Tests

```bash
cargo test --workspace
```

