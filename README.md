<!-- Generated from tmtroot/readme.tmt. Edit that, then `tomet export .`. -->

# Laminis

A 3D scene editor with a GPU-first 2D paint engine, built with Rust, Slint, wgpu, and Origiri Frameworks.

## Overview

Laminis combines 3D scene creation with a high-performance, GPU-first 2D painting engine inspired by Krita.

## Key Features

### GPU-First Paint Engine

- Complete Krita-grade stroke pipeline with stabilizer, weighted smoothing, and sub-pixel spline interpolation.
- Multi-sensor cubic Bézier response curves (Pressure, Speed, Drawing Angle, Tilt Elevation, Azimuth, Distance, Time, Random Jitter).
- Isotropic circular spacing and anisotropic elliptic spacing with chisel orientation angle.
- Continuous airbrush deposition rate (timed dabs when hovering or moving slowly).
- Advanced GPU dab shaders with continuous hardness falloff, procedural paper tooth/grain, and watercolor wet edge fringing.
- Color Smudge & wet painting engine: real-time canvas color pickup, color rate, smudge rate, and forward paint smearing.
- Slint Brush Studio panel with interactive tip geometry sliders, dynamics curves, and professional presets:
  - `Ink Pen` (Crisp inking with pressure stabilizer)
  - `Soft Airbrush` (Gaussian falloff with continuous 50 dabs/s spray)
  - `Chalk / Pencil` (Procedural graphite paper tooth texture)
  - `Calligraphy Chisel` (Flat chisel with anisotropic elliptic spacing)
  - `Watercolor Wet` (Natural wet edge fringing and pigment bleed)
  - `Oil Paint Smudge` (Live canvas color pickup and wet paint smearing)
  - `Eraser` (Clean erasing)
- Multi-layer stack with GPU blending: Normal, Multiply, Screen, Add, and Overlay.
- GPU Eyedropper with 1x1 pixel sampling on Alt+Click or stylus barrel button 1, plus quick palette swatches.
- Native graphic tablet integration (Wayland tablet-v2 / Windows Ink) with pressure calibration curves and tilt.

### 2D Canvas & 3D Viewport Live Sync

- Real-time GPU projection of the 2D canvas composite texture directly onto 3D scene models.
- Sub-millisecond GPU texture updates reflecting brush strokes in full resolution with zero runtime allocation.

### Project Persistence & Interoperability

- OpenRaster (`.ora`) standard archive: Full multi-layer interoperability with Krita, GIMP, and MyPaint (including blend modes, layer opacity, and composite thumbnails).
- Unified `.laminis` portable project archive: Preserves complete 3D scene graph, camera, hierarchy, transforms, and full 2D multi-layer canvas layers in a single package.
- 3D glTF 2.0 / GLB export: Exports 3D models with live-painted textures directly baked into PBR material standards.
- Flattened image export: High-resolution PNG canvas export with optional solid background compositing.
- Editor HUD & shortcuts: Save (`Ctrl+S`), Open (`Ctrl+O`), Export ORA (`Ctrl+Shift+S`), Export GLB (`Ctrl+Shift+E`), and Export PNG (`Ctrl+E`).

## Workspace Layout

- `apps/editor` (`laminis-editor`) -- Desktop application binary entrypoint.
- `apps/editor-shell` (`laminis-editor-shell`) -- Slint desktop UI shell built with Origiri Frameworks.
- `crates/brush` (`laminis-brush`) -- Krita-grade stroke pipeline, stabilizer, spline interpolator, and dynamics.
- `crates/canvas` (`laminis-canvas`) -- GPU-first 2D canvas, dab instancing renderer, scratch buffer, layer stack, and GPU undo.
- `crates/core` (`laminis-core`) -- Mesh/material/texture/transform data types and asset loading.
- `crates/project` (`laminis-project`) -- Project persistence and export: OpenRaster (`.ora`), unified `.laminis` archive, glTF 2.0 / GLB 3D export, and flattened PNG image export.
- `crates/scene` (`laminis-scene`) -- ECS scene graph, camera, and gizmo editing interaction.
- `crates/shell-state` (`laminis-shell-state`) -- Pure Rust shell state, pane layout, and event definitions.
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

