//! Hardcoded cube geometry: 8 corners expanded into 36 flat-shaded vertices
//! (6 faces x 2 triangles x 3 vertices, no index buffer -- origami-viewport's
//! `create_instance_buffer` only supports `VERTEX_BUFFER` usage).
//!
//! Winding is CCW-from-outside here, in local right-handed, Y-up space
//! (verified per-face via the cross-product-matches-outward-normal rule).
//! The renderer's Y-flip for Vulkan clip space mirrors that to CW on screen,
//! so the pipeline culls with `front_face: CLOCKWISE`.

pub type LocalVertex = ([f32; 3], [f32; 3]);

const P0: [f32; 3] = [-1.0, -1.0, 1.0];
const P1: [f32; 3] = [1.0, -1.0, 1.0];
const P2: [f32; 3] = [1.0, 1.0, 1.0];
const P3: [f32; 3] = [-1.0, 1.0, 1.0];
const P4: [f32; 3] = [-1.0, -1.0, -1.0];
const P5: [f32; 3] = [1.0, -1.0, -1.0];
const P6: [f32; 3] = [1.0, 1.0, -1.0];
const P7: [f32; 3] = [-1.0, 1.0, -1.0];

const RED: [f32; 3] = [1.0, 0.0, 0.0];
const GREEN: [f32; 3] = [0.0, 1.0, 0.0];
const BLUE: [f32; 3] = [0.0, 0.0, 1.0];
const YELLOW: [f32; 3] = [1.0, 1.0, 0.0];
const MAGENTA: [f32; 3] = [1.0, 0.0, 1.0];
const CYAN: [f32; 3] = [0.0, 1.0, 1.0];

/// 36 (position, color) pairs, CCW-from-outside winding, right-handed Y-up.
pub const LOCAL_CUBE_VERTICES: [LocalVertex; 36] = [
    // Front (+Z), red
    (P0, RED), (P1, RED), (P2, RED),
    (P0, RED), (P2, RED), (P3, RED),
    // Back (-Z), green
    (P4, GREEN), (P6, GREEN), (P5, GREEN),
    (P4, GREEN), (P7, GREEN), (P6, GREEN),
    // Right (+X), blue
    (P1, BLUE), (P6, BLUE), (P2, BLUE),
    (P1, BLUE), (P5, BLUE), (P6, BLUE),
    // Left (-X), yellow
    (P0, YELLOW), (P7, YELLOW), (P4, YELLOW),
    (P0, YELLOW), (P3, YELLOW), (P7, YELLOW),
    // Top (+Y), magenta
    (P3, MAGENTA), (P2, MAGENTA), (P6, MAGENTA),
    (P3, MAGENTA), (P6, MAGENTA), (P7, MAGENTA),
    // Bottom (-Y), cyan
    (P0, CYAN), (P5, CYAN), (P1, CYAN),
    (P0, CYAN), (P4, CYAN), (P5, CYAN),
];

/// GPU-facing vertex: `position` is already clip-space (Y-flipped for
/// Vulkan, perspective-divided, `w` fixed at 1) by the time it reaches here.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CubeVertex {
    pub position: [f32; 4],
    pub color: [f32; 3],
}
