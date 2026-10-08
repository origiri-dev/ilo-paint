//! Local-space mesh geometry. Hardcoded cube for now (no file loading yet).
//!
//! 36 flat-shaded vertices (6 faces x 2 triangles x 3 vertices, no index
//! buffer -- `origami-viewport`'s `create_instance_buffer` only supports
//! `VERTEX_BUFFER` usage). Winding is CCW-from-outside here, in right-
//! handed, Y-up local space (verified per-face via the cross-product-
//! matches-outward-normal rule); the renderer flips that to CW on screen
//! to match Vulkan's Y-down clip space (see `rafgra-viewport`).

/// A local-space, triangle-list vertex: flat position + flat color, no
/// normals/UVs yet (no lighting or texturing). `#[repr(C)]` because this is
/// also the exact GPU vertex upload format now (the renderer no longer
/// transforms vertices on the CPU -- see `rafgra-viewport`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vertex {
    pub position: [f32; 3],
    pub color: [f32; 3],
}

/// A renderable mesh: just a flat vertex list, interpreted as a triangle list.
#[derive(Clone)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
}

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

const LOCAL_CUBE: [([f32; 3], [f32; 3]); 36] = [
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

impl Mesh {
    pub fn cube() -> Self {
        let vertices = LOCAL_CUBE
            .into_iter()
            .map(|(position, color)| Vertex { position, color })
            .collect();
        Self { vertices }
    }
}
