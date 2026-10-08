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

    /// Loads the first primitive of the first mesh in a glTF (`.gltf`/
    /// `.glb`) file: positions only, expanded into a flat triangle list
    /// (no index buffer here -- see the module doc), and the primitive's
    /// material `baseColorFactor` applied as every vertex's flat color
    /// (alpha dropped). No normals/UVs/textures, and no PBR shading --
    /// the renderer is still unlit single-color-per-vertex; see
    /// `rafgra-viewport`. Errors (rather than guesses) on anything this
    /// can't represent yet: no mesh, or a primitive that isn't a
    /// triangle list.
    pub fn load_gltf(path: impl AsRef<std::path::Path>) -> anyhow::Result<Self> {
        let (document, buffers, _images) = gltf::import(path)?;

        let mesh = document
            .meshes()
            .next()
            .ok_or_else(|| anyhow::anyhow!("glTF file has no meshes"))?;
        let primitive = mesh
            .primitives()
            .next()
            .ok_or_else(|| anyhow::anyhow!("glTF mesh has no primitives"))?;

        if primitive.mode() != gltf::mesh::Mode::Triangles {
            anyhow::bail!(
                "glTF primitive mode {:?} is not supported, only Triangles",
                primitive.mode()
            );
        }

        let color = primitive.material().pbr_metallic_roughness().base_color_factor();
        let color = [color[0], color[1], color[2]];

        let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(|data| data.0.as_slice()));
        let positions: Vec<[f32; 3]> = reader
            .read_positions()
            .ok_or_else(|| anyhow::anyhow!("glTF primitive has no POSITION attribute"))?
            .collect();

        let vertices = match reader.read_indices() {
            Some(indices) => indices
                .into_u32()
                .map(|i| Vertex {
                    position: positions[i as usize],
                    color,
                })
                .collect(),
            None => positions
                .into_iter()
                .map(|position| Vertex { position, color })
                .collect(),
        };

        Ok(Self { vertices })
    }
}
