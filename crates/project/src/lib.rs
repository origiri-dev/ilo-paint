//! Laminis project persistence and export crate.
//!
//! Provides:
//! - OpenRaster (`.ora`) multi-layer image save and load for Krita/GIMP interoperability ([`ora`]).
//! - Unified `.laminis` project archive packing 3D scenes and 2D canvas layers ([`laminis_proj`]).
//! - glTF 2.0 / GLB 3D model export with live-painted textures ([`gltf_export`]).
//! - Flattened image export to PNG ([`image_export`]).

pub mod error;
pub mod gltf_export;
pub mod image_export;
pub mod laminis_proj;
pub mod ora;

pub use error::ProjectError;
pub use gltf_export::{GltfExportOptions, export_mesh_to_glb, export_mesh_to_glb_file};
pub use image_export::{ImageExportOptions, export_canvas_to_png, export_canvas_to_png_file};
pub use laminis_proj::{
    LaminisProject, ProjectCamera, ProjectCanvasMeta, ProjectEntity, ProjectManifest,
    ProjectTransform, load_laminis_project, load_project_from_file, save_laminis_project,
    save_project_to_file,
};
pub use ora::{
    OraDocument, OraLayer, canvas_to_ora_document, load_ora, load_ora_from_reader,
    load_ora_into_canvas, save_ora, save_ora_to_writer,
};
