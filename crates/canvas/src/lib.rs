//! Laminis 2D GPU-first sparse-tile canvas engine (`256×256` `Rgba16Float` linear + CoW undo).
//!
//! Provides:
//! - Linear/sRGB and IEEE 754 `f16` pixel conversion ([`color`]).
//! - Sparse `256 × 256` `Rgba16Float` GPU tile storage, recycling pool, and CoW grid ([`tile`]).
//! - Tile-aware hardware dab instancing renderer ([`DabPipeline`]).
//! - Sparse scratch buffer supporting normal painting and true transparent erasing ([`ScratchBuffer`], [`StrokeBlendMode`]).
//! - Shader-based linear layer blending, dithered sRGB presentation, and GPU brush cursor ([`CompositePipeline`]).
//! - Zero-copy Copy-on-Write Undo/Redo ([`HistoryManager`]).
//! - 2D viewport transform with pan, zoom, rotation, and mirror flips ([`CanvasTransform`]).

pub mod canvas;
pub mod color;
pub mod composite_pipeline;
pub mod dab_pipeline;
pub mod history;
pub mod layer;
pub mod scratch;
pub mod smudge;
pub mod tile;
pub mod transform;

pub use canvas::Canvas;
pub use composite_pipeline::{CanvasBackground, CompositePipeline, CursorOverlay};
pub use dab_pipeline::DabPipeline;
pub use history::HistoryManager;
pub use layer::{BlendMode, Layer, LayerMetadata};
pub use scratch::{ScratchBuffer, StrokeBlendMode};
pub use smudge::ColorSmudgeEngine;
pub use tile::{SparseTileGrid, TILE_FORMAT, TILE_SIZE, TileCoord, TilePool, TileTexture};
pub use transform::CanvasTransform;
