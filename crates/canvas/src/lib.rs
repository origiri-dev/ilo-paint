//! Laminis 2D GPU-first canvas engine.
//!
//! Provides:
//! - Hardware-accelerated dab instancing renderer ([`DabPipeline`]).
//! - Scratch buffer accumulation for natural multi-dab opacity ([`ScratchBuffer`]).
//! - Multi-layer stack with composite blending ([`Layer`], [`CompositePipeline`]).
//! - Zero-latency hardware texture copy Undo/Redo ([`HistoryManager`]).
//! - 2D canvas viewport transformation ([`CanvasTransform`]).
//! - Central canvas orchestrator ([`Canvas`]).

pub mod canvas;
pub mod composite_pipeline;
pub mod dab_pipeline;
pub mod history;
pub mod layer;
pub mod scratch;
pub mod smudge;
pub mod transform;

pub use canvas::Canvas;
pub use composite_pipeline::CompositePipeline;
pub use dab_pipeline::DabPipeline;
pub use history::{DirtyAabb, HistoryManager};
pub use layer::{BlendMode, Layer};
pub use scratch::ScratchBuffer;
pub use smudge::ColorSmudgeEngine;
pub use transform::CanvasTransform;
