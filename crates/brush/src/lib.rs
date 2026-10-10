//! Laminis brush and stroke engine.
//!
//! Inspired by Krita's multi-stage stroke pipeline, this crate provides:
//! - Raw event ingestion with pressure, tilt, and timestamps ([`StrokeInput`]).
//! - Multi-level stroke smoothing and physics-based stabilizers ([`StrokeSmoother`], [`SmoothingMode`]).
//! - Uniform distance-based Catmull-Rom spline interpolation ([`SplineInterpolator`]).
//! - Dynamics curves for pressure-sensitive sizing and opacity ([`BrushDynamics`], [`DynamicsCurve`]).
//! - High-level pipeline converting input events into GPU-ready dab instances ([`StrokePipeline`], [`DabInstance`]).

pub mod dab;
pub mod dynamics;
pub mod input;
pub mod pipeline;
pub mod settings;
pub mod smoother;
pub mod spline;

pub use dab::DabInstance;
pub use dynamics::{BrushDynamics, CurvePoint, DynamicsCurve};
pub use input::StrokeInput;
pub use pipeline::StrokePipeline;
pub use settings::BrushSettings;
pub use smoother::{SmoothingMode, StrokeSmoother};
pub use spline::{SampledDabPoint, SplineInterpolator};
