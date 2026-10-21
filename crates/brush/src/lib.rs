//! Laminis brush and stroke engine.
//!
//! Inspired by Krita's multi-stage stroke pipeline, this crate provides:
//! - Raw event ingestion with pressure, tilt, and timestamps ([`StrokeInput`]).
//! - Multi-level stroke smoothing and physics-based stabilizers ([`StrokeSmoother`], [`SmoothingMode`]).
//! - Uniform distance-based Catmull-Rom spline interpolation ([`SplineInterpolator`]).
//! - Dynamics curves for pressure-sensitive sizing and opacity ([`BrushDynamics`], [`DynamicsCurve`]).
//! - High-level pipeline converting input events into GPU-ready dab instances ([`StrokePipeline`], [`DabInstance`]).

pub mod curve;
pub mod dab;
pub mod dynamic;
pub mod dynamics;
pub mod input;
pub mod pipeline;
pub mod presets;
pub mod sensor;
pub mod settings;
pub mod smoother;
pub mod spacing;
pub mod spline;

pub use curve::BezierCurve;
pub use dab::DabInstance;
pub use dynamic::{DynamicChannel, DynamicSetting};
pub use dynamics::{BrushDynamics, CurvePoint, DynamicsCurve};
pub use input::StrokeInput;
pub use pipeline::StrokePipeline;
pub use presets::BrushPreset;
pub use sensor::{SensorKind, SensorSnapshot, SensorTracker};
pub use settings::BrushSettings;
pub use smoother::{SmoothingMode, StrokeSmoother};
pub use spacing::{SpacingAccumulator, SpacingInfo};
pub use spline::{SampledDabPoint, SplineInterpolator, SplineSubStep};

