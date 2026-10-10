use crate::dynamics::BrushDynamics;
use crate::smoother::SmoothingMode;

/// Comprehensive settings defining a brush's behavior and stamp parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct BrushSettings {
    /// Nominal radius of the brush in canvas pixels.
    pub radius: f32,
    /// Base RGBA color (straight, 0.0 to 1.0).
    pub color: [f32; 4],
    /// Edge hardness from 0.0 (fully soft/feathered) to 1.0 (hard-edged).
    pub hardness: f32,
    /// Spacing between dabs as a fraction of diameter (e.g. 0.15 = 15% of diameter).
    pub spacing_ratio: f32,
    /// Dynamic property curves (pressure response).
    pub dynamics: BrushDynamics,
    /// Stroke smoothing and stabilizer configuration.
    pub smoothing: SmoothingMode,
}

impl Default for BrushSettings {
    fn default() -> Self {
        Self {
            radius: 16.0,
            color: [0.0, 0.0, 0.0, 1.0], // default black
            hardness: 0.8,
            spacing_ratio: 0.12,
            dynamics: BrushDynamics::default(),
            smoothing: SmoothingMode::Weighted { factor: 0.35 },
        }
    }
}

impl BrushSettings {
    /// Computes the step spacing in pixels for dab generation.
    pub fn spacing_pixels(&self) -> f32 {
        (self.radius * 2.0 * self.spacing_ratio).max(1.0)
    }
}
