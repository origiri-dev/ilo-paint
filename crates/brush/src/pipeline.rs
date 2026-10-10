use crate::dab::DabInstance;
use crate::input::StrokeInput;
use crate::settings::BrushSettings;
use crate::smoother::StrokeSmoother;
use crate::spline::{SampledDabPoint, SplineInterpolator};

/// The high-level Krita-inspired stroke pipeline that converts raw input events into dab instances.
#[derive(Clone, Debug)]
pub struct StrokePipeline {
    settings: BrushSettings,
    smoother: StrokeSmoother,
    interpolator: SplineInterpolator,
    active: bool,
}

impl Default for StrokePipeline {
    fn default() -> Self {
        Self::new(BrushSettings::default())
    }
}

impl StrokePipeline {
    pub fn new(settings: BrushSettings) -> Self {
        let smoother = StrokeSmoother::new(settings.smoothing);
        let interpolator = SplineInterpolator::new();
        Self {
            settings,
            smoother,
            interpolator,
            active: false,
        }
    }

    /// Updates brush settings.
    pub fn set_settings(&mut self, settings: BrushSettings) {
        self.smoother = StrokeSmoother::new(settings.smoothing);
        self.settings = settings;
    }

    pub fn settings(&self) -> &BrushSettings {
        &self.settings
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Begins a new stroke with the initial down event.
    pub fn start(&mut self, input: StrokeInput) -> Vec<DabInstance> {
        self.active = true;
        self.smoother.reset();
        self.interpolator.reset();

        let smoothed = self.smoother.push(input);
        let spacing = self.settings.spacing_pixels();
        let sampled = self.interpolator.push(smoothed, spacing);

        self.convert_to_dabs(&sampled)
    }

    /// Feeds a drag/move event into the stroke pipeline.
    pub fn push(&mut self, input: StrokeInput) -> Vec<DabInstance> {
        if !self.active {
            return Vec::new();
        }

        let smoothed = self.smoother.push(input);
        let spacing = self.settings.spacing_pixels();
        let sampled = self.interpolator.push(smoothed, spacing);

        self.convert_to_dabs(&sampled)
    }

    /// Ends the stroke with the final up event, catching up any stabilizer lag.
    pub fn finish(&mut self, final_input: StrokeInput) -> Vec<DabInstance> {
        if !self.active {
            return Vec::new();
        }
        self.active = false;

        let mut dabs = Vec::new();
        let spacing = self.settings.spacing_pixels();

        // Flush any lag in the smoother
        let flush_points = self.smoother.finish(final_input);
        for pt in flush_points {
            let sampled = self.interpolator.push(pt, spacing);
            dabs.extend(self.convert_to_dabs(&sampled));
        }

        dabs
    }

    /// Cancels the current stroke without catching up.
    pub fn cancel(&mut self) {
        self.active = false;
        self.smoother.reset();
        self.interpolator.reset();
    }

    fn convert_to_dabs(&self, sampled: &[SampledDabPoint]) -> Vec<DabInstance> {
        sampled
            .iter()
            .map(|pt| {
                let radius = self.settings.dynamics.compute_radius(self.settings.radius, pt.pressure);
                let opacity = self.settings.dynamics.compute_opacity(self.settings.color[3], pt.pressure);
                let mut color = self.settings.color;
                color[3] = opacity;

                DabInstance::new(
                    [pt.pos.x, pt.pos.y],
                    radius,
                    self.settings.hardness,
                    color,
                    pt.angle,
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use glam::Vec2;

    #[test]
    fn test_pipeline_lifecycle() {
        let mut pipeline = StrokePipeline::new(BrushSettings {
            radius: 10.0,
            spacing_ratio: 0.2, // 4px spacing
            ..Default::default()
        });

        let p0 = StrokeInput::new(Vec2::new(0.0, 0.0), 1.0, Duration::ZERO);
        let dabs0 = pipeline.start(p0);
        assert!(!dabs0.is_empty());
        assert!(pipeline.is_active());

        let p1 = StrokeInput::new(Vec2::new(20.0, 0.0), 1.0, Duration::from_millis(16));
        let dabs1 = pipeline.push(p1);
        assert!(!dabs1.is_empty());

        let p2 = StrokeInput::new(Vec2::new(40.0, 0.0), 1.0, Duration::from_millis(32));
        let dabs2 = pipeline.finish(p2);
        assert!(!pipeline.is_active());
        assert!(!dabs2.is_empty());
    }
}
