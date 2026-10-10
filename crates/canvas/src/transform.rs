use glam::{Mat4, Vec2, Vec3};

/// 2D Canvas viewport transform handling pan, zoom, and rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanvasTransform {
    /// Canvas logical size in pixels (e.g. 2048 x 2048).
    pub canvas_size: Vec2,
    /// Screen viewport size in pixels (e.g. 960 x 640).
    pub viewport_size: Vec2,
    /// Pan offset in screen pixels relative to center.
    pub pan: Vec2,
    /// Zoom scale factor (1.0 = 100%).
    pub zoom: f32,
    /// Rotation in radians.
    pub rotation: f32,
}

impl CanvasTransform {
    pub fn new(canvas_size: Vec2, viewport_size: Vec2) -> Self {
        Self {
            canvas_size,
            viewport_size,
            pan: Vec2::ZERO,
            zoom: 1.0,
            rotation: 0.0,
        }
    }

    /// Fits the entire canvas comfortably inside the current viewport size.
    pub fn fit_to_viewport(&mut self) {
        if self.canvas_size.x <= 0.0 || self.canvas_size.y <= 0.0 {
            return;
        }
        let scale_x = (self.viewport_size.x * 0.9) / self.canvas_size.x;
        let scale_y = (self.viewport_size.y * 0.9) / self.canvas_size.y;
        self.zoom = scale_x.min(scale_y).clamp(0.01, 10.0);
        self.pan = Vec2::ZERO;
        self.rotation = 0.0;
    }

    /// Converts a screen pixel position `[0..width, 0..height]` into canvas pixel coordinates `[0..W, 0..H]`.
    pub fn screen_to_canvas(&self, screen_pos: Vec2) -> Vec2 {
        let view_center = self.viewport_size * 0.5 + self.pan;
        let rel_screen = screen_pos - view_center;

        // Un-rotate and un-scale
        let cos_r = (-self.rotation).cos();
        let sin_r = (-self.rotation).sin();
        let unrotated = Vec2::new(
            rel_screen.x * cos_r - rel_screen.y * sin_r,
            rel_screen.x * sin_r + rel_screen.y * cos_r,
        );

        let canvas_center = self.canvas_size * 0.5;
        (unrotated / self.zoom) + canvas_center
    }

    /// Converts a canvas pixel coordinate `[0..W, 0..H]` into screen pixel position `[0..width, 0..height]`.
    pub fn canvas_to_screen(&self, canvas_pos: Vec2) -> Vec2 {
        let canvas_center = self.canvas_size * 0.5;
        let rel_canvas = (canvas_pos - canvas_center) * self.zoom;

        let cos_r = self.rotation.cos();
        let sin_r = self.rotation.sin();
        let rotated = Vec2::new(
            rel_canvas.x * cos_r - rel_canvas.y * sin_r,
            rel_canvas.x * sin_r + rel_canvas.y * cos_r,
        );

        let view_center = self.viewport_size * 0.5 + self.pan;
        rotated + view_center
    }

    /// Matrix mapping canvas pixel coordinates `[0..W, 0..H, 0.0, 1.0]` into NDC clip space `[-1..1, -1..1]`.
    pub fn view_projection_matrix(&self) -> Mat4 {
        let (vw, vh) = (self.viewport_size.x.max(1.0), self.viewport_size.y.max(1.0));
        // Screen pixels to NDC: (x / vw * 2 - 1, 1 - y / vh * 2)
        // Orthographic projection matching screen pixels: [0..vw, 0..vh] -> NDC
        #[allow(deprecated)]
        let ortho = Mat4::orthographic_rh(0.0, vw, vh, 0.0, -1.0, 1.0);

        let view_center = self.viewport_size * 0.5 + self.pan;
        let canvas_center = self.canvas_size * 0.5;

        let transform = Mat4::from_translation(Vec3::new(view_center.x, view_center.y, 0.0))
            * Mat4::from_rotation_z(self.rotation)
            * Mat4::from_scale(Vec3::new(self.zoom, self.zoom, 1.0))
            * Mat4::from_translation(Vec3::new(-canvas_center.x, -canvas_center.y, 0.0));

        ortho * transform
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_screen_to_canvas_roundtrip() {
        let transform = CanvasTransform {
            canvas_size: Vec2::new(2048.0, 2048.0),
            viewport_size: Vec2::new(960.0, 640.0),
            pan: Vec2::new(50.0, -30.0),
            zoom: 1.5,
            rotation: 0.25,
        };

        let orig_canvas = Vec2::new(500.0, 750.0);
        let screen = transform.canvas_to_screen(orig_canvas);
        let back_canvas = transform.screen_to_canvas(screen);

        assert!((orig_canvas.x - back_canvas.x).abs() < 1e-3);
        assert!((orig_canvas.y - back_canvas.y).abs() < 1e-3);
    }
}
