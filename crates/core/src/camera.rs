use glam::{Mat4, Vec3};

/// A simple look-at camera (no controls yet -- orbit/pan/zoom are a follow-up).
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y_radians: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            eye: Vec3::new(0.0, 3.5, 10.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_radians: 50.0_f32.to_radians(),
            near: 0.1,
            far: 100.0,
        }
    }
}

impl Camera {
    pub fn view_matrix(&self) -> Mat4 {
        glam::camera::rh::view::look_at_mat4(self.eye, self.target, self.up)
    }

    /// `proj::vulkan::perspective` outputs Y-down NDC directly, matching
    /// Vulkan's clip space -- no separate Y-flip needed downstream.
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        glam::camera::rh::proj::vulkan::perspective(self.fov_y_radians, aspect, self.near, self.far)
    }
}
