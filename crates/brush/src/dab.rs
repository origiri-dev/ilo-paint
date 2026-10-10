/// A single stamped dab instance, formatted for GPU instanced rendering.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DabInstance {
    /// Canvas center position `[x, y]` in canvas pixels.
    pub position: [f32; 2],
    /// Radius of the dab in canvas pixels.
    pub radius: f32,
    /// Hardness of the edge in `[0.0, 1.0]`. 1.0 is sharp, 0.0 is Gaussian-like soft.
    pub hardness: f32,
    /// Straight RGBA color with opacity pre-multiplied or straight depending on shader.
    pub color: [f32; 4],
    /// Rotation angle in radians.
    pub rotation: f32,
    /// Reserved padding for 16-byte alignment.
    pub _padding: [f32; 3],
}

impl DabInstance {
    pub fn new(position: [f32; 2], radius: f32, hardness: f32, color: [f32; 4], rotation: f32) -> Self {
        Self {
            position,
            radius,
            hardness,
            color,
            rotation,
            _padding: [0.0; 3],
        }
    }
}
