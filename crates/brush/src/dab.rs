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
    /// Tip shape mode: 0.0 = Round SDF, 1.0 = Pencil Grain, 2.0 = Soft Gaussian, 3.0 = Calligraphy Flat.
    pub tip_mode: f32,
    /// Aspect ratio (1.0 = circular, >1.0 = flat chisel).
    pub aspect_ratio: f32,
    /// Procedural grain texture scale.
    pub grain_scale: f32,
    /// Paper tooth grain depth / contrast in [0.0, 1.0].
    pub grain_depth: f32,
    /// Watercolor wet-edge fringe darkness in [0.0, 1.0].
    pub wet_edge: f32,
    /// Reserved padding ensuring 16-byte GPU alignment (64 bytes total).
    pub _padding: [f32; 2],
}

impl DabInstance {
    pub fn new(
        position: [f32; 2],
        radius: f32,
        hardness: f32,
        color: [f32; 4],
        rotation: f32,
        tip_mode: f32,
        aspect_ratio: f32,
        grain_scale: f32,
        grain_depth: f32,
        wet_edge: f32,
    ) -> Self {
        Self {
            position,
            radius,
            hardness,
            color,
            rotation,
            tip_mode,
            aspect_ratio,
            grain_scale,
            grain_depth,
            wet_edge,
            _padding: [0.0; 2],
        }
    }
}
