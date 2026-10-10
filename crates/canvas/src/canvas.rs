use crate::composite_pipeline::CompositePipeline;
use crate::dab_pipeline::DabPipeline;
use crate::history::{DirtyAabb, HistoryManager};
use crate::layer::Layer;
use crate::scratch::ScratchBuffer;
use crate::transform::CanvasTransform;
use glam::Vec2;
use laminis_brush::DabInstance;

/// The central 2D GPU-accelerated canvas engine.
pub struct Canvas {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    pub layers: Vec<Layer>,
    pub active_layer_idx: usize,
    pub scratch: ScratchBuffer,
    pub history: HistoryManager,
    pub dab_pipeline: DabPipeline,
    pub composite_pipeline: CompositePipeline,
    pub transform: CanvasTransform,
    /// Tracks in-progress stroke bounding box for undo.
    current_stroke_aabb: Option<[f32; 4]>,
}

impl Canvas {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        display_format: wgpu::TextureFormat,
    ) -> Self {
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let base_layer = Layer::new(device, 1, "Layer 1".into(), width, height, format);

        let scratch = ScratchBuffer::new(device, width, height, format);
        let history = HistoryManager::new(format, 30);
        let dab_pipeline = DabPipeline::new(device, width, height, format);
        let composite_pipeline = CompositePipeline::new(device, display_format, format);
        let transform = CanvasTransform::new(
            Vec2::new(width as f32, height as f32),
            Vec2::new(960.0, 640.0),
        );

        Self {
            width,
            height,
            format,
            layers: vec![base_layer],
            active_layer_idx: 0,
            scratch,
            history,
            dab_pipeline,
            composite_pipeline,
            transform,
            current_stroke_aabb: None,
        }
    }

    pub fn active_layer(&self) -> &Layer {
        &self.layers[self.active_layer_idx]
    }

    pub fn active_layer_mut(&mut self) -> &mut Layer {
        &mut self.layers[self.active_layer_idx]
    }

    /// Renders incoming stroke dabs into the scratch buffer and updates the stroke AABB.
    pub fn render_dabs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dabs: &[DabInstance],
    ) {
        if dabs.is_empty() {
            return;
        }

        for dab in dabs {
            let x0 = dab.position[0] - dab.radius;
            let y0 = dab.position[1] - dab.radius;
            let x1 = dab.position[0] + dab.radius;
            let y1 = dab.position[1] + dab.radius;

            if let Some(ref mut aabb) = self.current_stroke_aabb {
                aabb[0] = aabb[0].min(x0);
                aabb[1] = aabb[1].min(y0);
                aabb[2] = aabb[2].max(x1);
                aabb[3] = aabb[3].max(y1);
            } else {
                self.current_stroke_aabb = Some([x0, y0, x1, y1]);
            }
        }

        self.dab_pipeline.draw(
            device,
            queue,
            encoder,
            &self.scratch.texture_view,
            dabs,
        );
    }

    /// Commits the in-flight stroke from scratch buffer to active layer, backing up undo state.
    pub fn commit_stroke(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        let Some(aabb_raw) = self.current_stroke_aabb.take() else {
            return;
        };

        if let Some(aabb) = DirtyAabb::from_points(
            aabb_raw[0],
            aabb_raw[1],
            aabb_raw[2],
            aabb_raw[3],
            self.width,
            self.height,
        ) {
            let layer = &self.layers[self.active_layer_idx];
            // 1. Backup pre-stroke state for 0ms undo
            self.history.push_pre_stroke(
                device,
                encoder,
                layer.id,
                &layer.texture,
                aabb,
            );

            // 2. Commit scratch buffer into layer
            self.composite_pipeline.commit_scratch(
                device,
                encoder,
                &self.scratch.texture_view,
                &layer.texture_view,
            );

            // 3. Clear scratch buffer for next stroke
            self.scratch.clear(encoder);
        }
    }

    /// Cancels the current in-flight stroke, clearing the scratch buffer.
    pub fn cancel_stroke(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.current_stroke_aabb = None;
        self.scratch.clear(encoder);
    }

    /// Reverts the previous stroke.
    pub fn undo(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) -> bool {
        let layer = &self.layers[self.active_layer_idx];
        self.history.undo(device, encoder, layer.id, &layer.texture)
    }

    /// Redoes the undone stroke.
    pub fn redo(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) -> bool {
        let layer = &self.layers[self.active_layer_idx];
        self.history.redo(device, encoder, layer.id, &layer.texture)
    }

    /// Composites canvas layers and active scratch onto the target screen texture.
    pub fn composite(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        display_view: &wgpu::TextureView,
    ) {
        let active_layer = &self.layers[self.active_layer_idx];
        self.composite_pipeline.draw(
            device,
            queue,
            encoder,
            display_view,
            &active_layer.texture_view,
            &self.scratch.texture_view,
            &self.transform,
        );
    }
}
