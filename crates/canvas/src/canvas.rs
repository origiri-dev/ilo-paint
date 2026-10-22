use crate::composite_pipeline::CompositePipeline;
use crate::dab_pipeline::DabPipeline;
use crate::history::{DirtyAabb, HistoryManager};
use crate::layer::{BlendMode, Layer, LayerMetadata};
use crate::scratch::ScratchBuffer;
use crate::smudge::ColorSmudgeEngine;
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
    pub next_layer_id: u32,
    pub scratch: ScratchBuffer,
    pub composite_texture: wgpu::Texture,
    pub composite_texture_view: wgpu::TextureView,
    pub history: HistoryManager,
    pub dab_pipeline: DabPipeline,
    pub composite_pipeline: CompositePipeline,
    pub transform: CanvasTransform,
    pub smudge_engine: ColorSmudgeEngine,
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

        let composite_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Canvas Composite Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let composite_texture_view =
            composite_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let scratch = ScratchBuffer::new(device, width, height, format);
        let history = HistoryManager::new(format, 30);
        let dab_pipeline = DabPipeline::new(device, width, height, format);
        let composite_pipeline = CompositePipeline::new(device, display_format, format);
        let transform = CanvasTransform::new(
            Vec2::new(width as f32, height as f32),
            Vec2::new(960.0, 640.0),
        );

        let smudge_engine = ColorSmudgeEngine::new(width, height);

        Self {
            width,
            height,
            format,
            layers: vec![base_layer],
            active_layer_idx: 0,
            next_layer_id: 2,
            scratch,
            composite_texture,
            composite_texture_view,
            history,
            dab_pipeline,
            composite_pipeline,
            transform,
            smudge_engine,
            current_stroke_aabb: None,
        }
    }

    pub fn active_layer(&self) -> &Layer {
        &self.layers[self.active_layer_idx]
    }

    pub fn active_layer_mut(&mut self) -> &mut Layer {
        &mut self.layers[self.active_layer_idx]
    }

    pub fn add_layer(&mut self, device: &wgpu::Device, name: &str) -> u32 {
        let id = self.next_layer_id;
        self.next_layer_id += 1;
        let layer = Layer::new(
            device,
            id,
            name.to_string(),
            self.width,
            self.height,
            self.format,
        );
        let insert_idx = (self.active_layer_idx + 1).min(self.layers.len());
        self.layers.insert(insert_idx, layer);
        self.active_layer_idx = insert_idx;
        id
    }

    pub fn remove_layer(&mut self, index: usize) -> bool {
        if self.layers.len() <= 1 || index >= self.layers.len() {
            return false;
        }
        self.layers.remove(index);
        if self.active_layer_idx >= self.layers.len() {
            self.active_layer_idx = self.layers.len() - 1;
        }
        true
    }

    pub fn select_layer(&mut self, index: usize) {
        if index < self.layers.len() {
            self.active_layer_idx = index;
        }
    }

    pub fn set_layer_visibility(&mut self, index: usize, visible: bool) {
        if let Some(layer) = self.layers.get_mut(index) {
            layer.visible = visible;
        }
    }

    pub fn set_layer_opacity(&mut self, index: usize, opacity: f32) {
        if let Some(layer) = self.layers.get_mut(index) {
            layer.opacity = opacity.clamp(0.0, 1.0);
        }
    }

    pub fn set_layer_blend_mode(&mut self, index: usize, mode: BlendMode) {
        if let Some(layer) = self.layers.get_mut(index) {
            layer.blend_mode = mode;
        }
    }

    pub fn layers_metadata(&self) -> Vec<LayerMetadata> {
        self.layers.iter().map(|l| l.metadata()).collect()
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

            self.smudge_engine.stamp_shadow(dab);
        }

        self.dab_pipeline.draw(
            device,
            queue,
            encoder,
            &self.scratch.texture_view,
            dabs,
        );
    }

    /// Renders incoming stroke dabs with real-time canvas color pickup and smudge blending.
    pub fn render_dabs_with_smudge(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dabs: &[DabInstance],
        smudge_rate: f32,
        color_rate: f32,
    ) {
        if dabs.is_empty() {
            return;
        }

        if smudge_rate <= 0.0 && color_rate >= 1.0 {
            self.render_dabs(device, queue, encoder, dabs);
            return;
        }

        let mut blended_dabs = dabs.to_vec();
        for dab in &mut blended_dabs {
            self.smudge_engine.blend_dab(dab, smudge_rate, color_rate);
        }

        self.render_dabs(device, queue, encoder, &blended_dabs);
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
        // 1. Clear intermediate composite texture
        {
            let _clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Clear Composite Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.composite_texture_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }

        // 2. Blend each visible layer (and scratch on active layer) into composite_texture
        for (i, layer) in self.layers.iter().enumerate() {
            if !layer.visible || layer.opacity <= 0.001 {
                continue;
            }
            let is_active = i == self.active_layer_idx;
            self.composite_pipeline.blend_layer(
                device,
                queue,
                encoder,
                &self.composite_texture_view,
                layer,
                &self.scratch.texture_view,
                is_active,
            );
        }

        // 3. Present composite_texture onto display_view
        self.composite_pipeline.draw_composite(
            device,
            queue,
            encoder,
            display_view,
            &self.composite_texture_view,
            &self.transform,
        );
    }

    /// Samples the 1x1 RGBA8 color at the given canvas coordinate using GPU readback.
    pub fn sample_color_at(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pos: Vec2,
    ) -> [f32; 4] {
        let x = (pos.x.round() as u32).min(self.width.saturating_sub(1));
        let y = (pos.y.round() as u32).min(self.height.saturating_sub(1));

        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Eyedropper Readback Buffer"),
            size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Eyedropper Readback Encoder"),
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.composite_texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );

        queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        device.poll(wgpu::PollType::wait_indefinitely()).ok();

        if let Ok(Ok(())) = rx.recv() {
            if let Ok(view) = slice.get_mapped_range() {
                let r = view[0] as f32 / 255.0;
                let g = view[1] as f32 / 255.0;
                let b = view[2] as f32 / 255.0;
                let a = view[3] as f32 / 255.0;
                drop(view);
                staging_buf.unmap();
                return [r, g, b, a];
            }
        }
        [0.0, 0.0, 0.0, 0.0]
    }

    /// Exports the full composite canvas pixels as an RGBA8 buffer for 3D live sync.
    pub fn export_preview_pixels(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Vec<u8> {
        let bytes_per_row = (self.width * 4 + 255) & !255;
        let total_bytes = (bytes_per_row * self.height) as u64;

        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Canvas Preview Export Buffer"),
            size: total_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Canvas Preview Export Encoder"),
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.composite_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        device.poll(wgpu::PollType::wait_indefinitely()).ok();

        if let Ok(Ok(())) = rx.recv() {
            if let Ok(view) = slice.get_mapped_range() {
                let tight_row_bytes = (self.width * 4) as usize;
                let mut out = Vec::with_capacity(tight_row_bytes * self.height as usize);
                for y in 0..self.height as usize {
                    let row_start = y * bytes_per_row as usize;
                    out.extend_from_slice(&view[row_start..row_start + tight_row_bytes]);
                }
                drop(view);
                staging_buf.unmap();
                return out;
            }
        }
        vec![0; (self.width * self.height * 4) as usize]
    }

    /// Reads raw RGBA8 pixels from an individual layer's texture.
    pub fn read_layer_pixels(
        &self,
        layer_idx: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Vec<u8> {
        if layer_idx >= self.layers.len() {
            return vec![0; (self.width * self.height * 4) as usize];
        }
        let layer = &self.layers[layer_idx];
        let bytes_per_row = (self.width * 4 + 255) & !255;
        let total_bytes = (bytes_per_row * self.height) as u64;

        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Layer Read Buffer"),
            size: total_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Layer Read Encoder"),
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &layer.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        device.poll(wgpu::PollType::wait_indefinitely()).ok();

        if let Ok(Ok(())) = rx.recv() {
            if let Ok(view) = slice.get_mapped_range() {
                let tight_row_bytes = (self.width * 4) as usize;
                let mut out = Vec::with_capacity(tight_row_bytes * self.height as usize);
                for y in 0..self.height as usize {
                    let row_start = y * bytes_per_row as usize;
                    out.extend_from_slice(&view[row_start..row_start + tight_row_bytes]);
                }
                drop(view);
                staging_buf.unmap();
                return out;
            }
        }
        vec![0; (self.width * self.height * 4) as usize]
    }

    /// Uploads raw RGBA8 pixels into an individual layer's texture.
    pub fn write_layer_pixels(
        &mut self,
        layer_idx: usize,
        queue: &wgpu::Queue,
        rgba_data: &[u8],
    ) {
        if layer_idx >= self.layers.len() {
            return;
        }
        let layer = &self.layers[layer_idx];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &layer.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 4),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
    }
}
