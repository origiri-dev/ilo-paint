//! Central 2D GPU-first sparse-tile canvas orchestrator (`256×256` `Rgba16Float` linear + CoW undo).

use std::collections::HashSet;
use std::sync::Arc;

use glam::Vec2;
use laminis_brush::DabInstance;

use crate::color::{
    f16_premul_to_rgba8_srgb, f16_premul_to_srgb_f32, f16_to_f32, linear_to_srgb,
    rgba8_srgb_to_f16_premul,
};
use crate::composite_pipeline::{CanvasBackground, CompositePipeline, CursorOverlay};
use crate::dab_pipeline::DabPipeline;
use crate::history::HistoryManager;
use crate::layer::{BlendMode, Layer, LayerMetadata};
use crate::scratch::{ScratchBuffer, StrokeBlendMode};
use crate::smudge::ColorSmudgeEngine;
use crate::tile::{
    SparseTileGrid, TILE_BYTES_PER_ROW, TILE_FORMAT, TILE_SIZE, TileCoord, TilePool, TileTexture,
    tiles_for_rect,
};
use crate::transform::CanvasTransform;

/// Central 2D GPU-accelerated sparse-tile canvas engine.
///
/// - Internal pixel representation: `256 × 256` sparse `Rgba16Float` linear premultiplied tiles.
/// - Undo/Redo: zero-copy Copy-on-Write (`Arc<TileTexture>`) handle swaps.
/// - Composite cache: only visible dirty tiles are re-blended on each frame.
pub struct Canvas {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    pub layers: Vec<Layer>,
    pub active_layer_idx: usize,
    pub next_layer_id: u32,
    pub scratch: ScratchBuffer,
    pub tile_pool: TilePool,
    pub history: HistoryManager,
    pub dab_pipeline: DabPipeline,
    pub composite_pipeline: CompositePipeline,
    pub transform: CanvasTransform,
    pub background: CanvasBackground,
    pub cursor: CursorOverlay,
    pub smudge_engine: ColorSmudgeEngine,
    /// Cached per-tile composited results across all visible layers (+ active scratch).
    composite_tiles: SparseTileGrid,
    /// Tiles whose cached composite needs recomputation.
    dirty_tiles: HashSet<TileCoord>,
    /// Tiles touched by the active in-flight stroke (for invalidation on cancel/commit).
    active_stroke_tiles: HashSet<TileCoord>,
}

impl Canvas {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        display_format: wgpu::TextureFormat,
    ) -> Self {
        let base_layer = Layer::new(1, "Layer 1".into());
        let tile_pool = TilePool::new(256);
        let history = HistoryManager::new(64);
        let dab_pipeline = DabPipeline::new(device);
        let composite_pipeline = CompositePipeline::new(device, display_format);
        let transform = CanvasTransform::new(
            Vec2::new(width as f32, height as f32),
            Vec2::new(960.0, 640.0),
        );
        let smudge_engine = ColorSmudgeEngine::new(width, height);

        Self {
            width,
            height,
            format: TILE_FORMAT,
            layers: vec![base_layer],
            active_layer_idx: 0,
            next_layer_id: 2,
            scratch: ScratchBuffer::new(),
            tile_pool,
            history,
            dab_pipeline,
            composite_pipeline,
            transform,
            background: CanvasBackground::White,
            cursor: CursorOverlay::default(),
            smudge_engine,
            composite_tiles: SparseTileGrid::new(),
            dirty_tiles: HashSet::new(),
            active_stroke_tiles: HashSet::new(),
        }
    }

    pub fn active_layer(&self) -> &Layer {
        &self.layers[self.active_layer_idx]
    }

    pub fn active_layer_mut(&mut self) -> &mut Layer {
        &mut self.layers[self.active_layer_idx]
    }

    /// Uploads custom/built-in brush tip images and seamless paper grain textures to the GPU dab pipeline.
    pub fn load_brush_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tips: &[laminis_brush::GrayscaleTexture],
        grains: &[laminis_brush::GrayscaleTexture],
    ) {
        self.dab_pipeline.load_textures(device, queue, tips, grains);
    }

    /// Resolves a `BrushTipKind` to its GPU array layer index (`None` for procedural tips).
    pub fn resolve_tip_index(&self, tip: &laminis_brush::BrushTipKind) -> Option<u32> {
        match tip {
            laminis_brush::BrushTipKind::Textured { id } => self.dab_pipeline.tip_index(id),
            _ => None,
        }
    }

    /// Resolves a `PaperGrainKind` to its GPU array layer index (`None` for none/procedural).
    pub fn resolve_grain_index(&self, grain: &laminis_brush::PaperGrainKind) -> Option<u32> {
        match grain {
            laminis_brush::PaperGrainKind::Textured { id } => self.dab_pipeline.grain_index(id),
            _ => None,
        }
    }

    /// Marks every tile currently occupied by any layer or cached composite as dirty.
    pub fn mark_all_occupied_dirty(&mut self) {
        let mut coords: HashSet<TileCoord> = self.composite_tiles.coords().collect();
        for layer in &self.layers {
            coords.extend(layer.tiles.coords());
        }
        coords.extend(self.scratch.tiles.coords());
        self.dirty_tiles.extend(coords);
    }

    /// Marks the given tile coordinates dirty so they will be re-composited on demand.
    pub fn mark_tiles_dirty(&mut self, coords: impl IntoIterator<Item = TileCoord>) {
        self.dirty_tiles.extend(coords);
    }

    /// Adds a new empty sparse layer above the active layer (zero GPU allocations).
    pub fn add_layer(&mut self, _device: &wgpu::Device, name: &str) -> u32 {
        let id = self.next_layer_id;
        self.next_layer_id += 1;
        let layer = Layer::new(id, name.to_string());
        let insert_idx = (self.active_layer_idx + 1).min(self.layers.len());
        self.layers.insert(insert_idx, layer);
        self.active_layer_idx = insert_idx;
        id
    }

    pub fn remove_layer(&mut self, index: usize) -> bool {
        if self.layers.len() <= 1 || index >= self.layers.len() {
            return false;
        }
        let mut removed = self.layers.remove(index);
        let affected: Vec<TileCoord> = removed.tiles.coords().collect();
        removed.clear(&mut self.tile_pool);
        self.mark_tiles_dirty(affected);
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
            if layer.visible != visible {
                layer.visible = visible;
                let coords: Vec<TileCoord> = layer.tiles.coords().collect();
                self.mark_tiles_dirty(coords);
            }
        }
    }

    pub fn set_layer_opacity(&mut self, index: usize, opacity: f32) {
        if let Some(layer) = self.layers.get_mut(index) {
            let clamped = opacity.clamp(0.0, 1.0);
            if (layer.opacity - clamped).abs() > 1e-5 {
                layer.opacity = clamped;
                let coords: Vec<TileCoord> = layer.tiles.coords().collect();
                self.mark_tiles_dirty(coords);
            }
        }
    }

    pub fn set_layer_blend_mode(&mut self, index: usize, mode: BlendMode) {
        if let Some(layer) = self.layers.get_mut(index) {
            if layer.blend_mode != mode {
                layer.blend_mode = mode;
                let coords: Vec<TileCoord> = layer.tiles.coords().collect();
                self.mark_tiles_dirty(coords);
            }
        }
    }

    pub fn layers_metadata(&self) -> Vec<LayerMetadata> {
        self.layers.iter().map(|l| l.metadata()).collect()
    }

    /// Configures the stroke blend mode (`Normal` or `Erase`) at stroke start.
    pub fn begin_stroke(&mut self, mode: StrokeBlendMode) {
        self.scratch.mode = mode;
    }

    /// Renders incoming stroke dabs into the affected sparse scratch tiles.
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

        let mut touched: HashSet<TileCoord> = HashSet::new();
        for dab in dabs {
            let max_r = dab.radius * dab.aspect_ratio.max(1.0) + 2.0;
            let coords = tiles_for_rect(
                dab.position[0] - max_r,
                dab.position[1] - max_r,
                dab.position[0] + max_r,
                dab.position[1] + max_r,
                self.width,
                self.height,
            );
            touched.extend(coords);

            if self.scratch.mode == StrokeBlendMode::Normal {
                self.smudge_engine.stamp_shadow(dab);
            }
        }

        if touched.is_empty() {
            return;
        }

        let mut sorted_coords: Vec<TileCoord> = touched.into_iter().collect();
        sorted_coords.sort_unstable();

        // Ensure writable scratch tiles exist for every touched coordinate
        for &coord in &sorted_coords {
            self.scratch
                .tiles
                .make_writable(coord, device, encoder, &mut self.tile_pool);
            self.active_stroke_tiles.insert(coord);
            self.dirty_tiles.insert(coord);
        }

        let targets: Vec<(TileCoord, &TileTexture)> = sorted_coords
            .iter()
            .filter_map(|&c| self.scratch.tiles.get(c).map(|t| (c, t.as_ref())))
            .collect();

        self.dab_pipeline
            .draw_to_tiles(device, queue, encoder, &targets, dabs);
    }

    /// Renders incoming stroke dabs with real-time canvas color pickup and smudge blending
    /// (bypassed when erasing).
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

        if self.scratch.mode == StrokeBlendMode::Erase
            || (smudge_rate <= 0.0 && color_rate >= 1.0)
        {
            self.render_dabs(device, queue, encoder, dabs);
            return;
        }

        let mut blended_dabs = dabs.to_vec();
        for dab in &mut blended_dabs {
            self.smudge_engine.blend_dab(dab, smudge_rate, color_rate);
        }

        self.render_dabs(device, queue, encoder, &blended_dabs);
    }

    /// Commits the in-flight stroke from sparse scratch tiles into the active layer using
    /// zero-copy CoW history snapshots, then returns scratch tiles to the pool.
    pub fn commit_stroke(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        if self.active_stroke_tiles.is_empty() {
            self.scratch.clear(&mut self.tile_pool);
            return;
        }

        let mut coords: Vec<TileCoord> = self.active_stroke_tiles.drain().collect();
        coords.sort_unstable();

        let mode = self.scratch.mode;
        let layer_id = self.layers[self.active_layer_idx].id;

        // 1. Zero-copy CoW snapshot of pre-stroke tiles into undo history
        let snapshot = self.layers[self.active_layer_idx]
            .tiles
            .snapshot_tiles(&coords);
        self.history
            .push_tiles(layer_id, snapshot, &mut self.tile_pool);

        // 2. Bake each scratch tile into a uniquely owned layer tile
        for &coord in &coords {
            let Some(scratch_tile) = self.scratch.tiles.get(coord) else {
                continue;
            };
            // Erasing an already-empty tile is a no-op
            if mode == StrokeBlendMode::Erase
                && !self.layers[self.active_layer_idx].tiles.contains(coord)
            {
                continue;
            }
            let layer_tile = self.layers[self.active_layer_idx].tiles.make_writable(
                coord,
                device,
                encoder,
                &mut self.tile_pool,
            );
            self.composite_pipeline.commit_scratch_tile(
                device,
                encoder,
                scratch_tile.as_ref(),
                layer_tile.as_ref(),
                mode,
            );
            self.dirty_tiles.insert(coord);
        }

        // 3. Return scratch tiles to the pool
        self.scratch.clear(&mut self.tile_pool);
    }

    /// Cancels the in-flight stroke and returns scratch tiles to the pool.
    pub fn cancel_stroke(&mut self) {
        let coords: Vec<TileCoord> = self.active_stroke_tiles.drain().collect();
        self.dirty_tiles.extend(coords);
        self.scratch.clear(&mut self.tile_pool);
    }

    /// Zero-copy CoW Undo: swaps pre-edit tile handles back into the target layer.
    pub fn undo(&mut self) -> bool {
        if let Some(affected) = self.history.undo(&mut self.layers) {
            self.dirty_tiles.extend(affected);
            true
        } else {
            false
        }
    }

    /// Zero-copy CoW Redo: swaps post-edit tile handles back into the target layer.
    pub fn redo(&mut self) -> bool {
        if let Some(affected) = self.history.redo(&mut self.layers) {
            self.dirty_tiles.extend(affected);
            true
        } else {
            false
        }
    }

    /// Checks whether any visible layer or active scratch has data at `coord`.
    fn tile_has_content(&self, coord: TileCoord) -> bool {
        for (i, layer) in self.layers.iter().enumerate() {
            if !layer.visible || layer.opacity <= 0.001 {
                continue;
            }
            if layer.tiles.contains(coord) {
                return true;
            }
            if i == self.active_layer_idx && self.scratch.tiles.contains(coord) {
                return true;
            }
        }
        false
    }

    /// Re-composites the given tile coordinates into `self.composite_tiles`.
    fn update_composite_tiles(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        coords: &[TileCoord],
    ) {
        if coords.is_empty() {
            return;
        }

        let mut to_blend = Vec::new();
        for &coord in coords {
            self.dirty_tiles.remove(&coord);
            if self.tile_has_content(coord) {
                self.composite_tiles
                    .make_writable(coord, device, encoder, &mut self.tile_pool);
                to_blend.push(coord);
            } else if let Some(old) = self.composite_tiles.remove(coord) {
                self.tile_pool.release(old);
            }
        }

        if to_blend.is_empty() {
            return;
        }

        let targets: Vec<(TileCoord, &TileTexture)> = to_blend
            .iter()
            .filter_map(|&c| self.composite_tiles.get(c).map(|t| (c, t.as_ref())))
            .collect();

        self.composite_pipeline.composite_tiles_batch(
            device,
            queue,
            encoder,
            &targets,
            &self.layers,
            self.active_layer_idx,
            &self.scratch,
        );
    }

    /// Re-composites visible dirty tiles and renders the canvas + brush cursor onto `display_view`.
    pub fn composite(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        display_view: &wgpu::TextureView,
    ) {
        let (min_pt, max_pt) = self.transform.visible_canvas_bounds();
        let visible_coords =
            tiles_for_rect(min_pt.x, min_pt.y, max_pt.x, max_pt.y, self.width, self.height);

        // Only re-composite dirty tiles that are actually visible in the viewport
        let dirty_visible: Vec<TileCoord> = visible_coords
            .iter()
            .copied()
            .filter(|c| self.dirty_tiles.contains(c))
            .collect();
        self.update_composite_tiles(device, queue, encoder, &dirty_visible);

        let visible_tiles: Vec<(TileCoord, &TileTexture)> = visible_coords
            .iter()
            .filter_map(|&c| self.composite_tiles.get(c).map(|t| (c, t.as_ref())))
            .collect();

        let cursor_opt = if self.cursor.visible {
            Some(&self.cursor)
        } else {
            None
        };

        self.composite_pipeline.draw_display(
            device,
            queue,
            encoder,
            display_view,
            &visible_tiles,
            &self.transform,
            self.background,
            cursor_opt,
        );
    }

    /// Renders a GPU-composited full-canvas miniature (without brush cursor) into `thumb_view`
    /// for the Navigator panel. Must be submitted in its own command encoder after `composite()`
    /// so dynamic uniform writes do not overlap.
    pub fn render_thumbnail(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        thumb_view: &wgpu::TextureView,
        thumb_w: u32,
        thumb_h: u32,
    ) {
        if self.width == 0 || self.height == 0 || thumb_w == 0 || thumb_h == 0 {
            return;
        }
        // Flush any dirty tiles across the entire canvas so the miniature is always up to date
        if !self.dirty_tiles.is_empty() {
            let dirty_all: Vec<TileCoord> = self.dirty_tiles.iter().copied().collect();
            self.update_composite_tiles(device, queue, encoder, &dirty_all);
        }

        let all_tiles: Vec<(TileCoord, &TileTexture)> = self
            .composite_tiles
            .iter()
            .map(|(c, t)| (c, t.as_ref()))
            .collect();

        let cw = self.width as f32;
        let ch = self.height as f32;
        let tw = thumb_w as f32;
        let th = thumb_h as f32;
        let scale = (tw / cw).min(th / ch);
        let thumb_transform = CanvasTransform {
            canvas_size: Vec2::new(cw, ch),
            viewport_size: Vec2::new(tw, th),
            pan: Vec2::ZERO,
            zoom: scale,
            rotation: 0.0,
            flip_x: false,
            flip_y: false,
        };

        self.composite_pipeline.draw_display(
            device,
            queue,
            encoder,
            thumb_view,
            &all_tiles,
            &thumb_transform,
            self.background,
            None,
        );
    }

    /// Returns the currently visible canvas region normalized to `[0.0, 1.0]` as `[x, y, w, h]`
    /// for rendering the viewport rectangle inside the Navigator panel.
    pub fn navigator_viewport_rect(&self) -> [f32; 4] {
        let cw = self.width.max(1) as f32;
        let ch = self.height.max(1) as f32;
        let (min_pt, max_pt) = self.transform.visible_canvas_bounds();
        let x0 = (min_pt.x / cw).clamp(0.0, 1.0);
        let y0 = (min_pt.y / ch).clamp(0.0, 1.0);
        let x1 = (max_pt.x / cw).clamp(0.0, 1.0);
        let y1 = (max_pt.y / ch).clamp(0.0, 1.0);
        [x0, y0, (x1 - x0).max(0.02), (y1 - y0).max(0.02)]
    }

    /// Centers the canvas viewport on the normalized canvas coordinate `(norm_x, norm_y) ∈ [0, 1]`.
    pub fn pan_to_normalized(&mut self, norm_x: f32, norm_y: f32) {
        let target_canvas = Vec2::new(
            norm_x.clamp(0.0, 1.0) * self.width as f32,
            norm_y.clamp(0.0, 1.0) * self.height as f32,
        );
        // Compute where target_canvas would appear with pan == ZERO, then shift pan so it lands on viewport center
        let mut zero_pan = self.transform;
        zero_pan.pan = Vec2::ZERO;
        let screen_at_zero = zero_pan.canvas_to_screen(target_canvas);
        let view_center = self.transform.viewport_size * 0.5;
        self.transform.pan = view_center - screen_at_zero;
    }

    /// Samples the displayed sRGB color `[r, g, b, a]` at canvas pixel `pos` (composited over background).
    pub fn sample_color_at(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pos: Vec2,
    ) -> [f32; 4] {
        if self.width == 0 || self.height == 0 {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let x = (pos.x.round() as i64).clamp(0, (self.width - 1) as i64) as u32;
        let y = (pos.y.round() as i64).clamp(0, (self.height - 1) as i64) as u32;
        let coord = TileCoord::from_pixel(x, y);

        if self.dirty_tiles.contains(&coord) {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Eyedropper Tile Update"),
            });
            self.update_composite_tiles(device, queue, &mut enc, &[coord]);
            queue.submit(Some(enc.finish()));
        }

        let bg_lin = self.background.linear_rgb_at(x, y);
        let Some(tile) = self.composite_tiles.get(coord) else {
            return [
                linear_to_srgb(bg_lin[0]),
                linear_to_srgb(bg_lin[1]),
                linear_to_srgb(bg_lin[2]),
                1.0,
            ];
        };

        let local_x = x % TILE_SIZE;
        let local_y = y % TILE_SIZE;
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
                texture: &tile.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: local_x,
                    y: local_y,
                    z: 0,
                },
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
                let f16_px = [
                    u16::from_le_bytes([view[0], view[1]]),
                    u16::from_le_bytes([view[2], view[3]]),
                    u16::from_le_bytes([view[4], view[5]]),
                    u16::from_le_bytes([view[6], view[7]]),
                ];
                drop(view);
                staging_buf.unmap();

                let a = f16_to_f32(f16_px[3]).clamp(0.0, 1.0);
                let lr = f16_to_f32(f16_px[0]) + bg_lin[0] * (1.0 - a);
                let lg = f16_to_f32(f16_px[1]) + bg_lin[1] * (1.0 - a);
                let lb = f16_to_f32(f16_px[2]) + bg_lin[2] * (1.0 - a);
                return [linear_to_srgb(lr), linear_to_srgb(lg), linear_to_srgb(lb), 1.0];
            }
        }
        let _ = f16_premul_to_srgb_f32([0, 0, 0, 0]);
        [
            linear_to_srgb(bg_lin[0]),
            linear_to_srgb(bg_lin[1]),
            linear_to_srgb(bg_lin[2]),
            1.0,
        ]
    }

    /// Reads one `256 × 256` `Rgba16Float` GPU tile back to CPU as `Vec<[u16; 4]>`.
    fn read_tile_f16(
        tile: &TileTexture,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Vec<[u16; 4]> {
        let total_bytes = (TILE_BYTES_PER_ROW * TILE_SIZE) as u64;
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tile Readback Buffer"),
            size: total_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Tile Readback Encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tile.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(TILE_BYTES_PER_ROW),
                    rows_per_image: Some(TILE_SIZE),
                },
            },
            wgpu::Extent3d {
                width: TILE_SIZE,
                height: TILE_SIZE,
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

        let mut pixels = vec![[0u16; 4]; (TILE_SIZE * TILE_SIZE) as usize];
        if let Ok(Ok(())) = rx.recv() {
            if let Ok(view) = slice.get_mapped_range() {
                let u16_slice: &[u16] = bytemuck::cast_slice(&view);
                for (dst, chunk) in pixels.iter_mut().zip(u16_slice.chunks_exact(4)) {
                    *dst = [chunk[0], chunk[1], chunk[2], chunk[3]];
                }
                drop(view);
                staging_buf.unmap();
            }
        }
        pixels
    }

    /// Exports the flattened composite canvas as sRGB RGBA8 pixels (with canvas background applied).
    pub fn export_preview_pixels(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Vec<u8> {
        // Ensure every occupied dirty tile is composited
        let mut all_dirty: Vec<TileCoord> = self.dirty_tiles.iter().copied().collect();
        for layer in &self.layers {
            if layer.visible && layer.opacity > 0.001 {
                for c in layer.tiles.coords() {
                    if !self.composite_tiles.contains(c) && !all_dirty.contains(&c) {
                        all_dirty.push(c);
                    }
                }
            }
        }
        if !all_dirty.is_empty() {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Export Composite Update"),
            });
            self.update_composite_tiles(device, queue, &mut enc, &all_dirty);
            queue.submit(Some(enc.finish()));
        }

        let mut out = vec![0u8; (self.width * self.height * 4) as usize];
        // Pre-fill with background color
        match self.background {
            CanvasBackground::White => out.fill(255),
            CanvasBackground::Checkerboard => {}
            CanvasBackground::Solid(c) => {
                let px = [
                    (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                for chunk in out.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&px);
                }
            }
        }

        let coords: Vec<TileCoord> = self.composite_tiles.coords().collect();
        for coord in coords {
            let Some(tile) = self.composite_tiles.get(coord) else {
                continue;
            };
            let tile_f16 = Self::read_tile_f16(tile.as_ref(), device, queue);
            let (ox, oy) = coord.pixel_origin();
            let copy_w = (self.width.saturating_sub(ox)).min(TILE_SIZE);
            let copy_h = (self.height.saturating_sub(oy)).min(TILE_SIZE);

            for ly in 0..copy_h {
                let cy = oy + ly;
                let tile_row = (ly * TILE_SIZE) as usize;
                let out_row = (cy * self.width) as usize;
                for lx in 0..copy_w {
                    let cx = ox + lx;
                    let f16_px = tile_f16[tile_row + lx as usize];
                    let rgba = match self.background {
                        CanvasBackground::Checkerboard => f16_premul_to_rgba8_srgb(f16_px),
                        bg => {
                            let a = f16_to_f32(f16_px[3]).clamp(0.0, 1.0);
                            let bg_lin = bg.linear_rgb_at(cx, cy);
                            let r = linear_to_srgb(f16_to_f32(f16_px[0]) + bg_lin[0] * (1.0 - a));
                            let g = linear_to_srgb(f16_to_f32(f16_px[1]) + bg_lin[1] * (1.0 - a));
                            let b = linear_to_srgb(f16_to_f32(f16_px[2]) + bg_lin[2] * (1.0 - a));
                            [
                                (r * 255.0 + 0.5) as u8,
                                (g * 255.0 + 0.5) as u8,
                                (b * 255.0 + 0.5) as u8,
                                255,
                            ]
                        }
                    };
                    let idx = (out_row + cx as usize) * 4;
                    out[idx..idx + 4].copy_from_slice(&rgba);
                }
            }
        }
        out
    }

    /// Reads an individual sparse layer back as straight sRGB RGBA8 pixels (for `.ora` / PNG).
    pub fn read_layer_pixels(
        &self,
        layer_idx: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Vec<u8> {
        let mut out = vec![0u8; (self.width * self.height * 4) as usize];
        let Some(layer) = self.layers.get(layer_idx) else {
            return out;
        };

        for (coord, tile) in layer.tiles.iter() {
            let tile_f16 = Self::read_tile_f16(tile.as_ref(), device, queue);
            let (ox, oy) = coord.pixel_origin();
            let copy_w = (self.width.saturating_sub(ox)).min(TILE_SIZE);
            let copy_h = (self.height.saturating_sub(oy)).min(TILE_SIZE);

            for ly in 0..copy_h {
                let cy = oy + ly;
                let tile_row = (ly * TILE_SIZE) as usize;
                let out_row = (cy * self.width) as usize;
                for lx in 0..copy_w {
                    let cx = ox + lx;
                    let rgba = f16_premul_to_rgba8_srgb(tile_f16[tile_row + lx as usize]);
                    let idx = (out_row + cx as usize) * 4;
                    out[idx..idx + 4].copy_from_slice(&rgba);
                }
            }
        }
        out
    }

    /// Uploads straight sRGB RGBA8 pixels into an individual sparse layer (skipping fully transparent tiles).
    pub fn write_layer_pixels(
        &mut self,
        layer_idx: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rgba_data: &[u8],
    ) {
        if layer_idx >= self.layers.len() {
            return;
        }
        let expected_len = (self.width * self.height * 4) as usize;
        if rgba_data.len() < expected_len {
            return;
        }

        let old_coords: Vec<TileCoord> = self.layers[layer_idx].tiles.coords().collect();
        self.layers[layer_idx].clear(&mut self.tile_pool);
        self.dirty_tiles.extend(old_coords);

        let (grid_w, grid_h) = crate::tile::tile_grid_dims(self.width, self.height);
        let mut tile_buf = vec![0u16; (TILE_SIZE * TILE_SIZE * 4) as usize];

        for ty in 0..grid_h {
            for tx in 0..grid_w {
                let coord = TileCoord::new(tx, ty);
                let (ox, oy) = coord.pixel_origin();
                let copy_w = (self.width.saturating_sub(ox)).min(TILE_SIZE);
                let copy_h = (self.height.saturating_sub(oy)).min(TILE_SIZE);

                let mut non_empty = false;
                tile_buf.fill(0);

                for ly in 0..copy_h {
                    let cy = oy + ly;
                    let src_row = (cy * self.width) as usize;
                    let dst_row = (ly * TILE_SIZE) as usize;
                    for lx in 0..copy_w {
                        let cx = ox + lx;
                        let s_idx = (src_row + cx as usize) * 4;
                        let a = rgba_data[s_idx + 3];
                        if a != 0 {
                            non_empty = true;
                            let f16_px = rgba8_srgb_to_f16_premul([
                                rgba_data[s_idx],
                                rgba_data[s_idx + 1],
                                rgba_data[s_idx + 2],
                                a,
                            ]);
                            let d_idx = (dst_row + lx as usize) * 4;
                            tile_buf[d_idx..d_idx + 4].copy_from_slice(&f16_px);
                        }
                    }
                }

                if non_empty {
                    let tile = self.tile_pool.acquire_uninitialized(device);
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &tile.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        bytemuck::cast_slice(&tile_buf),
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(TILE_BYTES_PER_ROW),
                            rows_per_image: Some(TILE_SIZE),
                        },
                        wgpu::Extent3d {
                            width: TILE_SIZE,
                            height: TILE_SIZE,
                            depth_or_array_layers: 1,
                        },
                    );
                    self.layers[layer_idx].tiles.insert(coord, Arc::new(tile));
                    self.dirty_tiles.insert(coord);
                }
            }
        }
    }
}
