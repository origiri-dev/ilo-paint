/// An axis-aligned bounding box of pixels modified by a stroke.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirtyAabb {
    pub min_x: u32,
    pub min_y: u32,
    pub width: u32,
    pub height: u32,
}

impl DirtyAabb {
    pub fn from_points(min_x: f32, min_y: f32, max_x: f32, max_y: f32, max_w: u32, max_h: u32) -> Option<Self> {
        let x0 = (min_x.floor() as i64).clamp(0, max_w as i64) as u32;
        let y0 = (min_y.floor() as i64).clamp(0, max_h as i64) as u32;
        let x1 = (max_x.ceil() as i64).clamp(0, max_w as i64) as u32;
        let y1 = (max_y.ceil() as i64).clamp(0, max_h as i64) as u32;

        if x1 > x0 && y1 > y0 {
            Some(Self {
                min_x: x0,
                min_y: y0,
                width: x1 - x0,
                height: y1 - y0,
            })
        } else {
            None
        }
    }
}

/// A stored tile snapshot of an undo/redo step on the GPU.
pub struct HistoryEntry {
    pub layer_id: u32,
    pub aabb: DirtyAabb,
    pub texture: wgpu::Texture,
}

/// GPU-resident undo and redo manager using hardware texture copies.
pub struct HistoryManager {
    undo_stack: Vec<HistoryEntry>,
    redo_stack: Vec<HistoryEntry>,
    max_steps: usize,
    format: wgpu::TextureFormat,
}

impl HistoryManager {
    pub fn new(format: wgpu::TextureFormat, max_steps: usize) -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            max_steps: max_steps.max(1),
            format,
        }
    }

    /// Records the pre-stroke state of the affected bounding box for undo.
    pub fn push_pre_stroke(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        layer_id: u32,
        layer_texture: &wgpu::Texture,
        aabb: DirtyAabb,
    ) {
        let backup_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("History Backup Texture"),
            size: wgpu::Extent3d {
                width: aabb.width,
                height: aabb.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: layer_texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: aabb.min_x,
                    y: aabb.min_y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &backup_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: aabb.width,
                height: aabb.height,
                depth_or_array_layers: 1,
            },
        );

        if self.undo_stack.len() >= self.max_steps {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(HistoryEntry {
            layer_id,
            aabb,
            texture: backup_tex,
        });
        self.redo_stack.clear();
    }

    /// Restores the last action into `layer_texture`.
    pub fn undo(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        layer_id: u32,
        layer_texture: &wgpu::Texture,
    ) -> bool {
        let Some(entry) = self.undo_stack.pop() else {
            return false;
        };
        if entry.layer_id != layer_id {
            return false;
        }

        // Save current into redo
        let redo_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Redo Backup Texture"),
            size: wgpu::Extent3d {
                width: entry.aabb.width,
                height: entry.aabb.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: layer_texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: entry.aabb.min_x,
                    y: entry.aabb.min_y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &redo_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: entry.aabb.width,
                height: entry.aabb.height,
                depth_or_array_layers: 1,
            },
        );

        // Restore backup into layer
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &entry.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: layer_texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: entry.aabb.min_x,
                    y: entry.aabb.min_y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: entry.aabb.width,
                height: entry.aabb.height,
                depth_or_array_layers: 1,
            },
        );

        self.redo_stack.push(HistoryEntry {
            layer_id,
            aabb: entry.aabb,
            texture: redo_tex,
        });

        true
    }

    /// Redoes the previously undone action.
    pub fn redo(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        layer_id: u32,
        layer_texture: &wgpu::Texture,
    ) -> bool {
        let Some(entry) = self.redo_stack.pop() else {
            return false;
        };
        if entry.layer_id != layer_id {
            return false;
        }

        // Save current into undo
        let undo_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Undo Backup Texture"),
            size: wgpu::Extent3d {
                width: entry.aabb.width,
                height: entry.aabb.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: layer_texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: entry.aabb.min_x,
                    y: entry.aabb.min_y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &undo_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: entry.aabb.width,
                height: entry.aabb.height,
                depth_or_array_layers: 1,
            },
        );

        // Restore redo into layer
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &entry.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: layer_texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: entry.aabb.min_x,
                    y: entry.aabb.min_y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: entry.aabb.width,
                height: entry.aabb.height,
                depth_or_array_layers: 1,
            },
        );

        self.undo_stack.push(HistoryEntry {
            layer_id,
            aabb: entry.aabb,
            texture: undo_tex,
        });

        true
    }
}
