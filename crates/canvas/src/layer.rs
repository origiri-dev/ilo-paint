use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Uniforms passed to the GPU when blending a layer into the composite texture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LayerUniforms {
    pub opacity: f32,
    pub blend_mode: u32,
    pub has_scratch: u32,
    pub _pad: f32,
}

/// Layer blend modes for composite rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Add,
    Overlay,
}

impl BlendMode {
    pub const ALL: [BlendMode; 5] = [
        BlendMode::Normal,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Add,
        BlendMode::Overlay,
    ];

    pub fn to_u32(&self) -> u32 {
        match self {
            Self::Normal => 0,
            Self::Multiply => 1,
            Self::Screen => 2,
            Self::Add => 3,
            Self::Overlay => 4,
        }
    }

    pub fn from_u32(val: u32) -> Self {
        match val {
            1 => Self::Multiply,
            2 => Self::Screen,
            3 => Self::Add,
            4 => Self::Overlay,
            _ => Self::Normal,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Multiply => "Multiply",
            Self::Screen => "Screen",
            Self::Add => "Add",
            Self::Overlay => "Overlay",
        }
    }

    pub fn from_name(name: &str) -> Self {
        match name {
            "Multiply" => Self::Multiply,
            "Screen" => Self::Screen,
            "Add" => Self::Add,
            "Overlay" => Self::Overlay,
            _ => Self::Normal,
        }
    }
}

/// Lightweight snapshot of layer properties for UI models.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerMetadata {
    pub id: u32,
    pub name: String,
    pub visible: bool,
    pub opacity: f32,
    pub blend_mode: BlendMode,
}

/// A single image layer in the canvas stack backed by a GPU texture.
pub struct Layer {
    pub id: u32,
    pub name: String,
    pub visible: bool,
    pub opacity: f32,
    pub blend_mode: BlendMode,
    pub texture: wgpu::Texture,
    pub texture_view: wgpu::TextureView,
    pub uniform_buffer: wgpu::Buffer,
}

impl Layer {
    pub fn new(
        device: &wgpu::Device,
        id: u32,
        name: String,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("Layer Texture {id}")),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let uniforms = LayerUniforms {
            opacity: 1.0,
            blend_mode: BlendMode::Normal.to_u32(),
            has_scratch: 0,
            _pad: 0.0,
        };
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("Layer Uniform Buffer {id}")),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            id,
            name,
            visible: true,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            texture,
            texture_view,
            uniform_buffer,
        }
    }

    /// Clears layer to transparent zero pixels.
    pub fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(&format!("Clear Layer {}", self.id)),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.texture_view,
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

    pub fn metadata(&self) -> LayerMetadata {
        LayerMetadata {
            id: self.id,
            name: self.name.clone(),
            visible: self.visible,
            opacity: self.opacity,
            blend_mode: self.blend_mode,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_blend_mode_roundtrip() {
        for mode in BlendMode::ALL {
            let s = mode.name();
            assert_eq!(BlendMode::from_name(s), mode);
            let id = mode.to_u32();
            assert_eq!(BlendMode::from_u32(id), mode);
        }
    }
}

