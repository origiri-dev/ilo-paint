//! Tile-based GPU layer blending, stroke commit (Normal + true Erase),
//! linear->sRGB dithered presentation, and dual-contrast brush cursor rendering.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use glam::Vec2;

use crate::color::srgb_to_linear;
use crate::layer::Layer;
use crate::scratch::{ScratchBuffer, StrokeBlendMode};
use crate::tile::{TILE_FORMAT, TILE_SIZE, TileCoord, TileTexture};
use crate::transform::CanvasTransform;

const UNIFORM_STRIDE: usize = 256;

/// Canvas paper/backdrop display style.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CanvasBackground {
    /// Clean opaque white illustration paper.
    White,
    /// Classic transparency checkerboard.
    Checkerboard,
    /// Custom sRGB solid color `[r, g, b, a]`.
    Solid([f32; 4]),
}

impl Default for CanvasBackground {
    fn default() -> Self {
        Self::White
    }
}

impl CanvasBackground {
    pub fn name(&self) -> &'static str {
        match self {
            Self::White => "White",
            Self::Checkerboard => "Checker",
            Self::Solid(_) => "Dark",
        }
    }

    /// Evaluates the background linear RGB color at pixel `(x, y)` (for eyedropper/export).
    pub fn linear_rgb_at(&self, x: u32, y: u32) -> [f32; 3] {
        match *self {
            Self::White => [1.0, 1.0, 1.0],
            Self::Checkerboard => {
                let check = ((x / 16) + (y / 16)) % 2;
                if check == 0 {
                    [0.89, 0.89, 0.89]
                } else {
                    [0.64, 0.64, 0.64]
                }
            }
            Self::Solid(c) => [
                srgb_to_linear(c[0]),
                srgb_to_linear(c[1]),
                srgb_to_linear(c[2]),
            ],
        }
    }
}

/// Screen-space GPU brush cursor overlay state.
#[derive(Clone, Copy, Debug, Default)]
pub struct CursorOverlay {
    pub screen_pos: Vec2,
    pub radius_px: f32,
    pub aspect_ratio: f32,
    pub rotation: f32,
    pub visible: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileBlendUniforms {
    opacity: f32,
    blend_mode: u32,
    scratch_mode: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DisplayUniforms {
    canvas_size: [f32; 2],
    viewport_size: [f32; 2],
    view_proj: [f32; 16],
    bg_color_linear: [f32; 4],
    bg_mode: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileDrawUniforms {
    tile_origin: [f32; 2],
    tile_extent: [f32; 2],
    tile_uv_max: [f32; 2],
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CursorUniforms {
    screen_pos: [f32; 2],
    viewport_size: [f32; 2],
    radius_px: f32,
    aspect_ratio: f32,
    rotation: f32,
    _pad: f32,
}

/// GPU pipelines for tile composition, stroke commit, screen presentation, and brush cursor.
pub struct CompositePipeline {
    sampler_linear: wgpu::Sampler,
    sampler_nearest: wgpu::Sampler,
    /// Shared 1x1 transparent Rgba16Float dummy texture for missing/empty tile slots.
    empty_tile_view: wgpu::TextureView,
    /// Reusable ping-pong scratch tile for multi-layer shader blending.
    ping_tile: TileTexture,

    // 1. Shader-based tile blending
    tile_blend_pipeline: wgpu::RenderPipeline,
    tile_blend_bgl: wgpu::BindGroupLayout,
    blend_uniform_buf: wgpu::Buffer,
    blend_uniform_cap: usize,

    // 2. Scratch commit onto layer tile (Normal & Erase)
    commit_normal_pipeline: wgpu::RenderPipeline,
    commit_erase_pipeline: wgpu::RenderPipeline,
    commit_bgl: wgpu::BindGroupLayout,

    // 3. Display presentation (background + visible tiles + cursor)
    bg_pipeline: wgpu::RenderPipeline,
    tile_display_pipeline: wgpu::RenderPipeline,
    display_tile_bgl: wgpu::BindGroupLayout,
    display_uniform_buf: wgpu::Buffer,
    display_global_bg: wgpu::BindGroup,
    tile_draw_uniform_buf: wgpu::Buffer,
    tile_draw_uniform_cap: usize,

    // 4. Dual-contrast brush cursor ring
    cursor_pipeline: wgpu::RenderPipeline,
    cursor_uniform_buf: wgpu::Buffer,
    cursor_bg: wgpu::BindGroup,
}

impl CompositePipeline {
    pub fn new(device: &wgpu::Device, display_format: wgpu::TextureFormat) -> Self {
        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Canvas Linear Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let sampler_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Canvas Nearest Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let empty_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Empty Transparent Tile Dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TILE_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let empty_tile_view = empty_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let ping_tile = TileTexture::new(device);

        // --- 1. Tile Blend Pipeline ---
        let blend_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tile Blend Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/tile_blend.wgsl").into()),
        });

        let tile_blend_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tile Blend BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(size_of::<TileBlendUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let blend_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Tile Blend Pipeline Layout"),
            bind_group_layouts: &[Some(&tile_blend_bgl)],
            immediate_size: 0,
        });

        let tile_blend_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Tile Blend Pipeline"),
            layout: Some(&blend_layout),
            vertex: wgpu::VertexState {
                module: &blend_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blend_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: TILE_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let blend_uniform_cap = 512;
        let blend_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tile Blend Dynamic Uniforms"),
            size: (blend_uniform_cap * UNIFORM_STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- 2. Scratch Commit Pipelines (Normal & True Erase) ---
        let commit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tile Commit Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/tile_commit.wgsl").into()),
        });

        let commit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tile Commit BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let commit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Tile Commit Layout"),
            bind_group_layouts: &[Some(&commit_bgl)],
            immediate_size: 0,
        });

        let premul_over = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let dst_out_erase = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let make_commit_pipeline = |blend: wgpu::BlendState, label: &'static str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&commit_layout),
                vertex: wgpu::VertexState {
                    module: &commit_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &commit_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: TILE_FORMAT,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let commit_normal_pipeline = make_commit_pipeline(premul_over, "Tile Commit Normal");
        let commit_erase_pipeline = make_commit_pipeline(dst_out_erase, "Tile Commit Erase (DstOut)");

        // --- 3. Display Presentation Pipelines ---
        let disp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Composite Presentation Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/composite.wgsl").into()),
        });

        let display_global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Display Global BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<DisplayUniforms>() as u64),
                },
                count: None,
            }],
        });

        let display_tile_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Display Tile BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(size_of::<TileDrawUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bg_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Canvas Background Layout"),
            bind_group_layouts: &[Some(&display_global_bgl)],
            immediate_size: 0,
        });

        let bg_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Canvas Background Pipeline"),
            layout: Some(&bg_layout),
            vertex: wgpu::VertexState {
                module: &disp_shader,
                entry_point: Some("vs_bg"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &disp_shader,
                entry_point: Some("fs_bg"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: display_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let tile_disp_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Tile Display Layout"),
            bind_group_layouts: &[Some(&display_global_bgl), Some(&display_tile_bgl)],
            immediate_size: 0,
        });

        let tile_display_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Tile Display Pipeline"),
            layout: Some(&tile_disp_layout),
            vertex: wgpu::VertexState {
                module: &disp_shader,
                entry_point: Some("vs_tile"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &disp_shader,
                entry_point: Some("fs_tile"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: display_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let display_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Display Global Uniforms"),
            size: size_of::<DisplayUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let display_global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Display Global BG"),
            layout: &display_global_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: display_uniform_buf.as_entire_binding(),
            }],
        });

        let tile_draw_uniform_cap = 256;
        let tile_draw_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tile Draw Dynamic Uniforms"),
            size: (tile_draw_uniform_cap * UNIFORM_STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- 4. GPU Brush Cursor Ring Pipeline ---
        let cursor_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Brush Cursor Ring Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/cursor.wgsl").into()),
        });

        let cursor_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cursor BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<CursorUniforms>() as u64),
                },
                count: None,
            }],
        });

        let cursor_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cursor Pipeline Layout"),
            bind_group_layouts: &[Some(&cursor_bgl)],
            immediate_size: 0,
        });

        let cursor_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Brush Cursor Ring Pipeline"),
            layout: Some(&cursor_layout),
            vertex: wgpu::VertexState {
                module: &cursor_shader,
                entry_point: Some("vs_cursor"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &cursor_shader,
                entry_point: Some("fs_cursor"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: display_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let cursor_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Cursor Uniforms"),
            size: size_of::<CursorUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cursor_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Cursor BG"),
            layout: &cursor_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cursor_uniform_buf.as_entire_binding(),
            }],
        });

        Self {
            sampler_linear,
            sampler_nearest,
            empty_tile_view,
            ping_tile,
            tile_blend_pipeline,
            tile_blend_bgl,
            blend_uniform_buf,
            blend_uniform_cap,
            commit_normal_pipeline,
            commit_erase_pipeline,
            commit_bgl,
            bg_pipeline,
            tile_display_pipeline,
            display_tile_bgl,
            display_uniform_buf,
            display_global_bg,
            tile_draw_uniform_buf,
            tile_draw_uniform_cap,
            cursor_pipeline,
            cursor_uniform_buf,
            cursor_bg,
        }
    }

    /// Bakes one scratch tile into a writable layer tile using `Normal` or `Erase` (Destination-Out).
    pub fn commit_scratch_tile(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        scratch_tile: &TileTexture,
        layer_tile: &TileTexture,
        mode: StrokeBlendMode,
    ) {
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Tile Commit BG"),
            layout: &self.commit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&scratch_tile.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler_nearest),
                },
            ],
        });

        let pipeline = match mode {
            StrokeBlendMode::Normal => &self.commit_normal_pipeline,
            StrokeBlendMode::Erase => &self.commit_erase_pipeline,
        };

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Commit Scratch Tile Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &layer_tile.view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(pipeline);
        rpass.set_bind_group(0, &bg, &[]);
        rpass.draw(0..6, 0..1);
    }

    /// Re-composites a batch of `(TileCoord, &TileTexture destination)` tiles across all visible layers
    /// (plus the active scratch buffer) in linear `Rgba16Float` space.
    pub fn composite_tiles_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        targets: &[(TileCoord, &TileTexture)],
        layers: &[Layer],
        active_layer_idx: usize,
        scratch: &ScratchBuffer,
    ) {
        if targets.is_empty() {
            return;
        }

        // First collect all per-step uniforms so we do a single dynamic-offset buffer upload.
        struct Step<'a> {
            tile_idx: usize,
            src_view: &'a wgpu::TextureView,
            scratch_view: &'a wgpu::TextureView,
            uniforms: TileBlendUniforms,
        }

        let mut steps: Vec<Step<'_>> = Vec::new();
        for (tile_idx, &(coord, _)) in targets.iter().enumerate() {
            for (li, layer) in layers.iter().enumerate() {
                if !layer.visible || layer.opacity <= 0.001 {
                    continue;
                }
                let layer_tile = layer.tiles.get(coord);
                let is_active = li == active_layer_idx;
                let scratch_tile = if is_active { scratch.tiles.get(coord) } else { None };

                if layer_tile.is_none() && scratch_tile.is_none() {
                    continue;
                }

                let scratch_mode = match scratch_tile {
                    Some(_) => match scratch.mode {
                        StrokeBlendMode::Normal => 1u32,
                        StrokeBlendMode::Erase => 2u32,
                    },
                    None => 0u32,
                };

                steps.push(Step {
                    tile_idx,
                    src_view: layer_tile.map_or(&self.empty_tile_view, |t| &t.view),
                    scratch_view: scratch_tile.map_or(&self.empty_tile_view, |t| &t.view),
                    uniforms: TileBlendUniforms {
                        opacity: layer.opacity,
                        blend_mode: layer.blend_mode.to_u32(),
                        scratch_mode,
                        _pad: 0,
                    },
                });
            }
        }

        if steps.len() > self.blend_uniform_cap {
            self.blend_uniform_cap = (steps.len() * 2).max(self.blend_uniform_cap * 2);
            self.blend_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Tile Blend Dynamic Uniforms (Expanded)"),
                size: (self.blend_uniform_cap * UNIFORM_STRIDE) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }

        if !steps.is_empty() {
            let mut staging = vec![0u8; steps.len() * UNIFORM_STRIDE];
            for (i, step) in steps.iter().enumerate() {
                let bytes = bytemuck::bytes_of(&step.uniforms);
                let start = i * UNIFORM_STRIDE;
                staging[start..start + bytes.len()].copy_from_slice(bytes);
            }
            queue.write_buffer(&self.blend_uniform_buf, 0, &staging);
        }

        // Clear every destination tile first
        for (_, dst_tile) in targets {
            dst_tile.clear(encoder);
        }

        // Execute shader blend passes tile by tile using ping-pong between `dst_tile` and `self.ping_tile`
        let mut step_cursor = 0usize;
        for (tile_idx, (_, dst_tile)) in targets.iter().enumerate() {
            let start = step_cursor;
            while step_cursor < steps.len() && steps[step_cursor].tile_idx == tile_idx {
                step_cursor += 1;
            }
            let tile_steps = &steps[start..step_cursor];
            if tile_steps.is_empty() {
                continue;
            }

            // Determine initial write target so the final step lands directly in `dst_tile`.
            // If step count is odd:  dst(cleared) -> ping? No: read dst, write ping?
            // Let's trace:
            //   1 step (odd):  read ping(cleared) -> write dst  (ends in dst!)
            //   2 steps (even): read dst(cleared) -> write ping, then read ping -> write dst (ends in dst!)
            let odd = (tile_steps.len() % 2) == 1;
            let mut write_to_dst = odd;
            if odd {
                self.ping_tile.clear(encoder);
            }

            for (offset_in_tile, step) in tile_steps.iter().enumerate() {
                let global_step_idx = start + offset_in_tile;
                let dyn_offset = (global_step_idx * UNIFORM_STRIDE) as u32;
                let (read_view, write_view) = if write_to_dst {
                    (&self.ping_tile.view, &dst_tile.view)
                } else {
                    (&dst_tile.view, &self.ping_tile.view)
                };

                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Tile Blend BG"),
                    layout: &self.tile_blend_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &self.blend_uniform_buf,
                                offset: 0,
                                size: wgpu::BufferSize::new(size_of::<TileBlendUniforms>() as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(read_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(step.src_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(step.scratch_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(&self.sampler_nearest),
                        },
                    ],
                });

                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Tile Blend Pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: write_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::DontCare(unsafe { wgpu::LoadOpDontCare::enabled() }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(&self.tile_blend_pipeline);
                rpass.set_bind_group(0, &bg, &[dyn_offset]);
                rpass.draw(0..6, 0..1);

                write_to_dst = !write_to_dst;
            }
        }
    }

    /// Presents the canvas background, visible composited tiles (with linear->sRGB dithering),
    /// and optional GPU brush cursor ring onto `display_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_display(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        display_view: &wgpu::TextureView,
        visible_tiles: &[(TileCoord, &TileTexture)],
        transform: &CanvasTransform,
        background: CanvasBackground,
        cursor: Option<&CursorOverlay>,
    ) {
        let (bg_mode, bg_color_linear) = match background {
            CanvasBackground::White => (0u32, [1.0, 1.0, 1.0, 1.0]),
            CanvasBackground::Checkerboard => (1u32, [1.0, 1.0, 1.0, 1.0]),
            CanvasBackground::Solid(c) => (
                2u32,
                [
                    srgb_to_linear(c[0]),
                    srgb_to_linear(c[1]),
                    srgb_to_linear(c[2]),
                    1.0,
                ],
            ),
        };

        let disp_u = DisplayUniforms {
            canvas_size: [transform.canvas_size.x, transform.canvas_size.y],
            viewport_size: [transform.viewport_size.x, transform.viewport_size.y],
            view_proj: transform.view_projection_matrix().to_cols_array(),
            bg_color_linear,
            bg_mode,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        queue.write_buffer(&self.display_uniform_buf, 0, bytemuck::bytes_of(&disp_u));

        if visible_tiles.len() > self.tile_draw_uniform_cap {
            self.tile_draw_uniform_cap = (visible_tiles.len() * 2).max(self.tile_draw_uniform_cap * 2);
            self.tile_draw_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Tile Draw Dynamic Uniforms (Expanded)"),
                size: (self.tile_draw_uniform_cap * UNIFORM_STRIDE) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }

        let canvas_w = transform.canvas_size.x;
        let canvas_h = transform.canvas_size.y;
        if !visible_tiles.is_empty() {
            let mut staging = vec![0u8; visible_tiles.len() * UNIFORM_STRIDE];
            for (i, (coord, _)) in visible_tiles.iter().enumerate() {
                let (ox, oy) = coord.pixel_origin();
                let ox_f = ox as f32;
                let oy_f = oy as f32;
                let extent_x = (canvas_w - ox_f).clamp(0.0, TILE_SIZE as f32);
                let extent_y = (canvas_h - oy_f).clamp(0.0, TILE_SIZE as f32);
                let u = TileDrawUniforms {
                    tile_origin: [ox_f, oy_f],
                    tile_extent: [extent_x, extent_y],
                    tile_uv_max: [extent_x / TILE_SIZE as f32, extent_y / TILE_SIZE as f32],
                    _pad: [0.0; 2],
                };
                let bytes = bytemuck::bytes_of(&u);
                let start = i * UNIFORM_STRIDE;
                staging[start..start + bytes.len()].copy_from_slice(bytes);
            }
            queue.write_buffer(&self.tile_draw_uniform_buf, 0, &staging);
        }

        let active_cursor = cursor.filter(|c| c.visible && c.radius_px > 0.0);
        if let Some(c) = active_cursor {
            let cur_u = CursorUniforms {
                screen_pos: [c.screen_pos.x, c.screen_pos.y],
                viewport_size: [transform.viewport_size.x, transform.viewport_size.y],
                radius_px: c.radius_px,
                aspect_ratio: c.aspect_ratio,
                rotation: c.rotation,
                _pad: 0.0,
            };
            queue.write_buffer(&self.cursor_uniform_buf, 0, bytemuck::bytes_of(&cur_u));
        }

        // Pre-build bind groups for visible tiles before opening the single display render pass
        let sampler = if transform.zoom >= 4.0 {
            &self.sampler_nearest
        } else {
            &self.sampler_linear
        };
        let tile_bgs: Vec<wgpu::BindGroup> = visible_tiles
            .iter()
            .map(|(_, tile)| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Display Tile BG"),
                    layout: &self.display_tile_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &self.tile_draw_uniform_buf,
                                offset: 0,
                                size: wgpu::BufferSize::new(size_of::<TileDrawUniforms>() as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&tile.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                    ],
                })
            })
            .collect();

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Canvas Display Render Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: display_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.14,
                        g: 0.14,
                        b: 0.16,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        // 1. Canvas paper/checkerboard background
        rpass.set_pipeline(&self.bg_pipeline);
        rpass.set_bind_group(0, &self.display_global_bg, &[]);
        rpass.draw(0..6, 0..1);

        // 2. Visible composited tiles
        if !tile_bgs.is_empty() {
            rpass.set_pipeline(&self.tile_display_pipeline);
            rpass.set_bind_group(0, &self.display_global_bg, &[]);
            for (i, bg) in tile_bgs.iter().enumerate() {
                let dyn_offset = (i * UNIFORM_STRIDE) as u32;
                rpass.set_bind_group(1, bg, &[dyn_offset]);
                rpass.draw(0..6, 0..1);
            }
        }

        // 3. GPU dual-contrast brush cursor ring
        if active_cursor.is_some() {
            rpass.set_pipeline(&self.cursor_pipeline);
            rpass.set_bind_group(0, &self.cursor_bg, &[]);
            rpass.draw(0..6, 0..1);
        }
    }
}
