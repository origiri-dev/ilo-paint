use std::ffi::CString;

use anyhow::{Context, Result};
use ash::vk;
use glam::Mat4;
use origami_viewport::vulkan::buffer::{GrowableInstanceBuffer, compile_spirv};
use origami_viewport::{OffscreenPass, VulkanContext};
use rafgra_core::{Camera, Scene, Vertex};

const SHADER_SRC: &str = include_str!("shader.wgsl");

const PUSH_CONSTANT_SIZE: u32 = 64; // one `mat4x4<f32>`

/// One scene object's draw: a range into the shared vertex buffer plus the
/// `view * projection * world` matrix pushed to the GPU just before it.
struct DrawItem {
    first_vertex: u32,
    vertex_count: u32,
    mvp: Mat4,
}

/// Renders every renderable node of a `rafgra_core::Scene` into a
/// Slint-owned `wgpu::Texture` via a hand-built Vulkan pipeline sharing the
/// device/queue Slint's wgpu backend already has.
///
/// Vertices are uploaded in local (object) space, untransformed. Each
/// object's `view_proj * world` matrix is computed on the CPU and pushed to
/// the GPU as a push constant (`var<immediate>` in `shader.wgsl`) right
/// before its own `cmd_draw`, so the vertex shader does the actual
/// transform (and the hardware does the real perspective divide) -- no
/// more per-vertex CPU math, and one draw call per object instead of one
/// draw call for the whole scene.
pub struct Viewport {
    ctx: VulkanContext,
    pass: OffscreenPass,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    vertex_shader: vk::ShaderModule,
    fragment_shader: vk::ShaderModule,
    vertex_buffer: GrowableInstanceBuffer<Vertex>,
}

impl Viewport {
    /// # Safety
    /// `ctx` must hold valid Vulkan handles extracted from a live wgpu device/queue.
    pub unsafe fn new(ctx: &VulkanContext) -> Result<Self> {
        let pass = unsafe { OffscreenPass::new(ctx.clone(), [0.05, 0.05, 0.08, 1.0]) }
            .context("failed to create offscreen render pass")?;

        let vertex_spirv = compile_spirv(SHADER_SRC, naga::ShaderStage::Vertex, "vs_main")
            .context("failed to compile vertex shader")?;
        let fragment_spirv = compile_spirv(SHADER_SRC, naga::ShaderStage::Fragment, "fs_main")
            .context("failed to compile fragment shader")?;

        let vertex_shader = unsafe { create_shader_module(&ctx.ash_device, &vertex_spirv) }
            .context("failed to create vertex shader module")?;
        let fragment_shader = unsafe { create_shader_module(&ctx.ash_device, &fragment_spirv) }
            .context("failed to create fragment shader module")?;

        let push_constant_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .size(PUSH_CONSTANT_SIZE);
        let pipeline_layout = unsafe {
            ctx.ash_device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .push_constant_ranges(std::slice::from_ref(&push_constant_range)),
                None,
            )
        }
        .context("failed to create pipeline layout")?;

        let pipeline = unsafe {
            create_pipeline(
                &ctx.ash_device,
                pass.render_pass(),
                pipeline_layout,
                vertex_shader,
                fragment_shader,
            )
        }
        .context("failed to create graphics pipeline")?;

        Ok(Self {
            ctx: ctx.clone(),
            pass,
            pipeline_layout,
            pipeline,
            vertex_shader,
            fragment_shader,
            vertex_buffer: GrowableInstanceBuffer::default(),
        })
    }

    /// # Safety
    /// `device`/`queue` must be the same wgpu device/queue `ctx` was extracted
    /// from, and `texture` must be Vulkan-backed (true for anything created
    /// through `ViewportBridge::ensure_texture`).
    pub unsafe fn render_to_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
        scene: &Scene,
        camera: &Camera,
    ) -> Result<()> {
        let _ = (device, queue); // the actual draw goes through `self.ctx`'s raw ash handles.

        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let view_proj = camera.projection_matrix(aspect) * camera.view_matrix();

        let mut vertices: Vec<Vertex> = Vec::new();
        let mut draws: Vec<DrawItem> = Vec::new();
        for (mesh, world) in scene.iter_renderable() {
            let first_vertex = vertices.len() as u32;
            vertices.extend_from_slice(&mesh.vertices);
            draws.push(DrawItem {
                first_vertex,
                vertex_count: mesh.vertices.len() as u32,
                mvp: view_proj * world,
            });
        }

        let ash_device = self.ctx.ash_device.clone();
        unsafe {
            self.vertex_buffer.update(
                &ash_device,
                &self.ctx.memory_properties,
                &vertices,
                || {
                    let _ = ash_device.device_wait_idle();
                },
            )
        }
        .context("failed to upload scene vertex buffer")?;

        if draws.is_empty() {
            return Ok(());
        }

        let pipeline = self.pipeline;
        let pipeline_layout = self.pipeline_layout;
        let vertex_buffer = self
            .vertex_buffer
            .buffer()
            .context("vertex buffer not ready")?
            .buffer;

        unsafe {
            self.pass.render(texture, width, height, |cmd, _render_pass| {
                ash_device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                ash_device.cmd_set_viewport(
                    cmd,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: width as f32,
                        height: height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                ash_device.cmd_set_scissor(
                    cmd,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    }],
                );
                ash_device.cmd_bind_vertex_buffers(cmd, 0, &[vertex_buffer], &[0]);
                for draw in &draws {
                    let cols = draw.mvp.to_cols_array();
                    let bytes = std::slice::from_raw_parts(
                        cols.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(&cols),
                    );
                    ash_device.cmd_push_constants(
                        cmd,
                        pipeline_layout,
                        vk::ShaderStageFlags::VERTEX,
                        0,
                        bytes,
                    );
                    ash_device.cmd_draw(cmd, draw.vertex_count, 1, draw.first_vertex, 0);
                }
                Ok(())
            })
        }
        .context("failed to record/submit scene draw")
    }
}

impl Drop for Viewport {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.ash_device.device_wait_idle();
            self.ctx.ash_device.destroy_pipeline(self.pipeline, None);
            self.ctx
                .ash_device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.ctx
                .ash_device
                .destroy_shader_module(self.vertex_shader, None);
            self.ctx
                .ash_device
                .destroy_shader_module(self.fragment_shader, None);
            self.vertex_buffer.destroy(&self.ctx.ash_device);
        }
    }
}

unsafe fn create_shader_module(device: &ash::Device, spirv: &[u32]) -> Result<vk::ShaderModule> {
    let info = vk::ShaderModuleCreateInfo::default().code(spirv);
    unsafe { device.create_shader_module(&info, None) }.context("vkCreateShaderModule failed")
}

unsafe fn create_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    layout: vk::PipelineLayout,
    vertex_shader: vk::ShaderModule,
    fragment_shader: vk::ShaderModule,
) -> Result<vk::Pipeline> {
    let vs_name = CString::new("vs_main").unwrap();
    let fs_name = CString::new("fs_main").unwrap();

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vertex_shader)
            .name(&vs_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fragment_shader)
            .name(&fs_name),
    ];

    let binding = vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(std::mem::size_of::<Vertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX);
    let attributes = [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(std::slice::from_ref(&binding))
        .vertex_attribute_descriptions(&attributes);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    // `front_face: CLOCKWISE` because `Camera::projection_matrix` (Vulkan
    // convention) outputs Y-down NDC, which mirrors the CCW-from-outside
    // winding in `rafgra_core::mesh` to CW on screen. If a mesh renders
    // inverted/invisible, flip this to `COUNTER_CLOCKWISE` first.
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0);

    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);

    let color_blend_attachment =
        vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA);
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));

    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let create_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0);

    let pipelines = unsafe {
        device.create_graphics_pipelines(vk::PipelineCache::null(), &[create_info], None)
    }
    .map_err(|(_, err)| err)
    .context("vkCreateGraphicsPipelines failed")?;

    Ok(pipelines[0])
}
