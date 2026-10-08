mod mesh;

use std::ffi::CString;
use std::time::Instant;

use anyhow::{Context, Result};
use ash::vk;
use glam::{Mat4, Vec3, Vec4};
use origami_viewport::vulkan::buffer::{GrowableInstanceBuffer, compile_spirv};
use origami_viewport::{OffscreenPass, VulkanContext};

pub use mesh::CubeVertex;

const SHADER_SRC: &str = include_str!("shader.wgsl");

/// Renders an animated, flat-colored cube into a Slint-owned `wgpu::Texture`
/// via a hand-built Vulkan pipeline sharing the device/queue Slint's wgpu
/// backend already has.
///
/// The model-view-projection transform is applied on the CPU (see
/// `transformed_vertices`) and the resulting clip-space positions are
/// re-uploaded every frame; there is no uniform buffer or push constant yet.
/// That's deliberate for this first version -- move it to the GPU once
/// there's a reason to (many objects, GPU skinning, ...).
pub struct Viewport {
    ctx: VulkanContext,
    pass: OffscreenPass,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    vertex_shader: vk::ShaderModule,
    fragment_shader: vk::ShaderModule,
    vertex_buffer: GrowableInstanceBuffer<CubeVertex>,
    start: Instant,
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

        let pipeline_layout = unsafe {
            ctx.ash_device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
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
            start: Instant::now(),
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
    ) -> Result<()> {
        let _ = (device, queue); // the actual draw goes through `self.ctx`'s raw ash handles.

        let angle = self.start.elapsed().as_secs_f32();
        let vertices = transformed_vertices(angle, width, height);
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
        .context("failed to upload cube vertex buffer")?;

        let pipeline = self.pipeline;
        let vertex_buffer = self
            .vertex_buffer
            .buffer()
            .context("vertex buffer not ready")?
            .buffer;
        let vertex_count = mesh::LOCAL_CUBE_VERTICES.len() as u32;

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
                ash_device.cmd_draw(cmd, vertex_count, 1, 0, 0);
                Ok(())
            })
        }
        .context("failed to record/submit cube draw")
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

/// Applies model/view/projection on the CPU and returns 36 clip-space
/// vertices (perspective-divided, `w` fixed at 1 so the hardware's own
/// divide is a no-op). `proj::vulkan::perspective` already outputs Y-down
/// NDC, matching Vulkan's clip space, so no separate Y-flip is needed here.
fn transformed_vertices(angle: f32, width: u32, height: u32) -> [CubeVertex; 36] {
    let model = Mat4::from_rotation_y(angle) * Mat4::from_rotation_x(angle * 0.6);
    let view = glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO, Vec3::Y);
    let aspect = width.max(1) as f32 / height.max(1) as f32;
    let proj = glam::camera::rh::proj::vulkan::perspective(45.0_f32.to_radians(), aspect, 0.1, 100.0);
    let mvp = proj * view * model;

    std::array::from_fn(|i| {
        let (local_pos, color) = mesh::LOCAL_CUBE_VERTICES[i];
        let clip = mvp * Vec4::new(local_pos[0], local_pos[1], local_pos[2], 1.0);
        let ndc = clip.truncate() / clip.w;
        CubeVertex {
            position: [ndc.x, ndc.y, ndc.z, 1.0],
            color,
        }
    })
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
        .stride(std::mem::size_of::<CubeVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX);
    let attributes = [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(16),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(std::slice::from_ref(&binding))
        .vertex_attribute_descriptions(&attributes);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    // `front_face: CLOCKWISE` because the CPU-side transform Y-flips NDC for
    // Vulkan's clip space, which mirrors the CCW-from-outside winding in
    // `mesh.rs` to CW on screen. If the cube renders inverted/invisible,
    // flip this to `COUNTER_CLOCKWISE` first.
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
