use std::ffi::CString;

use anyhow::{Context, Result};
use ash::vk;
use glam::Vec4;
use origami_viewport::vulkan::buffer::{GrowableInstanceBuffer, compile_spirv};
use origami_viewport::{OffscreenPass, VulkanContext};
use rafgra_core::{Camera, Scene};

const SHADER_SRC: &str = include_str!("shader.wgsl");

/// GPU-facing vertex: `position` is already clip-space (perspective-divided,
/// `w` fixed at 1) by the time it reaches here -- see `clip_space_vertices`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GpuVertex {
    position: [f32; 4],
    color: [f32; 3],
}

/// Renders every renderable node of a `rafgra_core::Scene` into a
/// Slint-owned `wgpu::Texture` via a hand-built Vulkan pipeline sharing the
/// device/queue Slint's wgpu backend already has.
///
/// The model-view-projection transform is applied on the CPU (see
/// `clip_space_vertices`) and the resulting clip-space positions of every
/// object are concatenated and re-uploaded every frame as one vertex buffer,
/// drawn with a single `cmd_draw`; there is no uniform buffer or push
/// constant yet. That's deliberate for this version -- move it to the GPU
/// once there's a reason to (many objects, GPU skinning, ...).
pub struct Viewport {
    ctx: VulkanContext,
    pass: OffscreenPass,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    vertex_shader: vk::ShaderModule,
    fragment_shader: vk::ShaderModule,
    vertex_buffer: GrowableInstanceBuffer<GpuVertex>,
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
        let vertices = clip_space_vertices(scene, &view_proj);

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

        let pipeline = self.pipeline;
        let vertex_count = vertices.len() as u32;
        if vertex_count == 0 {
            return Ok(());
        }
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
                ash_device.cmd_draw(cmd, vertex_count, 1, 0, 0);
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

/// Transforms every renderable node's local-space vertices into clip space
/// (perspective-divided, `w` fixed at 1 so the hardware's own divide is a
/// no-op) and concatenates them into one draw-order-agnostic vertex list.
fn clip_space_vertices(scene: &Scene, view_proj: &glam::Mat4) -> Vec<GpuVertex> {
    let mut out = Vec::new();
    for (mesh, world) in scene.iter_renderable() {
        let mvp = *view_proj * world;
        out.extend(mesh.vertices.iter().map(|vertex| {
            let local = Vec4::new(
                vertex.position[0],
                vertex.position[1],
                vertex.position[2],
                1.0,
            );
            let clip = mvp * local;
            let ndc = clip.truncate() / clip.w;
            GpuVertex {
                position: [ndc.x, ndc.y, ndc.z, 1.0],
                color: vertex.color,
            }
        }));
    }
    out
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
        .stride(std::mem::size_of::<GpuVertex>() as u32)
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

    // `front_face: CLOCKWISE` because the CPU-side transform's projection
    // matrix (`Camera::projection_matrix`, Vulkan-convention) outputs Y-down
    // NDC, which mirrors the CCW-from-outside winding in `rafgra_core::mesh`
    // to CW on screen. If a mesh renders inverted/invisible, flip this to
    // `COUNTER_CLOCKWISE` first.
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
