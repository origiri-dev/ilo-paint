use std::ffi::CString;

use anyhow::{Context, Result};
use ash::vk;
use glam::{Mat4, Vec3};
use origami_viewport::VulkanContext;
use origami_viewport::vulkan::buffer::{GrowableInstanceBuffer, compile_spirv, find_memory_type_index};
use rafgra_core::{Camera, Scene, Vertex};

const SHADER_SRC: &str = include_str!("shader.wgsl");
const PUSH_CONSTANT_SIZE: u32 = 80; // one `mat4x4<f32>` (64 bytes) + one `vec4<f32>` tint (16 bytes)
const COLOR_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
const CLEAR_COLOR: [f32; 4] = [0.05, 0.05, 0.08, 1.0];

/// One scene object's draw: a range into the shared vertex buffer plus the
/// `view * projection * world` matrix and selection-highlight tint pushed
/// to the GPU just before it.
struct DrawItem {
    first_vertex: u32,
    vertex_count: u32,
    mvp: Mat4,
    tint: Vec3,
}

/// A persistent depth attachment, recreated only when the viewport size
/// changes (unlike the color image view/framebuffer, which are temporaries
/// rebuilt every frame around the Slint-owned `wgpu::Texture` -- see
/// `Viewport::submit_frame`).
struct DepthTarget {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    width: u32,
    height: u32,
}

impl DepthTarget {
    unsafe fn new(ctx: &VulkanContext, width: u32, height: u32) -> Result<Self> {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(DEPTH_FORMAT)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { ctx.ash_device.create_image(&image_info, None) }
            .context("vkCreateImage (depth) failed")?;

        let requirements = unsafe { ctx.ash_device.get_image_memory_requirements(image) };
        let memory_type_index = find_memory_type_index(
            &ctx.memory_properties,
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type_index);
        let memory = unsafe { ctx.ash_device.allocate_memory(&alloc_info, None) }
            .context("vkAllocateMemory (depth) failed")?;
        unsafe { ctx.ash_device.bind_image_memory(image, memory, 0) }
            .context("vkBindImageMemory (depth) failed")?;

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(DEPTH_FORMAT)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { ctx.ash_device.create_image_view(&view_info, None) }
            .context("vkCreateImageView (depth) failed")?;

        Ok(Self { image, memory, view, width, height })
    }

    unsafe fn destroy(&self, device: &ash::Device) {
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Renders every renderable node of a `rafgra_core::Scene` into a
/// Slint-owned `wgpu::Texture` via a hand-built Vulkan pipeline sharing the
/// device/queue Slint's wgpu backend already has.
///
/// Vertices are uploaded in local (object) space, untransformed. Each
/// object's `view_proj * world` matrix is computed on the CPU and pushed to
/// the GPU as a push constant (`var<immediate>` in `shader.wgsl`) right
/// before its own `cmd_draw`, so the vertex shader does the actual
/// transform (and the hardware does the real perspective divide).
///
/// Owns its own 2-attachment (color + depth) render pass, command pool, and
/// a persistent depth image -- `origami-viewport`'s `OffscreenPass` only
/// supports a single color attachment, so correct inter-object occlusion
/// (not just per-object back-face culling) needs this instead of it.
pub struct Viewport {
    ctx: VulkanContext,
    render_pass: vk::RenderPass,
    command_pool: vk::CommandPool,
    depth: Option<DepthTarget>,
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
        let render_pass = unsafe { create_render_pass(&ctx.ash_device) }
            .context("failed to create render pass")?;

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(ctx.queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { ctx.ash_device.create_command_pool(&pool_info, None) }
            .context("failed to create command pool")?;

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
                render_pass,
                pipeline_layout,
                vertex_shader,
                fragment_shader,
            )
        }
        .context("failed to create graphics pipeline")?;

        Ok(Self {
            ctx: ctx.clone(),
            render_pass,
            command_pool,
            depth: None,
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
        scene: &mut Scene,
        camera: &Camera,
    ) -> Result<()> {
        let _ = (device, queue); // the actual draw goes through `self.ctx`'s raw ash handles.

        if width == 0 || height == 0 {
            return Ok(());
        }

        let aspect = width as f32 / height as f32;
        let view_proj = camera.projection_matrix(aspect) * camera.view_matrix();

        let mut vertices: Vec<Vertex> = Vec::new();
        let mut draws: Vec<DrawItem> = Vec::new();
        for (mesh, tint, world) in scene.renderables() {
            let first_vertex = vertices.len() as u32;
            vertices.extend_from_slice(&mesh.vertices);
            draws.push(DrawItem {
                first_vertex,
                vertex_count: mesh.vertices.len() as u32,
                mvp: view_proj * world,
                tint,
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

        unsafe { self.ensure_depth(width, height) }.context("failed to prepare depth target")?;
        unsafe { self.submit_frame(texture, width, height, &draws) }
            .context("failed to record/submit scene draw")
    }

    /// Lazily (re)creates the depth target when it's missing or the wrong size.
    unsafe fn ensure_depth(&mut self, width: u32, height: u32) -> Result<()> {
        let needs_recreate = match &self.depth {
            Some(depth) => depth.width != width || depth.height != height,
            None => true,
        };
        if needs_recreate {
            if let Some(old) = self.depth.take() {
                unsafe { old.destroy(&self.ctx.ash_device) };
            }
            self.depth = Some(unsafe { DepthTarget::new(&self.ctx, width, height) }?);
        }
        Ok(())
    }

    /// Renders `draws` into `texture`. Mirrors what `origami_viewport::
    /// OffscreenPass::render` does for a single color attachment (temp
    /// image view + framebuffer + command buffer, begin/end render pass,
    /// submit + fence wait, cleanup of those temporaries), extended with
    /// the persistent depth attachment from `self.depth`.
    ///
    /// # Safety
    /// `self.depth` must already be sized for `width`/`height` (see
    /// `ensure_depth`), and `texture` must be Vulkan-backed.
    unsafe fn submit_frame(
        &self,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
        draws: &[DrawItem],
    ) -> Result<()> {
        let device = &self.ctx.ash_device;
        let depth_view = self.depth.as_ref().context("depth target not ready")?.view;

        let hal_texture = unsafe { texture.as_hal::<wgpu_hal::api::Vulkan>() }
            .context("texture is not backed by Vulkan")?;
        let vk_image = unsafe { hal_texture.raw_handle() };

        let color_view_info = vk::ImageViewCreateInfo::default()
            .image(vk_image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(COLOR_FORMAT)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let color_view = unsafe { device.create_image_view(&color_view_info, None) }?;

        let attachments = [color_view, depth_view];
        let framebuffer_info = vk::FramebufferCreateInfo::default()
            .render_pass(self.render_pass)
            .attachments(&attachments)
            .width(width)
            .height(height)
            .layers(1);
        let framebuffer = unsafe { device.create_framebuffer(&framebuffer_info, None) }?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }?[0];

        let begin_info =
            vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { device.begin_command_buffer(cmd, &begin_info) }?;

        let clear_values = [
            vk::ClearValue {
                color: vk::ClearColorValue { float32: CLEAR_COLOR },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 },
            },
        ];
        let render_pass_begin_info = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .clear_values(&clear_values);
        unsafe {
            device.cmd_begin_render_pass(cmd, &render_pass_begin_info, vk::SubpassContents::INLINE);
        }

        let record_res = (|| -> Result<()> {
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
                device.cmd_set_viewport(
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
                device.cmd_set_scissor(
                    cmd,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    }],
                );
                let vertex_buffer = self
                    .vertex_buffer
                    .buffer()
                    .context("vertex buffer not ready")?
                    .buffer;
                device.cmd_bind_vertex_buffers(cmd, 0, &[vertex_buffer], &[0]);
                for draw in draws {
                    // [mvp columns (16 floats), tint (3 floats), padding (1 float)] = 20 floats = 80 bytes,
                    // matching shader.wgsl's `PushConstants { mvp: mat4x4<f32>, tint: vec4<f32> }`.
                    let mut push_constants = [0f32; 20];
                    push_constants[0..16].copy_from_slice(&draw.mvp.to_cols_array());
                    push_constants[16..19].copy_from_slice(&draw.tint.to_array());
                    let bytes = std::slice::from_raw_parts(
                        push_constants.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(&push_constants),
                    );
                    device.cmd_push_constants(
                        cmd,
                        self.pipeline_layout,
                        vk::ShaderStageFlags::VERTEX,
                        0,
                        bytes,
                    );
                    device.cmd_draw(cmd, draw.vertex_count, 1, draw.first_vertex, 0);
                }
            }
            Ok(())
        })();

        unsafe {
            device.cmd_end_render_pass(cmd);
            device.end_command_buffer(cmd)?;
        }

        if record_res.is_ok() {
            let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
            let submit_info = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            unsafe {
                device.queue_submit(self.ctx.queue, &[submit_info], fence)?;
                device.wait_for_fences(&[fence], true, u64::MAX)?;
                device.destroy_fence(fence, None);
            }
        }

        unsafe {
            device.free_command_buffers(self.command_pool, &[cmd]);
            device.destroy_framebuffer(framebuffer, None);
            device.destroy_image_view(color_view, None);
        }

        record_res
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
            if let Some(depth) = self.depth.take() {
                depth.destroy(&self.ctx.ash_device);
            }
            self.ctx.ash_device.destroy_command_pool(self.command_pool, None);
            self.ctx.ash_device.destroy_render_pass(self.render_pass, None);
        }
    }
}

unsafe fn create_render_pass(device: &ash::Device) -> Result<vk::RenderPass> {
    let color_attachment = vk::AttachmentDescription::default()
        .format(COLOR_FORMAT)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);

    let depth_attachment = vk::AttachmentDescription::default()
        .format(DEPTH_FORMAT)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::DONT_CARE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

    let attachments = [color_attachment, depth_attachment];

    let color_ref = vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    };
    let depth_ref = vk::AttachmentReference {
        attachment: 1,
        layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    };

    let subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(std::slice::from_ref(&color_ref))
        .depth_stencil_attachment(&depth_ref);

    let dependency = vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
        )
        .dst_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
        )
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        );

    let render_pass_info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(std::slice::from_ref(&subpass))
        .dependencies(std::slice::from_ref(&dependency));

    unsafe { device.create_render_pass(&render_pass_info, None) }.map_err(Into::into)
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
        vk::VertexInputAttributeDescription::default()
            .location(2)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(24),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(std::slice::from_ref(&binding))
        .vertex_attribute_descriptions(&attributes);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    // `front_face: COUNTER_CLOCKWISE` matches the CCW-from-outside winding
    // in `rafgra_core::mesh` directly: `Camera::projection_matrix` flips
    // the Y-down Vulkan convention a second time (see its doc comment) to
    // compensate for a display-level vertical flip, and that second flip
    // cancels the first at the vertex stage -- so, unlike before that fix,
    // winding here is no longer mirrored before rasterization. If a mesh
    // renders inverted/invisible, flip this to `CLOCKWISE` first.
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);

    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);

    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS)
        .depth_bounds_test_enable(false)
        .stencil_test_enable(false);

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
        .depth_stencil_state(&depth_stencil)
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
