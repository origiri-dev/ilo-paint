use std::collections::HashMap;
use std::ffi::CString;
use std::sync::Arc;

use anyhow::{Context, Result};
use ash::vk;
use glam::{Mat4, Vec3};
use origiri_viewport::VulkanContext;
use origiri_viewport::vulkan::buffer::{GrowableInstanceBuffer, compile_spirv, find_memory_type_index};
use laminis_core::{Texture, Vertex};
use laminis_scene::{Camera, Scene};

const SHADER_SRC: &str = include_str!("shader.wgsl");
const PUSH_CONSTANT_SIZE: u32 = 80; // one `mat4x4<f32>` (64 bytes) + one `vec4<f32>` tint (16 bytes)
const COLOR_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
const CLEAR_COLOR: [f32; 4] = [0.05, 0.05, 0.08, 1.0];
const CHECKER_SIZE: u32 = 8; // 8x8 placeholder texture, RGBA8
const MAX_TEXTURES: u32 = 16; // default placeholder + up to 15 distinct material textures

/// One scene object's draw: a range into the shared vertex buffer, the
/// `view * projection * world` matrix and selection-highlight tint pushed
/// to the GPU just before it, and which texture's descriptor set to bind
/// (may differ per draw now that materials can hold their own texture).
struct DrawItem {
    first_vertex: u32,
    vertex_count: u32,
    mvp: Mat4,
    tint: Vec3,
    descriptor_set: vk::DescriptorSet,
    /// Drawn with the depth-test-disabled `overlay_pipeline`, after every
    /// other draw -- for overlay geometry (the gizmo) that must stay
    /// visible regardless of what else occupies that pixel.
    always_on_top: bool,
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

/// A texture fully resident on the GPU, with its own descriptor set bound
/// to it -- different draws can need different textures, so (unlike the
/// shared pipeline/sampler/layout) this isn't a singleton.
struct GpuTexture {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    descriptor_set: vk::DescriptorSet,
}

impl GpuTexture {
    unsafe fn destroy(&self, device: &ash::Device) {
        // Not destroying `descriptor_set` here -- it's freed implicitly
        // when the shared `descriptor_pool` that allocated it is destroyed.
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Uploads `texture`'s pixels to a new device-local, `SHADER_READ_ONLY`-
/// ready image via the standard staging-buffer + layout-transition-barrier
/// pattern. Doesn't allocate a descriptor set -- see
/// `allocate_texture_descriptor_set`.
///
/// # Safety
/// `command_pool` must belong to `ctx.ash_device` and `ctx.queue` must
/// accept graphics/transfer commands from it.
unsafe fn upload_texture(
    ctx: &VulkanContext,
    command_pool: vk::CommandPool,
    texture: &Texture,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView)> {
    let device = &ctx.ash_device;
    let (width, height) = (texture.width, texture.height);
    let pixels = &texture.pixels;

    // Host-visible staging buffer, torn down at the end of this function.
    let staging_info = vk::BufferCreateInfo::default()
        .size(pixels.len() as u64)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let staging_buffer =
        unsafe { device.create_buffer(&staging_info, None) }.context("vkCreateBuffer (staging) failed")?;
    let staging_reqs = unsafe { device.get_buffer_memory_requirements(staging_buffer) };
    let staging_mem_type = find_memory_type_index(
        &ctx.memory_properties,
        staging_reqs.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let staging_memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(staging_reqs.size)
                .memory_type_index(staging_mem_type),
            None,
        )
    }
    .context("vkAllocateMemory (staging) failed")?;
    unsafe { device.bind_buffer_memory(staging_buffer, staging_memory, 0) }
        .context("vkBindBufferMemory (staging) failed")?;
    unsafe {
        let ptr = device
            .map_memory(staging_memory, 0, staging_reqs.size, vk::MemoryMapFlags::empty())
            .context("vkMapMemory (staging) failed")?;
        std::ptr::copy_nonoverlapping(pixels.as_ptr(), ptr.cast::<u8>(), pixels.len());
        device.unmap_memory(staging_memory);
    }

    // Device-local destination image.
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(COLOR_FORMAT)
        .extent(vk::Extent3D { width, height, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let image =
        unsafe { device.create_image(&image_info, None) }.context("vkCreateImage (texture) failed")?;
    let image_reqs = unsafe { device.get_image_memory_requirements(image) };
    let image_mem_type = find_memory_type_index(
        &ctx.memory_properties,
        image_reqs.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(image_reqs.size)
                .memory_type_index(image_mem_type),
            None,
        )
    }
    .context("vkAllocateMemory (texture) failed")?;
    unsafe { device.bind_image_memory(image, memory, 0) }
        .context("vkBindImageMemory (texture) failed")?;

    let subresource_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };

    // One-shot command buffer: UNDEFINED -> TRANSFER_DST, copy, TRANSFER_DST -> SHADER_READ_ONLY.
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }?[0];
    unsafe {
        device.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
    }?;

    let to_dst = vk::ImageMemoryBarrier::default()
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(subresource_range)
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_dst],
        );
    }

    let region = vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(vk::Extent3D { width, height, depth: 1 });
    unsafe {
        device.cmd_copy_buffer_to_image(
            cmd,
            staging_buffer,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
    }

    let to_shader_read = vk::ImageMemoryBarrier::default()
        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(subresource_range)
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ);
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_shader_read],
        );
    }

    unsafe { device.end_command_buffer(cmd) }?;
    let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
    let submit_info = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
    unsafe {
        device.queue_submit(ctx.queue, &[submit_info], fence)?;
        device.wait_for_fences(&[fence], true, u64::MAX)?;
        device.destroy_fence(fence, None);
        device.free_command_buffers(command_pool, &[cmd]);
    }

    unsafe {
        device.destroy_buffer(staging_buffer, None);
        device.free_memory(staging_memory, None);
    }

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(COLOR_FORMAT)
        .subresource_range(subresource_range);
    let view = unsafe { device.create_image_view(&view_info, None) }
        .context("vkCreateImageView (texture) failed")?;

    Ok((image, memory, view))
}

/// Allocates one descriptor set from `pool` (using `layout`) and writes it
/// to point at `view`/`sampler`. Separate from `upload_texture` so both
/// the default placeholder and per-material textures share this path.
///
/// # Safety
/// `pool` must have room for one more set of `layout`'s shape (one
/// `SAMPLED_IMAGE` + one `SAMPLER`).
unsafe fn allocate_texture_descriptor_set(
    ctx: &VulkanContext,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
    sampler: vk::Sampler,
    view: vk::ImageView,
) -> Result<vk::DescriptorSet> {
    let set_layouts = [layout];
    let descriptor_set = unsafe {
        ctx.ash_device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&set_layouts),
        )
    }
    .context("failed to allocate descriptor set")?[0];

    let image_info =
        [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let sampler_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&image_info),
        vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&sampler_info),
    ];
    unsafe { ctx.ash_device.update_descriptor_sets(&writes, &[]) };

    Ok(descriptor_set)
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
/// a persistent depth image -- `origiri-viewport`'s `OffscreenPass` only
/// supports a single color attachment, so correct inter-object occlusion
/// (not just per-object back-face culling) needs this instead of it.
pub struct Viewport {
    ctx: VulkanContext,
    render_pass: vk::RenderPass,
    command_pool: vk::CommandPool,
    depth: Option<DepthTarget>,
    default_texture: GpuTexture,
    /// Keyed by `Arc::as_ptr(&texture) as usize` -- same-`Arc` identity,
    /// not content hashing (see `ensure_material_texture`).
    material_textures: HashMap<usize, GpuTexture>,
    sampler: vk::Sampler,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// Same shaders/layout as `pipeline`, but with depth testing/writing
    /// disabled -- used for `always_on_top` draws (the gizmo), bound
    /// after every normal draw so they render on top regardless of what
    /// else is at that pixel.
    overlay_pipeline: vk::Pipeline,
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

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::REPEAT)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .min_lod(0.0)
            .max_lod(0.0)
            .mip_lod_bias(0.0)
            .anisotropy_enable(false)
            .compare_enable(false)
            .compare_op(vk::CompareOp::ALWAYS)
            .unnormalized_coordinates(false);
        let sampler = unsafe { ctx.ash_device.create_sampler(&sampler_info, None) }
            .context("failed to create sampler")?;

        let descriptor_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let descriptor_set_layout = unsafe {
            ctx.ash_device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&descriptor_bindings),
                None,
            )
        }
        .context("failed to create descriptor set layout")?;

        // Default placeholder + up to 15 distinct material textures -- a
        // fixed cap, not dynamic growth; `ensure_material_texture` falls
        // back to the default if it's ever exceeded.
        let descriptor_pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: MAX_TEXTURES },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: MAX_TEXTURES },
        ];
        let descriptor_pool = unsafe {
            ctx.ash_device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&descriptor_pool_sizes)
                    .max_sets(MAX_TEXTURES),
                None,
            )
        }
        .context("failed to create descriptor pool")?;

        let default_texture_data =
            Texture::checkerboard(CHECKER_SIZE, [230, 230, 230, 255], [50, 50, 50, 255]);
        let (image, memory, view) = unsafe { upload_texture(ctx, command_pool, &default_texture_data) }
            .context("failed to upload default placeholder texture")?;
        let descriptor_set = unsafe {
            allocate_texture_descriptor_set(ctx, descriptor_pool, descriptor_set_layout, sampler, view)
        }
        .context("failed to allocate default texture's descriptor set")?;
        let default_texture = GpuTexture { image, memory, view, descriptor_set };

        let set_layouts = [descriptor_set_layout];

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
                    .set_layouts(&set_layouts)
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
                true,
            )
        }
        .context("failed to create graphics pipeline")?;
        let overlay_pipeline = unsafe {
            create_pipeline(
                &ctx.ash_device,
                render_pass,
                pipeline_layout,
                vertex_shader,
                fragment_shader,
                false,
            )
        }
        .context("failed to create overlay graphics pipeline")?;

        Ok(Self {
            ctx: ctx.clone(),
            render_pass,
            command_pool,
            depth: None,
            default_texture,
            material_textures: HashMap::new(),
            sampler,
            descriptor_set_layout,
            descriptor_pool,
            pipeline_layout,
            pipeline,
            overlay_pipeline,
            vertex_shader,
            fragment_shader,
            vertex_buffer: GrowableInstanceBuffer::default(),
        })
    }

    /// Returns the descriptor set to bind for `texture`, uploading it (and
    /// allocating a new descriptor set for it) on first use. Cached by
    /// `Arc` pointer identity -- cloning the same `Arc<rafgra_core::
    /// Texture>` onto multiple materials shares one GPU upload; two
    /// separately-constructed `Texture`s with identical pixels would not
    /// (not worth deduplicating by content yet).
    ///
    /// Falls back to `self.default_texture`'s descriptor set (logging via
    /// `eprintln!`) on any failure, including exceeding `MAX_TEXTURES` --
    /// a missing/over-budget texture degrading to the placeholder beats
    /// crashing or blanking the whole frame.
    ///
    /// # Safety
    /// Must be called with the same `ctx`/device this `Viewport` was built
    /// with still live.
    unsafe fn ensure_material_texture(&mut self, texture: &Arc<Texture>) -> vk::DescriptorSet {
        let key = Arc::as_ptr(texture) as usize;
        if let Some(existing) = self.material_textures.get(&key) {
            return existing.descriptor_set;
        }

        let uploaded = (|| -> Result<GpuTexture> {
            let (image, memory, view) = unsafe { upload_texture(&self.ctx, self.command_pool, texture) }?;
            let descriptor_set = unsafe {
                allocate_texture_descriptor_set(
                    &self.ctx,
                    self.descriptor_pool,
                    self.descriptor_set_layout,
                    self.sampler,
                    view,
                )
            }?;
            Ok(GpuTexture { image, memory, view, descriptor_set })
        })();

        match uploaded {
            Ok(gpu_texture) => {
                let descriptor_set = gpu_texture.descriptor_set;
                self.material_textures.insert(key, gpu_texture);
                descriptor_set
            }
            Err(err) => {
                eprintln!("rafgra-viewport: failed to upload material texture, using default: {err:#}");
                self.default_texture.descriptor_set
            }
        }
    }

    /// Dynamically updates the pixel data of an existing GPU material texture.
    /// Re-uses existing image, memory, and descriptor set without reallocating.
    ///
    /// # Safety
    /// Must be called with a valid `texture` and `ctx`/device still live.
    pub unsafe fn update_material_texture(
        &mut self,
        texture: &Arc<Texture>,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<()> {
        let key = Arc::as_ptr(texture) as usize;
        if !self.material_textures.contains_key(&key) {
            unsafe {
                self.ensure_material_texture(texture);
            }
        }
        let Some(gpu_tex) = self.material_textures.get(&key) else {
            return Ok(());
        };
        let device = &self.ctx.ash_device;

        let staging_info = vk::BufferCreateInfo::default()
            .size(pixels.len() as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let staging_buffer = unsafe { device.create_buffer(&staging_info, None) }
            .context("vkCreateBuffer (dynamic texture staging) failed")?;
        let staging_reqs = unsafe { device.get_buffer_memory_requirements(staging_buffer) };
        let staging_mem_type = find_memory_type_index(
            &self.ctx.memory_properties,
            staging_reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let staging_memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(staging_reqs.size)
                    .memory_type_index(staging_mem_type),
                None,
            )
        }
        .context("vkAllocateMemory (dynamic texture staging) failed")?;
        unsafe { device.bind_buffer_memory(staging_buffer, staging_memory, 0) }
            .context("vkBindBufferMemory (dynamic texture staging) failed")?;

        unsafe {
            let ptr = device
                .map_memory(staging_memory, 0, staging_reqs.size, vk::MemoryMapFlags::empty())
                .context("vkMapMemory (dynamic texture staging) failed")?;
            std::ptr::copy_nonoverlapping(pixels.as_ptr(), ptr.cast::<u8>(), pixels.len());
            device.unmap_memory(staging_memory);
        }

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }?[0];
        unsafe {
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }?;

        let subresource_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        let to_dst = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(gpu_tex.image)
            .subresource_range(subresource_range)
            .src_access_mask(vk::AccessFlags::SHADER_READ)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);

        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
        }

        let region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D { width, height, depth: 1 });

        unsafe {
            device.cmd_copy_buffer_to_image(
                cmd,
                staging_buffer,
                gpu_tex.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }

        let to_shader_read = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(gpu_tex.image)
            .subresource_range(subresource_range)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ);

        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_shader_read],
            );
        }

        unsafe { device.end_command_buffer(cmd) }?;
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        let submit_info = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
        unsafe {
            device.queue_submit(self.ctx.queue, &[submit_info], fence)?;
            device.wait_for_fences(&[fence], true, u64::MAX)?;
            device.destroy_fence(fence, None);
            device.free_command_buffers(self.command_pool, &[cmd]);
            device.destroy_buffer(staging_buffer, None);
            device.free_memory(staging_memory, None);
        }

        Ok(())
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
        for renderable in scene.renderables() {
            let first_vertex = vertices.len() as u32;
            vertices.extend_from_slice(&renderable.mesh.vertices);
            let descriptor_set = match &renderable.texture {
                Some(texture) => unsafe { self.ensure_material_texture(texture) },
                None => self.default_texture.descriptor_set,
            };
            draws.push(DrawItem {
                first_vertex,
                vertex_count: renderable.mesh.vertices.len() as u32,
                mvp: view_proj * renderable.world,
                tint: renderable.tint,
                descriptor_set,
                always_on_top: renderable.always_on_top,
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

    /// Renders `draws` into `texture`. Mirrors what `origiri_viewport::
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

                let issue_draw = |draw: &DrawItem| {
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        0,
                        &[draw.descriptor_set],
                        &[],
                    );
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
                };

                // Normal (depth-tested) draws first, then overlay draws
                // (the gizmo) with depth testing disabled, so they render
                // on top regardless of what else is at that pixel -- see
                // `overlay_pipeline`.
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
                for draw in draws.iter().filter(|d| !d.always_on_top) {
                    issue_draw(draw);
                }
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.overlay_pipeline);
                for draw in draws.iter().filter(|d| d.always_on_top) {
                    issue_draw(draw);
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
            self.ctx.ash_device.destroy_pipeline(self.overlay_pipeline, None);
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
            for gpu_texture in self.material_textures.values() {
                gpu_texture.destroy(&self.ctx.ash_device);
            }
            self.ctx.ash_device.destroy_descriptor_pool(self.descriptor_pool, None);
            self.ctx
                .ash_device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.ctx.ash_device.destroy_sampler(self.sampler, None);
            self.default_texture.destroy(&self.ctx.ash_device);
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
    depth_test: bool,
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
        .depth_test_enable(depth_test)
        .depth_write_enable(depth_test)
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
