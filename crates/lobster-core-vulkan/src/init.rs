//! Criação dos objetos persistentes do contexto Vulkan e dos pipelines.
//!
//! Este módulo completa [`Context::create`] com os handles que permanecem
//! vivos durante toda a vida do backend: pool e command buffers, fences,
//! descritores, layout de pipeline e buffer fictício.

use ash::vk;

use crate::context::device_error;
use crate::device::Context;
use crate::error::VulkanError;

impl Context {
    /// Cria os objetos persistentes do contexto e os pipelines de computação.
    ///
    /// Em caso de erro, os handles já armazenados nos campos do contexto são
    /// liberados por `Drop`; os que ainda não foram armazenados são destruídos
    /// antes de propagar o erro.
    pub(crate) fn initialize(&mut self, queue_family: u32) -> Result<(), VulkanError> {
        // SAFETY: todos os handles derivam de `self.device`; cada campo é
        // armazenado imediatamente para destruição em `Drop`.
        let (dummy_buffer, dummy_memory) = unsafe {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            self.command_pool = self
                .device
                .create_command_pool(&pool_info, None)
                .map_err(|err| device_error("create_command_pool", err))?;
            let buffers = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(3),
                )
                .map_err(|err| device_error("allocate_command_buffers", err))?;
            self.command_buffer = buffers[0];
            self.copy_command_buffer = buffers[1];
            self.plan_command_buffer = buffers[2];
            self.fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|err| device_error("create_fence", err))?;
            self.copy_fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|err| device_error("create_fence", err))?;
            self.plan_fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|err| device_error("create_fence", err))?;

            let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0
                ..crate::shader::ShaderKind::BINDING_COUNT as u32)
                .map(|binding| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            self.descriptor_set_layout = self
                .device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|err| device_error("create_descriptor_set_layout", err))?;
            let pool_size = vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: crate::shader::ShaderKind::BINDING_COUNT as u32,
            };
            self.descriptor_pool = self
                .device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(std::slice::from_ref(&pool_size)),
                    None,
                )
                .map_err(|err| device_error("create_descriptor_pool", err))?;
            let plan_pool_size = vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: (crate::shader::ShaderKind::BINDING_COUNT as u32)
                    * crate::plan::PLAN_MAX_DISPATCHES,
            };
            self.plan_descriptor_pool = self
                .device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(crate::plan::PLAN_MAX_DISPATCHES)
                        .pool_sizes(std::slice::from_ref(&plan_pool_size)),
                    None,
                )
                .map_err(|err| device_error("create_plan_descriptor_pool", err))?;
            self.plan_query_pool = self
                .device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(crate::plan::PLAN_MAX_DISPATCHES * 2),
                    None,
                )
                .map_err(|err| device_error("create_query_pool", err))?;
            let sets = self
                .device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.descriptor_pool)
                        .set_layouts(std::slice::from_ref(&self.descriptor_set_layout)),
                )
                .map_err(|err| device_error("allocate_descriptor_sets", err))?;
            self.descriptor_set = sets[0];
            self.pipeline_layout = self
                .device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&self.descriptor_set_layout)),
                    None,
                )
                .map_err(|err| device_error("create_pipeline_layout", err))?;
            // Buffer fictício para bindings não usados; fica em memória
            // host-visível e recebe zero antes de qualquer despacho.
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let dummy = self
                .allocate_host_raw(4, usage)
                .map_err(|err| VulkanError::Device(err.to_string()))?;
            self.write_staging_regions("vulkan", &dummy, &[(0, 4, &[0u8; 4])])
                .map_err(|err| VulkanError::Device(err.to_string()))?;
            // O buffer fictício não usa o mapeamento persistente depois da
            // inicialização; desmapeia antes de guardar os handles no contexto.
            self.device.unmap_memory(dummy.memory);
            (dummy.buffer, dummy.memory)
        };

        self.dummy_buffer = dummy_buffer;
        self.dummy_memory = dummy_memory;
        self.create_pipelines()
    }
}
