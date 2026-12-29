//! Barreiras e atualização de descritores do plano Vulkan.

use ash::vk;

use crate::device::Context;

/// Emite uma barreira de memória entre estágios do command buffer.
pub(super) fn barrier(
    context: &Context,
    src_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_stage: vk::PipelineStageFlags,
    dst_access: vk::AccessFlags,
) {
    let memory = vk::MemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access);
    // SAFETY: o command buffer pertence ao contexto e está em gravação; a
    // barreira usa apenas flags de estágio/acesso válidas.
    unsafe {
        context.device.cmd_pipeline_barrier(
            context.plan_command_buffer,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            std::slice::from_ref(&memory),
            &[],
            &[],
        );
    }
}

/// Atualiza um conjunto de descritores com os buffers de um despacho.
pub(super) fn update_descriptors(
    context: &Context,
    set: vk::DescriptorSet,
    params_buffer: vk::Buffer,
    params_offset: u64,
    buffers: [vk::Buffer; 4],
    sizes: [u64; 4],
) {
    let descriptor_buffers = [
        vk::DescriptorBufferInfo::default()
            .buffer(params_buffer)
            .offset(params_offset)
            .range(64),
        vk::DescriptorBufferInfo::default()
            .buffer(buffers[0])
            .offset(0)
            .range(sizes[0]),
        vk::DescriptorBufferInfo::default()
            .buffer(buffers[1])
            .offset(0)
            .range(sizes[1]),
        vk::DescriptorBufferInfo::default()
            .buffer(buffers[2])
            .offset(0)
            .range(sizes[2]),
        vk::DescriptorBufferInfo::default()
            .buffer(buffers[3])
            .offset(0)
            .range(sizes[3]),
    ];
    let writes: Vec<vk::WriteDescriptorSet<'_>> = (0..5usize)
        .map(|binding| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&descriptor_buffers[binding]))
        })
        .collect();
    // SAFETY: os descritores referenciam buffers do plano, todos vivos até o
    // commit; o conjunto acabou de ser alocado do pool do plano.
    unsafe { context.device.update_descriptor_sets(&writes, &[]) };
}
