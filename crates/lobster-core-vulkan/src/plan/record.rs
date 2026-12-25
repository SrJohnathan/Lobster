//! Gravação e submissão de um plano Vulkan em um único command buffer.

use std::time::Instant;

use ash::vk;
use lobster_core_backend::BackendError;

use crate::device::Context;
use crate::memory::{elapsed_ns, exec_error};
use crate::plan::prepare::{prepare_params, prepare_readbacks, prepare_uploads};
use crate::plan::{PlanCommand, VulkanPlan};

/// Emite uma barreira de memória entre estágios do command buffer.
fn barrier(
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
fn update_descriptors(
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

/// Grava todas as operações do plano e executa uma única submissão.
pub(super) fn commit(plan: &mut VulkanPlan<'_>) -> Result<(), BackendError> {
    const OP: &str = "device_plan";
    if plan.committed {
        return Err(exec_error(OP, "plano já foi submetido".to_owned()));
    }
    let commit_start = Instant::now();
    let (params_buffer, dispatch_count) = prepare_params(plan)?;
    let upload_staging = prepare_uploads(plan)?;
    let readback_jobs = prepare_readbacks(plan)?;
    let readback_staging_index = if readback_jobs.is_empty() {
        None
    } else {
        Some(plan.stagings.len() - 1)
    };
    let upload_staging_buffer = upload_staging
        .as_ref()
        .map(|(index, _)| plan.stagings[*index].buffer);
    let upload_jobs = upload_staging.as_ref().map(|(_, jobs)| jobs);
    let readback_staging_buffer = readback_staging_index.map(|index| plan.stagings[index].buffer);

    let descriptor_sets = if dispatch_count > 0 {
        let context = &plan.context;
        // SAFETY: o pool do plano foi drenado por commits anteriores (cada
        // commit aguarda o fence) e o layout é compatível com o pipeline.
        unsafe {
            context
                .device
                .reset_descriptor_pool(
                    context.plan_descriptor_pool,
                    vk::DescriptorPoolResetFlags::empty(),
                )
                .map_err(|err| exec_error(OP, format!("reset_descriptor_pool: {err:?}")))?;
            let layouts = vec![context.descriptor_set_layout; dispatch_count];
            context
                .device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(context.plan_descriptor_pool)
                        .set_layouts(&layouts),
                )
                .map_err(|err| exec_error(OP, format!("allocate_descriptor_sets: {err:?}")))?
        }
    } else {
        Vec::new()
    };

    // SAFETY: o command buffer, o fence e o pool de descritores são exclusivos
    // do contexto (mutex); todos os buffers e stagings estão vivos até o fim do
    // plano e foram dimensionados para as cópias/despachos registrados.
    unsafe {
        let context = &*plan.context;
        context
            .device
            .reset_command_buffer(
                context.plan_command_buffer,
                vk::CommandBufferResetFlags::empty(),
            )
            .map_err(|err| exec_error(OP, format!("reset_command_buffer: {err:?}")))?;
        context
            .device
            .begin_command_buffer(
                context.plan_command_buffer,
                &vk::CommandBufferBeginInfo::default(),
            )
            .map_err(|err| exec_error(OP, format!("begin_command_buffer: {err:?}")))?;

        if let Some(staging) = upload_staging_buffer
            && let Some(jobs) = upload_jobs
        {
            for job in jobs {
                let region = vk::BufferCopy::default()
                    .src_offset(job.staging_offset)
                    .dst_offset(0)
                    .size(job.size);
                context.device.cmd_copy_buffer(
                    context.plan_command_buffer,
                    staging,
                    job.target,
                    std::slice::from_ref(&region),
                );
            }
        }

        let mut dispatch_index = 0usize;
        for command in &plan.commands {
            match command {
                PlanCommand::Dispatch(dispatch) => {
                    barrier(
                        context,
                        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                    );
                    let set = descriptor_sets[dispatch_index];
                    update_descriptors(
                        context,
                        set,
                        params_buffer,
                        (dispatch_index * 64) as u64,
                        dispatch.buffers,
                        dispatch.sizes,
                    );
                    context.device.cmd_bind_pipeline(
                        context.plan_command_buffer,
                        vk::PipelineBindPoint::COMPUTE,
                        context.pipelines[dispatch.shader.index()],
                    );
                    context.device.cmd_bind_descriptor_sets(
                        context.plan_command_buffer,
                        vk::PipelineBindPoint::COMPUTE,
                        context.pipeline_layout,
                        0,
                        std::slice::from_ref(&set),
                        &[],
                    );
                    context.device.cmd_dispatch(
                        context.plan_command_buffer,
                        dispatch.groups[0],
                        dispatch.groups[1],
                        dispatch.groups[2],
                    );
                    dispatch_index += 1;
                }
                PlanCommand::Copy(copy) => {
                    barrier(
                        context,
                        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                    );
                    let regions: Vec<vk::BufferCopy> = copy
                        .regions
                        .iter()
                        .map(|region| {
                            vk::BufferCopy::default()
                                .src_offset(region.src_offset)
                                .dst_offset(region.dst_offset)
                                .size(region.size)
                        })
                        .collect();
                    context.device.cmd_copy_buffer(
                        context.plan_command_buffer,
                        copy.source,
                        copy.target,
                        &regions,
                    );
                }
            }
        }

        if let Some(staging) = readback_staging_buffer {
            barrier(
                context,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
            );
            for job in &readback_jobs {
                let region = vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(job.staging_offset)
                    .size(job.size);
                context.device.cmd_copy_buffer(
                    context.plan_command_buffer,
                    job.target,
                    staging,
                    std::slice::from_ref(&region),
                );
            }
        }

        context
            .device
            .end_command_buffer(context.plan_command_buffer)
            .map_err(|err| exec_error(OP, format!("end_command_buffer: {err:?}")))?;
        context
            .device
            .reset_fences(std::slice::from_ref(&context.plan_fence))
            .map_err(|err| exec_error(OP, format!("reset_fences: {err:?}")))?;
        let submit = vk::SubmitInfo::default()
            .command_buffers(std::slice::from_ref(&context.plan_command_buffer));
        context
            .device
            .queue_submit(
                context.queue,
                std::slice::from_ref(&submit),
                context.plan_fence,
            )
            .map_err(|err| exec_error(OP, format!("queue_submit: {err:?}")))?;
        context.wait_fence(OP, context.plan_fence)?;
    }

    let elapsed = elapsed_ns(plan.started);
    let commit_ns = elapsed_ns(commit_start);
    let context = &mut *plan.context;
    context.metrics.dispatches = context
        .metrics
        .dispatches
        .saturating_add(dispatch_count as u64);
    context.metrics.total_ns = context.metrics.total_ns.saturating_add(elapsed);
    context.metrics.dispatch_ns = context.metrics.dispatch_ns.saturating_add(commit_ns);
    let upload_bytes: u64 = plan.uploads.iter().map(|u| u.data.len() as u64).sum();
    let download_bytes: u64 = plan.readbacks.iter().map(|slot| slot.size as u64).sum();
    context.metrics.upload_bytes = context.metrics.upload_bytes.saturating_add(upload_bytes);
    context.metrics.download_bytes = context
        .metrics
        .download_bytes
        .saturating_add(download_bytes);
    plan.committed = true;
    Ok(())
}
