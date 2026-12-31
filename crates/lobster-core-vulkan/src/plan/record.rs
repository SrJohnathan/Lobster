//! Gravação e submissão de um plano Vulkan em um único command buffer.

use std::time::Instant;

use ash::vk;
use lobster_core_backend::BackendError;

use crate::device::Context;
use crate::memory::{elapsed_ns, exec_error};
use crate::plan::descriptor::{BarrierTracker, full_barrier, update_descriptors};
use crate::plan::prepare::{prepare_params, prepare_readbacks, prepare_uploads};
use crate::plan::{PlanCommand, VulkanPlan};
use crate::profile;
use crate::shader::ShaderKind;

/// Aloca os conjuntos de descritores do commit, um por despacho.
fn allocate_descriptor_sets(
    context: &Context,
    dispatch_count: usize,
) -> Result<Vec<vk::DescriptorSet>, BackendError> {
    const OP: &str = "device_plan";
    // SAFETY: o pool do plano foi drenado por commits anteriores (cada commit
    // aguarda o fence) e o layout é compatível com o pipeline.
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
            .map_err(|err| exec_error(OP, format!("allocate_descriptor_sets: {err:?}")))
    }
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
    let prepare_end = Instant::now();

    let descriptor_sets = if dispatch_count > 0 {
        allocate_descriptor_sets(&plan.context, dispatch_count)?
    } else {
        Vec::new()
    };
    let descriptor_end = Instant::now();
    let mut dispatch_kinds: Vec<usize> = Vec::new();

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
        let profiling =
            profile::enabled() && context.timestamp_valid_bits > 0 && dispatch_count > 0;
        if profiling {
            profile::reset_timestamps(context, profile::timestamp_queries(dispatch_count as u32));
        }

        if let Some(staging) = upload_staging_buffer
            && let Some(jobs) = upload_jobs
        {
            for job in jobs {
                let region = vk::BufferCopy::default()
                    .src_offset(job.staging_offset)
                    .dst_offset(job.target_offset)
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
        // O rastreador começa forçado: o primeiro despacho depende das cópias
        // de upload de parâmetros e do cache K/V.
        let mut tracker = BarrierTracker::new();
        for command in &plan.commands {
            match command {
                PlanCommand::Dispatch(dispatch) => {
                    let (read_mask, write_mask) = dispatch.shader.slot_access();
                    let mut reads = [vk::Buffer::null(); ShaderKind::OPERAND_SLOTS];
                    let mut writes = [vk::Buffer::null(); ShaderKind::OPERAND_SLOTS];
                    let mut read_count = 0usize;
                    let mut write_count = 0usize;
                    for (slot, &buffer) in dispatch.buffers.iter().enumerate() {
                        if read_mask & (1u16 << slot) != 0 {
                            reads[read_count] = buffer;
                            read_count += 1;
                        }
                        if write_mask & (1u16 << slot) != 0 {
                            writes[write_count] = buffer;
                            write_count += 1;
                        }
                    }
                    tracker.dispatch(context, &reads[..read_count], &writes[..write_count]);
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
                    if profiling {
                        dispatch_kinds.push(dispatch.shader.index());
                        profile::write_timestamp(
                            context,
                            profile::timestamp_index(dispatch_index, false),
                        );
                    }
                    context.device.cmd_dispatch(
                        context.plan_command_buffer,
                        dispatch.groups[0],
                        dispatch.groups[1],
                        dispatch.groups[2],
                    );
                    if profiling {
                        profile::write_timestamp(
                            context,
                            profile::timestamp_index(dispatch_index, true),
                        );
                    }
                    dispatch_index += 1;
                }
                PlanCommand::Copy(copy) => {
                    tracker.copy(context, copy.source, copy.target);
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
            // A leitura para staging é sempre barrada: os tensores lidos podem
            // ter sido escritos antes de qualquer barreira anterior.
            full_barrier(context);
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

        let record_end = Instant::now();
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
        let submit_end = Instant::now();
        context.wait_fence(OP, context.plan_fence)?;
        let wait_end = Instant::now();
        if profiling {
            profile::finish_gpu_profile(context, &dispatch_kinds, dispatch_count as u32);
        }
        if profile::enabled() {
            let copies = plan
                .commands
                .iter()
                .filter(|command| matches!(command, PlanCommand::Copy(_)))
                .count();
            profile::line(format_args!(
                "plan dispatches={} copies={} barriers={} readbacks={} prepare={:.1}us desc={:.1}us record={:.1}us submit={:.1}us wait={:.1}us total={:.1}us cache_hits={} cache_misses={} cache_evictions={} cache_budget={}",
                dispatch_count,
                copies,
                tracker.emitted(),
                readback_jobs.len(),
                profile::micros(commit_start, prepare_end),
                profile::micros(prepare_end, descriptor_end),
                profile::micros(descriptor_end, record_end),
                profile::micros(record_end, submit_end),
                profile::micros(submit_end, wait_end),
                profile::micros(commit_start, wait_end),
                context.metrics.weight_cache_hits,
                context.metrics.weight_cache_misses,
                context.metrics.weight_cache_evictions,
                context.weight_cache.budget(),
            ));
        }
    }

    let elapsed = elapsed_ns(plan.started);
    let commit_ns = elapsed_ns(commit_start);
    let context = &mut *plan.context;
    context.metrics.dispatches = context
        .metrics
        .dispatches
        .saturating_add(dispatch_count as u64);
    context.metrics.syncs = context.metrics.syncs.saturating_add(1);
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
