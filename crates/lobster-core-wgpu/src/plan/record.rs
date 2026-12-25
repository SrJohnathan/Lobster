//! Gravação e submissão de um plano WGPU em um único encoder/submit.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use lobster_core_backend::BackendError;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindingResource, Buffer, BufferAsyncError,
    BufferBinding, BufferSize, BufferUsages, CommandEncoderDescriptor, ComputePassDescriptor,
    MapMode, PollType,
};

use crate::device::{BindGroupKey, Context};
use crate::host::params_to_bytes;
use crate::memory::{elapsed_ns, exec_error};
use crate::plan::tensor::{STORAGE_USAGE, write_bytes};
use crate::plan::{PlanCommand, ReadbackSlot, WgpuPlan};

/// Alinhamento de cada bloco de parâmetros dentro do buffer compartilhado.
const PARAMS_STRIDE: u64 = 256;

/// Cópia de um tensor do plano para o buffer de readback.
struct ReadbackCopy {
    source: Buffer,
    offset: u64,
    size: u64,
}

/// Prepara o buffer de parâmetros e devolve o total de despachos.
fn prepare_params(plan: &mut WgpuPlan<'_>) -> Result<(Option<(Buffer, u64)>, usize), BackendError> {
    const OP: &str = "device_plan";
    let dispatch_count = plan
        .commands
        .iter()
        .filter(|command| matches!(command, PlanCommand::Dispatch(_)))
        .count();
    if dispatch_count == 0 {
        return Ok((None, 0));
    }
    let bytes = dispatch_count as u64 * PARAMS_STRIDE;
    let alloc = plan.context.create_temp(OP, bytes, STORAGE_USAGE)?;
    let buffer = alloc.buffer.clone();
    plan.scratch_allocs.push(alloc);
    let mut data = vec![0u8; bytes as usize];
    let mut index = 0usize;
    for command in &plan.commands {
        if let PlanCommand::Dispatch(dispatch) = command {
            let offset = index * PARAMS_STRIDE as usize;
            let params = params_to_bytes(dispatch.params);
            data[offset..offset + 64].copy_from_slice(&params);
            index += 1;
        }
    }
    write_bytes(plan, OP, &buffer, 0, &data)?;
    plan.context.metrics.upload_bytes = plan.context.metrics.upload_bytes.saturating_add(bytes);
    Ok((Some((buffer, bytes)), dispatch_count))
}

/// Prepara os readbacks e devolve as cópias a gravar após a computação.
fn prepare_readbacks(
    plan: &mut WgpuPlan<'_>,
) -> Result<(Option<Buffer>, Vec<ReadbackCopy>), BackendError> {
    const OP: &str = "device_plan";
    if plan.readback_requests.is_empty() {
        return Ok((None, Vec::new()));
    }
    let mut total = 0u64;
    let mut entries = Vec::with_capacity(plan.readback_requests.len());
    for request in &plan.readback_requests {
        let tensor = plan.tensor(request.tensor, OP)?;
        let size = tensor.len.saturating_mul(4) as u64;
        total = total
            .checked_add(size)
            .ok_or_else(|| exec_error(OP, "readbacks excedem u64".to_owned()))?;
        entries.push((request.tensor, tensor.buffer.clone(), tensor.len, size));
    }
    let usage = BufferUsages::MAP_READ | BufferUsages::COPY_DST;
    let readback = plan.context.create_temp(OP, total, usage)?;
    let readback_buffer = readback.buffer.clone();
    plan.scratch_allocs.push(readback);
    let mut slots = Vec::with_capacity(entries.len());
    let mut jobs = Vec::with_capacity(entries.len());
    let mut offset = 0u64;
    for (tensor, buffer, len, size) in entries {
        slots.push(ReadbackSlot {
            tensor,
            offset,
            size: size as usize,
            len,
        });
        jobs.push(ReadbackCopy {
            source: buffer,
            offset,
            size,
        });
        offset += size;
    }
    plan.readbacks = slots;
    Ok((Some(readback_buffer), jobs))
}

/// Mapeia o buffer de readback e copia `len` bytes para o host.
fn map_readback(
    device: &wgpu::Device,
    op: &'static str,
    buffer: &Buffer,
    len: usize,
) -> Result<Vec<u8>, BackendError> {
    let slice = buffer.slice(..len as u64);
    let (sender, receiver) = mpsc::channel::<Result<(), BufferAsyncError>>();
    slice.map_async(MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device
        .poll(PollType::wait_indefinitely())
        .map_err(|err| exec_error(op, format!("poll: {err}")))?;
    let result = match receiver.try_recv() {
        Ok(result) => result,
        Err(_) => {
            device
                .poll(PollType::wait_indefinitely())
                .map_err(|err| exec_error(op, format!("poll: {err}")))?;
            match receiver.recv_timeout(Duration::from_secs(30)) {
                Ok(result) => result,
                Err(_) => {
                    return Err(exec_error(
                        op,
                        "callback de mapeamento do buffer não foi chamado".to_owned(),
                    ));
                }
            }
        }
    };
    result.map_err(|err| exec_error(op, format!("map_async: {err}")))?;
    let view = slice.get_mapped_range();
    let bytes = view[..len].to_vec();
    drop(view);
    buffer.unmap();
    Ok(bytes)
}

/// Obtém um bind group do cache ou cria um novo para os buffers do despacho.
fn get_or_create_bind_group(
    context: &mut Context,
    layout: &wgpu::BindGroupLayout,
    params_buffer: &Buffer,
    params_offset: u64,
    buffers: &[Buffer; 4],
    sizes: [u64; 4],
) -> BindGroup {
    let key = BindGroupKey {
        params_buffer: params_buffer.clone(),
        params_offset,
        buffers: buffers.clone(),
        sizes,
    };
    if let Some(cached) = context.bind_group_cache.get(&key) {
        return cached.clone();
    }
    let mut entries = Vec::with_capacity(5);
    entries.push(BindGroupEntry {
        binding: 0,
        resource: BindingResource::Buffer(BufferBinding {
            buffer: params_buffer,
            offset: params_offset,
            size: BufferSize::new(64),
        }),
    });
    for (index, buffer) in buffers.iter().enumerate() {
        entries.push(BindGroupEntry {
            binding: (index + 1) as u32,
            resource: BindingResource::Buffer(BufferBinding {
                buffer,
                offset: 0,
                size: BufferSize::new(sizes[index]),
            }),
        });
    }
    let bind_group = context.device.create_bind_group(&BindGroupDescriptor {
        label: Some("lobster-plan-bind-group"),
        layout,
        entries: &entries,
    });
    context.bind_group_cache.insert(key, bind_group.clone());
    bind_group
}

/// Grava todas as operações do plano e executa uma única submissão.
pub(super) fn commit(plan: &mut WgpuPlan<'_>) -> Result<(), BackendError> {
    const OP: &str = "device_plan";
    if plan.committed {
        return Err(exec_error(OP, "plano já foi submetido".to_owned()));
    }
    let commit_start = Instant::now();
    let (params, dispatch_count) = prepare_params(plan)?;
    let (readback_buffer, readback_jobs) = prepare_readbacks(plan)?;
    let needs_work = !plan.commands.is_empty() || !readback_jobs.is_empty();
    if needs_work {
        let commands = &plan.commands;
        let context = &mut *plan.context;
        let device = context.device.clone();
        let queue = context.queue.clone();
        let layout = context.bind_group_layout.clone();
        let mut bind_groups: Vec<BindGroup> = Vec::with_capacity(dispatch_count);
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("lobster-plan"),
        });
        let params_buffer = params.as_ref().map(|(buffer, _)| buffer);
        let mut index = 0usize;
        let mut dispatch_index = 0usize;
        while index < commands.len() {
            match &commands[index] {
                PlanCommand::Dispatch(_) => {
                    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                        label: Some("lobster-plan-compute"),
                        timestamp_writes: None,
                    });
                    while index < commands.len() {
                        let PlanCommand::Dispatch(dispatch) = &commands[index] else {
                            break;
                        };
                        let params_buffer = params_buffer.ok_or_else(|| {
                            exec_error(OP, "buffer de parâmetros ausente".to_owned())
                        })?;
                        let bind_group = get_or_create_bind_group(
                            context,
                            &layout,
                            params_buffer,
                            dispatch_index as u64 * PARAMS_STRIDE,
                            &dispatch.buffers,
                            dispatch.sizes,
                        );
                        bind_groups.push(bind_group);
                        let bind_group = bind_groups.last().expect("bind group recém-inserido");
                        pass.set_pipeline(&context.pipelines[dispatch.shader.index()]);
                        pass.set_bind_group(0, bind_group, &[]);
                        pass.dispatch_workgroups(
                            dispatch.groups[0],
                            dispatch.groups[1],
                            dispatch.groups[2],
                        );
                        dispatch_index += 1;
                        index += 1;
                    }
                    drop(pass);
                }
                PlanCommand::Copy(copy) => {
                    for region in &copy.regions {
                        encoder.copy_buffer_to_buffer(
                            &copy.source,
                            region.src_offset,
                            &copy.target,
                            region.dst_offset,
                            region.size,
                        );
                    }
                    index += 1;
                }
            }
        }
        if let Some(readback) = &readback_buffer {
            for job in &readback_jobs {
                encoder.copy_buffer_to_buffer(&job.source, 0, readback, job.offset, job.size);
            }
        }
        let _submission = queue.submit(std::iter::once(encoder.finish()));
        device
            .poll(PollType::wait_indefinitely())
            .map_err(|err| exec_error(OP, format!("poll: {err}")))?;
        if let Some(readback) = &readback_buffer {
            let total: usize = plan.readbacks.iter().map(|slot| slot.size).sum();
            plan.readback_data = map_readback(&device, OP, readback, total)?;
        }
        drop(bind_groups);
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
    let download_bytes: u64 = plan.readbacks.iter().map(|slot| slot.size as u64).sum();
    context.metrics.download_bytes = context
        .metrics
        .download_bytes
        .saturating_add(download_bytes);
    plan.committed = true;
    Ok(())
}
