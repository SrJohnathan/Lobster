//! Preparação de uploads, parâmetros e readbacks de um plano Vulkan.

use ash::vk;
use lobster_core_backend::BackendError;

use crate::host::params_to_bytes;
use crate::memory::exec_error;
use crate::plan::{PLAN_MAX_DISPATCHES, PendingUpload, PlanCommand, ReadbackSlot, VulkanPlan};

/// Cópia preparada entre uma região de staging e um buffer do dispositivo.
pub(super) struct PreparedCopy {
    pub(super) staging_offset: u64,
    pub(super) target: vk::Buffer,
    pub(super) target_offset: u64,
    pub(super) size: u64,
}

/// Prepara uploads de parâmetros e retorna o buffer e o total de despachos.
pub(super) fn prepare_params(
    plan: &mut VulkanPlan<'_>,
) -> Result<(vk::Buffer, usize), BackendError> {
    const OP: &str = "device_plan";
    let dispatch_count = plan
        .commands
        .iter()
        .filter(|command| matches!(command, PlanCommand::Dispatch(_)))
        .count();
    if dispatch_count == 0 {
        return Ok((vk::Buffer::null(), 0));
    }
    if dispatch_count > PLAN_MAX_DISPATCHES as usize {
        return Err(exec_error(
            OP,
            format!("plano excede o limite de {PLAN_MAX_DISPATCHES} despachos"),
        ));
    }
    let mut data = Vec::with_capacity(dispatch_count * 64);
    for command in &plan.commands {
        if let PlanCommand::Dispatch(dispatch) = command {
            data.extend_from_slice(&params_to_bytes(dispatch.params));
        }
    }
    let bytes = data.len() as u64;
    let alloc = plan.context.create_temp(OP, bytes)?;
    let buffer = alloc.buffer;
    plan.scratch_allocs.push(alloc);
    plan.uploads.push(PendingUpload {
        target: buffer,
        size: bytes,
        target_offset: 0,
        data,
    });
    Ok((buffer, dispatch_count))
}

/// Aloca o staging de upload e grava as regiões host → staging.
pub(super) fn prepare_uploads(
    plan: &mut VulkanPlan<'_>,
) -> Result<Option<(usize, Vec<PreparedCopy>)>, BackendError> {
    const OP: &str = "device_plan";
    if plan.uploads.is_empty() {
        return Ok(None);
    }
    let total: u64 = plan
        .uploads
        .iter()
        .map(|upload| upload.size)
        .try_fold(0u64, |acc, size| acc.checked_add(size))
        .ok_or_else(|| exec_error(OP, "uploads excedem u64".to_owned()))?;
    let staging = plan.context.create_staging(OP, total)?;
    let mut regions = Vec::with_capacity(plan.uploads.len());
    let mut jobs = Vec::with_capacity(plan.uploads.len());
    let mut offset = 0u64;
    for upload in &plan.uploads {
        regions.push((offset, upload.size, upload.data.as_slice()));
        jobs.push(PreparedCopy {
            staging_offset: offset,
            target: upload.target,
            target_offset: upload.target_offset,
            size: upload.size,
        });
        offset += upload.size;
    }
    if let Err(err) = plan.context.write_staging_regions(OP, &staging, &regions) {
        plan.context.release_staging(staging);
        return Err(err);
    }
    let staging_index = plan.stagings.len();
    plan.stagings.push(staging);
    Ok(Some((staging_index, jobs)))
}

/// Prepara o staging de leitura para os tensores marcados.
pub(super) fn prepare_readbacks(
    plan: &mut VulkanPlan<'_>,
) -> Result<Vec<PreparedCopy>, BackendError> {
    const OP: &str = "device_plan";
    if plan.readback_requests.is_empty() {
        return Ok(Vec::new());
    }
    let mut total = 0u64;
    let mut entries = Vec::with_capacity(plan.readback_requests.len());
    for request in &plan.readback_requests {
        let tensor = plan.tensor(request.tensor, OP)?;
        let size = if tensor.dtype.is_quantized() {
            tensor.size
        } else {
            tensor.len.saturating_mul(4) as u64
        };
        total = total
            .checked_add(size)
            .ok_or_else(|| exec_error(OP, "readbacks excedem u64".to_owned()))?;
        entries.push((request.tensor, tensor.buffer, tensor.len, size));
    }
    let staging = plan.context.create_staging(OP, total)?;
    let staging_index = plan.stagings.len();
    plan.stagings.push(staging);
    let mut slots = Vec::with_capacity(entries.len());
    let mut jobs = Vec::with_capacity(entries.len());
    let mut offset = 0u64;
    for (tensor, buffer, len, size) in entries {
        let slot_size = usize::try_from(size)
            .map_err(|_| exec_error(OP, "readback excede usize".to_owned()))?;
        slots.push(ReadbackSlot {
            tensor,
            staging_index,
            offset,
            size: slot_size,
            len,
        });
        jobs.push(PreparedCopy {
            staging_offset: offset,
            target: buffer,
            target_offset: 0,
            size,
        });
        offset += size;
    }
    plan.readbacks = slots;
    Ok(jobs)
}
