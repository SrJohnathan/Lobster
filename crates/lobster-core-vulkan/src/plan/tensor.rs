//! Alocação, cópia, upload e leitura de tensores do plano Vulkan.

use ash::vk;
use lobster_core_backend::{BackendError, DeviceTensorId};
use lobster_core_tensor::{DType, Shape, Tensor};

use crate::host::{dense_to_f32_bytes, write_dense_from_f32_bytes};
use crate::memory::exec_error;
use crate::plan::{CopyRegion, PendingUpload, PlanTensor, ReadbackRequest, VulkanPlan, shape_len};

/// Aloca um buffer oculto com upload de bytes para uso dentro do plano.
pub(super) fn alloc_hidden(
    plan: &mut VulkanPlan<'_>,
    op: &'static str,
    bytes: &[u8],
) -> Result<(vk::Buffer, u64), BackendError> {
    let alloc = plan.context.create_temp(op, bytes.len() as u64)?;
    let buffer = alloc.buffer;
    let size = alloc.size;
    plan.scratch_allocs.push(alloc);
    plan.uploads.push(PendingUpload {
        target: buffer,
        size,
        target_offset: 0,
        data: bytes.to_vec(),
    });
    Ok((buffer, size))
}

/// Aloca um tensor F32 no plano.
pub(super) fn alloc(
    plan: &mut VulkanPlan<'_>,
    shape: Shape,
    dtype: DType,
) -> Result<DeviceTensorId, BackendError> {
    const OP: &str = "device_plan";
    if dtype != DType::F32 {
        return Err(BackendError::UnsupportedDType { op: OP, dtype });
    }
    let len = shape_len(&shape, OP)?;
    let bytes = len
        .checked_mul(4)
        .ok_or_else(|| exec_error(OP, "tamanho do tensor excede usize".to_owned()))?;
    let alloc = plan.context.create_temp(OP, bytes as u64)?;
    let id = DeviceTensorId::from_raw(
        u32::try_from(plan.tensors.len())
            .map_err(|_| exec_error(OP, "quantidade de tensores excede u32".to_owned()))?,
    );
    plan.tensors.push(PlanTensor {
        buffer: alloc.buffer,
        size: alloc.size,
        owned: Some(alloc),
        shape,
        dtype,
        len,
    });
    Ok(id)
}

/// Altera a forma lógica de um tensor do plano.
pub(super) fn reshape(
    plan: &mut VulkanPlan<'_>,
    tensor: DeviceTensorId,
    shape: Shape,
) -> Result<(), BackendError> {
    const OP: &str = "device_plan.reshape";
    let len = shape_len(&shape, OP)?;
    let target = plan.tensor_mut(tensor, OP)?;
    if target.len != len {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!(
                "reshape muda a quantidade de elementos de {} para {len}",
                target.len
            ),
        });
    }
    target.shape = shape;
    Ok(())
}

/// Agenda o upload de um tensor host para um tensor do plano.
pub(super) fn upload(
    plan: &mut VulkanPlan<'_>,
    tensor: DeviceTensorId,
    source: &Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "device_plan.upload";
    let target = plan.tensor(tensor, OP)?;
    if source.shape().dims() != target.shape.dims() {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!(
                "origem {:?} incompatível com destino {:?}",
                source.shape().dims(),
                target.shape.dims()
            ),
        });
    }
    if source.dtype().is_quantized() {
        return Err(BackendError::UnsupportedDType {
            op: OP,
            dtype: source.dtype(),
        });
    }
    let bytes = dense_to_f32_bytes(source);
    if bytes.len() != target.len.saturating_mul(4) {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "tamanho do tensor de origem inconsistente".to_owned(),
        });
    }
    let target_buffer = target.buffer;
    let target_size = target.size;
    plan.uploads.push(PendingUpload {
        target: target_buffer,
        size: target_size,
        target_offset: 0,
        data: bytes,
    });
    Ok(())
}

/// Enfileira bytes em uma região alinhada de um tensor residente.
pub(super) fn upload_region_bytes(
    plan: &mut VulkanPlan<'_>,
    tensor: DeviceTensorId,
    byte_offset: u64,
    bytes: &[u8],
) -> Result<(), BackendError> {
    const OP: &str = "device_plan.upload_region_bytes";
    if bytes.is_empty() || byte_offset % 4 != 0 || bytes.len() % 4 != 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "byte_offset/bytes",
        });
    }
    let size =
        u64::try_from(bytes.len()).map_err(|_| exec_error(OP, "região excede u64".to_owned()))?;
    let target = plan.tensor(tensor, OP)?;
    let end = byte_offset
        .checked_add(size)
        .ok_or_else(|| exec_error(OP, "offset excede u64".to_owned()))?;
    if end > target.size {
        return Err(exec_error(OP, "região fora do buffer do tensor".to_owned()));
    }
    let buffer = target.buffer;
    plan.uploads.push(PendingUpload {
        target: buffer,
        size,
        target_offset: byte_offset,
        data: bytes.to_vec(),
    });
    Ok(())
}

/// Registra uma cópia de bytes entre tensores do plano.
pub(super) fn copy_region(
    plan: &mut VulkanPlan<'_>,
    source: DeviceTensorId,
    source_offset_bytes: usize,
    target: DeviceTensorId,
    target_offset_bytes: usize,
    size_bytes: usize,
) -> Result<(), BackendError> {
    const OP: &str = "device_plan.copy_region";
    if size_bytes == 0
        || source_offset_bytes % 4 != 0
        || target_offset_bytes % 4 != 0
        || size_bytes % 4 != 0
    {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "size_bytes/offsets",
        });
    }
    let source_tensor = plan.tensor(source, OP)?;
    let target_tensor = plan.tensor(target, OP)?;
    let source_end = source_offset_bytes
        .checked_add(size_bytes)
        .ok_or_else(|| exec_error(OP, "offset de origem excede usize".to_owned()))?;
    let target_end = target_offset_bytes
        .checked_add(size_bytes)
        .ok_or_else(|| exec_error(OP, "offset de destino excede usize".to_owned()))?;
    if source_end > source_tensor.size as usize || target_end > target_tensor.size as usize {
        return Err(exec_error(OP, "cópia fora dos buffers do plano".to_owned()));
    }
    let source_buffer = source_tensor.buffer;
    let target_buffer = target_tensor.buffer;
    plan.push_copy(
        OP,
        source_buffer,
        target_buffer,
        vec![CopyRegion {
            src_offset: source_offset_bytes as u64,
            dst_offset: target_offset_bytes as u64,
            size: size_bytes as u64,
        }],
    )
}

/// Registra uma cópia de linhas com passo entre dois tensores do plano.
#[allow(clippy::too_many_arguments)]
pub(super) fn copy_rows(
    plan: &mut VulkanPlan<'_>,
    source: DeviceTensorId,
    source_offset_bytes: usize,
    source_stride_bytes: usize,
    target: DeviceTensorId,
    target_offset_bytes: usize,
    row_bytes: usize,
    rows: usize,
) -> Result<(), BackendError> {
    const OP: &str = "device_plan.copy_rows";
    let invalid = || BackendError::InvalidParameter {
        op: OP,
        name: "row_bytes/offsets/stride",
    };
    if rows == 0
        || row_bytes == 0
        || row_bytes % 4 != 0
        || source_offset_bytes % 4 != 0
        || source_stride_bytes % 4 != 0
        || target_offset_bytes % 4 != 0
    {
        return Err(invalid());
    }
    let source_tensor = plan.tensor(source, OP)?;
    let target_tensor = plan.tensor(target, OP)?;
    let last_row = (rows - 1)
        .checked_mul(source_stride_bytes)
        .and_then(|offset| offset.checked_add(row_bytes))
        .and_then(|size| size.checked_add(source_offset_bytes))
        .ok_or_else(|| exec_error(OP, "linhas de origem excedem usize".to_owned()))?;
    let target_end = rows
        .checked_mul(row_bytes)
        .and_then(|size| size.checked_add(target_offset_bytes))
        .ok_or_else(|| exec_error(OP, "linhas de destino excedem usize".to_owned()))?;
    if last_row > source_tensor.size as usize || target_end > target_tensor.size as usize {
        return Err(exec_error(OP, "cópia fora dos buffers do plano".to_owned()));
    }
    let total = rows
        .checked_mul(row_bytes / 4)
        .ok_or_else(|| exec_error(OP, "cópia excede usize".to_owned()))?;
    let total_u32 = u32::try_from(total)
        .map_err(|_| exec_error(OP, "cópia excede u32 elementos".to_owned()))?;
    let mut params = [0u32; 16];
    params[0] = u32::try_from(row_bytes / 4).map_err(|_| BackendError::InvalidParameter {
        op: OP,
        name: "row_bytes",
    })?;
    params[1] = u32::try_from(rows).map_err(|_| BackendError::InvalidParameter {
        op: OP,
        name: "rows",
    })?;
    params[2] =
        u32::try_from(source_stride_bytes / 4).map_err(|_| BackendError::InvalidParameter {
            op: OP,
            name: "stride",
        })?;
    params[3] =
        u32::try_from(source_offset_bytes / 4).map_err(|_| BackendError::InvalidParameter {
            op: OP,
            name: "origem",
        })?;
    params[4] =
        u32::try_from(target_offset_bytes / 4).map_err(|_| BackendError::InvalidParameter {
            op: OP,
            name: "destino",
        })?;
    let source_buffer = source_tensor.buffer;
    let source_size = source_tensor.size;
    let target_buffer = target_tensor.buffer;
    let target_size = target_tensor.size;
    plan.push_dispatch(
        OP,
        crate::shader::ShaderKind::CopyRows,
        [total_u32.div_ceil(64), 1, 1],
        params,
        [
            source_buffer,
            target_buffer,
            plan.context.dummy_buffer,
            plan.context.dummy_buffer,
        ],
        [source_size, target_size, 4, 4],
    )
}

/// Marca um tensor para leitura pelo host.
pub(super) fn request_readback(
    plan: &mut VulkanPlan<'_>,
    tensor: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "device_plan.request_readback";
    plan.tensor(tensor, OP)?;
    if !plan
        .readback_requests
        .iter()
        .any(|req| req.tensor == tensor)
    {
        plan.readback_requests.push(ReadbackRequest { tensor });
    }
    Ok(())
}

/// Lê o conteúdo de um tensor marcado após o commit.
pub(super) fn read_output(
    plan: &mut VulkanPlan<'_>,
    tensor: DeviceTensorId,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "device_plan.read_output";
    if !plan.committed {
        return Err(exec_error(
            OP,
            "commit precisa ser chamado antes".to_owned(),
        ));
    }
    let target_dtype = plan.tensor(tensor, OP)?.dtype;
    let slot = plan
        .readbacks
        .iter()
        .find(|slot| slot.tensor == tensor)
        .ok_or_else(|| exec_error(OP, "tensor não foi marcado para leitura".to_owned()))?;
    if output.len() != slot.len {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!(
                "saída com {} elementos, esperados {}",
                output.len(),
                slot.len
            ),
        });
    }
    let staging_index = slot.staging_index;
    let offset = slot.offset;
    let size = slot.size;
    let data =
        plan.context
            .read_staging_regions(OP, &plan.stagings[staging_index], &[(offset, size)])?;
    if target_dtype.is_quantized() {
        let output_dtype = output.dtype();
        if output_dtype != target_dtype {
            return Err(BackendError::UnsupportedDType {
                op: OP,
                dtype: output_dtype,
            });
        }
        let destination = output
            .as_bytes_mut()
            .ok_or(BackendError::UnsupportedDType {
                op: OP,
                dtype: output_dtype,
            })?;
        if destination.len() != data[0].len() {
            return Err(BackendError::ShapeMismatch {
                op: OP,
                detail: "storage de saída difere do tensor residente".to_owned(),
            });
        }
        destination.copy_from_slice(&data[0]);
    } else {
        write_dense_from_f32_bytes(output, &data[0]);
    }
    Ok(())
}
