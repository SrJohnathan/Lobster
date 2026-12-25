//! Alocação, upload, cópia e leitura de tensores do plano WGPU.

use lobster_core_backend::{BackendError, DeviceTensorId};
use lobster_core_tensor::{DType, Shape, Tensor};
use wgpu::{Buffer, BufferUsages};

use crate::host::{dense_to_f32_bytes, write_dense_from_f32_bytes};
use crate::memory::exec_error;
use crate::plan::{CopyRegion, ReadbackRequest, WgpuPlan, WgpuTensor, shape_len};

/// Uso dos buffers de trabalho e ativações do plano.
pub(super) const STORAGE_USAGE: BufferUsages = BufferUsages::STORAGE
    .union(BufferUsages::COPY_DST)
    .union(BufferUsages::COPY_SRC);

/// Escreve bytes em um buffer WGPU, completando com zero até múltiplo de 4.
pub(super) fn write_bytes(
    plan: &mut WgpuPlan<'_>,
    op: &'static str,
    buffer: &Buffer,
    offset: u64,
    data: &[u8],
) -> Result<(), BackendError> {
    if data.is_empty() {
        return Ok(());
    }
    let padded_len = (data.len() as u64).div_ceil(4).saturating_mul(4);
    if offset % 4 != 0
        || offset
            .checked_add(padded_len)
            .is_none_or(|end| end > buffer.size())
    {
        return Err(exec_error(
            op,
            format!(
                "escrita de {} bytes fora do buffer de {} bytes",
                data.len(),
                buffer.size()
            ),
        ));
    }
    if data.len() % 4 == 0 {
        plan.context.queue.write_buffer(buffer, offset, data);
        return Ok(());
    }
    let Ok(len) = usize::try_from(padded_len) else {
        return Err(exec_error(op, "tamanho de upload excede usize".to_owned()));
    };
    let mut padded = Vec::with_capacity(len);
    padded.extend_from_slice(data);
    padded.resize(len, 0);
    plan.context.queue.write_buffer(buffer, offset, &padded);
    Ok(())
}

/// Aloca um buffer oculto com upload de bytes para uso dentro do plano.
pub(super) fn alloc_hidden(
    plan: &mut WgpuPlan<'_>,
    op: &'static str,
    bytes: &[u8],
) -> Result<(Buffer, u64), BackendError> {
    let alloc = plan
        .context
        .create_temp(op, bytes.len() as u64, STORAGE_USAGE)?;
    let buffer = alloc.buffer.clone();
    let size = alloc.size;
    plan.scratch_allocs.push(alloc);
    write_bytes(plan, op, &buffer, 0, bytes)?;
    plan.context.metrics.upload_bytes = plan
        .context
        .metrics
        .upload_bytes
        .saturating_add(bytes.len() as u64);
    Ok((buffer, size))
}

/// Aloca um tensor F32 no plano.
pub(super) fn alloc(
    plan: &mut WgpuPlan<'_>,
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
    let alloc = plan.context.create_temp(OP, bytes as u64, STORAGE_USAGE)?;
    let id = DeviceTensorId::from_raw(
        u32::try_from(plan.tensors.len())
            .map_err(|_| exec_error(OP, "quantidade de tensores excede u32".to_owned()))?,
    );
    plan.tensors.push(WgpuTensor {
        buffer: alloc.buffer.clone(),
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
    plan: &mut WgpuPlan<'_>,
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
    plan: &mut WgpuPlan<'_>,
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
    let buffer = target.buffer.clone();
    let size = target.size;
    if bytes.len() as u64 > size {
        return Err(exec_error(
            OP,
            "upload excede o buffer de destino".to_owned(),
        ));
    }
    write_bytes(plan, OP, &buffer, 0, &bytes)?;
    plan.context.metrics.upload_bytes = plan
        .context
        .metrics
        .upload_bytes
        .saturating_add(bytes.len() as u64);
    Ok(())
}

/// Registra uma cópia de bytes entre tensores do plano.
pub(super) fn copy_region(
    plan: &mut WgpuPlan<'_>,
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
    let source_buffer = source_tensor.buffer.clone();
    let target_buffer = target_tensor.buffer.clone();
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

/// Marca um tensor para leitura pelo host.
pub(super) fn request_readback(
    plan: &mut WgpuPlan<'_>,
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
    plan: &mut WgpuPlan<'_>,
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
    if output.dtype().is_quantized() {
        return Err(BackendError::UnsupportedDType {
            op: OP,
            dtype: output.dtype(),
        });
    }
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
    let start = slot.offset as usize;
    let end = start + slot.size;
    if end > plan.readback_data.len() {
        return Err(exec_error(OP, "região de readback inválida".to_owned()));
    }
    write_dense_from_f32_bytes(output, &plan.readback_data[start..end]);
    Ok(())
}
