//! Plano de execução Vulkan com tensores residentes no dispositivo.
//!
//! O plano registra operações em memória host, resolve pesos no cache e grava
//! todos os despachos e cópias em um único command buffer no `commit`. Apenas
//! os tensores marcados para leitura voltam ao host, após uma única espera de
//! fence.

mod argmax;
mod attention;
mod delta;
mod descriptor;
mod elementwise;
mod epilogue;
mod group;
mod hc;
mod kv;
mod prepare;
mod product;
mod q8_0;
mod qsa;
mod record;
mod rope;
mod tensor;
mod trait_impl;

use std::sync::MutexGuard;
use std::time::Instant;

use ash::vk;
use lobster_core_backend::{BackendError, DevicePlan, DeviceTensorId};
use lobster_core_tensor::{DType, Shape, Tensor};

use crate::device::{Context, VulkanBackend};
use crate::memory::{BufferAlloc, exec_error};
use crate::shader::ShaderKind;
use crate::transfer::StagingAlloc;
use crate::validate::{expect_dense, expect_rank, expect_shape};

/// Quantidade máxima de despachos em um único plano (também dimensiona o pool
/// de descritores reutilizado a cada commit).
pub(crate) const PLAN_MAX_DISPATCHES: u32 = 2048;

/// Tensor residente no dispositivo com metadados lógicos.
pub(super) struct PlanTensor {
    pub(super) buffer: vk::Buffer,
    pub(super) size: u64,
    /// Alocação de propriedade do plano; `None` quando o buffer é persistente.
    pub(super) owned: Option<BufferAlloc>,
    pub(super) shape: Shape,
    pub(super) dtype: DType,
    pub(super) len: usize,
}

/// Buffers persistentes de chaves/valores de um cache por camada.
pub(crate) struct DeviceKvCache {
    pub(crate) layers: std::collections::HashMap<usize, DeviceKvLayer>,
    pub(crate) bytes: u64,
    pub(crate) last_use: u64,
}

/// Buffers persistentes de uma camada do cache K/V.
pub(crate) struct DeviceKvLayer {
    pub(crate) keys: BufferAlloc,
    pub(crate) values: BufferAlloc,
    pub(crate) dims: Vec<usize>,
    pub(crate) dtype: DType,
}

/// Buffers persistentes do estado recorrente (delta net) de um cache.
pub(crate) struct DeviceDeltaCache {
    pub(crate) layers: std::collections::HashMap<usize, DeviceDeltaLayer>,
    pub(crate) bytes: u64,
    pub(crate) last_use: u64,
}

/// Buffers persistentes do histórico da conv e do estado recorrente de uma
/// camada delta net.
pub(crate) struct DeviceDeltaLayer {
    pub(crate) history: BufferAlloc,
    pub(crate) state: BufferAlloc,
    pub(crate) history_len: usize,
    pub(crate) state_len: usize,
}

/// Buffers persistentes do estado QSA (KV q4_0 e chaves do indexador) de um
/// cache.
pub(crate) struct DeviceQsaCache {
    pub(crate) layers: std::collections::HashMap<usize, DeviceQsaLayer>,
    pub(crate) bytes: u64,
    pub(crate) last_use: u64,
}

/// Buffers persistentes de uma camada QSA: K/V em q4_0 e chaves cruas e
/// agrupadas do indexador em F32.
pub(crate) struct DeviceQsaLayer {
    pub(crate) keys: BufferAlloc,
    pub(crate) values: BufferAlloc,
    pub(crate) raw: BufferAlloc,
    pub(crate) pooled: BufferAlloc,
    pub(crate) n_kv: usize,
    pub(crate) capacity: usize,
    pub(crate) head_dim: usize,
    pub(crate) index_dim: usize,
    pub(crate) max_blocks: usize,
}

/// Região de cópia entre dois buffers do dispositivo.
#[derive(Clone, Copy)]
pub(super) struct CopyRegion {
    pub(super) src_offset: u64,
    pub(super) dst_offset: u64,
    pub(super) size: u64,
}

/// Comando de cópia entre dois buffers Vulkan.
pub(super) struct CopyCommand {
    pub(super) source: vk::Buffer,
    pub(super) target: vk::Buffer,
    pub(super) regions: Vec<CopyRegion>,
}

/// Despacho de shader registrado no plano.
pub(super) struct DispatchCommand {
    pub(super) shader: ShaderKind,
    pub(super) groups: [u32; 3],
    pub(super) params: [u32; 16],
    pub(super) buffers: [vk::Buffer; ShaderKind::OPERAND_SLOTS],
    pub(super) sizes: [u64; ShaderKind::OPERAND_SLOTS],
}

/// Comando na ordem em que será gravado no command buffer.
pub(super) enum PlanCommand {
    Dispatch(DispatchCommand),
    Copy(CopyCommand),
}

/// Upload host → dispositivo pendente para o commit.
pub(super) struct PendingUpload {
    pub(super) target: vk::Buffer,
    pub(super) size: u64,
    pub(super) target_offset: u64,
    pub(super) data: Vec<u8>,
}

/// Tensor cujo conteúdo será copiado para staging após a computação.
pub(super) struct ReadbackRequest {
    pub(super) tensor: DeviceTensorId,
}

/// Região de leitura disponível após o commit.
pub(super) struct ReadbackSlot {
    pub(super) tensor: DeviceTensorId,
    pub(super) staging_index: usize,
    pub(super) offset: u64,
    pub(super) size: usize,
    pub(super) len: usize,
}

/// Estado de um plano Vulkan.
pub(crate) struct VulkanPlan<'a> {
    pub(super) context: MutexGuard<'a, Context>,
    pub(super) tensors: Vec<PlanTensor>,
    pub(super) scratch_allocs: Vec<BufferAlloc>,
    pub(super) uploads: Vec<PendingUpload>,
    pub(super) commands: Vec<PlanCommand>,
    pub(super) readback_requests: Vec<ReadbackRequest>,
    pub(super) readbacks: Vec<ReadbackSlot>,
    pub(super) stagings: Vec<StagingAlloc>,
    pub(super) scores: Option<(vk::Buffer, u64, usize)>,
    pub(super) committed: bool,
    pub(super) started: Instant,
}

/// Inicia um plano adquirindo o mutex do contexto Vulkan.
pub(crate) fn begin<'a>(
    backend: &'a VulkanBackend,
) -> Result<Box<dyn DevicePlan + 'a>, BackendError> {
    let mut context = match backend.state.lock() {
        Ok(context) => context,
        Err(poisoned) => poisoned.into_inner(),
    };
    context.weight_cache.start_operation();
    Ok(Box::new(VulkanPlan {
        context,
        tensors: Vec::new(),
        scratch_allocs: Vec::new(),
        uploads: Vec::new(),
        commands: Vec::new(),
        readback_requests: Vec::new(),
        readbacks: Vec::new(),
        stagings: Vec::new(),
        scores: None,
        committed: false,
        started: Instant::now(),
    }))
}

/// Calcula a quantidade de elementos de uma forma verificando overflow.
pub(super) fn shape_len(shape: &Shape, op: &'static str) -> Result<usize, BackendError> {
    let mut len = 1usize;
    for &dim in shape.dims() {
        len = len
            .checked_mul(dim)
            .ok_or_else(|| exec_error(op, "forma excede o tamanho representável".to_owned()))?;
    }
    Ok(len)
}

/// Exige que um tensor host de pesos/parâmetros seja um vetor F32 denso com
/// `len` elementos.
pub(super) fn expect_f32_vector(
    weight: &Tensor,
    op: &'static str,
    len: usize,
) -> Result<(), BackendError> {
    expect_rank(weight, op, 1, "1 ([n])")?;
    expect_shape(weight, op, &[len])?;
    expect_dense(weight, op)?;
    if weight.dtype() != DType::F32 {
        return Err(BackendError::UnsupportedDType {
            op,
            dtype: weight.dtype(),
        });
    }
    Ok(())
}

/// Registra um tensor do plano que referencia um buffer persistente.
pub(super) fn push_persistent_tensor(
    plan: &mut VulkanPlan<'_>,
    buffer: vk::Buffer,
    size: u64,
    shape: Shape,
    len: usize,
    op: &'static str,
) -> Result<DeviceTensorId, BackendError> {
    push_persistent_tensor_with_dtype(plan, buffer, size, shape, len, DType::F32, op)
}

/// Registra um tensor persistente preservando seu dtype de armazenamento.
pub(super) fn push_persistent_tensor_with_dtype(
    plan: &mut VulkanPlan<'_>,
    buffer: vk::Buffer,
    size: u64,
    shape: Shape,
    len: usize,
    dtype: DType,
    op: &'static str,
) -> Result<DeviceTensorId, BackendError> {
    let id = DeviceTensorId::from_raw(
        u32::try_from(plan.tensors.len())
            .map_err(|_| exec_error(op, "quantidade de tensores excede u32".to_owned()))?,
    );
    plan.tensors.push(PlanTensor {
        buffer,
        size,
        owned: None,
        shape,
        dtype,
        len,
    });
    Ok(id)
}

impl VulkanPlan<'_> {
    /// Retorna o tensor pelo identificador, validando o índice.
    pub(super) fn tensor(
        &self,
        id: DeviceTensorId,
        op: &'static str,
    ) -> Result<&PlanTensor, BackendError> {
        self.tensors
            .get(id.raw() as usize)
            .ok_or_else(|| exec_error(op, format!("tensor de dispositivo inválido: {id:?}")))
    }

    /// Retorna o tensor mutável pelo identificador, validando o índice.
    pub(super) fn tensor_mut(
        &mut self,
        id: DeviceTensorId,
        op: &'static str,
    ) -> Result<&mut PlanTensor, BackendError> {
        self.tensors
            .get_mut(id.raw() as usize)
            .ok_or_else(|| exec_error(op, format!("tensor de dispositivo inválido: {id:?}")))
    }

    /// Exige que o tensor exista, seja F32 e tenha a forma informada.
    pub(super) fn expect_f32_shape(
        &self,
        id: DeviceTensorId,
        op: &'static str,
        expected: &[usize],
    ) -> Result<(), BackendError> {
        let tensor = self.tensor(id, op)?;
        if tensor.dtype != DType::F32 {
            return Err(BackendError::UnsupportedDType {
                op,
                dtype: tensor.dtype,
            });
        }
        if tensor.shape.dims() != expected {
            return Err(BackendError::ShapeMismatch {
                op,
                detail: format!(
                    "tensor do dispositivo com forma {:?}, esperada {expected:?}",
                    tensor.shape.dims()
                ),
            });
        }
        Ok(())
    }

    /// Exige que o tensor exista, seja F32 e tenha `len` elementos.
    pub(super) fn expect_f32_len(
        &self,
        id: DeviceTensorId,
        op: &'static str,
        len: usize,
    ) -> Result<(), BackendError> {
        let tensor = self.tensor(id, op)?;
        if tensor.dtype != DType::F32 {
            return Err(BackendError::UnsupportedDType {
                op,
                dtype: tensor.dtype,
            });
        }
        if tensor.len != len {
            return Err(BackendError::ShapeMismatch {
                op,
                detail: format!(
                    "tensor do dispositivo com {} elementos, esperados {len}",
                    tensor.len
                ),
            });
        }
        Ok(())
    }

    /// Exige que dois tensores F32 tenham a mesma forma.
    pub(super) fn expect_same_f32(
        &self,
        left: DeviceTensorId,
        right: DeviceTensorId,
        op: &'static str,
    ) -> Result<(), BackendError> {
        let a = self.tensor(left, op)?;
        let b = self.tensor(right, op)?;
        if a.dtype != DType::F32 || b.dtype != DType::F32 {
            let dtype = if a.dtype != DType::F32 {
                a.dtype
            } else {
                b.dtype
            };
            return Err(BackendError::UnsupportedDType { op, dtype });
        }
        if a.shape.dims() != b.shape.dims() {
            return Err(BackendError::ShapeMismatch {
                op,
                detail: format!(
                    "formas do dispositivo diferentes: {:?} e {:?}",
                    a.shape.dims(),
                    b.shape.dims()
                ),
            });
        }
        Ok(())
    }

    /// Registra um despacho com até quatro operandos; os demais slots
    /// apontam para o buffer fictício do contexto.
    pub(super) fn push_dispatch(
        &mut self,
        op: &'static str,
        shader: ShaderKind,
        groups: [u32; 3],
        params: [u32; 16],
        buffers: [vk::Buffer; 4],
        sizes: [u64; 4],
    ) -> Result<(), BackendError> {
        let mut full_buffers = [self.context.dummy_buffer; ShaderKind::OPERAND_SLOTS];
        let mut full_sizes = [4u64; ShaderKind::OPERAND_SLOTS];
        full_buffers[..4].copy_from_slice(&buffers);
        full_sizes[..4].copy_from_slice(&sizes);
        self.push_dispatch_full(op, shader, groups, params, full_buffers, full_sizes)
    }

    /// Registra um despacho com todos os slots de operandos.
    pub(super) fn push_dispatch_full(
        &mut self,
        op: &'static str,
        shader: ShaderKind,
        groups: [u32; 3],
        params: [u32; 16],
        buffers: [vk::Buffer; ShaderKind::OPERAND_SLOTS],
        sizes: [u64; ShaderKind::OPERAND_SLOTS],
    ) -> Result<(), BackendError> {
        if self.commands.len() >= PLAN_MAX_DISPATCHES as usize {
            return Err(exec_error(
                op,
                format!("plano excede o limite de {PLAN_MAX_DISPATCHES} comandos"),
            ));
        }
        self.commands.push(PlanCommand::Dispatch(DispatchCommand {
            shader,
            groups,
            params,
            buffers,
            sizes,
        }));
        Ok(())
    }

    /// Registra uma cópia entre buffers do dispositivo.
    pub(super) fn push_copy(
        &mut self,
        op: &'static str,
        source: vk::Buffer,
        target: vk::Buffer,
        regions: Vec<CopyRegion>,
    ) -> Result<(), BackendError> {
        if self.commands.len() >= PLAN_MAX_DISPATCHES as usize {
            return Err(exec_error(
                op,
                format!("plano excede o limite de {PLAN_MAX_DISPATCHES} comandos"),
            ));
        }
        self.commands.push(PlanCommand::Copy(CopyCommand {
            source,
            target,
            regions,
        }));
        Ok(())
    }
}

impl Drop for VulkanPlan<'_> {
    fn drop(&mut self) {
        let context = &mut *self.context;
        for staging in self.stagings.drain(..) {
            context.release_staging(staging);
        }
        for alloc in self.scratch_allocs.drain(..) {
            context.release_temp(alloc);
        }
        for tensor in self.tensors.drain(..) {
            if let Some(alloc) = tensor.owned {
                context.release_temp(alloc);
            }
        }
    }
}
