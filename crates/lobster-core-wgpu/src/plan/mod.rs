//! Plano de execução WGPU com tensores residentes no dispositivo.
//!
//! O plano registra operações em memória host, resolve pesos no cache e grava
//! todos os passes de computação e cópias em um único `CommandEncoder`/
//! submit no `commit`. Apenas os tensores marcados para leitura voltam ao host.

mod attention;
mod elementwise;
mod kv;
mod product;
mod record;
mod rope;
mod tensor;
mod trait_impl;

use std::sync::MutexGuard;
use std::time::Instant;

use lobster_core_backend::{BackendError, DevicePlan, DeviceTensorId};
use lobster_core_tensor::{DType, Shape};
use wgpu::Buffer;

use crate::device::{Context, WgpuBackend};
use crate::memory::{TempBuffer, exec_error};
use crate::shader::ShaderKind;

/// Quantidade máxima de comandos em um único plano.
pub(crate) const PLAN_MAX_COMMANDS: u32 = 2048;

/// Tensor residente no dispositivo com metadados lógicos.
pub(super) struct WgpuTensor {
    pub(super) buffer: Buffer,
    pub(super) size: u64,
    /// Buffer temporário de propriedade do plano; `None` para persistentes.
    pub(super) owned: Option<TempBuffer>,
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
    pub(crate) keys: Buffer,
    pub(crate) values: Buffer,
    pub(crate) dims: Vec<usize>,
}

/// Região de cópia entre dois buffers do dispositivo.
#[derive(Clone, Copy)]
pub(super) struct CopyRegion {
    pub(super) src_offset: u64,
    pub(super) dst_offset: u64,
    pub(super) size: u64,
}

/// Comando de cópia entre dois buffers WGPU.
pub(super) struct CopyCommand {
    pub(super) source: Buffer,
    pub(super) target: Buffer,
    pub(super) regions: Vec<CopyRegion>,
}

/// Despacho de shader registrado no plano.
pub(super) struct DispatchCommand {
    pub(super) shader: ShaderKind,
    pub(super) groups: [u32; 3],
    pub(super) params: [u32; 16],
    pub(super) buffers: [Buffer; 4],
    pub(super) sizes: [u64; 4],
}

/// Comando na ordem em que será gravado no encoder.
pub(super) enum PlanCommand {
    Dispatch(DispatchCommand),
    Copy(CopyCommand),
}

/// Tensor cujo conteúdo será copiado para o buffer de readback no commit.
pub(super) struct ReadbackRequest {
    pub(super) tensor: DeviceTensorId,
}

/// Região de leitura disponível após o commit.
pub(super) struct ReadbackSlot {
    pub(super) tensor: DeviceTensorId,
    pub(super) offset: u64,
    pub(super) size: usize,
    pub(super) len: usize,
}

/// Estado de um plano WGPU.
pub(crate) struct WgpuPlan<'a> {
    pub(super) context: MutexGuard<'a, Context>,
    pub(super) tensors: Vec<WgpuTensor>,
    pub(super) scratch_allocs: Vec<TempBuffer>,
    pub(super) commands: Vec<PlanCommand>,
    pub(super) readback_requests: Vec<ReadbackRequest>,
    pub(super) readbacks: Vec<ReadbackSlot>,
    pub(super) readback_data: Vec<u8>,
    pub(super) scores: Option<(Buffer, u64, usize)>,
    pub(super) committed: bool,
    pub(super) started: Instant,
}

/// Inicia um plano adquirindo o mutex do contexto WGPU.
pub(crate) fn begin<'a>(
    backend: &'a WgpuBackend,
) -> Result<Box<dyn DevicePlan + 'a>, BackendError> {
    let mut context = match backend.state.lock() {
        Ok(context) => context,
        Err(poisoned) => poisoned.into_inner(),
    };
    context.weight_cache.start_operation();
    Ok(Box::new(WgpuPlan {
        context,
        tensors: Vec::new(),
        scratch_allocs: Vec::new(),
        commands: Vec::new(),
        readback_requests: Vec::new(),
        readbacks: Vec::new(),
        readback_data: Vec::new(),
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

impl WgpuPlan<'_> {
    /// Retorna o tensor pelo identificador, validando o índice.
    pub(super) fn tensor(
        &self,
        id: DeviceTensorId,
        op: &'static str,
    ) -> Result<&WgpuTensor, BackendError> {
        self.tensors
            .get(id.raw() as usize)
            .ok_or_else(|| exec_error(op, format!("tensor de dispositivo inválido: {id:?}")))
    }

    /// Retorna o tensor mutável pelo identificador, validando o índice.
    pub(super) fn tensor_mut(
        &mut self,
        id: DeviceTensorId,
        op: &'static str,
    ) -> Result<&mut WgpuTensor, BackendError> {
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

    /// Registra um despacho com parâmetros e buffers.
    pub(super) fn push_dispatch(
        &mut self,
        op: &'static str,
        shader: ShaderKind,
        groups: [u32; 3],
        params: [u32; 16],
        buffers: [Buffer; 4],
        sizes: [u64; 4],
    ) -> Result<(), BackendError> {
        for (axis, &count) in groups.iter().enumerate() {
            let limit = self.context.max_workgroups_per_dimension;
            if count > limit {
                return Err(exec_error(
                    op,
                    format!(
                        "grid {groups:?} excede o limite de grupos de trabalho do dispositivo ({limit} no eixo {axis})"
                    ),
                ));
            }
        }
        if self.commands.len() >= PLAN_MAX_COMMANDS as usize {
            return Err(exec_error(
                op,
                format!("plano excede o limite de {PLAN_MAX_COMMANDS} comandos"),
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
        source: Buffer,
        target: Buffer,
        regions: Vec<CopyRegion>,
    ) -> Result<(), BackendError> {
        if self.commands.len() >= PLAN_MAX_COMMANDS as usize {
            return Err(exec_error(
                op,
                format!("plano excede o limite de {PLAN_MAX_COMMANDS} comandos"),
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

impl Drop for WgpuPlan<'_> {
    fn drop(&mut self) {
        let context = &mut *self.context;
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
