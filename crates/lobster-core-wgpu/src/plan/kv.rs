//! Buffers persistentes do cache K/V no plano WGPU.

use std::collections::HashMap;

use lobster_core_backend::{BackendError, DeviceTensorId};
use lobster_core_tensor::{DType, Shape, Tensor};
use wgpu::Buffer;

use crate::device::Context;
use crate::host::dense_to_f32_bytes;
use crate::memory::exec_error;
use crate::plan::tensor::{STORAGE_USAGE, write_bytes};
use crate::plan::{DeviceKvCache, DeviceKvLayer, WgpuPlan, WgpuTensor, shape_len};

/// Limite de bytes mantidos nos caches K/V persistentes (512 MiB).
const KV_CACHE_BUDGET_BYTES: u64 = 512 << 20;

/// Obtém ou cria os buffers persistentes de K/V de uma camada do cache.
pub(super) fn attach_kv_cache(
    plan: &mut WgpuPlan<'_>,
    cache_id: u64,
    layer: usize,
    keys: &Tensor,
    values: &Tensor,
    valid_positions: usize,
) -> Result<(DeviceTensorId, DeviceTensorId), BackendError> {
    const OP: &str = "device_plan.attach_kv_cache";
    let dims = keys.shape().dims().to_vec();
    if dims.len() != 3 || values.shape().dims() != dims {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!(
                "cache K/V precisa de forma 3D igual, obtido {:?} e {:?}",
                keys.shape().dims(),
                values.shape().dims()
            ),
        });
    }
    if dims[0] == 0 || dims[1] == 0 || dims[2] == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "shape",
        });
    }
    if valid_positions > dims[1] {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "valid_positions",
        });
    }
    if keys.dtype().is_quantized() || values.dtype().is_quantized() {
        return Err(BackendError::UnsupportedDType {
            op: OP,
            dtype: if keys.dtype().is_quantized() {
                keys.dtype()
            } else {
                values.dtype()
            },
        });
    }
    let len = shape_len(keys.shape(), OP)?;
    let bytes = len
        .checked_mul(4)
        .ok_or_else(|| exec_error(OP, "tamanho do KV cache excede usize".to_owned()))?;
    let clock = plan.context.device_kv_clock.saturating_add(1).max(1);
    plan.context.device_kv_clock = clock;
    let existing = plan
        .context
        .device_kv_caches
        .get(&cache_id)
        .and_then(|cache| cache.layers.get(&layer))
        .map(|layer| (layer.keys.clone(), layer.values.clone(), layer.dims.clone()));
    let (keys_buffer, values_buffer) = if let Some((keys_buffer, values_buffer, stored_dims)) =
        existing
    {
        if stored_dims != dims {
            return Err(BackendError::ShapeMismatch {
                op: OP,
                detail: format!("cache K/V existente com forma {stored_dims:?}, recebida {dims:?}"),
            });
        }
        if let Some(cache) = plan.context.device_kv_caches.get_mut(&cache_id) {
            cache.last_use = clock;
        }
        (keys_buffer, values_buffer)
    } else {
        let keys_alloc = plan
            .context
            .allocate_persistent(OP, bytes as u64, STORAGE_USAGE)?;
        let values_alloc = match plan
            .context
            .allocate_persistent(OP, bytes as u64, STORAGE_USAGE)
        {
            Ok(alloc) => alloc,
            Err(err) => {
                keys_alloc.buffer.destroy();
                return Err(err);
            }
        };
        if valid_positions > 0 {
            let keys_bytes = dense_to_f32_bytes(keys);
            let values_bytes = dense_to_f32_bytes(values);
            if keys_bytes.len() != bytes || values_bytes.len() != bytes {
                keys_alloc.buffer.destroy();
                values_alloc.buffer.destroy();
                return Err(BackendError::ShapeMismatch {
                    op: OP,
                    detail: "dados do cache K/V inconsistentes com a forma".to_owned(),
                });
            }
            if let Err(err) = write_bytes(plan, OP, &keys_alloc.buffer, 0, &keys_bytes)
                .and_then(|()| write_bytes(plan, OP, &values_alloc.buffer, 0, &values_bytes))
            {
                keys_alloc.buffer.destroy();
                values_alloc.buffer.destroy();
                return Err(err);
            }
            plan.context.metrics.upload_bytes = plan
                .context
                .metrics
                .upload_bytes
                .saturating_add((keys_bytes.len() + values_bytes.len()) as u64);
        }
        let layer_bytes = keys_alloc.size.saturating_add(values_alloc.size);
        {
            let cache = plan
                .context
                .device_kv_caches
                .entry(cache_id)
                .or_insert_with(|| DeviceKvCache {
                    layers: HashMap::new(),
                    bytes: 0,
                    last_use: clock,
                });
            cache.last_use = clock;
            cache.bytes = cache.bytes.saturating_add(layer_bytes);
            cache.layers.insert(
                layer,
                DeviceKvLayer {
                    keys: keys_alloc.buffer.clone(),
                    values: values_alloc.buffer.clone(),
                    dims: dims.clone(),
                },
            );
        }
        plan.context.device_kv_cache_bytes = plan
            .context
            .device_kv_cache_bytes
            .saturating_add(layer_bytes);
        plan.context.evict_kv_caches(cache_id);
        (keys_alloc.buffer.clone(), values_alloc.buffer.clone())
    };
    let shape = Shape::new(dims);
    let keys_id = push_persistent_tensor(plan, keys_buffer, bytes as u64, shape.clone(), len, OP)?;
    let values_id = push_persistent_tensor(plan, values_buffer, bytes as u64, shape, len, OP)?;
    Ok((keys_id, values_id))
}

impl Context {
    /// Remove caches K/V menos usados até caber no orçamento, preservando o
    /// cache atualmente em uso.
    pub(crate) fn evict_kv_caches(&mut self, keep: u64) {
        while self.device_kv_cache_bytes > KV_CACHE_BUDGET_BYTES {
            let Some(oldest) = self
                .device_kv_caches
                .iter()
                .filter(|(id, _)| **id != keep)
                .min_by_key(|(_, cache)| cache.last_use)
                .map(|(&id, _)| id)
            else {
                break;
            };
            let Some(cache) = self.device_kv_caches.remove(&oldest) else {
                break;
            };
            self.device_kv_cache_bytes = self.device_kv_cache_bytes.saturating_sub(cache.bytes);
            self.bind_group_cache.clear();
            for (_, layer) in cache.layers {
                layer.keys.destroy();
                layer.values.destroy();
            }
        }
    }
}

/// Registra um tensor do plano que referencia um buffer persistente.
fn push_persistent_tensor(
    plan: &mut WgpuPlan<'_>,
    buffer: Buffer,
    size: u64,
    shape: Shape,
    len: usize,
    op: &'static str,
) -> Result<DeviceTensorId, BackendError> {
    let id = DeviceTensorId::from_raw(
        u32::try_from(plan.tensors.len())
            .map_err(|_| exec_error(op, "quantidade de tensores excede u32".to_owned()))?,
    );
    plan.tensors.push(WgpuTensor {
        buffer,
        size,
        owned: None,
        shape,
        dtype: DType::F32,
        len,
    });
    Ok(id)
}
