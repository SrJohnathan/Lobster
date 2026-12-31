//! Buffers persistentes do cache K/V no plano Vulkan.

use std::collections::HashMap;

use lobster_core_backend::{BackendError, DeviceTensorId};
use lobster_core_tensor::{DType, Shape, Tensor};

use crate::device::Context;
use crate::host::dense_to_f32_bytes;
use crate::memory::exec_error;
use crate::plan::{
    DeviceKvCache, DeviceKvLayer, PendingUpload, VulkanPlan, push_persistent_tensor,
    push_persistent_tensor_with_dtype, shape_len,
};

/// Limite de bytes mantidos nos caches K/V persistentes (1 GiB).
const KV_CACHE_BUDGET_BYTES: u64 = 1 << 30;

/// Obtém ou cria os buffers persistentes de K/V de uma camada do cache.
pub(super) fn attach_kv_cache(
    plan: &mut VulkanPlan<'_>,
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
    // Tensores quantizados do host são aceitos: o upload de primeira
    // criação os desquantiza para F32 (`dense_to_f32_bytes`); em reuso o
    // buffer existente é mantido sem ler o host. Os buffers de dispositivo
    // do plano permanecem F32.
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
        .map(|layer| {
            (
                layer.keys.buffer,
                layer.keys.size,
                layer.values.buffer,
                layer.values.size,
                layer.dims.clone(),
                layer.dtype,
            )
        });
    let (keys_buffer, keys_size, values_buffer, values_size) =
        if let Some((keys_buffer, keys_size, values_buffer, values_size, stored_dims, dtype)) =
            existing
        {
            if stored_dims != dims || dtype != DType::F32 {
                return Err(BackendError::ShapeMismatch {
                    op: OP,
                    detail: format!(
                        "cache K/V existente com forma {stored_dims:?}, recebida {dims:?}"
                    ),
                });
            }
            if let Some(cache) = plan.context.device_kv_caches.get_mut(&cache_id) {
                cache.last_use = clock;
            }
            (keys_buffer, keys_size, values_buffer, values_size)
        } else {
            let keys_alloc = plan.context.allocate_persistent(OP, bytes as u64)?;
            let values_alloc = match plan.context.allocate_persistent(OP, bytes as u64) {
                Ok(alloc) => alloc,
                Err(err) => {
                    plan.context.release_alloc(keys_alloc);
                    return Err(err);
                }
            };
            if valid_positions > 0 {
                let keys_bytes = dense_to_f32_bytes(keys);
                let values_bytes = dense_to_f32_bytes(values);
                if keys_bytes.len() != bytes || values_bytes.len() != bytes {
                    plan.context.release_alloc(keys_alloc);
                    plan.context.release_alloc(values_alloc);
                    return Err(BackendError::ShapeMismatch {
                        op: OP,
                        detail: "dados do cache K/V inconsistentes com a forma".to_owned(),
                    });
                }
                plan.uploads.push(PendingUpload {
                    target: keys_alloc.buffer,
                    size: keys_alloc.size,
                    target_offset: 0,
                    data: keys_bytes,
                });
                plan.uploads.push(PendingUpload {
                    target: values_alloc.buffer,
                    size: values_alloc.size,
                    target_offset: 0,
                    data: values_bytes,
                });
            }
            let handles = (
                keys_alloc.buffer,
                keys_alloc.size,
                values_alloc.buffer,
                values_alloc.size,
            );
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
                        keys: keys_alloc,
                        values: values_alloc,
                        dims: dims.clone(),
                        dtype: DType::F32,
                    },
                );
            }
            plan.context.device_kv_cache_bytes = plan
                .context
                .device_kv_cache_bytes
                .saturating_add(layer_bytes);
            plan.context.evict_kv_caches(cache_id);
            handles
        };
    let shape = Shape::new(dims);
    let keys_id = push_persistent_tensor(plan, keys_buffer, keys_size, shape.clone(), len, OP)?;
    let values_id = push_persistent_tensor(plan, values_buffer, values_size, shape, len, OP)?;
    Ok((keys_id, values_id))
}

/// Obtém ou cria buffers persistentes que mantêm K/V em blocos q4_0.
pub(super) fn attach_kv_cache_q4_0(
    plan: &mut VulkanPlan<'_>,
    cache_id: u64,
    layer: usize,
    keys: &Tensor,
    values: &Tensor,
    valid_positions: usize,
) -> Result<(DeviceTensorId, DeviceTensorId), BackendError> {
    const OP: &str = "device_plan.attach_kv_cache_q4_0";
    if keys.dtype() != DType::Q4_0 || values.dtype() != DType::Q4_0 {
        return Err(BackendError::UnsupportedDType {
            op: OP,
            dtype: if keys.dtype() != DType::Q4_0 {
                keys.dtype()
            } else {
                values.dtype()
            },
        });
    }
    let dims = keys.shape().dims().to_vec();
    if dims.len() != 3 || values.shape().dims() != dims {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!(
                "cache K/V q4_0 precisa de forma 3D igual, obtido {:?} e {:?}",
                keys.shape().dims(),
                values.shape().dims()
            ),
        });
    }
    if dims.contains(&0) || dims[2] % 32 != 0 {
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
    let keys_data = keys.as_bytes().ok_or(BackendError::UnsupportedDType {
        op: OP,
        dtype: keys.dtype(),
    })?;
    let values_data = values.as_bytes().ok_or(BackendError::UnsupportedDType {
        op: OP,
        dtype: values.dtype(),
    })?;
    if keys_data.len() != values_data.len() {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "tamanhos compactados de K e V diferem".to_owned(),
        });
    }
    let len = shape_len(keys.shape(), OP)?;
    let keys_size = u64::try_from(keys_data.len())
        .map_err(|_| exec_error(OP, "tamanho do KV excede u64".to_owned()))?;
    let values_size = u64::try_from(values_data.len())
        .map_err(|_| exec_error(OP, "tamanho do KV excede u64".to_owned()))?;
    let clock = plan.context.device_kv_clock.saturating_add(1).max(1);
    plan.context.device_kv_clock = clock;
    let existing = plan
        .context
        .device_kv_caches
        .get(&cache_id)
        .and_then(|cache| cache.layers.get(&layer))
        .map(|stored| {
            (
                stored.keys.buffer,
                stored.keys.size,
                stored.values.buffer,
                stored.values.size,
                stored.dims.clone(),
                stored.dtype,
            )
        });
    let (keys_buffer, stored_keys_size, values_buffer, stored_values_size) = if let Some((
        keys_buffer,
        stored_keys_size,
        values_buffer,
        stored_values_size,
        stored_dims,
        dtype,
    )) = existing
    {
        if stored_dims != dims || dtype != DType::Q4_0 {
            return Err(BackendError::ShapeMismatch {
                op: OP,
                detail: "cache persistente existente tem forma ou dtype incompatível".to_owned(),
            });
        }
        if let Some(cache) = plan.context.device_kv_caches.get_mut(&cache_id) {
            cache.last_use = clock;
        }
        (
            keys_buffer,
            stored_keys_size,
            values_buffer,
            stored_values_size,
        )
    } else {
        let keys_alloc = plan.context.allocate_persistent(OP, keys_size)?;
        let values_alloc = match plan.context.allocate_persistent(OP, values_size) {
            Ok(alloc) => alloc,
            Err(err) => {
                plan.context.release_alloc(keys_alloc);
                return Err(err);
            }
        };
        if valid_positions > 0 {
            plan.uploads.push(PendingUpload {
                target: keys_alloc.buffer,
                size: keys_size,
                target_offset: 0,
                data: keys_data.to_vec(),
            });
            plan.uploads.push(PendingUpload {
                target: values_alloc.buffer,
                size: values_size,
                target_offset: 0,
                data: values_data.to_vec(),
            });
        }
        let layer_bytes = keys_alloc.size.saturating_add(values_alloc.size);
        let handles = (
            keys_alloc.buffer,
            keys_alloc.size,
            values_alloc.buffer,
            values_alloc.size,
        );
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
                keys: keys_alloc,
                values: values_alloc,
                dims: dims.clone(),
                dtype: DType::Q4_0,
            },
        );
        plan.context.device_kv_cache_bytes = plan
            .context
            .device_kv_cache_bytes
            .saturating_add(layer_bytes);
        plan.context.evict_kv_caches(cache_id);
        handles
    };
    let shape = Shape::new(dims);
    let keys_id = push_persistent_tensor_with_dtype(
        plan,
        keys_buffer,
        stored_keys_size,
        shape.clone(),
        len,
        DType::Q4_0,
        OP,
    )?;
    let values_id = push_persistent_tensor_with_dtype(
        plan,
        values_buffer,
        stored_values_size,
        shape,
        len,
        DType::Q4_0,
        OP,
    )?;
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
            for (_, layer) in cache.layers {
                self.release_alloc(layer.keys);
                self.release_alloc(layer.values);
            }
        }
    }
}
