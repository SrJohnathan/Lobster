//! Operações da delta net no plano Vulkan: conv causal com histórico, L2 norm
//! por cabeça, ativação dos portões, recorrência com estado persistente e
//! norma com gate.

use std::collections::HashMap;

use lobster_core_backend::{BackendError, DeviceTensorId};
use lobster_core_tensor::{Shape, Tensor};

use crate::device::Context;
use crate::memory::exec_error;
use crate::plan::{
    DeviceDeltaCache, DeviceDeltaLayer, PendingUpload, VulkanPlan, push_persistent_tensor,
};
use crate::shader::ShaderKind;
use crate::validate::{expect_positive, to_u32};

/// Limite de bytes mantidos nos estados recorrentes persistentes (256 MiB).
const DELTA_CACHE_BUDGET_BYTES: u64 = 256 << 20;

// Converte valores F32 em bytes little-endian.
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Registra a conv causal depthwise com SiLU e histórico persistente.
///
/// `input` e `output` têm `channels` valores; `weight` é um vetor F32 com
/// `channels * kernel` valores no layout `c * kernel + j`; `history` tem
/// `(kernel - 1) * channels` valores em ordem cronológica e é atualizado no
/// lugar.
pub(super) fn delta_conv_silu(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    weight: &Tensor,
    history: DeviceTensorId,
    channels: usize,
    kernel: usize,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "delta_conv_silu";
    if channels == 0 || kernel == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "channels/kernel",
        });
    }
    let weight_len = channels
        .checked_mul(kernel)
        .ok_or(BackendError::ShapeMismatch {
            op: OP,
            detail: "peso da conv excede usize".to_owned(),
        })?;
    let history_len = (kernel - 1)
        .checked_mul(channels)
        .ok_or(BackendError::ShapeMismatch {
            op: OP,
            detail: "histórico da conv excede usize".to_owned(),
        })?;
    super::expect_f32_vector(weight, OP, weight_len)?;
    plan.expect_f32_len(input, OP, channels)?;
    plan.expect_f32_len(history, OP, history_len)?;
    plan.expect_f32_len(output, OP, channels)?;
    let channels_u32 = to_u32(OP, channels, "canais")?;
    let kernel_u32 = to_u32(OP, kernel, "kernel")?;
    let mut params = [0u32; 16];
    params[0] = channels_u32;
    params[1] = kernel_u32;
    let (weight_buffer, weight_size) = plan.context.resolve_weight(OP, weight)?;
    let input_buffer = plan.tensor(input, OP)?.buffer;
    let input_size = plan.tensor(input, OP)?.size;
    let history_buffer = plan.tensor(history, OP)?.buffer;
    let history_size = plan.tensor(history, OP)?.size;
    let output_buffer = plan.tensor(output, OP)?.buffer;
    let output_size = plan.tensor(output, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::DeltaConvSilu,
        [channels_u32.div_ceil(64), 1, 1],
        params,
        [input_buffer, weight_buffer, history_buffer, output_buffer],
        [input_size, weight_size, history_size, output_size],
    )
}

/// Registra L2 norm por cabeça no lugar: `x /= sqrt(sum(x^2) + epsilon)`.
pub(super) fn l2_norm_heads(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    heads: usize,
    head_dim: usize,
    epsilon: f32,
) -> Result<(), BackendError> {
    const OP: &str = "l2_norm_heads";
    if heads == 0 || head_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "heads/head_dim",
        });
    }
    expect_positive(OP, "epsilon", epsilon)?;
    let total = heads
        .checked_mul(head_dim)
        .ok_or(BackendError::ShapeMismatch {
            op: OP,
            detail: "dimensão da L2 norm excede usize".to_owned(),
        })?;
    plan.expect_f32_len(input, OP, total)?;
    let head_dim_u32 = to_u32(OP, head_dim, "head_dim")?;
    let heads_u32 = to_u32(OP, heads, "cabeças")?;
    let mut params = [0u32; 16];
    params[0] = head_dim_u32;
    params[1] = heads_u32;
    params[2] = epsilon.to_bits();
    let input_buffer = plan.tensor(input, OP)?.buffer;
    let input_size = plan.tensor(input, OP)?.size;
    let dummy = plan.context.dummy_buffer;
    plan.push_dispatch(
        OP,
        ShaderKind::L2NormHeads,
        [heads_u32, 1, 1],
        params,
        [input_buffer, dummy, dummy, dummy],
        [input_size, 4, 4, 4],
    )
}

/// Registra a ativação dos parâmetros da delta net.
///
/// `raw` tem `2 * n` valores (`beta` cru e depois `alpha` cru); `dt` e `ssm_a`
/// são vetores F32 de `n`; `beta` recebe `sigmoid(raw[h])` e `gate` recebe
/// `softplus(raw[n + h] + dt[h]) * ssm_a[h]`.
pub(super) fn delta_gates(
    plan: &mut VulkanPlan<'_>,
    raw: DeviceTensorId,
    dt: &Tensor,
    ssm_a: &Tensor,
    beta: DeviceTensorId,
    gate: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "delta_gates";
    let n = plan.tensor(beta, OP)?.len;
    if n == 0 {
        return Err(BackendError::InvalidParameter { op: OP, name: "n" });
    }
    let raw_len = n.checked_mul(2).ok_or(BackendError::ShapeMismatch {
        op: OP,
        detail: "dimensão dos portões excede usize".to_owned(),
    })?;
    plan.expect_f32_len(raw, OP, raw_len)?;
    plan.expect_f32_len(beta, OP, n)?;
    plan.expect_f32_len(gate, OP, n)?;
    super::expect_f32_vector(dt, OP, n)?;
    super::expect_f32_vector(ssm_a, OP, n)?;
    let n_u32 = to_u32(OP, n, "n")?;
    let mut params = [0u32; 16];
    params[0] = n_u32;
    let (dt_buffer, dt_size) = plan.context.resolve_weight(OP, dt)?;
    let (ssm_a_buffer, ssm_a_size) = plan.context.resolve_weight(OP, ssm_a)?;
    let mut buffers = [plan.context.dummy_buffer; ShaderKind::OPERAND_SLOTS];
    let mut sizes = [4u64; ShaderKind::OPERAND_SLOTS];
    let handles = [
        (plan.tensor(raw, OP)?.buffer, plan.tensor(raw, OP)?.size),
        (dt_buffer, dt_size),
        (ssm_a_buffer, ssm_a_size),
        (plan.tensor(beta, OP)?.buffer, plan.tensor(beta, OP)?.size),
        (plan.tensor(gate, OP)?.buffer, plan.tensor(gate, OP)?.size),
    ];
    for (index, (buffer, size)) in handles.into_iter().enumerate() {
        buffers[index] = buffer;
        sizes[index] = size;
    }
    plan.push_dispatch_full(
        OP,
        ShaderKind::DeltaGates,
        [n_u32.div_ceil(64), 1, 1],
        params,
        buffers,
        sizes,
    )
}

/// Registra um passo da recorrência delta net com estado persistente.
///
/// `state` tem `n_v_heads * head_dim * head_dim` valores transposto por cabeça
/// (`M[j * head_dim + i] = S[i][j]`) e é atualizado no lugar; `q`/`k` têm
/// `n_k_heads * head_dim`; `v`/`output` têm `n_v_heads * head_dim`; `gate` e
/// `beta` têm `n_v_heads`.
#[allow(clippy::too_many_arguments)]
pub(super) fn delta_recurrence(
    plan: &mut VulkanPlan<'_>,
    state: DeviceTensorId,
    q: DeviceTensorId,
    k: DeviceTensorId,
    v: DeviceTensorId,
    gate: DeviceTensorId,
    beta: DeviceTensorId,
    n_k_heads: usize,
    head_dim: usize,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "delta_recurrence";
    if n_k_heads == 0 || head_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "n_k_heads/head_dim",
        });
    }
    let v_len = plan.tensor(v, OP)?.len;
    if v_len == 0 || v_len % head_dim != 0 {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!("v com {v_len} valores não é múltiplo de head_dim ({head_dim})"),
        });
    }
    let n_v_heads = v_len / head_dim;
    let matrix = head_dim
        .checked_mul(head_dim)
        .and_then(|size| size.checked_mul(n_v_heads))
        .ok_or(BackendError::ShapeMismatch {
            op: OP,
            detail: "estado da recorrência excede usize".to_owned(),
        })?;
    let qk_len = n_k_heads
        .checked_mul(head_dim)
        .ok_or(BackendError::ShapeMismatch {
            op: OP,
            detail: "dimensão de q/k excede usize".to_owned(),
        })?;
    plan.expect_f32_len(state, OP, matrix)?;
    plan.expect_f32_len(q, OP, qk_len)?;
    plan.expect_f32_len(k, OP, qk_len)?;
    plan.expect_f32_len(v, OP, v_len)?;
    plan.expect_f32_len(gate, OP, n_v_heads)?;
    plan.expect_f32_len(beta, OP, n_v_heads)?;
    plan.expect_f32_len(output, OP, v_len)?;
    let n_v_u32 = to_u32(OP, n_v_heads, "n_v_heads")?;
    let n_k_u32 = to_u32(OP, n_k_heads, "n_k_heads")?;
    let head_u32 = to_u32(OP, head_dim, "head_dim")?;
    let mut params = [0u32; 16];
    params[0] = n_v_u32;
    params[1] = n_k_u32;
    params[2] = head_u32;
    // Escala de saída `1 / sqrt(head_dim)` calculada no host, como no CPU
    // (`simd/delta.rs`), para o arredondamento ser idêntico.
    params[3] = (1.0 / (head_dim as f32).sqrt()).to_bits();
    let mut buffers = [plan.context.dummy_buffer; ShaderKind::OPERAND_SLOTS];
    let mut sizes = [4u64; ShaderKind::OPERAND_SLOTS];
    let ids = [state, q, k, v, gate, beta, output];
    for (index, id) in ids.into_iter().enumerate() {
        buffers[index] = plan.tensor(id, OP)?.buffer;
        sizes[index] = plan.tensor(id, OP)?.size;
    }
    plan.push_dispatch_full(
        OP,
        ShaderKind::DeltaRecurrence,
        [head_u32, n_v_u32, 1],
        params,
        buffers,
        sizes,
    )
}

/// Registra a RMSNorm por cabeça com gama e gate sigmoide de `z`.
pub(super) fn gated_norm_heads(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    z: DeviceTensorId,
    weight: &Tensor,
    head_dim: usize,
    epsilon: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "gated_norm_heads";
    if head_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "head_dim",
        });
    }
    expect_positive(OP, "epsilon", epsilon)?;
    let total = plan.tensor(input, OP)?.len;
    if total == 0 || total % head_dim != 0 {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!("entrada com {total} valores não é múltipla de head_dim ({head_dim})"),
        });
    }
    let n_heads = total / head_dim;
    plan.expect_f32_len(input, OP, total)?;
    plan.expect_f32_len(z, OP, total)?;
    plan.expect_f32_len(output, OP, total)?;
    super::expect_f32_vector(weight, OP, head_dim)?;
    let head_u32 = to_u32(OP, head_dim, "head_dim")?;
    let heads_u32 = to_u32(OP, n_heads, "cabeças")?;
    let mut params = [0u32; 16];
    params[0] = head_u32;
    params[1] = heads_u32;
    params[2] = epsilon.to_bits();
    let (weight_buffer, weight_size) = plan.context.resolve_weight(OP, weight)?;
    let input_buffer = plan.tensor(input, OP)?.buffer;
    let input_size = plan.tensor(input, OP)?.size;
    let z_buffer = plan.tensor(z, OP)?.buffer;
    let z_size = plan.tensor(z, OP)?.size;
    let output_buffer = plan.tensor(output, OP)?.buffer;
    let output_size = plan.tensor(output, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::GatedNormHeads,
        [heads_u32, 1, 1],
        params,
        [input_buffer, z_buffer, weight_buffer, output_buffer],
        [input_size, z_size, weight_size, output_size],
    )
}

/// Obtém ou cria os buffers persistentes do estado recorrente de uma camada.
///
/// Na criação o conteúdo do host é sempre enviado (`upload` precisa ser
/// verdadeiro); em reuso, `upload` verdadeiro sobrescreve os buffers com o
/// estado do host (após reset/restauração ou volta ao caminho CPU).
pub(super) fn attach_delta_state(
    plan: &mut VulkanPlan<'_>,
    cache_id: u64,
    layer: usize,
    history: &[f32],
    state: &[f32],
    upload: bool,
) -> Result<(DeviceTensorId, DeviceTensorId), BackendError> {
    const OP: &str = "device_plan.attach_delta_state";
    let history_len = history.len();
    let state_len = state.len();
    if history_len == 0 || state_len == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "history/state",
        });
    }
    let history_bytes = u64::try_from(history_len)
        .ok()
        .and_then(|len| len.checked_mul(4))
        .ok_or_else(|| exec_error(OP, "histórico da conv excede u64".to_owned()))?;
    let state_bytes = u64::try_from(state_len)
        .ok()
        .and_then(|len| len.checked_mul(4))
        .ok_or_else(|| exec_error(OP, "estado delta net excede u64".to_owned()))?;
    let clock = plan.context.device_kv_clock.saturating_add(1).max(1);
    plan.context.device_kv_clock = clock;
    let existing = plan
        .context
        .device_delta_caches
        .get(&cache_id)
        .and_then(|cache| cache.layers.get(&layer))
        .map(|entry| {
            (
                entry.history.buffer,
                entry.history.size,
                entry.state.buffer,
                entry.state.size,
                entry.history_len,
                entry.state_len,
            )
        });
    let (history_buffer, history_size, state_buffer, state_size) = if let Some((
        hb,
        hs,
        sb,
        ss,
        stored_history,
        stored_state,
    )) = existing
    {
        if stored_history != history_len || stored_state != state_len {
            return Err(BackendError::ShapeMismatch {
                op: OP,
                detail: format!(
                    "estado delta net existente com {stored_history}/{stored_state} valores, recebido {history_len}/{state_len}"
                ),
            });
        }
        if let Some(cache) = plan.context.device_delta_caches.get_mut(&cache_id) {
            cache.last_use = clock;
        }
        if upload {
            plan.uploads.push(PendingUpload {
                target: hb,
                size: hs,
                target_offset: 0,
                data: f32_bytes(history),
            });
            plan.uploads.push(PendingUpload {
                target: sb,
                size: ss,
                target_offset: 0,
                data: f32_bytes(state),
            });
        }
        (hb, hs, sb, ss)
    } else {
        if !upload {
            return Err(exec_error(
                OP,
                "estado delta net ausente no dispositivo e sem estado do host".to_owned(),
            ));
        }
        let history_alloc = plan.context.allocate_persistent(OP, history_bytes)?;
        let state_alloc = match plan.context.allocate_persistent(OP, state_bytes) {
            Ok(alloc) => alloc,
            Err(err) => {
                plan.context.release_alloc(history_alloc);
                return Err(err);
            }
        };
        plan.uploads.push(PendingUpload {
            target: history_alloc.buffer,
            size: history_alloc.size,
            target_offset: 0,
            data: f32_bytes(history),
        });
        plan.uploads.push(PendingUpload {
            target: state_alloc.buffer,
            size: state_alloc.size,
            target_offset: 0,
            data: f32_bytes(state),
        });
        let handles = (
            history_alloc.buffer,
            history_alloc.size,
            state_alloc.buffer,
            state_alloc.size,
        );
        let layer_bytes = history_alloc.size.saturating_add(state_alloc.size);
        {
            let cache = plan
                .context
                .device_delta_caches
                .entry(cache_id)
                .or_insert_with(|| DeviceDeltaCache {
                    layers: HashMap::new(),
                    bytes: 0,
                    last_use: clock,
                });
            cache.last_use = clock;
            cache.bytes = cache.bytes.saturating_add(layer_bytes);
            cache.layers.insert(
                layer,
                DeviceDeltaLayer {
                    history: history_alloc,
                    state: state_alloc,
                    history_len,
                    state_len,
                },
            );
        }
        plan.context.device_delta_cache_bytes = plan
            .context
            .device_delta_cache_bytes
            .saturating_add(layer_bytes);
        plan.context.evict_delta_caches(cache_id);
        handles
    };
    let history_id = push_persistent_tensor(
        plan,
        history_buffer,
        history_size,
        Shape::new(vec![history_len]),
        history_len,
        OP,
    )?;
    let state_id = push_persistent_tensor(
        plan,
        state_buffer,
        state_size,
        Shape::new(vec![state_len]),
        state_len,
        OP,
    )?;
    Ok((history_id, state_id))
}

impl Context {
    /// Remove estados recorrentes menos usados até caber no orçamento,
    /// preservando o cache atualmente em uso.
    pub(crate) fn evict_delta_caches(&mut self, keep: u64) {
        while self.device_delta_cache_bytes > DELTA_CACHE_BUDGET_BYTES {
            let Some(oldest) = self
                .device_delta_caches
                .iter()
                .filter(|(id, _)| **id != keep)
                .min_by_key(|(_, cache)| cache.last_use)
                .map(|(&id, _)| id)
            else {
                break;
            };
            let Some(cache) = self.device_delta_caches.remove(&oldest) else {
                break;
            };
            self.device_delta_cache_bytes =
                self.device_delta_cache_bytes.saturating_sub(cache.bytes);
            for (_, layer) in cache.layers {
                self.release_alloc(layer.history);
                self.release_alloc(layer.state);
            }
        }
    }
}
