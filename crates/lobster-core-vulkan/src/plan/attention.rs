//! KV cache e atenção no plano Vulkan.

use ash::vk;
use lobster_core_backend::{BackendError, DeviceTensorId};

use crate::memory::exec_error;
use crate::plan::VulkanPlan;
use crate::shader::ShaderKind;
use crate::validate::{checked_count, expect_finite, to_u32};

/// Valida e registra o acréscimo de K/V ao cache residente.
pub(super) fn append_kv(
    plan: &mut VulkanPlan<'_>,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    k: DeviceTensorId,
    v: DeviceTensorId,
    position: usize,
    count: usize,
) -> Result<(), BackendError> {
    const OP: &str = "append_kv";
    if count == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "count",
        });
    }
    let kv_dims = plan.tensor(keys, OP)?.shape.dims().to_vec();
    if kv_dims.len() != 3 {
        return Err(BackendError::InvalidRank {
            op: OP,
            expected: "3 ([n_kv, capacity, head_dim])",
            actual: kv_dims.len(),
        });
    }
    let (n_kv, capacity, head_dim) = (kv_dims[0], kv_dims[1], kv_dims[2]);
    if n_kv == 0 || capacity == 0 || head_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "keys/values",
        });
    }
    plan.expect_f32_shape(keys, OP, &kv_dims)?;
    plan.expect_f32_shape(values, OP, &kv_dims)?;
    let source_dims = if count == 1 {
        vec![n_kv, head_dim]
    } else {
        vec![count, n_kv, head_dim]
    };
    plan.expect_f32_shape(k, OP, &source_dims)?;
    plan.expect_f32_shape(v, OP, &source_dims)?;
    let Some(end) = position.checked_add(count) else {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "position",
        });
    };
    if end > capacity {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!("position + count ({end}) excede a capacidade ({capacity})"),
        });
    }
    // Um despacho de computação dispersa K e V do lote para o cache
    // residente, no lugar de `count * n_kv` regiões de cópia por tensor:
    // mantém a cadeia no estágio de computação e elimina centenas de
    // regiões de `vkCmdCopyBuffer` por camada no prefill.
    let rows = checked_count(OP, count, n_kv, "linhas de K/V")?;
    let mut params = [0u32; 16];
    params[0] = to_u32(OP, rows, "linhas de K/V")?;
    params[1] = to_u32(OP, n_kv, "n_kv")?;
    params[2] = to_u32(OP, head_dim, "head_dim")?;
    params[3] = to_u32(OP, capacity, "capacity")?;
    params[4] = to_u32(OP, position, "position")?;
    let k_buffer = plan.tensor(k, OP)?.buffer;
    let k_size = plan.tensor(k, OP)?.size;
    let v_buffer = plan.tensor(v, OP)?.buffer;
    let v_size = plan.tensor(v, OP)?.size;
    let keys_buffer = plan.tensor(keys, OP)?.buffer;
    let keys_size = plan.tensor(keys, OP)?.size;
    let values_buffer = plan.tensor(values, OP)?.buffer;
    let values_size = plan.tensor(values, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::KvScatter,
        [params[0], 1, 1],
        params,
        [k_buffer, keys_buffer, v_buffer, values_buffer],
        [k_size, keys_size, v_size, values_size],
    )
}

/// Aloca ou reutiliza o buffer de pontuações da atenção.
fn ensure_scores(
    plan: &mut VulkanPlan<'_>,
    op: &'static str,
    count: usize,
) -> Result<(vk::Buffer, u64), BackendError> {
    let bytes = count
        .checked_mul(4)
        .ok_or_else(|| exec_error(op, "pontuações excedem usize".to_owned()))?;
    if let Some((buffer, size, capacity)) = plan.scores
        && capacity >= count
    {
        return Ok((buffer, size));
    }
    let alloc = plan.context.create_temp(op, bytes as u64)?;
    let buffer = alloc.buffer;
    let size = alloc.size;
    plan.scratch_allocs.push(alloc);
    plan.scores = Some((buffer, size, count));
    Ok((buffer, size))
}

/// Comprimento efetivo de posições a partir do qual a variante larga
/// (256 threads) passa a ser mais rápida que a de 64 threads em um token.
///
/// Medições no Gemma 4 E2B (RX 7600), média por camada: com ~5 posições a
/// de 64 threads leva 14-18 us contra 50-70 us da larga (custo fixo maior);
/// com ~63 posições, 73 us contra 39 us; com ~270, 210 us contra 110 us.
const WIDE_MIN_LEN: usize = 48;

/// Escolhe a variante da atenção de um token pelo comprimento efetivo.
///
/// `LOBSTER_ATTN_WIDE=0` força a de 64 threads e `=1` força a larga, para
/// comparação A/B; sem a variável decide pelo limite `WIDE_MIN_LEN`.
fn wide_attention_selected(effective_len: usize) -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let forced = *OVERRIDE.get_or_init(|| {
        std::env::var("LOBSTER_ATTN_WIDE")
            .ok()
            .map(|value| value != "0" && !value.is_empty())
    });
    match forced {
        Some(value) => value,
        None => effective_len >= WIDE_MIN_LEN,
    }
}

/// Implementação comum de atenção (query única ou lote).
#[allow(clippy::too_many_arguments)]
fn attention_impl(
    plan: &mut VulkanPlan<'_>,
    op: &'static str,
    query: DeviceTensorId,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    output: DeviceTensorId,
    batch: usize,
    start_position: usize,
    scale: f32,
    window: Option<usize>,
) -> Result<(), BackendError> {
    let q_dims = plan.tensor(query, op)?.shape.dims().to_vec();
    let (n_heads, head_dim) = if q_dims.len() == 2 && batch == 1 {
        (q_dims[0], q_dims[1])
    } else if q_dims.len() == 3 && q_dims[0] == batch {
        (q_dims[1], q_dims[2])
    } else {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: format!("forma de query inválida para atenção: {q_dims:?}"),
        });
    };
    if n_heads == 0 || head_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op,
            name: "n_heads/head_dim",
        });
    }
    let kv_dims = plan.tensor(keys, op)?.shape.dims().to_vec();
    if kv_dims.len() != 3 {
        return Err(BackendError::InvalidRank {
            op,
            expected: "3 ([n_kv, capacity, head_dim])",
            actual: kv_dims.len(),
        });
    }
    let (n_kv, capacity, kv_head_dim) = (kv_dims[0], kv_dims[1], kv_dims[2]);
    if n_kv == 0 || capacity == 0 {
        return Err(BackendError::InvalidParameter { op, name: "keys" });
    }
    if kv_head_dim != head_dim {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: format!(
                "head_dim das chaves ({kv_head_dim}) diferente do da query ({head_dim})"
            ),
        });
    }
    if n_heads % n_kv != 0 {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: format!("n_heads ({n_heads}) precisa ser múltiplo de n_kv ({n_kv})"),
        });
    }
    plan.expect_f32_shape(query, op, &q_dims)?;
    plan.expect_f32_shape(output, op, &q_dims)?;
    plan.expect_f32_shape(keys, op, &kv_dims)?;
    plan.expect_f32_shape(values, op, &kv_dims)?;
    let max_len = start_position
        .checked_add(batch)
        .ok_or(BackendError::InvalidParameter {
            op,
            name: "start_position",
        })?;
    if max_len > capacity {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: format!(
                "start_position + lote ({max_len}) excede a capacidade do cache ({capacity})"
            ),
        });
    }
    expect_finite(op, "scale", scale)?;
    if window == Some(0) {
        return Err(BackendError::InvalidParameter { op, name: "window" });
    }
    let window_u32 = match window {
        Some(value) => to_u32(op, value, "window")?,
        None => 0,
    };
    let token_heads = checked_count(op, batch, n_heads, "cabeças do lote")?;
    let token_heads_u32 = to_u32(op, token_heads, "cabeças do lote")?;
    let max_len_u32 = to_u32(op, max_len, "comprimento")?;
    let head_dim_u32 = to_u32(op, head_dim, "head_dim")?;
    let mut params = [0u32; 16];
    params[0] = to_u32(op, batch, "lote")?;
    params[1] = to_u32(op, n_heads, "n_heads")?;
    params[2] = to_u32(op, n_kv, "n_kv")?;
    params[3] = head_dim_u32;
    params[4] = to_u32(op, capacity, "capacity")?;
    params[5] = to_u32(op, start_position, "start_position")?;
    params[6] = scale.to_bits();
    params[7] = max_len_u32;
    params[8] = window_u32;
    let query_buffer = plan.tensor(query, op)?.buffer;
    let query_size = plan.tensor(query, op)?.size;
    let keys_buffer = plan.tensor(keys, op)?.buffer;
    let keys_size = plan.tensor(keys, op)?.size;
    let values_buffer = plan.tensor(values, op)?.buffer;
    let values_size = plan.tensor(values, op)?.size;
    let output_buffer = plan.tensor(output, op)?.buffer;
    let output_size = plan.tensor(output, op)?.size;
    // Até head_dim 512 a atenção usa o shader de um passe (softmax online);
    // acima disso mantém o caminho de dois passes como referência, que não
    // implementa janela.
    if head_dim <= 512 {
        // Com um token só há `n_heads` grupos de trabalho; a variante larga
        // (256 threads) ocupa mais a GPU. Em lote os grupos já sobram e a de
        // 64 threads mantém mais trabalho por grupo.
        let effective_len = match window {
            Some(value) => max_len.min(value),
            None => max_len,
        };
        let kind = if batch == 1 && wide_attention_selected(effective_len) {
            ShaderKind::AttentionFlashWide
        } else {
            ShaderKind::AttentionFlash
        };
        return plan.push_dispatch(
            op,
            kind,
            [token_heads_u32, 1, 1],
            params,
            [query_buffer, keys_buffer, values_buffer, output_buffer],
            [query_size, keys_size, values_size, output_size],
        );
    }
    if window.is_some() {
        return Err(BackendError::ExecutionFailed {
            op,
            detail: "janela de atenção exige head_dim <= 512 no plano".to_owned(),
        });
    }
    let score_count = checked_count(op, token_heads, max_len, "pontuações de atenção")?;
    let (scores_buffer, scores_size) = ensure_scores(plan, op, score_count)?;
    let dummy = plan.context.dummy_buffer;
    plan.push_dispatch(
        op,
        ShaderKind::AttentionScores,
        [token_heads_u32, max_len_u32, 1],
        params,
        [query_buffer, keys_buffer, scores_buffer, dummy],
        [query_size, keys_size, scores_size, 4],
    )?;
    plan.push_dispatch(
        op,
        ShaderKind::AttentionOutput,
        [token_heads_u32, head_dim_u32, 1],
        params,
        [scores_buffer, values_buffer, output_buffer, dummy],
        [scores_size, values_size, output_size, 4],
    )
}

/// Registra atenção de uma query única.
pub(super) fn attention(
    plan: &mut VulkanPlan<'_>,
    query: DeviceTensorId,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    seq_len: usize,
    scale: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "attention";
    if seq_len == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "seq_len",
        });
    }
    attention_impl(
        plan,
        OP,
        query,
        keys,
        values,
        output,
        1,
        seq_len - 1,
        scale,
        None,
    )
}

/// Registra atenção de uma query única com janela opcional.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention_windowed(
    plan: &mut VulkanPlan<'_>,
    query: DeviceTensorId,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    seq_len: usize,
    window: Option<usize>,
    scale: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "attention_windowed";
    if seq_len == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "seq_len",
        });
    }
    attention_impl(
        plan,
        OP,
        query,
        keys,
        values,
        output,
        1,
        seq_len - 1,
        scale,
        window,
    )
}

/// Registra atenção causal em lote.
pub(super) fn attention_batch(
    plan: &mut VulkanPlan<'_>,
    query: DeviceTensorId,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    start_position: usize,
    scale: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "attention_batch";
    let batch = plan
        .tensor(query, OP)?
        .shape
        .dims()
        .first()
        .copied()
        .unwrap_or(0);
    if batch == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "lote",
        });
    }
    attention_impl(
        plan,
        OP,
        query,
        keys,
        values,
        output,
        batch,
        start_position,
        scale,
        None,
    )
}

/// Registra atenção causal em lote com janela opcional.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention_batch_windowed(
    plan: &mut VulkanPlan<'_>,
    query: DeviceTensorId,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    start_position: usize,
    window: Option<usize>,
    scale: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "attention_batch_windowed";
    let batch = plan
        .tensor(query, OP)?
        .shape
        .dims()
        .first()
        .copied()
        .unwrap_or(0);
    if batch == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "lote",
        });
    }
    attention_impl(
        plan,
        OP,
        query,
        keys,
        values,
        output,
        batch,
        start_position,
        scale,
        window,
    )
}
