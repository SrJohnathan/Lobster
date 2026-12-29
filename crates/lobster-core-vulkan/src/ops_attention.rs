//! Atenção causal no backend Vulkan.
//!
//! A operação é dividida em dois despachos: `attention_scores` calcula as
//! pontuações causais do lote e `attention_output` aplica softmax e combina os
//! valores do KV cache. `attention` (query única) reutiliza o mesmo caminho
//! com lote 1 e `start_position = seq_len - 1`.

use lobster_core_backend::BackendError;
use lobster_core_tensor::Tensor;

use crate::device::VulkanBackend;
use crate::host::{dense_to_f32_bytes, write_dense_from_f32_bytes};
use crate::metrics::Slot;
use crate::shader::ShaderKind;
use crate::validate::{
    checked_count, expect_dense, expect_finite, expect_rank, expect_shape, f32_bytes, to_u32,
};

/// Núcleo comum de atenção causal em lote (usado por `attention` e `attention_batch`).
///
/// Precondições: formas já validadas, `batch > 0`, `n_heads % n_kv == 0`,
/// `start_position + batch <= capacity`, tensores densos e `scale` finito.
#[allow(clippy::too_many_arguments)]
fn attention_core(
    backend: &VulkanBackend,
    op: &'static str,
    query: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    output: &mut Tensor,
    batch: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    start_position: usize,
    scale: f32,
) -> Result<(), BackendError> {
    let max_len = start_position
        .checked_add(batch)
        .ok_or(BackendError::InvalidParameter {
            op,
            name: "start_position",
        })?;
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

    let query_bytes = dense_to_f32_bytes(query);
    let keys_bytes = dense_to_f32_bytes(keys);
    let values_bytes = dense_to_f32_bytes(values);

    // Caminho principal: um despacho, softmax online e nenhum buffer de
    // pontuações. O shader cobre head_dim até 512 (8 dimensões por thread);
    // acima disso o caminho de dois passes continua como referência.
    if head_dim <= 512 {
        let out_count = checked_count(op, token_heads, head_dim, "saída")?;
        let outputs = backend.execute(
            op,
            ShaderKind::AttentionFlash,
            [token_heads_u32, 1, 1],
            params,
            [
                Slot::Read(&query_bytes),
                Slot::Read(&keys_bytes),
                Slot::Read(&values_bytes),
                Slot::Write(f32_bytes(op, out_count, "saída")?),
            ],
        )?;
        write_dense_from_f32_bytes(output, &outputs[3]);
        return Ok(());
    }
    let score_count = checked_count(op, token_heads, max_len, "pontuações de atenção")?;
    let scores = backend.execute(
        op,
        ShaderKind::AttentionScores,
        [token_heads_u32, max_len_u32, 1],
        params,
        [
            Slot::Read(&query_bytes),
            Slot::Read(&keys_bytes),
            Slot::Write(f32_bytes(op, score_count, "pontuações de atenção")?),
            Slot::Empty,
        ],
    )?;
    let out_count = checked_count(op, token_heads, head_dim, "saída")?;
    let outputs = backend.execute(
        op,
        ShaderKind::AttentionOutput,
        [token_heads_u32, head_dim_u32, 1],
        params,
        [
            Slot::Read(&scores[2]),
            Slot::Read(&values_bytes),
            Slot::Write(f32_bytes(op, out_count, "saída")?),
            Slot::Empty,
        ],
    )?;
    write_dense_from_f32_bytes(output, &outputs[2]);
    Ok(())
}

/// Valida e executa `attention` para uma query única sobre o KV cache.
pub(crate) fn attention(
    backend: &VulkanBackend,
    query: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    seq_len: usize,
    scale: f32,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "attention";
    expect_rank(query, OP, 2, "2 ([n_heads, head_dim])")?;
    expect_rank(keys, OP, 3, "3 ([n_kv, capacity, head_dim])")?;
    expect_rank(values, OP, 3, "3 ([n_kv, capacity, head_dim])")?;
    expect_rank(output, OP, 2, "2 ([n_heads, head_dim])")?;
    let q_dims = query.shape().dims();
    let (n_heads, head_dim) = (q_dims[0], q_dims[1]);
    if n_heads == 0 || head_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "n_heads/head_dim",
        });
    }
    let kv_dims = keys.shape().dims();
    let (n_kv, capacity, kv_head_dim) = (kv_dims[0], kv_dims[1], kv_dims[2]);
    if n_kv == 0 || capacity == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "keys",
        });
    }
    if kv_head_dim != head_dim {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!(
                "head_dim das chaves ({kv_head_dim}) diferente do da query ({head_dim})"
            ),
        });
    }
    expect_shape(values, OP, kv_dims)?;
    if n_heads % n_kv != 0 {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!("n_heads ({n_heads}) precisa ser múltiplo de n_kv ({n_kv})"),
        });
    }
    expect_shape(output, OP, q_dims)?;
    if seq_len == 0 || seq_len > capacity {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "seq_len",
        });
    }
    expect_finite(OP, "scale", scale)?;
    expect_dense(query, OP)?;
    expect_dense(keys, OP)?;
    expect_dense(values, OP)?;
    expect_dense(output, OP)?;
    attention_core(
        backend,
        OP,
        query,
        keys,
        values,
        output,
        1,
        n_heads,
        n_kv,
        head_dim,
        capacity,
        seq_len - 1,
        scale,
    )
}

/// Valida e executa `attention_batch` (atenção causal em lote de prefill).
pub(crate) fn attention_batch(
    backend: &VulkanBackend,
    query: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    start_position: usize,
    scale: f32,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "attention_batch";
    expect_rank(query, OP, 3, "3 ([lote, n_heads, head_dim])")?;
    expect_rank(keys, OP, 3, "3 ([n_kv, capacity, head_dim])")?;
    expect_rank(values, OP, 3, "3 ([n_kv, capacity, head_dim])")?;
    expect_rank(output, OP, 3, "3 ([lote, n_heads, head_dim])")?;
    let q_dims = query.shape().dims();
    let (batch, n_heads, head_dim) = (q_dims[0], q_dims[1], q_dims[2]);
    if batch == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "lote",
        });
    }
    if n_heads == 0 || head_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "n_heads/head_dim",
        });
    }
    let kv_dims = keys.shape().dims();
    let (n_kv, capacity, kv_head_dim) = (kv_dims[0], kv_dims[1], kv_dims[2]);
    if n_kv == 0 || capacity == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "keys",
        });
    }
    if kv_head_dim != head_dim {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!(
                "head_dim das chaves ({kv_head_dim}) diferente do da query ({head_dim})"
            ),
        });
    }
    expect_shape(values, OP, kv_dims)?;
    if n_heads % n_kv != 0 {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!("n_heads ({n_heads}) precisa ser múltiplo de n_kv ({n_kv})"),
        });
    }
    expect_shape(output, OP, q_dims)?;
    let Some(max_seq) = start_position.checked_add(batch) else {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "start_position",
        });
    };
    if max_seq > capacity {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!(
                "start_position + lote ({max_seq}) excede a capacidade do cache ({capacity})"
            ),
        });
    }
    expect_finite(OP, "scale", scale)?;
    expect_dense(query, OP)?;
    expect_dense(keys, OP)?;
    expect_dense(values, OP)?;
    expect_dense(output, OP)?;
    attention_core(
        backend,
        OP,
        query,
        keys,
        values,
        output,
        batch,
        n_heads,
        n_kv,
        head_dim,
        capacity,
        start_position,
        scale,
    )
}
