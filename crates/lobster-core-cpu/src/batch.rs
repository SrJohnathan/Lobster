//! Validação e despacho das operações em lote (prefill) do backend CPU.

use lobster_core_backend::{BackendError, RopeParams};
#[cfg(target_arch = "x86_64")]
use lobster_core_tensor::DType;
use lobster_core_tensor::Tensor;

use crate::cpu::{CpuBackend, PARALLEL_MIN_WORK, attention_parallel_worth};
use crate::ops_batch;
use crate::ops_quant_batch;
use crate::ops_quant_embed;
use crate::validate::{
    expect_dense, expect_finite, expect_output_shape, expect_positive, expect_rank, expect_shape,
};

/// Produto matriz-matriz em lote, escolhendo kernel quantizado/denso e pool.
pub(crate) fn mat_mul(
    backend: &CpuBackend,
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "mat_mul";
    expect_rank(weight, OP, 2, "2 ([linhas, colunas])")?;
    expect_rank(input, OP, 2, "2 ([lote, colunas])")?;
    expect_rank(output, OP, 2, "2 ([lote, linhas])")?;
    let w_dims = weight.shape().dims();
    let (rows, cols) = (w_dims[0], w_dims[1]);
    let i_dims = input.shape().dims();
    let (batch, input_cols) = (i_dims[0], i_dims[1]);
    if input_cols != cols {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!("colunas da entrada ({input_cols}) diferentes das do peso ({cols})"),
        });
    }
    if batch == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "lote",
        });
    }
    expect_output_shape(output, OP, &[batch, rows])?;
    expect_dense(input, OP)?;
    expect_dense(output, OP)?;
    let work = rows.saturating_mul(cols).saturating_mul(batch);
    let parallel = backend.pool().is_some() && rows >= 2 && work >= PARALLEL_MIN_WORK;
    if weight.dtype().is_quantized() {
        #[cfg(target_arch = "x86_64")]
        if weight.dtype() == DType::Q8_0
            && let Some(blocks) = backend.q8_0_blocks(input, batch, cols)
        {
            return crate::q8_0_int::product(
                weight,
                &blocks,
                batch,
                output,
                backend.pool().filter(|_| parallel),
                backend.q8_0_packed(weight).as_deref(),
            );
        }
        // O Q6_K repackado usa ativação Q8_K deslocada para `u8`; os demais
        // caminhos (Q4_K e fallback bruto) usam a codificação assinada.
        let packed_candidate = if crate::ops_quant::use_q8k_kernel(weight.dtype()) {
            backend.repacked_weight(weight)
        } else {
            None
        };
        let unsigned_q8 = packed_candidate
            .as_ref()
            .is_some_and(|packed| packed.uses_unsigned_q8());
        let q8 = backend.q8_blocks(input, weight.dtype(), batch, cols, unsigned_q8);
        let q8_slice = q8.as_deref().map(Vec::as_slice);
        let packed = if q8_slice.is_some() {
            packed_candidate
        } else {
            None
        };
        let packed_ref = packed.as_deref();
        if parallel {
            if let Some(pool) = backend.pool() {
                return ops_quant_batch::mat_mul_parallel(
                    weight, input, output, pool, q8_slice, packed_ref,
                );
            }
        }
        return ops_quant_batch::mat_mul(weight, input, output, q8_slice, packed_ref);
    }
    expect_dense(weight, OP)?;
    #[cfg(target_arch = "x86_64")]
    if crate::dense_batch::mat_mul(backend, weight, input, output) {
        return Ok(());
    }
    ops_batch::mat_mul(weight, input, output);
    Ok(())
}

/// Embedding em lote: valida tabela, tokens e saída antes de escrever.
pub(crate) fn embedding_batch(
    table: &Tensor,
    tokens: &[u32],
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "embedding_batch";
    expect_rank(table, OP, 2, "2 ([vocab, embedding_dim])")?;
    expect_rank(output, OP, 2, "2 ([lote, embedding_dim])")?;
    let table_dims = table.shape().dims();
    let (vocab, dim) = (table_dims[0], table_dims[1]);
    if dim == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "embedding_dim",
        });
    }
    if tokens.is_empty() {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "tokens",
        });
    }
    expect_output_shape(output, OP, &[tokens.len(), dim])?;
    expect_dense(output, OP)?;
    for &token in tokens {
        if token as usize >= vocab {
            return Err(BackendError::InvalidParameter {
                op: OP,
                name: "token",
            });
        }
    }
    let dtype = table.dtype();
    if dtype.is_quantized() {
        if dim % dtype.block_values() != 0 {
            return Err(BackendError::ShapeMismatch {
                op: OP,
                detail: format!(
                    "embedding_dim ({dim}) não é múltiplo do bloco de {} valores de {}",
                    dtype.block_values(),
                    dtype.as_str()
                ),
            });
        }
    } else {
        expect_dense(table, OP)?;
    }
    ops_quant_embed::embedding_batch(table, tokens, output)
}

/// RMSNorm em lote: valida `[lote, n]` e o vetor de pesos `[n]`.
pub(crate) fn rms_norm_batch(
    input: &Tensor,
    weight: &Tensor,
    epsilon: f32,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "rms_norm_batch";
    expect_rank(input, OP, 2, "2 ([lote, n])")?;
    expect_rank(weight, OP, 1, "1 ([n])")?;
    expect_rank(output, OP, 2, "2 ([lote, n])")?;
    let dims = input.shape().dims();
    let (batch, n) = (dims[0], dims[1]);
    if batch == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "lote",
        });
    }
    if n == 0 {
        return Err(BackendError::InvalidParameter { op: OP, name: "n" });
    }
    expect_shape(weight, OP, &[n])?;
    expect_output_shape(output, OP, dims)?;
    expect_positive(OP, "epsilon", epsilon)?;
    expect_dense(input, OP)?;
    expect_dense(weight, OP)?;
    expect_dense(output, OP)?;
    ops_batch::rms_norm_batch(input, weight, epsilon, output);
    Ok(())
}

/// RoPE em lote: valida `[lote, n_heads, head_dim]` e os parâmetros.
pub(crate) fn rope_batch(input: &mut Tensor, params: RopeParams) -> Result<(), BackendError> {
    const OP: &str = "rope_batch";
    let RopeParams {
        position,
        n_heads,
        head_dim,
        rope_dim,
        freq_base,
        ..
    } = params;
    expect_rank(input, OP, 3, "3 ([lote, n_heads, head_dim])")?;
    let dims = input.shape().dims();
    let batch = dims[0];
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
    expect_shape(input, OP, &[batch, n_heads, head_dim])?;
    if rope_dim == 0 || rope_dim % 2 != 0 || rope_dim > head_dim {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "rope_dim",
        });
    }
    expect_positive(OP, "freq_base", freq_base)?;
    if position.checked_add(batch - 1).is_none() {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "position",
        });
    }
    expect_dense(input, OP)?;
    ops_batch::rope_batch(input, params);
    Ok(())
}

/// Atenção causal em lote: valida query/keys/values/saída e a janela causal.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_batch(
    backend: &CpuBackend,
    op: &'static str,
    query: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    start_position: usize,
    window: Option<usize>,
    scale: f32,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    expect_rank(query, op, 3, "3 ([lote, n_heads, head_dim])")?;
    expect_rank(keys, op, 3, "3 ([n_kv, capacity, head_dim])")?;
    expect_rank(values, op, 3, "3 ([n_kv, capacity, head_dim])")?;
    expect_rank(output, op, 3, "3 ([lote, n_heads, head_dim])")?;
    let q_dims = query.shape().dims();
    let (batch, n_heads, head_dim) = (q_dims[0], q_dims[1], q_dims[2]);
    if batch == 0 {
        return Err(BackendError::InvalidParameter { op, name: "lote" });
    }
    if n_heads == 0 || head_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op,
            name: "n_heads/head_dim",
        });
    }
    let kv_dims = keys.shape().dims();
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
    expect_shape(values, op, kv_dims)?;
    if n_heads % n_kv != 0 {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: format!("n_heads ({n_heads}) precisa ser múltiplo de n_kv ({n_kv})"),
        });
    }
    expect_output_shape(output, op, q_dims)?;
    let Some(max_seq) = start_position.checked_add(batch) else {
        return Err(BackendError::InvalidParameter {
            op,
            name: "start_position",
        });
    };
    if max_seq > capacity {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: format!(
                "start_position + lote ({max_seq}) excede a capacidade do cache ({capacity})"
            ),
        });
    }
    if window == Some(0) {
        return Err(BackendError::InvalidParameter { op, name: "window" });
    }
    expect_finite(op, "scale", scale)?;
    expect_dense(query, op)?;
    expect_dense(keys, op)?;
    expect_dense(values, op)?;
    expect_dense(output, op)?;
    let span = match window {
        Some(limit) => limit.min(start_position.saturating_add(batch)),
        None => start_position.saturating_add(batch),
    };
    let positions = batch.saturating_mul(span);
    let pool = backend
        .pool()
        .filter(|_| attention_parallel_worth(n_heads, head_dim, positions));
    ops_batch::attention_batch(
        query,
        keys,
        values,
        start_position,
        window,
        scale,
        output,
        pool,
    );
    Ok(())
}
