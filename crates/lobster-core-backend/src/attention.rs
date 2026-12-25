//! Implementação escalar de referência da atenção com janela deslizante.
//!
//! Usada como método padrão do contrato [`Backend`](crate::Backend) quando o
//! backend não fornece kernel próprio. Trabalha sobre tensores densos F32/F16
//! no host e valida formas e parâmetros antes de escrever na saída.

use lobster_core_tensor::{DType, Tensor};

use crate::BackendError;

// Converte um tensor denso em `Vec<f32>` (F32 copia; F16 converte).
fn dense(tensor: &Tensor, op: &'static str) -> Result<Vec<f32>, BackendError> {
    match tensor.dtype() {
        DType::F32 | DType::F16 => Ok(tensor.to_f32()),
        dtype => Err(BackendError::UnsupportedDType { op, dtype }),
    }
}

// Valida a saída densa e devolve a forma esperada.
fn expect_rank(
    tensor: &Tensor,
    op: &'static str,
    expected: usize,
    label: &'static str,
) -> Result<(), BackendError> {
    let rank = tensor.shape().rank();
    if rank != expected {
        return Err(BackendError::InvalidRank {
            op,
            expected: label,
            actual: rank,
        });
    }
    Ok(())
}

// Valida o cache KV e devolve `(n_kv, capacity, head_dim)`.
fn validate_kv(
    keys: &Tensor,
    values: &Tensor,
    op: &'static str,
) -> Result<(usize, usize, usize), BackendError> {
    expect_rank(keys, op, 3, "3 ([n_kv, capacity, head_dim])")?;
    expect_rank(values, op, 3, "3 ([n_kv, capacity, head_dim])")?;
    let dims = keys.shape().dims();
    let (n_kv, capacity, head_dim) = (dims[0], dims[1], dims[2]);
    if n_kv == 0 || capacity == 0 || head_dim == 0 {
        return Err(BackendError::InvalidParameter { op, name: "keys" });
    }
    if values.shape().dims() != dims {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: "values com forma diferente de keys".to_owned(),
        });
    }
    Ok((n_kv, capacity, head_dim))
}

// Calcula a atenção de todas as cabeças de uma query sobre posições
// `first..first + count` do cache KV.
#[allow(clippy::too_many_arguments)]
fn compute(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    output: &mut [f32],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    first: usize,
    count: usize,
    scale: f32,
) {
    let group = n_heads / n_kv;
    let mut scores = vec![0.0f32; count];
    for head in 0..n_heads {
        let kv_base = (head / group) * capacity * head_dim;
        let q_base = head * head_dim;
        let mut max = f32::NEG_INFINITY;
        for (slot, position) in (first..first + count).enumerate() {
            let k_base = kv_base + position * head_dim;
            let dot: f32 = (0..head_dim)
                .map(|d| query[q_base + d] * keys[k_base + d])
                .sum();
            let score = dot * scale;
            scores[slot] = score;
            if score > max {
                max = score;
            }
        }
        let mut sum = 0.0f32;
        for score in &mut scores {
            *score = (*score - max).exp();
            sum += *score;
        }
        let inverse = 1.0 / sum;
        for dim in 0..head_dim {
            let mut acc = 0.0f32;
            for (slot, position) in (first..first + count).enumerate() {
                acc += scores[slot] * values[kv_base + position * head_dim + dim];
            }
            output[q_base + dim] = acc * inverse;
        }
    }
}

// Escreve a saída em tensor denso F32 ou F16.
fn write_output(output: &mut Tensor, values: &[f32], op: &'static str) -> Result<(), BackendError> {
    if let Some(dst) = output.as_f32_mut() {
        dst.copy_from_slice(values);
        return Ok(());
    }
    if let Some(dst) = output.as_f16_mut() {
        for (slot, &value) in dst.iter_mut().zip(values) {
            *slot = lobster_core_tensor::F16::from_f32(value);
        }
        return Ok(());
    }
    Err(BackendError::UnsupportedDType {
        op,
        dtype: output.dtype(),
    })
}

/// Atenção com query única e janela opcional (implementação escalar padrão).
///
/// # Errors
/// Retorna erro de rank, forma, tipo ou parâmetro para entradas inválidas.
pub(crate) fn attention_windowed(
    query: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    seq_len: usize,
    window: Option<usize>,
    scale: f32,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "attention_windowed";
    expect_rank(query, OP, 2, "2 ([n_heads, head_dim])")?;
    expect_rank(output, OP, 2, "2 ([n_heads, head_dim])")?;
    let (n_kv, capacity, head_dim) = validate_kv(keys, values, OP)?;
    let q_dims = query.shape().dims();
    let (n_heads, q_dim) = (q_dims[0], q_dims[1]);
    if n_heads == 0 || q_dim != head_dim {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "dimensão da query incompatível com o cache".to_owned(),
        });
    }
    if n_heads % n_kv != 0 {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!("n_heads ({n_heads}) precisa ser múltiplo de n_kv ({n_kv})"),
        });
    }
    if output.shape().dims() != q_dims {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "saída com forma diferente da query".to_owned(),
        });
    }
    if seq_len == 0 || seq_len > capacity {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "seq_len",
        });
    }
    if window == Some(0) {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "window",
        });
    }
    if !scale.is_finite() {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "scale",
        });
    }
    let q = dense(query, OP)?;
    let k = dense(keys, OP)?;
    let v = dense(values, OP)?;
    let first = window.map_or(0, |w| seq_len.saturating_sub(w));
    let count = seq_len - first;
    let mut result = vec![0.0f32; n_heads * head_dim];
    compute(
        &q,
        &k,
        &v,
        &mut result,
        n_heads,
        n_kv,
        head_dim,
        capacity,
        first,
        count,
        scale,
    );
    write_output(output, &result, OP)
}

/// Atenção causal em lote com janela opcional (implementação escalar padrão).
///
/// # Errors
/// Retorna erro de rank, forma, tipo ou parâmetro para entradas inválidas.
pub(crate) fn attention_batch_windowed(
    query: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    start_position: usize,
    window: Option<usize>,
    scale: f32,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "attention_batch_windowed";
    expect_rank(query, OP, 3, "3 ([lote, n_heads, head_dim])")?;
    expect_rank(output, OP, 3, "3 ([lote, n_heads, head_dim])")?;
    let (n_kv, capacity, head_dim) = validate_kv(keys, values, OP)?;
    let q_dims = query.shape().dims();
    let (batch, n_heads, q_dim) = (q_dims[0], q_dims[1], q_dims[2]);
    if batch == 0 || n_heads == 0 || q_dim != head_dim {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "forma da query incompatível com o cache".to_owned(),
        });
    }
    if n_heads % n_kv != 0 {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!("n_heads ({n_heads}) precisa ser múltiplo de n_kv ({n_kv})"),
        });
    }
    if output.shape().dims() != q_dims {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "saída com forma diferente da query".to_owned(),
        });
    }
    let max_seq = start_position
        .checked_add(batch)
        .ok_or(BackendError::InvalidParameter {
            op: OP,
            name: "start_position",
        })?;
    if max_seq > capacity {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "start_position + lote excede a capacidade do cache".to_owned(),
        });
    }
    if window == Some(0) {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "window",
        });
    }
    if !scale.is_finite() {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "scale",
        });
    }
    let q = dense(query, OP)?;
    let k = dense(keys, OP)?;
    let v = dense(values, OP)?;
    let row = n_heads * head_dim;
    let mut result = vec![0.0f32; batch * row];
    for token in 0..batch {
        let seq_len = start_position + token + 1;
        let first = window.map_or(0, |w| seq_len.saturating_sub(w));
        let count = seq_len - first;
        compute(
            &q[token * row..(token + 1) * row],
            &k,
            &v,
            &mut result[token * row..(token + 1) * row],
            n_heads,
            n_kv,
            head_dim,
            capacity,
            first,
            count,
            scale,
        );
    }
    write_output(output, &result, OP)
}
