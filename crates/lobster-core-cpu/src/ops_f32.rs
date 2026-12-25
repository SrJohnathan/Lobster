//! Caminhos rápidos para tensores densos F32 nas operações escalares e em lote.

use lobster_core_backend::{RopeParams, RopeType};
use lobster_core_tensor::Tensor;

use crate::pool::SpinPool;

/// Atenção causal com query única usando slices F32 diretos.
///
/// Retorna `false` quando algum tensor não é F32; nesse caso o chamador usa o
/// caminho genérico com `Slice`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention(
    query: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    seq_len: usize,
    window: Option<usize>,
    scale: f32,
    output: &mut Tensor,
    pool: Option<&SpinPool>,
) -> bool {
    let q_dims = query.shape().dims();
    let (n_heads, head_dim) = (q_dims[0], q_dims[1]);
    let kv_dims = keys.shape().dims();
    let (n_kv, capacity) = (kv_dims[0], kv_dims[1]);
    let group = n_heads / n_kv;
    let (Some(q), Some(k), Some(v), Some(out)) = (
        query.as_f32(),
        keys.as_f32(),
        values.as_f32(),
        output.as_f32_mut(),
    ) else {
        return false;
    };
    #[cfg(target_arch = "x86_64")]
    if crate::simd_avx2::available() {
        // SAFETY: AVX2/FMA detectados e os slices cobrem as formas validadas.
        unsafe {
            match pool {
                Some(pool) => crate::simd_avx2::attention_pool_f32(
                    q, k, v, out, n_heads, n_kv, head_dim, capacity, seq_len, window, scale, pool,
                ),
                None => crate::simd_avx2::attention_f32(
                    q, k, v, out, n_heads, n_kv, head_dim, capacity, seq_len, window, scale,
                ),
            }
        }
        return true;
    }
    let first = window.map_or(0, |limit| seq_len.saturating_sub(limit));
    let count = seq_len - first;
    let mut scores = vec![0.0f32; count];
    for head in 0..n_heads {
        let kv_head = head / group;
        let q_base = head * head_dim;
        let kv_base = kv_head * capacity * head_dim;
        let mut max_score = f32::NEG_INFINITY;
        for (slot, position) in (first..seq_len).enumerate() {
            let k_base = kv_base + position * head_dim;
            let mut dot = 0.0f32;
            for dim in 0..head_dim {
                dot += q[q_base + dim] * k[k_base + dim];
            }
            let score = dot * scale;
            scores[slot] = score;
            if score > max_score {
                max_score = score;
            }
        }
        let mut sum = 0.0f32;
        for score in &mut scores {
            *score = (*score - max_score).exp();
            sum += *score;
        }
        let inv_sum = 1.0 / sum;
        for score in &mut scores {
            *score *= inv_sum;
        }
        for dim in 0..head_dim {
            let mut acc = 0.0f32;
            for (slot, position) in (first..seq_len).enumerate() {
                acc += scores[slot] * v[kv_base + position * head_dim + dim];
            }
            out[q_base + dim] = acc;
        }
    }
    true
}

/// SwiGLU usando slices F32 diretos.
pub(crate) fn swiglu(gate: &Tensor, up: &Tensor, output: &mut Tensor) -> bool {
    let (Some(g), Some(u), Some(y)) = (gate.as_f32(), up.as_f32(), output.as_f32_mut()) else {
        return false;
    };
    #[cfg(target_arch = "x86_64")]
    if crate::simd_avx2::available() {
        // SAFETY: AVX2/FMA detectados e os slices têm a mesma forma validada.
        unsafe { crate::simd_avx2::swiglu_f32(g, u, y) };
        return true;
    }
    for index in 0..g.len() {
        let value = g[index];
        let silu = value / (1.0 + (-value).exp());
        y[index] = silu * u[index];
    }
    true
}

/// Soma elemento a elemento usando slices F32 diretos.
pub(crate) fn add(a: &Tensor, b: &Tensor, output: &mut Tensor) -> bool {
    let (Some(left), Some(right), Some(y)) = (a.as_f32(), b.as_f32(), output.as_f32_mut()) else {
        return false;
    };
    for index in 0..left.len() {
        y[index] = left[index] + right[index];
    }
    true
}

/// RMSNorm usando slices F32 diretos.
pub(crate) fn rms_norm(input: &Tensor, weight: &Tensor, epsilon: f32, output: &mut Tensor) -> bool {
    let (Some(x), Some(w), Some(y)) = (input.as_f32(), weight.as_f32(), output.as_f32_mut()) else {
        return false;
    };
    let mut sum_squares = 0.0f32;
    for &value in x {
        sum_squares += value * value;
    }
    let scale = 1.0 / (sum_squares / x.len() as f32 + epsilon).sqrt();
    for index in 0..x.len() {
        y[index] = x[index] * scale * w[index];
    }
    true
}

/// RMSNorm em lote `[lote, n]` usando slices F32 diretos.
pub(crate) fn rms_norm_batch(
    input: &Tensor,
    weight: &Tensor,
    epsilon: f32,
    output: &mut Tensor,
) -> bool {
    let dims = input.shape().dims();
    let (batch, n) = (dims[0], dims[1]);
    let (Some(x), Some(w), Some(y)) = (input.as_f32(), weight.as_f32(), output.as_f32_mut()) else {
        return false;
    };
    for token in 0..batch {
        let base = token * n;
        let mut sum_squares = 0.0f32;
        for index in 0..n {
            let value = x[base + index];
            sum_squares += value * value;
        }
        let scale = 1.0 / (sum_squares / n as f32 + epsilon).sqrt();
        for index in 0..n {
            y[base + index] = x[base + index] * scale * w[index];
        }
    }
    true
}

/// RoPE em lote `[lote, n_heads, head_dim]` usando slice F32 direto.
pub(crate) fn rope_batch(input: &mut Tensor, params: RopeParams) -> bool {
    let batch = input.shape().dims()[0];
    let token_len = params.n_heads * params.head_dim;
    let half = params.rope_dim / 2;
    let Some(data) = input.as_f32_mut() else {
        return false;
    };
    for pair in 0..half {
        let frequency = params
            .freq_base
            .powf(-2.0 * pair as f32 / params.rope_dim as f32);
        for token in 0..batch {
            let angle = (params.position + token) as f32 * frequency;
            let (sin, cos) = angle.sin_cos();
            for head in 0..params.n_heads {
                let base = token * token_len + head * params.head_dim;
                let (first_index, second_index) = match params.rope_type {
                    RopeType::Normal => (base + 2 * pair, base + 2 * pair + 1),
                    RopeType::Neox => (base + pair, base + pair + half),
                };
                let first = data[first_index];
                let second = data[second_index];
                data[first_index] = first * cos - second * sin;
                data[second_index] = first * sin + second * cos;
            }
        }
    }
    true
}

/// Atenção causal em lote usando slices F32 diretos.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_batch(
    query: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    start_position: usize,
    window: Option<usize>,
    scale: f32,
    output: &mut Tensor,
    pool: Option<&SpinPool>,
) -> bool {
    let q_dims = query.shape().dims();
    let (batch, n_heads, head_dim) = (q_dims[0], q_dims[1], q_dims[2]);
    let kv_dims = keys.shape().dims();
    let (n_kv, capacity) = (kv_dims[0], kv_dims[1]);
    let group = n_heads / n_kv;
    let (Some(q), Some(k), Some(v), Some(out)) = (
        query.as_f32(),
        keys.as_f32(),
        values.as_f32(),
        output.as_f32_mut(),
    ) else {
        return false;
    };
    #[cfg(target_arch = "x86_64")]
    if crate::simd_avx2::available() {
        // SAFETY: AVX2/FMA detectados e os slices cobrem as formas validadas.
        unsafe {
            match pool {
                Some(pool) => crate::simd_avx2::attention_batch_pool_f32(
                    q,
                    k,
                    v,
                    out,
                    batch,
                    n_heads,
                    n_kv,
                    head_dim,
                    capacity,
                    start_position,
                    window,
                    scale,
                    pool,
                ),
                None => crate::simd_avx2::attention_batch_f32(
                    q,
                    k,
                    v,
                    out,
                    batch,
                    n_heads,
                    n_kv,
                    head_dim,
                    capacity,
                    start_position,
                    window,
                    scale,
                ),
            }
        }
        return true;
    }
    let mut scores = vec![0.0f32; start_position + batch];
    for token in 0..batch {
        let seq_len = start_position + token + 1;
        let first = window.map_or(0, |limit| seq_len.saturating_sub(limit));
        let count = seq_len - first;
        let token_offset = token * n_heads * head_dim;
        for head in 0..n_heads {
            let kv_head = head / group;
            let q_base = token_offset + head * head_dim;
            let kv_base = kv_head * capacity * head_dim;
            let mut max_score = f32::NEG_INFINITY;
            for (slot, position) in (first..seq_len).enumerate() {
                let k_base = kv_base + position * head_dim;
                let mut dot = 0.0f32;
                for dim in 0..head_dim {
                    dot += q[q_base + dim] * k[k_base + dim];
                }
                let score = dot * scale;
                scores[slot] = score;
                if score > max_score {
                    max_score = score;
                }
            }
            let mut sum = 0.0f32;
            for score in &mut scores[..count] {
                *score = (*score - max_score).exp();
                sum += *score;
            }
            let inv_sum = 1.0 / sum;
            for score in &mut scores[..count] {
                *score *= inv_sum;
            }
            for dim in 0..head_dim {
                let mut acc = 0.0f32;
                for (slot, position) in (first..seq_len).enumerate() {
                    acc += scores[slot] * v[kv_base + position * head_dim + dim];
                }
                out[q_base + dim] = acc;
            }
        }
    }
    true
}
