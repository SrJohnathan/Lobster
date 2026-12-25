//! Kernels em lote (prefill) para operações densas do backend CPU.
//!
//! Os kernels em lote processam `T` tokens de uma vez, mantendo os mesmos
//! resultados numéricos dos kernels de um token aplicados em sequência.

use lobster_core_backend::RopeParams;
use lobster_core_tensor::Tensor;

use crate::ops;
use crate::ops_f32;
use crate::pool::SpinPool;
use crate::slice::{Slice, SliceMut};

/// Produto matriz-matriz denso `Y[t] = W * X[t]` para `T` tokens.
pub(crate) fn mat_mul(weight: &Tensor, input: &Tensor, output: &mut Tensor) {
    let w_dims = weight.shape().dims();
    let (rows, cols) = (w_dims[0], w_dims[1]);
    let batch = input.shape().dims()[0];
    let w = Slice::new(weight);
    let x = Slice::new(input);
    let mut y = SliceMut::new(output);
    for t in 0..batch {
        let x_base = t * cols;
        let y_base = t * rows;
        for row in 0..rows {
            let w_base = row * cols;
            let mut sum = 0.0f32;
            for col in 0..cols {
                sum += w.get(w_base + col) * x.get(x_base + col);
            }
            y.set(y_base + row, sum);
        }
    }
}

/// RMSNorm linha a linha para `T` tokens: `input` e `output` têm forma `[T, n]`.
pub(crate) fn rms_norm_batch(input: &Tensor, weight: &Tensor, epsilon: f32, output: &mut Tensor) {
    if ops_f32::rms_norm_batch(input, weight, epsilon, output) {
        return;
    }
    let dims = input.shape().dims();
    let (batch, n) = (dims[0], dims[1]);
    let x = Slice::new(input);
    let w = Slice::new(weight);
    let mut y = SliceMut::new(output);
    for t in 0..batch {
        let base = t * n;
        let mut sum_squares = 0.0f32;
        for index in 0..n {
            let value = x.get(base + index);
            sum_squares += value * value;
        }
        let scale = 1.0 / (sum_squares / n as f32 + epsilon).sqrt();
        for index in 0..n {
            y.set(base + index, x.get(base + index) * scale * w.get(index));
        }
    }
}

/// RoPE para `T` tokens: `input` tem forma `[T, n_heads, head_dim]` e o token
/// `t` usa a posição `params.position + t`.
pub(crate) fn rope_batch(input: &mut Tensor, params: RopeParams) {
    if ops_f32::rope_batch(input, params) {
        return;
    }
    let batch = input.shape().dims()[0];
    let token_len = params.n_heads * params.head_dim;
    let mut data = SliceMut::new(input);
    for t in 0..batch {
        ops::rope_apply(
            &mut data,
            t * token_len,
            params.position + t,
            params.n_heads,
            params.head_dim,
            params.rope_dim,
            params.freq_base,
            params.rope_type,
        );
    }
}

/// Atenção causal em lote: `query`/`output` têm forma `[T, n_heads, head_dim]`
/// e o token `t` atende às posições `0..start_position + t + 1` do cache.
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
) {
    if ops_f32::attention_batch(
        query,
        keys,
        values,
        start_position,
        window,
        scale,
        output,
        pool,
    ) {
        return;
    }
    let q_dims = query.shape().dims();
    let (batch, n_heads, head_dim) = (q_dims[0], q_dims[1], q_dims[2]);
    let kv_dims = keys.shape().dims();
    let (n_kv, capacity) = (kv_dims[0], kv_dims[1]);
    let group = n_heads / n_kv;
    let q = Slice::new(query);
    let k = Slice::new(keys);
    let v = Slice::new(values);
    let mut out = SliceMut::new(output);
    let mut scores = vec![0.0f32; start_position + batch];

    for t in 0..batch {
        let seq_len = start_position + t + 1;
        let first = window.map_or(0, |limit| seq_len.saturating_sub(limit));
        let count = seq_len - first;
        let token_offset = t * n_heads * head_dim;
        for head in 0..n_heads {
            let kv_head = head / group;
            let q_base = token_offset + head * head_dim;
            let kv_base = kv_head * capacity * head_dim;

            let mut max_score = f32::NEG_INFINITY;
            for (slot, position) in (first..seq_len).enumerate() {
                let k_base = kv_base + position * head_dim;
                let mut dot = 0.0f32;
                for dim in 0..head_dim {
                    dot += q.get(q_base + dim) * k.get(k_base + dim);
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
            for score in &mut scores[..count] {
                *score /= sum;
            }

            for dim in 0..head_dim {
                let mut acc = 0.0f32;
                for (slot, position) in (first..seq_len).enumerate() {
                    acc += scores[slot] * v.get(kv_base + position * head_dim + dim);
                }
                out.set(q_base + dim, acc);
            }
        }
    }
}
