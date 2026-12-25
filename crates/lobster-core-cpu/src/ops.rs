//! Kernels escalares de referência para CPU.
//!
//! Cada função pressupõe que as formas, ranks e parâmetros já foram validados
//! pelo backend; os laços são escritos em `f32` e convertem na leitura/escrita
//! dos tensores.

use crate::ops_f32;
use crate::pool::SpinPool;
use crate::shared_ptr::SharedPtr;
use crate::slice::{Slice, SliceMut};
use lobster_core_backend::{RopeParams, RopeType};
use lobster_core_tensor::{F16, Tensor};

/// Produto escalar de uma linha densa `weight[row, :]` com `input`.
pub(crate) fn dot_row(weight: &Slice<'_>, row: usize, cols: usize, input: &Slice<'_>) -> f32 {
    let base = row * cols;
    let mut sum = 0.0f32;
    for col in 0..cols {
        sum += weight.get(base + col) * input.get(col);
    }
    sum
}

/// Produto matriz-vetor row-major: `y[r] = sum_c w[r, c] * x[c]`.
pub(crate) fn mat_vec(weight: &Tensor, input: &Tensor, output: &mut Tensor) {
    let dims = weight.shape().dims();
    let (rows, cols) = (dims[0], dims[1]);
    let w = Slice::new(weight);
    let x = Slice::new(input);
    let mut y = SliceMut::new(output);

    for row in 0..rows {
        y.set(row, dot_row(&w, row, cols, &x));
    }
}

/// Versão paralela de `mat_vec`: distribui as linhas de saída no pool.
///
/// O chamador já validou formas, ranks e tipos; a saída é densa.
pub(crate) fn mat_vec_parallel(
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
    pool: &SpinPool,
) {
    let dims = weight.shape().dims();
    let (rows, cols) = (dims[0], dims[1]);
    let w = Slice::new(weight);
    let x = Slice::new(input);
    let threads = pool.threads();
    if let Some(out) = output.as_f32_mut() {
        let base = SharedPtr::new(out.as_mut_ptr());
        pool.execute(move |worker| {
            let chunk = rows.div_ceil(threads);
            let start = (worker * chunk).min(rows);
            let end = ((worker + 1) * chunk).min(rows);
            for row in start..end {
                let value = dot_row(&w, row, cols, &x);
                // SAFETY: cada worker escreve apenas em [start, end), faixas disjuntas.
                unsafe {
                    base.write(row, value);
                }
            }
        });
        return;
    }
    let mut temp = vec![0.0f32; rows];
    let base = SharedPtr::new(temp.as_mut_ptr());
    pool.execute(move |worker| {
        let chunk = rows.div_ceil(threads);
        let start = (worker * chunk).min(rows);
        let end = ((worker + 1) * chunk).min(rows);
        for row in start..end {
            let value = dot_row(&w, row, cols, &x);
            // SAFETY: cada worker escreve apenas em [start, end), faixas disjuntas.
            unsafe {
                base.write(row, value);
            }
        }
    });
    if let Some(out) = output.as_f16_mut() {
        for (slot, &value) in out.iter_mut().zip(temp.iter()) {
            *slot = F16::from_f32(value);
        }
    } else {
        unreachable!("saída densa validada pelo backend");
    }
}

/// RMSNorm sobre um vetor: `y[i] = x[i] * w[i] / sqrt(mean(x^2) + eps)`.
pub(crate) fn rms_norm(input: &Tensor, weight: &Tensor, epsilon: f32, output: &mut Tensor) {
    if ops_f32::rms_norm(input, weight, epsilon, output) {
        return;
    }
    let n = input.len();
    let x = Slice::new(input);
    let w = Slice::new(weight);
    let mut y = SliceMut::new(output);

    let mut sum_squares = 0.0f32;
    for index in 0..n {
        let value = x.get(index);
        sum_squares += value * value;
    }
    let scale = 1.0 / (sum_squares / n as f32 + epsilon).sqrt();
    for index in 0..n {
        y.set(index, x.get(index) * scale * w.get(index));
    }
}

/// Aplica RoPE em um token armazenado a partir de `offset` em `data`.
///
/// `data` contém `n_heads` cabeças de `head_dim` valores consecutivos por
/// token; os `rope_dim` primeiros canais de cada cabeça são rotacionados.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rope_apply(
    data: &mut SliceMut<'_>,
    offset: usize,
    position: usize,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    freq_base: f32,
    rope_type: RopeType,
) {
    let half = rope_dim / 2;
    // O ângulo depende só do par; calcular uma vez por par evita repetir
    // `powf`/`sin_cos` para cada cabeça.
    for pair in 0..half {
        let frequency = freq_base.powf(-2.0 * pair as f32 / rope_dim as f32);
        let angle = position as f32 * frequency;
        let (sin, cos) = angle.sin_cos();
        for head in 0..n_heads {
            let base = offset + head * head_dim;
            let (first_index, second_index) = match rope_type {
                RopeType::Normal => (base + 2 * pair, base + 2 * pair + 1),
                RopeType::Neox => (base + pair, base + pair + half),
            };
            let first = data.get(first_index);
            let second = data.get(second_index);
            data.set(first_index, first * cos - second * sin);
            data.set(second_index, first * sin + second * cos);
        }
    }
}

/// RoPE no lugar, com pares consecutivos (`Normal`) ou separados (`Neox`).
pub(crate) fn rope(input: &mut Tensor, params: RopeParams) {
    let RopeParams {
        position,
        n_heads,
        head_dim,
        rope_dim,
        freq_base,
        rope_type,
    } = params;
    let mut data = SliceMut::new(input);
    rope_apply(
        &mut data, 0, position, n_heads, head_dim, rope_dim, freq_base, rope_type,
    );
}

/// Atenção de query única sobre um KV cache `[n_kv, capacity, head_dim]`.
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
) {
    let q_dims = query.shape().dims();
    let (n_heads, head_dim) = (q_dims[0], q_dims[1]);
    let kv_dims = keys.shape().dims();
    let (n_kv, capacity) = (kv_dims[0], kv_dims[1]);
    let group = n_heads / n_kv;

    if ops_f32::attention(query, keys, values, seq_len, window, scale, output, pool) {
        return;
    }

    let q = Slice::new(query);
    let k = Slice::new(keys);
    let v = Slice::new(values);
    let mut out = SliceMut::new(output);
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
                dot += q.get(q_base + dim) * k.get(k_base + dim);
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
        for score in &mut scores {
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

/// SwiGLU: `y[i] = silu(gate[i]) * up[i]`, com `silu(x) = x / (1 + e^-x)`.
pub(crate) fn swiglu(gate: &Tensor, up: &Tensor, output: &mut Tensor) {
    if ops_f32::swiglu(gate, up, output) {
        return;
    }
    let g = Slice::new(gate);
    let u = Slice::new(up);
    let mut y = SliceMut::new(output);
    for index in 0..g.len() {
        let value = g.get(index);
        let silu = value / (1.0 + (-value).exp());
        y.set(index, silu * u.get(index));
    }
}

/// Soma elemento a elemento.
pub(crate) fn add(a: &Tensor, b: &Tensor, output: &mut Tensor) {
    if ops_f32::add(a, b, output) {
        return;
    }
    let left = Slice::new(a);
    let right = Slice::new(b);
    let mut y = SliceMut::new(output);
    for index in 0..left.len() {
        y.set(index, left.get(index) + right.get(index));
    }
}

/// Soma `bias[i]` a cada linha de `input` (rank 1 ou 2), no lugar.
pub(crate) fn add_bias_in_place(input: &mut Tensor, bias: &Tensor) {
    let rows = bias.len();
    let total = input.len();
    let b = Slice::new(bias);
    let mut data = SliceMut::new(input);
    for index in 0..total {
        let bias_index = index % rows;
        data.set(index, data.get(index) + b.get(bias_index));
    }
}

/// Copia uma linha da tabela de embedding.
pub(crate) fn embedding(table: &Tensor, token: usize, output: &mut Tensor) {
    let dims = table.shape().dims();
    let embedding_dim = dims[1];
    let row = Slice::new(table);
    let mut y = SliceMut::new(output);
    let base = token * embedding_dim;
    for index in 0..embedding_dim {
        y.set(index, row.get(base + index));
    }
}
