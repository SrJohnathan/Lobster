//! Forward Llama de referência, escrito de forma independente dos kernels.

use super::tiny::{
    HEAD_DIM, N_EMBD, N_FFN, N_HEADS, N_KV_HEADS, N_LAYERS, N_VOCAB, RMS_EPSILON, ROPE_DIM,
    ROPE_THETA, TinyModel,
};

/// Executa o forward completo usando `output.weight` como matriz de saída.
pub fn forward(model: &TinyModel, tokens: &[u32]) -> Vec<f32> {
    forward_with(model, tokens, true)
}

/// Executa o forward completo; com `include_output = false`, usa `token_embd.weight`.
pub fn forward_with(model: &TinyModel, tokens: &[u32], include_output: bool) -> Vec<f32> {
    let q_dim = N_HEADS * HEAD_DIM;
    let kv_dim = N_KV_HEADS * HEAD_DIM;
    let group = N_HEADS / N_KV_HEADS;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();

    let mut keys = vec![vec![Vec::<Vec<f32>>::new(); N_KV_HEADS]; N_LAYERS];
    let mut values = vec![vec![Vec::<Vec<f32>>::new(); N_KV_HEADS]; N_LAYERS];
    let mut logits = vec![0.0f32; N_VOCAB];

    for (position, &token) in tokens.iter().enumerate() {
        let token = token as usize;
        let table = model.weight("token_embd.weight");
        let mut x = table[token * N_EMBD..(token + 1) * N_EMBD].to_vec();

        for layer in 0..N_LAYERS {
            let weight = |suffix: &str| model.weight(&format!("blk.{layer}.{suffix}"));

            let norm = rms_norm(&x, weight("attn_norm.weight"));
            let mut q = mat_vec(weight("attn_q.weight"), q_dim, N_EMBD, &norm);
            let mut k = mat_vec(weight("attn_k.weight"), kv_dim, N_EMBD, &norm);
            let v = mat_vec(weight("attn_v.weight"), kv_dim, N_EMBD, &norm);
            rope(&mut q, position, N_HEADS);
            rope(&mut k, position, N_KV_HEADS);

            for kv_head in 0..N_KV_HEADS {
                let range = kv_head * HEAD_DIM..(kv_head + 1) * HEAD_DIM;
                keys[layer][kv_head].push(k[range.clone()].to_vec());
                values[layer][kv_head].push(v[range].to_vec());
            }

            let mut attn = vec![0.0f32; q_dim];
            for head in 0..N_HEADS {
                let kv_head = head / group;
                let q_head = &q[head * HEAD_DIM..(head + 1) * HEAD_DIM];
                let seq_len = keys[layer][kv_head].len();
                let mut scores: Vec<f32> = (0..seq_len)
                    .map(|t| dot(q_head, &keys[layer][kv_head][t]) * scale)
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for score in &mut scores {
                    *score = (*score - max).exp();
                    sum += *score;
                }
                for d in 0..HEAD_DIM {
                    let mut acc = 0.0f32;
                    for (t, score) in scores.iter().enumerate() {
                        acc += (score / sum) * values[layer][kv_head][t][d];
                    }
                    attn[head * HEAD_DIM + d] = acc;
                }
            }

            let projected = mat_vec(weight("attn_output.weight"), N_EMBD, q_dim, &attn);
            add_into(&mut x, &projected);

            let norm = rms_norm(&x, weight("ffn_norm.weight"));
            let gate = mat_vec(weight("ffn_gate.weight"), N_FFN, N_EMBD, &norm);
            let up = mat_vec(weight("ffn_up.weight"), N_FFN, N_EMBD, &norm);
            let hidden: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let down = mat_vec(weight("ffn_down.weight"), N_EMBD, N_FFN, &hidden);
            add_into(&mut x, &down);
        }

        if position + 1 == tokens.len() {
            let norm = rms_norm(&x, model.weight("output_norm.weight"));
            let output_weight = if include_output {
                model.weight("output.weight")
            } else {
                model.weight("token_embd.weight")
            };
            logits = mat_vec(output_weight, N_VOCAB, N_EMBD, &norm);
        }
    }
    logits
}

/// Produto matriz-vetor row-major com pesos `[rows, cols]`.
fn mat_vec(weight: &[f32], rows: usize, cols: usize, input: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for (row, slot) in out.iter_mut().enumerate() {
        let base = row * cols;
        let mut sum = 0.0f32;
        for col in 0..cols {
            sum += weight[base + col] * input[col];
        }
        *slot = sum;
    }
    out
}

/// RMSNorm com peso por dimensão.
fn rms_norm(input: &[f32], weight: &[f32]) -> Vec<f32> {
    let mean_squares: f32 =
        input.iter().map(|value| value * value).sum::<f32>() / input.len() as f32;
    let scale = 1.0 / (mean_squares + RMS_EPSILON).sqrt();
    input
        .iter()
        .zip(weight.iter())
        .map(|(&x, &w)| x * scale * w)
        .collect()
}

/// RoPE normal do llama.cpp por cabeça, com pares `(2i, 2i + 1)`.
fn rope(data: &mut [f32], position: usize, n_heads: usize) {
    let half = ROPE_DIM / 2;
    for head in 0..n_heads {
        let base = head * HEAD_DIM;
        for pair in 0..half {
            let frequency = ROPE_THETA.powf(-2.0 * pair as f32 / ROPE_DIM as f32);
            let angle = position as f32 * frequency;
            let (sin, cos) = angle.sin_cos();
            let first_index = base + 2 * pair;
            let second_index = first_index + 1;
            let first = data[first_index];
            let second = data[second_index];
            data[first_index] = first * cos - second * sin;
            data[second_index] = first * sin + second * cos;
        }
    }
}

/// Soma produto escalar entre dois vetores de mesma dimensão.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Soma `delta` em `target`.
fn add_into(target: &mut [f32], delta: &[f32]) {
    for (slot, value) in target.iter_mut().zip(delta.iter()) {
        *slot += *value;
    }
}
