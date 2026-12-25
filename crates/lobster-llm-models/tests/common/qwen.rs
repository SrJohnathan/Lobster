//! Modelo Qwen2 miniatura e forward de referência para testes.

use std::collections::BTreeMap;

use super::builder::ModelBuilder;
use super::tiny::{add_matrix, add_vector};
use lobster_core_tensor::DType;

pub const N_VOCAB: usize = 7;
pub const N_EMBD: usize = 8;
pub const N_LAYERS: usize = 2;
pub const N_HEADS: usize = 2;
pub const N_KV_HEADS: usize = 1;
pub const HEAD_DIM: usize = 4;
pub const N_FFN: usize = 12;
pub const ROPE_DIM: usize = 4;
pub const RMS_EPSILON: f32 = 1e-6;
pub const ROPE_THETA: f32 = 1_000_000.0;

pub struct TinyQwen {
    weights: BTreeMap<String, Vec<f32>>,
}

impl TinyQwen {
    pub fn new() -> Self {
        let mut weights = BTreeMap::new();
        let mut add = |name: &str, count: usize, scale: f32, near_one: bool| {
            weights.insert(name.to_owned(), random_values(name, count, scale, near_one));
        };
        add("token_embd.weight", N_VOCAB * N_EMBD, 0.4, false);
        add("output_norm.weight", N_EMBD, 0.0, true);
        add("output.weight", N_VOCAB * N_EMBD, 0.4, false);
        let q_dim = N_HEADS * HEAD_DIM;
        let kv_dim = N_KV_HEADS * HEAD_DIM;
        for layer in 0..N_LAYERS {
            let name = |suffix: &str| format!("blk.{layer}.{suffix}");
            add(&name("attn_norm.weight"), N_EMBD, 0.0, true);
            add(&name("attn_q.weight"), q_dim * N_EMBD, 0.3, false);
            add(&name("attn_k.weight"), kv_dim * N_EMBD, 0.3, false);
            add(&name("attn_v.weight"), kv_dim * N_EMBD, 0.3, false);
            add(&name("attn_q.bias"), q_dim, 0.2, false);
            add(&name("attn_k.bias"), kv_dim, 0.2, false);
            add(&name("attn_v.bias"), kv_dim, 0.2, false);
            add(&name("attn_output.weight"), N_EMBD * q_dim, 0.3, false);
            add(&name("ffn_norm.weight"), N_EMBD, 0.0, true);
            add(&name("ffn_gate.weight"), N_FFN * N_EMBD, 0.3, false);
            add(&name("ffn_up.weight"), N_FFN * N_EMBD, 0.3, false);
            add(&name("ffn_down.weight"), N_EMBD * N_FFN, 0.3, false);
        }
        Self { weights }
    }

    pub fn weight(&self, name: &str) -> &[f32] {
        &self.weights[name]
    }

    pub fn to_gguf(&self) -> Vec<u8> {
        let mut builder = ModelBuilder::new()
            .meta_str("general.architecture", "qwen2")
            .meta_u32("qwen2.embedding_length", N_EMBD as u32)
            .meta_u32("qwen2.block_count", N_LAYERS as u32)
            .meta_u32("qwen2.attention.head_count", N_HEADS as u32)
            .meta_u32("qwen2.attention.head_count_kv", N_KV_HEADS as u32)
            .meta_u32("qwen2.feed_forward_length", N_FFN as u32)
            .meta_u32("qwen2.context_length", 16)
            .meta_f32("qwen2.attention.layer_norm_rms_epsilon", RMS_EPSILON)
            .meta_f32("qwen2.rope.freq_base", ROPE_THETA)
            .meta_u32("qwen2.attention.key_length", HEAD_DIM as u32)
            .meta_u32("qwen2.attention.value_length", HEAD_DIM as u32);
        builder = add_matrix(
            builder,
            "token_embd.weight",
            N_VOCAB,
            N_EMBD,
            self.weight("token_embd.weight"),
            DType::F32,
        );
        builder = add_vector(
            builder,
            "output_norm.weight",
            self.weight("output_norm.weight"),
            DType::F32,
        );
        builder = add_matrix(
            builder,
            "output.weight",
            N_VOCAB,
            N_EMBD,
            self.weight("output.weight"),
            DType::F32,
        );
        let q_dim = N_HEADS * HEAD_DIM;
        let kv_dim = N_KV_HEADS * HEAD_DIM;
        for layer in 0..N_LAYERS {
            let name = |suffix: &str| format!("blk.{layer}.{suffix}");
            builder = add_vector(
                builder,
                &name("attn_norm.weight"),
                self.weight(&name("attn_norm.weight")),
                DType::F32,
            );
            for (suffix, rows, cols) in [
                ("attn_q.weight", q_dim, N_EMBD),
                ("attn_k.weight", kv_dim, N_EMBD),
                ("attn_v.weight", kv_dim, N_EMBD),
                ("attn_output.weight", N_EMBD, q_dim),
                ("ffn_gate.weight", N_FFN, N_EMBD),
                ("ffn_up.weight", N_FFN, N_EMBD),
                ("ffn_down.weight", N_EMBD, N_FFN),
            ] {
                builder = add_matrix(
                    builder,
                    &name(suffix),
                    rows,
                    cols,
                    self.weight(&name(suffix)),
                    DType::F32,
                );
            }
            for suffix in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                builder = add_vector(
                    builder,
                    &name(suffix),
                    self.weight(&name(suffix)),
                    DType::F32,
                );
            }
            builder = add_vector(
                builder,
                &name("ffn_norm.weight"),
                self.weight(&name("ffn_norm.weight")),
                DType::F32,
            );
        }
        builder.build()
    }
}

fn random_values(name: &str, count: usize, scale: f32, near_one: bool) -> Vec<f32> {
    let mut seed = 0xcbf2_9ce4_8422_2325u64;
    for byte in name.bytes() {
        seed ^= u64::from(byte);
        seed = seed.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (0..count)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((seed >> 40) as u32) as f32 / (1u32 << 24) as f32;
            if near_one {
                1.0 + (unit - 0.5) * 0.2
            } else {
                (unit * 2.0 - 1.0) * scale
            }
        })
        .collect()
}

fn mat_vec(weight: &[f32], rows: usize, cols: usize, input: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|row| {
            (0..cols)
                .map(|col| weight[row * cols + col] * input[col])
                .sum()
        })
        .collect()
}

fn rms_norm(input: &[f32], weight: &[f32]) -> Vec<f32> {
    let mean = input.iter().map(|value| value * value).sum::<f32>() / input.len() as f32;
    let scale = 1.0 / (mean + RMS_EPSILON).sqrt();
    input
        .iter()
        .zip(weight)
        .map(|(&value, &w)| value * scale * w)
        .collect()
}

fn rope_neox(values: &mut [f32], position: usize, heads: usize) {
    let half = ROPE_DIM / 2;
    for head in 0..heads {
        let base = head * HEAD_DIM;
        for pair in 0..half {
            let angle = position as f32 * ROPE_THETA.powf(-2.0 * pair as f32 / ROPE_DIM as f32);
            let (sin, cos) = angle.sin_cos();
            let first = values[base + pair];
            let second = values[base + pair + half];
            values[base + pair] = first * cos - second * sin;
            values[base + pair + half] = first * sin + second * cos;
        }
    }
}

/// Forward Qwen2 de referência, independente dos kernels do backend.
pub fn reference_forward(model: &TinyQwen, tokens: &[u32]) -> Vec<f32> {
    let q_dim = N_HEADS * HEAD_DIM;
    let kv_dim = N_KV_HEADS * HEAD_DIM;
    let group = N_HEADS / N_KV_HEADS;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let mut keys = vec![vec![Vec::<Vec<f32>>::new(); N_KV_HEADS]; N_LAYERS];
    let mut values = vec![vec![Vec::<Vec<f32>>::new(); N_KV_HEADS]; N_LAYERS];
    let mut logits = vec![0.0f32; N_VOCAB];

    for (position, &token) in tokens.iter().enumerate() {
        let table = model.weight("token_embd.weight");
        let mut x = table[token as usize * N_EMBD..(token as usize + 1) * N_EMBD].to_vec();
        for layer in 0..N_LAYERS {
            let weight = |suffix: &str| model.weight(&format!("blk.{layer}.{suffix}"));
            let norm = rms_norm(&x, weight("attn_norm.weight"));
            let mut q = mat_vec(weight("attn_q.weight"), q_dim, N_EMBD, &norm);
            let mut k = mat_vec(weight("attn_k.weight"), kv_dim, N_EMBD, &norm);
            let mut v = mat_vec(weight("attn_v.weight"), kv_dim, N_EMBD, &norm);
            for (index, &bias) in weight("attn_q.bias").iter().enumerate() {
                q[index] += bias;
            }
            for (index, &bias) in weight("attn_k.bias").iter().enumerate() {
                k[index] += bias;
            }
            for (index, &bias) in weight("attn_v.bias").iter().enumerate() {
                v[index] += bias;
            }
            rope_neox(&mut q, position, N_HEADS);
            rope_neox(&mut k, position, N_KV_HEADS);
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
                    .map(|t| {
                        q_head
                            .iter()
                            .zip(&keys[layer][kv_head][t])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for score in &mut scores {
                    *score = (*score - max).exp();
                    sum += *score;
                }
                for dim in 0..HEAD_DIM {
                    let mut acc = 0.0f32;
                    for (t, score) in scores.iter().enumerate() {
                        acc += (score / sum) * values[layer][kv_head][t][dim];
                    }
                    attn[head * HEAD_DIM + dim] = acc;
                }
            }
            let projected = mat_vec(weight("attn_output.weight"), N_EMBD, q_dim, &attn);
            for (slot, value) in x.iter_mut().zip(projected) {
                *slot += value;
            }
            let norm = rms_norm(&x, weight("ffn_norm.weight"));
            let gate = mat_vec(weight("ffn_gate.weight"), N_FFN, N_EMBD, &norm);
            let up = mat_vec(weight("ffn_up.weight"), N_FFN, N_EMBD, &norm);
            let hidden: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let down = mat_vec(weight("ffn_down.weight"), N_EMBD, N_FFN, &hidden);
            for (slot, value) in x.iter_mut().zip(down) {
                *slot += value;
            }
        }
        let norm = rms_norm(&x, model.weight("output_norm.weight"));
        logits = mat_vec(model.weight("output.weight"), N_VOCAB, N_EMBD, &norm);
    }
    logits
}
