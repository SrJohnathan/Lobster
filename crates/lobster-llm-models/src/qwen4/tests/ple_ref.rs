//! Referência escalar independente da camada PLE e dados dos testes.

use lobster_core_tensor::{Shape, Tensor};

use crate::qwen4::config::{PleConfig, Qwen4Config, Qwen4SsmConfig};
use crate::qwen4::ple::PleLayer;

pub(super) const N_EMBD: usize = 8;
pub(super) const HC: usize = 2;
pub(super) const HC_DIM: usize = HC * N_EMBD;
pub(super) const NGRAM: usize = 3;
pub(super) const N_HEADS: usize = 2;
pub(super) const HEAD_DIM: usize = N_EMBD / N_HEADS;
pub(super) const CONV_KERNEL: usize = 2;
pub(super) const EOS: u32 = 1;
const TABLE_OFFSETS: [u64; N_HEADS] = [2, 5];
const TABLE_VOCABS: [u64; N_HEADS] = [10, 8];
pub(super) const TABLE_ROWS: usize = 14;
const EPSILON: f32 = 1e-6;
const MULTIPLIERS: [u64; NGRAM] = [3, 5, 7];

/// Configuração pequena com uma camada PLE para os testes da camada.
pub(super) fn test_config() -> Qwen4Config {
    Qwen4Config {
        n_vocab: 8,
        block_count: 1,
        nextn_predict_layers: 0,
        n_layers: 1,
        n_embd: N_EMBD,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 2,
        context_length: 64,
        rms_epsilon: EPSILON,
        rope_theta: 10_000.0,
        rope_dim: 2,
        rope_sections: [1, 0, 0, 0],
        recurrent: vec![true],
        compress_ratios: vec![0],
        compress_ratio: 2,
        n_expert: 2,
        n_expert_used: 1,
        expert_ff: 4,
        expert_shared_ff: 4,
        ssm: Qwen4SsmConfig {
            conv_kernel: 3,
            state_size: 2,
            group_count: 1,
            time_step_rank: 2,
            inner_size: 4,
        },
        hc_count: HC,
        hc_low_rank: 2,
        indexer_head_count: 1,
        indexer_key_length: 4,
        indexer_top_k: 4,
        ple: Some(ple_config()),
    }
}

/// Parâmetros PLE do teste: um n-grama de 3 cabe a `n_embd` com uma cabeça.
pub(super) fn ple_config() -> PleConfig {
    PleConfig {
        layer: 0,
        ngram_size: NGRAM,
        heads_per_ngram: 1,
        n_heads: N_HEADS,
        head_dim: HEAD_DIM,
        conv_kernel: CONV_KERNEL,
        eos_token_id: EOS,
        image_token_id: None,
        layer_multipliers: MULTIPLIERS.to_vec(),
        head_offsets: TABLE_OFFSETS.to_vec(),
        head_vocab_sizes: TABLE_VOCABS.to_vec(),
    }
}

/// Pesos determinísticos da camada PLE (formas Core row-major).
pub(super) struct PleRefWeights {
    pub(super) table: Vec<f32>,
    pub(super) key: Vec<f32>,
    pub(super) value: Vec<f32>,
    pub(super) norm_key: Vec<f32>,
    pub(super) norm_query: Vec<f32>,
    pub(super) norm_conv: Vec<f32>,
    pub(super) conv1d: Vec<f32>,
}

/// Valores pseudoaleatórios determinísticos no intervalo `[-scale, scale]`.
pub(super) fn pseudo_values(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

// Gamas agrupadas com valores próximos de 1.
fn gammas(seed: u64) -> Vec<f32> {
    pseudo_values(seed, HC_DIM, 0.2)
        .into_iter()
        .map(|value| 1.0 + value)
        .collect()
}

/// Gera os pesos determinísticos dos testes.
pub(super) fn weights() -> PleRefWeights {
    PleRefWeights {
        table: pseudo_values(901, TABLE_ROWS * HEAD_DIM, 0.5),
        key: pseudo_values(902, HC_DIM * N_EMBD, 0.25),
        value: pseudo_values(903, N_EMBD * N_EMBD, 0.25),
        norm_key: gammas(904),
        norm_query: gammas(905),
        norm_conv: gammas(906),
        conv1d: pseudo_values(907, HC_DIM * CONV_KERNEL, 0.3),
    }
}

/// Tensor F32 row-major com a forma informada.
pub(super) fn tensor(values: &[f32], dims: &[usize]) -> Tensor {
    assert_eq!(values.len(), dims.iter().product::<usize>());
    Tensor::from_f32(Shape::new(dims.to_vec()), values.to_vec()).expect("tensor F32")
}

/// Monta a camada PLE real a partir dos pesos de referência.
pub(super) fn build_layer(config: &Qwen4Config, w: &PleRefWeights) -> PleLayer {
    PleLayer::new(
        0,
        config,
        ple_config(),
        tensor(&w.table, &[TABLE_ROWS, HEAD_DIM]),
        tensor(&w.key, &[HC_DIM, N_EMBD]),
        tensor(&w.value, &[N_EMBD, N_EMBD]),
        w.norm_key.clone(),
        w.norm_query.clone(),
        w.norm_conv.clone(),
        w.conv1d.clone(),
    )
    .expect("camada PLE de teste válida")
}

// Produto matriz-vetor escalar com matriz row-major `[rows, cols]`.
fn matvec(weight: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|row| (0..cols).map(|col| weight[row * cols + col] * x[col]).sum())
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

// RMSNorm agrupada por fluxo: `x * gamma / sqrt(mean(x^2) + eps)`.
fn grouped_norm(input: &[f32], gamma: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len()];
    for ((stream, gamma), slot) in input
        .chunks_exact(N_EMBD)
        .zip(gamma.chunks_exact(N_EMBD))
        .zip(out.chunks_exact_mut(N_EMBD))
    {
        let mean = stream.iter().map(|value| value * value).sum::<f32>() / N_EMBD as f32;
        let scale = (mean + EPSILON).sqrt().recip();
        for (index, value) in slot.iter_mut().enumerate() {
            *value = stream[index] * scale * gamma[index];
        }
    }
    out
}

/// Índice de cada cabeça do hash para o token `index` de `tokens`.
///
/// Escrito de forma independente do módulo do motor: monta a janela a partir
/// da sequência completa, reinicia no EOS ou no início e aplica o módulo.
pub(super) fn reference_rows(tokens: &[u32], index: usize) -> Vec<u32> {
    let mut window = [0u64; NGRAM];
    let mut cut = false;
    for (step, slot) in window.iter_mut().enumerate().take(NGRAM).skip(1) {
        let older = index.checked_sub(step).map(|prev| tokens[prev]);
        cut = cut || older.is_none() || older == Some(EOS);
        *slot = if cut {
            u64::from(EOS)
        } else {
            u64::from(older.unwrap_or(EOS))
        };
    }
    window[0] = u64::from(tokens[index]);
    let mut rows = Vec::new();
    for n in 2..=NGRAM {
        let mut mixed = 0u64;
        for j in 0..n {
            mixed ^= window[j] * MULTIPLIERS[j];
        }
        rows.push((mixed % TABLE_VOCABS[rows.len()] + TABLE_OFFSETS[rows.len()]) as u32);
    }
    rows
}

/// Referência escalar do PLE para o último token de `tokens`.
///
/// `hidden` tem uma hyper-connection corrente por token; a função recalcula a
/// saída de cada token desde o começo da sequência, sem cache.
pub(super) fn reference_step(w: &PleRefWeights, hidden: &[Vec<f32>], tokens: &[u32]) -> Vec<f32> {
    let rows = (CONV_KERNEL - 1) * NGRAM;
    let mut history = vec![vec![0.0f32; HC_DIM]; rows];
    let mut current = hidden[0].clone();
    for (index, (input, _)) in hidden.iter().zip(tokens).enumerate() {
        current = input.clone();
        let ids = reference_rows(tokens, index);
        let mut embedding = Vec::with_capacity(N_EMBD);
        for &row in &ids {
            let start = row as usize * HEAD_DIM;
            embedding.extend_from_slice(&w.table[start..start + HEAD_DIM]);
        }
        let key = grouped_norm(&matvec(&w.key, HC_DIM, N_EMBD, &embedding), &w.norm_key);
        let query = grouped_norm(&current, &w.norm_query);
        let value = matvec(&w.value, N_EMBD, N_EMBD, &embedding);
        let mut gated = vec![0.0f32; HC_DIM];
        for stream in 0..HC {
            let base = stream * N_EMBD;
            let dot: f32 = key[base..base + N_EMBD]
                .iter()
                .zip(&query[base..base + N_EMBD])
                .map(|(a, b)| a * b)
                .sum::<f32>()
                / (N_EMBD as f32).sqrt();
            let magnitude = dot.abs().max(1e-6).sqrt();
            let gate = sigmoid(if dot > 0.0 {
                magnitude
            } else if dot < 0.0 {
                -magnitude
            } else {
                0.0
            });
            for (slot, &source) in gated[base..base + N_EMBD].iter_mut().zip(&value) {
                *slot = source * gate;
            }
        }
        let normalized = grouped_norm(&gated, &w.norm_conv);
        let mut conv = vec![0.0f32; HC_DIM];
        for (channel, slot) in conv.iter_mut().enumerate() {
            let base = channel * CONV_KERNEL;
            let mut sum = 0.0f32;
            for step in 0..CONV_KERNEL - 1 {
                // O histórico guarda um vetor por token; a dilação pula linhas.
                sum += history[step * NGRAM][channel] * w.conv1d[base + step];
            }
            sum += normalized[channel] * w.conv1d[base + CONV_KERNEL - 1];
            *slot = silu(sum);
        }
        history.push(normalized);
        history.remove(0);
        current = current
            .iter()
            .zip(&gated)
            .zip(&conv)
            .map(|((&h, &g), &c)| h + g + c)
            .collect();
    }
    current
}
