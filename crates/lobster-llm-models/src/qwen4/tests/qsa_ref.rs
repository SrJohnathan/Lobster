//! Referência escalar independente da camada QSA e dados dos testes.

use lobster_core_tensor::{Shape, Tensor};

use crate::qwen4::config::{Qwen4Config, Qwen4SsmConfig};
use crate::qwen4::qsa::{IndexerWeights, QsaLayer};

pub(super) const N_EMBD: usize = 16;
pub(super) const N_HEADS: usize = 4;
const N_KV: usize = 2;
const HEAD_DIM: usize = 4;
const ROPE_DIM: usize = 4;
const SECTIONS: [usize; 4] = [2, 0, 0, 0];
const THETA: f32 = 10_000.0;
const EPSILON: f32 = 1e-6;
const IDX_HEADS: usize = 2;
const IDX_DIM: usize = 4;
const KPOOL: usize = 2;
const TOP_K: usize = 2;

/// Modo de atenção da referência.
pub(super) enum RefMode {
    /// Atende todas as posições `0..=position`.
    Dense,
    /// Usa o indexador QSA (blocos melhores + cauda).
    Indexer,
    /// Atende exatamente as células indicadas.
    Cells(Vec<usize>),
}

/// Configuração pequena para exercitar QSA e seleção.
pub(super) fn test_config() -> Qwen4Config {
    Qwen4Config {
        n_vocab: 8,
        block_count: 1,
        nextn_predict_layers: 0,
        n_layers: 1,
        n_embd: N_EMBD,
        n_heads: N_HEADS,
        n_kv_heads: N_KV,
        head_dim: HEAD_DIM,
        context_length: 64,
        rms_epsilon: EPSILON,
        rope_theta: THETA,
        rope_dim: ROPE_DIM,
        rope_sections: SECTIONS,
        recurrent: vec![false],
        compress_ratios: vec![KPOOL],
        compress_ratio: KPOOL,
        n_expert: 2,
        n_expert_used: 1,
        expert_ff: 4,
        expert_shared_ff: 4,
        ssm: Qwen4SsmConfig {
            conv_kernel: 2,
            state_size: 2,
            group_count: 1,
            time_step_rank: 1,
            inner_size: 2,
        },
        hc_count: 2,
        hc_low_rank: 2,
        indexer_head_count: IDX_HEADS,
        indexer_key_length: IDX_DIM,
        indexer_top_k: TOP_K,
        ple: None,
    }
}

/// Pesos determinísticos da camada QSA de teste (formas Core row-major).
pub(super) struct QsaRefWeights {
    pub(super) q: Vec<f32>,
    pub(super) k: Vec<f32>,
    pub(super) v: Vec<f32>,
    pub(super) q_norm: Vec<f32>,
    pub(super) k_norm: Vec<f32>,
    pub(super) output: Vec<f32>,
    pub(super) idx_q: Vec<f32>,
    pub(super) idx_k: Vec<f32>,
    pub(super) idx_q_norm: Vec<f32>,
    pub(super) idx_k_norm: Vec<f32>,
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

/// Gera os pesos determinísticos dos testes.
pub(super) fn weights() -> QsaRefWeights {
    let gamma = |seed: u64, count: usize| -> Vec<f32> {
        pseudo_values(seed, count, 0.1)
            .into_iter()
            .map(|value| 1.0 + value)
            .collect()
    };
    QsaRefWeights {
        q: pseudo_values(501, 2 * HEAD_DIM * N_HEADS * N_EMBD, 0.25),
        k: pseudo_values(502, N_KV * HEAD_DIM * N_EMBD, 0.25),
        v: pseudo_values(503, N_KV * HEAD_DIM * N_EMBD, 0.25),
        q_norm: gamma(504, HEAD_DIM),
        k_norm: gamma(505, HEAD_DIM),
        output: pseudo_values(506, N_EMBD * N_HEADS * HEAD_DIM, 0.25),
        idx_q: pseudo_values(507, IDX_HEADS * IDX_DIM * N_EMBD, 0.25),
        idx_k: pseudo_values(508, IDX_DIM * N_EMBD, 0.25),
        idx_q_norm: gamma(509, IDX_DIM),
        idx_k_norm: gamma(510, IDX_DIM),
    }
}

// Tensor F32 row-major `[rows, cols]`.
fn matrix(values: &[f32], rows: usize, cols: usize) -> Tensor {
    assert_eq!(values.len(), rows * cols);
    Tensor::from_f32(Shape::new(vec![rows, cols]), values.to_vec()).expect("tensor F32")
}

/// Monta a camada QSA real a partir dos pesos de referência.
pub(super) fn build_layer(config: &Qwen4Config, w: &QsaRefWeights) -> QsaLayer {
    QsaLayer::new(
        0,
        config,
        matrix(&w.q, 2 * HEAD_DIM * N_HEADS, N_EMBD),
        matrix(&w.k, N_KV * HEAD_DIM, N_EMBD),
        matrix(&w.v, N_KV * HEAD_DIM, N_EMBD),
        w.q_norm.clone(),
        w.k_norm.clone(),
        matrix(&w.output, N_EMBD, N_HEADS * HEAD_DIM),
        IndexerWeights {
            q_proj: matrix(&w.idx_q, IDX_HEADS * IDX_DIM, N_EMBD),
            k_proj: matrix(&w.idx_k, IDX_DIM, N_EMBD),
            q_norm: w.idx_q_norm.clone(),
            k_norm: w.idx_k_norm.clone(),
        },
    )
    .expect("camada QSA de teste válida")
}

// Produto matriz-vetor escalar com matriz row-major `[rows, cols]`.
fn matvec(weight: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|row| (0..cols).map(|col| weight[row * cols + col] * x[col]).sum())
        .collect()
}

// RMSNorm por cabeça na referência.
fn rms_heads(values: &mut [f32], head_dim: usize, weight: &[f32], epsilon: f32) {
    for head in values.chunks_exact_mut(head_dim) {
        let mean = head.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
        let scale = (mean + epsilon).sqrt().recip();
        for (slot, &gamma) in head.iter_mut().zip(weight) {
            *slot = *slot * scale * gamma;
        }
    }
}

// RoPE Neox de referência (posições iguais equivale ao IMRoPE de texto).
fn rope_text(values: &mut [f32], head_dim: usize, rope_dim: usize, position: usize, theta: f32) {
    let half = rope_dim / 2;
    let theta_scale = theta.powf(-2.0 / rope_dim as f32);
    let mut angle = position as f32;
    let mut factors = Vec::with_capacity(half);
    for _ in 0..half {
        factors.push((angle.cos(), angle.sin()));
        angle *= theta_scale;
    }
    for head in values.chunks_exact_mut(head_dim) {
        for (i, &(cos, sin)) in factors.iter().enumerate() {
            let a = head[i];
            let b = head[i + half];
            head[i] = a * cos - b * sin;
            head[i + half] = a * sin + b * cos;
        }
    }
}

// Seleção independente do indexador: placar por bloco, empate pelo menor
// índice e cauda incompleta; devolve as células ordenadas.
fn select_ref(
    config: &Qwen4Config,
    w: &QsaRefWeights,
    inputs: &[Vec<f32>],
    raw_idx: &[Vec<f32>],
) -> Vec<usize> {
    let position = inputs.len() - 1;
    let kpool = config.compress_ratio;
    let blocks = (position + 1) / kpool;
    let mut pooled = Vec::with_capacity(blocks);
    for block in 0..blocks {
        let mut key = vec![0.0f32; IDX_DIM];
        for member in 0..kpool {
            let raw = &raw_idx[block * kpool + member];
            for (slot, &value) in key.iter_mut().zip(raw) {
                *slot += value;
            }
        }
        for value in &mut key {
            *value /= kpool as f32;
        }
        rms_heads(&mut key, IDX_DIM, &w.idx_k_norm, EPSILON);
        rope_text(&mut key, IDX_DIM, ROPE_DIM, block * kpool, THETA);
        pooled.push(key);
    }
    let mut query = matvec(&w.idx_q, IDX_HEADS * IDX_DIM, N_EMBD, &inputs[position]);
    rms_heads(&mut query, IDX_DIM, &w.idx_q_norm, EPSILON);
    for head in 0..IDX_HEADS {
        let slice = &mut query[head * IDX_DIM..(head + 1) * IDX_DIM];
        rope_text(slice, IDX_DIM, ROPE_DIM, position, THETA);
    }
    let scale = 1.0 / (IDX_DIM as f32).sqrt();
    let mut scores = vec![0.0f32; blocks];
    for (block, key) in pooled.iter().enumerate() {
        let mut score = 0.0f32;
        for head in 0..IDX_HEADS {
            let q = &query[head * IDX_DIM..(head + 1) * IDX_DIM];
            let dot: f32 = q.iter().zip(key).map(|(a, b)| a * b).sum();
            score += dot.max(0.0) * scale;
        }
        scores[block] = score;
    }
    let mut order: Vec<usize> = (0..blocks).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let picked = order.len().min(config.indexer_top_k / kpool);
    let mut cells = Vec::new();
    for &block in &order[..picked] {
        for member in 0..kpool {
            cells.push(block * kpool + member);
        }
    }
    for tail in blocks * kpool..=position {
        cells.push(tail);
    }
    cells.sort_unstable();
    cells
}

/// Referência escalar para o último token do prefixo `inputs`.
///
/// Recalcula projeções, RMSNorm, RoPE, atenção GQA e gate sem cache.
pub(super) fn reference_step(
    config: &Qwen4Config,
    w: &QsaRefWeights,
    inputs: &[Vec<f32>],
    mode: RefMode,
) -> Vec<f32> {
    let position = inputs.len() - 1;
    let mut keys = Vec::with_capacity(inputs.len());
    let mut values = Vec::with_capacity(inputs.len());
    let mut raw_idx = Vec::with_capacity(inputs.len());
    for (t, x) in inputs.iter().enumerate() {
        let mut k = matvec(&w.k, N_KV * HEAD_DIM, N_EMBD, x);
        let v = matvec(&w.v, N_KV * HEAD_DIM, N_EMBD, x);
        rms_heads(&mut k, HEAD_DIM, &w.k_norm, EPSILON);
        rope_text(&mut k, HEAD_DIM, ROPE_DIM, t, THETA);
        keys.push(k);
        values.push(v);
        raw_idx.push(matvec(&w.idx_k, IDX_DIM, N_EMBD, x));
    }
    let selected = match mode {
        RefMode::Dense => (0..=position).collect(),
        RefMode::Cells(cells) => cells,
        RefMode::Indexer => select_ref(config, w, inputs, &raw_idx),
    };
    let x = &inputs[position];
    let q_full = matvec(&w.q, 2 * HEAD_DIM * N_HEADS, N_EMBD, x);
    let mut q = Vec::with_capacity(N_HEADS * HEAD_DIM);
    let mut gate = Vec::with_capacity(N_HEADS * HEAD_DIM);
    for head in 0..N_HEADS {
        let base = head * 2 * HEAD_DIM;
        q.extend_from_slice(&q_full[base..base + HEAD_DIM]);
        gate.extend_from_slice(&q_full[base + HEAD_DIM..base + 2 * HEAD_DIM]);
    }
    rms_heads(&mut q, HEAD_DIM, &w.q_norm, EPSILON);
    rope_text(&mut q, HEAD_DIM, ROPE_DIM, position, THETA);
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let group = N_HEADS / N_KV;
    let mut attended = vec![0.0f32; N_HEADS * HEAD_DIM];
    for head in 0..N_HEADS {
        let kv = head / group;
        let qh = &q[head * HEAD_DIM..(head + 1) * HEAD_DIM];
        let mut scores: Vec<f32> = selected
            .iter()
            .map(|&t| {
                let kh = &keys[t][kv * HEAD_DIM..(kv + 1) * HEAD_DIM];
                qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale
            })
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for score in &mut scores {
            *score = (*score - max).exp();
            sum += *score;
        }
        for (slot, &t) in selected.iter().enumerate() {
            let weight = scores[slot] / sum;
            let vh = &values[t][kv * HEAD_DIM..(kv + 1) * HEAD_DIM];
            for d in 0..HEAD_DIM {
                attended[head * HEAD_DIM + d] += weight * vh[d];
            }
        }
    }
    for (slot, &g) in attended.iter_mut().zip(&gate) {
        *slot *= 1.0 / (1.0 + (-g).exp());
    }
    matvec(&w.output, N_EMBD, N_HEADS * HEAD_DIM, &attended)
}
