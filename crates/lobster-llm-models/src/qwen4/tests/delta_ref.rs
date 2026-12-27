//! Referência escalar independente da camada delta net e dados dos testes.

use lobster_core_tensor::{Shape, Tensor};

use crate::qwen4::config::{Qwen4Config, Qwen4SsmConfig};
use crate::qwen4::delta_net::{BetaAlphaWeights, DeltaNetLayer, QkvzWeights};

pub(super) const N_EMBD: usize = 8;
pub(super) const CONV_KERNEL: usize = 3;
pub(super) const HEAD_DIM: usize = 2;
pub(super) const N_K_HEADS: usize = 2;
pub(super) const N_V_HEADS: usize = 4;
pub(super) const KEY_DIM: usize = HEAD_DIM * N_K_HEADS;
pub(super) const VALUE_DIM: usize = HEAD_DIM * N_V_HEADS;
pub(super) const CHANNELS: usize = 2 * KEY_DIM + VALUE_DIM;
const EPSILON: f32 = 1e-6;
const COMPRESS_RATIO: usize = 2;

/// Configuração pequena com uma camada linear para os testes da delta net.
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
        compress_ratio: COMPRESS_RATIO,
        n_expert: 2,
        n_expert_used: 1,
        expert_ff: 4,
        expert_shared_ff: 4,
        ssm: Qwen4SsmConfig {
            conv_kernel: CONV_KERNEL,
            state_size: HEAD_DIM,
            group_count: N_K_HEADS,
            time_step_rank: N_V_HEADS,
            inner_size: VALUE_DIM,
        },
        hc_count: 2,
        hc_low_rank: 2,
        indexer_head_count: 1,
        indexer_key_length: 4,
        indexer_top_k: 4,
        ple: None,
    }
}

/// Pesos determinísticos da camada delta net (formas Core row-major).
pub(super) struct DeltaRefWeights {
    pub(super) qkv_gate: Vec<f32>,
    pub(super) beta_alpha: Vec<f32>,
    pub(super) conv: Vec<f32>,
    pub(super) dt: Vec<f32>,
    pub(super) ssm_a: Vec<f32>,
    pub(super) norm: Vec<f32>,
    pub(super) output: Vec<f32>,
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
pub(super) fn weights() -> DeltaRefWeights {
    DeltaRefWeights {
        qkv_gate: pseudo_values(801, (CHANNELS + VALUE_DIM) * N_EMBD, 0.25),
        beta_alpha: pseudo_values(802, 2 * N_V_HEADS * N_EMBD, 0.25),
        conv: pseudo_values(803, CHANNELS * CONV_KERNEL, 0.25),
        dt: pseudo_values(804, N_V_HEADS, 0.2),
        ssm_a: pseudo_values(805, N_V_HEADS, 0.2)
            .into_iter()
            .map(|value| -(1.0 + value.abs()))
            .collect(),
        norm: pseudo_values(806, HEAD_DIM, 0.1)
            .into_iter()
            .map(|value| 1.0 + value)
            .collect(),
        output: pseudo_values(807, N_EMBD * VALUE_DIM, 0.25),
    }
}

/// Tensor F32 row-major `[rows, cols]`.
pub(super) fn matrix(values: &[f32], rows: usize, cols: usize) -> Tensor {
    assert_eq!(values.len(), rows * cols);
    Tensor::from_f32(Shape::new(vec![rows, cols]), values.to_vec()).expect("tensor F32")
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

// Softplus igual ao llama.cpp (corta acima de 20).
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

// L2 norm por cabeça: x / sqrt(sum(x^2) + eps).
fn l2_norm_heads(values: &mut [f32], epsilon: f32) {
    for head in values.chunks_exact_mut(HEAD_DIM) {
        let sum: f32 = head.iter().map(|value| value * value).sum();
        let scale = (sum + epsilon).sqrt().recip();
        for value in head {
            *value *= scale;
        }
    }
}

/// Monta a camada delta net real a partir dos pesos de referência.
pub(super) fn build_layer(config: &Qwen4Config, w: &DeltaRefWeights) -> DeltaNetLayer {
    DeltaNetLayer::new(
        0,
        config,
        QkvzWeights::Merged(matrix(&w.qkv_gate, CHANNELS + VALUE_DIM, N_EMBD)),
        BetaAlphaWeights::Merged(matrix(&w.beta_alpha, 2 * N_V_HEADS, N_EMBD)),
        w.conv.clone(),
        w.dt.clone(),
        w.ssm_a.clone(),
        w.norm.clone(),
        matrix(&w.output, N_EMBD, VALUE_DIM),
    )
    .expect("camada delta net de teste válida")
}

/// Referência escalar da delta net para o último token do prefixo `inputs`.
///
/// Recalcula projeções, conv causal, L2 norm, recorrência, norma com gate e
/// `ssm_out` desde o começo da sequência, sem cache.
pub(super) fn reference_step(w: &DeltaRefWeights, inputs: &[Vec<f32>]) -> Vec<f32> {
    let mut history = vec![vec![0.0f32; CHANNELS]; CONV_KERNEL - 1];
    let matrix_size = HEAD_DIM * HEAD_DIM;
    let mut state = vec![0.0f32; N_V_HEADS * matrix_size];
    let mut output = vec![0.0f32; N_EMBD];
    for x in inputs {
        let all = matvec(&w.qkv_gate, CHANNELS + VALUE_DIM, N_EMBD, x);
        let (qkv, z) = all.split_at(CHANNELS);
        let ba = matvec(&w.beta_alpha, 2 * N_V_HEADS, N_EMBD, x);
        let (beta_raw, alpha_raw) = ba.split_at(N_V_HEADS);
        let mut conv_out = [0.0f32; CHANNELS];
        for (channel, slot) in conv_out.iter_mut().enumerate() {
            let base = channel * CONV_KERNEL;
            let mut sum = 0.0f32;
            for (step, row) in history.iter().enumerate() {
                sum += row[channel] * w.conv[base + step];
            }
            sum += qkv[channel] * w.conv[base + CONV_KERNEL - 1];
            *slot = silu(sum);
        }
        history.push(qkv.to_vec());
        history.remove(0);
        let mut q = conv_out[..KEY_DIM].to_vec();
        let mut k = conv_out[KEY_DIM..2 * KEY_DIM].to_vec();
        let v = &conv_out[2 * KEY_DIM..];
        l2_norm_heads(&mut q, EPSILON);
        l2_norm_heads(&mut k, EPSILON);
        let mut beta = [0.0f32; N_V_HEADS];
        let mut gate = [0.0f32; N_V_HEADS];
        for head in 0..N_V_HEADS {
            beta[head] = sigmoid(beta_raw[head]);
            gate[head] = softplus(alpha_raw[head] + w.dt[head]) * w.ssm_a[head];
        }
        let mut recurrent = vec![0.0f32; VALUE_DIM];
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        for head in 0..N_V_HEADS {
            let source = (head % N_K_HEADS) * HEAD_DIM;
            // As cabeças de Q/K se repetem para as cabeças de V (GQA).
            let qh = &q[source..source + HEAD_DIM];
            let kh = &k[source..source + HEAD_DIM];
            let vh = &v[head * HEAD_DIM..(head + 1) * HEAD_DIM];
            let start = head * matrix_size;
            let cell = &mut state[start..start + matrix_size];
            let decay = gate[head].exp();
            for value in cell.iter_mut() {
                *value *= decay;
            }
            let out_h = &mut recurrent[head * HEAD_DIM..(head + 1) * HEAD_DIM];
            for (j, (&vj, slot)) in vh.iter().zip(out_h.iter_mut()).enumerate() {
                let row = &mut cell[j * HEAD_DIM..(j + 1) * HEAD_DIM];
                let projection: f32 = row.iter().zip(kh).map(|(a, b)| a * b).sum();
                let delta = (vj - projection) * beta[head];
                for (value, &ki) in row.iter_mut().zip(kh) {
                    *value += delta * ki;
                }
                let read: f32 = row.iter().zip(qh).map(|(a, b)| a * b).sum();
                *slot = read * scale;
            }
        }
        for head in 0..N_V_HEADS {
            let start = head * HEAD_DIM;
            let slice = &mut recurrent[start..start + HEAD_DIM];
            let mean = slice.iter().map(|value| value * value).sum::<f32>() / HEAD_DIM as f32;
            let norm = (mean + EPSILON).sqrt().recip();
            for (dim, value) in slice.iter_mut().enumerate() {
                *value = *value * norm * w.norm[dim] * sigmoid(z[start + dim]);
            }
        }
        output = matvec(&w.output, N_EMBD, VALUE_DIM, &recurrent);
    }
    output
}
