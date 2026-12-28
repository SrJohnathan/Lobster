//! Utilitários e referência escalar independente dos testes MoE.

use std::sync::Arc;

use lobster_core_quant::q8_0;
use lobster_core_tensor::{DType, SharedBytes};

use crate::moe::{ExpertStack, finalize_weights};

// Valores pseudoaleatórios determinísticos no intervalo `[-scale, scale]`.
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

// Quantiza uma matriz Q8_0 e devolve bytes dos blocos e valores decodificados.
pub(super) fn q8_matrix(seed: u64, rows: usize, cols: usize, scale: f32) -> (Vec<u8>, Vec<f32>) {
    let values = pseudo_values(seed, rows * cols, scale);
    let mut bytes = vec![0u8; rows * cols / q8_0::BLOCK_VALUES * q8_0::BLOCK_BYTES];
    q8_0::quantize_row(&values, &mut bytes).expect("quantizar Q8_0");
    let mut deq = vec![0.0f32; values.len()];
    q8_0::dequantize_row(&bytes, &mut deq).expect("dequantizar Q8_0");
    (bytes, deq)
}

// Monta uma pilha de especialistas a partir dos bytes de cada especialista.
pub(super) fn stack_from(expert_bytes: &[Vec<u8>], rows: usize, cols: usize) -> ExpertStack {
    stack_from_dtype(DType::Q8_0, expert_bytes, rows, cols)
}

// Monta uma pilha de especialistas do tipo quantizado indicado.
pub(super) fn stack_from_dtype(
    dtype: DType,
    expert_bytes: &[Vec<u8>],
    rows: usize,
    cols: usize,
) -> ExpertStack {
    let mut data = Vec::new();
    for bytes in expert_bytes {
        data.extend_from_slice(bytes);
    }
    let len = data.len();
    let source: SharedBytes = Arc::new(data);
    ExpertStack::from_shared(dtype, [rows, cols], expert_bytes.len(), source, 0, len)
        .expect("montar pilha de especialistas")
}

// Produto matriz-vetor escalar com matriz row-major `[rows, cols]`.
pub(super) fn matvec(weight: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|row| (0..cols).map(|col| weight[row * cols + col] * x[col]).sum())
        .collect()
}

// SiLU escalar usado pela referência.
pub(super) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

// Sigmoide escalar da referência (independente da implementação do módulo).
pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// Roteamento de referência: softmax, top-k (empate pelo menor índice) e
// renormalização com a soma clampada.
pub(super) fn route_reference(
    router: &[f32],
    n_expert: usize,
    n_embd: usize,
    input: &[f32],
    k: usize,
    scale: f32,
) -> Vec<(usize, f32)> {
    let logits = matvec(router, n_expert, n_embd, input);
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&v| (v - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for prob in &mut probs {
        *prob /= sum;
    }
    let mut order: Vec<usize> = (0..n_expert).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    let mut selected: Vec<(usize, f32)> = order
        .into_iter()
        .take(k)
        .map(|index| (index, probs[index]))
        .collect();
    finalize_weights(&mut selected, scale);
    selected
}

// Pesos do especialista compartilhado na referência: gate_inp, gate, up, down.
pub(super) type SharedWeights<'a> = (&'a [f32], &'a [f32], &'a [f32], &'a [f32]);

// Referência escalar completa: roteados + compartilhado.
pub(super) struct ReferenceData<'a> {
    pub(super) router: &'a [f32],
    pub(super) gate: Vec<&'a [f32]>,
    pub(super) up: Vec<&'a [f32]>,
    pub(super) down: Vec<&'a [f32]>,
    pub(super) shared: Option<SharedWeights<'a>>,
}

pub(super) fn reference_forward(
    data: &ReferenceData<'_>,
    n_embd: usize,
    n_ff: usize,
    k: usize,
    scale: f32,
    input: &[f32],
) -> Vec<f32> {
    let n_expert = data.gate.len();
    let mut output = vec![0.0f32; n_embd];
    for (expert, weight) in route_reference(data.router, n_expert, n_embd, input, k, scale) {
        let gate = matvec(data.gate[expert], n_ff, n_embd, input);
        let up = matvec(data.up[expert], n_ff, n_embd, input);
        let act: Vec<f32> = gate
            .iter()
            .map(|&g| silu(g))
            .zip(&up)
            .map(|(g, u)| g * u)
            .collect();
        let down = matvec(data.down[expert], n_embd, n_ff, &act);
        for (slot, value) in output.iter_mut().zip(down) {
            *slot += weight * value;
        }
    }
    if let Some((gate_inp, gate, up, down)) = data.shared {
        let dot: f32 = input.iter().zip(gate_inp).map(|(a, b)| a * b).sum();
        let scale = sigmoid(dot);
        let gate_h = matvec(gate, n_ff, n_embd, input);
        let up_h = matvec(up, n_ff, n_embd, input);
        let act: Vec<f32> = gate_h
            .iter()
            .map(|&g| silu(g))
            .zip(&up_h)
            .map(|(g, u)| g * u)
            .collect();
        for (slot, value) in output.iter_mut().zip(matvec(down, n_embd, n_ff, &act)) {
            *slot += scale * value;
        }
    }
    output
}

pub(super) fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let limit = tolerance * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= limit,
            "{label}: saída {index} obtida {a}, esperada {e} (tolerância {limit})"
        );
    }
}
