//! Teste do forward do esqueleto Qwen4 contra uma referência escalar independente.

mod common;

use common::qwen4::{
    EPSILON, HC, HC_DIM, LOW_RANK, MixData, N_EMBD, N_VOCAB, Synthetic, build_set, matvec,
    synthetic, valid_meta,
};
use lobster_core_cpu::CpuBackend;
use lobster_llm_models::ModelError;
use lobster_llm_models::qwen4::Qwen4Model;

// RMSNorm agrupada de referência: normaliza cada fluxo e aplica a gama.
fn rms_grouped(input: &[f32], weight: &[f32], n_embd: usize, epsilon: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len()];
    for (stream, chunk) in input.chunks_exact(n_embd).enumerate() {
        let mean = chunk.iter().map(|v| v * v).sum::<f32>() / n_embd as f32;
        let scale = (mean + epsilon).sqrt().recip();
        for (index, &value) in chunk.iter().enumerate() {
            let slot = stream * n_embd + index;
            out[slot] = value * scale * weight[slot];
        }
    }
    out
}

// Mix de referência: down tem `down_rows` linhas (low_rank + hc, ou só low_rank).
fn mix_reference(data: &MixData, residual: &[f32], down_rows: usize) -> (Vec<f32>, Vec<f32>) {
    let xn = rms_grouped(residual, &data.norm, N_EMBD, EPSILON);
    let inv_hc = 1.0 / HC as f32;
    let raw = matvec(&data.down, down_rows, HC_DIM, &xn);
    let silu = |v: f32| v / (1.0 + (-v).exp());
    let lo: Vec<f32> = raw[..LOW_RANK]
        .iter()
        .map(|&value| silu(value * inv_hc))
        .collect();
    let inject: Vec<f32> = if down_rows > LOW_RANK {
        raw[LOW_RANK..LOW_RANK + HC]
            .iter()
            .map(|&value| value * inv_hc)
            .collect()
    } else {
        Vec::new()
    };
    let gate = matvec(&data.up, HC_DIM, LOW_RANK, &lo);
    let mut mixed = vec![0.0f32; N_EMBD];
    for (feature, slot) in mixed.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for stream in 0..HC {
            let index = stream * N_EMBD + feature;
            let sigmoid = 1.0 / (1.0 + (-gate[index]).exp());
            sum += xn[index] * sigmoid;
        }
        *slot = sum * inv_hc;
    }
    (mixed, inject)
}

// Combine de referência: residual[s] += block * 2 * sigmoid(inject[s]).
fn combine_reference(residual: &mut [f32], block: &[f32], inject: &[f32]) {
    for (stream, &value) in inject.iter().enumerate() {
        let weight = 2.0 / (1.0 + (-value).exp());
        let base = stream * N_EMBD;
        for (slot, &out) in residual[base..base + N_EMBD].iter_mut().zip(block) {
            *slot += out * weight;
        }
    }
}

// Forward completo do esqueleto: embedding → camadas HC com bloco identidade → cabeça.
fn reference_forward(syn: &Synthetic, token: usize) -> Vec<f32> {
    let embedding = &syn.embedding[token * N_EMBD..(token + 1) * N_EMBD];
    let mut residual = Vec::with_capacity(HC_DIM);
    for _ in 0..HC {
        residual.extend_from_slice(embedding);
    }
    for layer in &syn.layers {
        let (mixed, inject) = mix_reference(&layer.attn, &residual, LOW_RANK + HC);
        combine_reference(&mut residual, &mixed, &inject);
        let (mixed, inject) = mix_reference(&layer.ffn, &residual, LOW_RANK + HC);
        combine_reference(&mut residual, &mixed, &inject);
    }
    mix_reference(&syn.head, &residual, LOW_RANK).0
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let limit = tolerance * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= limit,
            "{label}: saída {index} obtida {a}, esperada {e} (tolerância {limit})"
        );
    }
}

#[test]
fn esqueleto_hc_bate_com_referencia_escalar() {
    let syn = synthetic();
    let meta = valid_meta();
    let (_file, set) = build_set(&meta, &syn);
    let model = Qwen4Model::from_gguf(&set).expect("modelo qwen4 sintético");
    assert_eq!(model.config().n_layers, common::qwen4::N_LAYERS);
    let backend = CpuBackend::default();
    for token in [0u32, 5, N_VOCAB as u32 - 1] {
        let hidden = model
            .forward_hidden(&backend, token)
            .expect("forward do esqueleto");
        let expected_hidden = reference_forward(&syn, token as usize);
        // F32 dos dois lados; a ordem das somas difere só nos mat_vec do backend.
        assert_close(&hidden, &expected_hidden, 2e-4, "estado oculto");
        let logits = model.logits(&backend, &hidden).expect("logits");
        let expected_logits = matvec(&syn.output, N_VOCAB, N_EMBD, &expected_hidden);
        assert_close(&logits, &expected_logits, 2e-4, "logits");
    }
}

#[test]
fn esqueleto_rejeita_token_fora_do_vocabulario_e_estado_errado() {
    let syn = synthetic();
    let meta = valid_meta();
    let (_file, set) = build_set(&meta, &syn);
    let model = Qwen4Model::from_gguf(&set).expect("modelo qwen4 sintético");
    let backend = CpuBackend::default();
    assert!(matches!(
        model.forward_hidden(&backend, N_VOCAB as u32),
        Err(ModelError::TokenOutOfRange { .. })
    ));
    assert!(matches!(
        model.logits(&backend, &[0.0; N_EMBD - 1]),
        Err(ModelError::InvalidConfig(_))
    ));
}
