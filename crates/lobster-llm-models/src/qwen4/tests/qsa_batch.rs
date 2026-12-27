//! Testes do caminho em lote da camada QSA contra o caminho por token.

use lobster_core_cpu::CpuBackend;

use super::qsa_ref::{N_EMBD, build_layer, pseudo_values, test_config, weights};
use crate::ModelError;
use crate::qwen4::Qwen4Cache;

// Compara dois vetores com tolerância relativa e absoluta.
fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: tamanho");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 2e-4 * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= tolerance,
            "{label}[{index}]: {a} vs {e} (diferença {})",
            (a - e).abs()
        );
    }
}

// Gera entradas pseudoaleatórias determinísticas por posição.
fn inputs(count: usize, seed: u64) -> Vec<Vec<f32>> {
    (0..count)
        .map(|t| pseudo_values(seed + t as u64, N_EMBD, 0.6))
        .collect()
}

// Roda o lote em pedaços de `chunk` tokens, avançando o cache entre eles.
fn run_batch(
    layer: &crate::qwen4::QsaLayer,
    backend: &CpuBackend,
    cache: &mut Qwen4Cache,
    inputs: &[Vec<f32>],
    chunk: usize,
    dense: bool,
) -> Vec<f32> {
    let mut outputs = Vec::new();
    for part in inputs.chunks(chunk) {
        let flat: Vec<f32> = part.iter().flatten().copied().collect();
        let out = if dense {
            layer
                .forward_dense_batch(backend, &flat, cache)
                .expect("lote denso")
        } else {
            layer
                .forward_batch(backend, &flat, cache)
                .expect("lote indexado")
        };
        outputs.extend_from_slice(&out);
        cache.advance_by(part.len()).expect("avançar lote");
    }
    outputs
}

#[test]
fn lote_qsa_indexado_equivale_ao_por_token_em_pedacos() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let data = inputs(10, 500);
    let mut sequential = Qwen4Cache::new(&config, 16).expect("cache");
    let mut expected = Vec::new();
    for input in &data {
        expected.extend(
            layer
                .forward_token(&backend, input, &mut sequential)
                .expect("forward por token"),
        );
        sequential.advance().expect("avançar");
    }
    let mut batched = Qwen4Cache::new(&config, 16).expect("cache");
    let actual = run_batch(&layer, &backend, &mut batched, &data, 3, false);
    assert_close(&actual, &expected, "qsa indexado em lote");
    assert_eq!(batched.len(), sequential.len());
}

#[test]
fn lote_qsa_denso_equivale_ao_por_token() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let data = inputs(7, 600);
    let mut sequential = Qwen4Cache::new(&config, 16).expect("cache");
    let mut expected = Vec::new();
    for input in &data {
        expected.extend(
            layer
                .forward_dense_token(&backend, input, &mut sequential)
                .expect("forward denso"),
        );
        sequential.advance().expect("avançar");
    }
    let mut batched = Qwen4Cache::new(&config, 16).expect("cache");
    let actual = run_batch(&layer, &backend, &mut batched, &data, 4, true);
    assert_close(&actual, &expected, "qsa denso em lote");
}

#[test]
fn lote_qsa_rejeita_forma_vazia_e_capacidade() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let mut cache = Qwen4Cache::new(&config, 2).expect("cache");
    assert!(matches!(
        layer.forward_batch(&backend, &[], &mut cache),
        Err(ModelError::InvalidConfig(_))
    ));
    let input = pseudo_values(700, N_EMBD, 0.5);
    let wrong = vec![0.0f32; N_EMBD + 1];
    assert!(matches!(
        layer.forward_batch(&backend, &wrong, &mut cache),
        Err(ModelError::InvalidConfig(_))
    ));
    let three = [input.clone(), input.clone(), input].concat();
    assert!(matches!(
        layer.forward_batch(&backend, &three, &mut cache),
        Err(ModelError::ContextLengthExceeded { capacity: 2 })
    ));
}
