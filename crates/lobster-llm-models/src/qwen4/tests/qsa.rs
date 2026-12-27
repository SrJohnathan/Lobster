//! Testes da camada QSA e do cache contra a referência escalar.

use lobster_core_cpu::CpuBackend;

use super::qsa_ref::{
    N_EMBD, RefMode, build_layer, pseudo_values, reference_step, test_config, weights,
};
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

#[test]
fn camada_qsa_densa_bate_com_referencia_escalar() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let mut cache = Qwen4Cache::new(&config, 16).expect("cache");
    let inputs: Vec<Vec<f32>> = (0..6)
        .map(|t| pseudo_values(100 + t as u64, N_EMBD, 0.6))
        .collect();
    for position in 0..inputs.len() {
        let actual = layer
            .forward_dense_token(&backend, &inputs[position], &mut cache)
            .expect("forward denso");
        let expected = reference_step(&config, &w, &inputs[..=position], RefMode::Dense);
        assert_close(&actual, &expected, "denso");
        cache.advance().expect("avançar cache");
    }
    assert_eq!(cache.len(), inputs.len());
}

#[test]
fn camada_qsa_indexada_bate_com_referencia_e_persiste_no_cache() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let mut cache = Qwen4Cache::new(&config, 16).expect("cache");
    // kpool=2 e top_k=2: a partir da posição 3 há mais blocos do que o topo,
    // então a seleção descarta blocos e a cauda exercita o resto.
    let inputs: Vec<Vec<f32>> = (0..10)
        .map(|t| pseudo_values(200 + t as u64, N_EMBD, 0.6))
        .collect();
    for position in 0..inputs.len() {
        let actual = layer
            .forward_token(&backend, &inputs[position], &mut cache)
            .expect("forward indexado");
        let expected = reference_step(&config, &w, &inputs[..=position], RefMode::Indexer);
        assert_close(&actual, &expected, "indexado");
        cache.advance().expect("avançar cache");
    }
}

#[test]
fn empate_no_indexador_escolhe_blocos_de_menor_indice() {
    let config = test_config();
    let mut w = weights();
    // Consulta nula: todos os placares são zero e o desempate é pelo índice.
    w.idx_q.fill(0.0);
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let mut cache = Qwen4Cache::new(&config, 16).expect("cache");
    let inputs: Vec<Vec<f32>> = (0..4)
        .map(|t| pseudo_values(300 + t as u64, N_EMBD, 0.6))
        .collect();
    for position in 0..inputs.len() {
        let actual = layer
            .forward_token(&backend, &inputs[position], &mut cache)
            .expect("forward");
        let blocks = (position + 1) / config.compress_ratio;
        let mut cells = Vec::new();
        if blocks > 0 {
            cells.extend(0..config.compress_ratio);
        }
        cells.extend(blocks * config.compress_ratio..=position);
        cells.sort_unstable();
        cells.dedup();
        let expected = reference_step(&config, &w, &inputs[..=position], RefMode::Cells(cells));
        assert_close(&actual, &expected, "empate");
        cache.advance().expect("avançar cache");
    }
}

#[test]
fn qsa_rejeita_entrada_cache_e_capacidade_invalidos() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let input = pseudo_values(400, N_EMBD, 0.5);
    let mut cache = Qwen4Cache::new(&config, 2).expect("cache");
    assert!(matches!(
        layer.forward_token(&backend, &input[..3], &mut cache),
        Err(ModelError::InvalidConfig(_))
    ));
    assert!(matches!(
        Qwen4Cache::new(&config, 0),
        Err(ModelError::InvalidConfig(_))
    ));
    // Cache sem camadas QSA (todas lineares) é incompatível.
    let mut linear_only = config.clone();
    linear_only.recurrent = vec![true];
    let mut wrong = Qwen4Cache::new(&linear_only, 4).expect("cache linear");
    assert!(matches!(
        layer.forward_token(&backend, &input, &mut wrong),
        Err(ModelError::InvalidConfig(_))
    ));
    layer
        .forward_token(&backend, &input, &mut cache)
        .expect("primeiro token");
    cache.advance().expect("avançar");
    layer
        .forward_token(&backend, &input, &mut cache)
        .expect("segundo token");
    cache.advance().expect("avançar");
    assert!(matches!(
        cache.advance(),
        Err(ModelError::ContextLengthExceeded { capacity: 2 })
    ));
    assert!(matches!(
        layer.forward_token(&backend, &input, &mut cache),
        Err(ModelError::ContextLengthExceeded { capacity: 2 })
    ));
    cache.reset();
    assert!(cache.is_empty());
    assert_eq!(cache.capacity(), 2);
    layer
        .forward_token(&backend, &input, &mut cache)
        .expect("após reset");
}
