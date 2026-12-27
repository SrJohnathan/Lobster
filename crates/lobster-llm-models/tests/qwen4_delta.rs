//! Teste sintético da camada delta net carregada do GGUF e do cache.

mod common;

use common::qwen4::{N_EMBD, build_set, pseudo_values, synthetic, valid_meta};
use lobster_core_cpu::CpuBackend;
use lobster_llm_models::qwen4::{DeltaNetLayer, Qwen4Cache, Qwen4Config};

// Compara dois vetores com tolerância relativa e absoluta.
fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: tamanho");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let limit = 2e-4 * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= limit,
            "{label}[{index}]: {a} vs {e} (diferença {})",
            (a - e).abs()
        );
    }
}

#[test]
fn carrega_camada_delta_net_sintetica_e_executa_forward() {
    let meta = valid_meta();
    let syn = synthetic();
    let (_file, set) = build_set(&meta, &syn);
    let config = Qwen4Config::from_gguf(&set).expect("config Qwen4");
    // A camada 1 é a atenção completa; a 4 é o bloco MTP (fora do tronco).
    assert!(DeltaNetLayer::load(&set, &config, 1).is_err());
    assert!(DeltaNetLayer::load(&set, &config, config.n_layers).is_err());
    let layer = DeltaNetLayer::load(&set, &config, 0).expect("camada delta net sintética");
    assert_eq!(layer.layer(), 0);
    assert_eq!(layer.n_embd(), N_EMBD);

    let backend = CpuBackend::default();
    let inputs: Vec<Vec<f32>> = (0..4)
        .map(|position| pseudo_values(700 + position as u64, N_EMBD, 0.5))
        .collect();
    let mut incremental = Qwen4Cache::new(&config, 8).expect("cache delta net");
    let mut expected = Vec::new();
    for input in &inputs {
        let output = layer
            .forward_token(&backend, input, &mut incremental)
            .expect("forward delta net");
        assert_eq!(output.len(), N_EMBD);
        assert!(output.iter().all(|value| value.is_finite()));
        expected.extend(output);
        incremental.advance().expect("avançar cache");
    }
    assert_eq!(incremental.len(), inputs.len());

    let flat: Vec<f32> = inputs.iter().flatten().copied().collect();
    let mut batch_cache = Qwen4Cache::new(&config, 8).expect("cache em lote");
    let batch = layer
        .forward_batch(&backend, &flat, &mut batch_cache)
        .expect("lote delta net");
    assert_close(&batch, &expected, "lote vs incremental");
    batch_cache.advance_by(inputs.len()).expect("avançar lote");
    assert_eq!(batch_cache.len(), inputs.len());

    // Reescreve o cache a partir do zero e confirma que o estado foi limpo.
    batch_cache.reset();
    assert!(batch_cache.is_empty());
    let first = layer
        .forward_token(&backend, &inputs[0], &mut batch_cache)
        .expect("forward após reset");
    assert_close(&first, &expected[..N_EMBD], "após reset");

    // Capacidade: enche as 8 posições e confirma os erros de avanço.
    batch_cache.advance().expect("avançar 1");
    batch_cache.advance_by(7).expect("avançar 7");
    assert!(matches!(
        batch_cache.advance_by(1),
        Err(lobster_llm_models::ModelError::ContextLengthExceeded { capacity: 8 })
    ));
    assert!(batch_cache.advance_by(usize::MAX).is_err());
    assert_eq!(batch_cache.len(), 8);
}
