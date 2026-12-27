//! Teste sintético da camada PLE carregada do GGUF e do cache.

mod common;

use common::qwen4::{HC, N_EMBD, build_set, pseudo_values, synthetic, valid_meta};
use lobster_core_cpu::CpuBackend;
use lobster_llm_models::ModelError;
use lobster_llm_models::qwen4::{PleLayer, Qwen4Cache, Qwen4Config};

// Compara dois vetores com tolerância relativa e absoluta.
fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: tamanho");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let limit = 1e-5 * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= limit,
            "{label}[{index}]: {a} vs {e} (diferença {})",
            (a - e).abs()
        );
    }
}

#[test]
fn carrega_camada_ple_sintetica_e_executa_forward() {
    let meta = valid_meta();
    let syn = synthetic();
    let (_file, set) = build_set(&meta, &syn);
    let config = Qwen4Config::from_gguf(&set).expect("config Qwen4");
    assert!(config.is_ple(0));
    // A camada 1 é QSA e não hospeda o PLE.
    assert!(matches!(
        PleLayer::load(&set, &config, 1),
        Err(ModelError::InvalidConfig(_))
    ));
    let layer = PleLayer::load(&set, &config, 0).expect("camada PLE sintética");
    assert_eq!(layer.layer(), 0);

    let backend = CpuBackend::default();
    let ids: Vec<u32> = vec![3, 4, 1, 7];
    let hidden: Vec<Vec<f32>> = (0..ids.len())
        .map(|step| pseudo_values(900 + step as u64, HC * N_EMBD, 0.4))
        .collect();
    let mut incremental = Qwen4Cache::new(&config, 8).expect("cache PLE");
    let mut expected = Vec::new();
    for (index, input) in hidden.iter().enumerate() {
        let output = layer
            .forward_token(&backend, input, ids[index], &mut incremental)
            .expect("forward PLE");
        assert_eq!(output.len(), HC * N_EMBD);
        assert!(output.iter().all(|value| value.is_finite()));
        expected.extend(output);
        incremental.advance().expect("avançar cache");
    }
    assert_eq!(incremental.len(), ids.len());

    let flat: Vec<f32> = hidden.iter().flatten().copied().collect();
    let mut batch_cache = Qwen4Cache::new(&config, 8).expect("cache em lote");
    let batch = layer
        .forward_batch(&backend, &flat, &ids, &mut batch_cache)
        .expect("lote PLE");
    assert_close(&batch, &expected, "lote vs incremental");
    batch_cache.advance_by(ids.len()).expect("avançar lote");
    assert_eq!(batch_cache.len(), ids.len());

    // Reset descarta histórico e janela de tokens.
    batch_cache.reset();
    assert!(batch_cache.is_empty());
    let reused = layer
        .forward_token(&backend, &hidden[0], ids[0], &mut batch_cache)
        .expect("forward após reset");
    assert_close(&reused, &expected[..HC * N_EMBD], "após reset");

    // Capacidade: enche as 8 posições e confirma os erros de avanço.
    batch_cache.advance().expect("avançar 1");
    batch_cache.advance_by(7).expect("avançar 7");
    assert!(matches!(
        batch_cache.advance_by(1),
        Err(ModelError::ContextLengthExceeded { capacity: 8 })
    ));
    assert!(matches!(
        layer.forward_token(&backend, &hidden[0], ids[0], &mut batch_cache),
        Err(ModelError::ContextLengthExceeded { capacity: 8 })
    ));
}
