//! Teste sintético da camada QSA carregada do GGUF e do cache.

mod common;

use common::qwen4::{N_EMBD, build_set, pseudo_values, synthetic, valid_meta};
use lobster_core_cpu::CpuBackend;
use lobster_llm_models::qwen4::{QsaLayer, Qwen4Cache, Qwen4Config};

#[test]
fn carrega_camada_qsa_sintetica_e_executa_forward() {
    let meta = valid_meta();
    let syn = synthetic();
    let (_file, set) = build_set(&meta, &syn);
    let config = Qwen4Config::from_gguf(&set).expect("config Qwen4");
    // Camadas 0 e 2 são lineares; a 1 é a atenção completa e a 4 é o bloco
    // MTP (também QSA).
    assert!(QsaLayer::load(&set, &config, 0).is_err());
    assert!(QsaLayer::load(&set, &config, 2).is_err());
    assert!(QsaLayer::load(&set, &config, config.n_layers).is_ok());
    let layer = QsaLayer::load(&set, &config, 1).expect("camada QSA sintética");
    assert_eq!(layer.layer(), 1);
    assert_eq!(layer.n_embd(), N_EMBD);

    let backend = CpuBackend::default();
    let mut cache = Qwen4Cache::new(&config, 4).expect("cache QSA");
    for position in 0..3 {
        let input = pseudo_values(700 + position as u64, N_EMBD, 0.5);
        let output = layer
            .forward_token(&backend, &input, &mut cache)
            .expect("forward QSA");
        assert_eq!(output.len(), N_EMBD);
        assert!(output.iter().all(|value| value.is_finite()));
        cache.advance().expect("avançar cache");
    }
    assert_eq!(cache.len(), 3);
    cache.reset();
    assert!(cache.is_empty());

    // Enche a capacidade e confirma os erros de entrada/cache.
    let input = pseudo_values(900, N_EMBD, 0.5);
    for _ in 0..4 {
        layer
            .forward_token(&backend, &input, &mut cache)
            .expect("forward");
        cache.advance().expect("avançar");
    }
    assert!(cache.advance().is_err());
    assert!(layer.forward_token(&backend, &input, &mut cache).is_err());
    cache.reset();
    assert!(
        layer
            .forward_token(&backend, &input[..3], &mut cache)
            .is_err()
    );
    assert!(Qwen4Cache::new(&config, 0).is_err());
}
