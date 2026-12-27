//! Testes do forward completo do Qwen4 sintético (Fase B5).
//!
//! O GGUF sintético tem 4 camadas (PLE na 0, QSA na 1, delta net nas demais),
//! hyper-connections, MoE em todas e o bloco MTP fora do tronco. Os testes
//! verificam a carga do tronco inteiro, a coerência entre lote e token a
//! token, o avanço do cache, o reset e os erros de fronteira. A paridade
//! numérica com o llama.cpp fica para a B6.

mod common;

use common::qwen4::{N_EMBD, N_LAYERS, N_VOCAB, build_set, synthetic, valid_meta};
use lobster_core_cpu::CpuBackend;
use lobster_llm_models::ModelError;
use lobster_llm_models::qwen4::{Qwen4Cache, Qwen4Config, Qwen4Model, Qwen4Workspace};

// Abre o modelo sintético e um cache de `capacity` posições.
fn setup(capacity: usize) -> (tempfile::NamedTempFile, Qwen4Model, Qwen4Cache) {
    let syn = synthetic();
    let meta = valid_meta();
    let (file, set) = build_set(&meta, &syn);
    let config = Qwen4Config::from_gguf(&set).expect("config sintética");
    let model = Qwen4Model::from_gguf(&set).expect("modelo qwen4 sintético");
    let cache = Qwen4Cache::new(&config, capacity).expect("cache sintético");
    (file, model, cache)
}

#[test]
fn forward_completo_do_tronco_e_finito_e_deterministico() {
    let (_file, model, mut cache) = setup(8);
    let backend = CpuBackend::default();
    assert_eq!(model.config().n_layers, N_LAYERS);
    let hidden = model
        .forward_token(&backend, 3, &mut cache)
        .expect("forward completo");
    assert_eq!(hidden.len(), N_EMBD);
    assert!(
        hidden.iter().all(|value| value.is_finite()),
        "estado oculto deve ser finito"
    );
    // Mesmo token com cache vazio e mesmo estado produzem o mesmo oculto.
    cache.reset();
    let again = model
        .forward_token(&backend, 3, &mut cache)
        .expect("segundo forward");
    assert_eq!(hidden, again);
    // O cache não avança sozinho no forward por token.
    assert_eq!(cache.len(), 0);
}

#[test]
fn lote_equivale_a_token_a_token_e_avanca_o_cache() {
    let (_file, model, mut batch_cache) = setup(8);
    let (_file2, same_model, mut single_cache) = setup(8);
    let backend = CpuBackend::default();
    let tokens = [2u32, 7, 1, 15];

    let batch = model
        .forward_tokens(&backend, &tokens, &mut batch_cache)
        .expect("lote");
    assert_eq!(batch.len(), tokens.len() * N_EMBD);
    assert_eq!(batch_cache.len(), tokens.len());

    let mut stepwise = Vec::new();
    for &token in &tokens {
        let hidden = same_model
            .forward_token(&backend, token, &mut single_cache)
            .expect("token a token");
        stepwise.extend_from_slice(&hidden);
        single_cache.advance().expect("avançar cache");
    }
    assert_eq!(batch, stepwise);
    assert_eq!(single_cache.len(), batch_cache.len());
}

#[test]
fn reset_descarta_o_estado_recorrente_e_o_historico_ple() {
    let (_file, model, mut cache) = setup(8);
    let backend = CpuBackend::default();
    let first = model
        .forward_token(&backend, 4, &mut cache)
        .expect("token inicial");
    cache.advance().expect("avançar");
    let _ = model
        .forward_token(&backend, 9, &mut cache)
        .expect("segundo token");
    cache.reset();
    assert_eq!(cache.len(), 0);
    let after_reset = model
        .forward_token(&backend, 4, &mut cache)
        .expect("token após reset");
    assert_eq!(first, after_reset);
}

#[test]
fn rejeita_token_fora_do_vocabulario_lote_vazio_e_capacidade() {
    let (_file, model, mut cache) = setup(2);
    let backend = CpuBackend::default();
    assert!(matches!(
        model.forward_token(&backend, N_VOCAB as u32, &mut cache),
        Err(ModelError::TokenOutOfRange { .. })
    ));
    assert!(matches!(
        model.forward_tokens(&backend, &[], &mut cache),
        Err(ModelError::InvalidConfig(_))
    ));
    // Lote maior que a capacidade falha antes de consumir o cache.
    assert!(matches!(
        model.forward_tokens(&backend, &[0, 1, 2], &mut cache),
        Err(ModelError::ContextLengthExceeded { capacity: 2 })
    ));
    assert_eq!(cache.len(), 0);
    // Estado oculto com dimensão errada é recusado nos logits.
    assert!(matches!(
        model.logits(&backend, &[0.0; N_EMBD - 1]),
        Err(ModelError::InvalidConfig(_))
    ));
}

#[test]
fn workspace_do_modelo_reaproveita_buffers_entre_tokens() {
    let (_file, model, mut cache) = setup(4);
    let backend = CpuBackend::default();
    let mut workspace: Qwen4Workspace = model.workspace().expect("workspace do modelo");
    let mut expected = Vec::new();
    for token in [0u32, 5] {
        model
            .forward_token_with(&backend, token, &mut cache, &mut workspace)
            .expect("forward com workspace");
        expected.extend_from_slice(workspace.hidden());
        cache.advance().expect("avançar cache");
    }
    cache.reset();
    let tokens = [0u32, 5];
    let plain = model
        .forward_tokens(&backend, &tokens, &mut cache)
        .expect("forward sem workspace explícito");
    assert_eq!(plain, expected);
}
