//! Testes da API pública do KV cache.

use lobster_llm_models::{KvCache, LlamaConfig, ModelError};

/// Configuração mínima para exercitar o cache.
fn config() -> LlamaConfig {
    LlamaConfig {
        architecture: lobster_llm_models::Architecture::Llama,
        n_vocab: 4,
        n_embd: 8,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 4,
        n_ffn: 8,
        context_length: 4,
        rms_epsilon: 1e-5,
        rope_theta: 10_000.0,
        rope_dim: 4,
    }
}

#[test]
fn capacidade_zero_e_rejeitada() {
    let err = KvCache::new(&config(), 0).expect_err("capacidade zero");
    assert!(matches!(err, ModelError::InvalidConfig(_)));
}

#[test]
fn estado_inicial_e_reset() {
    let mut cache = KvCache::new(&config(), 4).expect("criar cache");
    assert!(cache.is_empty());
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.capacity(), 4);
    cache.reset();
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.capacity(), 4);
}

#[test]
fn matches_compara_dimensoes() {
    let cache = KvCache::new(&config(), 3).expect("criar cache");
    assert!(cache.matches(&config()));

    let mut other = config();
    other.n_layers += 1;
    assert!(!cache.matches(&other));

    let mut other = config();
    other.n_kv_heads = 2;
    assert!(!cache.matches(&other));

    let mut other = config();
    other.head_dim = 2;
    assert!(!cache.matches(&other));
}
