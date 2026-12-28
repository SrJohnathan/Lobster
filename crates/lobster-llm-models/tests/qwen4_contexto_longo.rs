//! Validação opt-in do contexto de 1M tokens do Qwen4 real.
//!
//! Requer `LOBSTER_QWEN4_SHARD1`; execute com
//! `LOBSTER_QWEN4_SHARD1=<shard1> cargo test --release -p lobster-llm-models --test qwen4_contexto_longo -- --ignored --nocapture`.
//!
//! O teste calcula o orçamento de memória do cache híbrido a partir da
//! configuração real e aloca o cache de 1M posições com KV/indexador em F16
//! (`LOBSTER_QWEN4_KV_F16=1`, ~23 GiB). O caminho F32 exigiria ~46 GiB só de
//! cache e não é alocado aqui.

use std::path::PathBuf;
use std::time::Instant;

use lobster_llm_gguf::GgufSet;
use lobster_llm_models::qwen4::{Qwen4Cache, Qwen4Config};

fn shard1_path() -> PathBuf {
    std::env::var_os("LOBSTER_QWEN4_SHARD1")
        .map(PathBuf::from)
        .expect("defina LOBSTER_QWEN4_SHARD1 com o primeiro shard")
}

// Bytes de cache por token (assintótico, bloco agrupado cheio) para um tipo
// de armazenamento com `element_bytes` bytes por valor.
fn bytes_por_token(config: &Qwen4Config, element_bytes: usize) -> usize {
    // Só o tronco tem cache; a camada MTP fica fora de `recurrent` mas não
    // aloca cache híbrido.
    let qsa_layers = config
        .recurrent
        .iter()
        .take(config.n_layers)
        .filter(|recurrent| !**recurrent)
        .count();
    let kv = 2 * config.n_kv_heads * config.head_dim * element_bytes;
    let raw = config.indexer_key_length * element_bytes;
    let pooled = (config.indexer_key_length / config.compress_ratio) * element_bytes;
    qsa_layers * (kv + raw + pooled)
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1)"]
fn valida_contexto_de_um_milhao() {
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let config = Qwen4Config::from_gguf(&set).expect("config");
    let context = 1_048_576usize;
    println!(
        "context_length={} qsa_layers={} compress_ratio={} indexer_dim={} n_kv_heads={} head_dim={}",
        config.context_length,
        config
            .recurrent
            .iter()
            .take(config.n_layers)
            .filter(|r| !**r)
            .count(),
        config.compress_ratio,
        config.indexer_key_length,
        config.n_kv_heads,
        config.head_dim,
    );
    assert!(
        config.context_length >= context,
        "o modelo declara contexto menor que 1M"
    );

    for (label, bytes) in [("f32", 4usize), ("f16", 2usize)] {
        let per_token = bytes_por_token(&config, bytes);
        let total = per_token * context;
        let gib = total as f64 / (1u64 << 30) as f64;
        let per_token_kib = per_token as f64 / 1024.0;
        println!("cache {label}: {per_token_kib:.2} KiB/token, 1M = {gib:.1} GiB");
    }

    // Aloca o cache de 1M em F16 e confere capacidade e comprimento inicial.
    // SAFETY: o teste roda em processo próprio e ignorado; a variável só
    // seleciona o armazenamento F16 lido na construção do cache.
    unsafe {
        std::env::set_var("LOBSTER_QWEN4_KV_F16", "1");
    }
    let start = Instant::now();
    let cache = Qwen4Cache::new(&config, context).expect("alocar cache F16 de 1M");
    let elapsed = start.elapsed().as_secs_f64();
    assert_eq!(cache.capacity(), context);
    assert_eq!(cache.len(), 0);
    println!("alocação F16 de 1M: {elapsed:.2} s");
    drop(cache);
}
