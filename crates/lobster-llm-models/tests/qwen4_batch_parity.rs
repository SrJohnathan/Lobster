//! Diagnóstico opt-in da paridade numérica lote × token no Qwen4 real.
//!
//! Requer `LOBSTER_QWEN4_SHARD1`; execute com
//! `LOBSTER_QWEN4_SHARD1=<shard1> cargo test -p lobster-llm-models --release --test qwen4_batch_parity -- --ignored --nocapture`.

use std::path::PathBuf;

use lobster_core_cpu::CpuBackend;
use lobster_llm_gguf::GgufSet;
use lobster_llm_models::qwen4::{
    DeltaNetLayer, PleLayer, QsaLayer, Qwen4Cache, Qwen4Config, Qwen4Model,
};

fn shard1_path() -> PathBuf {
    std::env::var_os("LOBSTER_QWEN4_SHARD1")
        .map(PathBuf::from)
        .expect("defina LOBSTER_QWEN4_SHARD1 com o primeiro shard")
}

fn pseudo(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (unit * 2.0 - 1.0) * 0.5
        })
        .collect()
}

// Compara dois vetores: bits diferentes e diferença máxima absoluta/relativa.
fn report(label: &str, batch: &[f32], single: &[f32]) {
    assert_eq!(batch.len(), single.len(), "{label}: tamanho");
    let mut bits = 0usize;
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (a, b) in batch.iter().zip(single) {
        if a.to_bits() != b.to_bits() {
            bits += 1;
        }
        let diff = (a - b).abs();
        max_abs = max_abs.max(diff);
        max_rel = max_rel.max(diff / b.abs().max(1e-6));
    }
    println!(
        "{label}: bits_diferentes={bits}/{} max_abs={max_abs:.3e} max_rel={max_rel:.3e}",
        batch.len()
    );
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1)"]
fn diagnostica_paridade_lote_token() {
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let config = Qwen4Config::from_gguf(&set).expect("config");
    let model = Qwen4Model::from_gguf(&set).expect("modelo");
    let backend = CpuBackend::with_threads(4).expect("backend");
    let tokens = [3u32, 17, 42, 99, 150, 7];
    let n_embd = config.n_embd;

    // 1. Tronco completo: lote de 6 tokens vs seis passos de um token.
    let mut batch_cache = Qwen4Cache::new(&config, 16).expect("cache lote");
    let batch = model
        .forward_tokens(&backend, &tokens, &mut batch_cache)
        .expect("lote");
    let mut single_cache = Qwen4Cache::new(&config, 16).expect("cache token");
    let mut single = Vec::new();
    for &token in &tokens {
        single.extend_from_slice(
            &model
                .forward_token(&backend, token, &mut single_cache)
                .expect("token"),
        );
        single_cache.advance().expect("avançar");
    }
    for (index, _) in tokens.iter().enumerate() {
        let start = index * n_embd;
        report(
            &format!("tronco token {index}"),
            &batch[start..start + n_embd],
            &single[start..start + n_embd],
        );
    }

    // 2. Delta net real (camada 0) com 3 tokens.
    let delta = DeltaNetLayer::load(&set, &config, 0).expect("delta 0");
    let inputs = pseudo(0xD1, 3 * n_embd);
    let mut batch_cache = Qwen4Cache::new(&config, 8).expect("cache");
    let batch = delta
        .forward_batch(&backend, &inputs, &mut batch_cache)
        .expect("delta lote");
    let mut single_cache = Qwen4Cache::new(&config, 8).expect("cache");
    let mut single = Vec::new();
    for index in 0..3 {
        let row = &inputs[index * n_embd..(index + 1) * n_embd];
        single.extend_from_slice(
            &delta
                .forward_token(&backend, row, &mut single_cache)
                .expect("delta token"),
        );
        single_cache.advance().expect("avançar");
    }
    report("delta net lote x token", &batch, &single);

    // 3. QSA real (camada 3) com 6 tokens.
    let qsa = QsaLayer::load(&set, &config, 3).expect("qsa 3");
    let inputs = pseudo(0xD2, 6 * n_embd);
    let mut batch_cache = Qwen4Cache::new(&config, 16).expect("cache");
    let batch = qsa
        .forward_batch(&backend, &inputs, &mut batch_cache)
        .expect("qsa lote");
    let mut single_cache = Qwen4Cache::new(&config, 16).expect("cache");
    let mut single = Vec::new();
    for index in 0..6 {
        let row = &inputs[index * n_embd..(index + 1) * n_embd];
        single.extend_from_slice(
            &qsa.forward_token(&backend, row, &mut single_cache)
                .expect("qsa token"),
        );
        single_cache.advance().expect("avançar");
    }
    report("qsa lote x token", &batch, &single);

    // 4. PLE real (camada 1) com 4 tokens.
    let ple = PleLayer::load(&set, &config, 1).expect("ple 1");
    let stride = config.hc_count * n_embd;
    let hidden = pseudo(0xD3, 4 * stride);
    let tokens = [5u32, 9, 11, 13];
    let mut batch_cache = Qwen4Cache::new(&config, 8).expect("cache");
    let batch = ple
        .forward_batch(&backend, &hidden, &tokens, &mut batch_cache)
        .expect("ple lote");
    let mut single_cache = Qwen4Cache::new(&config, 8).expect("cache");
    let mut single = Vec::new();
    for index in 0..4 {
        let row = &hidden[index * stride..(index + 1) * stride];
        single.extend_from_slice(
            &ple.forward_token(&backend, row, tokens[index], &mut single_cache)
                .expect("ple token"),
        );
        single_cache.advance().expect("avançar");
    }
    report("ple lote x token", &batch, &single);

    // 5. Logits: lote vs token.
    let hidden = pseudo(0xD4, 2 * n_embd);
    let batch = model
        .logits_batch(&backend, &hidden, 2)
        .expect("logits lote");
    for index in 0..2 {
        let single = model
            .logits(&backend, &hidden[index * n_embd..(index + 1) * n_embd])
            .expect("logits token");
        let vocab = config.n_vocab;
        report(
            &format!("logits token {index}"),
            &batch[index * vocab..(index + 1) * vocab],
            &single,
        );
    }
}
