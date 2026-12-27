//! Teste opt-in do Qwen4 real (dois shards no disco).
//!
//! Requer `LOBSTER_QWEN4_SHARD1` com o caminho do primeiro shard; execute com
//! `LOBSTER_QWEN4_SHARD1=<caminho> cargo test -p lobster-llm-models --release --test qwen4_real -- --ignored`.

use std::path::PathBuf;

use lobster_core_cpu::CpuBackend;
use lobster_llm_gguf::GgufSet;
use lobster_llm_models::qwen4::{
    DeltaNetLayer, PleLayer, QsaLayer, Qwen4Cache, Qwen4Config, Qwen4Model,
};

/// Caminho do primeiro shard indicado pela variável de ambiente.
fn shard1_path() -> PathBuf {
    std::env::var_os("LOBSTER_QWEN4_SHARD1")
        .map(PathBuf::from)
        .expect("defina LOBSTER_QWEN4_SHARD1 com o primeiro shard")
}

#[test]
#[ignore = "requer os dois shards reais (LOBSTER_QWEN4_SHARD1)"]
fn valida_metadados_e_carrega_esqueleto_qwen4() {
    let set = GgufSet::open(shard1_path()).expect("abrir conjunto de shards");
    let config = Qwen4Config::from_gguf(&set).expect("validar metadados reais");
    assert_eq!(config.n_vocab, 248_320);
    assert_eq!(config.block_count, 41);
    assert_eq!(config.nextn_predict_layers, 1);
    assert_eq!(config.n_layers, 40);
    assert_eq!(config.n_embd, 2048);
    assert_eq!(config.n_heads, 16);
    assert_eq!(config.n_kv_heads, 2);
    assert_eq!(config.head_dim, 256);
    assert_eq!(config.rope_dim, 64);
    assert_eq!(config.rope_sections, [11, 11, 10, 0]);
    assert_eq!(config.compress_ratio, 4);
    assert_eq!(config.indexer_top_k, 2048);
    assert_eq!(config.n_expert, 256);
    assert_eq!(config.n_expert_used, 8);
    assert_eq!(config.expert_ff, 512);
    assert_eq!(config.expert_shared_ff, 512);
    assert_eq!(config.ssm.conv_kernel, 4);
    assert_eq!(config.ssm.state_size, 128);
    assert_eq!(config.ssm.group_count, 16);
    assert_eq!(config.ssm.time_step_rank, 32);
    assert_eq!(config.ssm.inner_size, 4096);
    assert_eq!(config.hc_count, 4);
    assert_eq!(config.hc_low_rank, 256);
    let ple = config.ple.as_ref().expect("PLE declarado");
    assert_eq!(ple.layer, 1);
    assert_eq!(ple.ngram_size, 3);
    assert_eq!(ple.n_heads, 16);
    assert_eq!(ple.head_dim, 128);
    assert_eq!(ple.conv_kernel, 4);
    assert!(config.is_recurrent(ple.layer));
    assert!(!config.is_recurrent(3));
    assert!(config.is_recurrent(0));

    let model = Qwen4Model::from_gguf(&set).expect("carregar o tronco real");
    let backend = CpuBackend::default();
    let mut cache = Qwen4Cache::new(&config, 4).expect("cache do tronco real");
    // Dois tokens: o segundo já lê o histórico da conv e a janela do PLE.
    let hidden = model
        .forward_tokens(&backend, &[1, 2], &mut cache)
        .expect("forward completo do tronco real");
    assert_eq!(hidden.len(), 2 * config.n_embd);
    assert_eq!(cache.len(), 2);
    assert!(
        hidden.iter().all(|value| value.is_finite()),
        "estado oculto do tronco real deve ser finito"
    );
    let logits = model
        .logits(&backend, &hidden[config.n_embd..])
        .expect("logits do tronco real");
    assert_eq!(logits.len(), config.n_vocab);
    assert!(logits.iter().all(|value| value.is_finite()));
}

#[test]
#[ignore = "requer os dois shards reais (LOBSTER_QWEN4_SHARD1)"]
fn executa_camada_qsa_real_isolada() {
    let set = GgufSet::open(shard1_path()).expect("abrir conjunto de shards");
    let config = Qwen4Config::from_gguf(&set).expect("validar metadados reais");
    assert!(QsaLayer::load(&set, &config, 0).is_err());
    let layer = QsaLayer::load(&set, &config, 3).expect("carregar camada QSA 3");
    assert_eq!(layer.layer(), 3);
    let backend = CpuBackend::default();
    let mut cache = Qwen4Cache::new(&config, 4).expect("cache QSA real");
    let input: Vec<f32> = (0..config.n_embd)
        .map(|index| ((index as f32) * 0.05).sin() * 0.5)
        .collect();
    // Posições 0 e 1 ainda não fecham bloco (kpool=4): seleção densa.
    for _ in 0..2 {
        let output = layer
            .forward_token(&backend, &input, &mut cache)
            .expect("forward QSA real");
        assert_eq!(output.len(), config.n_embd);
        assert!(
            output.iter().all(|value| value.is_finite()),
            "saída da camada QSA real deve ser finita"
        );
        cache.advance().expect("avançar cache real");
    }
}

#[test]
#[ignore = "requer os dois shards reais (LOBSTER_QWEN4_SHARD1)"]
fn executa_camada_ple_real_isolada() {
    let set = GgufSet::open(shard1_path()).expect("abrir conjunto de shards");
    let config = Qwen4Config::from_gguf(&set).expect("validar metadados reais");
    let ple = config.ple.as_ref().expect("PLE declarado");
    // A tabela PLE fica sozinha no segundo shard.
    assert!(PleLayer::load(&set, &config, 0).is_err());
    let layer = PleLayer::load(&set, &config, ple.layer).expect("carregar camada PLE");
    assert_eq!(layer.layer(), ple.layer);
    let backend = CpuBackend::default();
    let mut cache = Qwen4Cache::new(&config, 4).expect("cache PLE real");
    let hidden: Vec<f32> = (0..config.hc_count * config.n_embd)
        .map(|index| ((index as f32) * 0.03).sin() * 0.4)
        .collect();
    // Um token comum e o token de EOS cortam a janela do hash.
    for token in [7u32, ple.eos_token_id, 11] {
        let output = layer
            .forward_token(&backend, &hidden, token, &mut cache)
            .expect("forward PLE real");
        assert_eq!(output.len(), hidden.len());
        assert!(
            output.iter().all(|value| value.is_finite()),
            "saída da camada PLE real deve ser finita"
        );
        cache.advance().expect("avançar cache real");
    }
}

#[test]
#[ignore = "requer os dois shards reais (LOBSTER_QWEN4_SHARD1)"]
fn executa_camada_delta_net_real_isolada() {
    let set = GgufSet::open(shard1_path()).expect("abrir conjunto de shards");
    let config = Qwen4Config::from_gguf(&set).expect("validar metadados reais");
    // A camada 3 é de atenção completa; a 1 é linear (hospeda o PLE).
    assert!(DeltaNetLayer::load(&set, &config, 3).is_err());
    assert!(DeltaNetLayer::load(&set, &config, config.n_layers).is_err());
    let layer = DeltaNetLayer::load(&set, &config, 0).expect("carregar camada linear 0");
    assert_eq!(layer.layer(), 0);
    let backend = CpuBackend::default();
    let inputs: Vec<Vec<f32>> = (0..2)
        .map(|token| {
            (0..config.n_embd)
                .map(|index| ((index + token * 7) as f32 * 0.05).sin() * 0.5)
                .collect()
        })
        .collect();
    let mut cache = Qwen4Cache::new(&config, 4).expect("cache delta net real");
    let mut expected = Vec::new();
    for input in &inputs {
        let output = layer
            .forward_token(&backend, input, &mut cache)
            .expect("forward delta net real");
        assert_eq!(output.len(), config.n_embd);
        assert!(
            output.iter().all(|value| value.is_finite()),
            "saída da camada delta net real deve ser finita"
        );
        expected.extend(output);
        cache.advance().expect("avançar cache real");
    }
    // Lote e decode incremental usam o mesmo caminho e devem coincidir.
    let flat: Vec<f32> = inputs.iter().flatten().copied().collect();
    let mut batch_cache = Qwen4Cache::new(&config, 4).expect("cache em lote real");
    let batch = layer
        .forward_batch(&backend, &flat, &mut batch_cache)
        .expect("lote delta net real");
    for (index, (a, e)) in batch.iter().zip(&expected).enumerate() {
        assert!(
            (a - e).abs() <= 1e-5 * (1.0 + e.abs()),
            "lote real[{index}]: {a} vs {e}"
        );
    }
    batch_cache
        .advance_by(inputs.len())
        .expect("avançar lote real");
    assert_eq!(batch_cache.len(), inputs.len());
}

#[test]
#[ignore = "requer os dois shards reais (LOBSTER_QWEN4_SHARD1) e LOBSTER_QWEN4_TOKENS"]
fn dump_logits_reais_por_posicao() {
    // Depuração de paridade: recebe uma sequência de tokens (ids separados por
    // vírgula) e imprime o top-5 dos logits de cada posição a partir de
    // LOBSTER_QWEN4_FIRST (padrão 0). Serve para comparar com o dump
    // `--save-all-logits` do llama-perplexity.
    let tokens: Vec<u32> = std::env::var("LOBSTER_QWEN4_TOKENS")
        .expect("defina LOBSTER_QWEN4_TOKENS com os ids separados por vírgula")
        .split(',')
        .map(|part| part.trim().parse().expect("id de token inválido"))
        .collect();
    let first: usize = std::env::var("LOBSTER_QWEN4_FIRST")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);
    let set = GgufSet::open(shard1_path()).expect("abrir conjunto de shards");
    let config = Qwen4Config::from_gguf(&set).expect("validar metadados reais");
    let model = Qwen4Model::from_gguf(&set).expect("carregar o tronco real");
    let backend = CpuBackend::default();
    let mut cache = Qwen4Cache::new(&config, tokens.len() + 1).expect("cache do dump");
    let hidden = model
        .forward_tokens(&backend, &tokens, &mut cache)
        .expect("forward do dump");
    let n_embd = config.n_embd;
    for position in first..tokens.len() {
        let logits = model
            .logits(
                &backend,
                &hidden[position * n_embd..(position + 1) * n_embd],
            )
            .expect("logits do dump");
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let top: Vec<String> = order[..5]
            .iter()
            .map(|&id| format!("{id}:{:.3}", logits[id]))
            .collect();
        println!(
            "pos {position:2} next={:6} top5 {}",
            tokens.get(position + 1).copied().unwrap_or(0),
            top.join(", ")
        );
    }
}
