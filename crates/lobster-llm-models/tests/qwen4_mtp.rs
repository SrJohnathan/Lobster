//! Testes do forward do bloco MTP (`nextn`) no Qwen4 sintético.

mod common;

use common::qwen4::{BLOCKS, HC_DIM, N_EMBD, N_LAYERS, N_VOCAB, build_set, synthetic, valid_meta};
use lobster_core_cpu::CpuBackend;
use lobster_llm_models::ModelError;
use lobster_llm_models::qwen4::{Qwen4Cache, Qwen4Config, Qwen4Model};

// Abre o modelo sintético com o bloco MTP carregado.
fn setup() -> (tempfile::NamedTempFile, Qwen4Model) {
    let syn = synthetic();
    let meta = valid_meta();
    let (file, set) = build_set(&meta, &syn);
    let config = Qwen4Config::from_gguf(&set).expect("config sintética");
    assert_eq!(config.n_layers, N_LAYERS);
    assert_eq!(config.block_count, BLOCKS);
    let model = Qwen4Model::from_gguf(&set).expect("modelo qwen4 sintético com MTP");
    (file, model)
}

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
fn mtp_carrega_e_gera_saida_finita_deterministica() {
    let (_file, model) = setup();
    assert!(model.has_mtp());
    let backend = CpuBackend::default();
    let syn = synthetic();
    let mut cache = model.mtp_cache(8).expect("cache MTP");
    let first = model
        .mtp_forward_token(&backend, 5, &syn.mtp_h, &mut cache)
        .expect("passo MTP");
    assert_eq!(cache.len(), 1);
    assert_eq!(first.h_nextn.len(), HC_DIM);
    assert_eq!(first.hidden.len(), N_EMBD);
    assert!(first.h_nextn.iter().all(|value| value.is_finite()));
    assert!(first.hidden.iter().all(|value| value.is_finite()));
    let logits = model
        .logits(&backend, &first.hidden)
        .expect("logits da cabeça MTP");
    assert_eq!(logits.len(), N_VOCAB);
    assert!(logits.iter().all(|value| value.is_finite()));

    // Mesmo estado inicial e mesmo token produzem o mesmo passo.
    cache.reset();
    assert!(cache.is_empty());
    let again = model
        .mtp_forward_token(&backend, 5, &syn.mtp_h, &mut cache)
        .expect("segundo passo MTP");
    assert_eq!(first, again);

    // Workspace explícito reutilizado concorda com o caminho que aloca.
    let mut workspace = model.mtp_workspace().expect("workspace MTP");
    cache.reset();
    model
        .mtp_forward_token_with(&backend, 5, &syn.mtp_h, &mut cache, &mut workspace)
        .expect("passo MTP com workspace");
    assert_eq!(workspace.h_nextn(), first.h_nextn);
    assert_eq!(workspace.hidden(), first.hidden);
    assert_eq!(cache.len(), 1);
}

#[test]
fn lote_mtp_equivale_a_token_a_token_e_aceita_h_shifted() {
    let (_file, model) = setup();
    let backend = CpuBackend::default();
    let prompt = [3u32, 7, 1, 15];
    let mut trunk_cache = Qwen4Cache::new(model.config(), 16).expect("cache do tronco");
    let trunk = model
        .forward_tokens_with_h_nextn(&backend, &prompt, &mut trunk_cache)
        .expect("tronco com h_nextn");
    assert_eq!(trunk.hidden.len(), prompt.len() * N_EMBD);
    assert_eq!(trunk.h_nextn.len(), prompt.len() * HC_DIM);
    assert!(trunk.h_nextn.iter().all(|value| value.is_finite()));

    // Primeiro token do par usa residual nulo (início do MTP); os demais usam
    // o h_nextn do tronco da posição anterior.
    let mut shifted = vec![0.0f32; HC_DIM];
    shifted.extend_from_slice(&trunk.h_nextn[..(prompt.len() - 1) * HC_DIM]);

    let mut batch_cache = model.mtp_cache(16).expect("cache MTP em lote");
    let batch_h = model
        .mtp_forward_tokens(&backend, &prompt, &shifted, &mut batch_cache)
        .expect("lote MTP");
    assert_eq!(batch_h.len(), prompt.len() * HC_DIM);
    assert_eq!(batch_cache.len(), prompt.len());

    let mut single_cache = model.mtp_cache(16).expect("cache MTP por token");
    let mut single_h = Vec::new();
    for (token, h) in prompt.iter().zip(shifted.chunks_exact(HC_DIM)) {
        let output = model
            .mtp_forward_token(&backend, *token, h, &mut single_cache)
            .expect("passo MTP por token");
        single_h.extend_from_slice(&output.h_nextn);
    }
    assert_eq!(single_cache.len(), batch_cache.len());
    for token in 0..prompt.len() {
        let start = token * HC_DIM;
        assert_close(
            &batch_h[start..start + HC_DIM],
            &single_h[start..start + HC_DIM],
            "h_nextn MTP em lote",
        );
    }
}

#[test]
fn rollback_recorrente_e_reprocessamento_reconstroem_o_prefixo() {
    let (_file, model) = setup();
    let backend = CpuBackend::default();
    let prefix = [3u32, 4];
    let accepted = [7u32, 9];
    let rejected = [12u32, 13];
    let full: Vec<u32> = [prefix.as_slice(), accepted.as_slice(), rejected.as_slice()].concat();
    let mut reference_cache = Qwen4Cache::new(model.config(), 16).expect("cache referência");
    let reference = model
        .forward_tokens(&backend, &full, &mut reference_cache)
        .expect("sequência completa de referência");

    let mut cache = Qwen4Cache::new(model.config(), 16).expect("cache com rollback");
    model
        .forward_tokens(&backend, &prefix, &mut cache)
        .expect("prefixo");
    let snapshot = cache.snapshot_recurrent();
    let speculative: Vec<u32> = [accepted.as_slice(), rejected.as_slice()].concat();
    model
        .forward_tokens(&backend, &speculative, &mut cache)
        .expect("lote especulativo");
    cache
        .restore_recurrent(&snapshot, prefix.len())
        .expect("rollback");
    assert_eq!(cache.len(), prefix.len());
    let replay = model
        .forward_tokens(&backend, &accepted, &mut cache)
        .expect("reprocessar aceitos");
    let after = model
        .forward_tokens(&backend, &rejected, &mut cache)
        .expect("continuação após rollback");
    assert_eq!(cache.len(), full.len());
    let n_embd = N_EMBD;
    let offset = prefix.len() * n_embd;
    assert_close(
        &replay,
        &reference[offset..offset + accepted.len() * n_embd],
        "aceitos após rollback",
    );
    let offset = (prefix.len() + accepted.len()) * n_embd;
    assert_close(
        &after,
        &reference[offset..offset + rejected.len() * n_embd],
        "continuação após rollback",
    );
}

#[test]
fn logits_em_lote_igualam_logits_por_token() {
    let (_file, model) = setup();
    let backend = CpuBackend::default();
    let tokens = [2u32, 7, 11];
    let mut cache = Qwen4Cache::new(model.config(), 16).expect("cache");
    let hidden = model
        .forward_tokens(&backend, &tokens, &mut cache)
        .expect("tronco");
    let n_embd = model.config().n_embd;
    let batch = model
        .logits_batch(&backend, &hidden, tokens.len())
        .expect("logits em lote");
    let vocab = N_VOCAB;
    assert_eq!(batch.len(), tokens.len() * vocab);
    for token in 0..tokens.len() {
        let single = model
            .logits(&backend, &hidden[token * n_embd..(token + 1) * n_embd])
            .expect("logits por token");
        assert_close(
            &batch[token * vocab..(token + 1) * vocab],
            &single,
            "logits em lote",
        );
    }
}

#[test]
fn mtp_rejeita_token_dimensao_e_capacidade_invalidos() {
    let (_file, model) = setup();
    let backend = CpuBackend::default();
    let syn = synthetic();
    let mut cache = model.mtp_cache(1).expect("cache MTP");
    assert!(matches!(
        model.mtp_forward_token(&backend, N_VOCAB as u32, &syn.mtp_h, &mut cache),
        Err(ModelError::TokenOutOfRange { .. })
    ));
    assert!(matches!(
        model.mtp_forward_token(&backend, 2, &syn.mtp_h[..3], &mut cache),
        Err(ModelError::InvalidConfig(_))
    ));
    assert!(cache.is_empty());
    model
        .mtp_forward_token(&backend, 2, &syn.mtp_h, &mut cache)
        .expect("primeiro passo");
    assert_eq!(cache.len(), 1);
    assert!(matches!(
        model.mtp_forward_token(&backend, 2, &syn.mtp_h, &mut cache),
        Err(ModelError::ContextLengthExceeded { capacity: 1 })
    ));
    assert_eq!(cache.len(), 1);
    // Lote vazio e lote maior que a capacidade são recusados antes de escrever.
    assert!(matches!(
        model.mtp_forward_tokens(&backend, &[], &[], &mut cache),
        Err(ModelError::InvalidConfig(_))
    ));
    assert!(matches!(
        model.mtp_forward_tokens(&backend, &[1, 2], &[0.0; 2 * HC_DIM], &mut cache),
        Err(ModelError::ContextLengthExceeded { capacity: 1 })
    ));
}
