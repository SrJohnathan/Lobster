//! Testes de validação da configuração `qwen4exp` com GGUF sintético.

mod common;

use common::qwen4::{
    BLOCKS, HC, LOW_RANK, N_EMBD, N_LAYERS, N_VOCAB, build_set, remove_meta, set_bool_array,
    set_i32_array, set_str, set_u32, set_u64_array, synthetic, valid_meta,
};
use lobster_llm_models::ModelError;
use lobster_llm_models::qwen4::Qwen4Config;

// Monta um GGUF com os metadados modificados e confere que a config falha.
fn expect_invalid(mutate: impl FnOnce(&mut Vec<common::qwen4::Meta>)) {
    let mut meta = valid_meta();
    mutate(&mut meta);
    let syn = synthetic();
    let (_file, set) = build_set(&meta, &syn);
    assert!(
        Qwen4Config::from_gguf(&set).is_err(),
        "metadados corrompidos deveriam ser rejeitados"
    );
}

#[test]
fn config_le_e_valida_metadados_validos() {
    let syn = synthetic();
    let meta = valid_meta();
    let (_file, set) = build_set(&meta, &syn);
    let config = Qwen4Config::from_gguf(&set).expect("config válida");
    assert_eq!(config.n_vocab, N_VOCAB);
    assert_eq!(config.block_count, BLOCKS);
    assert_eq!(config.nextn_predict_layers, 1);
    assert_eq!(config.n_layers, N_LAYERS);
    assert_eq!(config.n_embd, N_EMBD);
    assert_eq!(config.head_dim, 8);
    assert_eq!(config.rope_dim, 4);
    assert_eq!(config.rope_sections, [1, 1, 0, 0]);
    assert_eq!(config.recurrent, [true, false, true, true, false]);
    assert_eq!(config.compress_ratios, [0, 2, 0, 0, 2]);
    assert_eq!(config.compress_ratio, 2);
    assert_eq!(config.n_expert, 4);
    assert_eq!(config.n_expert_used, 2);
    assert_eq!(config.hc_count, HC);
    assert_eq!(config.hc_low_rank, LOW_RANK);
    assert_eq!(config.indexer_top_k, 4);
    assert_eq!(config.ssm.inner_size, 8);
    let ple = config.ple.as_ref().expect("PLE declarado");
    assert_eq!(ple.layer, 0);
    assert_eq!(ple.ngram_size, 2);
    assert_eq!(ple.n_heads, 1);
    assert_eq!(ple.head_dim, N_EMBD);
    assert_eq!(ple.layer_multipliers, [3, 5]);
    assert_eq!(ple.head_offsets, [0]);
    assert_eq!(ple.head_vocab_sizes, [10]);
    assert!(config.is_recurrent(0));
    assert!(!config.is_recurrent(1));
    assert!(config.is_ple(0));
    assert!(!config.is_ple(1));
}

#[test]
fn config_deriva_recorrentes_de_full_attention_interval() {
    let mut meta = valid_meta();
    remove_meta(&mut meta, "qwen4exp.attention.recurrent_layers");
    // Intervalo padrão 4: camada 3 (completa) e 4 (MTP); demais lineares.
    set_i32_array(
        &mut meta,
        "qwen4exp.attention.compress_ratios",
        &[0, 0, 0, 2, 2],
    );
    let syn = synthetic();
    let (_file, set) = build_set(&meta, &syn);
    let config = Qwen4Config::from_gguf(&set).expect("config derivada válida");
    assert_eq!(config.recurrent, [true, true, true, false, false]);
}

#[test]
fn config_rejeita_dimensoes_e_parametros_invalidos() {
    expect_invalid(|m| set_str(m, "general.architecture", "llama"));
    expect_invalid(|m| set_u32(m, "qwen4exp.block_count", 1));
    expect_invalid(|m| set_u32(m, "qwen4exp.nextn_predict_layers", BLOCKS as u32));
    expect_invalid(|m| set_u32(m, "qwen4exp.embedding_length", 0));
    expect_invalid(|m| set_u32(m, "qwen4exp.attention.head_count", 3));
    expect_invalid(|m| set_u32(m, "qwen4exp.attention.value_length", 4));
    expect_invalid(|m| set_u32(m, "qwen4exp.rope.dimension_count", 3));
    expect_invalid(|m| set_i32_array(m, "qwen4exp.rope.dimension_sections", &[1, 1, 1, 0]));
    expect_invalid(|m| {
        set_bool_array(
            m,
            "qwen4exp.attention.recurrent_layers",
            &[true, false, true, false],
        )
    });
    expect_invalid(|m| set_i32_array(m, "qwen4exp.attention.compress_ratios", &[0, 2, 0, 0, 4]));
    expect_invalid(|m| set_i32_array(m, "qwen4exp.attention.compress_ratios", &[0, 0, 0, 0, 2]));
    expect_invalid(|m| set_i32_array(m, "qwen4exp.attention.compress_ratios", &[0, 1, 0, 0, 1]));
    expect_invalid(|m| set_u32(m, "qwen4exp.attention.indexer.top_k", 5));
    expect_invalid(|m| set_u32(m, "qwen4exp.attention.indexer.key_length", 2));
    expect_invalid(|m| set_u32(m, "qwen4exp.ssm.inner_size", 2));
    expect_invalid(|m| {
        set_u32(m, "qwen4exp.ssm.group_count", 3);
    });
    expect_invalid(|m| set_u32(m, "qwen4exp.expert_count", 0));
    expect_invalid(|m| set_u32(m, "qwen4exp.expert_used_count", 5));
    expect_invalid(|m| set_u32(m, "qwen4exp.hyper_connection.count", 1));
    expect_invalid(|m| set_u32(m, "qwen4exp.hyper_connection.low_rank", 0));
}

#[test]
fn config_rejeita_ple_corrompido() {
    expect_invalid(|m| set_i32_array(m, "qwen4exp.ple.layers", &[1]));
    expect_invalid(|m| set_i32_array(m, "qwen4exp.ple.layers", &[0, 2]));
    expect_invalid(|m| set_i32_array(m, "qwen4exp.ple.layers", &[7]));
    expect_invalid(|m| {
        set_u32(m, "qwen4exp.ple.ngram_size", 3);
        set_u32(m, "qwen4exp.ple.heads_per_ngram", 1);
        set_u32(m, "qwen4exp.embedding_length_per_layer_input", 16);
        set_u64_array(m, "qwen4exp.ple.layer_multipliers", &[3, 5, 7]);
        set_u64_array(m, "qwen4exp.ple.head_offsets", &[0, 4]);
        set_u64_array(m, "qwen4exp.ple.head_vocab_sizes", &[5, 5]);
    });
    expect_invalid(|m| set_u64_array(m, "qwen4exp.ple.head_offsets", &[i32::MAX as u64]));
    expect_invalid(|m| set_u64_array(m, "qwen4exp.ple.head_offsets", &[]));
    expect_invalid(|m| set_u64_array(m, "qwen4exp.ple.head_vocab_sizes", &[0]));
    expect_invalid(|m| set_u64_array(m, "qwen4exp.ple.layer_multipliers", &[3]));
    expect_invalid(|m| set_u32(m, "qwen4exp.embedding_length_per_layer_input", 16));
}

#[test]
fn config_rejeita_metadado_obrigatorio_ausente() {
    let mut meta = valid_meta();
    remove_meta(&mut meta, "qwen4exp.block_count");
    let syn = synthetic();
    let (_file, set) = build_set(&meta, &syn);
    assert!(matches!(
        Qwen4Config::from_gguf(&set),
        Err(ModelError::MissingMetadata("qwen4exp.block_count"))
    ));
}
