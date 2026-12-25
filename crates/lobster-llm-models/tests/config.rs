//! Testes de leitura e validação da configuração Llama.

mod common;

use common::builder::{ModelBuilder, write_temp};
use common::tiny::{N_EMBD, N_VOCAB, add_matrix, llama_metadata};
use lobster_core_backend::RopeType;
use lobster_core_tensor::DType;
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::{Architecture, LlamaConfig, ModelError};
use tempfile::NamedTempFile;

/// Valor de metadado usado para montar variações da configuração.
enum Meta {
    U32(u32),
    I32(i32),
    F32(f32),
    Str(&'static str),
}

/// Metadados completos e válidos de um Llama miniatura.
fn base_meta() -> Vec<(&'static str, Meta)> {
    vec![
        ("general.architecture", Meta::Str("llama")),
        ("llama.embedding_length", Meta::U32(N_EMBD as u32)),
        ("llama.block_count", Meta::U32(2)),
        ("llama.attention.head_count", Meta::U32(2)),
        ("llama.attention.head_count_kv", Meta::U32(1)),
        ("llama.feed_forward_length", Meta::U32(12)),
        ("llama.context_length", Meta::U32(16)),
        ("llama.attention.layer_norm_rms_epsilon", Meta::F32(1e-5)),
        ("llama.rope.freq_base", Meta::F32(10_000.0)),
        ("llama.rope.dimension_count", Meta::U32(4)),
    ]
}

/// Remove a primeira entrada com a chave informada.
fn remove(meta: &mut Vec<(&'static str, Meta)>, key: &str) {
    meta.retain(|(candidate, _)| *candidate != key);
}

/// Substitui o valor de uma chave existente.
fn set(meta: &mut [(&'static str, Meta)], key: &str, value: Meta) {
    for (candidate, slot) in meta.iter_mut() {
        if *candidate == key {
            *slot = value;
            return;
        }
    }
    panic!("chave {key} não existe na base");
}

/// Monta o GGUF com os metadados e, opcionalmente, `token_embd.weight`.
fn build(meta: &[(&'static str, Meta)], with_token_embd: bool) -> ModelBuilder {
    let mut builder = ModelBuilder::new();
    for (key, value) in meta {
        builder = match value {
            Meta::U32(v) => builder.meta_u32(key, *v),
            Meta::I32(v) => builder.meta_i32(key, *v),
            Meta::F32(v) => builder.meta_f32(key, *v),
            Meta::Str(v) => builder.meta_str(key, v),
        };
    }
    if with_token_embd {
        let zeros = vec![0.0f32; N_VOCAB * N_EMBD];
        builder = add_matrix(
            builder,
            "token_embd.weight",
            N_VOCAB,
            N_EMBD,
            &zeros,
            DType::F32,
        );
    }
    builder
}

/// Abre o GGUF montado mantendo o arquivo temporário vivo.
fn open(builder: ModelBuilder) -> (NamedTempFile, GgufFile) {
    let bytes = builder.build();
    let file = write_temp(&bytes);
    let gguf = GgufFile::open(file.path()).expect("abrir GGUF de teste");
    (file, gguf)
}

#[test]
fn configuracao_valida_com_todos_os_metadados() {
    let (_file, gguf) = open(build(&base_meta(), true));
    let config = LlamaConfig::from_gguf(&gguf).expect("configuração válida");
    assert_eq!(config.n_vocab, N_VOCAB);
    assert_eq!(config.n_embd, N_EMBD);
    assert_eq!(config.n_layers, 2);
    assert_eq!(config.n_heads, 2);
    assert_eq!(config.n_kv_heads, 1);
    assert_eq!(config.head_dim, 4);
    assert_eq!(config.n_ffn, 12);
    assert_eq!(config.context_length, 16);
    assert_eq!(config.rms_epsilon, 1e-5);
    assert_eq!(config.rope_theta, 10_000.0);
    assert_eq!(config.rope_dim, 4);
}

#[test]
fn opcionais_ausentes_usam_padroes() {
    let mut meta = base_meta();
    remove(&mut meta, "llama.attention.head_count_kv");
    remove(&mut meta, "llama.context_length");
    remove(&mut meta, "llama.attention.layer_norm_rms_epsilon");
    remove(&mut meta, "llama.rope.freq_base");
    remove(&mut meta, "llama.rope.dimension_count");
    let (_file, gguf) = open(build(&meta, true));
    let config = LlamaConfig::from_gguf(&gguf).expect("padrões aplicados");
    assert_eq!(config.n_kv_heads, config.n_heads);
    assert_eq!(config.context_length, 0);
    assert_eq!(config.rms_epsilon, 1e-5);
    assert_eq!(config.rope_theta, 10_000.0);
    assert_eq!(config.rope_dim, config.head_dim);
}

#[test]
fn aceita_inteiros_com_sinal_nao_negativos() {
    let mut meta = base_meta();
    set(&mut meta, "llama.context_length", Meta::I32(32));
    let (_file, gguf) = open(build(&meta, true));
    let config = LlamaConfig::from_gguf(&gguf).expect("int32 aceito");
    assert_eq!(config.context_length, 32);

    let mut meta = base_meta();
    set(&mut meta, "llama.context_length", Meta::I32(-1));
    let (_file, gguf) = open(build(&meta, true));
    assert!(matches!(
        LlamaConfig::from_gguf(&gguf),
        Err(ModelError::InvalidConfig(_))
    ));
}

#[test]
fn metadados_obrigatorios_ausentes() {
    let required = [
        ("general.architecture", "general.architecture"),
        ("llama.embedding_length", "llama.embedding_length"),
        ("llama.block_count", "llama.block_count"),
        ("llama.attention.head_count", "llama.attention.head_count"),
        ("llama.feed_forward_length", "llama.feed_forward_length"),
    ];
    for (key, expected) in required {
        let mut meta = base_meta();
        remove(&mut meta, key);
        let (_file, gguf) = open(build(&meta, true));
        let err = LlamaConfig::from_gguf(&gguf).expect_err("deveria faltar metadado");
        assert!(
            matches!(err, ModelError::MissingMetadata(missing) if missing == expected),
            "erro inesperado para {key}: {err}"
        );
    }
}

#[test]
fn tipos_de_metadado_errados() {
    let mut meta = base_meta();
    set(&mut meta, "llama.embedding_length", Meta::Str("oito"));
    let (_file, gguf) = open(build(&meta, true));
    let err = LlamaConfig::from_gguf(&gguf).expect_err("tipo errado");
    assert!(matches!(
        err,
        ModelError::InvalidMetadataType {
            key: "llama.embedding_length",
            expected: "uint32"
        }
    ));

    let mut meta = base_meta();
    set(
        &mut meta,
        "llama.attention.layer_norm_rms_epsilon",
        Meta::U32(1),
    );
    let (_file, gguf) = open(build(&meta, true));
    let err = LlamaConfig::from_gguf(&gguf).expect_err("tipo errado");
    assert!(matches!(
        err,
        ModelError::InvalidMetadataType {
            key: "llama.attention.layer_norm_rms_epsilon",
            expected: "float32"
        }
    ));
}

#[test]
fn arquitetura_nao_suportada() {
    let mut meta = base_meta();
    set(&mut meta, "general.architecture", Meta::Str("mistral"));
    let (_file, gguf) = open(build(&meta, true));
    let err = LlamaConfig::from_gguf(&gguf).expect_err("arquitetura errada");
    assert!(matches!(
        err,
        ModelError::UnsupportedArchitecture(arch) if arch == "mistral"
    ));
}

#[test]
fn dimensoes_invalidas() {
    let cases: Vec<(&str, Meta)> = vec![
        ("llama.embedding_length", Meta::U32(0)),
        ("llama.embedding_length", Meta::U32(7)),
        ("llama.block_count", Meta::U32(0)),
        ("llama.attention.head_count", Meta::U32(0)),
        ("llama.attention.head_count", Meta::U32(3)),
        ("llama.attention.head_count_kv", Meta::U32(0)),
        ("llama.attention.head_count_kv", Meta::U32(3)),
        ("llama.feed_forward_length", Meta::U32(0)),
        ("llama.attention.layer_norm_rms_epsilon", Meta::F32(0.0)),
        ("llama.attention.layer_norm_rms_epsilon", Meta::F32(-1.0)),
        (
            "llama.attention.layer_norm_rms_epsilon",
            Meta::F32(f32::NAN),
        ),
        ("llama.rope.freq_base", Meta::F32(0.0)),
        ("llama.rope.freq_base", Meta::F32(f32::INFINITY)),
        ("llama.rope.dimension_count", Meta::U32(3)),
        ("llama.rope.dimension_count", Meta::U32(6)),
    ];
    for (key, value) in cases {
        let mut meta = base_meta();
        set(&mut meta, key, value);
        let (_file, gguf) = open(build(&meta, true));
        let err = LlamaConfig::from_gguf(&gguf).expect_err("configuração deveria falhar");
        assert!(
            matches!(err, ModelError::InvalidConfig(_)),
            "erro inesperado para {key}: {err}"
        );
    }
}

#[test]
fn token_embd_ausente_ou_invalido() {
    let (_file, gguf) = open(build(&base_meta(), false));
    let err = LlamaConfig::from_gguf(&gguf).expect_err("token_embd ausente");
    assert!(matches!(
        err,
        ModelError::MissingTensor(name) if name == "token_embd.weight"
    ));

    let builder = llama_metadata(ModelBuilder::new()).tensor(
        "token_embd.weight",
        &[N_EMBD as u64],
        0,
        &[0u8; N_EMBD * 4],
    );
    let (_file, gguf) = open(builder);
    let err = LlamaConfig::from_gguf(&gguf).expect_err("rank errado");
    assert!(matches!(err, ModelError::InvalidConfig(_)));

    let builder = llama_metadata(ModelBuilder::new()).tensor(
        "token_embd.weight",
        &[N_EMBD as u64, 0],
        0,
        &[],
    );
    let (_file, gguf) = open(builder);
    let err = LlamaConfig::from_gguf(&gguf).expect_err("vocabulário vazio");
    assert!(matches!(err, ModelError::InvalidConfig(_)));
}

#[test]
fn configuracao_qwen2_valida() {
    let meta = vec![
        ("general.architecture", Meta::Str("qwen2")),
        ("qwen2.embedding_length", Meta::U32(N_EMBD as u32)),
        ("qwen2.block_count", Meta::U32(2)),
        ("qwen2.attention.head_count", Meta::U32(2)),
        ("qwen2.attention.head_count_kv", Meta::U32(1)),
        ("qwen2.feed_forward_length", Meta::U32(12)),
        ("qwen2.context_length", Meta::U32(16)),
        ("qwen2.attention.layer_norm_rms_epsilon", Meta::F32(1e-6)),
        ("qwen2.attention.key_length", Meta::U32(4)),
        ("qwen2.attention.value_length", Meta::U32(4)),
    ];
    let (_file, gguf) = open(build(&meta, true));
    let config = LlamaConfig::from_gguf(&gguf).expect("configuração Qwen2 válida");
    assert_eq!(config.architecture, Architecture::Qwen2);
    assert_eq!(config.head_dim, 4);
    assert_eq!(config.rope_theta, 1_000_000.0);
    assert_eq!(config.rope_dim, 4);
    assert_eq!(config.rope_type(), RopeType::Neox);
    assert!(config.has_qkv_bias());

    let mut invalid = meta;
    set(&mut invalid, "qwen2.attention.value_length", Meta::U32(8));
    let (_file, gguf) = open(build(&invalid, true));
    assert!(matches!(
        LlamaConfig::from_gguf(&gguf),
        Err(ModelError::InvalidConfig(_))
    ));
}
