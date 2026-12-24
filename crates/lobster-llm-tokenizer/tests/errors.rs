//! Testes de erro e de casos especiais do tokenizer com vocabulários sintéticos.

mod common;

use common::{VocabBuilder, write_temp};
use lobster_llm_gguf::GgufFile;
use lobster_llm_tokenizer::{Tokenizer, TokenizerError};

/// Tenta carregar o tokenizer e exige um erro específico.
fn load_err(bytes: &[u8]) -> TokenizerError {
    let file = write_temp(bytes);
    let gguf = GgufFile::open(file.path()).expect("GGUF sintético deve ser válido");
    match Tokenizer::from_gguf(&gguf) {
        Ok(_) => panic!("tokenizer deveria ser rejeitado"),
        Err(err) => err,
    }
}

/// Carrega um tokenizer a partir dos bytes de um GGUF sintético.
fn load(bytes: &[u8]) -> Tokenizer {
    let file = write_temp(bytes);
    let gguf = GgufFile::open(file.path()).expect("GGUF sintético deve ser válido");
    Tokenizer::from_gguf(&gguf).expect("tokenizer válido")
}

/// Vocabulário sintético básico com tipos e scores coerentes.
fn base_vocab() -> VocabBuilder {
    VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "llama")
        .meta_string_array("tokenizer.ggml.tokens", &["<unk>", "<s>", "</s>", "▁", "a"])
        .meta_i32_array("tokenizer.ggml.token_type", &[2, 3, 3, 1, 1])
        .meta_f32_array("tokenizer.ggml.scores", &[0.0, 0.0, 0.0, -1.0, -2.0])
}

#[test]
fn modelo_nao_suportado() {
    let bytes = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "bert")
        .meta_string_array("tokenizer.ggml.tokens", &["a"])
        .build();
    assert!(matches!(
        load_err(&bytes),
        TokenizerError::UnsupportedModel(model) if model == "bert"
    ));
}

#[test]
fn tokens_ausentes_ou_com_tipo_errado() {
    let missing = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "llama")
        .build();
    assert!(matches!(
        load_err(&missing),
        TokenizerError::MissingMetadata("tokenizer.ggml.tokens")
    ));

    let wrong_type = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "llama")
        .meta_str("tokenizer.ggml.tokens", "abc")
        .build();
    assert!(matches!(
        load_err(&wrong_type),
        TokenizerError::InvalidMetadataType {
            key: "tokenizer.ggml.tokens",
            ..
        }
    ));
}

#[test]
fn vocabulario_vazio() {
    let bytes = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "llama")
        .meta_string_array("tokenizer.ggml.tokens", &[])
        .build();
    assert!(matches!(load_err(&bytes), TokenizerError::EmptyVocab));
}

#[test]
fn scores_e_tipos_menores_que_o_vocabulario() {
    let scores = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "llama")
        .meta_string_array("tokenizer.ggml.tokens", &["a", "b", "c"])
        .meta_f32_array("tokenizer.ggml.scores", &[0.0, 0.0])
        .build();
    assert!(matches!(
        load_err(&scores),
        TokenizerError::ScoresTooShort {
            scores: 2,
            tokens: 3
        }
    ));

    let types = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "llama")
        .meta_string_array("tokenizer.ggml.tokens", &["a", "b", "c"])
        .meta_i32_array("tokenizer.ggml.token_type", &[1])
        .build();
    assert!(matches!(
        load_err(&types),
        TokenizerError::TokenTypesTooShort {
            types: 1,
            tokens: 3
        }
    ));

    let wrong_scores = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "llama")
        .meta_string_array("tokenizer.ggml.tokens", &["a"])
        .meta_str("tokenizer.ggml.scores", "x")
        .build();
    assert!(matches!(
        load_err(&wrong_scores),
        TokenizerError::InvalidMetadataType {
            key: "tokenizer.ggml.scores",
            ..
        }
    ));
}

#[test]
fn id_especial_fora_do_vocabulario() {
    let bytes = base_vocab()
        .meta_u32("tokenizer.ggml.bos_token_id", 99)
        .build();
    assert!(matches!(
        load_err(&bytes),
        TokenizerError::InvalidSpecialTokenId {
            key: "tokenizer.ggml.bos_token_id",
            id: 99,
            vocab_size: 5
        }
    ));
}

#[test]
fn esquema_de_prefixo_invalido() {
    let unknown = base_vocab()
        .meta_str("tokenizer.ggml.metaspace.prepend_scheme", "sometimes")
        .build();
    assert!(matches!(
        load_err(&unknown),
        TokenizerError::InvalidPrependScheme(scheme) if scheme == "sometimes"
    ));

    let wrong_type = base_vocab()
        .meta_u32("tokenizer.ggml.metaspace.prepend_scheme", 1)
        .build();
    assert!(matches!(
        load_err(&wrong_type),
        TokenizerError::InvalidMetadataType { .. }
    ));
}

#[test]
fn byte_fallback_funciona_e_falha_sem_token_de_byte() {
    let with_fallback = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "llama")
        .meta_string_array("tokenizer.ggml.tokens", &["▁", "a", "<0x62>"])
        .meta_i32_array("tokenizer.ggml.token_type", &[1, 1, 6])
        .meta_f32_array("tokenizer.ggml.scores", &[-1.0, -2.0, 0.0])
        .build();
    let tokenizer = load(&with_fallback);
    let ids = tokenizer.encode("ab", false).expect("encode");
    assert_eq!(ids, vec![0, 1, 2]);
    assert_eq!(tokenizer.decode(&ids).expect("decode"), "ab");

    let without_fallback = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "llama")
        .meta_string_array("tokenizer.ggml.tokens", &["▁", "a", "x"])
        .meta_i32_array("tokenizer.ggml.token_type", &[1, 1, 1])
        .meta_f32_array("tokenizer.ggml.scores", &[-1.0, -2.0, -3.0])
        .build();
    let tokenizer = load(&without_fallback);
    assert!(matches!(
        tokenizer.encode("z", false),
        Err(TokenizerError::MissingByteToken(b'z'))
    ));
}

#[test]
fn token_de_byte_malformado_e_id_desconhecido_no_decode() {
    let malformed = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "llama")
        .meta_string_array("tokenizer.ggml.tokens", &["▁", "x", "bad"])
        .meta_i32_array("tokenizer.ggml.token_type", &[1, 1, 6])
        .meta_f32_array("tokenizer.ggml.scores", &[-1.0, -2.0, 0.0])
        .build();
    let tokenizer = load(&malformed);
    assert!(matches!(
        tokenizer.decode(&[2]),
        Err(TokenizerError::InvalidByteToken(2))
    ));
    assert!(matches!(
        tokenizer.decode(&[99]),
        Err(TokenizerError::UnknownToken(99))
    ));
}

#[test]
fn token_definido_pelo_usuario_e_separado_do_texto() {
    let bytes = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "llama")
        .meta_string_array("tokenizer.ggml.tokens", &["<|user|>", "▁", "a"])
        .meta_i32_array("tokenizer.ggml.token_type", &[4, 1, 1])
        .meta_f32_array("tokenizer.ggml.scores", &[0.0, -1.0, -2.0])
        .build();
    let tokenizer = load(&bytes);
    assert_eq!(
        tokenizer.encode("<|user|>a", false).expect("encode"),
        vec![0, 1, 2]
    );
}
