//! Testes de erro e mesclagem do tokenizer BPE com vocabulários sintéticos.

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

/// Vocabulário BPE sintético com merges `a b` e `ab a`.
fn bpe_vocab() -> VocabBuilder {
    VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "gpt2")
        .meta_str("tokenizer.ggml.pre", "gpt-2")
        .meta_string_array(
            "tokenizer.ggml.tokens",
            &["a", "b", "ab", "c", "Ġ", "Ġa", "aba"],
        )
        .meta_string_array("tokenizer.ggml.merges", &["a b", "ab a"])
        .meta_u32("tokenizer.ggml.bos_token_id", 0)
        .meta_u32("tokenizer.ggml.eos_token_id", 0)
}

#[test]
fn merges_ausentes_ou_com_tipo_errado() {
    let missing = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "gpt2")
        .meta_str("tokenizer.ggml.pre", "gpt-2")
        .meta_string_array("tokenizer.ggml.tokens", &["a"])
        .meta_u32("tokenizer.ggml.bos_token_id", 0)
        .meta_u32("tokenizer.ggml.eos_token_id", 0)
        .build();
    assert!(matches!(
        load_err(&missing),
        TokenizerError::MissingMetadata("tokenizer.ggml.merges")
    ));

    let wrong_type = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "gpt2")
        .meta_str("tokenizer.ggml.pre", "gpt-2")
        .meta_string_array("tokenizer.ggml.tokens", &["a"])
        .meta_str("tokenizer.ggml.merges", "a b")
        .meta_u32("tokenizer.ggml.bos_token_id", 0)
        .meta_u32("tokenizer.ggml.eos_token_id", 0)
        .build();
    assert!(matches!(
        load_err(&wrong_type),
        TokenizerError::InvalidMetadataType {
            key: "tokenizer.ggml.merges",
            ..
        }
    ));
}

#[test]
fn pre_tokenizador_desconhecido_ou_ausente() {
    let unknown = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "gpt2")
        .meta_str("tokenizer.ggml.pre", "desconhecido")
        .meta_string_array("tokenizer.ggml.tokens", &["a"])
        .meta_string_array("tokenizer.ggml.merges", &[])
        .meta_u32("tokenizer.ggml.bos_token_id", 0)
        .meta_u32("tokenizer.ggml.eos_token_id", 0)
        .build();
    assert!(matches!(
        load_err(&unknown),
        TokenizerError::UnsupportedPreTokenizer(name) if name == "desconhecido"
    ));

    let missing = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "gpt2")
        .meta_string_array("tokenizer.ggml.tokens", &["a"])
        .meta_string_array("tokenizer.ggml.merges", &[])
        .meta_u32("tokenizer.ggml.bos_token_id", 0)
        .meta_u32("tokenizer.ggml.eos_token_id", 0)
        .build();
    assert!(matches!(
        load_err(&missing),
        TokenizerError::UnsupportedPreTokenizer(name) if name == "default"
    ));
}

#[test]
fn mesclagem_por_rank_e_encadeada() {
    let tokenizer = load(&bpe_vocab().build());
    assert_eq!(tokenizer.encode("ab", false).expect("encode"), vec![2]);
    assert_eq!(
        tokenizer.encode("aba", false).expect("encode"),
        vec![6],
        "merge encadeado ab + a"
    );
    assert_eq!(
        tokenizer.encode("ba", false).expect("encode"),
        vec![1, 0],
        "sem merge b a"
    );
}

#[test]
fn espaco_inicial_e_prefixado_em_pedaco_proprio() {
    let tokenizer = load(&bpe_vocab().build());
    assert_eq!(
        tokenizer.encode(" a", false).expect("encode"),
        vec![4, 0],
        "o espaço vira o token Ġ e o texto seguinte é mesclado à parte"
    );
    assert_eq!(
        tokenizer.encode("a b", false).expect("encode"),
        vec![0, 4, 1]
    );
}

#[test]
fn fallback_de_byte_usa_alfabeto_gpt2() {
    let tokenizer = load(&bpe_vocab().build());
    // "ab" já é token; "ac" não tem merge nem token "ac", mas "c" é token.
    assert_eq!(tokenizer.encode("ac", false).expect("encode"), vec![0, 3]);
}
