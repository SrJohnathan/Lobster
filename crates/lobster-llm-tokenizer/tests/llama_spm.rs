//! Paridade do tokenizer SentencePiece com os vetores de referência do llama.cpp.
//!
//! Os casos vêm de `tests/fixtures/llama-spm/` (ver README na pasta de fixtures).

mod common;

use std::path::{Path, PathBuf};

use lobster_llm_gguf::GgufFile;
use lobster_llm_tokenizer::Tokenizer;

/// Diretório das fixtures versionadas.
fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/llama-spm")
}

#[test]
fn tokens_iguais_aos_do_llama_cpp() {
    let dir = fixture_dir();
    let gguf = GgufFile::open(dir.join("ggml-vocab-llama-spm.gguf"))
        .expect("abrir vocabulário de referência");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("carregar tokenizer");
    let cases = common::load_vocab_cases(&dir, "ggml-vocab-llama-spm.gguf");
    assert!(!cases.is_empty(), "fixture sem casos de teste");

    for (index, (text, expected)) in cases.iter().enumerate() {
        let actual = tokenizer
            .encode(text, false)
            .unwrap_or_else(|err| panic!("caso {index} falhou ao codificar: {err}"));
        assert_eq!(
            &actual, expected,
            "caso {index} divergiu do llama.cpp\n  texto: {text:?}\n  obtido: {actual:?}\n  esperado: {expected:?}"
        );
    }
}

#[test]
fn vocabulario_do_fixture_tem_metadados_esperados() {
    let gguf = GgufFile::open(fixture_dir().join("ggml-vocab-llama-spm.gguf"))
        .expect("abrir vocabulário de referência");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("carregar tokenizer");

    assert_eq!(tokenizer.vocab_size(), 32_000);
    assert_eq!(tokenizer.bos_token_id(), Some(1));
    assert_eq!(tokenizer.eos_token_id(), Some(2));
    assert_eq!(tokenizer.unk_token_id(), Some(0));
    assert_eq!(tokenizer.pad_token_id(), None);
    assert_eq!(tokenizer.token_text(1), Some("<s>"));
}
