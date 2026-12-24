//! Paridade dos tokenizers BPE com os vetores de referência do llama.cpp.
//!
//! Cada fixture em `tests/fixtures/<nome>/` traz o vocabulário GGUF e os
//! arquivos `.inp`/`.out` gerados pelo `test-tokenizer-0` do llama.cpp.

mod common;

use std::path::{Path, PathBuf};

use lobster_llm_gguf::GgufFile;
use lobster_llm_tokenizer::Tokenizer;

/// Diretório de uma fixture versionada.
fn fixture_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Compara a codificação de todos os casos da fixture com os tokens esperados.
fn assert_parity(name: &str) {
    let dir = fixture_dir(name);
    let stem = format!("ggml-vocab-{name}.gguf");
    let gguf = GgufFile::open(dir.join(&stem)).expect("abrir vocabulário de referência");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("carregar tokenizer");
    let cases = common::load_vocab_cases(&dir, &stem);
    assert!(!cases.is_empty(), "fixture {name} sem casos de teste");

    for (index, (text, expected)) in cases.iter().enumerate() {
        let actual = tokenizer
            .encode(text, false)
            .unwrap_or_else(|err| panic!("fixture {name}, caso {index}: {err}"));
        assert_eq!(
            &actual, expected,
            "fixture {name}, caso {index} divergiu do llama.cpp\n  texto: {text:?}\n  obtido: {actual:?}\n  esperado: {expected:?}"
        );
    }
}

#[test]
fn paridade_gpt2() {
    assert_parity("gpt-2");
}

#[test]
fn paridade_llama_bpe() {
    assert_parity("llama-bpe");
}

#[test]
fn paridade_qwen2() {
    assert_parity("qwen2");
}

#[test]
fn paridade_mpt() {
    assert_parity("mpt");
}
