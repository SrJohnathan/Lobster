//! Teste opt-in do tokenizer com o modelo real TinyLlama em `vendor/`.
//!
//! Execute com:
//! `cargo test -p lobster-llm-tokenizer --test tinyllama -- --ignored`

use std::path::{Path, PathBuf};

use lobster_llm_gguf::GgufFile;
use lobster_llm_tokenizer::Tokenizer;

/// Caminho do modelo: `LOBSTER_TEST_GGUF` ou o TinyLlama em `vendor/`.
fn model_path() -> PathBuf {
    if let Some(path) = std::env::var_os("LOBSTER_TEST_GGUF") {
        return PathBuf::from(path);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")
}

#[test]
#[ignore = "requer o GGUF TinyLlama em vendor/ (não versionado)"]
fn tinyllama_tokenizer_codifica_e_decodifica() {
    let gguf = GgufFile::open(model_path()).expect("abrir TinyLlama");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("carregar tokenizer");

    assert_eq!(tokenizer.vocab_size(), 32_000);
    assert_eq!(tokenizer.bos_token_id(), Some(1));
    assert_eq!(tokenizer.eos_token_id(), Some(2));
    assert_eq!(tokenizer.unk_token_id(), Some(0));
    assert_eq!(tokenizer.pad_token_id(), Some(2));

    // "Hello" com prefixo de espaço deve formar um único token do vocabulário.
    let ids = tokenizer.encode("Hello", false).expect("encode Hello");
    assert_eq!(ids.len(), 1);
    assert_eq!(tokenizer.token_text(ids[0]), Some("▁Hello"));

    let with_bos = tokenizer
        .encode("Hello world", true)
        .expect("encode com BOS");
    assert_eq!(with_bos.first().copied(), Some(1));
    let without_bos = tokenizer
        .encode("Hello world", false)
        .expect("encode sem BOS");
    assert_eq!(&with_bos[1..], without_bos.as_slice());

    for text in [
        "Hello world",
        "Olá, mundo!",
        "TinyLlama 🦙",
        "  múltiplos   espaços ",
    ] {
        let ids = tokenizer.encode(text, false).expect("encode");
        assert_eq!(
            tokenizer.decode(&ids).expect("decode"),
            text,
            "texto {text:?}"
        );
    }

    let special = tokenizer
        .encode_with_special("<s>Hello", false)
        .expect("encode especial");
    assert_eq!(special.first().copied(), Some(1));
}
