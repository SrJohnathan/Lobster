//! Testes de comportamento do tokenizer usando o vocabulário de referência.

use std::path::{Path, PathBuf};

use lobster_llm_gguf::GgufFile;
use lobster_llm_tokenizer::{TokenType, Tokenizer};

/// Carrega o tokenizer do fixture SPM do llama.cpp.
fn fixture_tokenizer() -> Tokenizer {
    let path: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/llama-spm/ggml-vocab-llama-spm.gguf");
    let gguf = GgufFile::open(path).expect("abrir fixture");
    Tokenizer::from_gguf(&gguf).expect("carregar tokenizer")
}

#[test]
fn add_special_inclui_bos() {
    let tokenizer = fixture_tokenizer();
    let mut expected = vec![1u32];
    expected.extend(tokenizer.encode("Hello world", false).expect("encode"));
    assert_eq!(
        tokenizer.encode("Hello world", true).expect("encode"),
        expected
    );
}

#[test]
fn texto_vazio_respeita_add_special() {
    let tokenizer = fixture_tokenizer();
    assert_eq!(
        tokenizer.encode("", false).expect("encode"),
        Vec::<u32>::new()
    );
    assert_eq!(tokenizer.encode("", true).expect("encode"), vec![1]);
}

#[test]
fn roundtrip_de_decodificacao() {
    let tokenizer = fixture_tokenizer();
    for text in [
        "Hello world",
        "Olá, mundo!",
        "🦙",
        "a\tb\nc",
        "  espaços   múltiplos ",
        "日本語とemoji 😁",
    ] {
        let ids = tokenizer.encode(text, false).expect("encode");
        assert_eq!(
            tokenizer.decode(&ids).expect("decode"),
            text,
            "texto {text:?}"
        );
    }
}

#[test]
fn encode_with_special_reconhece_tokens_de_controle() {
    let tokenizer = fixture_tokenizer();
    assert_eq!(
        tokenizer.encode_with_special("<s>", false).expect("encode"),
        vec![1]
    );
    assert_ne!(tokenizer.encode("<s>", false).expect("encode"), vec![1]);

    let ids = tokenizer
        .encode_with_special("<s>hello", false)
        .expect("encode");
    assert_eq!(ids.first().copied(), Some(1));
    assert!(ids.len() > 1);
}

#[test]
fn decode_ignora_controle_desconhecido_e_bos() {
    let tokenizer = fixture_tokenizer();
    assert_eq!(tokenizer.decode(&[1]).expect("decode"), "");
    assert_eq!(tokenizer.decode(&[1, 2]).expect("decode"), "");
    assert_eq!(tokenizer.decode(&[0]).expect("decode"), "");
}

#[test]
fn acessores_de_tokens() {
    let tokenizer = fixture_tokenizer();
    assert_eq!(tokenizer.token_text(0), Some("<unk>"));
    assert_eq!(tokenizer.token_text(1), Some("<s>"));
    assert_eq!(tokenizer.token_type(0), Some(TokenType::Unknown));
    assert_eq!(tokenizer.token_type(1), Some(TokenType::Control));
    assert!(tokenizer.token_score(0).is_some());
    assert_eq!(tokenizer.token_text(999_999), None);
    assert_eq!(tokenizer.token_type(999_999), None);
}
