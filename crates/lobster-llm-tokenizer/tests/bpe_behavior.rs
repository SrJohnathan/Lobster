//! Testes de comportamento do tokenizer BPE com as fixtures do llama.cpp.

use std::path::{Path, PathBuf};

use lobster_llm_gguf::GgufFile;
use lobster_llm_tokenizer::{TokenType, Tokenizer};

/// Carrega o tokenizer de uma fixture BPE.
fn fixture_tokenizer(name: &str) -> Tokenizer {
    let path: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
        .join(format!("ggml-vocab-{name}.gguf"));
    let gguf = GgufFile::open(path).expect("abrir fixture");
    Tokenizer::from_gguf(&gguf).expect("carregar tokenizer")
}

#[test]
fn roundtrip_de_decodificacao_bpe() {
    for name in ["gpt-2", "llama-bpe", "qwen2"] {
        let tokenizer = fixture_tokenizer(name);
        for text in [
            "Hello world",
            "Olá, mundo!",
            "🦙",
            "a\tb\nc",
            "  espaços   múltiplos ",
            "日本語とemoji 😁",
            "def f(x): return x * 2",
        ] {
            let ids = tokenizer.encode(text, false).expect("encode");
            assert_eq!(
                tokenizer.decode(&ids).expect("decode"),
                text,
                "fixture {name}, texto {text:?}"
            );
        }
    }
}

#[test]
fn add_special_segue_padroes_do_modelo() {
    let gpt2 = fixture_tokenizer("gpt-2");
    assert_eq!(
        gpt2.encode("Hello", true).expect("encode"),
        gpt2.encode("Hello", false).expect("encode"),
        "GPT-2 não adiciona BOS/EOS por padrão"
    );

    let llama_bpe = fixture_tokenizer("llama-bpe");
    let ids = llama_bpe.encode("Hello", true).expect("encode");
    assert_eq!(ids.first().copied(), Some(128_000));
    assert_eq!(
        llama_bpe.encode("Hello", false).expect("encode"),
        ids[1..],
        "apenas o BOS é adicionado"
    );
}

#[test]
fn decode_ignora_tokens_de_controle() {
    let gpt2 = fixture_tokenizer("gpt-2");
    assert_eq!(gpt2.decode(&[50_256]).expect("decode"), "");
    assert_eq!(gpt2.token_text(50_256), Some("<|endoftext|>"));
    assert_eq!(gpt2.token_type(50_256), Some(TokenType::Control));
    assert!(gpt2.decode(&[50_257]).is_err());
}

#[test]
fn decode_preservando_controle_mantem_marcadores_do_chat() {
    let qwen2 = fixture_tokenizer("qwen2");
    let im_start = qwen2
        .encode_with_special("<|im_start|>", false)
        .expect("encode");
    let im_end = qwen2
        .encode_with_special("<|im_end|>", false)
        .expect("encode");
    let oi = qwen2.encode("Oi", false).expect("encode");
    let mut ids = im_start.clone();
    ids.extend_from_slice(&oi);
    ids.extend_from_slice(&im_end);
    assert_eq!(qwen2.decode(&ids).expect("decode"), "Oi");
    assert_eq!(
        qwen2.decode_preserving_special(&ids).expect("decode"),
        "<|im_start|>Oi<|im_end|>"
    );
}

#[test]
fn encode_with_special_reconhece_token_de_controle() {
    let gpt2 = fixture_tokenizer("gpt-2");
    assert_eq!(
        gpt2.encode_with_special("<|endoftext|>", false)
            .expect("encode"),
        vec![50_256]
    );
    assert_ne!(
        gpt2.encode("<|endoftext|>", false).expect("encode"),
        vec![50_256]
    );
}

#[test]
fn metadados_das_fixtures_bpe() {
    let gpt2 = fixture_tokenizer("gpt-2");
    assert_eq!(gpt2.vocab_size(), 50_257);
    assert_eq!(gpt2.bos_token_id(), Some(50_256));
    assert_eq!(gpt2.eos_token_id(), Some(50_256));
    assert_eq!(gpt2.unk_token_id(), None);
    assert_eq!(gpt2.pad_token_id(), None);

    let llama_bpe = fixture_tokenizer("llama-bpe");
    assert_eq!(llama_bpe.vocab_size(), 128_256);
    assert_eq!(llama_bpe.bos_token_id(), Some(128_000));
    assert_eq!(llama_bpe.eos_token_id(), Some(128_001));

    let qwen2 = fixture_tokenizer("qwen2");
    assert_eq!(qwen2.vocab_size(), 151_936);
    assert_eq!(qwen2.pad_token_id(), Some(151_643));
}

#[test]
fn eog_inclui_fim_de_turno_chatml() {
    // Qwen declara <|endoftext|> (151643) como EOS/pad, mas quem encerra
    // o turno ChatML é <|im_end|> (151645): os dois precisam parar a
    // geração, senão o modelo continua depois da resposta.
    let qwen2 = fixture_tokenizer("qwen2");
    let eog = qwen2.eog_token_ids();
    assert!(eog.contains(&151_643), "eog sem endoftext: {eog:?}");
    assert!(eog.contains(&151_645), "eog sem im_end: {eog:?}");
}
