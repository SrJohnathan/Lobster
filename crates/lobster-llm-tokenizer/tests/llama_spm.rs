//! Paridade do tokenizer SentencePiece com os vetores de referência do llama.cpp.
//!
//! Os casos vêm de `tests/fixtures/llama-spm/` (ver README na pasta de fixtures).

use std::fs;
use std::path::{Path, PathBuf};

use lobster_llm_gguf::GgufFile;
use lobster_llm_tokenizer::Tokenizer;

/// Separador usado pelo llama.cpp entre os textos de entrada.
const SEPARATOR: &str = "\n__ggml_vocab_test__\n";

/// Diretório das fixtures versionadas.
fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/llama-spm")
}

/// Lê os textos de entrada e os tokens esperados, no mesmo formato do teste do llama.cpp.
fn load_cases() -> Vec<(String, Vec<u32>)> {
    let dir = fixture_dir();
    let raw_inputs =
        fs::read_to_string(dir.join("ggml-vocab-llama-spm.gguf.inp")).expect("ler .inp");
    let raw_outputs =
        fs::read_to_string(dir.join("ggml-vocab-llama-spm.gguf.out")).expect("ler .out");

    let mut inputs = Vec::new();
    let mut position = 0;
    while position < raw_inputs.len() {
        match raw_inputs[position..].find(SEPARATOR) {
            Some(relative) => {
                inputs.push(raw_inputs[position..position + relative].to_owned());
                position += relative + SEPARATOR.len();
            }
            None => {
                inputs.push(raw_inputs[position..].to_owned());
                break;
            }
        }
    }

    let outputs: Vec<Vec<u32>> = raw_outputs
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|value| value.parse::<u32>().expect("id de token válido"))
                .collect()
        })
        .collect();

    assert_eq!(
        inputs.len(),
        outputs.len(),
        "quantidade de entradas e saídas de referência difere"
    );
    inputs.into_iter().zip(outputs).collect()
}

#[test]
fn tokens_iguais_aos_do_llama_cpp() {
    let gguf = GgufFile::open(fixture_dir().join("ggml-vocab-llama-spm.gguf"))
        .expect("abrir vocabulário de referência");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("carregar tokenizer");
    let cases = load_cases();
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
