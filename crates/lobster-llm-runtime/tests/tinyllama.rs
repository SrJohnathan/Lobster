//! Teste opt-in de inferência com o TinyLlama real (Q4_K_M).
//!
//! Requer `vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`; execute de preferência
//! em release:
//! `cargo test --release -p lobster-llm-runtime --test tinyllama -- --ignored --nocapture`

use std::path::PathBuf;

use lobster_llm_gguf::GgufFile;
use lobster_llm_runtime::Runtime;
use lobster_llm_tokenizer::Tokenizer;

/// Caminho do TinyLlama versionado localmente em `vendor/`.
fn tinyllama_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")
}

/// Escolhe o maior logit finito, mantendo o menor índice em empates.
fn argmax(logits: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (index, &value) in logits.iter().enumerate() {
        if value.is_finite() && value > best.1 {
            best = (index, value);
        }
    }
    best.0 as u32
}

#[test]
#[ignore = "requer vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"]
fn greedy_com_tinyllama_real() {
    let path = tinyllama_path();
    let gguf = GgufFile::open(&path).expect("abrir TinyLlama");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer do TinyLlama");
    let runtime = Runtime::from_gguf(&gguf).expect("carregar TinyLlama");

    let prompt = "The capital of France is";
    let ids = tokenizer.encode(prompt, true).expect("codificar prompt");
    assert!(!ids.is_empty());

    let mut session = runtime.new_session(64).expect("criar sessão");
    runtime
        .forward(&mut session, &ids)
        .expect("forward do prompt");
    let logits = session.logits_values();
    assert_eq!(logits.len(), 32000);
    assert!(logits.iter().all(|value| value.is_finite()));
    let expected_next = argmax(logits);

    let mut generate_session = runtime.new_session(64).expect("criar sessão");
    let generated = runtime
        .generate_greedy(&mut generate_session, &ids, 8)
        .expect("gerar tokens");
    assert_eq!(generated.len(), 8);
    assert_eq!(
        generated[0], expected_next,
        "primeiro token greedy deve ser o argmax dos logits do prompt"
    );
    let text = tokenizer.decode(&generated).expect("decodificar saída");
    println!("prompt={prompt:?} ids={ids:?}");
    println!("gerado={generated:?} texto={text:?}");
    // Referência do llama.cpp (`llama-completion --temp 0`, prompt sem template
    // de conversa): " Paris.\r\n\r\n2. B." — mesma sequência de tokens.
    assert_eq!(
        generated,
        vec![3681, 29889, 13, 13, 29906, 29889, 350, 29889]
    );

    let mut again_session = runtime.new_session(64).expect("criar sessão");
    let again = runtime
        .generate_greedy(&mut again_session, &ids, 8)
        .expect("gerar novamente");
    assert_eq!(generated, again, "mesma entrada deve gerar a mesma saída");
}
