//! Testes do runtime: carregamento, sessões, forward e geração greedy.

mod common;

use common::{Builder, N_EMBD, N_HEADS, N_KV_HEADS, N_LAYERS, N_VOCAB, tiny_gguf, write_temp};
use lobster_llm_models::ModelError;
use lobster_llm_runtime::{Runtime, RuntimeError};

#[test]
fn carrega_forward_e_logits() {
    let bytes = tiny_gguf();
    let file = write_temp(&bytes);
    let runtime = Runtime::open(file.path()).expect("abrir runtime");
    let config = runtime.config();
    assert_eq!(config.n_vocab, N_VOCAB);
    assert_eq!(config.n_embd, N_EMBD);
    assert_eq!(config.n_layers, N_LAYERS);
    assert_eq!(config.n_heads, N_HEADS);
    assert_eq!(config.n_kv_heads, N_KV_HEADS);

    let mut session = runtime.new_session(4).expect("criar sessão");
    assert!(session.is_empty());
    assert_eq!(session.capacity(), 4);
    runtime
        .forward(&mut session, &[0, 1, 2])
        .expect("forward do prompt");
    assert_eq!(session.len(), 3);
    assert!(!session.is_empty());

    let logits = session.logits_values();
    assert_eq!(logits.len(), N_VOCAB);
    assert!(logits.iter().all(|value| value.is_finite()));
    assert_eq!(logits, session.logits().as_f32().expect("logits F32"));

    session.reset();
    assert!(session.is_empty());
    assert_eq!(session.len(), 0);
}

#[test]
fn greedy_e_deterministico() {
    let bytes = tiny_gguf();
    let file = write_temp(&bytes);
    let runtime = Runtime::open(file.path()).expect("abrir runtime");
    let mut session = runtime.new_session(8).expect("criar sessão");

    let next = runtime
        .greedy_next(&mut session, &[1, 2])
        .expect("greedy_next");
    let logits = session.logits_values();
    let expected = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index as u32)
        .expect("logits não vazios");
    assert_eq!(next, expected);
    assert_eq!(session.len(), 2);

    session.reset();
    let first = runtime
        .generate_greedy(&mut session, &[1, 2], 3)
        .expect("gerar tokens");
    assert_eq!(first.len(), 3);
    assert_eq!(first[0], next);
    // O prompt e os tokens gerados, exceto o último, passam pelo cache.
    assert_eq!(session.len(), 2 + 3 - 1);

    session.reset();
    let second = runtime
        .generate_greedy(&mut session, &[1, 2], 3)
        .expect("gerar novamente");
    assert_eq!(first, second);

    session.reset();
    let empty = runtime
        .generate_greedy(&mut session, &[1, 2], 0)
        .expect("sem tokens novos");
    assert!(empty.is_empty());
    assert_eq!(session.len(), 2);
}

#[test]
fn runtime_com_threads_configuradas() {
    let bytes = tiny_gguf();
    let file = write_temp(&bytes);
    let single = Runtime::open(file.path()).expect("runtime single");
    let parallel = Runtime::open_with_threads(file.path(), 2).expect("runtime 2 threads");
    let mut single_session = single.new_session(4).expect("sessão");
    let mut parallel_session = parallel.new_session(4).expect("sessão");
    let tokens = [0u32, 1, 2];
    single
        .forward(&mut single_session, &tokens)
        .expect("forward single");
    parallel
        .forward(&mut parallel_session, &tokens)
        .expect("forward paralelo");
    assert_eq!(
        single_session.logits_values(),
        parallel_session.logits_values()
    );
}

#[test]
fn erros_de_carregamento_e_execucao() {
    let missing = std::env::temp_dir().join("lobster-modelo-inexistente.gguf");
    let err = Runtime::open(&missing).expect_err("arquivo ausente");
    assert!(matches!(err, RuntimeError::Gguf(_)));

    let unsupported = Builder::new()
        .meta_str("general.architecture", "qwen2")
        .build();
    let file = write_temp(&unsupported);
    let err = Runtime::open(file.path()).expect_err("arquitetura não suportada");
    assert!(matches!(
        err,
        RuntimeError::Model(ModelError::UnsupportedArchitecture(arch)) if arch == "qwen2"
    ));

    let bytes = tiny_gguf();
    let file = write_temp(&bytes);
    let runtime = Runtime::open(file.path()).expect("abrir runtime");
    let mut session = runtime.new_session(2).expect("criar sessão");

    let err = runtime
        .forward(&mut session, &[])
        .expect_err("prompt vazio");
    assert!(matches!(err, RuntimeError::Model(ModelError::EmptyPrompt)));

    let err = runtime
        .forward(&mut session, &[N_VOCAB as u32])
        .expect_err("token inválido");
    assert!(matches!(
        err,
        RuntimeError::Model(ModelError::TokenOutOfRange { .. })
    ));
    assert_eq!(session.len(), 0);

    let err = runtime
        .forward(&mut session, &[0, 1, 2])
        .expect_err("capacidade excedida");
    assert!(matches!(
        err,
        RuntimeError::Model(ModelError::ContextLengthExceeded { capacity: 2 })
    ));
    assert_eq!(session.len(), 0);

    runtime
        .forward(&mut session, &[0, 1])
        .expect("cabe no cache");
    let err = runtime
        .greedy_next(&mut session, &[2])
        .expect_err("cache cheio");
    assert!(matches!(
        err,
        RuntimeError::Model(ModelError::ContextLengthExceeded { capacity: 2 })
    ));

    session.reset();
    let err = runtime
        .generate_greedy(&mut session, &[], 1)
        .expect_err("prompt vazio");
    assert!(matches!(err, RuntimeError::Model(ModelError::EmptyPrompt)));
}
