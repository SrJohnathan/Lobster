//! Testes do runtime: carregamento, sessões, forward e geração greedy.

mod common;

use common::{Builder, N_EMBD, N_HEADS, N_KV_HEADS, N_LAYERS, N_VOCAB, tiny_gguf, write_temp};
use lobster_llm_models::ModelError;
use lobster_llm_runtime::{GenerationConfig, Runtime, RuntimeError, SamplingParams};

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
        .meta_str("general.architecture", "mistral")
        .build();
    let file = write_temp(&unsupported);
    let err = Runtime::open(file.path()).expect_err("arquitetura não suportada");
    assert!(matches!(
        err,
        RuntimeError::Model(ModelError::UnsupportedArchitecture(arch)) if arch == "mistral"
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

#[test]
fn generate_greedy_equivale_ao_caminho_greedy() {
    let bytes = tiny_gguf();
    let file = write_temp(&bytes);
    let runtime = Runtime::open(file.path()).expect("abrir runtime");
    let mut greedy_session = runtime.new_session(8).expect("sessão greedy");
    let mut session = runtime.new_session(8).expect("sessão");

    let expected = runtime
        .generate_greedy(&mut greedy_session, &[1, 2], 4)
        .expect("generate_greedy");
    let config = GenerationConfig::greedy(4, None);
    let mut streamed = Vec::new();
    let generated = runtime
        .generate(&mut session, &[1, 2], &config, |token| {
            streamed.push(token);
            true
        })
        .expect("generate");
    assert_eq!(generated, expected);
    assert_eq!(streamed, expected);
    assert_eq!(greedy_session.len(), session.len());
}

#[test]
fn generate_cancela_por_callback_e_para_no_eos() {
    let bytes = tiny_gguf();
    let file = write_temp(&bytes);
    let runtime = Runtime::open(file.path()).expect("abrir runtime");
    let mut session = runtime.new_session(8).expect("sessão");
    let config = GenerationConfig::greedy(4, None);
    let mut streamed = Vec::new();
    let generated = runtime
        .generate(&mut session, &[1, 2], &config, |token| {
            streamed.push(token);
            false
        })
        .expect("generate cancelado");
    assert_eq!(generated.len(), 1);
    assert_eq!(streamed.len(), 1);
    assert_eq!(session.len(), 2);

    let mut probe = runtime.new_session(8).expect("sessão sonda");
    let first = runtime
        .generate_greedy(&mut probe, &[1, 2], 1)
        .expect("primeiro token")[0];
    let mut eos_session = runtime.new_session(8).expect("sessão eos");
    let eos_config = GenerationConfig::greedy(4, Some(first));
    let mut eos_streamed = Vec::new();
    let eos_generated = runtime
        .generate(&mut eos_session, &[1, 2], &eos_config, |token| {
            eos_streamed.push(token);
            true
        })
        .expect("generate com eos");
    assert!(eos_generated.is_empty());
    assert!(eos_streamed.is_empty());
    assert_eq!(eos_session.len(), 2);
}

#[test]
fn generate_com_amostragem_e_deterministico_e_valida_parametros() {
    let bytes = tiny_gguf();
    let file = write_temp(&bytes);
    let runtime = Runtime::open(file.path()).expect("abrir runtime");
    let params = SamplingParams {
        temperature: 0.8,
        top_k: 4,
        top_p: 0.95,
        min_p: 0.0,
        repetition_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        repeat_last_n: 8,
        seed: 123,
    };
    let config = GenerationConfig {
        max_new_tokens: 5,
        sampling: params.clone(),
        eos_tokens: Vec::new(),
    };
    let mut first_session = runtime.new_session(16).expect("sessão");
    let first = runtime
        .generate(&mut first_session, &[1, 2], &config, |_| true)
        .expect("primeira geração");
    assert_eq!(first.len(), 5);
    assert!(first.iter().all(|&token| (token as usize) < N_VOCAB));

    let mut second_session = runtime.new_session(16).expect("sessão");
    let second = runtime
        .generate(&mut second_session, &[1, 2], &config, |_| true)
        .expect("segunda geração");
    assert_eq!(first, second);

    let invalid = GenerationConfig {
        max_new_tokens: 2,
        sampling: SamplingParams {
            temperature: -1.0,
            ..SamplingParams::default()
        },
        eos_tokens: Vec::new(),
    };
    let mut invalid_session = runtime.new_session(8).expect("sessão");
    assert!(matches!(
        runtime.generate(&mut invalid_session, &[1], &invalid, |_| true),
        Err(RuntimeError::InvalidSampling(_))
    ));

    let mut empty_session = runtime.new_session(8).expect("sessão");
    assert!(matches!(
        runtime.generate(&mut empty_session, &[], &config, |_| true),
        Err(RuntimeError::Model(ModelError::EmptyPrompt))
    ));
}
