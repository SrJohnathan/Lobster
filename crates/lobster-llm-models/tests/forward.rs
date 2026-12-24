//! Testes de ponta a ponta do forward Llama com modelo sintético.

mod common;

use common::builder::write_temp;
use common::reference;
use common::tiny::{N_VOCAB, TinyModel};
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{DType, Shape, Tensor};
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::{KvCache, LlamaModel, ModelError};

/// Carrega o modelo sintético no tipo pedido, com ou sem `output.weight`.
fn load(dtype: DType, include_output: bool) -> (TinyModel, LlamaModel) {
    let tiny = TinyModel::new(dtype);
    let bytes = tiny.to_gguf(include_output);
    let file = write_temp(&bytes);
    let gguf = GgufFile::open(file.path()).expect("abrir GGUF sintético");
    let model = LlamaModel::from_gguf(&gguf).expect("carregar modelo sintético");
    (tiny, model)
}

/// Compara logits com a referência usando tolerância relativa/absoluta.
fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        let limit = tolerance * (1.0 + e.abs());
        assert!(
            diff <= limit,
            "logit {index}: obtido {a}, esperado {e} (diff {diff} > {limit})"
        );
    }
}

#[test]
fn logits_f32_batem_com_referencia() {
    let (tiny, model) = load(DType::F32, true);
    let backend = CpuBackend::default();
    let mut cache = model.new_cache(8).expect("criar cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("alocar logits");
    let tokens = [1u32, 5, 3, 0, 6];

    model
        .forward(&backend, &tokens, &mut cache, &mut logits)
        .expect("forward");

    assert_eq!(cache.len(), tokens.len());
    let expected = reference::forward(&tiny, &tokens);
    assert_close(logits.as_f32().expect("logits F32"), &expected, 1e-4);
}

#[test]
fn logits_f16_batem_com_referencia() {
    let (tiny, model) = load(DType::F16, true);
    let backend = CpuBackend::default();
    let mut cache = model.new_cache(8).expect("criar cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("alocar logits");
    let tokens = [4u32, 2, 2, 1];

    model
        .forward(&backend, &tokens, &mut cache, &mut logits)
        .expect("forward");

    let expected = reference::forward(&tiny, &tokens);
    assert_close(logits.as_f32().expect("logits F32"), &expected, 1e-4);
}

#[test]
fn forward_incremental_equivale_ao_prompt_completo() {
    let (tiny, model) = load(DType::F32, true);
    let backend = CpuBackend::default();
    let tokens = [3u32, 0, 5, 2];
    let mut full_cache = model.new_cache(8).expect("criar cache");
    let mut full_logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("alocar logits");
    model
        .forward(&backend, &tokens, &mut full_cache, &mut full_logits)
        .expect("forward completo");

    let mut cache = model.new_cache(8).expect("criar cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("alocar logits");
    for (position, &token) in tokens.iter().enumerate() {
        model
            .forward(&backend, &[token], &mut cache, &mut logits)
            .expect("forward incremental");
        assert_eq!(cache.len(), position + 1);
        let expected = reference::forward(&tiny, &tokens[..=position]);
        assert_close(logits.as_f32().expect("logits F32"), &expected, 1e-4);
    }
    assert_close(
        logits.as_f32().expect("logits F32"),
        full_logits.as_f32().expect("logits F32"),
        1e-6,
    );
}

#[test]
fn prefill_em_lotes_com_multiplos_chunks_equivale_ao_incremental() {
    let (_tiny, model) = load(DType::F32, true);
    let backend = CpuBackend::default();
    let tokens: Vec<u32> = (0..70u32).map(|i| (i * 3 + 1) % N_VOCAB as u32).collect();
    let mut prompt_cache = model.new_cache(80).expect("criar cache");
    let mut prompt_logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("logits");
    model
        .forward(&backend, &tokens, &mut prompt_cache, &mut prompt_logits)
        .expect("prefill em lote");
    assert_eq!(prompt_cache.len(), tokens.len());

    let mut step_cache = model.new_cache(80).expect("criar cache");
    let mut step_logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("logits");
    for &token in &tokens {
        model
            .forward(&backend, &[token], &mut step_cache, &mut step_logits)
            .expect("passo incremental");
    }
    assert_close(
        prompt_logits.as_f32().expect("logits F32"),
        step_logits.as_f32().expect("logits F32"),
        1e-4,
    );
}

#[test]
fn sem_output_weight_usa_token_embd() {
    let (tiny, model) = load(DType::F32, false);
    let backend = CpuBackend::default();
    let mut cache = model.new_cache(8).expect("criar cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("alocar logits");
    let tokens = [2u32, 6];

    model
        .forward(&backend, &tokens, &mut cache, &mut logits)
        .expect("forward");

    let actual = logits.as_f32().expect("logits F32");
    let expected = reference::forward_with(&tiny, &tokens, false);
    assert_close(actual, &expected, 1e-4);
    let with_output = reference::forward_with(&tiny, &tokens, true);
    let differs = actual
        .iter()
        .zip(with_output.iter())
        .any(|(a, b)| (a - b).abs() > 1e-3);
    assert!(differs, "fallback deveria diferir de output.weight");
}

#[test]
fn validacoes_de_forward_preservam_estado() {
    let (_, model) = load(DType::F32, true);
    let backend = CpuBackend::default();
    let mut cache = model.new_cache(2).expect("criar cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("alocar logits");

    let err = model.forward(&backend, &[], &mut cache, &mut logits);
    assert!(matches!(err, Err(ModelError::EmptyPrompt)));

    let err = model.forward(&backend, &[0, N_VOCAB as u32], &mut cache, &mut logits);
    assert!(matches!(
        err,
        Err(ModelError::TokenOutOfRange {
            token,
            vocab
        }) if token == N_VOCAB as u32 && vocab == N_VOCAB
    ));
    assert_eq!(cache.len(), 0);

    let err = model.forward(&backend, &[0, 1, 2], &mut cache, &mut logits);
    assert!(matches!(
        err,
        Err(ModelError::ContextLengthExceeded { capacity: 2 })
    ));
    assert_eq!(cache.len(), 0);
    assert!(
        logits
            .as_f32()
            .expect("logits F32")
            .iter()
            .all(|&v| v == 0.0)
    );

    let mut wrong_shape = Tensor::zeros_f32(Shape::new(vec![3])).expect("alocar logits");
    let err = model.forward(&backend, &[0], &mut cache, &mut wrong_shape);
    assert!(matches!(
        err,
        Err(ModelError::TensorShapeMismatch { name, .. }) if name == "logits"
    ));

    let mut other_config = model.config().clone();
    other_config.n_layers += 1;
    let mut wrong_cache = KvCache::new(&other_config, 4).expect("criar cache");
    let err = model.forward(&backend, &[0], &mut wrong_cache, &mut logits);
    assert!(matches!(err, Err(ModelError::CacheMismatch)));
    assert_eq!(wrong_cache.len(), 0);

    model
        .forward(&backend, &[0, 1], &mut cache, &mut logits)
        .expect("preencher cache");
    assert_eq!(cache.len(), 2);
    let err = model.forward(&backend, &[2], &mut cache, &mut logits);
    assert!(matches!(
        err,
        Err(ModelError::ContextLengthExceeded { capacity: 2 })
    ));
    assert_eq!(cache.len(), 2);
}

#[test]
fn reset_do_cache_reproduz_os_mesmos_logits() {
    let (_, model) = load(DType::F32, true);
    let backend = CpuBackend::default();
    let mut cache = model.new_cache(8).expect("criar cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("alocar logits");
    let tokens = [5u32, 1, 4];

    model
        .forward(&backend, &tokens, &mut cache, &mut logits)
        .expect("primeiro forward");
    let first = logits.to_f32();
    cache.reset();
    assert!(cache.is_empty());
    model
        .forward(&backend, &tokens, &mut cache, &mut logits)
        .expect("forward após reset");
    assert_eq!(first, logits.to_f32());
}
