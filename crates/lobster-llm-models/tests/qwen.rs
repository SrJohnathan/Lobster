//! Testes de ponta a ponta do forward Qwen2 com modelo sintético.

mod common;

use common::builder::write_temp;
use common::qwen::{N_VOCAB, TinyQwen, reference_forward};
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::{Architecture, LlamaModel};

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let limit = tolerance * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= limit,
            "logit {index}: obtido {a}, esperado {e} (limite {limit})"
        );
    }
}

fn load_qwen() -> (TinyQwen, LlamaModel) {
    let tiny = TinyQwen::new();
    let file = write_temp(&tiny.to_gguf());
    let gguf = GgufFile::open(file.path()).expect("abrir GGUF Qwen2 sintético");
    let model = LlamaModel::from_gguf(&gguf).expect("carregar Qwen2 sintético");
    (tiny, model)
}

#[test]
fn qwen2_logits_batem_com_referencia() {
    let (tiny, model) = load_qwen();
    assert_eq!(model.config().architecture, Architecture::Qwen2);
    assert!(model.config().has_qkv_bias());
    let backend = CpuBackend::default();
    let tokens = [1u32, 3, 5, 0];
    let mut cache = model.new_cache(8).expect("cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("logits");
    model
        .forward(&backend, &tokens, &mut cache, &mut logits)
        .expect("forward Qwen2");
    let expected = reference_forward(&tiny, &tokens);
    assert_close(logits.as_f32().expect("logits F32"), &expected, 1e-4);
}

#[test]
fn qwen2_lote_equivale_ao_incremental() {
    let (_tiny, model) = load_qwen();
    let backend = CpuBackend::default();
    let tokens = [2u32, 4, 1, 6, 0, 3];
    let mut batch_cache = model.new_cache(8).expect("cache");
    let mut batch_logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("logits");
    model
        .forward(&backend, &tokens, &mut batch_cache, &mut batch_logits)
        .expect("prefill em lote");

    let mut step_cache = model.new_cache(8).expect("cache");
    let mut step_logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("logits");
    for &token in &tokens {
        model
            .forward(&backend, &[token], &mut step_cache, &mut step_logits)
            .expect("passo incremental");
    }
    assert_eq!(batch_cache.len(), tokens.len());
    assert_close(
        batch_logits.as_f32().expect("logits F32"),
        step_logits.as_f32().expect("logits F32"),
        1e-4,
    );
}
