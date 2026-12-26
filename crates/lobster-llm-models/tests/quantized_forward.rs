//! Testes de ponta a ponta do forward Llama com pesos quantizados.

mod common;

use common::builder::write_temp;
use common::quant_model::{N_VOCAB, QuantModel};
use common::quant_reference;
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{DType, Shape, Tensor};
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::LlamaModel;
use tempfile::NamedTempFile;

fn load(model: &QuantModel) -> (NamedTempFile, LlamaModel) {
    let bytes = model.to_gguf();
    let file = write_temp(&bytes);
    let gguf = GgufFile::open(file.path()).expect("abrir GGUF quantizado");
    let llama = LlamaModel::from_gguf(&gguf).expect("carregar modelo quantizado");
    (file, llama)
}

/// Tolerância relativa dos logits contra a referência F32.
///
/// Em `x86_64` com AVX2, Q4_K/Q6_K usam ativações Q8_K (como o llama.cpp) e
/// Q8_0 usa ativações Q8_0 (caminho inteiro, padrão salvo
/// `LOBSTER_Q8_0_INTEGER=0`); o erro de quantização se acumula pelas camadas.
/// Os demais formatos e CPUs sem AVX2 usam a decodificação F32 exata.
fn tolerance(dtype: DType) -> f32 {
    if matches!(dtype, DType::Q4_K | DType::Q5_K | DType::Q6_K) {
        return 0.03;
    }
    #[cfg(target_arch = "x86_64")]
    if dtype == DType::Q8_0
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && std::env::var_os("LOBSTER_Q8_0_INTEGER").as_deref() != Some(std::ffi::OsStr::new("0"))
    {
        return 0.03;
    }
    1e-4
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let limit = tolerance * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= limit,
            "{label}: logit {index} obtido {a}, esperado {e} (tolerância {limit})"
        );
    }
}

#[test]
fn forward_quantizado_bate_com_referencia() {
    for dtype in [
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_K,
        DType::Q5_K,
        DType::Q6_K,
    ] {
        let quant_model = QuantModel::new(dtype);
        let (_file, model) = load(&quant_model);
        let backend = CpuBackend::default();
        let mut cache = model.new_cache(8).expect("criar cache");
        let mut logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("alocar logits");
        let tokens = [1u32, 3, 0, 2];

        model
            .forward(&backend, &tokens, &mut cache, &mut logits)
            .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));

        assert_eq!(cache.len(), tokens.len());
        let expected = quant_reference::forward(&quant_model, &tokens);
        assert_close(
            logits.as_f32().expect("logits F32"),
            &expected,
            tolerance(dtype),
            dtype.as_str(),
        );
    }
}

#[test]
fn forward_com_formatos_mistos_bate_com_referencia() {
    let quant_model = QuantModel::mixed();
    let (_file, model) = load(&quant_model);
    let backend = CpuBackend::default();
    let mut cache = model.new_cache(8).expect("criar cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("alocar logits");
    let tokens = [0u32, 2, 1, 3, 3];

    model
        .forward(&backend, &tokens, &mut cache, &mut logits)
        .expect("forward misto");

    let expected = quant_reference::forward(&quant_model, &tokens);
    assert_close(
        logits.as_f32().expect("logits F32"),
        &expected,
        0.03,
        "misto",
    );
}

#[test]
fn forward_incremental_quantizado_equivale_ao_prompt() {
    let quant_model = QuantModel::new(DType::Q4_K);
    let (_file, model) = load(&quant_model);
    let backend = CpuBackend::default();
    let tokens = [2u32, 0, 3, 1];
    let mut cache = model.new_cache(8).expect("criar cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("alocar logits");

    for (position, &token) in tokens.iter().enumerate() {
        model
            .forward(&backend, &[token], &mut cache, &mut logits)
            .expect("forward incremental");
        assert_eq!(cache.len(), position + 1);
        let expected = quant_reference::forward(&quant_model, &tokens[..=position]);
        assert_close(
            logits.as_f32().expect("logits F32"),
            &expected,
            0.03,
            "incremental",
        );
    }
}

#[test]
fn reset_do_cache_com_pesos_quantizados_reproduz_logits() {
    let quant_model = QuantModel::new(DType::Q6_K);
    let (_file, model) = load(&quant_model);
    let backend = CpuBackend::default();
    let tokens = [3u32, 1, 2];
    let mut cache = model.new_cache(8).expect("criar cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("alocar logits");

    model
        .forward(&backend, &tokens, &mut cache, &mut logits)
        .expect("primeiro forward");
    let first = logits.to_f32();
    cache.reset();
    model
        .forward(&backend, &tokens, &mut cache, &mut logits)
        .expect("forward após reset");
    assert_eq!(first, logits.to_f32());
}
