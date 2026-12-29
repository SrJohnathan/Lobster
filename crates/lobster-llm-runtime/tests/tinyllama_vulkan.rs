//! Teste opt-in do Vulkan com o TinyLlama real (Q4_K_M).
//!
//! Requer `vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` e dispositivo Vulkan;
//! execute em release:
//! `cargo test --release -p lobster-llm-runtime --test tinyllama_vulkan -- --ignored --nocapture`

use std::path::PathBuf;

use lobster_core_tensor::{Shape, Tensor};
use lobster_core_vulkan::VulkanBackend;
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::LlamaModel;
use lobster_llm_runtime::{BackendKind, Runtime};
use lobster_llm_tokenizer::Tokenizer;

/// Caminho do TinyLlama versionado localmente em `vendor/`.
fn tinyllama_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")
}

/// Sequência greedy de referência no backend CPU.
fn generate(runtime: &Runtime, ids: &[u32], count: usize) -> Vec<u32> {
    let mut session = runtime.new_session(64).expect("sessão");
    runtime
        .generate_greedy(&mut session, ids, count)
        .expect("geração greedy")
}

#[test]
#[ignore = "requer TinyLlama real e dispositivo Vulkan"]
fn greedy_vulkan_bate_com_cpu() {
    let gguf = GgufFile::open(tinyllama_path()).expect("abrir TinyLlama");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let ids = tokenizer
        .encode("The capital of France is", true)
        .expect("codificar prompt");

    let cpu = Runtime::from_gguf_with_backend(&gguf, BackendKind::Cpu, 1).expect("runtime CPU");
    let vulkan = Runtime::from_gguf_with_backend(&gguf, BackendKind::Vulkan, 1)
        .expect("runtime Vulkan (dispositivo indisponível?)");

    let expected = generate(&cpu, &ids, 8);
    let actual = generate(&vulkan, &ids, 8);
    println!("CPU={expected:?} Vulkan={actual:?}");
    assert_eq!(actual, expected, "sequência greedy divergente no Vulkan");

    let mut cpu_session = cpu.new_session(64).expect("sessão CPU");
    let mut vk_session = vulkan.new_session(64).expect("sessão Vulkan");
    cpu.forward(&mut cpu_session, &ids).expect("forward CPU");
    vulkan
        .forward(&mut vk_session, &ids)
        .expect("forward Vulkan");
    let reference = cpu_session.logits_values();
    let candidate = vk_session.logits_values();
    assert_eq!(candidate.len(), reference.len());
    let mut max_abs = 0.0f32;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&a, &b) in candidate.iter().zip(reference.iter()) {
        assert!(a.is_finite(), "logit não finito no Vulkan");
        max_abs = max_abs.max((a - b).abs());
        dot += f64::from(a) * f64::from(b);
        norm_a += f64::from(a) * f64::from(a);
        norm_b += f64::from(b) * f64::from(b);
    }
    let cosine = dot / (norm_a.sqrt() * norm_b.sqrt()).max(1e-30);
    println!("max_abs={max_abs:.6} cosine={cosine:.8}");
    assert!(
        cosine > 0.9995,
        "cosseno baixo entre Vulkan e CPU: {cosine}"
    );
}

#[test]
#[ignore = "requer TinyLlama real e dispositivo Vulkan"]
fn cache_vulkan_tem_cem_por_cento_de_acerto_apos_precarga() {
    if std::env::var_os("LOBSTER_VULKAN_CACHE_MB").is_some() {
        return;
    }
    let gguf = GgufFile::open(tinyllama_path()).expect("abrir TinyLlama");
    let model = LlamaModel::from_gguf(&gguf).expect("modelo TinyLlama");
    let backend = VulkanBackend::new().expect("Vulkan disponível");
    model.preload_weights(&backend).expect("pré-carga");
    let preloaded = backend.metrics();
    assert!(
        preloaded.weight_cache_misses > 0,
        "pré-carga não enviou pesos"
    );
    assert_eq!(preloaded.weight_cache_evictions, 0, "LRU expulsou pesos");

    let mut cache = model.new_cache(64).expect("cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![model.config().n_vocab])).expect("logits");
    for token in [1u32, 450, 7483, 310, 3444, 338] {
        model
            .forward(&backend, &[token], &mut cache, &mut logits)
            .expect("forward decode");
    }
    let after = backend.metrics();
    assert_eq!(after.weight_cache_misses, preloaded.weight_cache_misses);
    assert_eq!(after.weight_cache_evictions, 0);
    assert!(
        after.weight_cache_hits > preloaded.weight_cache_hits,
        "forward não reutilizou o cache"
    );
    println!(
        "hits={} misses={} evictions={} bytes={}",
        after.weight_cache_hits,
        after.weight_cache_misses,
        after.weight_cache_evictions,
        after.weight_cache_bytes
    );
}
