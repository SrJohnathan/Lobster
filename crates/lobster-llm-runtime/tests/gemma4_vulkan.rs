//! Teste opt-in do Vulkan com o Gemma 4 E2B real (Q4_K_M).
//!
//! Requer o GGUF do Gemma 4 em `LOBSTER_GEMMA4_PATH` (padrão
//! `E:/gemma-4-E2B-it-Q4_K_M.gguf`) e dispositivo Vulkan; execute em release:
//! `cargo test --release -p lobster-llm-runtime --test gemma4_vulkan -- --ignored --nocapture`

use std::path::PathBuf;
use std::time::Instant;

use lobster_core_tensor::{Shape, Tensor};
use lobster_core_vulkan::VulkanBackend;
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::Gemma4Model;

/// Caminho do GGUF do Gemma 4; `None` quando o arquivo não está disponível.
fn gemma4_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("LOBSTER_GEMMA4_PATH") {
        let path = PathBuf::from(path);
        return path.exists().then_some(path);
    }
    let default = PathBuf::from("E:/gemma-4-E2B-it-Q4_K_M.gguf");
    default.exists().then_some(default)
}

// Vocabulário pelo tensor de saída (ou embedding, quando o modelo não tem
// matriz de saída separada); no GGUF as dimensões vêm como [colunas, linhas].
fn vocab_size(gguf: &GgufFile) -> usize {
    let tensor = gguf
        .tensor("output.weight")
        .or_else(|| gguf.tensor("token_embd.weight"))
        .expect("tensor de vocabulário");
    let dims = tensor.dims();
    assert_eq!(dims.len(), 2, "tensor de vocabulário deve ser 2D");
    dims[1] as usize
}

#[test]
#[ignore = "requer Gemma 4 E2B real e dispositivo Vulkan"]
fn cache_vulkan_tem_cem_por_cento_de_acerto_no_decode() {
    if std::env::var_os("LOBSTER_VULKAN_CACHE_MB").is_some() {
        return;
    }
    let Some(path) = gemma4_path() else {
        eprintln!("Gemma 4 ausente; teste ignorado");
        return;
    };
    let gguf = GgufFile::open(&path).expect("abrir Gemma 4");
    let start = Instant::now();
    let model = Gemma4Model::from_gguf(&gguf).expect("modelo Gemma 4");
    let backend = VulkanBackend::new().expect("Vulkan disponível");
    model.preload_weights(&backend).expect("pré-carga");
    let load = start.elapsed();
    let preloaded = backend.metrics();
    assert!(
        preloaded.weight_cache_misses > 0,
        "pré-carga não enviou pesos"
    );
    assert_eq!(preloaded.weight_cache_evictions, 0, "LRU expulsou pesos");

    let mut cache = model.new_cache(64).expect("cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![vocab_size(&gguf)])).expect("logits");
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
        "load={load:?} hits={} misses={} evictions={} bytes={}",
        after.weight_cache_hits,
        after.weight_cache_misses,
        after.weight_cache_evictions,
        after.weight_cache_bytes
    );
}
