//! Teste opt-in de paridade do plano residente do Gemma 4 contra o CPU.
//!
//! Usa o GGUF real do Gemma 4 em `LOBSTER_GEMMA4_PATH` (padrão
//! `E:/gemma-4-E2B-it-Q4_K_M.gguf`) e exige dispositivo Vulkan. Compara a
//! sequência greedy e os logits do último token em dois modos: decode de um
//! token e lote de prefill. Execute em release:
//! `cargo test --release -p lobster-llm-runtime --test gemma4_plan_parity -- --ignored --nocapture`

use std::path::PathBuf;

use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_core_vulkan::VulkanBackend;
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::Gemma4Model;

/// Tokens do prompt fixo (sem padding) e passos greedy comparados.
const PROMPT: [u32; 4] = [2, 450, 7483, 310];
const STEPS: usize = 8;
/// Cosseno mínimo entre os logits do Vulkan e do CPU.
///
/// O CPU quantiza as ativações em Q8_K nas projeções Q4_K/Q6_K (tolerância de
/// 0,02 por produto em `tests/quant.rs`); o Vulkan multiplica F32 já
/// desquantizado. Medido no Gemma 4 E2B real: cosseno 0,993–0,9998 em 8 passos
/// de decode. O plano residente reproduz o caminho host do Vulkan com os
/// mesmos logits.
const COSINE_MIN: f64 = 0.99;

/// Caminho do GGUF do Gemma 4; `None` quando o arquivo não está disponível.
fn gemma4_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("LOBSTER_GEMMA4_PATH") {
        let path = PathBuf::from(path);
        return path.exists().then_some(path);
    }
    let default = PathBuf::from("E:/gemma-4-E2B-it-Q4_K_M.gguf");
    default.exists().then_some(default)
}

// Dimensão do vocabulário pelo tensor de saída (dims do GGUF: [colunas, linhas]).
fn vocab_size(gguf: &GgufFile) -> usize {
    let tensor = gguf
        .tensor("output.weight")
        .or_else(|| gguf.tensor("token_embd.weight"))
        .expect("tensor de vocabulário");
    tensor.dims()[1] as usize
}

// Índice do maior valor (argmax), como o amostrador greedy.
fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, &value) in values.iter().enumerate() {
        if value > values[best] {
            best = index;
        }
    }
    best as u32
}

// Cosseno entre dois vetores de logits (1,0 = mesma direção).
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
        norm_a += f64::from(x) * f64::from(x);
        norm_b += f64::from(y) * f64::from(y);
    }
    dot / (norm_a.sqrt() * norm_b.sqrt()).max(f64::MIN_POSITIVE)
}

#[test]
#[ignore = "requer Gemma 4 E2B real e dispositivo Vulkan"]
fn plano_residente_concorda_com_cpu_em_token_e_lote() {
    let Some(path) = gemma4_path() else {
        eprintln!("Gemma 4 ausente; teste ignorado");
        return;
    };
    let gguf = GgufFile::open(&path).expect("abrir Gemma 4");
    let model = Gemma4Model::from_gguf(&gguf).expect("modelo Gemma 4");
    let cpu = CpuBackend::with_threads(6).expect("backend CPU");
    let vulkan = VulkanBackend::new().expect("Vulkan disponível");
    model.preload_weights(&vulkan).expect("pré-carga");
    let vocab = vocab_size(&gguf);

    // Decode de um token por vez: mesma sequência greedy e logits próximos.
    let mut cpu_cache = model.new_cache(64).expect("cache CPU");
    let mut gpu_cache = model.new_cache(64).expect("cache Vulkan");
    let mut next = PROMPT[PROMPT.len() - 1];
    let mut sequence = Vec::new();
    for step in 0..STEPS {
        // O primeiro passo reaproveita o prompt inteiro em lote nos dois caminhos.
        let tokens: &[u32] = if step == 0 { &PROMPT } else { &[next] };
        let mut cpu_logits = Tensor::zeros_f32(Shape::new(vec![vocab])).expect("logits CPU");
        let mut gpu_logits = Tensor::zeros_f32(Shape::new(vec![vocab])).expect("logits Vulkan");
        model
            .forward(&cpu, tokens, &mut cpu_cache, &mut cpu_logits)
            .expect("forward CPU");
        model
            .forward(&vulkan, tokens, &mut gpu_cache, &mut gpu_logits)
            .expect("forward Vulkan");
        let cpu_values = cpu_logits.as_f32().expect("logits F32");
        let gpu_values = gpu_logits.as_f32().expect("logits F32");
        let top_cpu = argmax(cpu_values);
        let top_gpu = argmax(gpu_values);
        let similarity = cosine(gpu_values, cpu_values);
        println!("passo {step}: top CPU {top_cpu}, top Vulkan {top_gpu}, cosseno {similarity:.6}");
        assert_eq!(top_cpu, top_gpu, "top-1 diverge no passo {step}");
        assert!(
            similarity > COSINE_MIN,
            "logits divergem no passo {step}: cosseno {similarity}"
        );
        next = top_cpu;
        sequence.push(next);
    }

    // Lote de prefill: mesma comparação sobre o prompt inteiro.
    let mut cpu_batch = model.new_cache(64).expect("cache CPU lote");
    let mut gpu_batch = model.new_cache(64).expect("cache Vulkan lote");
    let mut cpu_logits = Tensor::zeros_f32(Shape::new(vec![vocab])).expect("logits CPU lote");
    let mut gpu_logits = Tensor::zeros_f32(Shape::new(vec![vocab])).expect("logits Vulkan lote");
    model
        .forward(&cpu, &PROMPT, &mut cpu_batch, &mut cpu_logits)
        .expect("lote CPU");
    model
        .forward(&vulkan, &PROMPT, &mut gpu_batch, &mut gpu_logits)
        .expect("lote Vulkan");
    let cpu_values = cpu_logits.as_f32().expect("logits F32");
    let gpu_values = gpu_logits.as_f32().expect("logits F32");
    let similarity = cosine(gpu_values, cpu_values);
    println!(
        "lote: top CPU {}, top Vulkan {}, cosseno {similarity:.6}",
        argmax(cpu_values),
        argmax(gpu_values)
    );
    assert_eq!(
        argmax(cpu_values),
        argmax(gpu_values),
        "top-1 diverge no lote"
    );
    assert!(
        similarity > COSINE_MIN,
        "logits do lote divergem: cosseno {similarity}"
    );
    println!("sequência greedy: {sequence:?}");
}
