//! Teste opt-in do caminho híbrido (Vulkan + tronco CPU) no Qwen4 real.
//!
//! Verifica o critério de paridade da seção 6 de `docs/qwen4-moe.md`: top-1
//! igual em ≥ 90% das posições, conjunto de top-4 igual em 100% e toda troca
//! de top-1 com margem menor que 1,0 logit.
//!
//! Requer `LOBSTER_QWEN4_SHARD1` e GPU Vulkan; execute com
//! `LOBSTER_QWEN4_SHARD1=<shard1> cargo test -p lobster-llm-models --release --test qwen4_hybrid_real -- --ignored --nocapture`.

use std::path::PathBuf;

use lobster_core_cpu::CpuBackend;
use lobster_core_vulkan::VulkanBackend;
use lobster_llm_gguf::GgufSet;
use lobster_llm_models::qwen4::{Qwen4Cache, Qwen4Model};

// Caminho do primeiro shard indicado pela variável de ambiente.
fn shard1_path() -> PathBuf {
    std::env::var_os("LOBSTER_QWEN4_SHARD1")
        .map(PathBuf::from)
        .expect("defina LOBSTER_QWEN4_SHARD1 com o primeiro shard")
}

// Índice do maior valor finito (menor índice em empate).
fn argmax(values: &[f32]) -> usize {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (index, &value) in values.iter().enumerate() {
        if value.is_finite() && value > best.1 {
            best = (index, value);
        }
    }
    best.0
}

// Conjunto de top-4 (ordenado por índice) e margem top-1 − top-2.
fn top4_e_margem(logits: &[f32]) -> ([usize; 4], f32) {
    let mut ordem: Vec<usize> = (0..logits.len()).collect();
    ordem.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
    let mut top = [ordem[0], ordem[1], ordem[2], ordem[3]];
    top.sort_unstable();
    (top, logits[ordem[0]] - logits[ordem[1]])
}

// Último estado oculto (o do token atual) de um lote.
fn ultimo_oculto(hidden: &[f32], n_embd: usize) -> &[f32] {
    &hidden[hidden.len() - n_embd..]
}

#[test]
#[ignore = "requer os dois shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn hibrido_bate_com_cpu_no_qwen4_real() {
    let set = GgufSet::open(shard1_path()).expect("abrir os shards");
    let model = Qwen4Model::from_gguf(&set).expect("carregar o modelo");
    let config = model.config().clone();
    let n_embd = config.n_embd;
    let cpu = CpuBackend::with_threads(4).expect("backend CPU");
    let gpu = VulkanBackend::new().expect("backend Vulkan");
    model.preload_hybrid(&cpu, &gpu).expect("pré-carga híbrida");

    let prompt: Vec<u32> = (0..4u32)
        .map(|i| (i * 7 + 1) % config.n_vocab as u32)
        .collect();
    let mut cache_hib = Qwen4Cache::new(&config, 64).expect("cache híbrido");
    let mut cache_cpu = Qwen4Cache::new(&config, 64).expect("cache CPU");
    let oculto_hib = model
        .forward_tokens_hybrid(&cpu, &gpu, &prompt, &mut cache_hib)
        .expect("prefill híbrido");
    let oculto_cpu = model
        .forward_tokens(&cpu, &prompt, &mut cache_cpu)
        .expect("prefill CPU");
    assert_eq!(oculto_hib.len(), oculto_cpu.len());
    // O prefill em lote roda todo no CPU: precisa ser idêntico bit a bit.
    for (pos, (a, b)) in oculto_hib.iter().zip(&oculto_cpu).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "prefill divergente na posição {pos}: {a} vs {b}"
        );
    }

    let passos = 8usize;
    let mut top1_iguais = 0usize;
    let mut top4_iguais = 0usize;
    let mut trocas_margem = Vec::new();
    let logits_cpu = model
        .logits(&cpu, ultimo_oculto(&oculto_cpu, n_embd))
        .expect("logits CPU");
    let mut token = argmax(&logits_cpu);
    for passo in 0..passos {
        let h_hib = model
            .forward_tokens_hybrid(&cpu, &gpu, &[token as u32], &mut cache_hib)
            .expect("decode híbrido");
        let h_cpu = model
            .forward_tokens(&cpu, &[token as u32], &mut cache_cpu)
            .expect("decode CPU");
        // No runtime o caminho híbrido calcula os logits na GPU.
        let l_hib = model
            .logits(&gpu, ultimo_oculto(&h_hib, n_embd))
            .expect("logits GPU");
        let l_cpu = model
            .logits(&cpu, ultimo_oculto(&h_cpu, n_embd))
            .expect("logits CPU");
        let dif_oculto = h_hib
            .iter()
            .zip(&h_cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dif_logits = l_hib
            .iter()
            .zip(&l_cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("passo {passo}: dif oculto {dif_oculto:.3e} | dif logits {dif_logits:.3e}");
        let (top_hib, top_cpu) = (argmax(&l_hib), argmax(&l_cpu));
        let (t4_hib, margem_hib) = top4_e_margem(&l_hib);
        let (t4_cpu, margem_cpu) = top4_e_margem(&l_cpu);
        if top_hib == top_cpu {
            top1_iguais += 1;
        } else {
            trocas_margem.push((passo, margem_hib.min(margem_cpu)));
        }
        if t4_hib == t4_cpu {
            top4_iguais += 1;
        }
        token = top_cpu;
    }
    println!(
        "híbrido x cpu: top1 {top1_iguais}/{passos} | top4 {top4_iguais}/{passos} | trocas {trocas_margem:?}"
    );
    assert!(
        top1_iguais * 10 >= passos * 9,
        "top-1 igual em {top1_iguais}/{passos} posições (mínimo 90%)"
    );
    assert_eq!(top4_iguais, passos, "conjunto de top-4 divergiu");
    for (passo, margem) in trocas_margem {
        assert!(
            margem < 1.0,
            "troca de top-1 no passo {passo} com margem {margem}"
        );
    }
}
