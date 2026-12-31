//! Teste opt-in do caminho híbrido (Vulkan + tronco CPU) no Qwen4 real.
//!
//! Verifica o critério de paridade da seção 6 de `docs/qwen4-moe.md`: top-1
//! igual em ≥ 90% das posições, conjunto de top-4 igual em 100% e toda troca
//! de top-1 com margem menor que 1,0 logit. Desde a F3 o cache usa KV q4_0 no
//! host e no dispositivo (camadas QSA no plano); o teste de 128k confere que a
//! memória do dispositivo cabe nos 8 GB.
//!
//! Requer `LOBSTER_QWEN4_SHARD1` e GPU Vulkan; execute com
//! `LOBSTER_QWEN4_SHARD1=<shard1> cargo test -p lobster-llm-models --release --test qwen4_hybrid_real -- --ignored --nocapture`.

use std::path::PathBuf;

use lobster_core_cpu::CpuBackend;
use lobster_core_vulkan::VulkanBackend;
use lobster_llm_gguf::GgufSet;
use lobster_llm_models::KvCacheDtype;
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
    let mut cache_hib =
        Qwen4Cache::new_with_dtypes(&config, 64, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
            .expect("cache híbrido");
    let mut cache_cpu =
        Qwen4Cache::new_with_dtypes(&config, 64, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
            .expect("cache CPU");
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

#[test]
#[ignore = "requer os dois shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn contexto_de_128k_cabe_no_dispositivo() {
    let set = GgufSet::open(shard1_path()).expect("abrir os shards");
    let model = Qwen4Model::from_gguf(&set).expect("carregar o modelo");
    let config = model.config().clone();
    let n_embd = config.n_embd;
    let cpu = CpuBackend::with_threads(4).expect("backend CPU");
    let gpu = VulkanBackend::new().expect("backend Vulkan");
    model.preload_hybrid(&cpu, &gpu).expect("pré-carga híbrida");

    let capacity = 131_072usize;
    let mut cache =
        Qwen4Cache::new_with_dtypes(&config, capacity, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
            .expect("cache q4_0 de 128k");
    // Dois tokens de prefill no CPU e um passo de decode no plano: o passo
    // aloca o estado QSA persistente das 10 camadas na capacidade de 128k.
    let prompt = [1u32, 2];
    let oculto = model
        .forward_tokens_hybrid(&cpu, &gpu, &prompt, &mut cache)
        .expect("prefill curto");
    let logits = model
        .logits(&cpu, ultimo_oculto(&oculto, n_embd))
        .expect("logits");
    let token = argmax(&logits) as u32;
    model
        .forward_tokens_hybrid(&cpu, &gpu, &[token], &mut cache)
        .expect("decode no plano");
    let metrics = gpu.metrics();
    println!(
        "128k: dispositivo {:.0} MiB | pico {:.0} MiB | pesos {:.0} MiB | buffers {} | despachos {}",
        metrics.device_memory_bytes as f64 / 1048576.0,
        metrics.peak_device_memory_bytes as f64 / 1048576.0,
        metrics.weight_cache_bytes as f64 / 1048576.0,
        metrics.buffers_allocated,
        metrics.dispatches,
    );
    assert_eq!(cache.len(), prompt.len() + 1);
    // Critério da F3: o pico de memória do dispositivo (pesos residentes,
    // estado QSA de 128k e buffers de trabalho) cabe nos 8 GB da placa.
    let oito_gib = 8u64 * 1024 * 1024 * 1024;
    assert!(
        metrics.peak_device_memory_bytes < oito_gib,
        "pico de memória do dispositivo {:.0} MiB excede 8 GiB",
        metrics.peak_device_memory_bytes as f64 / 1048576.0
    );
}

#[test]
#[ignore = "requer os dois shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn prefill_em_lote_depois_do_decode_bate_com_cpu() {
    let set = GgufSet::open(shard1_path()).expect("abrir os shards");
    let model = Qwen4Model::from_gguf(&set).expect("carregar o modelo");
    let config = model.config().clone();
    let n_embd = config.n_embd;
    let cpu = CpuBackend::with_threads(4).expect("backend CPU");
    let gpu = VulkanBackend::new().expect("backend Vulkan");
    model.preload_hybrid(&cpu, &gpu).expect("pré-carga híbrida");

    let prompt: Vec<u32> = (0..8u32)
        .map(|i| (i * 7 + 1) % config.n_vocab as u32)
        .collect();
    let mut cache_hib =
        Qwen4Cache::new_with_dtypes(&config, 64, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
            .expect("cache híbrido");
    let mut cache_cpu =
        Qwen4Cache::new_with_dtypes(&config, 64, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
            .expect("cache CPU");
    let oculto_hib = model
        .forward_tokens_hybrid(&cpu, &gpu, &prompt, &mut cache_hib)
        .expect("prefill híbrido");
    let oculto_cpu = model
        .forward_tokens(&cpu, &prompt, &mut cache_cpu)
        .expect("prefill CPU");
    assert_eq!(oculto_hib, oculto_cpu, "prefill em lote no CPU");

    // Decode pelo plano: o estado recorrente e o KV q4_0 passam a existir só
    // no dispositivo.
    let logits = model
        .logits(&cpu, ultimo_oculto(&oculto_cpu, n_embd))
        .expect("logits do prefill");
    let token = argmax(&logits) as u32;
    let passo_hib = model
        .forward_tokens_hybrid(&cpu, &gpu, &[token], &mut cache_hib)
        .expect("decode híbrido");
    let passo_cpu = model
        .forward_tokens(&cpu, &[token], &mut cache_cpu)
        .expect("decode CPU");
    for (index, (a, b)) in passo_hib.iter().zip(&passo_cpu).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "decode divergente na posição {index}: {a} vs {b}"
        );
    }

    // Lote de prefill no caminho híbrido depois do decode: traz o estado do
    // dispositivo ao host e roda o lote no CPU, como em um novo turno.
    let lote: Vec<u32> = [9u32, 10, 11, 12]
        .into_iter()
        .map(|i| i % config.n_vocab as u32)
        .collect();
    let lote_hib = model
        .forward_tokens_hybrid(&cpu, &gpu, &lote, &mut cache_hib)
        .expect("prefill em lote depois do decode");
    let lote_cpu = model
        .forward_tokens(&cpu, &lote, &mut cache_cpu)
        .expect("prefill em lote CPU");
    assert_eq!(lote_hib.len(), lote_cpu.len());
    for (index, (a, b)) in lote_hib.iter().zip(&lote_cpu).enumerate() {
        let tolerance = 2e-4 * (1.0 + b.abs());
        assert!(
            (a - b).abs() <= tolerance,
            "lote divergente na posição {index}: {a} vs {b}"
        );
    }
    assert_eq!(cache_hib.len(), cache_cpu.len());
}

#[test]
#[ignore = "requer os dois shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn prefill_parcial_em_contexto_longo_reaproveita_prefixo() {
    let set = GgufSet::open(shard1_path()).expect("abrir os shards");
    let model = Qwen4Model::from_gguf(&set).expect("carregar o modelo");
    let config = model.config().clone();
    let n_embd = config.n_embd;
    let cpu = CpuBackend::with_threads(4).expect("backend CPU");
    let gpu = VulkanBackend::new().expect("backend Vulkan");
    model.preload_hybrid(&cpu, &gpu).expect("pré-carga híbrida");

    let prefixo = std::env::var("LOBSTER_QWEN4_PARTIAL_TOKENS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(4096);
    let sufixo = 4usize;
    let capacidade = 131_072usize;
    assert!(prefixo + sufixo <= capacidade);
    let tokens: Vec<u32> = (0..prefixo + sufixo)
        .map(|i| ((i * 37 + 1) % config.n_vocab) as u32)
        .collect();
    let (prefixo_tokens, sufixo_tokens) = tokens.split_at(prefixo);

    let mut cache_ref =
        Qwen4Cache::new_with_dtypes(&config, capacidade, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
            .expect("cache referência");
    let ref_oculto = model
        .forward_tokens_hybrid(&cpu, &gpu, &tokens, &mut cache_ref)
        .expect("prefill completo de referência");

    let mut cache =
        Qwen4Cache::new_with_dtypes(&config, capacidade, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
            .expect("cache reutilizável");
    let prefixo_oculto = model
        .forward_tokens_hybrid(&cpu, &gpu, prefixo_tokens, &mut cache)
        .expect("prefill do prefixo");
    let snapshot = cache.snapshot_recurrent();
    assert_eq!(cache.len(), prefixo);
    let logits = model
        .logits(&cpu, ultimo_oculto(&prefixo_oculto, n_embd))
        .expect("logits do prefixo");
    let mut token = argmax(&logits) as u32;
    // Simula a geração do primeiro turno no plano (estado só no dispositivo).
    for _ in 0..3 {
        let oculto = model
            .forward_tokens_hybrid(&cpu, &gpu, &[token], &mut cache)
            .expect("decode do primeiro turno");
        let logits = model
            .logits(&gpu, ultimo_oculto(&oculto, n_embd))
            .expect("logits do decode");
        token = argmax(&logits) as u32;
    }
    cache
        .restore_recurrent(&snapshot, prefixo)
        .expect("restaurar o prefixo");
    assert_eq!(cache.len(), prefixo);
    let sufixo_oculto = model
        .forward_tokens_hybrid(&cpu, &gpu, sufixo_tokens, &mut cache)
        .expect("prefill do sufixo");
    assert_eq!(cache.len(), tokens.len());
    let esperado = &ref_oculto[prefixo * n_embd..];
    assert_eq!(sufixo_oculto.len(), esperado.len());
    for (index, (a, b)) in sufixo_oculto.iter().zip(esperado).enumerate() {
        let tolerance = 2e-4 * (1.0 + b.abs());
        assert!(
            (a - b).abs() <= tolerance,
            "sufixo divergente na posição {index}: {a} vs {b}"
        );
    }
    let m = gpu.metrics();
    println!(
        "prefill parcial: {prefixo}+{sufixo} tokens | capacidade {capacidade} | dispositivo {:.0} MiB | pico {:.0} MiB",
        m.device_memory_bytes as f64 / 1048576.0,
        m.peak_device_memory_bytes as f64 / 1048576.0,
    );
}
