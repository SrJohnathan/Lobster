//! Benchmark de decode do Qwen4 pelo caminho híbrido (F4 de `docs/qwen4-moe.md`).
//!
//! Mede o decode real: tronco híbrido (`forward_tokens_hybrid`) mais cabeça de
//! logits na GPU (`logits`), com o token seguinte escolhido por argmax. Cada
//! rodada usa um cache novo, com o prefill feito antes e fora da medição.
//!
//! Uso: `qwen4_decode_bench <shard1> [prompt] [passos] [threads] [ctx] [rodadas]`
//!
//! Saída: mediana [faixa] por rodada (ms/token e tok/s) e a mediana das
//! rodadas, além das medianas separadas do tronco e da cabeça.

use std::time::Instant;

use lobster_core_cpu::CpuBackend;
use lobster_core_vulkan::VulkanBackend;
use lobster_llm_gguf::GgufSet;
use lobster_llm_models::KvCacheDtype;
use lobster_llm_models::qwen4::{Qwen4Cache, Qwen4Model};

/// Mediana e (mínimo, máximo) de uma amostra em milissegundos.
fn mediana(mut valores: Vec<f64>) -> (f64, f64, f64) {
    valores.sort_by(|a, b| a.total_cmp(b));
    let n = valores.len();
    let mediana = if n % 2 == 1 {
        valores[n / 2]
    } else {
        (valores[n / 2 - 1] + valores[n / 2]) / 2.0
    };
    (mediana, valores[0], valores[n - 1])
}

/// Índice do maior valor finito (menor índice em empate).
fn argmax(values: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (index, &value) in values.iter().enumerate() {
        if value.is_finite() && value > best.1 {
            best = (index, value);
        }
    }
    best.0 as u32
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let shard1 = args.get(1).expect("informe o shard 1");
    let prompt_n: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(16);
    let passos: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(16);
    let threads: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(4);
    let ctx: usize = args.get(5).and_then(|v| v.parse().ok()).unwrap_or(256);
    let rodadas: usize = args.get(6).and_then(|v| v.parse().ok()).unwrap_or(5);

    let set = GgufSet::open(shard1).expect("abrir shards");
    let model = Qwen4Model::from_gguf(&set).expect("modelo");
    let config = model.config().clone();
    let (n_vocab, n_embd) = (config.n_vocab, config.n_embd);
    let cpu = CpuBackend::with_threads(threads).expect("cpu");
    let gpu = VulkanBackend::new().expect("vulkan");
    let t = Instant::now();
    model.preload_hybrid(&cpu, &gpu).expect("preload híbrido");
    println!(
        "preload híbrido: {:.2} s | pesos {:.0} MiB | dispositivo {:.0} MiB",
        t.elapsed().as_secs_f64(),
        gpu.metrics().weight_cache_bytes as f64 / 1048576.0,
        gpu.metrics().device_memory_bytes as f64 / 1048576.0,
    );
    if prompt_n + passos > ctx {
        panic!("prompt ({prompt_n}) + passos ({passos}) excede ctx ({ctx})");
    }
    let prompt: Vec<u32> = (0..prompt_n)
        .map(|i| ((i * 7 + 1) % n_vocab) as u32)
        .collect();

    let mut medias_rodada = Vec::with_capacity(rodadas);
    let mut todos_totais = Vec::new();
    let mut todos_troncos = Vec::new();
    let mut todos_cabecas = Vec::new();
    for rodada in 0..rodadas {
        let mut cache =
            Qwen4Cache::new_with_dtypes(&config, ctx, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
                .expect("cache");
        let oculto = model
            .forward_tokens_hybrid(&cpu, &gpu, &prompt, &mut cache)
            .expect("prefill");
        let mut token = argmax(
            &model
                .logits(&gpu, &oculto[oculto.len() - n_embd..])
                .expect("logits do prefill"),
        );
        let mut totais = Vec::with_capacity(passos);
        let mut troncos = Vec::with_capacity(passos);
        let mut cabecas = Vec::with_capacity(passos);
        for _ in 0..passos {
            let t0 = Instant::now();
            let oculto = model
                .forward_tokens_hybrid(&cpu, &gpu, &[token], &mut cache)
                .expect("decode híbrido");
            let t1 = Instant::now();
            let logits = model
                .logits(&gpu, &oculto[oculto.len() - n_embd..])
                .expect("logits");
            let t2 = Instant::now();
            token = argmax(&logits);
            troncos.push((t1 - t0).as_secs_f64() * 1e3);
            cabecas.push((t2 - t1).as_secs_f64() * 1e3);
            totais.push((t2 - t0).as_secs_f64() * 1e3);
        }
        let (med, min, max) = mediana(totais.clone());
        let (med_t, _, _) = mediana(troncos.clone());
        let (med_c, _, _) = mediana(cabecas.clone());
        println!(
            "rodada {rodada}: {med:.1} ms/tok [{min:.1}-{max:.1}] = {:.2} tok/s | tronco {med_t:.1} | cabeça {med_c:.1}",
            1000.0 / med
        );
        medias_rodada.push(med);
        todos_totais.extend(totais);
        todos_troncos.extend(troncos);
        todos_cabecas.extend(cabecas);
    }
    let (med_rodadas, min_r, max_r) = mediana(medias_rodada);
    let (med_geral, min_g, max_g) = mediana(todos_totais);
    let (med_tronco, _, _) = mediana(todos_troncos);
    let (med_cabeca, _, _) = mediana(todos_cabecas);
    println!(
        "resumo: mediana das rodadas {med_rodadas:.1} [{min_r:.1}-{max_r:.1}] ms/tok ({:.2} tok/s) | mediana geral {med_geral:.1} [{min_g:.1}-{max_g:.1}] ms/tok ({:.2} tok/s) | tronco {med_tronco:.1} | cabeça {med_cabeca:.1}",
        1000.0 / med_rodadas,
        1000.0 / med_geral
    );
    let m = gpu.metrics();
    println!(
        "metrics: despachos {} | syncs {} | despacho+sync {:.1} ms | memoria {:.0} MiB | pico {:.0} MiB",
        m.dispatches,
        m.syncs,
        m.dispatch_ns as f64 / 1e6,
        m.device_memory_bytes as f64 / 1048576.0,
        m.peak_device_memory_bytes as f64 / 1048576.0,
    );
}
