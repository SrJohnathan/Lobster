//! Perfil por operação do Gemma 4 denso no backend CPU: mediana de N execuções
//! e tempo por operação, separando prefill e decode.
//!
//! Uso: `cargo run --release -p lobster-llm-runtime --example bench_gemma4 -- <modelo.gguf> [prompt] [gen_tokens] [contexto] [threads] [runs]`

mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use common::{RunResult, TimingBackend, arg, argmax, print_report};
use lobster_core_cpu::{CpuBackend, Q8CacheStats};
use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::{Gemma4Model, gemma4_profile_enable, gemma4_profile_take};

fn run_once(
    model: &Gemma4Model,
    backend: &TimingBackend<'_>,
    prompt: &[u32],
    gen_tokens: usize,
    capacity: usize,
) -> RunResult {
    let mut cache = model.new_cache(capacity).expect("cache");
    let vocab = model.config().summary().n_vocab;
    let mut logits = Tensor::zeros_f32(Shape::new(vec![vocab])).expect("logits");
    backend.reset();
    let start = Instant::now();
    model
        .forward(backend, prompt, &mut cache, &mut logits)
        .expect("prefill");
    let prefill_s = start.elapsed().as_secs_f64();
    let prefill_stats = backend.snapshot();

    backend.reset();
    let start = Instant::now();
    let mut next = argmax(&logits);
    let mut last = next;
    for _ in 0..gen_tokens {
        last = next;
        model
            .forward(backend, &[next], &mut cache, &mut logits)
            .expect("decode");
        next = argmax(&logits);
    }
    let decode_s = start.elapsed().as_secs_f64();
    let decode_stats = backend.snapshot();
    (prefill_s, decode_s, prefill_stats, decode_stats, last)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!(
            "uso: bench_gemma4 <modelo.gguf> [prompt] [gen_tokens] [contexto] [threads] [runs]"
        );
        std::process::exit(2);
    };
    let prompt_len: usize = arg(&args, 1, 16);
    let gen_tokens: usize = arg(&args, 2, 8);
    let context: usize = arg(&args, 3, 128);
    let threads: usize = arg(&args, 4, 4);
    let runs: usize = arg(&args, 5, 5).max(1);

    let gguf = GgufFile::open(PathBuf::from(path)).expect("gguf");
    let model = Gemma4Model::from_gguf(&gguf).expect("modelo Gemma 4");
    let cpu = CpuBackend::with_threads(threads).expect("cpu");
    let preload_start = Instant::now();
    model.preload_weights(&cpu).expect("preload");
    let preload_s = preload_start.elapsed().as_secs_f64();
    let repack = cpu.repack_stats();
    println!(
        "preload_s={preload_s:.3} repack_pesos={} repack_ram_mb={:.1} repack_limite_mb={:.1} repack_estado={:?}",
        repack.weights,
        repack.bytes as f64 / (1024.0 * 1024.0),
        repack.limit as f64 / (1024.0 * 1024.0),
        repack.status
    );
    let backend = TimingBackend::new(&cpu);
    let vocab = model.config().summary().n_vocab;
    let prompt: Vec<u32> = (0..prompt_len)
        .map(|index| ((index * 7 + 1) % vocab) as u32)
        .collect();

    // Aquecimento não medido: popula mmap/caches e o pool.
    let _ = run_once(&model, &backend, &prompt, gen_tokens, context);

    let mut prefill_ms = Vec::with_capacity(runs);
    let mut decode_ms = Vec::with_capacity(runs);
    let mut prefill_ops: BTreeMap<&'static str, Vec<(u64, u64)>> = BTreeMap::new();
    let mut decode_ops: BTreeMap<&'static str, Vec<(u64, u64)>> = BTreeMap::new();
    let mut last = 0u32;
    for _ in 0..runs {
        let (p, d, pstats, dstats, token) =
            run_once(&model, &backend, &prompt, gen_tokens, context);
        prefill_ms.push(p * 1000.0);
        decode_ms.push(d * 1000.0);
        last = token;
        for (op, value) in pstats {
            prefill_ops.entry(op).or_default().push(value);
        }
        for (op, value) in dstats {
            decode_ops.entry(op).or_default().push(value);
        }
    }
    print_report(
        prompt_len,
        gen_tokens,
        context,
        threads,
        runs,
        last,
        &mut prefill_ms,
        &mut decode_ms,
        &prefill_ops,
        &decode_ops,
    );

    // Perfil detalhado: categorias do modelo fora do backend no prefill e no decode.
    gemma4_profile_enable();
    let mut cache = model.new_cache(context).expect("cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![vocab])).expect("logits");
    cpu.reset_q8_cache_stats();
    let prefill_start = Instant::now();
    model
        .forward(&cpu, &prompt, &mut cache, &mut logits)
        .expect("prefill do perfil");
    let prefill_total_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
    let prefill_q8 = cpu.q8_cache_stats();
    let prefill_profile = gemma4_profile_take();
    print_profile(
        "perfil_prefill",
        prompt_len,
        prefill_total_ms,
        &prefill_profile,
    );
    print_q8("q8_prefill", prompt_len, &prefill_q8);
    cpu.reset_q8_cache_stats();
    let start = Instant::now();
    let mut next = argmax(&logits);
    for _ in 0..gen_tokens {
        model
            .forward(&cpu, &[next], &mut cache, &mut logits)
            .expect("decode do perfil");
        next = argmax(&logits);
    }
    let total_ms = start.elapsed().as_secs_f64() * 1000.0;
    let decode_q8 = cpu.q8_cache_stats();
    print_profile(
        "perfil_decode",
        gen_tokens,
        total_ms,
        &gemma4_profile_take(),
    );
    print_q8("q8_decode", gen_tokens, &decode_q8);
}

// Imprime hits/misses e o tempo de quantização do cache Q8_K da fase.
fn print_q8(label: &str, tokens: usize, stats: &Q8CacheStats) {
    let calls = stats.hits + stats.misses;
    let hit_rate = if calls == 0 {
        0.0
    } else {
        100.0 * stats.hits as f64 / calls as f64
    };
    println!(
        "{label} ({tokens} tokens): hits={} misses={} derivadas={} taxa={hit_rate:.1}% quantizacao={:.2} ms derivacao={:.2} ms ({:.2} ms/token)",
        stats.hits,
        stats.misses,
        stats.derived,
        stats.quantize_ns as f64 / 1e6,
        stats.derive_ns as f64 / 1e6,
        (stats.quantize_ns + stats.derive_ns) as f64 / 1e6 / tokens.max(1) as f64
    );
}

// Imprime os contadores do modelo e o tempo restante fora deles.
fn print_profile(label: &str, tokens: usize, total_ms: f64, profile: &[(&str, u64)]) {
    println!("{label} ({tokens} tokens, total {total_ms:.1} ms):");
    let mut sum_ms = 0.0;
    for (name, nanos) in profile {
        let ms = *nanos as f64 / 1e6;
        sum_ms += ms;
        println!(
            "  {name:<10} {ms:>8.2} ms  ({:.2} ms/token)",
            ms / tokens as f64
        );
    }
    let rest = total_ms - sum_ms;
    println!(
        "  resto      {rest:>8.2} ms  ({:.2} ms/token)",
        rest / tokens as f64
    );
}
