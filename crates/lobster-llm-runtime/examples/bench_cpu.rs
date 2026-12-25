//! Benchmark reproduzível do backend CPU para Llama: mediana de N execuções e
//! tempo por operação, separando prefill e decode.
//!
//! Uso: `cargo run --release -p lobster-llm-runtime --example bench_cpu -- <modelo.gguf> [prompt] [gen_tokens] [contexto] [threads] [runs]`

mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use common::{RunResult, TimingBackend, arg, argmax, print_report};
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::{KvCache, LlamaModel};

fn run_once(
    model: &LlamaModel,
    backend: &TimingBackend<'_>,
    prompt: &[u32],
    gen_tokens: usize,
    capacity: usize,
) -> RunResult {
    let mut cache = KvCache::new(model.config(), capacity).expect("cache");
    let mut logits = Tensor::zeros_f32(Shape::new(vec![model.config().n_vocab])).expect("logits");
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
        eprintln!("uso: bench_cpu <modelo.gguf> [prompt] [gen_tokens] [contexto] [threads] [runs]");
        std::process::exit(2);
    };
    let prompt_len: usize = arg(&args, 1, 16);
    let gen_tokens: usize = arg(&args, 2, 8);
    let context: usize = arg(&args, 3, 128);
    let threads: usize = arg(&args, 4, 4);
    let runs: usize = arg(&args, 5, 5).max(1);

    let gguf = GgufFile::open(PathBuf::from(path)).expect("gguf");
    let model = LlamaModel::from_gguf(&gguf).expect("modelo");
    let cpu = CpuBackend::with_threads(threads).expect("cpu");
    // Prepara os pesos lineares na carga (repack 8×8 no backend CPU).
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
    let vocab = model.config().n_vocab;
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
}
