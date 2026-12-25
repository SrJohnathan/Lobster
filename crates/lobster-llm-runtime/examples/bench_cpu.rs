//! Benchmark reproduzível do backend CPU: mediana de N execuções e tempo por
//! operação, separando prefill e decode.
//!
//! Uso: `cargo run --release -p lobster-llm-runtime --example bench_cpu -- <modelo.gguf> [prompt] [gen_tokens] [contexto] [threads] [runs]`

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use lobster_core_backend::{Backend, BackendError, RopeParams};
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::Tensor;
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::{KvCache, LlamaModel};

/// Contagem de chamadas e tempo acumulado (ns) por operação.
type OpStats = BTreeMap<&'static str, (u64, u64)>;

/// Estatísticas coletadas por um backend de medição.
type Stats = Mutex<OpStats>;

/// Tempos e estatísticas de uma execução: prefill, decode e último token.
type RunResult = (f64, f64, OpStats, OpStats, u32);

struct TimingBackend<'a> {
    inner: &'a CpuBackend,
    stats: Stats,
}

impl<'a> TimingBackend<'a> {
    fn new(inner: &'a CpuBackend) -> Self {
        Self {
            inner,
            stats: Mutex::new(BTreeMap::new()),
        }
    }

    fn reset(&self) {
        self.stats.lock().expect("stats").clear();
    }

    fn snapshot(&self) -> OpStats {
        self.stats.lock().expect("stats").clone()
    }

    fn record<T>(
        &self,
        op: &'static str,
        start: Instant,
        result: Result<T, BackendError>,
    ) -> Result<T, BackendError> {
        let ns = start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        let mut stats = self.stats.lock().expect("stats");
        let entry = stats.entry(op).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += ns;
        result
    }
}

impl Backend for TimingBackend<'_> {
    fn mat_vec_group(
        &self,
        input: &Tensor,
        products: &mut [(&Tensor, &mut Tensor)],
    ) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self.inner.mat_vec_group(input, products);
        self.record("mat_vec_group", start, result)
    }

    fn mat_vec(
        &self,
        weight: &Tensor,
        input: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self.inner.mat_vec(weight, input, output);
        self.record(mat_op("mat_vec", weight), start, result)
    }

    fn rms_norm(
        &self,
        input: &Tensor,
        weight: &Tensor,
        epsilon: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self.inner.rms_norm(input, weight, epsilon, output);
        self.record("rms_norm", start, result)
    }

    fn rope(&self, input: &mut Tensor, params: RopeParams) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self.inner.rope(input, params);
        self.record("rope", start, result)
    }

    fn attention(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        seq_len: usize,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self
            .inner
            .attention(query, keys, values, seq_len, scale, output);
        self.record("attention", start, result)
    }

    fn swiglu(&self, gate: &Tensor, up: &Tensor, output: &mut Tensor) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self.inner.swiglu(gate, up, output);
        self.record("swiglu", start, result)
    }

    fn add(&self, a: &Tensor, b: &Tensor, output: &mut Tensor) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self.inner.add(a, b, output);
        self.record("add", start, result)
    }

    fn add_bias_in_place(&self, input: &mut Tensor, bias: &Tensor) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self.inner.add_bias_in_place(input, bias);
        self.record("add_bias_in_place", start, result)
    }

    fn embedding(
        &self,
        table: &Tensor,
        token: usize,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self.inner.embedding(table, token, output);
        self.record("embedding", start, result)
    }

    fn mat_mul(
        &self,
        weight: &Tensor,
        input: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self.inner.mat_mul(weight, input, output);
        self.record(mat_op("mat_mul", weight), start, result)
    }

    fn embedding_batch(
        &self,
        table: &Tensor,
        tokens: &[u32],
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self.inner.embedding_batch(table, tokens, output);
        self.record("embedding_batch", start, result)
    }

    fn rms_norm_batch(
        &self,
        input: &Tensor,
        weight: &Tensor,
        epsilon: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self.inner.rms_norm_batch(input, weight, epsilon, output);
        self.record("rms_norm_batch", start, result)
    }

    fn rope_batch(&self, input: &mut Tensor, params: RopeParams) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self.inner.rope_batch(input, params);
        self.record("rope_batch", start, result)
    }

    fn attention_batch(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        start_position: usize,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self
            .inner
            .attention_batch(query, keys, values, start_position, scale, output);
        self.record("attention_batch", start, result)
    }
}

/// Nome da medição de produto, separado pelo tipo e forma do peso.
fn mat_op(kind: &'static str, weight: &Tensor) -> &'static str {
    match (kind, weight.dtype()) {
        ("mat_vec", lobster_core_tensor::DType::Q4_K) => "mat_vec_q4k",
        ("mat_vec", lobster_core_tensor::DType::Q6_K) => "mat_vec_q6k",
        ("mat_mul", lobster_core_tensor::DType::Q4_K) => "mat_mul_q4k",
        ("mat_mul", lobster_core_tensor::DType::Q6_K) => "mat_mul_q6k",
        ("mat_vec", _) => match weight.shape().dims() {
            [32000, 2048] => "mat_vec_output",
            [2048, 5632] => "mat_vec_down",
            [2048, 2048] => "mat_vec_o",
            _ => "mat_vec_other",
        },
        _ => "mat_mul_other",
    }
}

fn arg<T: std::str::FromStr>(args: &[String], index: usize, default: T) -> T {
    args.get(index)
        .and_then(|value| value.parse::<T>().ok())
        .unwrap_or(default)
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

fn argmax(logits: &Tensor) -> u32 {
    let values = logits.as_f32().expect("logits F32");
    let mut best = (0usize, f32::NEG_INFINITY);
    for (index, &value) in values.iter().enumerate() {
        if value.is_finite() && value > best.1 {
            best = (index, value);
        }
    }
    best.0 as u32
}

fn run_once(
    model: &LlamaModel,
    backend: &TimingBackend<'_>,
    prompt: &[u32],
    gen_tokens: usize,
    capacity: usize,
) -> RunResult {
    let mut cache = KvCache::new(model.config(), capacity).expect("cache");
    let mut logits = Tensor::zeros_f32(lobster_core_tensor::Shape::new(vec![
        model.config().n_vocab,
    ]))
    .expect("logits");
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
    // Prepara os pesos lineares na carga (repack Q4_K 8×8 no backend CPU).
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
    let prefill_median = median(&mut prefill_ms);
    let decode_median = median(&mut decode_ms);
    println!(
        "threads={threads} prompt={prompt_len} gen_tokens={gen_tokens} context={context} runs={runs} ultimo_token={last}"
    );
    println!(
        "prefill_mediana_ms={prefill_median:.2} ({:.2} tok/s)  decode_mediana_ms={decode_median:.2} ({:.2} tok/s)",
        prompt_len as f64 / (prefill_median / 1000.0),
        gen_tokens as f64 / (decode_median / 1000.0)
    );
    println!("operacao           fase     chamadas_med  ms_mediana  us_por_chamada");
    for (phase, ops) in [("prefill", &prefill_ops), ("decode", &decode_ops)] {
        for (op, values) in ops {
            let mut ms = values
                .iter()
                .map(|&(_, ns)| ns as f64 / 1e6)
                .collect::<Vec<_>>();
            let calls_values = values.iter().map(|&(calls, _)| calls).collect::<Vec<_>>();
            let calls = median(
                &mut calls_values
                    .iter()
                    .map(|&value| value as f64)
                    .collect::<Vec<_>>(),
            ) as u64;
            let median_ms = median(&mut ms);
            let avg_us = median_ms * 1000.0 / calls.max(1) as f64;
            println!("{op:<18} {phase:<8} {calls:>12} {median_ms:>11.3} {avg_us:>14.2}");
        }
    }
}
