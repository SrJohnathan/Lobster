//! Utilitários compartilhados pelos exemplos de perfil por operação.
//!
//! O [`TimingBackend`] envolve o backend CPU e acumula chamadas e tempo por
//! operação; os exemplos decidem o modelo e a forma de execução.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Instant;

use lobster_core_backend::{Backend, BackendError, RopeParams};
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{DType, Tensor};

/// Contagem de chamadas e tempo acumulado (ns) por operação.
pub type OpStats = BTreeMap<&'static str, (u64, u64)>;

/// Estatísticas coletadas por um backend de medição.
pub type Stats = Mutex<OpStats>;

/// Tempos e estatísticas de uma execução: prefill, decode e último token.
pub type RunResult = (f64, f64, OpStats, OpStats, u32);

/// Backend de medição que delega ao CPU e acumula tempo por operação.
pub struct TimingBackend<'a> {
    inner: &'a CpuBackend,
    stats: Stats,
}

impl<'a> TimingBackend<'a> {
    /// Cria o backend de medição em volta de `inner`.
    pub fn new(inner: &'a CpuBackend) -> Self {
        Self {
            inner,
            stats: Mutex::new(BTreeMap::new()),
        }
    }

    /// Zera as estatísticas acumuladas.
    pub fn reset(&self) {
        self.stats.lock().expect("stats").clear();
    }

    /// Copia as estatísticas acumuladas.
    pub fn snapshot(&self) -> OpStats {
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

    #[allow(clippy::too_many_arguments)]
    fn attention_windowed(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        seq_len: usize,
        window: Option<usize>,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self
            .inner
            .attention_windowed(query, keys, values, seq_len, window, scale, output);
        self.record("attention", start, result)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_batch_windowed(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        start_position: usize,
        window: Option<usize>,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        let start = Instant::now();
        let result = self.inner.attention_batch_windowed(
            query,
            keys,
            values,
            start_position,
            window,
            scale,
            output,
        );
        self.record("attention_batch", start, result)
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
///
/// As formas do Gemma 4 E2B (Q4_K/Q6_K e densos F32) são separadas por
/// projeção para o perfil por operação; as formas do TinyLlama mantêm os nomes
/// históricos.
pub fn mat_op(kind: &'static str, weight: &Tensor) -> &'static str {
    let dims = weight.shape().dims();
    match (kind, weight.dtype(), dims) {
        // --- Gemma 4: Q4_K ---
        ("mat_vec", DType::Q4_K, [262144, 1536]) => "mv_q4k_output",
        ("mat_vec", DType::Q4_K, [2048 | 4096, 1536]) => "mv_q4k_attn_q",
        ("mat_vec", DType::Q4_K, [256 | 512, 1536]) => "mv_q4k_attn_kv",
        ("mat_vec", DType::Q4_K, [1536, 2048 | 4096]) => "mv_q4k_attn_out",
        ("mat_vec", DType::Q4_K, [6144 | 12288, 1536]) => "mv_q4k_ffn_gate_up",
        ("mat_vec", DType::Q4_K, [1536, 6144 | 12288]) => "mv_q4k_ffn_down",
        ("mat_mul", DType::Q4_K, [2048 | 4096, 1536]) => "mm_q4k_attn_q",
        ("mat_mul", DType::Q4_K, [256 | 512, 1536]) => "mm_q4k_attn_kv",
        ("mat_mul", DType::Q4_K, [1536, 2048 | 4096]) => "mm_q4k_attn_out",
        ("mat_mul", DType::Q4_K, [6144 | 12288, 1536]) => "mm_q4k_ffn_gate_up",
        ("mat_mul", DType::Q4_K, [1536, 6144 | 12288]) => "mm_q4k_ffn_down",
        // --- Gemma 4: Q6_K ---
        ("mat_vec", DType::Q6_K, [256 | 512, 1536]) => "mv_q6k_attn_v",
        ("mat_vec", DType::Q6_K, [1536, 6144 | 12288]) => "mv_q6k_ffn_down",
        ("mat_mul", DType::Q6_K, [256 | 512, 1536]) => "mm_q6k_attn_v",
        ("mat_mul", DType::Q6_K, [1536, 6144 | 12288]) => "mm_q6k_ffn_down",
        // --- Gemma 4: densos F32 (per_layer_model_proj é BF16 convertido) ---
        (kind @ ("mat_vec" | "mat_mul"), DType::F32, [8960, 1536]) => match kind {
            "mat_vec" => "mv_ple_proj",
            _ => "mm_ple_proj",
        },
        (kind @ ("mat_vec" | "mat_mul"), DType::F32, [256, 1536]) => match kind {
            "mat_vec" => "mv_ple_gate",
            _ => "mm_ple_gate",
        },
        (kind @ ("mat_vec" | "mat_mul"), DType::F32, [1536, 256]) => match kind {
            "mat_vec" => "mv_ple_out",
            _ => "mm_ple_out",
        },
        // --- TinyLlama (histórico) ---
        ("mat_vec", DType::Q4_K, _) => "mat_vec_q4k",
        ("mat_vec", DType::Q6_K, _) => "mat_vec_q6k",
        ("mat_vec", DType::F32, _) => "mat_vec_f32",
        ("mat_mul", DType::Q4_K, _) => "mat_mul_q4k",
        ("mat_mul", DType::Q6_K, _) => "mat_mul_q6k",
        ("mat_vec", _, [32000, 2048]) => "mat_vec_output",
        ("mat_vec", _, [2048, 5632]) => "mat_vec_down",
        ("mat_vec", _, [2048, 2048]) => "mat_vec_o",
        ("mat_vec", _, _) => "mat_vec_other",
        _ => "mat_mul_other",
    }
}

/// Lê um argumento posicional numérico com valor padrão.
pub fn arg<T: std::str::FromStr>(args: &[String], index: usize, default: T) -> T {
    args.get(index)
        .and_then(|value| value.parse::<T>().ok())
        .unwrap_or(default)
}

/// Mediana de uma lista não vazia de valores.
pub fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

/// Índice do maior logit finito (menor índice em empate).
pub fn argmax(logits: &Tensor) -> u32 {
    let values = logits.as_f32().expect("logits F32");
    let mut best = (0usize, f32::NEG_INFINITY);
    for (index, &value) in values.iter().enumerate() {
        if value.is_finite() && value > best.1 {
            best = (index, value);
        }
    }
    best.0 as u32
}

/// Imprime as medianas de prefill/decode e o tempo por operação.
#[allow(clippy::too_many_arguments)]
pub fn print_report(
    prompt_len: usize,
    gen_tokens: usize,
    context: usize,
    threads: usize,
    runs: usize,
    last: u32,
    prefill_ms: &mut [f64],
    decode_ms: &mut [f64],
    prefill_ops: &BTreeMap<&'static str, Vec<(u64, u64)>>,
    decode_ops: &BTreeMap<&'static str, Vec<(u64, u64)>>,
) {
    let prefill_median = median(prefill_ms);
    let decode_median = median(decode_ms);
    println!(
        "threads={threads} prompt={prompt_len} gen_tokens={gen_tokens} context={context} runs={runs} ultimo_token={last}"
    );
    println!(
        "prefill_mediana_ms={prefill_median:.2} ({:.2} tok/s)  decode_mediana_ms={decode_median:.2} ({:.2} tok/s)",
        prompt_len as f64 / (prefill_median / 1000.0),
        gen_tokens as f64 / (decode_median / 1000.0)
    );
    println!("operacao               fase     chamadas_med  ms_mediana  us_por_chamada");
    for (phase, ops) in [("prefill", prefill_ops), ("decode", decode_ops)] {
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
            println!("{op:<22} {phase:<8} {calls:>12} {median_ms:>11.3} {avg_us:>14.2}");
        }
    }
}
