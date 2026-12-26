//! Mede `mat_mul` de pesos Q4_K e Q6_K isolado, por tamanho de lote.
//!
//! Uso: `bench_matmul [linhas] [colunas] [threads] [rodadas]`
//! Valores padrão aproximam uma camada FFN do Gemma 4 E2B (6144×1536, 6 threads, 7 rodadas).
//! Mede mínimo e mediana do tempo por chamada e normaliza a taxa pelo tamanho do lote.

use std::time::Instant;

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{q4_k, q6_k};
use lobster_core_tensor::{DType, Shape, Tensor};

fn pseudo(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (unit * 2.0 - 1.0) * 0.5
        })
        .collect()
}

fn weight(dtype: DType, rows: usize, cols: usize) -> Tensor {
    let raw = pseudo(0x1234, rows * cols);
    let (block_bytes, block_values) = match dtype {
        DType::Q4_K => (q4_k::BLOCK_BYTES, q4_k::BLOCK_VALUES),
        DType::Q6_K => (q6_k::BLOCK_BYTES, q6_k::BLOCK_VALUES),
        _ => unreachable!(),
    };
    let blocks = cols / block_values;
    let row_bytes = blocks * block_bytes;
    let mut bytes = vec![0u8; rows * row_bytes];
    for row in 0..rows {
        let src = &raw[row * cols..(row + 1) * cols];
        let dst = &mut bytes[row * row_bytes..(row + 1) * row_bytes];
        match dtype {
            DType::Q4_K => q4_k::quantize_row(src, dst).expect("q4_k"),
            DType::Q6_K => q6_k::quantize_row(src, dst).expect("q6_k"),
            _ => unreachable!(),
        }
    }
    Tensor::from_quantized(dtype, Shape::new(vec![rows, cols]), bytes).expect("tensor")
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

fn minimum(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64::min)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let parse = |index: usize, default: usize| -> usize {
        args.get(index)
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let rows = parse(0, 6144);
    let cols = parse(1, 1536);
    let threads = parse(2, 6);
    let runs = parse(3, 7).max(1);
    let backend = CpuBackend::with_threads(threads).expect("cpu");
    let batches = [1usize, 4, 16, 64, 256, 512];
    println!("linhas={rows} colunas={cols} threads={threads} rodadas={runs}");
    println!("tipo  lote  min_ms  mediana_ms  tok/s    GFLOPS  rel_lote1");
    for dtype in [DType::Q4_K, DType::Q6_K] {
        let w = weight(dtype, rows, cols);
        let name = match dtype {
            DType::Q4_K => "q4_k",
            DType::Q6_K => "q6_k",
            _ => unreachable!(),
        };
        let mut baseline = 0.0f64;
        for batch in batches {
            let input =
                Tensor::from_f32(Shape::new(vec![batch, cols]), pseudo(0x5678, batch * cols))
                    .expect("input");
            let mut output = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("output");
            backend.mat_mul(&w, &input, &mut output).expect("warmup");
            let mut samples = Vec::with_capacity(runs);
            for _ in 0..runs {
                let start = Instant::now();
                backend.mat_mul(&w, &input, &mut output).expect("mat_mul");
                samples.push(start.elapsed().as_secs_f64() * 1000.0);
            }
            let min_ms = minimum(&samples);
            let ms = median(&mut samples);
            let per_token = ms / batch as f64;
            if batch == 1 {
                baseline = per_token;
            }
            let rate = batch as f64 / (ms / 1000.0);
            let gflops = 2.0 * rows as f64 * cols as f64 * batch as f64 / (ms * 1e6);
            println!(
                "{name}  {batch:>4}  {min_ms:>6.3}  {ms:>10.3}  {rate:>7.1}  {gflops:>7.1}  {:.3}×",
                baseline / per_token
            );
        }
    }
}
