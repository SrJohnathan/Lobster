//! Mede `mat_mul_id` (MoE em lote) no formato do Qwen4 35B-A3B.
//!
//! Uso: `bench_moe_id [threads] [tokens] [top_k] [rodadas]`
//! Monta 256 especialistas sintéticos com as formas reais de gate/up
//! (`512×2048`) ou down (`2048×512`) e distribui `tokens * top_k` atribuições
//! como o MoE do Qwen4 no prefill em lote. Reporta ms por chamada, ms por
//! token e banda efetiva dos pesos ativos (todos os especialistas tocados).

use std::time::Instant;

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{iq4_xs, q4_k, q5_k, q6_k};
use lobster_core_tensor::{DType, F16, Shape, Tensor};

const EXPERTS: usize = 256;
const ROUNDS: usize = 7;

/// Gera dados pseudoaleatórios determinísticos em `[-0.5, 0.5]`.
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

/// Blocos crus determinísticos com escalas finitas para formatos sem
/// quantizador disponível no Core.
fn raw_blocks(dtype: DType, blocks: usize) -> Vec<u8> {
    let size = dtype.block_bytes();
    let mut out = Vec::with_capacity(blocks * size);
    for index in 0..blocks {
        let mut block = vec![0u8; size];
        block[0..2].copy_from_slice(
            &F16::from_f32(0.01 * (index % 5 + 1) as f32)
                .to_bits()
                .to_le_bytes(),
        );
        if dtype == DType::IQ4_XS {
            block[2..4].copy_from_slice(&(((index * 37) & 0xFFFF) as u16).to_le_bytes());
        }
        for (j, slot) in block[4..].iter_mut().enumerate() {
            *slot = ((index * 7 + j * 43 + 5) & 0xFF) as u8;
        }
        out.extend_from_slice(&block);
    }
    out
}

/// Cria `EXPERTS` tensores quantizados `[rows, cols]` do tipo pedido.
fn experts(dtype: DType, rows: usize, cols: usize) -> Vec<Tensor> {
    let block_bytes = dtype.block_bytes();
    let block_values = dtype.block_values();
    let blocks_per_row = cols / block_values;
    let row_bytes = blocks_per_row * block_bytes;
    let mut out = Vec::with_capacity(EXPERTS);
    for expert in 0..EXPERTS {
        let bytes = match dtype {
            DType::Q4_K | DType::Q5_K | DType::Q6_K => {
                let raw = pseudo(0x1234 + expert as u64 * 97, rows * cols);
                let mut bytes = vec![0u8; rows * row_bytes];
                for row in 0..rows {
                    let src = &raw[row * cols..(row + 1) * cols];
                    let dst = &mut bytes[row * row_bytes..(row + 1) * row_bytes];
                    match dtype {
                        DType::Q4_K => q4_k::quantize_row(src, dst).expect("q4_k"),
                        DType::Q5_K => q5_k::quantize_row(src, dst).expect("q5_k"),
                        DType::Q6_K => q6_k::quantize_row(src, dst).expect("q6_k"),
                        _ => unreachable!(),
                    }
                }
                bytes
            }
            DType::IQ4_XS => raw_blocks(dtype, rows * blocks_per_row),
            _ => unreachable!("tipo sem bench"),
        };
        out.push(
            Tensor::from_quantized(dtype, Shape::new(vec![rows, cols]), bytes).expect("tensor"),
        );
    }
    out
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

#[allow(clippy::too_many_arguments)]
fn bench(
    label: &str,
    dtype: DType,
    rows: usize,
    cols: usize,
    threads: usize,
    tokens: usize,
    top_k: usize,
    exact: Option<usize>,
) {
    let backend = CpuBackend::with_threads(threads).expect("backend");
    let weights = experts(dtype, rows, cols);
    let active = (tokens * top_k).min(EXPERTS);
    let _ = active;
    let input = Tensor::from_f32(
        Shape::new(vec![tokens, cols]),
        pseudo(0xBEEF, tokens * cols),
    )
    .expect("entrada");
    // Atribuições no formato do MoE: cada token escolhe `top_k` especialistas
    // distintos, uniformes (distribuição de Poisson nos counts por especialista).
    let mut row_map = Vec::with_capacity(tokens * top_k);
    let mut ids = Vec::with_capacity(tokens * top_k);
    if let Some(k) = exact {
        // Cada especialista recebe exatamente `k` atribuições.
        for expert in 0..EXPERTS {
            for slot in 0..k {
                row_map.push((expert * k + slot) % tokens);
                ids.push(expert);
            }
        }
    } else {
        let mut state = 0x9E3779B97F4A7C15u64;
        for token in 0..tokens {
            let mut chosen = Vec::with_capacity(top_k);
            while chosen.len() < top_k {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let id = ((state >> 33) as usize) % EXPERTS;
                if !chosen.contains(&id) {
                    chosen.push(id);
                }
            }
            for id in chosen {
                row_map.push(token);
                ids.push(id);
            }
        }
    }
    let mut output = Tensor::zeros_f32(Shape::new(vec![ids.len(), rows])).expect("saída");
    backend
        .mat_mul_id(&weights, &input, &row_map, &ids, &mut output)
        .expect("aquecimento");
    let mut samples = Vec::with_capacity(ROUNDS);
    let start_all = Instant::now();
    for _ in 0..ROUNDS {
        let start = Instant::now();
        backend
            .mat_mul_id(&weights, &input, &row_map, &ids, &mut output)
            .expect("mat_mul_id");
        samples.push(start.elapsed().as_secs_f64());
    }
    let _ = start_all;
    let ms = median(&mut samples) * 1e3;
    let touched = {
        let mut seen = vec![false; EXPERTS];
        for &id in &ids {
            seen[id] = true;
        }
        seen.iter().filter(|&&hit| hit).count()
    };
    let weight_bytes: usize = weights
        .iter()
        .enumerate()
        .filter(|(index, _)| ids.contains(index))
        .map(|(_, tensor)| {
            tensor.shape().dims().iter().product::<usize>() / tensor.dtype().block_values()
                * tensor.dtype().block_bytes()
        })
        .sum();
    let gbs = weight_bytes as f64 / (ms / 1e3) / 1e9;
    println!(
        "{label} {dtype:?} [{rows}x{cols}] t={threads} tokens={tokens} top_k={top_k} experts={touched}: {ms:.2} ms/chamada | {:.2} ms/token | {gbs:.2} GB/s",
        ms / tokens as f64
    );
    let _ = iq4_xs::BLOCK_BYTES;
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let parse = |index: usize, default: usize| -> usize {
        args.get(index)
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let threads = parse(0, 4);
    let tokens = parse(1, 128);
    let top_k = parse(2, 8);
    let exact = args.get(3).and_then(|v| {
        v.strip_prefix('k')
            .and_then(|rest| rest.parse::<usize>().ok())
    });
    bench(
        "gate",
        DType::IQ4_XS,
        512,
        2048,
        threads,
        tokens,
        top_k,
        exact,
    );
    bench(
        "gate",
        DType::Q4_K,
        512,
        2048,
        threads,
        tokens,
        top_k,
        exact,
    );
    bench(
        "gate",
        DType::Q5_K,
        512,
        2048,
        threads,
        tokens,
        top_k,
        exact,
    );
    bench(
        "down",
        DType::Q5_K,
        2048,
        512,
        threads,
        tokens,
        top_k,
        exact,
    );
    bench(
        "down",
        DType::Q6_K,
        2048,
        512,
        threads,
        tokens,
        top_k,
        exact,
    );
}
