//! Mede mat_vec de Q4_0/Q8_0 com pesos sintéticos e entrada F32.
//!
//! Uso: `cargo run --release -p lobster-core-cpu --example bench_legacy_quant`.

use std::hint::black_box;
use std::time::Instant;

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{q4_0, q8_0};
use lobster_core_tensor::{DType, Shape, Tensor};

// Repete blocos variados para manter a preparação fora da medição.
fn weight(dtype: DType, rows: usize, cols: usize) -> Tensor {
    let mut data = Vec::new();
    for index in 0..rows * (cols / 32) {
        let values = std::array::from_fn(|i| (((i + index % 17) * 13 % 37) as f32 - 18.0) / 19.0);
        if dtype == DType::Q4_0 {
            let mut block = [0; q4_0::BLOCK_BYTES];
            q4_0::quantize_block(&values, &mut block);
            data.extend_from_slice(&block);
        } else {
            let mut block = [0; q8_0::BLOCK_BYTES];
            q8_0::quantize_block(&values, &mut block);
            data.extend_from_slice(&block);
        }
    }
    Tensor::from_quantized(dtype, Shape::new(vec![rows, cols]), data).expect("peso")
}

fn main() {
    for dtype in [DType::Q4_0, DType::Q8_0] {
        for rows in [2048, 5632] {
            let cols = 2048;
            let weight = weight(dtype, rows, cols);
            let input = Tensor::from_f32(
                Shape::new(vec![cols]),
                (0..cols)
                    .map(|i| ((i * 7 % 31) as f32 - 15.0) / 16.0)
                    .collect(),
            )
            .expect("entrada");
            for threads in [1, 4] {
                let cpu = CpuBackend::with_threads(threads).expect("pool");
                let mut output = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
                for _ in 0..3 {
                    cpu.mat_vec(&weight, &input, &mut output)
                        .expect("aquecimento");
                }
                let mut times = Vec::new();
                for _ in 0..9 {
                    let start = Instant::now();
                    for _ in 0..5 {
                        cpu.mat_vec(black_box(&weight), black_box(&input), &mut output)
                            .expect("produto");
                        black_box(&output);
                    }
                    times.push(start.elapsed().as_secs_f64() * 1000.0 / 5.0);
                }
                times.sort_by(f64::total_cmp);
                println!(
                    "{dtype:?} {rows}x{cols} threads={threads} median_ms={:.4} min_ms={:.4} max_ms={:.4}",
                    times[4], times[0], times[8]
                );
            }
        }
    }
}
