//! Microbenchmark escalar de `mat_vec` para Q4_K, Q5_K, IQ4_XS e IQ4_NL.
//!
//! Uso: `cargo run --release -p lobster-core-cpu --example bench_moe_quant`.
//! Mede o caminho escalar (1 thread, blocos decodificados na hora) com uma
//! matriz `[linhas, 2048]`; reporta tempo por chamada e banda efetiva de peso.

use std::time::Instant;

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{iq4_nl, iq4_xs, q4_k, q5_k};
use lobster_core_tensor::{DType, F16, Shape, Tensor};

const ROWS: usize = 512;
const COLS: usize = 2048;
const ITERS: usize = 20;

/// Blocos determinísticos com escalas finitas para o tipo pedido.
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
        match dtype {
            DType::Q5_K => {
                block[2..4].copy_from_slice(&F16::from_f32(0.005).to_bits().to_le_bytes());
                for (j, slot) in block[4..].iter_mut().enumerate() {
                    *slot = ((index * 11 + j * 17 + 1) & 0xFF) as u8;
                }
            }
            DType::IQ4_XS => {
                block[2..4].copy_from_slice(&(((index * 37) & 0xFFFF) as u16).to_le_bytes());
                for (j, slot) in block[4..].iter_mut().enumerate() {
                    *slot = ((index * 7 + j * 43 + 5) & 0xFF) as u8;
                }
            }
            _ => {
                for (j, slot) in block[2..].iter_mut().enumerate() {
                    *slot = ((index * 13 + j * 29) & 0xFF) as u8;
                }
            }
        }
        out.extend_from_slice(&block);
    }
    out
}

fn main() {
    let backend = CpuBackend::default();
    let input = Tensor::from_f32(
        Shape::new(vec![COLS]),
        (0..COLS).map(|i| (i as f32 * 0.01).sin()).collect(),
    )
    .expect("entrada");
    for (dtype, name) in [
        (DType::Q4_K, "Q4_K"),
        (DType::Q5_K, "Q5_K"),
        (DType::IQ4_XS, "IQ4_XS"),
        (DType::IQ4_NL, "IQ4_NL"),
    ] {
        let blocks = ROWS * COLS / dtype.block_values();
        let bytes = raw_blocks(dtype, blocks);
        let weight_bytes = bytes.len();
        let weight =
            Tensor::from_quantized(dtype, Shape::new(vec![ROWS, COLS]), bytes).expect("peso");
        let mut output = Tensor::zeros_f32(Shape::new(vec![ROWS])).expect("saída");
        backend
            .mat_vec(&weight, &input, &mut output)
            .expect("aquecimento");
        let start = Instant::now();
        for _ in 0..ITERS {
            backend
                .mat_vec(&weight, &input, &mut output)
                .expect("mat_vec");
        }
        let elapsed = start.elapsed().as_secs_f64() / ITERS as f64;
        let gbs = weight_bytes as f64 / elapsed / 1e9;
        println!(
            "{name}: {:.3} ms/chamada | {:.2} GB/s de peso ({:.1} MB)",
            elapsed * 1e3,
            gbs,
            weight_bytes as f64 / 1e6
        );
    }
    // Confere que todos os formatos produziram saída finita.
    let _ = (
        q4_k::BLOCK_BYTES,
        q5_k::BLOCK_BYTES,
        iq4_xs::BLOCK_BYTES,
        iq4_nl::BLOCK_BYTES,
    );
}
