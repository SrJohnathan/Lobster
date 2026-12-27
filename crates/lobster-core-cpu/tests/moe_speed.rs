//! Medição opt-in do MoE sintético: 18 produtos IQ4_XS de `512×2048`.
//!
//! Compara `mat_vec` em série (um produto por chamada) com `mat_vec_group`
//! (entrada comum, um despacho no pool) em 1 e 4 threads. Não roda no CI
//! (benchmark instável); execute com
//! `cargo test -p lobster-core-cpu --release --test moe_speed -- --ignored --nocapture`.

use std::time::Instant;

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{F16, iq4_xs};
use lobster_core_tensor::{DType, Shape, Tensor};

const ROWS: usize = 512;
const COLS: usize = 2048;
const EXPERTS: usize = 8;

/// Bytes IQ4_XS determinísticos para uma matriz `rows × cols`.
fn blocks(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let count = rows * cols / iq4_xs::BLOCK_VALUES;
    let mut state = seed;
    let mut out = Vec::with_capacity(count * iq4_xs::BLOCK_BYTES);
    let scale = F16::from_f32(0.01).to_bits().to_le_bytes();
    for _ in 0..count {
        out.extend_from_slice(&scale);
        for _ in 0..(iq4_xs::BLOCK_BYTES - 2) {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.push((state >> 40) as u8);
        }
    }
    out
}

/// Monta `EXPERTS` matrizes quantizadas `[ROWS, COLS]`.
fn matrices() -> Vec<Tensor> {
    (0..EXPERTS)
        .map(|index| {
            Tensor::from_quantized(
                DType::IQ4_XS,
                Shape::new(vec![ROWS, COLS]),
                blocks(ROWS, COLS, 0x1000 + index as u64),
            )
            .expect("tensor quantizado")
        })
        .collect()
}

/// Conjunto grande o bastante para não caber no L3 da máquina de teste.
const COLD_EXPERTS: usize = 256;

#[test]
#[ignore = "benchmark opt-in"]
fn moe_sintetico_frio() {
    // Um token do Qwen4 lê 16 especialistas distintos por camada (gate e up)
    // e nenhum deles se repete no token seguinte. Aqui cada grupo de oito
    // produtos usa matrizes diferentes, então os dados vêm da RAM.
    let input = Tensor::from_f32(
        Shape::new(vec![COLS]),
        (0..COLS).map(|i| (i % 13) as f32 * 0.05 - 0.3).collect(),
    )
    .expect("entrada");
    let weights: Vec<Tensor> = (0..COLD_EXPERTS)
        .map(|index| {
            Tensor::from_quantized(
                DType::IQ4_XS,
                Shape::new(vec![ROWS, COLS]),
                blocks(ROWS, COLS, 0x9000 + index as u64),
            )
            .expect("tensor quantizado")
        })
        .collect();
    let bytes: usize = weights
        .iter()
        .map(|weight| weight.as_bytes().map_or(0, <[u8]>::len))
        .sum();
    for threads in [1usize, 4] {
        let backend = CpuBackend::with_threads(threads).expect("backend");
        let mut outputs: Vec<Tensor> = (0..COLD_EXPERTS)
            .map(|_| Tensor::zeros_f32(Shape::new(vec![ROWS])).expect("saída"))
            .collect();
        let start = Instant::now();
        let mut rounds = 0usize;
        for chunk in outputs.chunks_mut(EXPERTS) {
            let mut dispatch: Vec<(&Tensor, &mut Tensor)> = chunk
                .iter_mut()
                .enumerate()
                .map(|(offset, output)| (&weights[rounds * EXPERTS + offset], output))
                .collect();
            backend
                .mat_vec_group(&input, &mut dispatch)
                .expect("mat_vec_group");
            rounds += 1;
        }
        let per_dispatch = start.elapsed().as_secs_f64() / rounds as f64;
        let per_product = per_dispatch / EXPERTS as f64;
        let macs = (ROWS * COLS) as f64;
        println!(
            "frio threads {threads}: {:.1} MB de pesos | {:.3} ms/produto ({:.1} GMAC/s) | grupo {:.3} ms",
            bytes as f64 / 1e6,
            per_product * 1e3,
            macs / per_product / 1e9,
            per_dispatch * 1e3,
        );
    }
}

#[test]
#[ignore = "benchmark opt-in"]
fn moe_sintetico_serial_contra_grupo() {
    let input = Tensor::from_f32(
        Shape::new(vec![COLS]),
        (0..COLS).map(|i| (i % 13) as f32 * 0.05 - 0.3).collect(),
    )
    .expect("entrada");
    let weights = matrices();
    for threads in [1usize, 4] {
        let backend = CpuBackend::with_threads(threads).expect("backend");
        let mut outputs: Vec<Tensor> = (0..EXPERTS)
            .map(|_| Tensor::zeros_f32(Shape::new(vec![ROWS])).expect("saída"))
            .collect();

        // Aquece caches e mede a versão em série.
        let start = Instant::now();
        for _ in 0..2 {
            for (weight, output) in weights.iter().zip(outputs.iter_mut()) {
                backend.mat_vec(weight, &input, output).expect("mat_vec");
            }
        }
        let serial = start.elapsed().as_secs_f64() / (2.0 * EXPERTS as f64);

        let mut products: Vec<(&Tensor, &mut Tensor)> =
            weights.iter().zip(outputs.iter_mut()).collect();
        let start = Instant::now();
        for _ in 0..2 {
            backend
                .mat_vec_group(&input, &mut products)
                .expect("mat_vec_group");
        }
        let grouped = start.elapsed().as_secs_f64() / 2.0;

        let macs = (ROWS * COLS) as f64;
        println!(
            "threads {threads}: serie {:.3} ms/produto ({:.1} GMAC/s) | grupo {:.3} ms para {EXPERTS} ({:.1} GMAC/s)",
            serial * 1e3,
            macs / serial / 1e9,
            grouped * 1e3,
            macs * EXPERTS as f64 / grouped / 1e9,
        );
    }
}
