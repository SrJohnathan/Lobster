//! Medição opt-in do MoE real do Qwen4 em uma camada sintética.
//!
//! Usa as formas reais (`gate`/`up` `[512, 2048]`, `down` `[512, 2048]`) e os
//! tipos do arquivo Q4_K_M: `iq4_xs` nas primeiras camadas, `q4_K` na maioria
//! e `q5_K` nas últimas. Mede, por tipo, um grupo de 16 produtos (gate+up de
//! 8 especialistas) e 8 produtos `down` em chamadas separadas. Não roda no CI
//! (benchmark instável); execute com
//! `cargo test -p lobster-core-cpu --release --test moe_layer_speed -- --ignored --nocapture`.

use std::time::Instant;

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{F16, iq4_xs, q4_k, q5_k};
use lobster_core_tensor::{DType, Shape, Tensor};

const ROWS: usize = 512;
const COLS: usize = 2048;
const EXPERTS: usize = 8;

/// Bytes determinísticos de `dtype` para uma matriz `rows × cols`.
///
/// Os primeiros escalares de cada bloco recebem valores finitos fixos; o
/// restante é pseudoaleatório e só precisa ser reproduzível.
fn blocks(dtype: DType, seed: u64) -> Vec<u8> {
    let (block_bytes, block_values, head) = match dtype {
        DType::IQ4_XS => (iq4_xs::BLOCK_BYTES, iq4_xs::BLOCK_VALUES, 2),
        DType::Q4_K => (q4_k::BLOCK_BYTES, q4_k::BLOCK_VALUES, 4),
        DType::Q5_K => (q5_k::BLOCK_BYTES, q5_k::BLOCK_VALUES, 4),
        other => panic!("tipo sem medição: {other:?}"),
    };
    let count = ROWS * COLS / block_values;
    let mut state = seed;
    let mut out = Vec::with_capacity(count * block_bytes);
    let d = F16::from_f32(0.01).to_bits().to_le_bytes();
    let dmin = F16::from_f32(0.005).to_bits().to_le_bytes();
    for _ in 0..count {
        out.extend_from_slice(&d);
        if head == 4 {
            out.extend_from_slice(&dmin);
        }
        for _ in 0..(block_bytes - head) {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.push((state >> 40) as u8);
        }
    }
    out
}

/// Monta `EXPERTS` matrizes quantizadas de `dtype`.
fn matrices(dtype: DType) -> Vec<Tensor> {
    (0..EXPERTS)
        .map(|index| {
            Tensor::from_quantized(
                dtype,
                Shape::new(vec![ROWS, COLS]),
                blocks(dtype, 0x3000 + index as u64),
            )
            .expect("tensor quantizado")
        })
        .collect()
}

#[test]
#[ignore = "benchmark opt-in"]
fn camada_moe_por_tipo() {
    let input = Tensor::from_f32(
        Shape::new(vec![COLS]),
        (0..COLS).map(|i| (i % 11) as f32 * 0.05 - 0.25).collect(),
    )
    .expect("entrada");
    let backend = CpuBackend::with_threads(4).expect("backend");
    for dtype in [DType::IQ4_XS, DType::Q4_K, DType::Q5_K] {
        // Gate/up: 8 especialistas, um grupo de 16 produtos.
        let weights = matrices(dtype);
        let mut outputs: Vec<Tensor> = (0..2 * EXPERTS)
            .map(|_| Tensor::zeros_f32(Shape::new(vec![ROWS])).expect("saída"))
            .collect();
        let mut products: Vec<(&Tensor, &mut Tensor)> = weights
            .iter()
            .flat_map(|weight| std::iter::once(weight).chain(std::iter::once(weight)))
            .zip(outputs.iter_mut())
            .collect();
        // A primeira chamada paga o repack; as duas seguintes medem o cache.
        backend
            .mat_vec_group(&input, &mut products)
            .expect("primeiro grupo");
        let start = Instant::now();
        for _ in 0..2 {
            backend
                .mat_vec_group(&input, &mut products)
                .expect("mat_vec_group");
        }
        let gate_up = start.elapsed().as_secs_f64() / 2.0;

        // Down: 8 produtos com entradas próprias, como no runtime (um
        // `mat_vec_many` por camada).
        let down = matrices(dtype);
        let mut down_outputs: Vec<Tensor> = (0..EXPERTS)
            .map(|_| Tensor::zeros_f32(Shape::new(vec![ROWS])).expect("saída down"))
            .collect();
        let down_inputs: Vec<Tensor> = (0..EXPERTS)
            .map(|index| {
                Tensor::from_f32(
                    Shape::new(vec![COLS]),
                    (0..COLS)
                        .map(|i| ((i * (index + 5) % 29) as f32 - 14.0) / 15.0)
                        .collect(),
                )
                .expect("entrada down")
            })
            .collect();
        let mut down_products: Vec<(&Tensor, &Tensor, &mut Tensor)> = down
            .iter()
            .zip(down_inputs.iter())
            .zip(down_outputs.iter_mut())
            .map(|((weight, input), output)| (weight, input, output))
            .collect();
        backend
            .mat_vec_many(&mut down_products)
            .expect("primeiro down");
        let start = Instant::now();
        for _ in 0..2 {
            backend.mat_vec_many(&mut down_products).expect("down");
        }
        let down_total = start.elapsed().as_secs_f64() / 2.0;

        let macs = (ROWS * COLS) as f64;
        println!(
            "{}: gate/up {:.3} ms (/16) = {:.3} ms/produto | down {:.3} ms (/8) = {:.3} ms/produto | {:.1} GMAC/s no gate/up",
            dtype.as_str(),
            gate_up * 1e3,
            gate_up * 1e3 / 16.0,
            down_total * 1e3,
            down_total * 1e3 / 8.0,
            macs * 16.0 / gate_up / 1e9,
        );
    }
}
