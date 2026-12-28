//! Diagnóstico de paridade numérica entre `mat_mul` (lote) e `mat_vec` (token).
//!
//! Uso: `cargo run --release -p lobster-core-cpu --example batch_parity`
//! Para cada tipo usado pelo Qwen4, compara cada linha de `mat_mul` com o
//! `mat_vec` da mesma linha e imprime diferença máxima e bits iguais.

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{F16, iq4_xs, q4_k, q5_k, q6_k, q8_0};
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

fn weight(dtype: DType, rows: usize, cols: usize) -> Tensor {
    match dtype {
        DType::F32 => {
            Tensor::from_f32(Shape::new(vec![rows, cols]), pseudo(0x11, rows * cols)).expect("f32")
        }
        DType::F16 => {
            let values: Vec<F16> = pseudo(0x12, rows * cols)
                .into_iter()
                .map(F16::from_f32)
                .collect();
            Tensor::from_f16(Shape::new(vec![rows, cols]), values).expect("f16")
        }
        DType::Q4_K | DType::Q5_K | DType::Q6_K | DType::Q8_0 => {
            let raw = pseudo(0x13, rows * cols);
            let blocks_per_row = cols / dtype.block_values();
            let row_bytes = blocks_per_row * dtype.block_bytes();
            let mut bytes = vec![0u8; rows * row_bytes];
            for row in 0..rows {
                let src = &raw[row * cols..(row + 1) * cols];
                let dst = &mut bytes[row * row_bytes..(row + 1) * row_bytes];
                match dtype {
                    DType::Q4_K => q4_k::quantize_row(src, dst).expect("q4_k"),
                    DType::Q5_K => q5_k::quantize_row(src, dst).expect("q5_k"),
                    DType::Q6_K => q6_k::quantize_row(src, dst).expect("q6_k"),
                    DType::Q8_0 => q8_0::quantize_row(src, dst).expect("q8_0"),
                    _ => unreachable!(),
                }
            }
            Tensor::from_quantized(dtype, Shape::new(vec![rows, cols]), bytes).expect("quant")
        }
        DType::IQ4_XS => {
            let blocks = rows * cols / dtype.block_values();
            Tensor::from_quantized(
                dtype,
                Shape::new(vec![rows, cols]),
                raw_blocks(dtype, blocks),
            )
            .expect("iq4_xs")
        }
        other => panic!("tipo não coberto: {other:?}"),
    }
}

fn compare(dtype: DType, rows: usize, cols: usize, batch: usize, threads: usize) {
    let backend = CpuBackend::with_repack_limit(threads, usize::MAX).expect("backend");
    let weight = weight(dtype, rows, cols);
    let input = Tensor::from_f32(Shape::new(vec![batch, cols]), pseudo(0xBEEF, batch * cols))
        .expect("entrada");
    let mut output = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída");
    backend
        .mat_mul(&weight, &input, &mut output)
        .expect("mat_mul");
    let out = output.as_f32().expect("F32").to_vec();
    let input_data = input.as_f32().expect("F32");
    let mut max_diff = 0.0f32;
    let mut diff_bits = 0usize;
    let mut worst = 0.0f32;
    for token in 0..batch {
        let row_input = Tensor::from_f32(
            Shape::new(vec![cols]),
            input_data[token * cols..(token + 1) * cols].to_vec(),
        )
        .expect("linha");
        let mut single = Tensor::zeros_f32(Shape::new(vec![rows])).expect("ref");
        backend
            .mat_vec(&weight, &row_input, &mut single)
            .expect("mat_vec");
        let single = single.as_f32().expect("F32");
        for (a, b) in out[token * rows..(token + 1) * rows].iter().zip(single) {
            let diff = (a - b).abs();
            if a.to_bits() != b.to_bits() {
                diff_bits += 1;
            }
            if diff > max_diff {
                max_diff = diff;
                worst = b.abs().max(1e-6);
            }
        }
    }
    println!(
        "{dtype:?} [{rows}x{cols}] batch={batch} t={threads}: bits_diferentes={diff_bits}/{} max_diff={max_diff:.3e} rel~{:.2e}",
        batch * rows,
        max_diff / worst
    );
}

fn compare_id(dtype: DType, rows: usize, cols: usize, assigns: usize, threads: usize) {
    let backend = CpuBackend::with_repack_limit(threads, usize::MAX).expect("backend");
    let weight = weight(dtype, rows, cols);
    let input = Tensor::from_f32(
        Shape::new(vec![assigns, cols]),
        pseudo(0xCAFE, assigns * cols),
    )
    .expect("entrada");
    let ids = vec![0usize; assigns];
    let row_map: Vec<usize> = (0..assigns).collect();
    let mut output = Tensor::zeros_f32(Shape::new(vec![assigns, rows])).expect("saída");
    backend
        .mat_mul_id(
            std::slice::from_ref(&weight),
            &input,
            &row_map,
            &ids,
            &mut output,
        )
        .expect("mat_mul_id");
    let out = output.as_f32().expect("F32").to_vec();
    let input_data = input.as_f32().expect("F32");
    let mut bits = 0usize;
    let mut max_abs = 0.0f32;
    for token in 0..assigns {
        let row_input = Tensor::from_f32(
            Shape::new(vec![cols]),
            input_data[token * cols..(token + 1) * cols].to_vec(),
        )
        .expect("linha");
        let mut single = Tensor::zeros_f32(Shape::new(vec![rows])).expect("ref");
        backend
            .mat_vec(&weight, &row_input, &mut single)
            .expect("mat_vec");
        let single = single.as_f32().expect("F32");
        for (a, b) in out[token * rows..(token + 1) * rows].iter().zip(single) {
            if a.to_bits() != b.to_bits() {
                bits += 1;
            }
            max_abs = max_abs.max((a - b).abs());
        }
    }
    println!(
        "id {dtype:?} [{rows}x{cols}] assigns={assigns} t={threads}: bits_diferentes={bits}/{} max_diff={max_abs:.3e}",
        assigns * rows
    );
}

fn main() {
    let rows = 256;
    let cols = 512;
    for threads in [4usize] {
        for assigns in [1usize, 2, 3, 4, 5, 8] {
            for dtype in [DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::IQ4_XS] {
                compare_id(dtype, rows, cols, assigns, threads);
            }
        }
    }
    for threads in [1usize, 4] {
        for batch in [1usize, 2, 4, 5] {
            for dtype in [
                DType::Q8_0,
                DType::F32,
                DType::F16,
                DType::Q4_K,
                DType::Q5_K,
                DType::Q6_K,
                DType::IQ4_XS,
            ] {
                compare(dtype, rows, cols, batch, threads);
            }
        }
    }
    let _ = iq4_xs::BLOCK_BYTES;
}
