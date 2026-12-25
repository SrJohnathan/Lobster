//! Paridade dos produtos Q4_0/Q8_0 com a desquantização de referência.

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{q4_0, q8_0};
use lobster_core_tensor::{DType, Shape, Tensor};

mod common;
use common::reference_input;

/// Prepara blocos distintos e os respectivos valores de referência.
fn make_weight(dtype: DType, rows: usize, cols: usize) -> (Tensor, Vec<f32>) {
    let mut bytes = Vec::new();
    let mut decoded = Vec::with_capacity(rows * cols);
    for block in 0..rows * cols / 32 {
        let values = std::array::from_fn(|i| (((block * 3 + i * 7) % 43) as f32 - 21.0) / 23.0);
        let mut out = [0.0; 32];
        if dtype == DType::Q4_0 {
            let mut encoded = [0; q4_0::BLOCK_BYTES];
            q4_0::quantize_block(&values, &mut encoded);
            q4_0::dequantize_block(&encoded, &mut out);
            bytes.extend_from_slice(&encoded);
        } else {
            let mut encoded = [0; q8_0::BLOCK_BYTES];
            q8_0::quantize_block(&values, &mut encoded);
            q8_0::dequantize_block(&encoded, &mut out);
            bytes.extend_from_slice(&encoded);
        }
        decoded.extend_from_slice(&out);
    }
    (
        Tensor::from_quantized(dtype, Shape::new(vec![rows, cols]), bytes).expect("peso"),
        decoded,
    )
}

#[test]
fn produtos_e_lotes_concordam_com_referencia() {
    for dtype in [DType::Q4_0, DType::Q8_0] {
        for cols in [32, 96, 2048] {
            let rows = if cols == 2048 { 1536 } else { 13 };
            let (weight, decoded) = make_weight(dtype, rows, cols);
            let values: Vec<f32> = (0..cols)
                .map(|i| ((i * 11 % 29) as f32 - 14.0) / 17.0)
                .collect();
            let input = Tensor::from_f32(Shape::new(vec![cols]), values.clone()).expect("entrada");
            let reference_values = reference_input(dtype, &values);
            for threads in [1, 4] {
                let cpu = CpuBackend::with_threads(threads).expect("pool");
                let mut output = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
                cpu.mat_vec(&weight, &input, &mut output).expect("produto");
                for (row, &actual) in output.as_f32().expect("F32").iter().enumerate() {
                    let terms = decoded[row * cols..(row + 1) * cols]
                        .iter()
                        .zip(&reference_values)
                        .map(|(w, x)| w * x);
                    let expected: f64 = terms.clone().map(f64::from).sum();
                    let magnitude: f64 = terms.map(|v| f64::from(v.abs())).sum();
                    // A ordem de redução SIMD difere da referência escalar.
                    let tolerance = 2e-6 * magnitude + 1e-6;
                    assert!(
                        (f64::from(actual) - expected).abs() <= tolerance,
                        "{dtype:?} cols={cols} row={row} threads={threads}: {actual} vs {expected}"
                    );
                }
            }
            let cpu = CpuBackend::default();
            let batch_input = Tensor::from_f32(
                Shape::new(vec![2, cols]),
                [values.clone(), values.clone()].concat(),
            )
            .expect("lote");
            let mut batch_output =
                Tensor::zeros_f32(Shape::new(vec![2, rows])).expect("saída lote");
            cpu.mat_mul(&weight, &batch_input, &mut batch_output)
                .expect("produto lote");
            let mut single = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
            cpu.mat_vec(&weight, &input, &mut single).expect("produto");
            let expected = single.as_f32().expect("F32");
            for chunk in batch_output.as_f32().expect("F32").chunks_exact(rows) {
                for (&actual, &reference) in chunk.iter().zip(expected) {
                    assert!((actual - reference).abs() <= 1e-5 * (1.0 + reference.abs()));
                }
            }
        }
    }
}

#[test]
fn grupo_q4_0_q8_0_concorda_com_produtos_individuais() {
    let (rows, cols) = (384, 4096);
    let (q4, _) = make_weight(DType::Q4_0, rows, cols);
    let (q8, _) = make_weight(DType::Q8_0, rows, cols);
    let input = Tensor::from_f32(
        Shape::new(vec![cols]),
        (0..cols)
            .map(|i| ((i * 7 % 31) as f32 - 15.0) / 16.0)
            .collect(),
    )
    .expect("entrada");
    let cpu = CpuBackend::with_threads(4).expect("pool");
    let mut a = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    let mut b = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    cpu.mat_vec_group(&input, &mut [(&q4, &mut a), (&q8, &mut b)])
        .expect("grupo");
    for (weight, output) in [(&q4, &a), (&q8, &b)] {
        let mut reference = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        cpu.mat_vec(weight, &input, &mut reference)
            .expect("produto");
        for (&actual, &expected) in output
            .as_f32()
            .expect("F32")
            .iter()
            .zip(reference.as_f32().expect("F32"))
        {
            assert!((actual - expected).abs() <= 1e-5 * (1.0 + expected.abs()));
        }
    }
}
