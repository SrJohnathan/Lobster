//! Paridade de produtos densos em lote com referência escalar.

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{F16, Shape, Tensor};

#[test]
fn dense_f16_and_f32_match_scalar_with_tail_and_threads() {
    let (batch, rows, cols) = (200, 64, 83);
    let weights: Vec<f32> = (0..rows * cols)
        .map(|i| (i % 31) as f32 * 0.01 - 0.15)
        .collect();
    let input: Vec<f32> = (0..batch * cols)
        .map(|i| (i % 19) as f32 * 0.02 - 0.18)
        .collect();
    let half: Vec<F16> = weights.iter().copied().map(F16::from_f32).collect();
    let shapes = Shape::new(vec![rows, cols]);
    let f32_weight = Tensor::from_f32(shapes.clone(), weights.clone()).unwrap();
    let f16_weight = Tensor::from_f16(shapes, half.clone()).unwrap();
    let x = Tensor::from_f32(Shape::new(vec![batch, cols]), input.clone()).unwrap();
    let backend = CpuBackend::with_threads(3).unwrap();
    for (weight, reference) in [
        (f32_weight, weights),
        (f16_weight, half.iter().map(|v| v.to_f32()).collect()),
    ] {
        let mut out = Tensor::zeros_f32(Shape::new(vec![batch, rows])).unwrap();
        backend.mat_mul(&weight, &x, &mut out).unwrap();
        let values = out.as_f32().unwrap();
        for t in 0..batch {
            for r in 0..rows {
                let expected: f32 = reference[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(&input[t * cols..(t + 1) * cols])
                    .map(|(a, b)| a * b)
                    .sum();
                assert!((values[t * rows + r] - expected).abs() < 1e-5 * (1.0 + expected.abs()));
            }
        }
    }
}
