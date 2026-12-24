//! Testes do caminho paralelo (pool de threads) do backend CPU.

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::q4_k;
use lobster_core_tensor::{DType, Shape, Tensor};

fn values(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            unit * 2.0 - 1.0
        })
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let limit = tolerance * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= limit,
            "saída {index}: obtido {a}, esperado {e} (tolerância {limit})"
        );
    }
}

#[test]
fn mat_vec_paralelo_bate_com_escalar() {
    let single = CpuBackend::default();
    assert_eq!(single.threads(), 1);
    assert_eq!(CpuBackend::with_threads(0).expect("mínimo 1").threads(), 1);
    let parallel = CpuBackend::with_threads(4).expect("pool de threads");
    assert_eq!(parallel.threads(), 4);
    let rows = 128;
    let cols = 1024;

    let dense_weight = Tensor::from_f32(Shape::new(vec![rows, cols]), values(0xAAAA, rows * cols))
        .expect("peso denso");
    let input = Tensor::from_f32(Shape::new(vec![cols]), values(0xBBBB, cols)).expect("entrada");
    let mut out_single = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    let mut out_parallel = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    single
        .mat_vec(&dense_weight, &input, &mut out_single)
        .expect("mat_vec single");
    parallel
        .mat_vec(&dense_weight, &input, &mut out_parallel)
        .expect("mat_vec paralelo");
    assert_close(
        out_parallel.as_f32().expect("F32"),
        out_single.as_f32().expect("F32"),
        1e-6,
    );

    let raw = values(0xCCCC, rows * cols);
    let mut bytes = vec![0u8; rows * cols / q4_k::BLOCK_VALUES * q4_k::BLOCK_BYTES];
    q4_k::quantize_row(&raw, &mut bytes).expect("quantizar Q4_K");
    let quantized =
        Tensor::from_quantized(DType::Q4_K, Shape::new(vec![rows, cols]), bytes).expect("peso");
    let mut q_single = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    let mut q_parallel = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    single
        .mat_vec(&quantized, &input, &mut q_single)
        .expect("mat_vec quantizado single");
    parallel
        .mat_vec(&quantized, &input, &mut q_parallel)
        .expect("mat_vec quantizado paralelo");
    assert_close(
        q_parallel.as_f32().expect("F32"),
        q_single.as_f32().expect("F32"),
        1e-6,
    );
}
