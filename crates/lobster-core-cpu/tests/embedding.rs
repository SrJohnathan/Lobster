//! Testes de embedding quantizado contra o caminho denso equivalente.

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{q4_0, q4_k, q5_k, q6_k, q8_0};
use lobster_core_tensor::{DType, Shape, Tensor};

const FORMATS: [DType; 5] = [
    DType::Q8_0,
    DType::Q4_0,
    DType::Q4_K,
    DType::Q5_K,
    DType::Q6_K,
];

fn quantize(dtype: DType, values: &[f32]) -> Vec<u8> {
    let mut data = vec![0u8; values.len() / dtype.block_values() * dtype.block_bytes()];
    let result = match dtype {
        DType::Q8_0 => q8_0::quantize_row(values, &mut data),
        DType::Q4_0 => q4_0::quantize_row(values, &mut data),
        DType::Q4_K => q4_k::quantize_row(values, &mut data),
        DType::Q5_K => q5_k::quantize_row(values, &mut data),
        DType::Q6_K => q6_k::quantize_row(values, &mut data),
        other => panic!("formato não quantizado: {}", other.as_str()),
    };
    result.expect("quantizar");
    data
}

fn values(seed: u64, count: usize) -> Vec<f32> {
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
fn embedding_quantizado_bate_com_denso() {
    let backend = CpuBackend::default();
    for dtype in FORMATS {
        let vocab = 3;
        let dim = dtype.block_values();
        let raw = values(0x9999, vocab * dim);
        let bytes = quantize(dtype, &raw);
        let shape = Shape::new(vec![vocab, dim]);
        let quantized = Tensor::from_quantized(dtype, shape.clone(), bytes).expect("quantizado");
        let dense = Tensor::from_f32(shape, quantized.to_f32()).expect("denso");
        for token in 0..vocab {
            let mut out_quant = Tensor::zeros_f32(Shape::new(vec![dim])).expect("saída");
            let mut out_dense = Tensor::zeros_f32(Shape::new(vec![dim])).expect("saída");
            backend
                .embedding(&quantized, token, &mut out_quant)
                .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
            backend
                .embedding(&dense, token, &mut out_dense)
                .expect("embedding denso");
            assert_close(
                out_quant.as_f32().expect("F32"),
                out_dense.as_f32().expect("F32"),
                1e-6,
            );
            let mut out_f16 = Tensor::zeros_f16(Shape::new(vec![dim])).expect("saída F16");
            backend
                .embedding(&quantized, token, &mut out_f16)
                .expect("embedding F16");
            assert_close(&out_f16.to_f32(), &out_dense.to_f32(), 2e-3);
        }
    }
}
