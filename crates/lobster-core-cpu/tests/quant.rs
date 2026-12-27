//! Testes dos kernels quantizados contra o caminho denso equivalente.

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{q4_0, q4_k, q5_k, q6_k, q8_0};
use lobster_core_tensor::{DType, F16, Shape, Tensor};

mod common;

const FORMATS: [DType; 5] = [
    DType::Q8_0,
    DType::Q4_0,
    DType::Q4_K,
    DType::Q5_K,
    DType::Q6_K,
];

/// Quantiza valores row-major no formato pedido.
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

/// Cria o tensor quantizado e o tensor denso com os mesmos valores decodificados.
fn pair(dtype: DType, rows: usize, cols: usize, seed: u64) -> (Tensor, Tensor) {
    let count = rows * cols;
    let mut state = seed;
    let values: Vec<f32> = (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (unit * 2.0 - 1.0) * 0.5
        })
        .collect();
    let bytes = quantize(dtype, &values);
    let shape = Shape::new(vec![rows, cols]);
    let quantized = Tensor::from_quantized(dtype, shape.clone(), bytes).expect("tensor quantizado");
    let dense = Tensor::from_f32(shape, quantized.to_f32()).expect("tensor denso");
    (quantized, dense)
}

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

/// Tolerância relativa do mat_vec quantizado contra o denso.
///
/// Em `x86_64` com AVX2, Q4_K/Q6_K usam ativações Q8_K (como o llama.cpp),
/// introduzindo erro de quantização nos produtos. Q8_0 experimental usa
/// a ativação reconstruída em `reference_input` para comparação exata.
fn tolerance(dtype: DType) -> f32 {
    // Q4_K, Q5_K e Q6_K usam o kernel AVX2 com ativações Q8_K, que acrescenta
    // o erro da quantização da ativação; os demais ficam na precisão do bloco.
    if matches!(dtype, DType::Q4_K | DType::Q5_K | DType::Q6_K) {
        0.02
    } else {
        1e-4
    }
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
fn mat_vec_quantizado_bate_com_denso() {
    let backend = CpuBackend::default();
    for dtype in FORMATS {
        let rows = 3;
        let cols = dtype.block_values() * 2;
        let (quantized, dense) = pair(dtype, rows, cols, 0xABCD_1234);
        let input_data = values(0x5555, cols);
        let reference = common::reference_input(dtype, &input_data);
        let input = Tensor::from_f32(Shape::new(vec![cols]), input_data).expect("entrada");
        let reference = Tensor::from_f32(Shape::new(vec![cols]), reference).expect("referência");

        let mut out_quant = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        let mut out_dense = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        backend
            .mat_vec(&quantized, &input, &mut out_quant)
            .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
        backend
            .mat_vec(&dense, &reference, &mut out_dense)
            .expect("mat_vec denso");

        assert_close(
            out_quant.as_f32().expect("F32"),
            out_dense.as_f32().expect("F32"),
            tolerance(dtype),
        );
    }
}

#[test]
fn mat_vec_quantizado_com_entrada_e_saida_f16() {
    let backend = CpuBackend::default();
    for dtype in FORMATS {
        let rows = 2;
        let cols = dtype.block_values();
        let (quantized, dense) = pair(dtype, rows, cols, 0x7777);
        let input_data: Vec<F16> = values(0x8888, cols)
            .into_iter()
            .map(F16::from_f32)
            .collect();
        let input = Tensor::from_f16(Shape::new(vec![cols]), input_data).expect("entrada F16");
        let reference = common::reference_input(dtype, &input.to_f32());
        let reference = Tensor::from_f32(Shape::new(vec![cols]), reference).expect("referência");

        let mut out_quant = Tensor::zeros_f16(Shape::new(vec![rows])).expect("saída F16");
        let mut out_dense = Tensor::zeros_f16(Shape::new(vec![rows])).expect("saída F16");
        backend
            .mat_vec(&quantized, &input, &mut out_quant)
            .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
        backend
            .mat_vec(&dense, &reference, &mut out_dense)
            .expect("mat_vec denso");

        assert_close(
            &out_quant.to_f32(),
            &out_dense.to_f32(),
            tolerance(dtype).max(2e-3),
        );
    }
}
