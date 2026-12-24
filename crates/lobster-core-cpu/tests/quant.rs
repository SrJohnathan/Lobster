//! Testes dos kernels quantizados contra o caminho denso equivalente.

use lobster_core_backend::{Backend, RopeParams, RopeType};
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{q4_0, q4_k, q6_k, q8_0};
use lobster_core_tensor::{DType, F16, Shape, Tensor};

const FORMATS: [DType; 4] = [DType::Q8_0, DType::Q4_0, DType::Q4_K, DType::Q6_K];

/// Quantiza valores row-major no formato pedido.
fn quantize(dtype: DType, values: &[f32]) -> Vec<u8> {
    let mut data = vec![0u8; values.len() / dtype.block_values() * dtype.block_bytes()];
    let result = match dtype {
        DType::Q8_0 => q8_0::quantize_row(values, &mut data),
        DType::Q4_0 => q4_0::quantize_row(values, &mut data),
        DType::Q4_K => q4_k::quantize_row(values, &mut data),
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
    let backend = CpuBackend;
    for dtype in FORMATS {
        let rows = 3;
        let cols = dtype.block_values() * 2;
        let (quantized, dense) = pair(dtype, rows, cols, 0xABCD_1234);
        let input_data = values(0x5555, cols);
        let input = Tensor::from_f32(Shape::new(vec![cols]), input_data).expect("entrada");

        let mut out_quant = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        let mut out_dense = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        backend
            .mat_vec(&quantized, &input, &mut out_quant)
            .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
        backend
            .mat_vec(&dense, &input, &mut out_dense)
            .expect("mat_vec denso");

        assert_close(
            out_quant.as_f32().expect("F32"),
            out_dense.as_f32().expect("F32"),
            1e-4,
        );
    }
}

#[test]
fn mat_vec_quantizado_com_entrada_e_saida_f16() {
    let backend = CpuBackend;
    for dtype in FORMATS {
        let rows = 2;
        let cols = dtype.block_values();
        let (quantized, dense) = pair(dtype, rows, cols, 0x7777);
        let input_data: Vec<F16> = values(0x8888, cols)
            .into_iter()
            .map(F16::from_f32)
            .collect();
        let input = Tensor::from_f16(Shape::new(vec![cols]), input_data).expect("entrada F16");

        let mut out_quant = Tensor::zeros_f16(Shape::new(vec![rows])).expect("saída F16");
        let mut out_dense = Tensor::zeros_f16(Shape::new(vec![rows])).expect("saída F16");
        backend
            .mat_vec(&quantized, &input, &mut out_quant)
            .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
        backend
            .mat_vec(&dense, &input, &mut out_dense)
            .expect("mat_vec denso");

        assert_close(&out_quant.to_f32(), &out_dense.to_f32(), 2e-3);
    }
}

#[test]
fn embedding_quantizado_bate_com_denso() {
    let backend = CpuBackend;
    for dtype in FORMATS {
        let vocab = 3;
        let dim = dtype.block_values();
        let (quantized, dense) = pair(dtype, vocab, dim, 0x9999);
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

#[test]
fn erros_de_forma_e_tipo_quantizado() {
    let backend = CpuBackend;
    // Q8_0 com forma [2, 16]: 32 elementos (múltiplo do bloco), mas colunas não.
    let bytes = quantize(DType::Q8_0, &[0.5f32; 32]);
    let bad_cols = Tensor::from_quantized(DType::Q8_0, Shape::new(vec![2, 16]), bytes).expect("t");
    let input = Tensor::from_f32(Shape::new(vec![16]), vec![1.0; 16]).expect("entrada");
    let mut output = Tensor::zeros_f32(Shape::new(vec![2])).expect("saída");
    let err = backend.mat_vec(&bad_cols, &input, &mut output);
    assert!(matches!(
        err,
        Err(lobster_core_backend::BackendError::ShapeMismatch { op: "mat_vec", .. })
    ));
    assert_eq!(output.as_f32().expect("F32"), &[0.0, 0.0]);

    let dense_weight =
        Tensor::from_f32(Shape::new(vec![32, 32]), vec![0.1; 1024]).expect("peso denso");
    let quantized_input = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![32]),
        quantize(DType::Q8_0, &[0.0f32; 32]),
    )
    .expect("entrada quantizada");
    let mut dense_out = Tensor::zeros_f32(Shape::new(vec![32])).expect("saída");
    let err = backend.mat_vec(&dense_weight, &quantized_input, &mut dense_out);
    assert!(matches!(
        err,
        Err(lobster_core_backend::BackendError::UnsupportedDType {
            op: "mat_vec",
            dtype: DType::Q8_0
        })
    ));

    let mut quantized_out = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![32]),
        quantize(DType::Q8_0, &[0.0f32; 32]),
    )
    .expect("saída quantizada");
    let dense_input = Tensor::from_f32(Shape::new(vec![32]), vec![0.0; 32]).expect("entrada");
    let err = backend.mat_vec(&dense_weight, &dense_input, &mut quantized_out);
    assert!(matches!(
        err,
        Err(lobster_core_backend::BackendError::UnsupportedDType { op: "mat_vec", .. })
    ));

    let table = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![2, 16]),
        quantize(DType::Q8_0, &[0.0f32; 32]),
    )
    .expect("tabela");
    let mut emb_out = Tensor::zeros_f32(Shape::new(vec![16])).expect("saída");
    let err = backend.embedding(&table, 0, &mut emb_out);
    assert!(matches!(
        err,
        Err(lobster_core_backend::BackendError::ShapeMismatch {
            op: "embedding",
            ..
        })
    ));

    let dense_table =
        Tensor::from_f32(Shape::new(vec![2, 32]), vec![1.0; 64]).expect("tabela densa");
    let mut quantized_emb = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![32]),
        quantize(DType::Q8_0, &[0.0f32; 32]),
    )
    .expect("saída quantizada");
    let err = backend.embedding(&dense_table, 0, &mut quantized_emb);
    assert!(matches!(
        err,
        Err(lobster_core_backend::BackendError::UnsupportedDType {
            op: "embedding",
            ..
        })
    ));
}

#[test]
fn operacoes_densas_rejeitam_tensores_quantizados() {
    let backend = CpuBackend;
    let quantized = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![2, 16]),
        quantize(DType::Q8_0, &[0.0f32; 32]),
    )
    .expect("tensor quantizado");
    let quantized_1d = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![32]),
        quantize(DType::Q8_0, &[0.0f32; 32]),
    )
    .expect("tensor quantizado 1D");
    let dense2 = Tensor::zeros_f32(Shape::new(vec![2, 16])).expect("denso");
    let dense1 = Tensor::zeros_f32(Shape::new(vec![32])).expect("denso 1D");
    let mut out2 = Tensor::zeros_f32(Shape::new(vec![2, 16])).expect("saída");
    let mut out1 = Tensor::zeros_f32(Shape::new(vec![32])).expect("saída 1D");
    let err = backend.rms_norm(&quantized_1d, &dense1, 1e-5, &mut out1);
    assert!(matches!(
        err,
        Err(lobster_core_backend::BackendError::UnsupportedDType { op: "rms_norm", .. })
    ));
    let err = backend.swiglu(&quantized, &dense2, &mut out2);
    assert!(matches!(
        err,
        Err(lobster_core_backend::BackendError::UnsupportedDType { op: "swiglu", .. })
    ));
    let err = backend.add(&dense2, &quantized, &mut out2);
    assert!(matches!(
        err,
        Err(lobster_core_backend::BackendError::UnsupportedDType { op: "add", .. })
    ));
    let err = backend.rope(
        &mut quantized.clone(),
        RopeParams {
            position: 0,
            n_heads: 2,
            head_dim: 16,
            rope_dim: 16,
            freq_base: 10_000.0,
            rope_type: RopeType::Normal,
        },
    );
    assert!(matches!(
        err,
        Err(lobster_core_backend::BackendError::UnsupportedDType { op: "rope", .. })
    ));
    let keys = Tensor::zeros_f32(Shape::new(vec![1, 2, 16])).expect("keys");
    let values = Tensor::zeros_f32(Shape::new(vec![1, 2, 16])).expect("values");
    let err = backend.attention(&quantized, &keys, &values, 1, 1.0, &mut out2);
    assert!(matches!(
        err,
        Err(lobster_core_backend::BackendError::UnsupportedDType {
            op: "attention",
            ..
        })
    ));
}
