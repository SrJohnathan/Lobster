//! Testes de erro com tensores quantizados no backend CPU.

use lobster_core_backend::{Backend, BackendError, RopeParams, RopeType};
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::q8_0;
use lobster_core_tensor::{DType, Shape, Tensor};

fn quantize_q8(values: &[f32]) -> Vec<u8> {
    let mut data = vec![0u8; values.len() / q8_0::BLOCK_VALUES * q8_0::BLOCK_BYTES];
    q8_0::quantize_row(values, &mut data).expect("quantizar Q8_0");
    data
}

#[test]
fn erros_de_forma_e_tipo_quantizado() {
    let backend = CpuBackend::default();
    // Q8_0 com forma [2, 16]: 32 elementos (múltiplo do bloco), mas colunas não.
    let bytes = quantize_q8(&[0.5f32; 32]);
    let bad_cols = Tensor::from_quantized(DType::Q8_0, Shape::new(vec![2, 16]), bytes).expect("t");
    let input = Tensor::from_f32(Shape::new(vec![16]), vec![1.0; 16]).expect("entrada");
    let mut output = Tensor::zeros_f32(Shape::new(vec![2])).expect("saída");
    let err = backend.mat_vec(&bad_cols, &input, &mut output);
    assert!(matches!(
        err,
        Err(BackendError::ShapeMismatch { op: "mat_vec", .. })
    ));
    assert_eq!(output.as_f32().expect("F32"), &[0.0, 0.0]);

    let dense_weight =
        Tensor::from_f32(Shape::new(vec![32, 32]), vec![0.1; 1024]).expect("peso denso");
    let quantized_input = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![32]),
        quantize_q8(&[0.0f32; 32]),
    )
    .expect("entrada quantizada");
    let mut dense_out = Tensor::zeros_f32(Shape::new(vec![32])).expect("saída");
    let err = backend.mat_vec(&dense_weight, &quantized_input, &mut dense_out);
    assert!(matches!(
        err,
        Err(BackendError::UnsupportedDType {
            op: "mat_vec",
            dtype: DType::Q8_0
        })
    ));

    let mut quantized_out = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![32]),
        quantize_q8(&[0.0f32; 32]),
    )
    .expect("saída quantizada");
    let dense_input = Tensor::from_f32(Shape::new(vec![32]), vec![0.0; 32]).expect("entrada");
    let err = backend.mat_vec(&dense_weight, &dense_input, &mut quantized_out);
    assert!(matches!(
        err,
        Err(BackendError::UnsupportedDType { op: "mat_vec", .. })
    ));

    let table = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![2, 16]),
        quantize_q8(&[0.0f32; 32]),
    )
    .expect("tabela");
    let mut emb_out = Tensor::zeros_f32(Shape::new(vec![16])).expect("saída");
    let err = backend.embedding(&table, 0, &mut emb_out);
    assert!(matches!(
        err,
        Err(BackendError::ShapeMismatch {
            op: "embedding",
            ..
        })
    ));

    let dense_table =
        Tensor::from_f32(Shape::new(vec![2, 32]), vec![1.0; 64]).expect("tabela densa");
    let mut quantized_emb = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![32]),
        quantize_q8(&[0.0f32; 32]),
    )
    .expect("saída quantizada");
    let err = backend.embedding(&dense_table, 0, &mut quantized_emb);
    assert!(matches!(
        err,
        Err(BackendError::UnsupportedDType {
            op: "embedding",
            ..
        })
    ));
}

#[test]
fn operacoes_densas_rejeitam_tensores_quantizados() {
    let backend = CpuBackend::default();
    let quantized = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![2, 16]),
        quantize_q8(&[0.0f32; 32]),
    )
    .expect("tensor quantizado");
    let quantized_1d = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![32]),
        quantize_q8(&[0.0f32; 32]),
    )
    .expect("tensor quantizado 1D");
    let dense2 = Tensor::zeros_f32(Shape::new(vec![2, 16])).expect("denso");
    let dense1 = Tensor::zeros_f32(Shape::new(vec![32])).expect("denso 1D");
    let mut out2 = Tensor::zeros_f32(Shape::new(vec![2, 16])).expect("saída");
    let mut out1 = Tensor::zeros_f32(Shape::new(vec![32])).expect("saída 1D");
    let err = backend.rms_norm(&quantized_1d, &dense1, 1e-5, &mut out1);
    assert!(matches!(
        err,
        Err(BackendError::UnsupportedDType { op: "rms_norm", .. })
    ));
    let err = backend.swiglu(&quantized, &dense2, &mut out2);
    assert!(matches!(
        err,
        Err(BackendError::UnsupportedDType { op: "swiglu", .. })
    ));
    let err = backend.add(&dense2, &quantized, &mut out2);
    assert!(matches!(
        err,
        Err(BackendError::UnsupportedDType { op: "add", .. })
    ));
    let mut quantized_clone = quantized.clone();
    let err = backend.rope(
        &mut quantized_clone,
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
        Err(BackendError::UnsupportedDType { op: "rope", .. })
    ));
    let keys = Tensor::zeros_f32(Shape::new(vec![1, 2, 16])).expect("keys");
    let values = Tensor::zeros_f32(Shape::new(vec![1, 2, 16])).expect("values");
    let err = backend.attention(&quantized, &keys, &values, 1, 1.0, &mut out2);
    assert!(matches!(
        err,
        Err(BackendError::UnsupportedDType {
            op: "attention",
            ..
        })
    ));
}

#[test]
fn add_bias_rejeita_tensores_quantizados_e_forma_invalida() {
    let backend = CpuBackend::default();
    let bytes = quantize_q8(&[0.0f32; 32]);
    let mut quantized_input =
        Tensor::from_quantized(DType::Q8_0, Shape::new(vec![32]), bytes.clone()).expect("q");
    let bias = Tensor::from_f32(Shape::new(vec![32]), vec![1.0; 32]).expect("viés");
    assert!(matches!(
        backend.add_bias_in_place(&mut quantized_input, &bias),
        Err(BackendError::UnsupportedDType {
            op: "add_bias_in_place",
            dtype: DType::Q8_0
        })
    ));

    let mut dense = Tensor::from_f32(Shape::new(vec![2, 4]), vec![1.0; 8]).expect("entrada");
    let bias_bad = Tensor::from_f32(Shape::new(vec![3]), vec![1.0; 3]).expect("viés");
    assert!(matches!(
        backend.add_bias_in_place(&mut dense, &bias_bad),
        Err(BackendError::ShapeMismatch {
            op: "add_bias_in_place",
            ..
        })
    ));
    let mut cube = Tensor::from_f32(Shape::new(vec![2, 2, 2]), vec![1.0; 8]).expect("rank 3");
    let bias4 = Tensor::from_f32(Shape::new(vec![4]), vec![1.0; 4]).expect("viés");
    assert!(matches!(
        backend.add_bias_in_place(&mut cube, &bias4),
        Err(BackendError::InvalidRank {
            op: "add_bias_in_place",
            ..
        })
    ));
}
