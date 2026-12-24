//! Testes de criação e acesso a tensores quantizados.

use lobster_core_quant::{q4_0, q4_k, q6_k, q8_0};
use lobster_core_tensor::{DType, Shape, Tensor, TensorError};

/// Quantiza um vetor de zeros no formato informado.
fn zero_blocks(dtype: DType, blocks: usize) -> Vec<u8> {
    let values = vec![0.0f32; dtype.block_values() * blocks];
    let mut data = vec![0u8; dtype.block_bytes() * blocks];
    let result = match dtype {
        DType::Q8_0 => q8_0::quantize_row(&values, &mut data),
        DType::Q4_0 => q4_0::quantize_row(&values, &mut data),
        DType::Q4_K => q4_k::quantize_row(&values, &mut data),
        DType::Q6_K => q6_k::quantize_row(&values, &mut data),
        other => panic!("tipo não quantizado: {}", other.as_str()),
    };
    result.expect("quantizar zeros");
    data
}

#[test]
fn cria_tensor_q8_0_e_acessa_valores() {
    let original: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 8.0).collect();
    let mut data = vec![0u8; 2 * q8_0::BLOCK_BYTES];
    q8_0::quantize_row(&original, &mut data).expect("quantizar Q8_0");
    let expected = {
        let mut out = vec![0.0f32; 64];
        q8_0::dequantize_row(&data, &mut out).expect("dequantizar referência");
        out
    };

    let tensor = Tensor::from_quantized(DType::Q8_0, Shape::new(vec![2, 32]), data.clone())
        .expect("tensor quantizado");
    assert_eq!(tensor.dtype(), DType::Q8_0);
    assert_eq!(tensor.len(), 64);
    assert_eq!(tensor.shape().dims(), &[2, 32]);
    assert_eq!(tensor.as_bytes(), Some(data.as_slice()));
    assert!(tensor.as_f32().is_none());
    assert!(tensor.as_f16().is_none());
    assert_eq!(tensor.to_f32(), expected);
    for index in [0usize, 1, 31, 32, 47, 63] {
        assert_eq!(
            tensor.get_f32(index),
            Some(expected[index]),
            "índice {index}"
        );
    }
    assert_eq!(tensor.get_f32(64), None);

    let mut reshaped = tensor;
    reshaped.reshape(Shape::new(vec![64])).expect("reshape");
    assert_eq!(reshaped.len(), 64);
    assert!(reshaped.reshape(Shape::new(vec![8, 9])).is_err());
}

#[test]
fn todos_os_formatos_quantizados_sao_aceitos() {
    for (dtype, blocks) in [
        (DType::Q8_0, 2),
        (DType::Q4_0, 3),
        (DType::Q4_K, 1),
        (DType::Q6_K, 2),
    ] {
        let data = zero_blocks(dtype, blocks);
        let elements = dtype.block_values() * blocks;
        let tensor = Tensor::from_quantized(dtype, Shape::new(vec![elements]), data)
            .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
        assert_eq!(tensor.dtype(), dtype);
        assert_eq!(tensor.len(), elements);
        assert_eq!(
            tensor.as_bytes().map(<[u8]>::len),
            Some(dtype.block_bytes() * blocks)
        );
        assert!(tensor.to_f32().iter().all(|value| *value == 0.0));
    }
}

#[test]
fn validacoes_de_criacao_quantizada() {
    let data = zero_blocks(DType::Q8_0, 1);
    let err = Tensor::from_quantized(DType::F32, Shape::new(vec![32]), data.clone());
    assert!(matches!(
        err,
        Err(TensorError::NotQuantized { dtype: DType::F32 })
    ));

    let err = Tensor::from_quantized(DType::Q8_0, Shape::new(vec![31]), data.clone());
    assert!(matches!(
        err,
        Err(TensorError::QuantizedElementCount {
            dtype: DType::Q8_0,
            elements: 31,
            block_values: 32,
        })
    ));

    let err = Tensor::from_quantized(DType::Q8_0, Shape::new(vec![32]), vec![0u8; 33]);
    assert!(matches!(
        err,
        Err(TensorError::QuantizedByteLength {
            dtype: DType::Q8_0,
            expected: 34,
            actual: 33,
        })
    ));

    let err = Tensor::from_quantized(DType::Q8_0, Shape::new(vec![usize::MAX, 2]), data);
    assert!(matches!(err, Err(TensorError::ElementCountOverflow { .. })));
}

#[test]
fn q4_k_e_q6_k_roundtrip_pelo_tensor() {
    for dtype in [DType::Q4_K, DType::Q6_K] {
        let count = dtype.block_values() * 2;
        let original: Vec<f32> = (0..count)
            .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
            .collect();
        let mut data = vec![0u8; dtype.block_bytes() * 2];
        match dtype {
            DType::Q4_K => q4_k::quantize_row(&original, &mut data).expect("quantizar Q4_K"),
            DType::Q6_K => q6_k::quantize_row(&original, &mut data).expect("quantizar Q6_K"),
            _ => unreachable!(),
        }
        let tensor = Tensor::from_quantized(dtype, Shape::new(vec![2, dtype.block_values()]), data)
            .expect("tensor");
        let decoded = tensor.to_f32();
        assert_eq!(decoded.len(), count);
        for (index, value) in decoded.iter().enumerate() {
            assert_eq!(tensor.get_f32(index), Some(*value));
            assert!(value.is_finite(), "valor não finito em {index}");
        }
        let max_abs = original.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        let max_error = original
            .iter()
            .zip(decoded.iter())
            .fold(0.0f32, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(
            max_error <= 0.15 * max_abs,
            "{}: erro máximo {max_error}",
            dtype.as_str()
        );
    }
}

#[test]
fn tensor_quantizado_compartilhado_le_sem_copiar() {
    use std::sync::Arc;

    use lobster_core_tensor::SharedBytes;

    let dtype = DType::Q8_0;
    let shape = Shape::new(vec![2, 32]);
    let values: Vec<f32> = (0..64).map(|i| (i as f32 * 0.1).sin()).collect();
    let mut data = vec![0u8; 64 / dtype.block_values() * dtype.block_bytes()];
    q8_0::quantize_row(&values, &mut data).expect("quantizar Q8_0");
    let source: SharedBytes = Arc::new(data.clone());
    let shared = Tensor::from_quantized_shared(dtype, shape.clone(), source, 0, data.len())
        .expect("tensor compartilhado");
    let owned = Tensor::from_quantized(dtype, shape, data.clone()).expect("tensor próprio");
    assert_eq!(shared, owned);
    assert_eq!(shared.as_bytes().expect("bytes"), data.as_slice());
    assert_eq!(shared.to_f32(), owned.to_f32());
    assert_eq!(shared.get_f32(5), owned.get_f32(5));

    // Fatia com offset no meio de uma fonte maior.
    let mut padded = vec![0xAAu8; 7];
    padded.extend_from_slice(&data);
    let shifted = Tensor::from_quantized_shared(
        dtype,
        Shape::new(vec![2, 32]),
        Arc::new(padded),
        7,
        data.len(),
    )
    .expect("fatia deslocada");
    assert_eq!(shifted.as_bytes().expect("bytes"), data.as_slice());

    let err = Tensor::from_quantized_shared(
        dtype,
        Shape::new(vec![2, 32]),
        Arc::new(vec![0u8; 10]),
        0,
        10,
    );
    assert!(matches!(err, Err(TensorError::QuantizedByteLength { .. })));
    let err = Tensor::from_quantized_shared(
        dtype,
        Shape::new(vec![2, 32]),
        Arc::new(data.clone()),
        1,
        data.len(),
    );
    assert!(matches!(
        err,
        Err(TensorError::SharedRangeOutOfBounds { .. })
    ));
}
