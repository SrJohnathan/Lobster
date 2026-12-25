//! Testes de validação e erros recuperáveis do backend Vulkan.

mod common;

use common::{backend_or_skip, quantize, t32};
use lobster_core_backend::{Backend, BackendError, RopeParams, RopeType};
use lobster_core_tensor::{DType, Shape, Tensor};

fn rope_params() -> RopeParams {
    RopeParams {
        position: 1,
        n_heads: 1,
        head_dim: 4,
        rope_dim: 4,
        freq_base: 10_000.0,
        rope_type: RopeType::Normal,
    }
}

#[test]
fn ranks_e_formas_invalidas_sao_rejeitados() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let weight = t32(&[2, 3], &[1.0; 6]);
    let input = t32(&[3], &[1.0; 3]);
    let mut bad_output = Tensor::zeros_f32(Shape::new(vec![3])).expect("saída");
    assert!(matches!(
        vulkan.mat_vec(&weight, &input, &mut bad_output),
        Err(BackendError::ShapeMismatch { op: "mat_vec", .. })
    ));

    let mut good_output = Tensor::zeros_f32(Shape::new(vec![2])).expect("saída");
    assert!(matches!(
        vulkan.mat_vec(&t32(&[3], &[1.0; 3]), &input, &mut good_output),
        Err(BackendError::InvalidRank {
            op: "mat_vec",
            actual: 1,
            ..
        })
    ));

    let a = t32(&[2], &[1.0, 2.0]);
    let b = t32(&[3], &[1.0, 2.0, 3.0]);
    let mut out = Tensor::zeros_f32(Shape::new(vec![2])).expect("saída");
    assert!(matches!(
        vulkan.add(&a, &b, &mut out),
        Err(BackendError::ShapeMismatch { op: "add", .. })
    ));
    let mut out3 = Tensor::zeros_f32(Shape::new(vec![3])).expect("saída");
    assert!(matches!(
        vulkan.swiglu(&a, &a, &mut out3),
        Err(BackendError::ShapeMismatch { op: "swiglu", .. })
    ));
}

#[test]
fn parametros_invalidos_sao_rejeitados() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let input = t32(&[4], &[1.0; 4]);
    let weight = t32(&[4], &[1.0; 4]);
    let mut out = Tensor::zeros_f32(Shape::new(vec![4])).expect("saída");
    assert!(matches!(
        vulkan.rms_norm(&input, &weight, 0.0, &mut out),
        Err(BackendError::InvalidParameter {
            op: "rms_norm",
            name: "epsilon"
        })
    ));
    assert!(matches!(
        vulkan.rms_norm(&input, &weight, f32::NAN, &mut out),
        Err(BackendError::InvalidParameter {
            op: "rms_norm",
            name: "epsilon"
        })
    ));

    let mut rope = t32(&[1, 4], &[1.0; 4]);
    let mut odd = rope_params();
    odd.rope_dim = 3;
    assert!(matches!(
        vulkan.rope(&mut rope, odd),
        Err(BackendError::InvalidParameter {
            op: "rope",
            name: "rope_dim"
        })
    ));
    let mut too_big = rope_params();
    too_big.rope_dim = 6;
    assert!(matches!(
        vulkan.rope(&mut rope, too_big),
        Err(BackendError::InvalidParameter {
            op: "rope",
            name: "rope_dim"
        })
    ));
    let mut bad_base = rope_params();
    bad_base.freq_base = 0.0;
    assert!(matches!(
        vulkan.rope(&mut rope, bad_base),
        Err(BackendError::InvalidParameter {
            op: "rope",
            name: "freq_base"
        })
    ));

    let mut batch_rope = t32(&[0, 1, 4], &[]);
    assert!(matches!(
        vulkan.rope_batch(&mut batch_rope, rope_params()),
        Err(BackendError::InvalidParameter {
            op: "rope_batch",
            name: "lote"
        })
    ));
    let mut batch_rope = t32(&[2, 1, 4], &[1.0; 8]);
    let mut overflow = rope_params();
    overflow.position = usize::MAX;
    assert!(matches!(
        vulkan.rope_batch(&mut batch_rope, overflow),
        Err(BackendError::InvalidParameter {
            op: "rope_batch",
            name: "position"
        })
    ));
}

#[test]
fn atencao_e_embedding_rejeitam_parametros_e_tokens_invalidos() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let query = t32(&[1, 2], &[1.0, 0.0]);
    let keys = t32(&[1, 2, 2], &[1.0, 0.0, 0.0, 1.0]);
    let values_t = t32(&[1, 2, 2], &[1.0, 0.0, 0.0, 1.0]);
    let mut out = Tensor::zeros_f32(Shape::new(vec![1, 2])).expect("saída");
    assert!(matches!(
        vulkan.attention(&query, &keys, &values_t, 0, 1.0, &mut out),
        Err(BackendError::InvalidParameter {
            op: "attention",
            name: "seq_len"
        })
    ));
    assert!(matches!(
        vulkan.attention(&query, &keys, &values_t, 3, 1.0, &mut out),
        Err(BackendError::InvalidParameter {
            op: "attention",
            name: "seq_len"
        })
    ));
    assert!(matches!(
        vulkan.attention(&query, &keys, &values_t, 1, f32::INFINITY, &mut out),
        Err(BackendError::InvalidParameter {
            op: "attention",
            name: "scale"
        })
    ));

    let batch_query = t32(&[2, 1, 2], &[1.0; 4]);
    let batch_out = Tensor::zeros_f32(Shape::new(vec![2, 1, 2])).expect("saída");
    let mut batch_out = batch_out;
    assert!(matches!(
        vulkan.attention_batch(&batch_query, &keys, &values_t, 1, 1.0, &mut batch_out),
        Err(BackendError::ShapeMismatch {
            op: "attention_batch",
            ..
        })
    ));

    let table = t32(&[3, 2], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let mut row = Tensor::zeros_f32(Shape::new(vec![2])).expect("linha");
    assert!(matches!(
        vulkan.embedding(&table, 3, &mut row),
        Err(BackendError::InvalidParameter {
            op: "embedding",
            name: "token"
        })
    ));
    let mut batch_rows = Tensor::zeros_f32(Shape::new(vec![2, 2])).expect("lote");
    assert!(matches!(
        vulkan.embedding_batch(&table, &[], &mut batch_rows),
        Err(BackendError::InvalidParameter {
            op: "embedding_batch",
            name: "tokens"
        })
    ));
    assert!(matches!(
        vulkan.embedding_batch(&table, &[2, 9], &mut batch_rows),
        Err(BackendError::InvalidParameter {
            op: "embedding",
            name: "token"
        }) | Err(BackendError::InvalidParameter {
            op: "embedding_batch",
            name: "token"
        })
    ));
}

#[test]
fn dtype_quantizado_invalido_e_forma_de_matriz_sao_rejeitados() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let quantized = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![2, 32]),
        quantize(DType::Q8_0, &[0.25; 64]),
    )
    .expect("quantizado");
    let input = t32(&[32], &[0.5; 32]);
    let mut out = Tensor::zeros_f32(Shape::new(vec![2])).expect("saída");
    let quantized_vec = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![32]),
        quantize(DType::Q8_0, &[0.25; 32]),
    )
    .expect("quantizado vetor");
    let mut norm_out = Tensor::zeros_f32(Shape::new(vec![32])).expect("saída");
    assert!(matches!(
        vulkan.rms_norm(&quantized_vec, &t32(&[32], &[1.0; 32]), 1e-5, &mut norm_out),
        Err(BackendError::UnsupportedDType {
            op: "rms_norm",
            dtype: DType::Q8_0
        })
    ));
    assert!(matches!(
        vulkan.mat_vec(&quantized, &input, &mut out),
        Ok(())
    ));

    // Tabela Q4_K com 256 valores totais (2 linhas de 128), mas cada linha não
    // é múltipla do bloco de 256 valores: o embedding precisa rejeitar.
    let table = Tensor::from_quantized(
        DType::Q4_K,
        Shape::new(vec![2, 128]),
        quantize(DType::Q4_K, &[0.1; 256]),
    )
    .expect("tabela");
    let mut row = Tensor::zeros_f32(Shape::new(vec![128])).expect("linha");
    assert!(matches!(
        vulkan.embedding(&table, 0, &mut row),
        Err(BackendError::ShapeMismatch {
            op: "embedding",
            ..
        })
    ));
    let mut batch = Tensor::zeros_f32(Shape::new(vec![1, 128])).expect("lote");
    assert!(matches!(
        vulkan.embedding_batch(&table, &[1], &mut batch),
        Err(BackendError::ShapeMismatch {
            op: "embedding_batch",
            ..
        })
    ));
}

#[test]
fn mat_mul_com_lote_vazio_e_rejeitado() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let weight = t32(&[2, 3], &[1.0; 6]);
    let input = t32(&[0, 3], &[]);
    let mut out = Tensor::zeros_f32(Shape::new(vec![0, 2])).expect("saída");
    assert!(matches!(
        vulkan.mat_mul(&weight, &input, &mut out),
        Err(BackendError::InvalidParameter {
            op: "mat_mul",
            name: "lote"
        })
    ));
}

#[test]
fn metricas_sao_zeradas_e_contam_nova_operacao() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let a = t32(&[4], &[1.0, 2.0, 3.0, 4.0]);
    let b = t32(&[4], &[4.0, 3.0, 2.0, 1.0]);
    let mut out = Tensor::zeros_f32(Shape::new(vec![4])).expect("saída");
    vulkan.add(&a, &b, &mut out).expect("add");
    assert!(vulkan.metrics().dispatches >= 1);
    assert!(vulkan.metrics().total_ns > 0);
    vulkan.reset_metrics();
    let metrics = vulkan.metrics();
    assert_eq!(metrics.dispatches, 0);
    assert_eq!(metrics.upload_bytes, 0);
    assert_eq!(metrics.download_bytes, 0);
    assert_eq!(metrics.total_ns, 0);
    vulkan.add(&a, &b, &mut out).expect("add");
    let metrics = vulkan.metrics();
    assert_eq!(metrics.dispatches, 1);
    assert!(metrics.upload_bytes > 0);
    assert_eq!(metrics.download_bytes, 16);
}
