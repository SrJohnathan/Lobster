//! Testes de validação de forma e parâmetros do backend CPU.

use lobster_core_backend::{Backend, BackendError, RopeParams, RopeType};
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{Shape, Tensor};

fn t(dims: &[usize], data: &[f32]) -> Tensor {
    Tensor::from_f32(Shape::new(dims), data.to_vec()).expect("tensor válido")
}

fn zeros(dims: &[usize]) -> Tensor {
    Tensor::zeros_f32(Shape::new(dims)).expect("tensor válido")
}

#[test]
fn mat_vec_rejeita_rank_e_formas() {
    let backend = CpuBackend::default();
    let weight = t(&[2, 3], &[0.0; 6]);
    let input = t(&[3], &[0.0; 3]);
    let mut out = zeros(&[2]);

    let rank = backend.mat_vec(&input, &input, &mut out);
    assert!(matches!(
        rank,
        Err(BackendError::InvalidRank {
            op: "mat_vec",
            actual: 1,
            ..
        })
    ));

    let mut wrong_input = t(&[2], &[0.0; 2]);
    let mismatch = backend.mat_vec(&weight, &wrong_input, &mut out);
    assert!(matches!(mismatch, Err(BackendError::ShapeMismatch { .. })));

    let mut wrong_out = zeros(&[3]);
    let mismatch = backend.mat_vec(&weight, &input, &mut wrong_out);
    assert!(matches!(mismatch, Err(BackendError::ShapeMismatch { .. })));

    // Garante que a saída não foi alterada em caso de erro.
    wrong_input.as_f32_mut().expect("F32")[0] = 1.0;
    let _ = backend.mat_vec(&weight, &wrong_input, &mut out);
    assert_eq!(out.as_f32().expect("F32"), &[0.0, 0.0]);
}

#[test]
fn rms_norm_rejeita_forma_e_epsilon() {
    let backend = CpuBackend::default();
    let input = t(&[2], &[1.0, 2.0]);
    let weight = t(&[2], &[1.0, 1.0]);
    let mut out = zeros(&[2]);

    assert!(matches!(
        backend.rms_norm(&input, &weight, 0.0, &mut out),
        Err(BackendError::InvalidParameter {
            op: "rms_norm",
            name: "epsilon"
        })
    ));
    assert!(matches!(
        backend.rms_norm(&input, &weight, f32::NAN, &mut out),
        Err(BackendError::InvalidParameter {
            op: "rms_norm",
            name: "epsilon"
        })
    ));

    let wrong_weight = t(&[3], &[1.0, 1.0, 1.0]);
    assert!(matches!(
        backend.rms_norm(&input, &wrong_weight, 1e-5, &mut out),
        Err(BackendError::ShapeMismatch { .. })
    ));
}

#[test]
fn rope_rejeita_parametros_e_forma() {
    let backend = CpuBackend::default();
    let mut data = t(&[1, 4], &[1.0, 2.0, 3.0, 4.0]);

    for rope_dim in [0usize, 3, 6] {
        let result = backend.rope(
            &mut data,
            RopeParams {
                position: 1,
                n_heads: 1,
                head_dim: 4,
                rope_dim,
                freq_base: 10_000.0,
                rope_type: RopeType::Normal,
            },
        );
        assert!(
            matches!(
                result,
                Err(BackendError::InvalidParameter {
                    op: "rope",
                    name: "rope_dim"
                })
            ),
            "rope_dim {rope_dim}"
        );
    }
    assert!(matches!(
        backend.rope(
            &mut data,
            RopeParams {
                position: 1,
                n_heads: 1,
                head_dim: 4,
                rope_dim: 4,
                freq_base: 0.0,
                rope_type: RopeType::Normal,
            },
        ),
        Err(BackendError::InvalidParameter {
            op: "rope",
            name: "freq_base"
        })
    ));
    assert!(matches!(
        backend.rope(
            &mut data,
            RopeParams {
                position: 1,
                n_heads: 2,
                head_dim: 4,
                rope_dim: 4,
                freq_base: 10_000.0,
                rope_type: RopeType::Normal,
            },
        ),
        Err(BackendError::ShapeMismatch { .. })
    ));
}

#[test]
fn attention_rejeita_formas_e_seq_len() {
    let backend = CpuBackend::default();
    let query = t(&[2, 2], &[0.0; 4]);
    let keys = t(&[1, 3, 2], &[0.0; 6]);
    let values = t(&[1, 3, 2], &[0.0; 6]);
    let mut out = zeros(&[2, 2]);

    let bad_keys = t(&[3, 3, 2], &[0.0; 18]);
    let bad_values = t(&[3, 3, 2], &[0.0; 18]);
    let bad_group = backend.attention(&query, &bad_keys, &bad_values, 1, 1.0, &mut out);
    assert!(matches!(bad_group, Err(BackendError::ShapeMismatch { .. })));

    let query1 = t(&[1, 2], &[0.0; 2]);
    let mut out1 = zeros(&[1, 2]);
    for seq_len in [0usize, 4] {
        let result = backend.attention(&query1, &keys, &values, seq_len, 1.0, &mut out1);
        assert!(
            matches!(
                result,
                Err(BackendError::InvalidParameter {
                    op: "attention",
                    name: "seq_len"
                })
            ),
            "seq_len {seq_len}"
        );
    }
    let wrong_values = t(&[1, 2, 2], &[0.0; 4]);
    assert!(matches!(
        backend.attention(&query1, &keys, &wrong_values, 1, 1.0, &mut out1),
        Err(BackendError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        backend.attention(&query1, &keys, &values, 1, f32::INFINITY, &mut out1),
        Err(BackendError::InvalidParameter {
            op: "attention",
            name: "scale"
        })
    ));
}

#[test]
fn swiglu_add_embedding_rejeitam_formas() {
    let backend = CpuBackend::default();
    let a = t(&[2], &[1.0, 2.0]);
    let b = t(&[3], &[1.0, 2.0, 3.0]);
    let mut out = zeros(&[2]);

    assert!(matches!(
        backend.swiglu(&a, &b, &mut out),
        Err(BackendError::ShapeMismatch { op: "swiglu", .. })
    ));
    assert!(matches!(
        backend.add(&a, &b, &mut out),
        Err(BackendError::ShapeMismatch { op: "add", .. })
    ));

    let table = t(&[2, 3], &[0.0; 6]);
    let mut row = zeros(&[3]);
    assert!(matches!(
        backend.embedding(&table, 2, &mut row),
        Err(BackendError::InvalidParameter {
            op: "embedding",
            name: "token"
        })
    ));
    let mut wrong_row = zeros(&[2]);
    assert!(matches!(
        backend.embedding(&table, 0, &mut wrong_row),
        Err(BackendError::ShapeMismatch { .. })
    ));
}
