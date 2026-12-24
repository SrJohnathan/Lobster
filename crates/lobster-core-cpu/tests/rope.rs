//! Testes das duas convenções de pareamento do RoPE (`Normal` e `Neox`).

use lobster_core_backend::{Backend, RopeParams, RopeType};
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{Shape, Tensor};

/// Cria um tensor F32 a partir das dimensões e dados.
fn t32(dims: &[usize], data: &[f32]) -> Tensor {
    Tensor::from_f32(Shape::new(dims), data.to_vec()).expect("tensor F32 válido")
}

/// Compara vetores com tolerância absoluta explícita.
fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "tamanhos diferentes");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance,
            "índice {index}: obtido {a}, esperado {e}, tolerância {tolerance}"
        );
    }
}

#[test]
fn rope_rota_pares_neox() {
    let backend = CpuBackend::default();

    // Posição zero não altera nada.
    let mut identity = t32(&[1, 4], &[1.0, 2.0, 3.0, 4.0]);
    backend
        .rope(
            &mut identity,
            RopeParams {
                position: 0,
                n_heads: 1,
                head_dim: 4,
                rope_dim: 4,
                freq_base: 10_000.0,
                rope_type: RopeType::Neox,
            },
        )
        .expect("rope");
    assert_close(identity.as_f32().expect("F32"), &[1.0, 2.0, 3.0, 4.0], 1e-6);

    // rope_dim = 4, head_dim = 4, posição 1: par (0, 2) gira por 1 rad.
    let mut data = t32(&[1, 4], &[1.0, 0.0, 0.0, 0.0]);
    backend
        .rope(
            &mut data,
            RopeParams {
                position: 1,
                n_heads: 1,
                head_dim: 4,
                rope_dim: 4,
                freq_base: 10_000.0,
                rope_type: RopeType::Neox,
            },
        )
        .expect("rope");
    assert_close(
        data.as_f32().expect("F32"),
        &[1.0f32.cos(), 0.0, 1.0f32.sin(), 0.0],
        1e-6,
    );

    // rope_dim = 2 em head_dim = 4: apenas o par (0, 1) gira; resto intacto.
    let mut partial = t32(&[1, 4], &[1.0, 0.0, 5.0, 6.0]);
    backend
        .rope(
            &mut partial,
            RopeParams {
                position: 1,
                n_heads: 1,
                head_dim: 4,
                rope_dim: 2,
                freq_base: 10_000.0,
                rope_type: RopeType::Neox,
            },
        )
        .expect("rope");
    assert_close(
        partial.as_f32().expect("F32"),
        &[1.0f32.cos(), 1.0f32.sin(), 5.0, 6.0],
        1e-6,
    );

    // Frequência do par 1: 10000^(-2/4) = 0.01.
    let mut two_pairs = t32(&[1, 4], &[0.0, 1.0, 0.0, 0.0]);
    backend
        .rope(
            &mut two_pairs,
            RopeParams {
                position: 1,
                n_heads: 1,
                head_dim: 4,
                rope_dim: 4,
                freq_base: 10_000.0,
                rope_type: RopeType::Neox,
            },
        )
        .expect("rope");
    let angle = 0.01f32;
    assert_close(
        two_pairs.as_f32().expect("F32"),
        &[0.0, angle.cos(), 0.0, angle.sin()],
        1e-6,
    );
}

#[test]
fn rope_rota_pares_normal() {
    let backend = CpuBackend::default();

    let mut identity = t32(&[1, 4], &[1.0, 2.0, 3.0, 4.0]);
    backend
        .rope(
            &mut identity,
            RopeParams {
                position: 0,
                n_heads: 1,
                head_dim: 4,
                rope_dim: 4,
                freq_base: 10_000.0,
                rope_type: RopeType::Normal,
            },
        )
        .expect("rope");
    assert_close(identity.as_f32().expect("F32"), &[1.0, 2.0, 3.0, 4.0], 1e-6);

    // Par (0, 1) gira por 1 rad na posição 1.
    let mut data = t32(&[1, 4], &[1.0, 0.0, 0.0, 0.0]);
    backend
        .rope(
            &mut data,
            RopeParams {
                position: 1,
                n_heads: 1,
                head_dim: 4,
                rope_dim: 4,
                freq_base: 10_000.0,
                rope_type: RopeType::Normal,
            },
        )
        .expect("rope");
    assert_close(
        data.as_f32().expect("F32"),
        &[1.0f32.cos(), 1.0f32.sin(), 0.0, 0.0],
        1e-6,
    );

    // rope_dim = 2 em head_dim = 4: só o par (0, 1) gira.
    let mut partial = t32(&[1, 4], &[1.0, 0.0, 5.0, 6.0]);
    backend
        .rope(
            &mut partial,
            RopeParams {
                position: 1,
                n_heads: 1,
                head_dim: 4,
                rope_dim: 2,
                freq_base: 10_000.0,
                rope_type: RopeType::Normal,
            },
        )
        .expect("rope");
    assert_close(
        partial.as_f32().expect("F32"),
        &[1.0f32.cos(), 1.0f32.sin(), 5.0, 6.0],
        1e-6,
    );

    // Par (2, 3) gira por 10000^(-2/4) = 0.01 rad.
    let mut second_pair = t32(&[1, 4], &[0.0, 0.0, 0.0, 1.0]);
    backend
        .rope(
            &mut second_pair,
            RopeParams {
                position: 1,
                n_heads: 1,
                head_dim: 4,
                rope_dim: 4,
                freq_base: 10_000.0,
                rope_type: RopeType::Normal,
            },
        )
        .expect("rope");
    let angle = 0.01f32;
    assert_close(
        second_pair.as_f32().expect("F32"),
        &[0.0, 0.0, -angle.sin(), angle.cos()],
        1e-6,
    );
}
