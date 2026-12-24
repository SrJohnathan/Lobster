//! Testes numéricos dos kernels escalares F32 e F16.

use lobster_core_backend::{Backend, RopeParams, RopeType};
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{F16, Shape, Tensor};

/// Cria um tensor F32 a partir das dimensões e dados.
fn t32(dims: &[usize], data: &[f32]) -> Tensor {
    Tensor::from_f32(Shape::new(dims), data.to_vec()).expect("tensor F32 válido")
}

/// Cria um tensor F16 a partir das dimensões e dados F32 convertidos.
fn t16(dims: &[usize], data: &[f32]) -> Tensor {
    let values: Vec<F16> = data.iter().map(|&value| F16::from_f32(value)).collect();
    Tensor::from_f16(Shape::new(dims), values).expect("tensor F16 válido")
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
fn mat_vec_f32_e_f16() {
    let backend = CpuBackend;
    let weight = t32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let input = t32(&[3], &[1.0, 0.0, -1.0]);
    let mut output = Tensor::zeros_f32(Shape::new(vec![2])).expect("output");
    backend
        .mat_vec(&weight, &input, &mut output)
        .expect("mat_vec");
    assert_close(output.as_f32().expect("F32"), &[-2.0, -2.0], 1e-6);

    // Pesos F16 com saída F32.
    let weight16 = t16(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let input16 = t16(&[3], &[1.0, 0.0, -1.0]);
    let mut output = Tensor::zeros_f32(Shape::new(vec![2])).expect("output");
    backend
        .mat_vec(&weight16, &input16, &mut output)
        .expect("mat_vec F16");
    assert_close(output.as_f32().expect("F32"), &[-2.0, -2.0], 1e-2);

    // Saída F16 também é aceita e convertida.
    let mut output16 = Tensor::zeros_f16(Shape::new(vec![2])).expect("output");
    backend
        .mat_vec(&weight16, &input16, &mut output16)
        .expect("mat_vec F16");
    assert_close(&output16.to_f32(), &[-2.0, -2.0], 1e-2);
}

#[test]
fn rms_norm_f32_e_f16() {
    let backend = CpuBackend;
    let input = t32(&[4], &[1.0, 2.0, 3.0, 4.0]);
    let weight = t32(&[4], &[2.0, 1.0, 1.0, 0.5]);
    let mut output = Tensor::zeros_f32(Shape::new(vec![4])).expect("output");
    // mean(x^2) = 7.5; eps = 0.5 -> raiz(8) = 2*sqrt(2).
    backend
        .rms_norm(&input, &weight, 0.5, &mut output)
        .expect("rms_norm");
    let scale = 1.0 / 8.0f32.sqrt();
    let expected = [
        1.0 * scale * 2.0,
        2.0 * scale * 1.0,
        3.0 * scale * 1.0,
        4.0 * scale * 0.5,
    ];
    assert_close(output.as_f32().expect("F32"), &expected, 1e-6);

    let input16 = t16(&[4], &[1.0, 2.0, 3.0, 4.0]);
    let weight16 = t16(&[4], &[2.0, 1.0, 1.0, 0.5]);
    let mut output = Tensor::zeros_f32(Shape::new(vec![4])).expect("output");
    backend
        .rms_norm(&input16, &weight16, 0.5, &mut output)
        .expect("rms_norm F16");
    assert_close(output.as_f32().expect("F32"), &expected, 1e-2);
}

#[test]
fn rope_rota_pares_neox() {
    let backend = CpuBackend;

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
    let backend = CpuBackend;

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

#[test]
fn attention_com_gqa_e_softmax() {
    let backend = CpuBackend;
    // 2 cabeças de query, 1 cabeça KV, head_dim 2, capacidade 3, 2 posições.
    let query = t32(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
    let keys = t32(
        &[1, 3, 2],
        &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0], // t2 não usado (seq_len = 2)
    );
    let values = t32(&[1, 3, 2], &[10.0, 0.0, 0.0, 20.0, 7.0, 7.0]);
    let mut output = Tensor::zeros_f32(Shape::new(vec![2, 2])).expect("output");
    backend
        .attention(&query, &keys, &values, 2, 1.0, &mut output)
        .expect("attention");

    let e = 1.0f32.exp();
    let expected = [
        10.0 * e / (e + 1.0),
        20.0 / (e + 1.0),
        10.0 / (e + 1.0),
        20.0 * e / (e + 1.0),
    ];
    assert_close(output.as_f32().expect("F32"), &expected, 1e-5);
}

#[test]
fn attention_uma_posicao_reproduz_value() {
    let backend = CpuBackend;
    let query = t32(&[1, 1], &[2.0]);
    let keys = t32(&[1, 2, 1], &[1.0, 2.0]);
    let values = t32(&[1, 2, 1], &[10.0, 20.0]);
    let mut output = Tensor::zeros_f32(Shape::new(vec![1, 1])).expect("output");
    backend
        .attention(&query, &keys, &values, 1, 1.0, &mut output)
        .expect("attention");
    assert_close(output.as_f32().expect("F32"), &[10.0], 1e-6);
}

#[test]
fn swiglu_add_e_embedding() {
    let backend = CpuBackend;
    let gate = t32(&[3], &[0.0, 1.0, -1.0]);
    let up = t32(&[3], &[2.0, 3.0, 4.0]);
    let mut output = Tensor::zeros_f32(Shape::new(vec![3])).expect("output");
    backend.swiglu(&gate, &up, &mut output).expect("swiglu");
    let expected = [
        0.0,
        3.0 / (1.0 + (-1.0f32).exp()),
        -4.0 / (1.0 + 1.0f32.exp()),
    ];
    assert_close(output.as_f32().expect("F32"), &expected, 1e-6);

    let a = t32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let b = t16(&[2, 2], &[0.5, 0.5, 0.5, 0.5]);
    let mut sum = Tensor::zeros_f32(Shape::new(vec![2, 2])).expect("output");
    backend.add(&a, &b, &mut sum).expect("add");
    assert_close(sum.as_f32().expect("F32"), &[1.5, 2.5, 3.5, 4.5], 1e-2);

    let table = t32(&[3, 2], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let mut row = Tensor::zeros_f32(Shape::new(vec![2])).expect("row");
    backend.embedding(&table, 2, &mut row).expect("embedding");
    assert_close(row.as_f32().expect("F32"), &[4.0, 5.0], 1e-6);

    let table16 = t16(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let mut row16 = Tensor::zeros_f32(Shape::new(vec![2])).expect("row");
    backend
        .embedding(&table16, 1, &mut row16)
        .expect("embedding F16");
    assert_close(row16.as_f32().expect("F32"), &[3.0, 4.0], 1e-2);
}
