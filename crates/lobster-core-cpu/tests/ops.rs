//! Testes numéricos dos kernels escalares F32 e F16.

use lobster_core_backend::Backend;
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
    let backend = CpuBackend::default();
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
    let backend = CpuBackend::default();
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
fn attention_com_gqa_e_softmax() {
    let backend = CpuBackend::default();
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
    let backend = CpuBackend::default();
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
    let backend = CpuBackend::default();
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

#[test]
fn add_bias_em_vetor_e_em_lote() {
    let backend = CpuBackend::default();
    let bias = t32(&[3], &[0.5, -1.0, 2.0]);
    let mut vector = t32(&[3], &[1.0, 2.0, 3.0]);
    backend
        .add_bias_in_place(&mut vector, &bias)
        .expect("vetor");
    assert_close(vector.as_f32().expect("F32"), &[1.5, 1.0, 5.0], 1e-6);

    let mut batch = t32(&[2, 3], &[1.0, 2.0, 3.0, -1.0, -2.0, -3.0]);
    backend.add_bias_in_place(&mut batch, &bias).expect("lote");
    assert_close(
        batch.as_f32().expect("F32"),
        &[1.5, 1.0, 5.0, -0.5, -3.0, -1.0],
        1e-6,
    );

    let bias16 = t16(&[3], &[0.5, -1.0, 2.0]);
    let mut batch16 = t16(&[2, 3], &[1.0, 2.0, 3.0, -1.0, -2.0, -3.0]);
    backend
        .add_bias_in_place(&mut batch16, &bias16)
        .expect("lote F16");
    assert_close(&batch16.to_f32(), &[1.5, 1.0, 5.0, -0.5, -3.0, -1.0], 2e-3);
}

// Dados pseudoaleatórios determinísticos para tensores de atenção.
fn pseudo(seed: u64, count: usize) -> Vec<f32> {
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

#[test]
fn attention_paralela_concorda_com_serial() {
    // Trabalho acima do limiar (32 cabeças × 64 × 280 > 500 mil).
    let (n_heads, n_kv, head_dim, capacity, seq_len) = (32, 4, 64, 300, 280);
    let query = t32(&[n_heads, head_dim], &pseudo(0x11, n_heads * head_dim));
    let keys = t32(
        &[n_kv, capacity, head_dim],
        &pseudo(0x22, n_kv * capacity * head_dim),
    );
    let values = t32(
        &[n_kv, capacity, head_dim],
        &pseudo(0x33, n_kv * capacity * head_dim),
    );
    let mut serial = Tensor::zeros_f32(Shape::new(vec![n_heads, head_dim])).expect("saída");
    let mut parallel = Tensor::zeros_f32(Shape::new(vec![n_heads, head_dim])).expect("saída");
    let scale = 0.125;
    CpuBackend::default()
        .attention(&query, &keys, &values, seq_len, scale, &mut serial)
        .expect("serial");
    CpuBackend::with_threads(4)
        .expect("pool")
        .attention(&query, &keys, &values, seq_len, scale, &mut parallel)
        .expect("paralela");
    assert_close(
        parallel.as_f32().expect("F32"),
        serial.as_f32().expect("F32"),
        1e-5,
    );

    // Lote com trabalho suficiente: 4 tokens × 32 cabeças × posições até 204.
    let (batch, start) = (4usize, 200usize);
    let batch_query = t32(
        &[batch, n_heads, head_dim],
        &pseudo(0x44, batch * n_heads * head_dim),
    );
    let mut serial_batch =
        Tensor::zeros_f32(Shape::new(vec![batch, n_heads, head_dim])).expect("saída");
    let mut parallel_batch =
        Tensor::zeros_f32(Shape::new(vec![batch, n_heads, head_dim])).expect("saída");
    CpuBackend::default()
        .attention_batch(
            &batch_query,
            &keys,
            &values,
            start,
            scale,
            &mut serial_batch,
        )
        .expect("serial em lote");
    CpuBackend::with_threads(4)
        .expect("pool")
        .attention_batch(
            &batch_query,
            &keys,
            &values,
            start,
            scale,
            &mut parallel_batch,
        )
        .expect("paralela em lote");
    assert_close(
        parallel_batch.as_f32().expect("F32"),
        serial_batch.as_f32().expect("F32"),
        1e-5,
    );
}
