//! Testes de atenção causal (GQA, incremental e em lote) contra o backend CPU.

mod common;

use common::{assert_close, assert_metrics_after, backend_or_skip, cpu, t32, values};
use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

#[test]
fn attention_gqa_e_softmax_bate_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let query = t32(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
    let keys = t32(&[1, 3, 2], &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let values = t32(&[1, 3, 2], &[10.0, 0.0, 0.0, 20.0, 7.0, 7.0]);

    let mut expected = Tensor::zeros_f32(Shape::new(vec![2, 2])).expect("saída");
    reference
        .attention(&query, &keys, &values, 2, 1.0, &mut expected)
        .expect("cpu");
    let mut actual = Tensor::zeros_f32(Shape::new(vec![2, 2])).expect("saída");
    vulkan
        .attention(&query, &keys, &values, 2, 1.0, &mut actual)
        .expect("vulkan");
    assert_close(
        actual.as_f32().expect("F32"),
        expected.as_f32().expect("F32"),
        1e-5,
    );

    let e = 1.0f32.exp();
    assert_close(
        actual.as_f32().expect("F32"),
        &[
            10.0 * e / (e + 1.0),
            20.0 / (e + 1.0),
            10.0 / (e + 1.0),
            20.0 * e / (e + 1.0),
        ],
        1e-5,
    );
    assert_metrics_after(&vulkan, 1);
}

#[test]
fn attention_uma_posicao_reproduz_value() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let query = t32(&[1, 1], &[2.0]);
    let keys = t32(&[1, 2, 1], &[1.0, 2.0]);
    let values = t32(&[1, 2, 1], &[10.0, 20.0]);
    let mut output = Tensor::zeros_f32(Shape::new(vec![1, 1])).expect("saída");
    vulkan
        .attention(&query, &keys, &values, 1, 1.0, &mut output)
        .expect("attention");
    assert_close(output.as_f32().expect("F32"), &[10.0], 1e-5);
}

#[test]
fn attention_incremental_por_seq_len_bate_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let (n_heads, n_kv, head_dim, capacity) = (4, 2, 8, 5);
    let query = t32(&[n_heads, head_dim], &values(0x6001, n_heads * head_dim));
    let keys = t32(
        &[n_kv, capacity, head_dim],
        &values(0x6002, n_kv * capacity * head_dim),
    );
    let values_t = t32(
        &[n_kv, capacity, head_dim],
        &values(0x6003, n_kv * capacity * head_dim),
    );
    let scale = 1.0 / (head_dim as f32).sqrt();
    for seq_len in 1..=capacity {
        let mut expected = Tensor::zeros_f32(Shape::new(vec![n_heads, head_dim])).expect("saída");
        reference
            .attention(&query, &keys, &values_t, seq_len, scale, &mut expected)
            .expect("cpu");
        let mut actual = Tensor::zeros_f32(Shape::new(vec![n_heads, head_dim])).expect("saída");
        vulkan
            .attention(&query, &keys, &values_t, seq_len, scale, &mut actual)
            .expect("vulkan");
        assert_close(
            actual.as_f32().expect("F32"),
            expected.as_f32().expect("F32"),
            1e-5,
        );
    }
}

#[test]
fn attention_batch_causal_bate_com_cpu_e_com_individual() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let (batch, n_heads, n_kv, head_dim, capacity, start) = (3, 2, 1, 4, 6, 2);
    let query = t32(
        &[batch, n_heads, head_dim],
        &values(0x9999, batch * n_heads * head_dim),
    );
    let keys = t32(
        &[n_kv, capacity, head_dim],
        &values(0xAAAA, n_kv * capacity * head_dim),
    );
    let values_t = t32(
        &[n_kv, capacity, head_dim],
        &values(0xBBBB, n_kv * capacity * head_dim),
    );
    let scale = 1.0 / (head_dim as f32).sqrt();

    let mut expected =
        Tensor::zeros_f32(Shape::new(vec![batch, n_heads, head_dim])).expect("saída");
    reference
        .attention_batch(&query, &keys, &values_t, start, scale, &mut expected)
        .expect("cpu batch");
    let mut actual = Tensor::zeros_f32(Shape::new(vec![batch, n_heads, head_dim])).expect("saída");
    vulkan
        .attention_batch(&query, &keys, &values_t, start, scale, &mut actual)
        .expect("vulkan batch");
    assert_close(
        actual.as_f32().expect("F32"),
        expected.as_f32().expect("F32"),
        1e-5,
    );

    let query_values = query.as_f32().expect("F32");
    for token in 0..batch {
        let offset = token * n_heads * head_dim;
        let q_row = t32(
            &[n_heads, head_dim],
            &query_values[offset..offset + n_heads * head_dim],
        );
        let mut single = Tensor::zeros_f32(Shape::new(vec![n_heads, head_dim])).expect("saída");
        vulkan
            .attention(
                &q_row,
                &keys,
                &values_t,
                start + token + 1,
                scale,
                &mut single,
            )
            .expect("attention");
        assert_close(
            &actual.as_f32().expect("F32")[offset..offset + n_heads * head_dim],
            single.as_f32().expect("F32"),
            1e-5,
        );
    }
    assert_metrics_after(&vulkan, (1 + batch) as u64);
}

#[test]
fn attention_flash_head_dim_128_e_seq_longa_bate_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let (n_heads, n_kv, head_dim, capacity) = (4, 2, 128, 70);
    let query = t32(&[n_heads, head_dim], &values(0x7101, n_heads * head_dim));
    let keys = t32(
        &[n_kv, capacity, head_dim],
        &values(0x7102, n_kv * capacity * head_dim),
    );
    let values_t = t32(
        &[n_kv, capacity, head_dim],
        &values(0x7103, n_kv * capacity * head_dim),
    );
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut expected = Tensor::zeros_f32(Shape::new(vec![n_heads, head_dim])).expect("saída");
    reference
        .attention(&query, &keys, &values_t, capacity, scale, &mut expected)
        .expect("cpu");
    let mut actual = Tensor::zeros_f32(Shape::new(vec![n_heads, head_dim])).expect("saída");
    vulkan
        .attention(&query, &keys, &values_t, capacity, scale, &mut actual)
        .expect("vulkan");
    assert_close(
        actual.as_f32().expect("F32"),
        expected.as_f32().expect("F32"),
        1e-5,
    );
}

#[test]
fn attention_larga_head_dim_acima_de_256_e_varios_blocos() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    // head_dim 384 usa o segundo acumulador (d = tid + 256) e seq_len 1100
    // passa do bloco de 1024 do shader.
    let (n_heads, n_kv, head_dim, capacity) = (2, 1, 384, 1100);
    let query = t32(&[n_heads, head_dim], &values(0x7201, n_heads * head_dim));
    let keys = t32(
        &[n_kv, capacity, head_dim],
        &values(0x7202, n_kv * capacity * head_dim),
    );
    let values_t = t32(
        &[n_kv, capacity, head_dim],
        &values(0x7203, n_kv * capacity * head_dim),
    );
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut expected = Tensor::zeros_f32(Shape::new(vec![n_heads, head_dim])).expect("saída");
    reference
        .attention(&query, &keys, &values_t, capacity, scale, &mut expected)
        .expect("cpu");
    let mut actual = Tensor::zeros_f32(Shape::new(vec![n_heads, head_dim])).expect("saída");
    vulkan
        .attention(&query, &keys, &values_t, capacity, scale, &mut actual)
        .expect("vulkan");
    assert_close(
        actual.as_f32().expect("F32"),
        expected.as_f32().expect("F32"),
        2e-5,
    );
}
