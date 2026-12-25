//! Testes numéricos das operações densas (F32/F16) contra o backend CPU.

mod common;

use common::{assert_close, assert_metrics_after, backend_or_skip, cpu, t16, t32, values};
use lobster_core_backend::{Backend, RopeParams, RopeType};
use lobster_core_tensor::{Shape, Tensor};

#[test]
fn mat_vec_e_mat_mul_densos_batem_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let (rows, cols, batch) = (4, 9, 3);
    let weight_data = values(0x1001, rows * cols);
    let input_data = values(0x1002, cols);
    let weight = t32(&[rows, cols], &weight_data);
    let input = t32(&[cols], &input_data);

    let mut expected = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    reference
        .mat_vec(&weight, &input, &mut expected)
        .expect("cpu");
    let mut actual = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    vulkan
        .mat_vec(&weight, &input, &mut actual)
        .expect("vulkan");
    assert_close(
        actual.as_f32().expect("F32"),
        expected.as_f32().expect("F32"),
        1e-5,
    );

    // F16 na entrada/peso e na saída.
    let weight16 = t16(&[rows, cols], &weight_data);
    let input16 = t16(&[cols], &input_data);
    let mut expected16 = Tensor::zeros_f16(Shape::new(vec![rows])).expect("saída F16");
    reference
        .mat_vec(&weight16, &input16, &mut expected16)
        .expect("cpu F16");
    let mut actual16 = Tensor::zeros_f16(Shape::new(vec![rows])).expect("saída F16");
    vulkan
        .mat_vec(&weight16, &input16, &mut actual16)
        .expect("vulkan F16");
    assert_close(&actual16.to_f32(), &expected16.to_f32(), 2e-3);

    let batch_input = t32(&[batch, cols], &values(0x1003, batch * cols));
    let mut expected_batch = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída");
    reference
        .mat_mul(&weight, &batch_input, &mut expected_batch)
        .expect("cpu mat_mul");
    let mut actual_batch = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída");
    vulkan
        .mat_mul(&weight, &batch_input, &mut actual_batch)
        .expect("vulkan mat_mul");
    assert_close(
        actual_batch.as_f32().expect("F32"),
        expected_batch.as_f32().expect("F32"),
        1e-5,
    );
    assert_metrics_after(&vulkan, 3);
}

#[test]
fn rms_norm_vetor_e_lote_batem_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let n = 70;
    let weight = t32(&[n], &values(0x2001, n));

    let input = t32(&[n], &values(0x2002, n));
    let mut expected = Tensor::zeros_f32(Shape::new(vec![n])).expect("saída");
    reference
        .rms_norm(&input, &weight, 1e-5, &mut expected)
        .expect("cpu");
    let mut actual = Tensor::zeros_f32(Shape::new(vec![n])).expect("saída");
    vulkan
        .rms_norm(&input, &weight, 1e-5, &mut actual)
        .expect("vulkan");
    assert_close(
        actual.as_f32().expect("F32"),
        expected.as_f32().expect("F32"),
        1e-5,
    );

    let (batch, n) = (3, 70);
    let batch_input = t32(&[batch, n], &values(0x2003, batch * n));
    let mut expected_batch = Tensor::zeros_f32(Shape::new(vec![batch, n])).expect("saída");
    reference
        .rms_norm_batch(&batch_input, &weight, 1e-5, &mut expected_batch)
        .expect("cpu lote");
    let mut actual_batch = Tensor::zeros_f32(Shape::new(vec![batch, n])).expect("saída");
    vulkan
        .rms_norm_batch(&batch_input, &weight, 1e-5, &mut actual_batch)
        .expect("vulkan lote");
    assert_close(
        actual_batch.as_f32().expect("F32"),
        expected_batch.as_f32().expect("F32"),
        1e-5,
    );

    // F16 de entrada e saída.
    let input16 = t16(&[n], &values(0x2004, n));
    let weight16 = t16(&[n], &values(0x2005, n));
    let mut expected16 = Tensor::zeros_f16(Shape::new(vec![n])).expect("saída F16");
    reference
        .rms_norm(&input16, &weight16, 1e-5, &mut expected16)
        .expect("cpu F16");
    let mut actual16 = Tensor::zeros_f16(Shape::new(vec![n])).expect("saída F16");
    vulkan
        .rms_norm(&input16, &weight16, 1e-5, &mut actual16)
        .expect("vulkan F16");
    assert_close(&actual16.to_f32(), &expected16.to_f32(), 3e-3);
    assert_metrics_after(&vulkan, 3);
}

#[test]
fn rope_normal_neox_e_lote_batem_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    for rope_type in [RopeType::Normal, RopeType::Neox] {
        let params = RopeParams {
            position: 7,
            n_heads: 2,
            head_dim: 6,
            rope_dim: 4,
            freq_base: 10_000.0,
            rope_type,
        };
        let data = values(0x3001, params.n_heads * params.head_dim);
        let mut expected = t32(&[params.n_heads, params.head_dim], &data);
        reference.rope(&mut expected, params).expect("cpu rope");
        let mut actual = t32(&[params.n_heads, params.head_dim], &data);
        vulkan.rope(&mut actual, params).expect("vulkan rope");
        assert_close(
            actual.as_f32().expect("F32"),
            expected.as_f32().expect("F32"),
            1e-5,
        );

        let batch = 3;
        let total = batch * params.n_heads * params.head_dim;
        let batch_data = values(0x3002, total);
        let mut expected_batch = t32(&[batch, params.n_heads, params.head_dim], &batch_data);
        reference
            .rope_batch(&mut expected_batch, params)
            .expect("cpu rope_batch");
        let mut actual_batch = t32(&[batch, params.n_heads, params.head_dim], &batch_data);
        vulkan
            .rope_batch(&mut actual_batch, params)
            .expect("vulkan rope_batch");
        assert_close(
            actual_batch.as_f32().expect("F32"),
            expected_batch.as_f32().expect("F32"),
            1e-5,
        );
    }
    assert_metrics_after(&vulkan, 4);
}

#[test]
fn swiglu_add_e_add_bias_batem_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let n = 130;
    let gate = t32(&[n], &values(0x4001, n));
    let up = t32(&[n], &values(0x4002, n));
    let mut expected = Tensor::zeros_f32(Shape::new(vec![n])).expect("saída");
    reference.swiglu(&gate, &up, &mut expected).expect("cpu");
    let mut actual = Tensor::zeros_f32(Shape::new(vec![n])).expect("saída");
    vulkan.swiglu(&gate, &up, &mut actual).expect("vulkan");
    assert_close(
        actual.as_f32().expect("F32"),
        expected.as_f32().expect("F32"),
        1e-5,
    );

    let a = t32(&[2, 3], &values(0x4003, 6));
    let b = t16(&[2, 3], &values(0x4004, 6));
    let mut expected_add = Tensor::zeros_f32(Shape::new(vec![2, 3])).expect("saída");
    reference.add(&a, &b, &mut expected_add).expect("cpu add");
    let mut actual_add = Tensor::zeros_f32(Shape::new(vec![2, 3])).expect("saída");
    vulkan.add(&a, &b, &mut actual_add).expect("vulkan add");
    assert_close(
        actual_add.as_f32().expect("F32"),
        expected_add.as_f32().expect("F32"),
        2e-3,
    );

    let bias = t32(&[3], &values(0x4005, 3));
    let input_data = values(0x4006, 6);
    let mut expected_bias = t32(&[2, 3], &input_data);
    reference
        .add_bias_in_place(&mut expected_bias, &bias)
        .expect("cpu bias");
    let mut actual_bias = t32(&[2, 3], &input_data);
    vulkan
        .add_bias_in_place(&mut actual_bias, &bias)
        .expect("vulkan bias");
    assert_close(
        actual_bias.as_f32().expect("F32"),
        expected_bias.as_f32().expect("F32"),
        1e-5,
    );
    assert_metrics_after(&vulkan, 3);
}

#[test]
fn embedding_denso_e_em_lote_batem_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let (vocab, dim) = (5, 70);
    let table = t32(&[vocab, dim], &values(0x5001, vocab * dim));
    let token = 3;
    let mut expected = Tensor::zeros_f32(Shape::new(vec![dim])).expect("saída");
    reference
        .embedding(&table, token, &mut expected)
        .expect("cpu embedding");
    let mut actual = Tensor::zeros_f32(Shape::new(vec![dim])).expect("saída");
    vulkan
        .embedding(&table, token, &mut actual)
        .expect("vulkan embedding");
    assert_close(
        actual.as_f32().expect("F32"),
        expected.as_f32().expect("F32"),
        1e-6,
    );

    let table16 = t16(&[vocab, dim], &values(0x5002, vocab * dim));
    let mut actual16 = Tensor::zeros_f16(Shape::new(vec![dim])).expect("saída F16");
    let mut expected16 = Tensor::zeros_f16(Shape::new(vec![dim])).expect("saída F16");
    reference
        .embedding(&table16, token, &mut expected16)
        .expect("cpu F16");
    vulkan
        .embedding(&table16, token, &mut actual16)
        .expect("vulkan F16");
    assert_close(&actual16.to_f32(), &expected16.to_f32(), 2e-3);

    let tokens = [4u32, 0, 4, 2];
    let mut expected_batch = Tensor::zeros_f32(Shape::new(vec![tokens.len(), dim])).expect("saída");
    reference
        .embedding_batch(&table, &tokens, &mut expected_batch)
        .expect("cpu embedding_batch");
    let mut actual_batch = Tensor::zeros_f32(Shape::new(vec![tokens.len(), dim])).expect("saída");
    vulkan
        .embedding_batch(&table, &tokens, &mut actual_batch)
        .expect("vulkan embedding_batch");
    assert_close(
        actual_batch.as_f32().expect("F32"),
        expected_batch.as_f32().expect("F32"),
        1e-6,
    );
    assert_metrics_after(&vulkan, 3);
}
