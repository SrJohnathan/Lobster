//! Testes dos kernels quantizados (Q8_0, Q4_0, Q4_K, Q6_K) contra o denso CPU.

mod common;

use common::{
    FORMATS, assert_close, assert_metrics_after, backend_or_skip, cpu, quant_matrix,
    quant_tolerance, quantize, reference_input, t16, t32, values,
};
use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

#[test]
fn mat_vec_quantizado_bate_com_denso_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    for dtype in FORMATS {
        let rows = 3;
        let cols = dtype.block_values() * 2;
        let (quantized, dense) = quant_matrix(dtype, rows, cols, 0xABCD_1234);
        let input_data = values(0x5555, cols);
        let input = t32(&[cols], &input_data);
        let reference_dense = t32(&[cols], &reference_input(dtype, &input_data));

        let mut out_dense = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        reference
            .mat_vec(&dense, &reference_dense, &mut out_dense)
            .expect("cpu denso");
        let mut out_quant = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        vulkan
            .mat_vec(&quantized, &input, &mut out_quant)
            .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
        assert_close(
            out_quant.as_f32().expect("F32"),
            out_dense.as_f32().expect("F32"),
            quant_tolerance(dtype),
        );
    }
    assert_metrics_after(&vulkan, 4);
}

#[test]
fn mat_vec_quantizado_com_entrada_e_saida_f16() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    for dtype in FORMATS {
        let rows = 2;
        let cols = dtype.block_values();
        let (quantized, dense) = quant_matrix(dtype, rows, cols, 0x7777);
        let input = t16(&[cols], &values(0x8888, cols));
        let reference_dense = t32(&[cols], &reference_input(dtype, &input.to_f32()));

        let mut out_dense = Tensor::zeros_f16(Shape::new(vec![rows])).expect("saída F16");
        reference
            .mat_vec(&dense, &reference_dense, &mut out_dense)
            .expect("cpu denso F16");
        let mut out_quant = Tensor::zeros_f16(Shape::new(vec![rows])).expect("saída F16");
        vulkan
            .mat_vec(&quantized, &input, &mut out_quant)
            .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
        assert_close(
            &out_quant.to_f32(),
            &out_dense.to_f32(),
            quant_tolerance(dtype).max(2e-3),
        );
    }
    assert_metrics_after(&vulkan, 4);
}

#[test]
fn mat_mul_quantizado_bate_com_mat_vec_por_token() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let (rows, batch) = (4, 3);
    for dtype in FORMATS {
        let cols = dtype.block_values() * 2;
        let raw = values(0x1111, rows * cols);
        let weight =
            Tensor::from_quantized(dtype, Shape::new(vec![rows, cols]), quantize(dtype, &raw))
                .expect("peso");
        let input_data = values(0x2222, batch * cols);
        let input = t32(&[batch, cols], &input_data);
        let mut batch_out = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída");
        vulkan
            .mat_mul(&weight, &input, &mut batch_out)
            .unwrap_or_else(|err| panic!("{} mat_mul: {err}", dtype.as_str()));
        let batch_values = batch_out.as_f32().expect("F32");
        for token in 0..batch {
            let row_input = t32(&[cols], &input_data[token * cols..(token + 1) * cols]);
            let mut single = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
            vulkan
                .mat_vec(&weight, &row_input, &mut single)
                .unwrap_or_else(|err| panic!("{} mat_vec: {err}", dtype.as_str()));
            assert_close(
                &batch_values[token * rows..(token + 1) * rows],
                single.as_f32().expect("F32"),
                1e-5,
            );
        }
    }
    assert_metrics_after(&vulkan, 16);
}

#[test]
fn embedding_quantizado_bate_com_denso_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    for dtype in FORMATS {
        let vocab = 3;
        let dim = dtype.block_values() * 2;
        let raw = values(0x9999, vocab * dim);
        let shape = Shape::new(vec![vocab, dim]);
        let quantized = Tensor::from_quantized(dtype, shape.clone(), quantize(dtype, &raw))
            .expect("quantizado");
        let dense = Tensor::from_f32(shape, quantized.to_f32()).expect("denso");

        for token in 0..vocab {
            let mut out_dense = Tensor::zeros_f32(Shape::new(vec![dim])).expect("saída");
            reference
                .embedding(&dense, token, &mut out_dense)
                .expect("cpu denso");
            let mut out_quant = Tensor::zeros_f32(Shape::new(vec![dim])).expect("saída");
            vulkan
                .embedding(&quantized, token, &mut out_quant)
                .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
            assert_close(
                out_quant.as_f32().expect("F32"),
                out_dense.as_f32().expect("F32"),
                1e-5,
            );

            let mut out_f16 = Tensor::zeros_f16(Shape::new(vec![dim])).expect("saída F16");
            vulkan
                .embedding(&quantized, token, &mut out_f16)
                .expect("embedding F16");
            assert_close(&out_f16.to_f32(), &out_dense.to_f32(), 2e-3);
        }

        let tokens = [2u32, 0, 2];
        let mut out_batch_dense =
            Tensor::zeros_f32(Shape::new(vec![tokens.len(), dim])).expect("saída");
        reference
            .embedding_batch(&dense, &tokens, &mut out_batch_dense)
            .expect("cpu embedding_batch");
        let mut out_batch = Tensor::zeros_f32(Shape::new(vec![tokens.len(), dim])).expect("saída");
        vulkan
            .embedding_batch(&quantized, &tokens, &mut out_batch)
            .unwrap_or_else(|err| panic!("{} embedding_batch: {err}", dtype.as_str()));
        assert_close(
            out_batch.as_f32().expect("F32"),
            out_batch_dense.as_f32().expect("F32"),
            1e-5,
        );
    }
    assert_metrics_after(&vulkan, 4 * 7);
}
