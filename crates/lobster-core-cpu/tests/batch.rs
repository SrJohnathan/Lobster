//! Testes das operações em lote (prefill) contra as versões por token.

use lobster_core_backend::{Backend, BackendError, RopeParams, RopeType};
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{q4_k, q6_k, q8_0};
use lobster_core_tensor::{DType, Shape, Tensor};

fn values(seed: u64, count: usize) -> Vec<f32> {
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

fn quantize(dtype: DType, values: &[f32]) -> Vec<u8> {
    let mut data = vec![0u8; values.len() / dtype.block_values() * dtype.block_bytes()];
    let result = match dtype {
        DType::Q8_0 => q8_0::quantize_row(values, &mut data),
        DType::Q4_K => q4_k::quantize_row(values, &mut data),
        DType::Q6_K => q6_k::quantize_row(values, &mut data),
        other => panic!("formato não suportado no teste: {}", other.as_str()),
    };
    result.expect("quantizar");
    data
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let limit = tolerance * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= limit,
            "saída {index}: obtido {a}, esperado {e} (tolerância {limit})"
        );
    }
}

#[test]
fn mat_mul_quantizado_bate_com_mat_vec_por_token() {
    let backend = CpuBackend::default();
    let rows = 4;
    let batch = 3;
    for dtype in [DType::Q8_0, DType::Q4_K, DType::Q6_K] {
        let cols = dtype.block_values() * 2;
        let raw = values(0x1111, rows * cols);
        let weight =
            Tensor::from_quantized(dtype, Shape::new(vec![rows, cols]), quantize(dtype, &raw))
                .expect("peso");
        let input_data = values(0x2222, batch * cols);
        let input =
            Tensor::from_f32(Shape::new(vec![batch, cols]), input_data.clone()).expect("entrada");
        let mut batch_out = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída");
        backend
            .mat_mul(&weight, &input, &mut batch_out)
            .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
        for t in 0..batch {
            let row_input = Tensor::from_f32(
                Shape::new(vec![cols]),
                input_data[t * cols..(t + 1) * cols].to_vec(),
            )
            .expect("linha");
            let mut single = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
            backend
                .mat_vec(&weight, &row_input, &mut single)
                .expect("mat_vec");
            let out = batch_out.as_f32().expect("F32");
            assert_close(
                &out[t * rows..(t + 1) * rows],
                single.as_f32().expect("F32"),
                1e-5,
            );
        }
    }
}

#[test]
fn mat_mul_denso_bate_com_mat_vec_por_token() {
    let backend = CpuBackend::default();
    let (rows, cols, batch) = (4, 8, 3);
    let weight =
        Tensor::from_f32(Shape::new(vec![rows, cols]), values(0x3333, rows * cols)).expect("peso");
    let input_data = values(0x4444, batch * cols);
    let input =
        Tensor::from_f32(Shape::new(vec![batch, cols]), input_data.clone()).expect("entrada");
    let mut batch_out = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída");
    backend
        .mat_mul(&weight, &input, &mut batch_out)
        .expect("mat_mul");
    for t in 0..batch {
        let row_input = Tensor::from_f32(
            Shape::new(vec![cols]),
            input_data[t * cols..(t + 1) * cols].to_vec(),
        )
        .expect("linha");
        let mut single = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        backend
            .mat_vec(&weight, &row_input, &mut single)
            .expect("mat_vec");
        let out = batch_out.as_f32().expect("F32");
        assert_close(
            &out[t * rows..(t + 1) * rows],
            single.as_f32().expect("F32"),
            1e-6,
        );
    }
}

#[test]
fn embedding_batch_bate_com_embedding_individual() {
    let backend = CpuBackend::default();
    let (vocab, dim) = (3, 256);
    let raw = values(0x5555, vocab * dim);
    let table = Tensor::from_quantized(
        DType::Q4_K,
        Shape::new(vec![vocab, dim]),
        quantize(DType::Q4_K, &raw),
    )
    .expect("tabela");
    let tokens = [2u32, 0, 2];
    let mut batch_out = Tensor::zeros_f32(Shape::new(vec![tokens.len(), dim])).expect("saída");
    backend
        .embedding_batch(&table, &tokens, &mut batch_out)
        .expect("embedding_batch");
    for (t, &token) in tokens.iter().enumerate() {
        let mut single = Tensor::zeros_f32(Shape::new(vec![dim])).expect("saída");
        backend
            .embedding(&table, token as usize, &mut single)
            .expect("embedding");
        let out = batch_out.as_f32().expect("F32");
        assert_close(
            &out[t * dim..(t + 1) * dim],
            single.as_f32().expect("F32"),
            1e-6,
        );
    }
}

#[test]
fn rms_norm_e_rope_em_lote_batem_com_individual() {
    let backend = CpuBackend::default();
    let (batch, n) = (3, 8);
    let input =
        Tensor::from_f32(Shape::new(vec![batch, n]), values(0x6666, batch * n)).expect("entrada");
    let weight = Tensor::from_f32(Shape::new(vec![n]), values(0x7777, n)).expect("peso");
    let mut batch_norm = Tensor::zeros_f32(Shape::new(vec![batch, n])).expect("saída");
    backend
        .rms_norm_batch(&input, &weight, 1e-5, &mut batch_norm)
        .expect("rms_norm_batch");
    for t in 0..batch {
        let row = Tensor::from_f32(
            Shape::new(vec![n]),
            input.as_f32().expect("F32")[t * n..(t + 1) * n].to_vec(),
        )
        .expect("linha");
        let mut single = Tensor::zeros_f32(Shape::new(vec![n])).expect("saída");
        backend
            .rms_norm(&row, &weight, 1e-5, &mut single)
            .expect("rms_norm");
        assert_close(
            &batch_norm.as_f32().expect("F32")[t * n..(t + 1) * n],
            single.as_f32().expect("F32"),
            1e-6,
        );
    }

    let (n_heads, head_dim, start) = (2, 4, 5);
    let mut batch_rope = Tensor::from_f32(
        Shape::new(vec![batch, n_heads, head_dim]),
        values(0x8888, batch * n_heads * head_dim),
    )
    .expect("query");
    let params = RopeParams {
        position: start,
        n_heads,
        head_dim,
        rope_dim: head_dim,
        freq_base: 10_000.0,
        rope_type: RopeType::Normal,
    };
    backend
        .rope_batch(&mut batch_rope, params)
        .expect("rope_batch");
    let original_data = values(0x8888, batch * n_heads * head_dim);
    for t in 0..batch {
        let offset = t * n_heads * head_dim;
        let mut single = Tensor::from_f32(
            Shape::new(vec![n_heads, head_dim]),
            original_data[offset..offset + n_heads * head_dim].to_vec(),
        )
        .expect("token");
        backend
            .rope(
                &mut single,
                RopeParams {
                    position: start + t,
                    ..params
                },
            )
            .expect("rope");
        assert_close(
            &batch_rope.as_f32().expect("F32")[offset..offset + n_heads * head_dim],
            single.as_f32().expect("F32"),
            1e-6,
        );
    }
}

#[test]
fn attention_batch_causal_bate_com_atencao_individual() {
    let backend = CpuBackend::default();
    let (batch, n_heads, n_kv, head_dim, capacity, start) = (3, 2, 1, 4, 6, 2);
    let query = Tensor::from_f32(
        Shape::new(vec![batch, n_heads, head_dim]),
        values(0x9999, batch * n_heads * head_dim),
    )
    .expect("query");
    let keys = Tensor::from_f32(
        Shape::new(vec![n_kv, capacity, head_dim]),
        values(0xAAAA, n_kv * capacity * head_dim),
    )
    .expect("keys");
    let values_t = Tensor::from_f32(
        Shape::new(vec![n_kv, capacity, head_dim]),
        values(0xBBBB, n_kv * capacity * head_dim),
    )
    .expect("values");
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut batch_out =
        Tensor::zeros_f32(Shape::new(vec![batch, n_heads, head_dim])).expect("saída");
    backend
        .attention_batch(&query, &keys, &values_t, start, scale, &mut batch_out)
        .expect("attention_batch");
    for t in 0..batch {
        let offset = t * n_heads * head_dim;
        let q_row = Tensor::from_f32(
            Shape::new(vec![n_heads, head_dim]),
            query.as_f32().expect("F32")[offset..offset + n_heads * head_dim].to_vec(),
        )
        .expect("query t");
        let mut single = Tensor::zeros_f32(Shape::new(vec![n_heads, head_dim])).expect("saída");
        backend
            .attention(&q_row, &keys, &values_t, start + t + 1, scale, &mut single)
            .expect("attention");
        assert_close(
            &batch_out.as_f32().expect("F32")[offset..offset + n_heads * head_dim],
            single.as_f32().expect("F32"),
            1e-6,
        );
    }
}

#[test]
fn erros_de_operacoes_em_lote() {
    let backend = CpuBackend::default();
    let weight = Tensor::from_f32(Shape::new(vec![2, 4]), vec![0.5; 8]).expect("peso");
    let empty_input = Tensor::from_f32(Shape::new(vec![0, 4]), vec![]).expect("entrada");
    let mut out = Tensor::zeros_f32(Shape::new(vec![0, 2])).expect("saída");
    assert!(matches!(
        backend.mat_mul(&weight, &empty_input, &mut out),
        Err(BackendError::InvalidParameter {
            op: "mat_mul",
            name: "lote"
        })
    ));
    let input = Tensor::from_f32(Shape::new(vec![1, 4]), vec![0.1; 4]).expect("entrada");
    let mut bad_out = Tensor::zeros_f32(Shape::new(vec![1, 3])).expect("saída");
    assert!(matches!(
        backend.mat_mul(&weight, &input, &mut bad_out),
        Err(BackendError::ShapeMismatch { op: "mat_mul", .. })
    ));

    let table = Tensor::from_f32(Shape::new(vec![2, 4]), vec![0.0; 8]).expect("tabela");
    let mut emb = Tensor::zeros_f32(Shape::new(vec![1, 4])).expect("saída");
    assert!(matches!(
        backend.embedding_batch(&table, &[2], &mut emb),
        Err(BackendError::InvalidParameter {
            op: "embedding_batch",
            name: "token"
        })
    ));

    let query = Tensor::zeros_f32(Shape::new(vec![2, 1, 4])).expect("query");
    let keys = Tensor::zeros_f32(Shape::new(vec![1, 3, 4])).expect("keys");
    let values = Tensor::zeros_f32(Shape::new(vec![1, 3, 4])).expect("values");
    let mut attn_out = Tensor::zeros_f32(Shape::new(vec![2, 1, 4])).expect("saída");
    assert!(matches!(
        backend.attention_batch(&query, &keys, &values, 2, 1.0, &mut attn_out),
        Err(BackendError::ShapeMismatch {
            op: "attention_batch",
            ..
        })
    ));
}
