//! Testes sintéticos das operações QSA no plano Vulkan (F3 de
//! `docs/qwen4-moe.md`): RMSNorm por cabeça, RoPE tabular parcial, escrita de
//! KV q4_0, gate sigmoide, indexador (pontuação e agrupamento) e atenção sobre
//! células selecionadas lendo o cache q4_0.

mod common;

use common::{assert_close, backend_or_skip, values};
use lobster_core_backend::{Backend, DevicePlan, DeviceTensorId};
use lobster_core_quant::q4_0;
use lobster_core_tensor::{DType, Shape, Tensor};

// Envia um tensor F32 com as dimensões dadas ao plano.
fn upload_f32(plan: &mut dyn DevicePlan, dims: &[usize], data: &[f32]) -> DeviceTensorId {
    let id = plan
        .alloc(Shape::new(dims.to_vec()), DType::F32)
        .expect("alloc");
    let host = Tensor::from_f32(Shape::new(dims.to_vec()), data.to_vec()).expect("host");
    plan.upload(id, &host).expect("upload");
    id
}

// Aloca um tensor F32 vazio no plano.
fn alloc_f32(plan: &mut dyn DevicePlan, dims: &[usize]) -> DeviceTensorId {
    plan.alloc(Shape::new(dims.to_vec()), DType::F32)
        .expect("alloc")
}

// Lê um tensor F32 marcado para leitura (após o commit).
fn read_f32(plan: &mut dyn DevicePlan, id: DeviceTensorId, len: usize) -> Vec<f32> {
    let mut out = Tensor::zeros_f32(Shape::new(vec![len])).expect("saída");
    plan.read_output(id, &mut out).expect("ler");
    out.as_f32().expect("F32").to_vec()
}

// Tensor q4_0 zerado com a forma `[n_kv, capacity, head_dim]`.
fn q4_0_zeros(n_kv: usize, capacity: usize, head_dim: usize) -> Tensor {
    let bytes = n_kv * capacity * (head_dim / 32) * 18;
    Tensor::from_quantized(
        DType::Q4_0,
        Shape::new(vec![n_kv, capacity, head_dim]),
        vec![0u8; bytes],
    )
    .expect("cache q4_0")
}

// Tensor q4_0 vazio da mesma forma, para receber a leitura.
fn q4_0_out(n_kv: usize, capacity: usize, head_dim: usize) -> Tensor {
    q4_0_zeros(n_kv, capacity, head_dim)
}

// Bytes de uma linha q4_0 no layout `[n_kv, capacity, head_dim]`.
fn row_range(capacity: usize, head_dim: usize, kv: usize, pos: usize) -> (usize, usize) {
    let row = (head_dim / 32) * 18;
    let start = (kv * capacity + pos) * row;
    (start, start + row)
}

#[test]
fn kv_write_q4_0_grava_bytes_iguais_ao_q4_0_do_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let (n_kv, head_dim, capacity, position) = (2usize, 128usize, 3usize, 1usize);
    let (index_dim, kpool) = (32usize, 4usize);
    let mut k = values(0x1101, n_kv * head_dim);
    let mut v = values(0x2202, n_kv * head_dim);
    // Bloco todo zero (d = 0) e bloco só positivo exercitam os extremos da
    // quantização: o primeiro cai no inverso zero, o segundo no sinal de d.
    k[..32].fill(0.0);
    v[..32].iter_mut().for_each(|value| *value = value.abs());
    let keys = q4_0_zeros(n_kv, capacity, head_dim);
    let values_t = q4_0_zeros(n_kv, capacity, head_dim);
    let raw = vec![0.0f32; capacity * index_dim];
    let pooled = vec![0.0f32; capacity.div_ceil(kpool) * index_dim];

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let (keys_id, values_id, _, _) = plan
        .attach_qsa_state(
            0x31, 0, &keys, &values_t, &raw, &pooled, index_dim, kpool, 0, true,
        )
        .expect("attach qsa");
    let k_id = upload_f32(&mut *plan, &[n_kv, head_dim], &k);
    let v_id = upload_f32(&mut *plan, &[n_kv, head_dim], &v);
    plan.kv_write_q4_0(
        keys_id, values_id, k_id, v_id, n_kv, head_dim, capacity, position,
    )
    .expect("kv_write_q4_0");
    plan.request_readback(keys_id).expect("rb keys");
    plan.request_readback(values_id).expect("rb values");
    plan.commit().expect("commit");
    let mut keys_out = q4_0_out(n_kv, capacity, head_dim);
    let mut values_out = q4_0_out(n_kv, capacity, head_dim);
    plan.read_output(keys_id, &mut keys_out).expect("ler keys");
    plan.read_output(values_id, &mut values_out)
        .expect("ler values");
    drop(plan);

    let row_bytes = (head_dim / 32) * 18;
    let keys_bytes = keys_out.as_bytes().expect("q4_0");
    let values_bytes = values_out.as_bytes().expect("q4_0");
    for kv in 0..n_kv {
        let mut expected_k = vec![0u8; row_bytes];
        let mut expected_v = vec![0u8; row_bytes];
        let source = kv * head_dim..(kv + 1) * head_dim;
        q4_0::quantize_row(&k[source.clone()], &mut expected_k).expect("quantizar k");
        q4_0::quantize_row(&v[source], &mut expected_v).expect("quantizar v");
        let (start, end) = row_range(capacity, head_dim, kv, position);
        assert_eq!(&keys_bytes[start..end], expected_k.as_slice(), "K kv {kv}");
        assert_eq!(
            &values_bytes[start..end],
            expected_v.as_slice(),
            "V kv {kv}"
        );
        // As demais posições não podem ser tocadas.
        for pos in 0..capacity {
            if pos == position {
                continue;
            }
            let (start, end) = row_range(capacity, head_dim, kv, pos);
            assert!(
                keys_bytes[start..end].iter().all(|&byte| byte == 0),
                "K pos {pos}"
            );
            assert!(
                values_bytes[start..end].iter().all(|&byte| byte == 0),
                "V pos {pos}"
            );
        }
    }
}

#[test]
fn attention_selected_q4_0_bate_com_referencia() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let (n_heads, n_kv, head_dim, capacity) = (4usize, 2usize, 64usize, 5usize);
    let (index_dim, kpool) = (16usize, 2usize);
    let row_bytes = (head_dim / 32) * 18;
    let keys_f32 = values(0x3303, n_kv * capacity * head_dim);
    let values_f32 = values(0x4404, n_kv * capacity * head_dim);
    let mut keys_bytes = vec![0u8; n_kv * capacity * row_bytes];
    let mut values_bytes = vec![0u8; n_kv * capacity * row_bytes];
    for kv in 0..n_kv {
        for pos in 0..capacity {
            let source = (kv * capacity + pos) * head_dim..(kv * capacity + pos + 1) * head_dim;
            let (start, end) = row_range(capacity, head_dim, kv, pos);
            q4_0::quantize_row(&keys_f32[source.clone()], &mut keys_bytes[start..end])
                .expect("quantizar k");
            q4_0::quantize_row(&values_f32[source], &mut values_bytes[start..end])
                .expect("quantizar v");
        }
    }
    let keys = Tensor::from_quantized(
        DType::Q4_0,
        Shape::new(vec![n_kv, capacity, head_dim]),
        keys_bytes.clone(),
    )
    .expect("keys q4_0");
    let values_t = Tensor::from_quantized(
        DType::Q4_0,
        Shape::new(vec![n_kv, capacity, head_dim]),
        values_bytes.clone(),
    )
    .expect("values q4_0");
    let raw = vec![0.0f32; capacity * index_dim];
    let pooled = vec![0.0f32; capacity.div_ceil(kpool) * index_dim];
    let query = values(0x5505, n_heads * head_dim);
    let cells: Vec<usize> = vec![0, 2, 3];
    let scale = 1.0 / (head_dim as f32).sqrt();

    // Referência: desquantiza as linhas atendidas e calcula a atenção GQA.
    let group = n_heads / n_kv;
    let mut expected = vec![0.0f32; n_heads * head_dim];
    for head in 0..n_heads {
        let kv = head / group;
        let q = &query[head * head_dim..(head + 1) * head_dim];
        let mut scores = vec![0.0f32; cells.len()];
        let mut keys_dec = vec![0.0f32; cells.len() * head_dim];
        let mut values_dec = vec![0.0f32; cells.len() * head_dim];
        for (slot, &pos) in cells.iter().enumerate() {
            let (start, end) = row_range(capacity, head_dim, kv, pos);
            q4_0::dequantize_row(
                &keys_bytes[start..end],
                &mut keys_dec[slot * head_dim..(slot + 1) * head_dim],
            )
            .expect("desquantizar k");
            q4_0::dequantize_row(
                &values_bytes[start..end],
                &mut values_dec[slot * head_dim..(slot + 1) * head_dim],
            )
            .expect("desquantizar v");
            let key = &keys_dec[slot * head_dim..(slot + 1) * head_dim];
            let dot: f32 = q.iter().zip(key).map(|(a, b)| a * b).sum();
            scores[slot] = dot * scale;
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for score in &mut scores {
            *score = (*score - max).exp();
            sum += *score;
        }
        for (slot, score) in scores.iter().enumerate() {
            let weight = score / sum;
            let value = &values_dec[slot * head_dim..(slot + 1) * head_dim];
            for d in 0..head_dim {
                expected[head * head_dim + d] += weight * value[d];
            }
        }
    }

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let (keys_id, values_id, _, _) = plan
        .attach_qsa_state(
            0x32, 0, &keys, &values_t, &raw, &pooled, index_dim, kpool, capacity, true,
        )
        .expect("attach qsa");
    let query_id = upload_f32(&mut *plan, &[n_heads, head_dim], &query);
    let cells_id = alloc_f32(&mut *plan, &[cells.len()]);
    let mut cell_bytes = Vec::with_capacity(cells.len() * 4);
    for &cell in &cells {
        cell_bytes.extend_from_slice(&(cell as u32).to_le_bytes());
    }
    plan.upload_region_bytes(cells_id, 0, &cell_bytes)
        .expect("células");
    let output_id = alloc_f32(&mut *plan, &[n_heads, head_dim]);
    plan.attention_selected_q4_0(
        query_id, keys_id, values_id, cells_id, n_heads, n_kv, head_dim, capacity, scale, output_id,
    )
    .expect("attention_selected_q4_0");
    plan.request_readback(output_id).expect("rb");
    plan.commit().expect("commit");
    let actual = read_f32(&mut *plan, output_id, n_heads * head_dim);
    drop(plan);
    assert_close(&actual, &expected, 1e-5);
}

#[test]
fn rms_norm_heads_no_lugar_bate_com_referencia() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let (heads, head_dim) = (3usize, 64usize);
    let epsilon = 1e-6f32;
    let input = values(0x6606, heads * head_dim);
    let weight: Vec<f32> = values(0x7707, head_dim)
        .into_iter()
        .map(|value| 1.0 + 0.1 * value)
        .collect();
    let mut expected = vec![0.0f32; heads * head_dim];
    for head in 0..heads {
        let base = head * head_dim;
        let slice = &input[base..base + head_dim];
        let mean: f32 = slice.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
        let scale = (mean + epsilon).sqrt().recip();
        for i in 0..head_dim {
            expected[base + i] = slice[i] * scale * weight[i];
        }
    }

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = upload_f32(&mut *plan, &[heads, head_dim], &input);
    let weight_t = Tensor::from_f32(Shape::new(vec![head_dim]), weight).expect("gama");
    // No lugar, como na camada QSA do plano (`q` e `k` normalizados sobre si).
    plan.rms_norm_heads(input_id, &weight_t, head_dim, epsilon, input_id)
        .expect("rms_norm_heads");
    plan.request_readback(input_id).expect("rb");
    plan.commit().expect("commit");
    let actual = read_f32(&mut *plan, input_id, heads * head_dim);
    drop(plan);
    assert_close(&actual, &expected, 1e-5);
}

#[test]
fn rope_table_partial_bate_com_referencia() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let (n_heads, head_dim, rope_dim) = (2usize, 64usize, 16usize);
    let half = rope_dim / 2;
    let position = 5usize;
    let theta = 10_000.0f32;
    let theta_scale = theta.powf(-2.0 / rope_dim as f32);
    let mut table = vec![0.0f32; rope_dim];
    let mut current = position as f32;
    for i in 0..half {
        let (sin, cos) = current.sin_cos();
        table[i] = cos;
        table[half + i] = sin;
        current *= theta_scale;
    }
    let input = values(0x8808, n_heads * head_dim);
    let mut expected = input.clone();
    for head in 0..n_heads {
        let base = head * head_dim;
        for i in 0..half {
            let a = input[base + i];
            let b = input[base + i + half];
            let cos = table[i];
            let sin = table[half + i];
            expected[base + i] = a * cos - b * sin;
            expected[base + i + half] = a * sin + b * cos;
        }
    }

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = upload_f32(&mut *plan, &[n_heads, head_dim], &input);
    let table_id = upload_f32(&mut *plan, &[1, rope_dim], &table);
    plan.rope_table_partial(input_id, table_id, rope_dim)
        .expect("rope_table_partial");
    plan.request_readback(input_id).expect("rb");
    plan.commit().expect("commit");
    let actual = read_f32(&mut *plan, input_id, n_heads * head_dim);
    drop(plan);
    assert_close(&actual, &expected, 1e-5);
    // Dimensões fora de `rope_dim` precisam ficar intactas.
    for head in 0..n_heads {
        let base = head * head_dim;
        assert_eq!(
            &actual[base + rope_dim..base + head_dim],
            &input[base + rope_dim..base + head_dim]
        );
    }
}

#[test]
fn sigmoid_mul_bate_com_referencia() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    // 130 valores cobrem mais de um grupo de trabalho (64 threads cada).
    let n = 130usize;
    let input = values(0x9909, n);
    let gate: Vec<f32> = values(0xaa0a, n)
        .into_iter()
        .map(|value| value * 3.0)
        .collect();
    let expected: Vec<f32> = input
        .iter()
        .zip(&gate)
        .map(|(&x, &g)| x * (1.0 / (1.0 + (-g).exp())))
        .collect();

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = upload_f32(&mut *plan, &[n], &input);
    let gate_id = upload_f32(&mut *plan, &[n], &gate);
    let output_id = alloc_f32(&mut *plan, &[n]);
    plan.sigmoid_mul(input_id, gate_id, output_id)
        .expect("sigmoid_mul");
    plan.request_readback(output_id).expect("rb");
    plan.commit().expect("commit");
    let actual = read_f32(&mut *plan, output_id, n);
    drop(plan);
    assert_close(&actual, &expected, 1e-5);
}

#[test]
fn indexer_score_bate_com_referencia() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    // `dim` múltiplo de 8 usa o caminho de oito acumuladores; `dim` 12 cai na
    // soma linear escalar. Ambos precisam bater com a referência.
    for (n_heads, dim, blocks) in [(2usize, 32usize, 3usize), (3usize, 12usize, 2usize)] {
        let query = values(0xbb0b, n_heads * dim);
        let pooled = values(0xcc0c, blocks * dim);
        let scale = 1.0 / (dim as f32).sqrt();
        let mut expected = vec![0.0f32; blocks];
        for block in 0..blocks {
            let key = &pooled[block * dim..(block + 1) * dim];
            let mut total = 0.0f32;
            for head in 0..n_heads {
                let q = &query[head * dim..(head + 1) * dim];
                let dot: f32 = q.iter().zip(key).map(|(a, b)| a * b).sum();
                total += dot.max(0.0) * scale;
            }
            expected[block] = total;
        }

        let mut plan = vulkan
            .begin_device_plan()
            .expect("plano")
            .expect("vulkan oferece plano");
        let query_id = upload_f32(&mut *plan, &[n_heads, dim], &query);
        let pooled_id = upload_f32(&mut *plan, &[blocks, dim], &pooled);
        let scores_id = alloc_f32(&mut *plan, &[blocks]);
        plan.indexer_score(query_id, pooled_id, n_heads, dim, blocks, scale, scores_id)
            .expect("indexer_score");
        plan.request_readback(scores_id).expect("rb");
        plan.commit().expect("commit");
        let actual = read_f32(&mut *plan, scores_id, blocks);
        drop(plan);
        assert_close(&actual, &expected, 1e-5);
    }
}

#[test]
fn indexer_pool_bate_com_referencia() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let (dim, kpool, capacity, rope_dim) = (32usize, 4usize, 8usize, 16usize);
    let (first, block) = (4usize, 1usize);
    let max_blocks = capacity.div_ceil(kpool);
    let epsilon = 1e-6f32;
    let theta = 10_000.0f32;
    let raw = values(0xdd0d, capacity * dim);
    let weight: Vec<f32> = values(0xee0e, dim)
        .into_iter()
        .map(|value| 1.0 + 0.1 * value)
        .collect();
    let half = rope_dim / 2;
    let theta_scale = theta.powf(-2.0 / rope_dim as f32);
    let mut table = vec![0.0f32; rope_dim];
    let mut current = first as f32;
    for i in 0..half {
        let (sin, cos) = current.sin_cos();
        table[i] = cos;
        table[half + i] = sin;
        current *= theta_scale;
    }
    // Referência: média dos membros, RMSNorm e RoPE Neox nas primeiras
    // dimensões, como `Indexer::record_key`.
    let inv = 1.0 / kpool as f32;
    let mut mean = vec![0.0f32; dim];
    for member in 0..kpool {
        let key = &raw[(first + member) * dim..(first + member + 1) * dim];
        for (slot, &value) in mean.iter_mut().zip(key) {
            *slot += value;
        }
    }
    for value in &mut mean {
        *value *= inv;
    }
    let mean_sq: f32 = mean.iter().map(|v| v * v).sum::<f32>() / dim as f32;
    let scale = (mean_sq + epsilon).sqrt().recip();
    let normed: Vec<f32> = mean
        .iter()
        .zip(&weight)
        .map(|(&value, &gamma)| value * scale * gamma)
        .collect();
    let mut expected = vec![0.0f32; dim];
    for i in 0..half {
        let a = normed[i];
        let b = normed[i + half];
        let cos = table[i];
        let sin = table[half + i];
        expected[i] = a * cos - b * sin;
        expected[i + half] = a * sin + b * cos;
    }
    expected[rope_dim..].copy_from_slice(&normed[rope_dim..]);

    let keys = q4_0_zeros(1, capacity, 64);
    let values_t = q4_0_zeros(1, capacity, 64);
    let pooled_host = vec![0.0f32; max_blocks * dim];
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let (_, _, raw_id, pooled_id) = plan
        .attach_qsa_state(
            0x33,
            0,
            &keys,
            &values_t,
            &raw,
            &pooled_host,
            dim,
            kpool,
            capacity,
            true,
        )
        .expect("attach qsa");
    let weight_t = Tensor::from_f32(Shape::new(vec![dim]), weight).expect("gama");
    let table_id = upload_f32(&mut *plan, &[rope_dim], &table);
    plan.indexer_pool(
        raw_id, &weight_t, table_id, pooled_id, dim, kpool, first, block, rope_dim, epsilon,
    )
    .expect("indexer_pool");
    plan.request_readback(pooled_id).expect("rb");
    plan.commit().expect("commit");
    let actual = read_f32(&mut *plan, pooled_id, max_blocks * dim);
    drop(plan);
    assert_close(&actual[block * dim..(block + 1) * dim], &expected, 1e-5);
    assert!(actual[..block * dim].iter().all(|&value| value == 0.0));
}

#[test]
fn attach_qsa_state_envia_prefixo_e_reusa_buffers() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let (n_kv, capacity, head_dim) = (2usize, 4usize, 64usize);
    let (index_dim, kpool) = (16usize, 2usize);
    let max_blocks = capacity.div_ceil(kpool);
    let row_bytes = (head_dim / 32) * 18;
    let valid = 3usize;
    let mut keys_bytes = vec![0u8; n_kv * capacity * row_bytes];
    let mut values_bytes = vec![0u8; n_kv * capacity * row_bytes];
    for kv in 0..n_kv {
        for pos in 0..valid {
            let (start, end) = row_range(capacity, head_dim, kv, pos);
            for (offset, byte) in keys_bytes[start..end].iter_mut().enumerate() {
                *byte = (kv * 97 + pos * 13 + offset) as u8;
            }
            for (offset, byte) in values_bytes[start..end].iter_mut().enumerate() {
                *byte = (kv * 41 + pos * 7 + offset + 5) as u8;
            }
        }
    }
    let keys = Tensor::from_quantized(
        DType::Q4_0,
        Shape::new(vec![n_kv, capacity, head_dim]),
        keys_bytes.clone(),
    )
    .expect("keys");
    let values_t = Tensor::from_quantized(
        DType::Q4_0,
        Shape::new(vec![n_kv, capacity, head_dim]),
        values_bytes.clone(),
    )
    .expect("values");
    let raw = values(0xf00d, capacity * index_dim);
    let pooled = values(0xbeef, max_blocks * index_dim);

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let (keys_id, values_id, raw_id, pooled_id) = plan
        .attach_qsa_state(
            0x34, 0, &keys, &values_t, &raw, &pooled, index_dim, kpool, valid, true,
        )
        .expect("attach com upload");
    for id in [keys_id, values_id, raw_id, pooled_id] {
        plan.request_readback(id).expect("rb");
    }
    plan.commit().expect("commit");
    let mut keys_out = q4_0_out(n_kv, capacity, head_dim);
    let mut values_out = q4_0_out(n_kv, capacity, head_dim);
    plan.read_output(keys_id, &mut keys_out).expect("ler keys");
    plan.read_output(values_id, &mut values_out)
        .expect("ler values");
    let raw_out = read_f32(&mut *plan, raw_id, capacity * index_dim);
    let pooled_out = read_f32(&mut *plan, pooled_id, max_blocks * index_dim);
    drop(plan);

    let got_keys = keys_out.as_bytes().expect("q4_0").to_vec();
    let got_values = values_out.as_bytes().expect("q4_0").to_vec();
    for kv in 0..n_kv {
        for pos in 0..capacity {
            let (start, end) = row_range(capacity, head_dim, kv, pos);
            if pos < valid {
                assert_eq!(
                    &got_keys[start..end],
                    &keys_bytes[start..end],
                    "K {kv}/{pos}"
                );
                assert_eq!(
                    &got_values[start..end],
                    &values_bytes[start..end],
                    "V {kv}/{pos}"
                );
            } else {
                assert!(
                    got_keys[start..end].iter().all(|&byte| byte == 0),
                    "K {kv}/{pos}"
                );
                assert!(
                    got_values[start..end].iter().all(|&byte| byte == 0),
                    "V {kv}/{pos}"
                );
            }
        }
    }
    assert_eq!(&raw_out[..valid * index_dim], &raw[..valid * index_dim]);
    assert!(
        raw_out[valid * index_dim..]
            .iter()
            .all(|&value| value == 0.0)
    );
    let blocks = valid / kpool;
    assert_eq!(
        &pooled_out[..blocks * index_dim],
        &pooled[..blocks * index_dim]
    );
    assert!(
        pooled_out[blocks * index_dim..]
            .iter()
            .all(|&value| value == 0.0)
    );

    // Segunda submissão reusa os buffers persistentes sem reenviar o host.
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let (keys_id, values_id, raw_id, pooled_id) = plan
        .attach_qsa_state(
            0x34,
            0,
            &keys,
            &values_t,
            &[],
            &[],
            index_dim,
            kpool,
            0,
            false,
        )
        .expect("attach em reuso");
    for id in [keys_id, values_id, raw_id, pooled_id] {
        plan.request_readback(id).expect("rb");
    }
    plan.commit().expect("commit");
    let mut keys_again = q4_0_out(n_kv, capacity, head_dim);
    let mut values_again = q4_0_out(n_kv, capacity, head_dim);
    plan.read_output(keys_id, &mut keys_again)
        .expect("ler keys");
    plan.read_output(values_id, &mut values_again)
        .expect("ler values");
    let raw_again = read_f32(&mut *plan, raw_id, capacity * index_dim);
    let pooled_again = read_f32(&mut *plan, pooled_id, max_blocks * index_dim);
    drop(plan);
    assert_eq!(keys_again.as_bytes().expect("q4_0"), got_keys.as_slice());
    assert_eq!(
        values_again.as_bytes().expect("q4_0"),
        got_values.as_slice()
    );
    assert_eq!(raw_again, raw_out);
    assert_eq!(pooled_again, pooled_out);

    // Estado ausente com `upload == false` precisa falhar.
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    assert!(
        plan.attach_qsa_state(
            0x99,
            0,
            &keys,
            &values_t,
            &[],
            &[],
            index_dim,
            kpool,
            0,
            false
        )
        .is_err(),
        "cache desconhecido sem upload deve falhar"
    );
}
