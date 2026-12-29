//! Testes das operações de plano usadas pelo Gemma 4: GELU-mul, escala,
//! soma com escala, RoPE tabular e atenção com janela deslizante.

mod common;

use common::{assert_close, backend_or_skip, cpu, t32, values};
use lobster_core_backend::{Backend, DevicePlan};
use lobster_core_tensor::{DType, Shape, Tensor};

// Lê um tensor F32 do plano para o host.
fn readback(
    plan: &mut dyn DevicePlan,
    id: lobster_core_backend::DeviceTensorId,
    dims: &[usize],
) -> Vec<f32> {
    plan.request_readback(id).expect("readback");
    plan.commit().expect("commit");
    read_f32(plan, id, dims)
}

// Lê a saída de um tensor já submetido no commit do plano.
fn read_f32(
    plan: &mut dyn DevicePlan,
    id: lobster_core_backend::DeviceTensorId,
    dims: &[usize],
) -> Vec<f32> {
    let mut out = Tensor::zeros_f32(Shape::new(dims.to_vec())).expect("saída");
    plan.read_output(id, &mut out).expect("ler saída");
    out.as_f32().expect("F32").to_vec()
}

#[test]
fn gelu_mul_escala_e_soma_com_escala_no_plano() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let gate_data = values(0x11, 7);
    let up_data = values(0x22, 7);
    let gate = t32(&[7], &gate_data);
    let up = t32(&[7], &up_data);
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let gate_id = plan.alloc(Shape::new(vec![7]), DType::F32).expect("gate");
    plan.upload(gate_id, &gate).expect("upload gate");
    let up_id = plan.alloc(Shape::new(vec![7]), DType::F32).expect("up");
    plan.upload(up_id, &up).expect("upload up");
    let gelu_id = plan.alloc(Shape::new(vec![7]), DType::F32).expect("gelu");
    let scale_id = plan.alloc(Shape::new(vec![7]), DType::F32).expect("scale");
    let sum_id = plan.alloc(Shape::new(vec![7]), DType::F32).expect("soma");
    plan.gelu_mul(gate_id, up_id, gelu_id).expect("gelu_mul");
    plan.scale(gate_id, 2.5, scale_id).expect("scale");
    plan.add_scaled(gate_id, up_id, 0.5, sum_id)
        .expect("add_scaled");
    // O plano admite um único commit: pede todas as leituras e depois lê.
    plan.request_readback(gelu_id).expect("readback gelu");
    plan.request_readback(scale_id).expect("readback scale");
    plan.request_readback(sum_id).expect("readback soma");
    plan.commit().expect("commit");
    let gelu_actual = read_f32(&mut *plan, gelu_id, &[7]);
    let scale_actual = read_f32(&mut *plan, scale_id, &[7]);
    let sum_actual = read_f32(&mut *plan, sum_id, &[7]);
    drop(plan);

    let gelu_expected: Vec<f32> = gate_data
        .iter()
        .zip(&up_data)
        .map(|(&x, &u)| {
            let inner = 0.797_884_6 * x * (1.0 + 0.044_715 * x * x);
            0.5 * x * (1.0 + inner.tanh()) * u
        })
        .collect();
    let scale_expected: Vec<f32> = gate_data.iter().map(|x| x * 2.5).collect();
    let sum_expected: Vec<f32> = gate_data
        .iter()
        .zip(&up_data)
        .map(|(&a, &b)| (a + b) * 0.5)
        .collect();
    assert_close(&gelu_actual, &gelu_expected, 1e-5);
    assert_close(&scale_actual, &scale_expected, 1e-6);
    assert_close(&sum_actual, &sum_expected, 1e-6);
}

#[test]
fn rope_table_gira_pares_neox_por_posicao() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    // Lote de 2 tokens, 1 cabeça, head_dim 4: pares (0,2) e (1,3).
    let data = values(0x33, 8);
    let table = t32(&[2, 4], &[0.8, 0.6, 0.5, -0.5, 0.0, 1.0, 1.0, 0.0]);
    let input = t32(&[2, 1, 4], &data);
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let data_id = plan
        .alloc(Shape::new(vec![2, 1, 4]), DType::F32)
        .expect("data");
    plan.upload(data_id, &input).expect("upload data");
    let table_id = plan
        .alloc(Shape::new(vec![2, 4]), DType::F32)
        .expect("table");
    plan.upload(table_id, &table).expect("upload table");
    plan.rope_table(data_id, table_id).expect("rope_table");
    let actual = readback(&mut *plan, data_id, &[2, 1, 4]);
    drop(plan);

    let mut expected = data.clone();
    for token in 0..2 {
        let base = token * 4;
        for pair in 0..2 {
            let cos = table.as_f32().unwrap()[token * 4 + pair];
            let sin = table.as_f32().unwrap()[token * 4 + 2 + pair];
            let first = expected[base + pair];
            let second = expected[base + pair + 2];
            expected[base + pair] = first * cos - second * sin;
            expected[base + pair + 2] = first * sin + second * cos;
        }
    }
    assert_close(&actual, &expected, 1e-6);
}

#[test]
fn attention_com_janela_bate_com_cpu_no_token_e_no_lote() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let (n_kv, capacity, head_dim, n_heads) = (1usize, 8usize, 4usize, 2usize);
    let keys = t32(
        &[n_kv, capacity, head_dim],
        &values(0x44, capacity * head_dim),
    );
    let values_t = t32(
        &[n_kv, capacity, head_dim],
        &values(0x55, capacity * head_dim),
    );
    let query = t32(&[n_heads, head_dim], &values(0x66, n_heads * head_dim));

    let mut expected = Tensor::zeros_f32(Shape::new(vec![n_heads, head_dim])).expect("cpu");
    reference
        .attention_windowed(&query, &keys, &values_t, 6, Some(3), 1.0, &mut expected)
        .expect("cpu windowed");

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let q_id = plan
        .alloc(Shape::new(vec![n_heads, head_dim]), DType::F32)
        .expect("q");
    plan.upload(q_id, &query).expect("upload q");
    let k_id = plan
        .alloc(Shape::new(vec![n_kv, capacity, head_dim]), DType::F32)
        .expect("k");
    plan.upload(k_id, &keys).expect("upload k");
    let v_id = plan
        .alloc(Shape::new(vec![n_kv, capacity, head_dim]), DType::F32)
        .expect("v");
    plan.upload(v_id, &values_t).expect("upload v");
    let out_id = plan
        .alloc(Shape::new(vec![n_heads, head_dim]), DType::F32)
        .expect("out");
    plan.attention_windowed(q_id, k_id, v_id, 6, Some(3), 1.0, out_id)
        .expect("attention_windowed");
    let actual = readback(&mut *plan, out_id, &[n_heads, head_dim]);
    drop(plan);
    assert_close(&actual, expected.as_f32().expect("F32"), 1e-5);

    // Lote de 3 tokens nas posições 2..5 com janela de 2.
    let batch = 3usize;
    let q_batch = t32(
        &[batch, n_heads, head_dim],
        &values(0x77, batch * n_heads * head_dim),
    );
    let mut expected_batch =
        Tensor::zeros_f32(Shape::new(vec![batch, n_heads, head_dim])).expect("cpu lote");
    reference
        .attention_batch_windowed(
            &q_batch,
            &keys,
            &values_t,
            2,
            Some(2),
            1.0,
            &mut expected_batch,
        )
        .expect("cpu lote janela");
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let q_id = plan
        .alloc(Shape::new(vec![batch, n_heads, head_dim]), DType::F32)
        .expect("q");
    plan.upload(q_id, &q_batch).expect("upload q");
    let k_id = plan
        .alloc(Shape::new(vec![n_kv, capacity, head_dim]), DType::F32)
        .expect("k");
    plan.upload(k_id, &keys).expect("upload k");
    let v_id = plan
        .alloc(Shape::new(vec![n_kv, capacity, head_dim]), DType::F32)
        .expect("v");
    plan.upload(v_id, &values_t).expect("upload v");
    let out_id = plan
        .alloc(Shape::new(vec![batch, n_heads, head_dim]), DType::F32)
        .expect("out");
    plan.attention_batch_windowed(q_id, k_id, v_id, 2, Some(2), 1.0, out_id)
        .expect("attention_batch_windowed");
    let actual_batch = readback(&mut *plan, out_id, &[batch, n_heads, head_dim]);
    drop(plan);
    assert_close(&actual_batch, expected_batch.as_f32().expect("F32"), 1e-5);
}
