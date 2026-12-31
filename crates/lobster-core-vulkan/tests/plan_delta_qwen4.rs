//! Cobertura da recorrência delta net nas dimensões usadas pelo Qwen4.

mod common;

use common::{assert_close, backend_or_skip, t32, values};
use lobster_core_backend::Backend;
use lobster_core_tensor::{DType, Shape, Tensor};

#[test]
fn recorrencia_delta_dimensoes_qwen4() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let head_dim = 128usize;
    let n_v_heads = 32usize;
    let n_k_heads = 16usize;
    let state_len = n_v_heads * head_dim * head_dim;
    let state0 = values(0x901, state_len)
        .into_iter()
        .map(|value| value * 4.0)
        .collect::<Vec<_>>();
    let q = values(0x902, n_k_heads * head_dim);
    let k = values(0x903, n_k_heads * head_dim);
    let v = values(0x904, n_v_heads * head_dim);
    let gate = values(0x905, n_v_heads)
        .into_iter()
        .map(|value| -2.0 + value * 0.1)
        .collect::<Vec<_>>();
    let beta = values(0x906, n_v_heads)
        .into_iter()
        .map(|value| 0.5 + value * 0.2)
        .collect::<Vec<_>>();

    let mut state_ref = state0.clone();
    let mut out_ref = vec![0.0f32; n_v_heads * head_dim];
    let scale = 1.0 / (head_dim as f32).sqrt();
    for head in 0..n_v_heads {
        let source = (head % n_k_heads) * head_dim;
        let qh = &q[source..source + head_dim];
        let kh = &k[source..source + head_dim];
        let vh = &v[head * head_dim..(head + 1) * head_dim];
        let cell = &mut state_ref[head * head_dim * head_dim..(head + 1) * head_dim * head_dim];
        let decay = gate[head].exp();
        for j in 0..head_dim {
            let row = &mut cell[j * head_dim..(j + 1) * head_dim];
            let projection = row.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>();
            let delta = (vh[j] - decay * projection) * beta[head];
            for (value, &key) in row.iter_mut().zip(kh) {
                *value = value.mul_add(decay, delta * key);
            }
            out_ref[head * head_dim + j] =
                row.iter().zip(qh).map(|(a, b)| a * b).sum::<f32>() * scale;
        }
    }

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("Vulkan oferece plano");
    let state = alloc_upload(&mut *plan, &state0);
    let q_id = alloc_upload(&mut *plan, &q);
    let k_id = alloc_upload(&mut *plan, &k);
    let v_id = alloc_upload(&mut *plan, &v);
    let gate_id = alloc_upload(&mut *plan, &gate);
    let beta_id = alloc_upload(&mut *plan, &beta);
    let out_id = plan
        .alloc(Shape::new(vec![n_v_heads * head_dim]), DType::F32)
        .expect("alocar saída");
    plan.delta_recurrence(
        state, q_id, k_id, v_id, gate_id, beta_id, n_k_heads, head_dim, out_id,
    )
    .expect("recorrência");
    plan.request_readback(state).expect("readback estado");
    plan.request_readback(out_id).expect("readback saída");
    plan.commit().expect("executar plano");

    let mut state_gpu = Tensor::zeros_f32(Shape::new(vec![state_len])).expect("estado");
    plan.read_output(state, &mut state_gpu).expect("ler estado");
    let mut out_gpu = Tensor::zeros_f32(Shape::new(vec![n_v_heads * head_dim])).expect("saída");
    plan.read_output(out_id, &mut out_gpu).expect("ler saída");
    assert_close(state_gpu.as_f32().expect("estado F32"), &state_ref, 1e-4);
    assert_close(out_gpu.as_f32().expect("saída F32"), &out_ref, 1e-4);
}

fn alloc_upload(
    plan: &mut dyn lobster_core_backend::DevicePlan,
    values: &[f32],
) -> lobster_core_backend::DeviceTensorId {
    let id = plan
        .alloc(Shape::new(vec![values.len()]), DType::F32)
        .expect("alocar entrada");
    plan.upload(id, &t32(&[values.len()], values))
        .expect("enviar entrada");
    id
}
