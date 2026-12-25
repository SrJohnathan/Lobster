//! Testes do plano residente e do KV cache persistente no backend WGPU.

mod common;

use common::{assert_close, backend_or_skip, t32, values};
use lobster_core_backend::Backend;
use lobster_core_tensor::{DType, Shape, Tensor};

#[test]
fn plano_executa_soma_e_bate_com_referencia() {
    let Some(wgpu) = backend_or_skip() else {
        return;
    };
    let a = t32(&[4], &[1.0, 2.0, 3.0, 4.0]);
    let b = t32(&[4], &[4.0, 3.0, 2.0, 1.0]);
    let mut plan = wgpu
        .begin_device_plan()
        .expect("plano")
        .expect("wgpu oferece plano");
    let a_id = plan
        .alloc(Shape::new(vec![4]), DType::F32)
        .expect("alloc a");
    let b_id = plan
        .alloc(Shape::new(vec![4]), DType::F32)
        .expect("alloc b");
    let out_id = plan
        .alloc(Shape::new(vec![4]), DType::F32)
        .expect("alloc saída");
    plan.upload(a_id, &a).expect("upload a");
    plan.upload(b_id, &b).expect("upload b");
    plan.add(a_id, b_id, out_id).expect("add");
    plan.request_readback(out_id).expect("readback");
    plan.commit().expect("commit");
    let mut out = Tensor::zeros_f32(Shape::new(vec![4])).expect("saída");
    plan.read_output(out_id, &mut out).expect("ler saída");
    assert_close(out.as_f32().expect("F32"), &[5.0, 5.0, 5.0, 5.0], 1e-6);
}

#[test]
fn attach_kv_cache_envia_uma_vez_e_reutiliza_buffers() {
    let Some(wgpu) = backend_or_skip() else {
        return;
    };
    let keys = t32(&[1, 4, 4], &values(0x8080, 16));
    let values_t = t32(&[1, 4, 4], &values(0x9090, 16));
    let mut plan = wgpu
        .begin_device_plan()
        .expect("plano")
        .expect("wgpu oferece plano");
    let (keys_id, values_id) = plan
        .attach_kv_cache(0xBEEF, 0, &keys, &values_t, 2)
        .expect("attach inicial");
    plan.request_readback(keys_id).expect("readback keys");
    plan.request_readback(values_id).expect("readback values");
    plan.commit().expect("commit");
    let mut keys_out = Tensor::zeros_f32(Shape::new(vec![1, 4, 4])).expect("saída");
    let mut values_out = Tensor::zeros_f32(Shape::new(vec![1, 4, 4])).expect("saída");
    plan.read_output(keys_id, &mut keys_out).expect("ler keys");
    plan.read_output(values_id, &mut values_out)
        .expect("ler values");
    assert_close(
        keys_out.as_f32().expect("F32"),
        keys.as_f32().expect("F32"),
        1e-6,
    );
    assert_close(
        values_out.as_f32().expect("F32"),
        values_t.as_f32().expect("F32"),
        1e-6,
    );
    drop(plan);

    let mut plan = wgpu
        .begin_device_plan()
        .expect("plano")
        .expect("wgpu oferece plano");
    let (keys_id, _) = plan
        .attach_kv_cache(0xBEEF, 0, &keys, &values_t, 0)
        .expect("attach reutilizado");
    plan.request_readback(keys_id).expect("readback keys");
    plan.commit().expect("commit");
    let mut reused = Tensor::zeros_f32(Shape::new(vec![1, 4, 4])).expect("saída");
    plan.read_output(keys_id, &mut reused).expect("ler keys");
    assert_close(
        reused.as_f32().expect("F32"),
        keys.as_f32().expect("F32"),
        1e-6,
    );
}
