//! Testes do plano residente e da pré-carga de pesos no backend Vulkan.

mod common;

use common::{assert_close, backend_or_skip, cpu, t32, values};
use lobster_core_backend::Backend;
use lobster_core_tensor::{DType, Shape, Tensor};

#[test]
fn plano_executa_cadeia_e_bate_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let input = t32(&[4], &values(0x1010, 4));
    let residual = t32(&[4], &values(0x2020, 4));
    let bias = t32(&[4], &values(0x3030, 4));

    let mut expected_input = input.clone();
    reference
        .add_bias_in_place(&mut expected_input, &bias)
        .expect("cpu bias");
    let mut expected_full = Tensor::zeros_f32(Shape::new(vec![4])).expect("saída cpu");
    reference
        .add(&expected_input, &residual, &mut expected_full)
        .expect("cpu add");
    let expected = &expected_full.as_f32().expect("F32")[1..3];

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = plan
        .alloc(Shape::new(vec![4]), DType::F32)
        .expect("alloc input");
    plan.upload(input_id, &input).expect("upload input");
    let residual_id = plan
        .alloc(Shape::new(vec![4]), DType::F32)
        .expect("alloc residual");
    plan.upload(residual_id, &residual)
        .expect("upload residual");
    let sum_id = plan
        .alloc(Shape::new(vec![4]), DType::F32)
        .expect("alloc soma");
    let copied_id = plan
        .alloc(Shape::new(vec![2]), DType::F32)
        .expect("alloc cópia");
    plan.add_bias_in_place(input_id, &bias)
        .expect("bias no plano");
    plan.add(input_id, residual_id, sum_id)
        .expect("add no plano");
    plan.copy_region(sum_id, 4, copied_id, 0, 8)
        .expect("cópia de região");
    plan.request_readback(copied_id).expect("readback");
    plan.commit().expect("commit");
    let mut actual = Tensor::zeros_f32(Shape::new(vec![2])).expect("saída");
    plan.read_output(copied_id, &mut actual).expect("ler saída");
    drop(plan);
    assert_close(actual.as_f32().expect("F32"), expected, 1e-6);
    let metrics = vulkan.metrics();
    assert!(metrics.dispatches >= 2);
    assert!(metrics.download_bytes >= 8);
}

#[test]
fn plano_rejeita_estados_invalidos() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let id = plan.alloc(Shape::new(vec![4]), DType::F32).expect("alloc");
    assert!(
        plan.alloc(Shape::new(vec![4]), DType::F16).is_err(),
        "plano deste estágio aceita apenas F32"
    );
    assert!(
        plan.reshape(id, Shape::new(vec![3])).is_err(),
        "reshape precisa preservar elementos"
    );
    plan.request_readback(id).expect("readback");
    let mut out = Tensor::zeros_f32(Shape::new(vec![4])).expect("saída");
    assert!(
        plan.read_output(id, &mut out).is_err(),
        "leitura exige commit"
    );
    plan.commit().expect("commit vazio");
    assert!(plan.commit().is_err(), "commit duplicado deve falhar");
}

#[test]
fn preload_envia_peso_uma_vez_e_plano_reutiliza_cache() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let rows = 2;
    let cols = 4;
    let weight = t32(&[rows, cols], &values(0x4040, rows * cols));
    let input = t32(&[cols], &values(0x5050, cols));
    let mut expected = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída cpu");
    reference
        .mat_vec(&weight, &input, &mut expected)
        .expect("cpu");

    vulkan.preload_weights(&[&weight]).expect("preload");
    let after_first = vulkan.metrics();
    assert_eq!(after_first.weight_cache_misses, 1);
    assert!(after_first.upload_bytes >= (rows * cols * 4) as u64);
    vulkan
        .preload_weights(&[&weight])
        .expect("preload repetido");
    let after_second = vulkan.metrics();
    assert_eq!(after_second.weight_cache_misses, 1);
    assert_eq!(after_second.weight_cache_hits, 1);

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = plan
        .alloc(Shape::new(vec![cols]), DType::F32)
        .expect("alloc input");
    plan.upload(input_id, &input).expect("upload input");
    let out_id = plan
        .alloc(Shape::new(vec![rows]), DType::F32)
        .expect("alloc saída");
    plan.mat_vec(&weight, input_id, out_id).expect("mat_vec");
    plan.request_readback(out_id).expect("readback");
    plan.commit().expect("commit");
    let mut actual = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    plan.read_output(out_id, &mut actual).expect("ler saída");
    assert_close(
        actual.as_f32().expect("F32"),
        expected.as_f32().expect("F32"),
        1e-5,
    );
}

#[test]
fn preload_automatico_mantem_pesos_sem_eviccao() {
    if std::env::var_os("LOBSTER_VULKAN_CACHE_MB").is_some() {
        return;
    }
    let Ok(vulkan) = lobster_core_vulkan::VulkanBackend::new() else {
        return;
    };
    let weight_a = t32(&[2, 4], &values(0x1111, 8));
    let weight_b = t32(&[2, 4], &values(0x2222, 8));
    let input = t32(&[4], &values(0x3333, 4));
    let mut out = Tensor::zeros_f32(Shape::new(vec![2])).expect("saída");

    vulkan
        .preload_weights(&[&weight_a, &weight_b])
        .expect("preload automático");
    let after_preload = vulkan.metrics();
    assert_eq!(after_preload.weight_cache_misses, 2);
    assert_eq!(after_preload.weight_cache_evictions, 0);

    vulkan.mat_vec(&weight_a, &input, &mut out).expect("A");
    vulkan.mat_vec(&weight_b, &input, &mut out).expect("B");
    let after_use = vulkan.metrics();
    assert_eq!(after_use.weight_cache_hits, 2);
    assert_eq!(after_use.weight_cache_misses, 2);
    assert_eq!(after_use.weight_cache_evictions, 0);
}

#[test]
fn orcamento_explicito_limita_cache_e_nao_cresce() {
    let Ok(vulkan) = lobster_core_vulkan::VulkanBackend::new_with_weight_budget(1) else {
        return;
    };
    let weight_a = t32(&[2, 4], &values(0x1111, 8));
    let weight_b = t32(&[2, 4], &values(0x2222, 8));

    vulkan
        .preload_weights(&[&weight_a])
        .expect("preload A com orçamento explícito");
    vulkan
        .preload_weights(&[&weight_b])
        .expect("preload B com orçamento explícito");
    let metrics = vulkan.metrics();
    assert_eq!(metrics.weight_cache_misses, 2);
    assert_eq!(metrics.weight_cache_evictions, 1);
}

#[test]
fn append_kv_dispersa_token_e_lote_para_o_cache() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let (n_kv, capacity, head_dim) = (2usize, 8usize, 64usize);
    let kv_shape = vec![n_kv, capacity, head_dim];
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let (keys_id, values_id) = plan
        .attach_kv_cache(
            0xBEEF,
            3,
            &t32(&kv_shape, &values(0x11, n_kv * capacity * head_dim)),
            &t32(&kv_shape, &values(0x22, n_kv * capacity * head_dim)),
            2,
        )
        .expect("attach inicial");
    // Lote de 3 tokens nas posições 2..5 (shape [batch, n_kv, head_dim]).
    let batch = 3usize;
    let k_src = t32(
        &[batch, n_kv, head_dim],
        &values(0x33, batch * n_kv * head_dim),
    );
    let v_src = t32(
        &[batch, n_kv, head_dim],
        &values(0x44, batch * n_kv * head_dim),
    );
    let k_id = plan
        .alloc(Shape::new(vec![batch, n_kv, head_dim]), DType::F32)
        .expect("alloc k");
    plan.upload(k_id, &k_src).expect("upload k");
    let v_id = plan
        .alloc(Shape::new(vec![batch, n_kv, head_dim]), DType::F32)
        .expect("alloc v");
    plan.upload(v_id, &v_src).expect("upload v");
    plan.append_kv(keys_id, values_id, k_id, v_id, 2, batch)
        .expect("append em lote");
    // Token único logo depois (posição 5, shape [n_kv, head_dim]).
    let k_one = t32(&[n_kv, head_dim], &values(0x55, n_kv * head_dim));
    let v_one = t32(&[n_kv, head_dim], &values(0x66, n_kv * head_dim));
    let k1_id = plan
        .alloc(Shape::new(vec![n_kv, head_dim]), DType::F32)
        .expect("alloc k1");
    plan.upload(k1_id, &k_one).expect("upload k1");
    let v1_id = plan
        .alloc(Shape::new(vec![n_kv, head_dim]), DType::F32)
        .expect("alloc v1");
    plan.upload(v1_id, &v_one).expect("upload v1");
    plan.append_kv(keys_id, values_id, k1_id, v1_id, 5, 1)
        .expect("append token");
    plan.request_readback(keys_id).expect("readback keys");
    plan.request_readback(values_id).expect("readback values");
    plan.commit().expect("commit");

    let mut keys_out = Tensor::zeros_f32(Shape::new(kv_shape.clone())).expect("saída");
    let mut values_out = Tensor::zeros_f32(Shape::new(kv_shape.clone())).expect("saída");
    plan.read_output(keys_id, &mut keys_out).expect("ler keys");
    plan.read_output(values_id, &mut values_out)
        .expect("ler values");
    drop(plan);

    let keys = keys_out.as_f32().expect("F32");
    let cache_values = values_out.as_f32().expect("F32");
    let k_values = k_src.as_f32().expect("F32");
    let v_values = v_src.as_f32().expect("F32");
    for t in 0..batch {
        for head in 0..n_kv {
            let src = ((t * n_kv + head) * head_dim)..((t * n_kv + head + 1) * head_dim);
            let dst = ((head * capacity + 2 + t) * head_dim)
                ..((head * capacity + 2 + t) * head_dim + head_dim);
            assert_eq!(&keys[dst.clone()], &k_values[src.clone()]);
            assert_eq!(&cache_values[dst], &v_values[src]);
        }
    }
    for head in 0..n_kv {
        let dst = ((head * capacity + 5) * head_dim)..((head * capacity + 5) * head_dim + head_dim);
        assert_eq!(
            &keys[dst],
            &k_one.as_f32().expect("F32")[head * head_dim..(head + 1) * head_dim]
        );
    }
    // Posições fora do intervalo escrito permanecem como o cache inicial
    // (0..2 enviados no attach com valid_positions = 2).
    let initial_keys = values(0x11, n_kv * capacity * head_dim);
    for head in 0..n_kv {
        for t in 0..2 {
            let dst =
                ((head * capacity + t) * head_dim)..((head * capacity + t) * head_dim + head_dim);
            let src = (head * capacity * head_dim + t * head_dim)
                ..(head * capacity * head_dim + (t + 1) * head_dim);
            assert_eq!(&keys[dst], &initial_keys[src]);
        }
    }
}

#[test]
fn attach_kv_cache_envia_uma_vez_e_reutiliza_buffers() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let keys = t32(&[1, 4, 4], &values(0x6060, 16));
    let values_t = t32(&[1, 4, 4], &values(0x7070, 16));
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let (keys_id, values_id) = plan
        .attach_kv_cache(0xCAFE, 0, &keys, &values_t, 2)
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

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let (keys_id, _) = plan
        .attach_kv_cache(0xCAFE, 0, &keys, &values_t, 0)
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
