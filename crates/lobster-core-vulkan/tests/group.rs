//! Testes dos produtos agrupados e epílogos fundidos do plano Vulkan.

mod common;

use common::{assert_close, backend_or_skip, cpu, quant_matrix, quant_tolerance, t32, values};
use lobster_core_backend::{Backend, DevicePlan, RopeParams, RopeType};
use lobster_core_tensor::{DType, Shape, Tensor};

/// Lê os tensores marcados de um plano já submetido.
fn read_all(
    plan: &mut dyn DevicePlan,
    ids: &[lobster_core_backend::DeviceTensorId],
    shapes: &[&[usize]],
) -> Vec<Vec<f32>> {
    ids.iter()
        .zip(shapes)
        .map(|(&id, dims)| {
            let mut out = Tensor::zeros_f32(Shape::new(dims.to_vec())).expect("saída");
            plan.read_output(id, &mut out).expect("leitura");
            out.as_f32().expect("F32").to_vec()
        })
        .collect()
}

#[test]
fn plano_grupo_misto_executa_num_despacho_e_bate_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let cols = 256;
    let (q4_quant, q4_dense) = quant_matrix(DType::Q4_K, 3, cols, 0xA1);
    let (q6_quant, q6_dense) = quant_matrix(DType::Q6_K, 2, cols, 0xB2);
    let dense_weight = t32(&[4, cols], &values(0xC3, 4 * cols));
    let input = t32(&[cols], &values(0xD4, cols));

    let mut expected = Vec::new();
    for weight in [&q4_dense, &q6_dense, &dense_weight] {
        let rows = weight.shape().dims()[0];
        let mut out = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída cpu");
        reference.mat_vec(weight, &input, &mut out).expect("cpu");
        expected.push(out.as_f32().expect("F32").to_vec());
    }

    let before = vulkan.metrics().dispatches;
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = plan
        .alloc(Shape::new(vec![cols]), DType::F32)
        .expect("alloc input");
    plan.upload(input_id, &input).expect("upload");
    let out_q = plan
        .alloc(Shape::new(vec![3]), DType::F32)
        .expect("alloc q");
    let out_k = plan
        .alloc(Shape::new(vec![2]), DType::F32)
        .expect("alloc k");
    let out_d = plan
        .alloc(Shape::new(vec![4]), DType::F32)
        .expect("alloc d");
    plan.mat_vec_group(
        input_id,
        &mut [
            (&q4_quant, out_q),
            (&q6_quant, out_k),
            (&dense_weight, out_d),
        ],
    )
    .expect("grupo");
    for id in [out_q, out_k, out_d] {
        plan.request_readback(id).expect("readback");
    }
    plan.commit().expect("commit");
    let actual = read_all(&mut *plan, &[out_q, out_k, out_d], &[&[3], &[2], &[4]]);
    drop(plan);
    assert_eq!(
        vulkan.metrics().dispatches - before,
        1,
        "o grupo deve custar um único despacho"
    );
    assert_close(&actual[0], &expected[0], quant_tolerance(DType::Q4_K));
    assert_close(&actual[1], &expected[1], quant_tolerance(DType::Q6_K));
    assert_close(&actual[2], &expected[2], 1e-4);
}

#[test]
fn plano_grupo_lote_bate_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let cols = 256;
    let batch = 3;
    let (q4_quant, q4_dense) = quant_matrix(DType::Q4_K, 2, cols, 0xE5);
    let (q6_quant, q6_dense) = quant_matrix(DType::Q6_K, 3, cols, 0xF6);
    let input = t32(&[batch, cols], &values(0x17, batch * cols));

    let mut expected = Vec::new();
    for weight in [&q4_dense, &q6_dense] {
        let rows = weight.shape().dims()[0];
        let mut out = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída cpu");
        reference.mat_mul(weight, &input, &mut out).expect("cpu");
        expected.push(out.as_f32().expect("F32").to_vec());
    }

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = plan
        .alloc(Shape::new(vec![batch, cols]), DType::F32)
        .expect("alloc input");
    plan.upload(input_id, &input).expect("upload");
    let out_q = plan
        .alloc(Shape::new(vec![batch, 2]), DType::F32)
        .expect("alloc q");
    let out_k = plan
        .alloc(Shape::new(vec![batch, 3]), DType::F32)
        .expect("alloc k");
    plan.mat_mul_group(input_id, &mut [(&q4_quant, out_q), (&q6_quant, out_k)])
        .expect("grupo em lote");
    for id in [out_q, out_k] {
        plan.request_readback(id).expect("readback");
    }
    plan.commit().expect("commit");
    let actual = read_all(&mut *plan, &[out_q, out_k], &[&[batch, 2], &[batch, 3]]);
    drop(plan);
    assert_close(&actual[0], &expected[0], quant_tolerance(DType::Q4_K));
    assert_close(&actual[1], &expected[1], quant_tolerance(DType::Q6_K));
}

#[test]
fn plano_grupo_lote_maior_que_quatro_bate_com_cpu() {
    // Lote 9 atravessa dois grupos de 4 tokens do shader multi (8 + 1 com
    // padding): exercita grupo com tipos mistos, SwiGLU fundido e epílogo
    // residual, incluindo a cauda do segundo grupo.
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let (rows, cols, batch) = (3, 256, 9);
    let (q4_quant, q4_dense) = quant_matrix(DType::Q4_K, rows, cols, 0x19);
    let (q6_quant, q6_dense) = quant_matrix(DType::Q6_K, 2, cols, 0x2A);
    let gate_weight = t32(&[rows, cols], &values(0x3B, rows * cols));
    let up_weight = t32(&[rows, cols], &values(0x4C, rows * cols));
    let residual = t32(&[batch, rows], &values(0x5D, batch * rows));
    let input = t32(&[batch, cols], &values(0x6E, batch * cols));

    let cpu_mul = |weight: &Tensor| {
        let mut out = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída cpu");
        reference.mat_mul(weight, &input, &mut out).expect("cpu");
        out
    };
    let q4_expected = cpu_mul(&q4_dense);
    let mut q6_expected = Tensor::zeros_f32(Shape::new(vec![batch, 2])).expect("saída cpu");
    reference
        .mat_mul(&q6_dense, &input, &mut q6_expected)
        .expect("cpu");
    let gate_cpu = cpu_mul(&gate_weight);
    let up_cpu = cpu_mul(&up_weight);
    let mut swiglu_expected = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("swiglu cpu");
    reference
        .swiglu(&gate_cpu, &up_cpu, &mut swiglu_expected)
        .expect("cpu swiglu");
    let mut add_expected = q4_expected.clone();
    reference
        .add(&add_expected.clone(), &residual, &mut add_expected)
        .expect("cpu add");

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let alloc2 = |plan: &mut dyn DevicePlan, dims: &[usize]| {
        plan.alloc(Shape::new(dims.to_vec()), DType::F32)
            .expect("alloc")
    };
    let input_id = alloc2(&mut *plan, &[batch, cols]);
    plan.upload(input_id, &input).expect("upload");
    let residual_id = alloc2(&mut *plan, &[batch, rows]);
    plan.upload(residual_id, &residual)
        .expect("upload residual");
    let out_q = alloc2(&mut *plan, &[batch, rows]);
    let out_k = alloc2(&mut *plan, &[batch, 2]);
    let out_swiglu = alloc2(&mut *plan, &[batch, rows]);
    let out_add = alloc2(&mut *plan, &[batch, rows]);
    plan.mat_mul_group(input_id, &mut [(&q4_quant, out_q), (&q6_quant, out_k)])
        .expect("grupo 8 tokens");
    plan.mat_mul_swiglu(&gate_weight, &up_weight, input_id, out_swiglu)
        .expect("swiglu 8 tokens");
    plan.mat_mul_add(&q4_quant, input_id, residual_id, out_add)
        .expect("add 8 tokens");
    for id in [out_q, out_k, out_swiglu, out_add] {
        plan.request_readback(id).expect("readback");
    }
    plan.commit().expect("commit");
    let actual = read_all(
        &mut *plan,
        &[out_q, out_k, out_swiglu, out_add],
        &[&[batch, rows], &[batch, 2], &[batch, rows], &[batch, rows]],
    );
    drop(plan);
    assert_close(
        &actual[0],
        q4_expected.as_f32().expect("F32"),
        quant_tolerance(DType::Q4_K),
    );
    assert_close(
        &actual[1],
        q6_expected.as_f32().expect("F32"),
        quant_tolerance(DType::Q6_K),
    );
    assert_close(&actual[2], swiglu_expected.as_f32().expect("F32"), 1e-4);
    assert_close(
        &actual[3],
        add_expected.as_f32().expect("F32"),
        quant_tolerance(DType::Q4_K),
    );
}

#[test]
fn plano_swiglu_fundido_bate_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let (rows, cols, batch) = (4, 64, 3);
    let gate_weight = t32(&[rows, cols], &values(0x28, rows * cols));
    let up_weight = t32(&[rows, cols], &values(0x39, rows * cols));
    let input = t32(&[batch, cols], &values(0x4A, batch * cols));

    let mut gate = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("gate cpu");
    reference
        .mat_mul(&gate_weight, &input, &mut gate)
        .expect("cpu gate");
    let mut up = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("up cpu");
    reference
        .mat_mul(&up_weight, &input, &mut up)
        .expect("cpu up");
    let mut expected = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída cpu");
    reference
        .swiglu(&gate, &up, &mut expected)
        .expect("cpu swiglu");

    let before = vulkan.metrics().dispatches;
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = plan
        .alloc(Shape::new(vec![batch, cols]), DType::F32)
        .expect("alloc input");
    plan.upload(input_id, &input).expect("upload");
    let out_id = plan
        .alloc(Shape::new(vec![batch, rows]), DType::F32)
        .expect("alloc saída");
    plan.mat_mul_swiglu(&gate_weight, &up_weight, input_id, out_id)
        .expect("swiglu fundido");
    plan.request_readback(out_id).expect("readback");
    plan.commit().expect("commit");
    let actual = read_all(&mut *plan, &[out_id], &[&[batch, rows]]);
    drop(plan);
    assert_eq!(vulkan.metrics().dispatches - before, 1);
    assert_close(&actual[0], expected.as_f32().expect("F32"), 1e-4);
}

#[test]
fn plano_mat_add_epilogo_bate_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let (rows, cols) = (3, 64);
    let weight = t32(&[rows, cols], &values(0x5B, rows * cols));
    let input = t32(&[cols], &values(0x6C, cols));
    let residual = t32(&[rows], &values(0x7D, rows));
    let mut expected = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída cpu");
    reference
        .mat_vec(&weight, &input, &mut expected)
        .expect("cpu");
    reference
        .add(&expected.clone(), &residual, &mut expected)
        .expect("cpu add");

    let before = vulkan.metrics().dispatches;
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = plan
        .alloc(Shape::new(vec![cols]), DType::F32)
        .expect("alloc input");
    plan.upload(input_id, &input).expect("upload");
    let residual_id = plan
        .alloc(Shape::new(vec![rows]), DType::F32)
        .expect("alloc residual");
    plan.upload(residual_id, &residual)
        .expect("upload residual");
    let out_id = plan
        .alloc(Shape::new(vec![rows]), DType::F32)
        .expect("alloc saída");
    plan.mat_vec_add(&weight, input_id, residual_id, out_id)
        .expect("mat_vec_add");
    plan.request_readback(out_id).expect("readback");
    plan.commit().expect("commit");
    let actual = read_all(&mut *plan, &[out_id], &[&[rows]]);
    drop(plan);
    assert_eq!(vulkan.metrics().dispatches - before, 1);
    assert_close(&actual[0], expected.as_f32().expect("F32"), 1e-4);
}

#[test]
fn plano_rope_par_bate_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let make_params = |n_heads| RopeParams {
        position: 3,
        n_heads,
        head_dim: 8,
        rope_dim: 8,
        freq_base: 10_000.0,
        rope_type: RopeType::Normal,
    };
    let mut a_cpu = t32(&[2, 8], &values(0x8E, 16));
    let mut b_cpu = t32(&[1, 8], &values(0x9F, 8));
    reference
        .rope(&mut a_cpu, make_params(2))
        .expect("cpu rope a");
    reference
        .rope(&mut b_cpu, make_params(1))
        .expect("cpu rope b");

    let before = vulkan.metrics().dispatches;
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let a_id = plan
        .alloc(Shape::new(vec![2, 8]), DType::F32)
        .expect("alloc a");
    plan.upload(a_id, &t32(&[2, 8], &values(0x8E, 16)))
        .expect("upload a");
    let b_id = plan
        .alloc(Shape::new(vec![1, 8]), DType::F32)
        .expect("alloc b");
    plan.upload(b_id, &t32(&[1, 8], &values(0x9F, 8)))
        .expect("upload b");
    plan.rope_pair(a_id, make_params(2), b_id, make_params(1))
        .expect("rope_pair");
    for id in [a_id, b_id] {
        plan.request_readback(id).expect("readback");
    }
    plan.commit().expect("commit");
    let actual = read_all(&mut *plan, &[a_id, b_id], &[&[2, 8], &[1, 8]]);
    drop(plan);
    assert_eq!(vulkan.metrics().dispatches - before, 1);
    assert_close(&actual[0], a_cpu.as_f32().expect("F32"), 1e-5);
    assert_close(&actual[1], b_cpu.as_f32().expect("F32"), 1e-5);
}

#[test]
fn plano_grupo_rejeita_formas_invalidas() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let (weight_q, _) = quant_matrix(DType::Q4_K, 2, 256, 0xAB);
    let gate = t32(&[2, 64], &values(0xBC, 128));
    let up_bad = t32(&[3, 64], &values(0xCD, 192));
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = plan
        .alloc(Shape::new(vec![128]), DType::F32)
        .expect("alloc input");
    let out_id = plan
        .alloc(Shape::new(vec![2]), DType::F32)
        .expect("alloc saída");
    assert!(
        plan.mat_vec_group(input_id, &mut [(&weight_q, out_id)])
            .is_err(),
        "colunas do peso divergem da entrada"
    );
    assert!(
        plan.mat_vec_swiglu(&gate, &up_bad, input_id, out_id)
            .is_err(),
        "gate e up com linhas diferentes"
    );
    let residual_id = plan
        .alloc(Shape::new(vec![5]), DType::F32)
        .expect("alloc residual");
    assert!(
        plan.mat_vec_add(&gate, input_id, residual_id, out_id)
            .is_err(),
        "residual com forma diferente da saída"
    );
    assert!(
        plan.mat_vec_group(input_id, &mut []).is_err(),
        "grupo vazio é inválido"
    );
}

#[test]
fn plano_grupo_q4k_grande_um_token_cai_para_kernels_dedicados() {
    // Acima do limite de elementos, um token só com Q4_K usa os kernels
    // dedicados (um despacho por produto) em vez do shader fundido.
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let (rows, cols) = (2048, 512);
    let (q4_a, dense_a) = quant_matrix(DType::Q4_K, rows, cols, 0x11);
    let (q4_b, dense_b) = quant_matrix(DType::Q4_K, rows, cols, 0x22);
    let input = t32(&[cols], &values(0x33, cols));
    let mut expected = Vec::new();
    for weight in [&dense_a, &dense_b] {
        let mut out = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída cpu");
        reference.mat_vec(weight, &input, &mut out).expect("cpu");
        expected.push(out.as_f32().expect("F32").to_vec());
    }

    let before = vulkan.metrics().dispatches;
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = plan
        .alloc(Shape::new(vec![cols]), DType::F32)
        .expect("alloc input");
    plan.upload(input_id, &input).expect("upload");
    let out_a = plan
        .alloc(Shape::new(vec![rows]), DType::F32)
        .expect("alloc a");
    let out_b = plan
        .alloc(Shape::new(vec![rows]), DType::F32)
        .expect("alloc b");
    plan.mat_vec_group(input_id, &mut [(&q4_a, out_a), (&q4_b, out_b)])
        .expect("grupo");
    for id in [out_a, out_b] {
        plan.request_readback(id).expect("readback");
    }
    plan.commit().expect("commit");
    let actual = read_all(&mut *plan, &[out_a, out_b], &[&[rows], &[rows]]);
    drop(plan);
    assert_eq!(
        vulkan.metrics().dispatches - before,
        2,
        "um despacho dedicado por produto"
    );
    assert_close(&actual[0], &expected[0], quant_tolerance(DType::Q4_K));
    assert_close(&actual[1], &expected[1], quant_tolerance(DType::Q4_K));
}
