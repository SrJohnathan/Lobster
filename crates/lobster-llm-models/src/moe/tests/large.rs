//! Testes de saída da camada MoE contra a referência escalar (inclui 256/8).

use lobster_core_cpu::CpuBackend;
use lobster_core_quant::q8_0;
use lobster_core_tensor::{Shape, Tensor};

use super::common::{
    ReferenceData, assert_close, matvec, pseudo_values, q8_matrix, reference_forward,
    route_reference, silu, stack_from,
};
use crate::moe::{MoeLayer, MoeScratch, SharedExpert};

#[test]
fn moe_pequeno_com_compartilhado_bate_com_referencia() {
    let (n_embd, n_ff, n_expert, k) = (64usize, 32usize, 4usize, 2usize);
    let router_values = pseudo_values(11, n_expert * n_embd, 0.1);
    let router = Tensor::from_f32(Shape::new(vec![n_expert, n_embd]), router_values.clone())
        .expect("roteador F32");
    let mut gate_bytes = Vec::new();
    let mut up_bytes = Vec::new();
    let mut down_bytes = Vec::new();
    let mut gate_deq = Vec::new();
    let mut up_deq = Vec::new();
    let mut down_deq = Vec::new();
    for expert in 0..n_expert {
        let (gb, gd) = q8_matrix(100 + expert as u64, n_ff, n_embd, 0.08);
        let (ub, ud) = q8_matrix(200 + expert as u64, n_ff, n_embd, 0.08);
        let (db, dd) = q8_matrix(300 + expert as u64, n_embd, n_ff, 0.08);
        gate_bytes.push(gb);
        up_bytes.push(ub);
        down_bytes.push(db);
        gate_deq.push(gd);
        up_deq.push(ud);
        down_deq.push(dd);
    }
    let shared_gate_inp = pseudo_values(401, n_embd, 0.1);
    let shared_gate_values = pseudo_values(402, n_ff * n_embd, 0.08);
    let shared_up_values = pseudo_values(403, n_ff * n_embd, 0.08);
    let shared_down_values = pseudo_values(404, n_embd * n_ff, 0.08);
    let shared = SharedExpert {
        gate_inp: shared_gate_inp.clone(),
        gate: Tensor::from_f32(Shape::new(vec![n_ff, n_embd]), shared_gate_values.clone())
            .expect("gate compartilhado"),
        up: Tensor::from_f32(Shape::new(vec![n_ff, n_embd]), shared_up_values.clone())
            .expect("up compartilhado"),
        down: Tensor::from_f32(Shape::new(vec![n_embd, n_ff]), shared_down_values.clone())
            .expect("down compartilhado"),
    };
    let layer = MoeLayer::new(
        router,
        stack_from(&gate_bytes, n_ff, n_embd),
        stack_from(&up_bytes, n_ff, n_embd),
        stack_from(&down_bytes, n_embd, n_ff),
        k,
        1.0,
        Some(shared),
    )
    .expect("camada MoE válida");
    let input = pseudo_values(500, n_embd, 0.2);
    let mut output = vec![0.0f32; n_embd];
    let backend = CpuBackend::default();
    let mut scratch = MoeScratch::new(&layer).expect("workspace MoE");
    layer
        .forward(&backend, &input, &mut output, &mut scratch)
        .expect("forward MoE");
    let data = ReferenceData {
        router: &router_values,
        gate: gate_deq.iter().map(Vec::as_slice).collect(),
        up: up_deq.iter().map(Vec::as_slice).collect(),
        down: down_deq.iter().map(Vec::as_slice).collect(),
        shared: Some((
            &shared_gate_inp,
            &shared_gate_values,
            &shared_up_values,
            &shared_down_values,
        )),
    };
    let expected = reference_forward(&data, n_embd, n_ff, k, 1.0, &input);
    assert_close(&output, &expected, 0.03, "MoE pequeno");
}

#[test]
fn empate_escolhe_menores_indices_e_nao_le_outros() {
    let (n_embd, n_ff, n_expert, k) = (64usize, 32usize, 4usize, 2usize);
    let router = vec![0.0f32; n_expert * n_embd];
    let router_tensor =
        Tensor::from_f32(Shape::new(vec![n_expert, n_embd]), router.clone()).expect("roteador");
    let expert_len = n_ff * n_embd / q8_0::BLOCK_VALUES * q8_0::BLOCK_BYTES;
    let down_len = n_embd * n_ff / q8_0::BLOCK_VALUES * q8_0::BLOCK_BYTES;
    let mut gate_bytes = Vec::new();
    let mut up_bytes = Vec::new();
    let mut down_bytes = Vec::new();
    let mut gate_deq = Vec::new();
    let mut up_deq = Vec::new();
    let mut down_deq = Vec::new();
    for expert in 0..n_expert {
        if expert < k {
            let (gb, gd) = q8_matrix(600 + expert as u64, n_ff, n_embd, 0.08);
            let (ub, ud) = q8_matrix(700 + expert as u64, n_ff, n_embd, 0.08);
            let (db, dd) = q8_matrix(800 + expert as u64, n_embd, n_ff, 0.08);
            gate_bytes.push(gb);
            up_bytes.push(ub);
            down_bytes.push(db);
            gate_deq.push(gd);
            up_deq.push(ud);
            down_deq.push(dd);
        } else {
            // Escala F16 NaN (0xFFFF): ler este especialista contamina a saída.
            gate_bytes.push(vec![0xFF; expert_len]);
            up_bytes.push(vec![0xFF; expert_len]);
            down_bytes.push(vec![0xFF; down_len]);
            gate_deq.push(vec![0.0; n_ff * n_embd]);
            up_deq.push(vec![0.0; n_ff * n_embd]);
            down_deq.push(vec![0.0; n_embd * n_ff]);
        }
    }
    let layer = MoeLayer::new(
        router_tensor,
        stack_from(&gate_bytes, n_ff, n_embd),
        stack_from(&up_bytes, n_ff, n_embd),
        stack_from(&down_bytes, n_embd, n_ff),
        k,
        1.0,
        None,
    )
    .expect("camada MoE");
    let input = pseudo_values(900, n_embd, 0.2);
    let mut output = vec![0.0f32; n_embd];
    let backend = CpuBackend::default();
    let mut scratch = MoeScratch::new(&layer).expect("workspace");
    layer
        .forward(&backend, &input, &mut output, &mut scratch)
        .expect("forward MoE");
    assert!(
        output.iter().all(|value| value.is_finite()),
        "saída contaminada"
    );
    let data = ReferenceData {
        router: &router,
        gate: gate_deq.iter().map(Vec::as_slice).collect(),
        up: up_deq.iter().map(Vec::as_slice).collect(),
        down: down_deq.iter().map(Vec::as_slice).collect(),
        shared: None,
    };
    let expected = reference_forward(&data, n_embd, n_ff, k, 1.0, &input);
    assert_close(&output, &expected, 0.03, "empate");
}

#[test]
fn moe_256_8_le_somente_os_8_escolhidos() {
    let (n_embd, n_ff, n_expert, k) = (64usize, 32usize, 256usize, 8usize);
    let router_values = pseudo_values(1001, n_expert * n_embd, 0.1);
    let router = Tensor::from_f32(Shape::new(vec![n_expert, n_embd]), router_values.clone())
        .expect("roteador F32");
    let input = pseudo_values(1002, n_embd, 0.2);
    let selected = route_reference(&router_values, n_expert, n_embd, &input, k, 1.0);
    let selected_ids: Vec<usize> = selected.iter().map(|&(id, _)| id).collect();
    let is_selected = |expert: usize| selected_ids.contains(&expert);
    let mut gate_bytes = Vec::new();
    let mut up_bytes = Vec::new();
    let mut down_bytes = Vec::new();
    let mut gate_deq = Vec::new();
    let mut up_deq = Vec::new();
    let mut down_deq = Vec::new();
    for expert in 0..n_expert {
        let (gb, gd) = q8_matrix(2000 + expert as u64, n_ff, n_embd, 0.08);
        let (ub, ud) = q8_matrix(3000 + expert as u64, n_ff, n_embd, 0.08);
        let (db, dd) = q8_matrix(4000 + expert as u64, n_embd, n_ff, 0.08);
        if is_selected(expert) {
            gate_bytes.push(gb);
            up_bytes.push(ub);
            down_bytes.push(db);
            gate_deq.push(gd);
            up_deq.push(ud);
            down_deq.push(dd);
        } else {
            // 0xFF em todo o bloco Q8_0 produz escala NaN; a saída deve
            // continuar finita se o especialista não for lido.
            gate_bytes.push(vec![0xFF; gb.len()]);
            up_bytes.push(vec![0xFF; ub.len()]);
            down_bytes.push(vec![0xFF; db.len()]);
            gate_deq.push(Vec::new());
            up_deq.push(Vec::new());
            down_deq.push(Vec::new());
        }
    }
    let layer = MoeLayer::new(
        router,
        stack_from(&gate_bytes, n_ff, n_embd),
        stack_from(&up_bytes, n_ff, n_embd),
        stack_from(&down_bytes, n_embd, n_ff),
        k,
        1.0,
        None,
    )
    .expect("camada MoE 256/8");
    let backend = CpuBackend::default();
    let mut scratch = MoeScratch::new(&layer).expect("workspace");
    let mut output = vec![0.0f32; n_embd];
    layer
        .forward(&backend, &input, &mut output, &mut scratch)
        .expect("forward 256/8");
    assert!(output.iter().all(|value| value.is_finite()));
    let mut expected = vec![0.0f32; n_embd];
    for &(expert, weight) in &selected {
        let gate = matvec(&gate_deq[expert], n_ff, n_embd, &input);
        let up = matvec(&up_deq[expert], n_ff, n_embd, &input);
        let act: Vec<f32> = gate
            .iter()
            .map(|&g| silu(g))
            .zip(&up)
            .map(|(g, u)| g * u)
            .collect();
        let down = matvec(&down_deq[expert], n_embd, n_ff, &act);
        for (slot, value) in expected.iter_mut().zip(down) {
            *slot += weight * value;
        }
    }
    assert_close(&output, &expected, 0.03, "MoE 256/8");
}
