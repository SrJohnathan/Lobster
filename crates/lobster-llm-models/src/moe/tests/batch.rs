//! Testes do forward MoE em lote contra o caminho por token.

use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{Shape, Tensor};

use super::common::{assert_close, pseudo_values, q8_matrix, stack_from};
use crate::ModelError;
use crate::moe::{MoeBatchScratch, MoeLayer, MoeScratch, SharedExpert};

// Monta uma camada MoE pequena com especialistas Q8_0 e compartilhado opcional.
fn build_layer(with_shared: bool) -> MoeLayer {
    let (n_embd, n_ff, n_expert, k) = (64usize, 32usize, 4usize, 2usize);
    let router_values = pseudo_values(901, n_expert * n_embd, 0.1);
    let router =
        Tensor::from_f32(Shape::new(vec![n_expert, n_embd]), router_values).expect("roteador F32");
    let mut gate_bytes = Vec::new();
    let mut up_bytes = Vec::new();
    let mut down_bytes = Vec::new();
    for expert in 0..n_expert {
        let (gb, _) = q8_matrix(910 + expert as u64, n_ff, n_embd, 0.08);
        let (ub, _) = q8_matrix(920 + expert as u64, n_ff, n_embd, 0.08);
        let (db, _) = q8_matrix(930 + expert as u64, n_embd, n_ff, 0.08);
        gate_bytes.push(gb);
        up_bytes.push(ub);
        down_bytes.push(db);
    }
    let shared = with_shared.then(|| SharedExpert {
        gate_inp: pseudo_values(940, n_embd, 0.1),
        gate: Tensor::from_f32(
            Shape::new(vec![n_ff, n_embd]),
            pseudo_values(941, n_ff * n_embd, 0.08),
        )
        .expect("gate compartilhado"),
        up: Tensor::from_f32(
            Shape::new(vec![n_ff, n_embd]),
            pseudo_values(942, n_ff * n_embd, 0.08),
        )
        .expect("up compartilhado"),
        down: Tensor::from_f32(
            Shape::new(vec![n_embd, n_ff]),
            pseudo_values(943, n_embd * n_ff, 0.08),
        )
        .expect("down compartilhado"),
    });
    MoeLayer::new(
        router,
        stack_from(&gate_bytes, n_ff, n_embd),
        stack_from(&up_bytes, n_ff, n_embd),
        stack_from(&down_bytes, n_embd, n_ff),
        k,
        1.0,
        shared,
    )
    .expect("camada MoE válida")
}

// Confere o lote contra o forward por token para um conjunto de entradas.
fn assert_batch_matches(layer: &MoeLayer, batch: usize) {
    let n_embd = layer.n_embd();
    let backend = CpuBackend::default();
    let inputs: Vec<f32> = pseudo_values(950, batch * n_embd, 0.2);
    let mut expected = vec![0.0f32; batch * n_embd];
    let mut single = MoeScratch::new(layer).expect("workspace MoE");
    for token in 0..batch {
        let input = &inputs[token * n_embd..(token + 1) * n_embd];
        let output = &mut expected[token * n_embd..(token + 1) * n_embd];
        layer
            .forward(&backend, input, output, &mut single)
            .expect("forward por token");
    }
    let input_tensor =
        Tensor::from_f32(Shape::new(vec![batch, n_embd]), inputs.clone()).expect("lote F32");
    let mut output_tensor = Tensor::zeros_f32(Shape::new(vec![batch, n_embd])).expect("saída F32");
    let mut scratch = MoeBatchScratch::new(layer, batch).expect("workspace em lote");
    layer
        .forward_batch(&backend, &input_tensor, &mut output_tensor, &mut scratch)
        .expect("forward em lote");
    let actual = output_tensor.as_f32().expect("saída F32");
    assert_close(actual, &expected, 1e-4, "MoE em lote");
}

#[test]
fn lote_moe_com_compartilhado_equivale_ao_por_token() {
    let layer = build_layer(true);
    assert_batch_matches(&layer, 5);
}

#[test]
fn lote_moe_sem_compartilhado_equivale_ao_por_token() {
    let layer = build_layer(false);
    assert_batch_matches(&layer, 6);
}

#[test]
fn lote_moe_de_um_token_equivale_ao_por_token() {
    let layer = build_layer(true);
    assert_batch_matches(&layer, 1);
}

#[test]
fn lote_moe_rejeita_forma_e_workspace_incompativeis() {
    let layer = build_layer(true);
    let backend = CpuBackend::default();
    let input = Tensor::from_f32(
        Shape::new(vec![2, layer.n_embd()]),
        vec![0.1; 2 * layer.n_embd()],
    )
    .expect("entrada");
    let mut output = Tensor::zeros_f32(Shape::new(vec![2, layer.n_embd()])).expect("saída");
    let mut scratch = MoeBatchScratch::new(&layer, 2).expect("workspace");
    let wrong = Tensor::zeros_f32(Shape::new(vec![1, layer.n_embd()])).expect("forma errada");
    let mut other_scratch = MoeBatchScratch::new(&layer, 3).expect("outro lote");
    assert!(matches!(
        layer.forward_batch(&backend, &input, &mut output, &mut other_scratch),
        Err(ModelError::InvalidConfig(_))
    ));
    assert!(matches!(
        layer.forward_batch(&backend, &wrong, &mut output, &mut scratch),
        Err(ModelError::InvalidConfig(_))
    ));
    assert!(matches!(
        MoeBatchScratch::new(&layer, 0),
        Err(ModelError::InvalidConfig(_))
    ));
}
