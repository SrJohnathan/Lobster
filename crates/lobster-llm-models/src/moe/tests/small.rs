//! Testes unitários de roteamento, renormalização e validação de parâmetros.

use std::sync::Arc;

use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{DType, Shape, SharedBytes, Tensor};

use super::common::{q8_matrix, stack_from};
use crate::moe::{
    ExpertStack, MIN_WEIGHT_SUM, MoeLayer, MoeScratch, finalize_weights, select_top_k, softmax_into,
};

#[test]
fn softmax_estavel_e_topk_com_empate() {
    let mut probs = Vec::new();
    softmax_into(&[0.0; 4], &mut probs);
    for prob in &probs {
        assert!((prob - 0.25).abs() < 1e-6);
    }
    // Logits extremos não geram NaN.
    softmax_into(&[1000.0, 0.0], &mut probs);
    assert!((probs[0] - 1.0).abs() < 1e-6 && probs[1].abs() < 1e-6);

    let mut order = Vec::new();
    let mut selected = Vec::new();
    select_top_k(&[0.25; 4], 2, &mut order, &mut selected);
    assert_eq!(selected, vec![(0, 0.25), (1, 0.25)]);
    select_top_k(&[0.1, 0.5, 0.2, 0.2], 3, &mut order, &mut selected);
    let indices: Vec<usize> = selected.iter().map(|&(i, _)| i).collect();
    assert_eq!(indices, vec![1, 2, 3]);
}

#[test]
fn renormalizacao_clampa_soma_e_aplica_escala() {
    let mut selected = vec![(0, 1.0e-6f32), (1, 1.0e-6f32)];
    finalize_weights(&mut selected, 1.0);
    let expected = 1.0e-6 / MIN_WEIGHT_SUM;
    for &(_, weight) in &selected {
        assert!((weight - expected).abs() <= expected * 1e-5);
    }
    let mut scaled = vec![(0, 0.2f32), (1, 0.8f32)];
    finalize_weights(&mut scaled, 2.5);
    assert!((scaled[0].1 - 0.5).abs() < 1e-6);
    assert!((scaled[1].1 - 2.0).abs() < 1e-6);
    let mut unscaled = vec![(0, 0.2f32), (1, 0.8f32)];
    finalize_weights(&mut unscaled, 0.0);
    assert!((unscaled[0].1 - 0.2).abs() < 1e-6);
}

#[test]
fn pre_carga_linear_inclui_so_o_compartilhado() {
    let (n_embd, n_ff, n_expert) = (64usize, 32usize, 4usize);
    let (gb, _) = q8_matrix(1, n_ff, n_embd, 0.08);
    let (db, _) = q8_matrix(2, n_embd, n_ff, 0.08);
    let mut gate_bytes = Vec::new();
    let mut down_bytes = Vec::new();
    for _ in 0..n_expert {
        gate_bytes.push(gb.clone());
        down_bytes.push(db.clone());
    }
    let router = Tensor::from_f32(
        Shape::new(vec![n_expert, n_embd]),
        vec![0.0; n_expert * n_embd],
    )
    .expect("roteador");
    let shared = crate::moe::SharedExpert {
        gate_inp: vec![0.0; n_embd],
        gate: Tensor::from_f32(Shape::new(vec![n_ff, n_embd]), vec![0.0; n_ff * n_embd])
            .expect("gate compartilhado"),
        up: Tensor::from_f32(Shape::new(vec![n_ff, n_embd]), vec![0.0; n_ff * n_embd])
            .expect("up compartilhado"),
        down: Tensor::from_f32(Shape::new(vec![n_embd, n_ff]), vec![0.0; n_embd * n_ff])
            .expect("down compartilhado"),
    };
    let layer = MoeLayer::new(
        router,
        stack_from(&gate_bytes, n_ff, n_embd),
        stack_from(&gate_bytes, n_ff, n_embd),
        stack_from(&down_bytes, n_embd, n_ff),
        2,
        1.0,
        Some(shared),
    )
    .expect("camada válida");
    let mut linear = Vec::new();
    layer.push_linear_weights(&mut linear);
    let shared = layer.shared().expect("compartilhado");
    assert_eq!(linear.len(), 3);
    assert!(std::ptr::eq(linear[0], &shared.gate));
    assert!(std::ptr::eq(linear[1], &shared.up));
    assert!(std::ptr::eq(linear[2], &shared.down));
    // Os especialistas roteados não entram na pré-carga (ficam no kernel bruto).
    for expert in 0..n_expert {
        let tensor = layer.gate_experts().expert(expert).expect("especialista");
        assert!(!linear.iter().any(|weight| std::ptr::eq(*weight, tensor)));
    }
}

#[test]
fn validacoes_rejeitam_configuracao_invalida() {
    let (n_embd, n_ff, n_expert) = (64usize, 32usize, 4usize);
    let (gb, _) = q8_matrix(1, n_ff, n_embd, 0.08);
    let (db, _) = q8_matrix(2, n_embd, n_ff, 0.08);
    let mut gate_bytes = Vec::new();
    let mut down_bytes = Vec::new();
    for _ in 0..n_expert {
        gate_bytes.push(gb.clone());
        down_bytes.push(db.clone());
    }
    let router = Tensor::from_f32(
        Shape::new(vec![n_expert, n_embd]),
        vec![0.0; n_expert * n_embd],
    )
    .expect("roteador");
    // Tipo denso não é aceito em pilha de especialistas.
    let dense = vec![0u8; n_expert * n_ff * n_embd * 4];
    let source: SharedBytes = Arc::new(dense.clone());
    assert!(
        ExpertStack::from_shared(DType::F32, [n_ff, n_embd], n_expert, source, 0, dense.len())
            .is_err()
    );
    // Colunas fora do bloco e bytes divergentes.
    let source: SharedBytes = Arc::new(gb.clone());
    assert!(ExpertStack::from_shared(DType::Q8_0, [n_ff, 48], 1, source, 0, gb.len()).is_err());
    let source: SharedBytes = Arc::new(gb.clone());
    assert!(
        ExpertStack::from_shared(DType::Q8_0, [n_ff, n_embd], 1, source, 0, gb.len() - 1).is_err()
    );
    // n_expert_used zero ou acima de n_expert.
    let make = |k: usize| {
        MoeLayer::new(
            router.clone(),
            stack_from(&gate_bytes, n_ff, n_embd),
            stack_from(&gate_bytes, n_ff, n_embd),
            stack_from(&down_bytes, n_embd, n_ff),
            k,
            1.0,
            None,
        )
    };
    assert!(make(0).is_err());
    assert!(make(n_expert + 1).is_err());
    let layer = make(2).expect("camada válida");
    // Forma de down incompatível com gate/up.
    assert!(
        MoeLayer::new(
            router,
            stack_from(&gate_bytes, n_ff, n_embd),
            stack_from(&gate_bytes, n_ff, n_embd),
            stack_from(&gate_bytes, n_ff, n_embd),
            2,
            1.0,
            None,
        )
        .is_err()
    );
    let backend = CpuBackend::default();
    let mut scratch = MoeScratch::new(&layer).expect("workspace");
    let mut output = vec![0.0f32; n_embd];
    assert!(
        layer
            .forward(&backend, &vec![0.0; n_embd - 1], &mut output, &mut scratch)
            .is_err()
    );
}
