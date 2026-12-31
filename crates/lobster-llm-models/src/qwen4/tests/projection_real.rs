//! Compara projeções de uma camada delta real sem executar o forward completo.

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_core_vulkan::VulkanBackend;
use lobster_llm_gguf::GgufSet;

use super::super::Qwen4Model;
use super::super::blocks::AttentionWeights;
use super::super::delta_net::{BetaAlphaWeights, QkvzWeights};
use super::super::device_forward::{alloc, upload_f32};

#[test]
#[ignore = "requer shards reais (LOBSTER_QWEN4_SHARD1) e GPU Vulkan"]
fn projecoes_delta_reais_blk1_sao_bit_exatas() {
    let shard = std::env::var("LOBSTER_QWEN4_SHARD1").expect("LOBSTER_QWEN4_SHARD1");
    let set = GgufSet::open(shard).expect("abrir shards");
    let model = Qwen4Model::from_gguf(&set).expect("carregar modelo");
    let block = &model.weights.blocks[1];
    let layer = match &block.attn {
        AttentionWeights::Delta(layer) => layer,
        AttentionWeights::Qsa(_) => panic!("blk.1 deve ser delta net"),
    };
    let mut weights = Vec::new();
    match &layer.qkvz {
        QkvzWeights::Merged(weight) => weights.push((
            "qkvz",
            weight,
            layer.channels + layer.value_dim,
            layer.n_embd,
        )),
        QkvzWeights::Separate { qkv, gate } => {
            weights.push(("qkv", qkv, layer.channels, layer.n_embd));
            weights.push(("gate", gate, layer.value_dim, layer.n_embd));
        }
    }
    match &layer.beta_alpha {
        BetaAlphaWeights::Merged(weight) => {
            weights.push(("beta_alpha", weight, 2 * layer.n_v_heads, layer.n_embd))
        }
        BetaAlphaWeights::Separate { beta, alpha } => {
            weights.push(("beta", beta, layer.n_v_heads, layer.n_embd));
            weights.push(("alpha", alpha, layer.n_v_heads, layer.n_embd));
        }
    }
    weights.push(("output", &layer.output, layer.n_embd, layer.value_dim));

    let cpu = CpuBackend::with_threads(4).expect("CPU");
    let gpu = VulkanBackend::new().expect("Vulkan");
    let mut plan = gpu
        .begin_device_plan()
        .expect("plano")
        .expect("plano Vulkan");
    let mut outputs = Vec::with_capacity(weights.len());
    for (name, weight, rows, input_len) in weights {
        let input_values = (0..input_len)
            .map(|index| (index as f32 * 0.0007).sin() * 0.5)
            .collect::<Vec<_>>();
        let input =
            Tensor::from_f32(Shape::new(vec![input_len]), input_values.clone()).expect("entrada");
        let mut cpu_output = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída CPU");
        cpu.mat_vec(weight, &input, &mut cpu_output)
            .expect("mat_vec CPU");
        let input_id = alloc(&mut *plan, &[input_len]).expect("alocar entrada");
        upload_f32(&mut *plan, input_id, &[input_len], &input_values).expect("enviar entrada");
        let gpu_output = alloc(&mut *plan, &[rows]).expect("alocar saída GPU");
        plan.mat_vec(weight, input_id, gpu_output)
            .expect("mat_vec Vulkan");
        plan.request_readback(gpu_output).expect("readback");
        outputs.push((name, gpu_output, cpu_output));
    }
    plan.commit().expect("executar plano");

    for (name, id, expected) in outputs {
        let rows = expected.len();
        let mut actual = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        plan.read_output(id, &mut actual).expect("ler saída");
        for (index, (got, want)) in actual
            .as_f32()
            .expect("saída F32")
            .iter()
            .zip(expected.as_f32().expect("CPU F32"))
            .enumerate()
        {
            assert_eq!(got.to_bits(), want.to_bits(), "{name}[{index}]");
        }
    }
}
