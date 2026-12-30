//! Testes do cache persistente de pesos do backend Vulkan.
//!
//! Verificam reutilização de buffers entre chamadas, invalidação quando o
//! tensor é mutado, preservação do cache ao zerar métricas e remoção LRU por
//! orçamento. Os testes são ignorados quando não há adaptador Wgpu disponível.

mod common;

use common::{assert_close, cpu, quant_matrix, t32};
use lobster_core_backend::Backend;
use lobster_core_tensor::Shape;
use lobster_core_vulkan::{VulkanBackend, VulkanError};

/// Cria o backend com orçamento de cache, ou retorna `None` sem adaptador.
fn backend_with_budget(budget: u64) -> Option<VulkanBackend> {
    match VulkanBackend::new_with_weight_budget(budget) {
        Ok(backend) => Some(backend),
        Err(VulkanError::Unavailable(reason)) => {
            eprintln!("teste ignorado: Vulkan indisponível ({reason})");
            None
        }
        Err(err) => panic!("falha ao inicializar o backend Vulkan: {err}"),
    }
}

#[test]
fn peso_denso_e_reutilizado_em_chamadas_seguintes() {
    let Some(wgpu) = backend_with_budget(1 << 20) else {
        return;
    };
    let weight = t32(&[2, 4], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let input = t32(&[4], &[1.0, 0.5, -1.0, 2.0]);
    let mut out1 = lobster_core_tensor::Tensor::zeros_f32(Shape::new(vec![2])).expect("saída");
    let mut out2 = lobster_core_tensor::Tensor::zeros_f32(Shape::new(vec![2])).expect("saída");

    wgpu.mat_vec(&weight, &input, &mut out1).expect("primeiro");
    let first = wgpu.metrics();
    assert_eq!(first.weight_cache_misses, 1);
    assert_eq!(first.weight_cache_hits, 0);
    // Peso 2x4 F32 (32 B) + entrada 4 F32 (16 B).
    assert_eq!(first.upload_bytes, 48);
    assert!(first.weight_cache_bytes >= 32);

    wgpu.reset_metrics();
    wgpu.mat_vec(&weight, &input, &mut out2).expect("segundo");
    let second = wgpu.metrics();
    assert_eq!(second.weight_cache_misses, 0);
    assert_eq!(second.weight_cache_hits, 1);
    // Apenas a entrada é reenviada; o peso vem do cache.
    assert_eq!(second.upload_bytes, 16);
    assert_eq!(second.weight_cache_bytes, first.weight_cache_bytes);
    assert_eq!(out1.to_f32(), out2.to_f32());
}

#[test]
fn mutacao_do_tensor_invalida_entrada_do_cache() {
    let Some(wgpu) = backend_with_budget(1 << 20) else {
        return;
    };
    let mut weight = t32(&[2, 4], &[1.0; 8]);
    let input = t32(&[4], &[1.0, 1.0, 1.0, 1.0]);
    let mut out = lobster_core_tensor::Tensor::zeros_f32(Shape::new(vec![2])).expect("saída");

    wgpu.mat_vec(&weight, &input, &mut out).expect("primeiro");
    assert_close(&out.to_f32(), &[4.0, 4.0], 1e-5);
    assert_eq!(wgpu.metrics().weight_cache_misses, 1);

    weight.as_f32_mut().expect("F32")[0] = 10.0;
    wgpu.mat_vec(&weight, &input, &mut out)
        .expect("após mutação");
    assert_close(&out.to_f32(), &[13.0, 4.0], 1e-5);
    let metrics = wgpu.metrics();
    assert_eq!(metrics.weight_cache_misses, 2, "mutação força novo envio");
    assert_eq!(metrics.weight_cache_hits, 0);
}

#[test]
fn peso_quantizado_e_reutilizado_e_bate_com_cpu() {
    let Some(wgpu) = backend_with_budget(1 << 20) else {
        return;
    };
    let (weight, dense) = quant_matrix(lobster_core_tensor::DType::Q8_0, 8, 256, 0xabc);
    let input_values = common::values(0xdef, 256);
    let input = t32(&[256], &input_values);
    // Em Q8_0 o kernel quantiza a ativação como o CPU; a referência densa usa
    // a ativação quantizada e reconstruída.
    let reference = t32(
        &[256],
        &common::reference_input(lobster_core_tensor::DType::Q8_0, &input_values),
    );
    let mut out_gpu = lobster_core_tensor::Tensor::zeros_f32(Shape::new(vec![8])).expect("saída");
    let mut out_cpu = lobster_core_tensor::Tensor::zeros_f32(Shape::new(vec![8])).expect("saída");
    let cpu = cpu();

    wgpu.mat_vec(&weight, &input, &mut out_gpu)
        .expect("primeiro");
    wgpu.mat_vec(&weight, &input, &mut out_gpu)
        .expect("segundo");
    let metrics = wgpu.metrics();
    assert_eq!(metrics.weight_cache_misses, 1);
    assert_eq!(metrics.weight_cache_hits, 1);

    cpu.mat_vec(&dense, &reference, &mut out_cpu).expect("cpu");
    assert_close(&out_gpu.to_f32(), &out_cpu.to_f32(), 1e-4);
}

#[test]
fn orcamento_remove_pesos_em_ordem_lru() {
    let Some(wgpu) = backend_with_budget(32) else {
        return;
    };
    let weight_a = t32(&[2, 4], &[1.0; 8]);
    let weight_b = t32(&[2, 4], &[2.0; 8]);
    let input = t32(&[4], &[1.0; 4]);
    let mut out = lobster_core_tensor::Tensor::zeros_f32(Shape::new(vec![2])).expect("saída");

    wgpu.mat_vec(&weight_a, &input, &mut out).expect("A");
    assert_eq!(wgpu.metrics().weight_cache_misses, 1);
    assert_eq!(wgpu.metrics().weight_cache_evictions, 0);

    // B ocupa o mesmo tamanho de A; com orçamento de um peso, A é removido.
    wgpu.mat_vec(&weight_b, &input, &mut out).expect("B");
    assert_close(&out.to_f32(), &[8.0, 8.0], 1e-5);
    let metrics = wgpu.metrics();
    assert_eq!(metrics.weight_cache_misses, 2);
    assert_eq!(metrics.weight_cache_evictions, 1);
    assert!(metrics.weight_cache_bytes <= 32);

    // A precisa ser reenviado, removendo B.
    wgpu.mat_vec(&weight_a, &input, &mut out)
        .expect("A de novo");
    assert_close(&out.to_f32(), &[4.0, 4.0], 1e-5);
    let metrics = wgpu.metrics();
    assert_eq!(metrics.weight_cache_misses, 3);
    assert_eq!(metrics.weight_cache_hits, 0);
    assert_eq!(metrics.weight_cache_evictions, 2);
}
