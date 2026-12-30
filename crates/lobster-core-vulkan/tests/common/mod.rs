//! Utilidades compartilhadas pelos testes de integração do backend Vulkan.
//!
//! Os testes comparam o backend Vulkan com o backend CPU (referência). Quando
//! não há loader Vulkan ou dispositivo com fila de computação e memória
//! host-visível, [`backend_or_skip`] retorna `None` e o teste é encerrado sem
//! falhar; outras falhas de inicialização (dispositivo ou shader) propagam como
//! pânico para não esconder defeitos reais.

#![allow(dead_code)]

use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{q4_0, q4_k, q5_k, q6_k, q8_0};
use lobster_core_tensor::{DType, F16, Shape, Tensor};
use lobster_core_vulkan::{VulkanBackend, VulkanError};

/// Formatos quantizados exercitados nos testes numéricos.
pub const FORMATS: [DType; 5] = [
    DType::Q8_0,
    DType::Q4_0,
    DType::Q4_K,
    DType::Q5_K,
    DType::Q6_K,
];

/// Cria o backend Vulkan ou retorna `None` quando o ambiente não tem Vulkan.
pub fn backend_or_skip() -> Option<VulkanBackend> {
    match VulkanBackend::new() {
        Ok(backend) => Some(backend),
        Err(VulkanError::Unavailable(reason)) => {
            eprintln!("teste ignorado: Vulkan indisponível ({reason})");
            None
        }
        Err(err) => panic!("falha ao inicializar o backend Vulkan: {err}"),
    }
}

/// Backend CPU de referência.
pub fn cpu() -> CpuBackend {
    CpuBackend::default()
}

/// Tensor F32 com as dimensões e dados fornecidos.
pub fn t32(dims: &[usize], data: &[f32]) -> Tensor {
    Tensor::from_f32(Shape::new(dims), data.to_vec()).expect("tensor F32 válido")
}

/// Tensor F16 com os valores F32 convertidos.
pub fn t16(dims: &[usize], data: &[f32]) -> Tensor {
    let values: Vec<F16> = data.iter().map(|&value| F16::from_f32(value)).collect();
    Tensor::from_f16(Shape::new(dims), values).expect("tensor F16 válido")
}

/// Valores pseudoaleatórios determinísticos no intervalo [-1, 1).
pub fn values(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            unit * 2.0 - 1.0
        })
        .collect()
}

/// Quantiza uma sequência de valores no formato pedido.
pub fn quantize(dtype: DType, values: &[f32]) -> Vec<u8> {
    let mut data = vec![0u8; values.len() / dtype.block_values() * dtype.block_bytes()];
    let result = match dtype {
        DType::Q8_0 => q8_0::quantize_row(values, &mut data),
        DType::Q4_0 => q4_0::quantize_row(values, &mut data),
        DType::Q4_K => q4_k::quantize_row(values, &mut data),
        DType::Q5_K => q5_k::quantize_row(values, &mut data),
        DType::Q6_K => q6_k::quantize_row(values, &mut data),
        other => panic!("formato não quantizado: {}", other.as_str()),
    };
    result.expect("quantizar");
    data
}

/// Cria o par (quantizado, denso decodificado) com a mesma matriz.
pub fn quant_matrix(dtype: DType, rows: usize, cols: usize, seed: u64) -> (Tensor, Tensor) {
    let raw = values(seed, rows * cols);
    let shape = Shape::new(vec![rows, cols]);
    let quantized =
        Tensor::from_quantized(dtype, shape.clone(), quantize(dtype, &raw)).expect("quantizado");
    let dense = Tensor::from_f32(shape, quantized.to_f32()).expect("denso");
    (quantized, dense)
}

/// Compara vetores com tolerância relativa e absoluta conjuntas.
pub fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "tamanhos diferentes");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let limit = tolerance * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= limit,
            "índice {index}: obtido {a}, esperado {e} (tolerância {limit})"
        );
    }
}

/// Tolerância relativa para produtos com pesos quantizados.
///
/// O backend Vulkan decodifica os blocos em F32 diretamente; o backend CPU
/// pode usar ativações Q8_K em Q4_K/Q6_K no x86_64 com AVX2, introduzindo erro
/// de quantização de ~1%. A tolerância cobre esse caminho.
pub fn quant_tolerance(dtype: DType) -> f32 {
    if matches!(dtype, DType::Q4_K | DType::Q5_K | DType::Q6_K) {
        0.02
    } else {
        1e-4
    }
}

/// Ativação de referência para o produto quantizado.
///
/// Em Q8_0 o kernel Vulkan espelha o caminho inteiro do CPU: a ativação é
/// quantizada em blocos Q8_0 antes do produto. A referência densa precisa
/// usar a ativação quantizada e reconstruída; os demais formatos consomem a
/// ativação F32 original.
pub fn reference_input(dtype: DType, values: &[f32]) -> Vec<f32> {
    if dtype != DType::Q8_0 {
        return values.to_vec();
    }
    let mut encoded = vec![0u8; values.len() / 32 * 34];
    let mut decoded = vec![0.0f32; values.len()];
    q8_0::quantize_row(values, &mut encoded).expect("entrada em blocos completos");
    q8_0::dequantize_row(&encoded, &mut decoded).expect("blocos Q8_0");
    decoded
}

/// Garante que o backend registrou ao menos `dispatches` despachos e tempo.
pub fn assert_metrics_after(backend: &VulkanBackend, dispatches: u64) {
    let metrics = backend.metrics();
    assert!(
        metrics.dispatches >= dispatches,
        "esperava ao menos {dispatches} despachos, obtido {}",
        metrics.dispatches
    );
    assert!(metrics.total_ns > 0, "tempo total não foi contabilizado");
}
