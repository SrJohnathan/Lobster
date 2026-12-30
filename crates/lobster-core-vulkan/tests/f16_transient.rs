//! Testes do produto matricial transitório com peso F16 cru.
//!
//! O peso F16 sobe sem conversão para F32 e é decodificado no shader; o
//! caminho não pode tocar o cache LRU de pesos do backend.

mod common;

use common::{assert_close, backend_or_skip, cpu, t16, t32, values};
use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

// Executa um caso contra o backend CPU de referência com o mesmo peso F16.
fn check_case(rows: usize, cols: usize, batch: usize, seed: u64) {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let weight = t16(&[rows, cols], &values(seed, rows * cols));
    let input = t32(&[batch, cols], &values(seed + 1, batch * cols));
    let mut expected = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída");
    reference
        .mat_mul(&weight, &input, &mut expected)
        .expect("cpu");
    let mut actual = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída");
    vulkan
        .mat_mul_transient(&weight, &input, &mut actual)
        .expect("vulkan transitório");
    assert_close(
        actual.as_f32().expect("F32"),
        expected.as_f32().expect("F32"),
        2e-3,
    );
}

// Formas pequenas, cauda do lote, uma linha/coluna e colunas ímpares.
#[test]
fn peso_f16_transitorio_bate_com_cpu() {
    check_case(5, 17, 1, 0x11);
    check_case(1, 64, 1, 0x22);
    check_case(7, 32, 5, 0x33);
    check_case(3, 8, 9, 0x44);
    check_case(4, 1, 3, 0x55);
}

// O caminho transitório não pode encher o cache nem gerar despejos.
#[test]
fn peso_transitorio_nao_usa_cache_de_pesos() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let weight = t16(&[6, 10], &values(0x66, 60));
    let input = t32(&[4, 10], &values(0x67, 40));
    let mut output = Tensor::zeros_f32(Shape::new(vec![4, 6])).expect("saída");
    vulkan
        .mat_mul_transient(&weight, &input, &mut output)
        .expect("transitório");
    let metrics = vulkan.metrics();
    assert_eq!(metrics.weight_cache_misses, 0);
    assert_eq!(metrics.weight_cache_evictions, 0);
    assert_eq!(metrics.weight_cache_bytes, 0);
    assert!(metrics.upload_bytes >= 60 * 2);
    assert!(metrics.dispatches >= 1);

    // Peso F32 transitório também funciona e continua sem cache.
    let weight32 = t32(&[6, 10], &values(0x68, 60));
    let mut expected32 = Tensor::zeros_f32(Shape::new(vec![4, 6])).expect("saída");
    cpu()
        .mat_mul(&weight32, &input, &mut expected32)
        .expect("cpu");
    let mut output32 = Tensor::zeros_f32(Shape::new(vec![4, 6])).expect("saída");
    vulkan
        .mat_mul_transient(&weight32, &input, &mut output32)
        .expect("transitório F32");
    assert_close(
        output32.as_f32().expect("F32"),
        expected32.as_f32().expect("F32"),
        1e-4,
    );
    assert_eq!(vulkan.metrics().weight_cache_bytes, 0);
}
