//! Testes do produto Q8_0 inteiro e do quantizador escalar de referência.

use super::*;

#[test]
fn inteiro_concorda_com_dequantizacao_inclusive_menos_128() {
    if !crate::simd_avx2::available() {
        return;
    }
    let mut row = Vec::new();
    for scale in [0x3c00u16, 0xb800, 0x0000] {
        row.extend_from_slice(&scale.to_le_bytes());
        row.extend((0..32).map(|i| (i as i8).wrapping_mul(37) as u8));
    }
    row[2] = (-128i8) as u8;
    let input: Vec<f32> = (0..96)
        .map(|i| ((i * 17 % 41) as f32 - 20.0) / 9.0)
        .collect();
    let blocks = quantize(&input).expect("blocos");
    let mut reference = 0.0f64;
    let mut magnitude = 0.0f64;
    for (w, x) in row.chunks_exact(34).zip(&blocks) {
        let d = F16::from_bits(u16::from_le_bytes([w[0], w[1]])).to_f32();
        for (&a, &b) in w[2..].iter().zip(&x.qs) {
            let value = f64::from(d) * f64::from(x.d) * f64::from(a as i8) * f64::from(b);
            reference += value;
            magnitude += value.abs();
        }
    }
    // SAFETY: AVX2/FMA foram detectados e a linha tem três blocos completos.
    let actual = unsafe { dot(&row, &blocks) };
    assert!((f64::from(actual) - reference).abs() < 1e-6 * magnitude + 1e-6);
}

#[test]
fn repack_respeita_orcamento_de_memoria() {
    if !crate::simd_avx2::f16c_available() {
        return;
    }
    use lobster_core_tensor::{DType, Shape, Tensor};
    let make = |seed: u8| {
        let mut bytes = vec![0u8; 16 * 64 / 32 * 34];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(37).wrapping_add(seed);
        }
        Tensor::from_quantized(DType::Q8_0, Shape::new(vec![16, 64]), bytes).expect("tensor")
    };
    let first = make(1);
    let second = make(2);
    // 16 × 64 Q8_0 = 1088 bytes repackados por peso.
    let cache = Cache::with_budget(true, true, 1500);
    assert_eq!(cache.eligible_bytes(&first), Some(1088));
    assert!(!cache.repack_fits(2176));
    let packed = cache.packed(&first, None).expect("primeiro peso");
    // O mesmo tensor vem do cache, sem nova cobrança de orçamento.
    let again = cache.packed(&first, None).expect("cache");
    assert!(Arc::ptr_eq(&packed, &again));
    // O segundo peso excede o orçamento e cai no caminho por linha.
    assert!(cache.packed(&second, None).is_none());

    // Orçamento zero desliga o repack mesmo com a flag habilitada.
    let none = Cache::with_budget(true, true, 0);
    assert!(!none.repack_fits(1088));
    assert!(none.packed(&first, None).is_none());

    // Após a carga negar o repack, nem um peso que caberia é repackado.
    let denied = Cache::with_budget(true, true, 4096);
    denied.deny_repack();
    assert!(denied.packed(&first, None).is_none());

    // Formas inelegíveis (linhas não múltiplas de 8) não entram no orçamento.
    let odd = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![7, 64]),
        vec![0u8; 7 * 64 / 32 * 34],
    )
    .expect("tensor");
    assert!(cache.eligible_bytes(&odd).is_none());
}
