//! Produtos escalares densos AVX2 para projeções em lote.

use std::arch::x86_64::*;

use lobster_core_tensor::F16;

use crate::simd_avx2;

// O chamador verifica AVX2/FMA e comprimentos iguais.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_f32(weight: &[f32], input: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let count = weight.len() / 8 * 8;
    for i in (0..count).step_by(8) {
        // SAFETY: os dois slices têm o mesmo tamanho e i..i+8 está dentro deles.
        unsafe {
            let w = _mm256_loadu_ps(weight.as_ptr().add(i));
            let x = _mm256_loadu_ps(input.as_ptr().add(i));
            acc = _mm256_fmadd_ps(w, x, acc);
        }
    }
    // SAFETY: AVX2/FMA foram confirmados pelo despacho.
    let mut sum = unsafe { simd_avx2::hsum_float_8(acc) };
    for i in count..weight.len() {
        sum += weight[i] * input[i];
    }
    sum
}

// O chamador verifica AVX2/FMA/F16C e comprimentos iguais.
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn dot_f16(weight: &[F16], input: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let count = weight.len() / 8 * 8;
    for i in (0..count).step_by(8) {
        // SAFETY: F16 é repr(transparent) sobre u16 e há oito elementos válidos.
        unsafe {
            let bits = _mm_loadu_si128(weight.as_ptr().add(i).cast::<__m128i>());
            let w = _mm256_cvtph_ps(bits);
            let x = _mm256_loadu_ps(input.as_ptr().add(i));
            acc = _mm256_fmadd_ps(w, x, acc);
        }
    }
    // SAFETY: AVX2/FMA/F16C foram confirmados pelo despacho.
    let mut sum = unsafe { simd_avx2::hsum_float_8(acc) };
    for i in count..weight.len() {
        sum += weight[i].to_f32() * input[i];
    }
    sum
}
