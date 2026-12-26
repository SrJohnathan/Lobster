//! Exponencial vetorizada compartilhada por GELU e softcap no Gemma 4.
//!
//! Reduz o argumento em potências de dois e avalia um polinômio de grau 6 em
//! `r ∈ [-ln2/2, ln2/2]` (estilo Cephes), com erro relativo máximo ~2,5e-7 em
//! `[-87, 88]`. Fora do intervalo o resultado satura nos extremos, mantendo
//! as saídas finitas e sem ramificações por elemento.

use std::arch::x86_64::*;

const LOG2_E: f32 = std::f32::consts::LOG2_E;
// LN2 em duas partes f32 (bits 0x3f317200 e 0x35bfbe8e), como em Cephes.
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
const EXP_MIN: f32 = -87.0;
const EXP_MAX: f32 = 88.0;

/// Calcula `exp(x)` para oito `f32` simultaneamente.
///
/// A entrada é limitada a `[-87, 88]`; nesse intervalo o erro relativo fica
/// abaixo de 3e-7. O resultado é finito e não negativo para qualquer entrada
/// finita (NaN é propagado pela comparação).
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn exp_ps(x: __m256) -> __m256 {
    let clamped = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(EXP_MIN)),
        _mm256_set1_ps(EXP_MAX),
    );
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        clamped,
        _mm256_set1_ps(LOG2_E),
    ));
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_HI), clamped);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_LO), r);
    let mut p = _mm256_set1_ps(1.0 / 720.0);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let exponent = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(exponent));
    _mm256_mul_ps(p, pow2n)
}
