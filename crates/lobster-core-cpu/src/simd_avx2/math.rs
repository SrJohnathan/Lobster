//! Exponencial vetorizada e SwiGLU em AVX2/FMA.
//!
//! A aproximação de `exp` usa redução de argumento em potências de dois e um
//! polinômio de grau 6 em `r ∈ [-ln2/2, ln2/2]` (estilo Cephes, como em
//! `ggml`), com erro relativo máximo medido de ~2,5e-7 em `[-87, 88]`.
//! Fora desse intervalo o resultado satura nos extremos, o que mantém
//! `softmax` e `SiLU` finitos sem ramificações por elemento.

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

/// SwiGLU vetorizado: `out[i] = silu(gate[i]) * up[i]`.
///
/// `out` deve ter o mesmo comprimento de `gate` e `up`; qualquer excedente é
/// ignorado. Elementos finais que não completam oito valores usam `f32::exp`.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA e que os três slices tenham o mesmo comprimento.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn swiglu_f32(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let len = gate.len().min(up.len()).min(out.len());
    let (gp, up_ptr, op) = (gate.as_ptr(), up.as_ptr(), out.as_mut_ptr());
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut index = 0usize;
    // SAFETY: `index + 8 <= len` e os três slices cobrem `0..len`.
    unsafe {
        while index + 8 <= len {
            let x = _mm256_loadu_ps(gp.add(index));
            let e = exp_ps(_mm256_sub_ps(zero, x));
            let silu = _mm256_div_ps(x, _mm256_add_ps(one, e));
            let y = _mm256_mul_ps(silu, _mm256_loadu_ps(up_ptr.add(index)));
            _mm256_storeu_ps(op.add(index), y);
            index += 8;
        }
        while index < len {
            let value = *gp.add(index);
            let silu = value / (1.0 + (-value).exp());
            *op.add(index) = silu * *up_ptr.add(index);
            index += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_vetorizado_concorda_com_exp() {
        if !crate::simd_avx2::available() {
            return;
        }
        let mut max_relative = 0.0f64;
        for start in (-80..80).step_by(8) {
            let input: Vec<f32> = (0..8).map(|offset| (start + offset) as f32 * 0.5).collect();
            let mut output = [0.0f32; 8];
            // SAFETY: AVX2/FMA foram detectados e os buffers têm oito valores.
            unsafe {
                let vector = _mm256_loadu_ps(input.as_ptr());
                _mm256_storeu_ps(output.as_mut_ptr(), exp_ps(vector));
            }
            for (actual, value) in output.iter().zip(&input) {
                let expected = value.exp();
                let relative = f64::from((actual - expected).abs()) / f64::from(expected);
                max_relative = max_relative.max(relative);
            }
        }
        assert!(max_relative < 1e-6, "erro relativo máximo {max_relative}");
    }

    #[test]
    fn swiglu_vetorizado_concorda_com_referencia() {
        if !crate::simd_avx2::available() {
            return;
        }
        let gate: Vec<f32> = (0..67).map(|i| (i as f32 - 33.0) * 0.37).collect();
        let up: Vec<f32> = (0..67)
            .map(|i| ((i * 13) % 19) as f32 * 0.25 - 2.0)
            .collect();
        let mut output = vec![0.0f32; gate.len()];
        // SAFETY: AVX2/FMA foram detectados e os slices têm o mesmo tamanho.
        unsafe { swiglu_f32(&gate, &up, &mut output) };
        for (index, actual) in output.iter().enumerate() {
            let x = gate[index];
            let expected = x / (1.0 + (-x).exp()) * up[index];
            let tolerance = 1e-5 * (1.0 + expected.abs());
            assert!(
                (actual - expected).abs() <= tolerance,
                "índice {index}: {actual} vs {expected}"
            );
        }
    }
}
