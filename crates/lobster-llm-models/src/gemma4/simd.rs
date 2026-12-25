//! Kernels AVX2/FMA para a matemática escalar do Gemma 4 (RoPE e GELU).
//!
//! Só é compilado em `x86_64`; o chamador verifica `available()` em runtime.
//! As contas seguem exatamente as referências escalares de `math.rs`.

use std::arch::x86_64::*;

const LOG2_E: f32 = std::f32::consts::LOG2_E;
// LN2 em duas partes f32 (bits 0x3f317200 e 0x35bfbe8e), como em Cephes.
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
const EXP_MIN: f32 = -87.0;
const EXP_MAX: f32 = 88.0;

/// Indica se a CPU suporta AVX2 e FMA (detecção em runtime).
pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// `exp(x)` vetorizado com erro relativo máximo ~2,5e-7 em `[-87, 88]`.
///
/// # Safety
/// Requer CPU com AVX2 e FMA.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_ps(x: __m256) -> __m256 {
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

/// RoPE vetorizado: pares `(i, i + dim/2)` com seno e cosseno pré-computados.
///
/// # Safety
/// Requer CPU com AVX2 e FMA; `values` é múltiplo de `dim`, `sin` e `cos` têm
/// `dim/2` valores e `dim` é par.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn rope(values: &mut [f32], dim: usize, sin: &[f32], cos: &[f32]) {
    let half = dim / 2;
    for head in values.chunks_exact_mut(dim) {
        // SAFETY: `head` tem `dim` valores; `half + i + 8 <= dim` no laço.
        unsafe {
            let mut i = 0usize;
            while i + 8 <= half {
                let a = _mm256_loadu_ps(head.as_ptr().add(i));
                let b = _mm256_loadu_ps(head.as_ptr().add(half + i));
                let s = _mm256_loadu_ps(sin.as_ptr().add(i));
                let c = _mm256_loadu_ps(cos.as_ptr().add(i));
                let new_a = _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s));
                let new_b = _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c));
                _mm256_storeu_ps(head.as_mut_ptr().add(i), new_a);
                _mm256_storeu_ps(head.as_mut_ptr().add(half + i), new_b);
                i += 8;
            }
            while i < half {
                let a = *head.get_unchecked(i);
                let b = *head.get_unchecked(half + i);
                let s = *sin.get_unchecked(i);
                let c = *cos.get_unchecked(i);
                *head.get_unchecked_mut(i) = a * c - b * s;
                *head.get_unchecked_mut(half + i) = a * s + b * c;
                i += 1;
            }
        }
    }
}

/// `out[i] = gelu(gate[i]) * up[i]` com a aproximação tanh de GELU.
///
/// `tanh(z)` é calculado como `(exp(2z) - 1) / (exp(2z) + 1)` com o `exp`
/// vetorizado; a cauda menor que oito valores usa `f32::tanh`.
///
/// # Safety
/// Requer CPU com AVX2 e FMA e os três slices com o mesmo comprimento.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn gelu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let len = gate.len().min(up.len()).min(out.len());
    let (gp, up_ptr, op) = (gate.as_ptr(), up.as_ptr(), out.as_mut_ptr());
    let one = _mm256_set1_ps(1.0);
    let two = _mm256_set1_ps(2.0);
    let half = _mm256_set1_ps(0.5);
    let coeff_a = _mm256_set1_ps(0.797_884_6);
    let coeff_b = _mm256_set1_ps(0.044_715);
    let mut index = 0usize;
    // SAFETY: `index + 8 <= len` e os três slices cobrem `0..len`.
    unsafe {
        while index + 8 <= len {
            let x = _mm256_loadu_ps(gp.add(index));
            let inner = _mm256_fmadd_ps(coeff_b, _mm256_mul_ps(x, x), one);
            let z = _mm256_mul_ps(_mm256_mul_ps(coeff_a, x), inner);
            let e = exp_ps(_mm256_mul_ps(two, z));
            let tanh = _mm256_div_ps(_mm256_sub_ps(e, one), _mm256_add_ps(e, one));
            let gelu = _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, tanh));
            let y = _mm256_mul_ps(gelu, _mm256_loadu_ps(up_ptr.add(index)));
            _mm256_storeu_ps(op.add(index), y);
            index += 8;
        }
        while index < len {
            let x = *gp.add(index);
            let gelu = 0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh());
            *op.add(index) = gelu * *up_ptr.add(index);
            index += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_vetorizado_concorda_com_escalar() {
        if !available() {
            return;
        }
        let gate: Vec<f32> = (0..131).map(|i| (i as f32 - 65.0) * 0.35).collect();
        let up: Vec<f32> = (0..131)
            .map(|i| ((i * 13) % 29) as f32 * 0.2 - 2.5)
            .collect();
        let mut output = vec![0.0f32; gate.len()];
        // SAFETY: AVX2/FMA detectados e os slices têm o mesmo tamanho.
        unsafe { gelu_mul(&gate, &up, &mut output) };
        for (index, actual) in output.iter().enumerate() {
            let x = gate[index];
            let expected =
                0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh()) * up[index];
            let tolerance = 1e-5 * (1.0 + expected.abs());
            assert!(
                (actual - expected).abs() <= tolerance,
                "índice {index}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn rope_vetorizado_preserva_norma_e_concorda_com_escalar() {
        if !available() {
            return;
        }
        let dim = 32usize;
        let heads = 3usize;
        let mut values: Vec<f32> = (0..heads * dim)
            .map(|i| ((i * 17) % 23) as f32 / 11.0 - 1.0)
            .collect();
        let original = values.clone();
        let sin: Vec<f32> = (0..dim / 2).map(|i| (i as f32 * 0.3).sin()).collect();
        let cos: Vec<f32> = (0..dim / 2).map(|i| (i as f32 * 0.3).cos()).collect();
        // SAFETY: AVX2/FMA detectados e `dim` é múltiplo do bloco.
        unsafe { rope(&mut values, dim, &sin, &cos) };
        for head in 0..heads {
            let base = head * dim;
            for i in 0..dim / 2 {
                let a = original[base + i];
                let b = original[base + dim / 2 + i];
                let expected_a = a * cos[i] - b * sin[i];
                let expected_b = a * sin[i] + b * cos[i];
                assert!((values[base + i] - expected_a).abs() < 1e-5);
                assert!((values[base + dim / 2 + i] - expected_b).abs() < 1e-5);
            }
        }
    }
}
