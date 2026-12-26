//! RoPE vetorizado em AVX2/FMA: pares `(i, i + dim/2)` por cabeça.

use std::arch::x86_64::*;

/// Aplica RoPE a cada cabeça de `values` com seno e cosseno pré-computados.
///
/// # Safety
/// Requer CPU com AVX2 e FMA; `values` é múltiplo de `dim`, `sin` e `cos` têm
/// `dim/2` valores e `dim` é par.
#[target_feature(enable = "avx2,fma")]
pub(in crate::gemma4) unsafe fn rope(values: &mut [f32], dim: usize, sin: &[f32], cos: &[f32]) {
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

#[cfg(test)]
mod tests {
    use super::super::available;
    use super::*;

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
