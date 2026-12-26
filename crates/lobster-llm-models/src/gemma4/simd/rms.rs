//! RMSNorm vetorizado em AVX2/FMA.

use std::arch::x86_64::*;

use super::hsum_ps;

/// RMSNorm vetorizado: multiplica cada valor por
/// `1 / sqrt(média(x²) + epsilon)` e pelo peso opcional.
///
/// A soma dos quadrados usa quatro acumuladores AVX2 (ordem diferente da
/// referência escalar, dentro da tolerância de 1e-5 relativa).
///
/// # Safety
/// Requer CPU com AVX2 e FMA; `weight`, quando presente, tem o mesmo
/// comprimento de `values`.
#[target_feature(enable = "avx2,fma")]
pub(in crate::gemma4) unsafe fn rms(values: &mut [f32], weight: Option<&[f32]>, epsilon: f32) {
    let len = values.len();
    if len == 0 {
        return;
    }
    let ptr = values.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut index = 0usize;
    // SAFETY: os laços só acessam `0..len`; os quatro acumuladores cobrem
    // blocos de 32 valores e o resto é tratado vetor a vetor e escalar.
    unsafe {
        while index + 32 <= len {
            let v0 = _mm256_loadu_ps(ptr.add(index));
            let v1 = _mm256_loadu_ps(ptr.add(index + 8));
            let v2 = _mm256_loadu_ps(ptr.add(index + 16));
            let v3 = _mm256_loadu_ps(ptr.add(index + 24));
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
            acc2 = _mm256_fmadd_ps(v2, v2, acc2);
            acc3 = _mm256_fmadd_ps(v3, v3, acc3);
            index += 32;
        }
        while index + 8 <= len {
            let v = _mm256_loadu_ps(ptr.add(index));
            acc0 = _mm256_fmadd_ps(v, v, acc0);
            index += 8;
        }
    }
    let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    // SAFETY: `hsum_ps` só lê o vetor de registrador.
    let mut sum = unsafe { hsum_ps(acc) };
    while index < len {
        // SAFETY: `index < len`.
        unsafe {
            let v = *ptr.add(index);
            sum += v * v;
        }
        index += 1;
    }
    let scale = (sum / len as f32 + epsilon).sqrt().recip();
    let scale_v = _mm256_set1_ps(scale);
    let out = values.as_mut_ptr();
    let mut index = 0usize;
    // SAFETY: `index + 8 <= len` e `weight` (se existir) cobre `0..len`.
    unsafe {
        match weight {
            Some(w) => {
                let wp = w.as_ptr();
                while index + 8 <= len {
                    let v = _mm256_loadu_ps(out.add(index));
                    let wv = _mm256_loadu_ps(wp.add(index));
                    _mm256_storeu_ps(out.add(index), _mm256_mul_ps(_mm256_mul_ps(v, scale_v), wv));
                    index += 8;
                }
                while index < len {
                    *out.add(index) = *out.add(index) * scale * *wp.add(index);
                    index += 1;
                }
            }
            None => {
                while index + 8 <= len {
                    let v = _mm256_loadu_ps(out.add(index));
                    _mm256_storeu_ps(out.add(index), _mm256_mul_ps(v, scale_v));
                    index += 8;
                }
                while index < len {
                    *out.add(index) *= scale;
                    index += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::available;
    use super::*;

    fn scalar_rms(input: &[f32], weight: Option<&[f32]>, epsilon: f32) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        let mean = input.iter().map(|v| v * v).sum::<f32>() / input.len() as f32;
        let scale = (mean + epsilon).sqrt().recip();
        input
            .iter()
            .enumerate()
            .map(|(i, value)| value * scale * weight.map_or(1.0, |w| w[i]))
            .collect()
    }

    #[test]
    fn rms_vetorizado_concorda_com_escalar() {
        if !available() {
            return;
        }
        for len in [0usize, 1, 7, 8, 31, 32, 37, 256, 512] {
            let input: Vec<f32> = (0..len)
                .map(|i| ((i * 29) % 41) as f32 * 0.13 - 2.1)
                .collect();
            let weight: Vec<f32> = (0..len).map(|i| 1.0 + (i % 5) as f32 * 0.25).collect();
            for candidate in [None, Some(weight.as_slice())] {
                let expected = scalar_rms(&input, candidate, 1e-6);
                let mut actual = input.clone();
                // SAFETY: AVX2/FMA detectados e `candidate` cobre `0..len`.
                unsafe { rms(&mut actual, candidate, 1e-6) };
                for (index, value) in actual.iter().enumerate() {
                    let limit = 1e-5 * (1.0 + expected[index].abs());
                    assert!(
                        (value - expected[index]).abs() <= limit,
                        "len {len} índice {index}: {value} vs {}",
                        expected[index]
                    );
                }
            }
        }
    }
}
