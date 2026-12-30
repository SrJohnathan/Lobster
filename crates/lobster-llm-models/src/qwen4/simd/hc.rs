//! Kernels AVX2/FMA das hyper-connections: RMSNorm agrupada e mistura com gate.

use std::arch::x86_64::*;

use super::exp::exp_ps;
use super::hsum_ps;

/// RMSNorm agrupada por fluxo em AVX2/FMA.
///
/// Cada bloco de `n_embd` valores é normalizado com a gama do mesmo fluxo,
/// como `math::grouped_rms_norm`. A soma dos quadrados usa dois acumuladores
/// (ordem diferente da escalar, tolerância de 1e-5 relativa nos testes).
///
/// # Safety
/// Requer AVX2/FMA, `n_embd % 8 == 0` e `residual`, `weight` e `out` com
/// `hc * n_embd` valores.
#[target_feature(enable = "avx2,fma")]
pub(in crate::qwen4) unsafe fn grouped_rms_norm(
    residual: &[f32],
    weight: &[f32],
    n_embd: usize,
    epsilon: f32,
    out: &mut [f32],
) {
    for ((x, gamma), slot) in residual
        .chunks_exact(n_embd)
        .zip(weight.chunks_exact(n_embd))
        .zip(out.chunks_exact_mut(n_embd))
    {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut index = 0usize;
        while index + 16 <= n_embd {
            // SAFETY: `index + 16 <= n_embd` e `x` tem `n_embd` valores.
            unsafe {
                let v0 = _mm256_loadu_ps(x.as_ptr().add(index));
                let v1 = _mm256_loadu_ps(x.as_ptr().add(index + 8));
                acc0 = _mm256_fmadd_ps(v0, v0, acc0);
                acc1 = _mm256_fmadd_ps(v1, v1, acc1);
            }
            index += 16;
        }
        while index + 8 <= n_embd {
            // SAFETY: `index + 8 <= n_embd`.
            unsafe {
                let v = _mm256_loadu_ps(x.as_ptr().add(index));
                acc0 = _mm256_fmadd_ps(v, v, acc0);
            }
            index += 8;
        }
        // SAFETY: AVX2/FMA garantidos pelo atributo da função.
        let sum = unsafe { hsum_ps(_mm256_add_ps(acc0, acc1)) };
        let scale = super::super::math::lob_inv_sqrt(
            super::super::math::lob_div(sum, n_embd as f32) + epsilon,
        );
        let scale_v = _mm256_set1_ps(scale);
        let mut index = 0usize;
        while index + 8 <= n_embd {
            // SAFETY: `index + 8 <= n_embd`; `slot`, `x` e `gamma` cobrem o bloco.
            unsafe {
                let value = _mm256_loadu_ps(x.as_ptr().add(index));
                let gain = _mm256_loadu_ps(gamma.as_ptr().add(index));
                let result = _mm256_mul_ps(_mm256_mul_ps(value, scale_v), gain);
                _mm256_storeu_ps(slot.as_mut_ptr().add(index), result);
            }
            index += 8;
        }
    }
}

/// Espalha a saída do bloco nas correntes residuais com pesos sigmoides em
/// AVX2/FMA.
///
/// Para cada fluxo, `residual[s][i] += block[i] * 2 * sigmoid(inject[s])`.
///
/// # Safety
/// Requer AVX2/FMA, `n_embd % 8 == 0`, `residual` com
/// `inject.len() * n_embd` valores e `block` com `n_embd` valores.
#[target_feature(enable = "avx2,fma")]
pub(in crate::qwen4) unsafe fn combine(
    residual: &mut [f32],
    block: &[f32],
    inject: &[f32],
    n_embd: usize,
) {
    for (stream, &value) in inject.iter().enumerate() {
        let weight = 2.0 * super::super::math::sigmoid(value);
        let weight_v = _mm256_set1_ps(weight);
        let base = stream * n_embd;
        let mut index = 0usize;
        while index + 8 <= n_embd {
            // SAFETY: `index + 8 <= n_embd`; fluxo e bloco têm `n_embd` valores.
            unsafe {
                let current = _mm256_loadu_ps(residual.as_ptr().add(base + index));
                let out = _mm256_loadu_ps(block.as_ptr().add(index));
                let updated = _mm256_fmadd_ps(out, weight_v, current);
                _mm256_storeu_ps(residual.as_mut_ptr().add(base + index), updated);
            }
            index += 8;
        }
    }
}

/// Mistura das correntes residuais com gate sigmoide em AVX2/FMA.
///
/// Para cada `feature`, calcula `inv_hc * sum_s xn[s][feature] *
/// sigmoid(gate[s][feature])`, como o laço escalar de `HcMixer::mix`. A
/// sigmoide usa `exp_ps` (erro relativo ~3e-7), dentro da tolerância de 1e-5.
///
/// # Safety
/// Requer AVX2/FMA, `n_embd % 8 == 0` e `xn`/`gate` com `hc * n_embd` valores.
#[target_feature(enable = "avx2,fma")]
pub(in crate::qwen4) unsafe fn sigmoid_mix(
    xn: &[f32],
    gate: &[f32],
    hc: usize,
    n_embd: usize,
    inv_hc: f32,
    out: &mut [f32],
) {
    let one = _mm256_set1_ps(1.0);
    let inv = _mm256_set1_ps(inv_hc);
    for feature in (0..n_embd).step_by(8) {
        let mut sum = _mm256_setzero_ps();
        for stream in 0..hc {
            let offset = stream * n_embd + feature;
            // SAFETY: `stream < hc`, `feature + 8 <= n_embd` e os buffers têm
            // `hc * n_embd` valores.
            unsafe {
                let value = _mm256_loadu_ps(xn.as_ptr().add(offset));
                let gate_value = _mm256_loadu_ps(gate.as_ptr().add(offset));
                let exp = exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), gate_value));
                let sigmoid = _mm256_div_ps(one, _mm256_add_ps(one, exp));
                sum = _mm256_fmadd_ps(value, sigmoid, sum);
            }
        }
        // SAFETY: `feature + 8 <= n_embd` e `out` tem `n_embd` valores.
        unsafe {
            _mm256_storeu_ps(out.as_mut_ptr().add(feature), _mm256_mul_ps(sum, inv));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::available;
    use super::*;

    fn scalar_sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    #[test]
    fn rms_agrupada_concorda_com_escalar() {
        if !available() {
            return;
        }
        for n_embd in [8usize, 16, 64, 2048] {
            let hc = 4usize;
            let residual: Vec<f32> = (0..hc * n_embd)
                .map(|i| ((i * 19 % 43) as f32 - 21.0) / 37.0)
                .collect();
            let weight: Vec<f32> = (0..hc * n_embd)
                .map(|i| 0.8 + (i % 7) as f32 * 0.1)
                .collect();
            let epsilon = 1e-6f32;
            let mut expected = vec![0.0f32; hc * n_embd];
            for stream in 0..hc {
                let range = stream * n_embd..(stream + 1) * n_embd;
                let mean =
                    residual[range.clone()].iter().map(|v| v * v).sum::<f32>() / n_embd as f32;
                let scale = (mean + epsilon).sqrt().recip();
                for i in 0..n_embd {
                    let index = range.start + i;
                    expected[index] = residual[index] * scale * weight[index];
                }
            }
            let mut actual = vec![0.0f32; hc * n_embd];
            // SAFETY: AVX2/FMA detectados, `n_embd % 8 == 0` e buffers completos.
            unsafe { grouped_rms_norm(&residual, &weight, n_embd, epsilon, &mut actual) };
            for (value, reference) in actual.iter().zip(&expected) {
                assert!((value - reference).abs() <= 1e-5 * (1.0 + reference.abs()));
            }
        }
    }

    #[test]
    fn combine_vetorizado_concorda_com_escalar() {
        if !available() {
            return;
        }
        for n_embd in [8usize, 64, 2048] {
            let hc = 4usize;
            let block: Vec<f32> = (0..n_embd)
                .map(|i| ((i * 17 % 31) as f32 - 15.0) / 23.0)
                .collect();
            let inject: Vec<f32> = (0..hc).map(|i| -0.7 + 0.4 * i as f32).collect();
            let base: Vec<f32> = (0..hc * n_embd)
                .map(|i| ((i * 13 % 37) as f32 - 18.0) / 29.0)
                .collect();
            let mut expected = base.clone();
            for (stream, &value) in inject.iter().enumerate() {
                let weight = 2.0 * scalar_sigmoid(value);
                let start = stream * n_embd;
                for i in 0..n_embd {
                    expected[start + i] += block[i] * weight;
                }
            }
            let mut actual = base;
            // SAFETY: AVX2/FMA detectados, `n_embd % 8 == 0` e buffers completos.
            unsafe { combine(&mut actual, &block, &inject, n_embd) };
            for (a, e) in actual.iter().zip(&expected) {
                assert!((a - e).abs() <= 1e-5 * (1.0 + e.abs()), "{a} vs {e}");
            }
        }
    }

    #[test]
    fn mistura_com_gate_concorda_com_escalar() {
        if !available() {
            return;
        }
        for n_embd in [8usize, 64, 2048] {
            let hc = 4usize;
            let inv_hc = 1.0 / hc as f32;
            let xn: Vec<f32> = (0..hc * n_embd)
                .map(|i| ((i * 23 % 41) as f32 - 20.0) / 31.0)
                .collect();
            let gate: Vec<f32> = (0..hc * n_embd)
                .map(|i| ((i * 29 % 37) as f32 - 18.0) / 9.0)
                .collect();
            let mut expected = vec![0.0f32; n_embd];
            for (feature, slot) in expected.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for stream in 0..hc {
                    let index = stream * n_embd + feature;
                    sum += xn[index] * scalar_sigmoid(gate[index]);
                }
                *slot = sum * inv_hc;
            }
            let mut actual = vec![0.0f32; n_embd];
            // SAFETY: AVX2/FMA detectados, `n_embd % 8 == 0` e buffers completos.
            unsafe { sigmoid_mix(&xn, &gate, hc, n_embd, inv_hc, &mut actual) };
            for (value, reference) in actual.iter().zip(&expected) {
                assert!((value - reference).abs() <= 1e-5 * (1.0 + reference.abs()));
            }
        }
    }
}
