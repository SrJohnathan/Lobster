//! Passos vetorizados da atenção linear: conv causal, L2 norm e norma com gate.

use std::arch::x86_64::*;

use super::exp::exp_ps;
use super::hsum_ps;

/// Divisão vetorial determinística espelhando `math::lob_div` (recíproco de
/// Newton + correção), para a SiLU da conv bater bit a bit com o plano.
///
/// # Safety
/// Requer AVX2/FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn lob_div_ps(a: __m256, b: __m256) -> __m256 {
    // SAFETY: AVX2/FMA garantidos pelo atributo da função.
    unsafe {
        let one = _mm256_set1_ps(1.0);
        let y0 = _mm256_div_ps(one, b);
        let r0 = _mm256_fnmadd_ps(y0, b, one);
        let y1 = _mm256_fmadd_ps(r0, y0, y0);
        let r1 = _mm256_fnmadd_ps(y1, b, one);
        let y = _mm256_fmadd_ps(r1, y1, y1);
        let q0 = _mm256_mul_ps(a, y);
        let r = _mm256_fnmadd_ps(q0, b, a);
        _mm256_fmadd_ps(r, y, q0)
    }
}

/// Conv causal depthwise (kernel 4) + SiLU em AVX2/FMA.
///
/// Mantém o layout de `steps::conv_step`: `weight` é `[channel * 4 + k]`,
/// `history` tem as três linhas anteriores (`[passo * channels + canal]`,
/// mais antiga primeiro) e `out` recebe `silu(sum)`. Os pesos de cada canal
/// são carregados com `gather` (passo 4), sem transpor o vetor.
///
/// # Safety
/// Requer AVX2/FMA, `channels % 8 == 0`, `kernel == 4`, `weight` com
/// `channels * 4` valores, `history` com `3 * channels`, `x`/`out` com
/// `channels`.
#[target_feature(enable = "avx2,fma")]
pub(in crate::qwen4) unsafe fn conv_silu(
    history: &mut [f32],
    channels: usize,
    weight: &[f32],
    x: &[f32],
    out: &mut [f32],
) {
    let lanes = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    for channel in (0..channels).step_by(8) {
        // SAFETY: `channel + 8 <= channels`; `x` e `weight` cobrem o bloco e
        // os índices do gather ficam em `channel * 4 + {0..3} + 28`.
        unsafe {
            let base = weight.as_ptr().add(channel * 4);
            let mut sum = _mm256_mul_ps(
                _mm256_loadu_ps(x.as_ptr().add(channel)),
                _mm256_i32gather_ps::<4>(base.add(3), lanes),
            );
            for step in 0..3 {
                let past = _mm256_loadu_ps(history.as_ptr().add(step * channels + channel));
                let tap = _mm256_i32gather_ps::<4>(base.add(step), lanes);
                sum = _mm256_fmadd_ps(past, tap, sum);
            }
            let exp = exp_ps(_mm256_sub_ps(zero, sum));
            let silu = lob_div_ps(sum, _mm256_add_ps(one, exp));
            _mm256_storeu_ps(out.as_mut_ptr().add(channel), silu);
        }
    }
    // O histórico rola uma linha e recebe `x` na última, como no escalar.
    history.copy_within(channels..3 * channels, 0);
    history[2 * channels..3 * channels].copy_from_slice(x);
}

/// L2 norm por cabeça em AVX2/FMA (tolerância de 1e-5 relativa).
///
/// # Safety
/// Requer AVX2/FMA, `head_dim % 8 == 0` e `values` com múltiplo de `head_dim`.
#[target_feature(enable = "avx2,fma")]
pub(in crate::qwen4) unsafe fn l2_norm_heads(values: &mut [f32], head_dim: usize, epsilon: f32) {
    for head in values.chunks_exact_mut(head_dim) {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut index = 0usize;
        while index + 16 <= head_dim {
            // SAFETY: `index + 16 <= head_dim` e `head` tem `head_dim` valores.
            unsafe {
                let v0 = _mm256_loadu_ps(head.as_ptr().add(index));
                let v1 = _mm256_loadu_ps(head.as_ptr().add(index + 8));
                acc0 = _mm256_fmadd_ps(v0, v0, acc0);
                acc1 = _mm256_fmadd_ps(v1, v1, acc1);
            }
            index += 16;
        }
        while index + 8 <= head_dim {
            // SAFETY: `index + 8 <= head_dim`.
            unsafe {
                let v = _mm256_loadu_ps(head.as_ptr().add(index));
                acc0 = _mm256_fmadd_ps(v, v, acc0);
            }
            index += 8;
        }
        // SAFETY: AVX2/FMA garantidos pelo atributo da função.
        let sum = unsafe { hsum_ps(_mm256_add_ps(acc0, acc1)) };
        let scale_v = _mm256_set1_ps(super::super::math::lob_inv_sqrt(sum + epsilon));
        let mut index = 0usize;
        while index + 8 <= head_dim {
            // SAFETY: `index + 8 <= head_dim`.
            unsafe {
                let value = _mm256_loadu_ps(head.as_ptr().add(index));
                _mm256_storeu_ps(head.as_mut_ptr().add(index), _mm256_mul_ps(value, scale_v));
            }
            index += 8;
        }
    }
}

/// RMSNorm por cabeça com gama e gate sigmoide em AVX2/FMA.
///
/// `value = value * scale * weight * sigmoid(z)`; a sigmoide usa `exp_ps`
/// (erro relativo ~3e-7), dentro da tolerância de 1e-5 relativa nos testes.
///
/// # Safety
/// Requer AVX2/FMA, `head_dim % 8 == 0`, `values` e `z` com múltiplo de
/// `head_dim` e `weight` com `head_dim` valores.
#[target_feature(enable = "avx2,fma")]
pub(in crate::qwen4) unsafe fn gated_norm_heads(
    values: &mut [f32],
    z: &[f32],
    weight: &[f32],
    head_dim: usize,
    epsilon: f32,
) {
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    for (head, gate) in values
        .chunks_exact_mut(head_dim)
        .zip(z.chunks_exact(head_dim))
    {
        let mut acc = _mm256_setzero_ps();
        let mut index = 0usize;
        while index + 8 <= head_dim {
            // SAFETY: `index + 8 <= head_dim`; `head` e `gate` têm `head_dim`.
            unsafe {
                let value = _mm256_loadu_ps(head.as_ptr().add(index));
                acc = _mm256_fmadd_ps(value, value, acc);
            }
            index += 8;
        }
        // SAFETY: AVX2/FMA garantidos pelo atributo da função.
        let mean = super::super::math::lob_div(
            unsafe { hsum_ps(acc) },
            head_dim as f32,
        );
        let scale_v = _mm256_set1_ps(super::super::math::lob_inv_sqrt(mean + epsilon));
        let mut index = 0usize;
        while index + 8 <= head_dim {
            // SAFETY: `index + 8 <= head_dim`; `head`, `gate` e `weight`
            // cobrem o bloco.
            unsafe {
                let value = _mm256_loadu_ps(head.as_ptr().add(index));
                let gamma = _mm256_loadu_ps(weight.as_ptr().add(index));
                let gate_value = _mm256_loadu_ps(gate.as_ptr().add(index));
                let exp = exp_ps(_mm256_sub_ps(zero, gate_value));
                let sigmoid = _mm256_div_ps(one, _mm256_add_ps(one, exp));
                let result =
                    _mm256_mul_ps(_mm256_mul_ps(value, scale_v), _mm256_mul_ps(gamma, sigmoid));
                _mm256_storeu_ps(head.as_mut_ptr().add(index), result);
            }
            index += 8;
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
    fn conv_silu_concorda_com_escalar() {
        if !available() {
            return;
        }
        for channels in [8usize, 32, 256] {
            let kernel = 4usize;
            let weight: Vec<f32> = (0..channels * kernel)
                .map(|i| ((i * 13 % 37) as f32 - 18.0) / 29.0)
                .collect();
            let x: Vec<f32> = (0..channels)
                .map(|i| ((i * 7 % 23) as f32 - 11.0) / 17.0)
                .collect();
            let mut history: Vec<f32> = (0..3 * channels)
                .map(|i| ((i * 11 % 31) as f32 - 15.0) / 19.0)
                .collect();
            let mut expected_history = history.clone();
            let mut expected = vec![0.0f32; channels];
            for channel in 0..channels {
                let row = &weight[channel * kernel..(channel + 1) * kernel];
                let mut sum: f32 = (0..3)
                    .map(|step| expected_history[step * channels + channel] * row[step])
                    .sum();
                sum += x[channel] * row[3];
                expected[channel] = sum * scalar_sigmoid(sum);
            }
            expected_history.copy_within(channels..3 * channels, 0);
            expected_history[2 * channels..3 * channels].copy_from_slice(&x);
            let mut actual = vec![0.0f32; channels];
            // SAFETY: AVX2/FMA detectados, `channels % 8 == 0` e `kernel == 4`.
            unsafe { conv_silu(&mut history, channels, &weight, &x, &mut actual) };
            for (value, reference) in actual.iter().zip(&expected) {
                assert!((value - reference).abs() <= 1e-5 * (1.0 + reference.abs()));
            }
            for (value, reference) in history.iter().zip(&expected_history) {
                assert!((value - reference).abs() <= 1e-6);
            }
        }
    }

    #[test]
    fn l2_e_norma_com_gate_concordam_com_escalar() {
        if !available() {
            return;
        }
        for head_dim in [8usize, 32, 128] {
            let heads = 4usize;
            let values: Vec<f32> = (0..heads * head_dim)
                .map(|i| ((i * 17 % 41) as f32 - 20.0) / 23.0)
                .collect();
            let epsilon = 1e-6f32;
            let mut expected = values.clone();
            for head in expected.chunks_exact_mut(head_dim) {
                let sum: f32 = head.iter().map(|v| v * v).sum();
                let scale = (sum + epsilon).sqrt().recip();
                for value in head {
                    *value *= scale;
                }
            }
            let mut actual = values.clone();
            // SAFETY: AVX2/FMA detectados e `head_dim % 8 == 0`.
            unsafe { l2_norm_heads(&mut actual, head_dim, epsilon) };
            for (value, reference) in actual.iter().zip(&expected) {
                assert!((value - reference).abs() <= 1e-5 * (1.0 + reference.abs()));
            }

            let z: Vec<f32> = (0..heads * head_dim)
                .map(|i| ((i * 19 % 37) as f32 - 18.0) / 11.0)
                .collect();
            let weight: Vec<f32> = (0..head_dim).map(|i| 0.5 + (i % 5) as f32 * 0.2).collect();
            let mut expected = values.clone();
            for (head, gate) in expected
                .chunks_exact_mut(head_dim)
                .zip(z.chunks_exact(head_dim))
            {
                let mean = head.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
                let scale = (mean + epsilon).sqrt().recip();
                for ((value, &gamma), &g) in head.iter_mut().zip(&weight).zip(gate) {
                    *value = *value * scale * gamma * scalar_sigmoid(g);
                }
            }
            let mut actual = values.clone();
            // SAFETY: AVX2/FMA detectados, `head_dim % 8 == 0` e buffers completos.
            unsafe { gated_norm_heads(&mut actual, &z, &weight, head_dim, epsilon) };
            for (value, reference) in actual.iter().zip(&expected) {
                assert!((value - reference).abs() <= 1e-5 * (1.0 + reference.abs()));
            }
        }
    }
}
