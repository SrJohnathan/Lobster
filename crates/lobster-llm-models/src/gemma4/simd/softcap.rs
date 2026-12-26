//! `softcap` de logits com `tanh` vetorizado em AVX2/FMA.
//!
//! O softcap do Gemma 4 aplica `cap * tanh(v / cap)` a todos os logits a cada
//! token; com 262 mil logits, o `tanh` escalar domina o custo. Aqui o `tanh` é
//! calculado com `exp` vetorizado e uma série para `|x| < 0,25`, mantendo erro
//! absoluto abaixo de 1e-6.

use std::arch::x86_64::*;

use super::exp::exp_ps;

/// Calcula `tanh(x)` para oito valores lane a lane.
///
/// Usa `(e^{2x} - 1) / (e^{2x} + 1)` com recíproco aproximado mais uma iteração
/// de Newton-Raphson; para `|x| < 0,25` troca pelo polinômio de Taylor de
/// grau 9, evitando a cancelamento de `e^{2x} - 1` perto de zero.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_ps(x: __m256) -> __m256 {
    let one = _mm256_set1_ps(1.0);
    // SAFETY: AVX2/FMA disponíveis nesta função.
    let e2 = unsafe { exp_ps(_mm256_add_ps(x, x)) };
    let numerator = _mm256_sub_ps(e2, one);
    let denominator = _mm256_add_ps(e2, one);
    let r = _mm256_rcp_ps(denominator);
    let r = _mm256_mul_ps(r, _mm256_fnmadd_ps(denominator, r, _mm256_set1_ps(2.0)));
    let exp_form = _mm256_mul_ps(numerator, r);

    let x2 = _mm256_mul_ps(x, x);
    let mut poly = _mm256_set1_ps(62.0 / 2835.0);
    poly = _mm256_fmadd_ps(poly, x2, _mm256_set1_ps(-17.0 / 315.0));
    poly = _mm256_fmadd_ps(poly, x2, _mm256_set1_ps(2.0 / 15.0));
    poly = _mm256_fmadd_ps(poly, x2, _mm256_set1_ps(-1.0 / 3.0));
    let poly = _mm256_fmadd_ps(_mm256_mul_ps(poly, x2), x, x);

    let threshold = _mm256_set1_ps(0.25);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let abs = _mm256_and_ps(x, abs_mask);
    let small = _mm256_cmp_ps::<_CMP_LT_OQ>(abs, threshold);
    _mm256_blendv_ps(exp_form, poly, small)
}

/// Aplica `cap * tanh(values[i] / cap)` em todo o slice.
///
/// Processa blocos de 32 valores com quatro vetores para esconder a latência
/// da cadeia de `exp`; o resto menor que oito usa `f32::tanh`.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA e `cap > 0` finito.
#[target_feature(enable = "avx2,fma")]
pub(in crate::gemma4) unsafe fn softcap(values: &mut [f32], cap: f32) {
    let len = values.len();
    let ptr = values.as_mut_ptr();
    let inv_cap = 1.0 / cap;
    let cap_v = _mm256_set1_ps(cap);
    let inv_v = _mm256_set1_ps(inv_cap);
    let mut index = 0usize;
    // SAFETY: `index + 32 <= len` e o slice cobre `0..len`.
    unsafe {
        while index + 32 <= len {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(index)), inv_v);
            let v1 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(index + 8)), inv_v);
            let v2 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(index + 16)), inv_v);
            let v3 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(index + 24)), inv_v);
            let y0 = _mm256_mul_ps(cap_v, tanh_ps(v0));
            let y1 = _mm256_mul_ps(cap_v, tanh_ps(v1));
            let y2 = _mm256_mul_ps(cap_v, tanh_ps(v2));
            let y3 = _mm256_mul_ps(cap_v, tanh_ps(v3));
            _mm256_storeu_ps(ptr.add(index), y0);
            _mm256_storeu_ps(ptr.add(index + 8), y1);
            _mm256_storeu_ps(ptr.add(index + 16), y2);
            _mm256_storeu_ps(ptr.add(index + 24), y3);
            index += 32;
        }
        while index + 8 <= len {
            let x = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(index)), inv_v);
            _mm256_storeu_ps(ptr.add(index), _mm256_mul_ps(cap_v, tanh_ps(x)));
            index += 8;
        }
        while index < len {
            let value = *ptr.add(index);
            *ptr.add(index) = cap * (value / cap).tanh();
            index += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::available;
    use super::*;

    #[test]
    fn tanh_vetorizado_concorda_com_escalar() {
        if !available() {
            return;
        }
        let mut values: Vec<f32> = (0..257)
            .map(|i| ((i as f32 - 128.0) * 0.08).clamp(-12.0, 12.0))
            .collect();
        let expected: Vec<f32> = values.iter().map(|v| v.tanh()).collect();
        // SAFETY: AVX2/FMA detectados e o slice cobre os valores.
        unsafe { softcap(&mut values, 1.0) };
        for (index, (actual, expected)) in values.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 1e-5,
                "índice {index}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn softcap_vetorizado_concorda_com_escalar() {
        if !available() {
            return;
        }
        let cap = 30.0f32;
        let mut values: Vec<f32> = (0..1031)
            .map(|i| ((i as f32 - 515.0) * 0.13).sin() * 140.0)
            .collect();
        let expected: Vec<f32> = values.iter().map(|v| cap * (v / cap).tanh()).collect();
        // SAFETY: AVX2/FMA detectados e o slice cobre os valores.
        unsafe { softcap(&mut values, cap) };
        for (index, (actual, expected)) in values.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 2e-5,
                "índice {index}: {actual} vs {expected}"
            );
        }
    }
}
