//! GELU com aproximação tanh, vetorizada em AVX2/FMA.
//!
//! O laço principal processa dois vetores (16 valores) por iteração para
//! sobrepor a latência da cadeia de `exp`/divisão.

use std::arch::x86_64::*;

const LOG2_E: f32 = std::f32::consts::LOG2_E;
// LN2 em duas partes f32 (bits 0x3f317200 e 0x35bfbe8e), como em Cephes.
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
const EXP_MIN: f32 = -87.0;
const EXP_MAX: f32 = 88.0;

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

/// Calcula `gelu(x)` para oito valores lane a lane.
///
/// Usa a identidade `0,5·x·(1 + tanh(z)) = x / (1 + exp(-2z))`, que dispensa
/// a subtração do `tanh` e troca a divisão por recíproco + uma iteração de
/// Newton–Raphson (erro relativo ~1,4e-7).
///
/// # Safety
/// Requer CPU com AVX2 e FMA.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_vec(x: __m256) -> __m256 {
    let one = _mm256_set1_ps(1.0);
    let inner = _mm256_fmadd_ps(_mm256_set1_ps(0.044_715), _mm256_mul_ps(x, x), one);
    let z = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.797_884_6), x), inner);
    // SAFETY: AVX2/FMA disponíveis nesta função.
    let e = unsafe { exp_ps(_mm256_mul_ps(_mm256_set1_ps(-2.0), z)) };
    let denom = _mm256_add_ps(one, e);
    // Recíproco aproximado + Newton–Raphson: r' = r·(2 − d·r).
    let r = _mm256_rcp_ps(denom);
    let r = _mm256_mul_ps(r, _mm256_fnmadd_ps(denom, r, _mm256_set1_ps(2.0)));
    _mm256_mul_ps(x, r)
}

/// `out[i] = gelu(gate[i]) * up[i]` com a aproximação tanh de GELU.
///
/// `tanh(z)` é calculado como `(exp(2z) - 1) / (exp(2z) + 1)` com o `exp`
/// vetorizado; os restos menores que oito valores usam `f32::tanh`.
///
/// # Safety
/// Requer CPU com AVX2 e FMA e os três slices com o mesmo comprimento.
#[target_feature(enable = "avx2,fma")]
pub(in crate::gemma4) unsafe fn gelu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let len = gate.len().min(up.len()).min(out.len());
    let (gp, up_ptr, op) = (gate.as_ptr(), up.as_ptr(), out.as_mut_ptr());
    let mut index = 0usize;
    // SAFETY: `index + 16 <= len` e os três slices cobrem `0..len`.
    unsafe {
        // Quatro vetores por iteração (32 valores) escondem a latência da
        // cadeia do `exp` polinomial, que domina o GELU.
        while index + 32 <= len {
            let x0 = _mm256_loadu_ps(gp.add(index));
            let x1 = _mm256_loadu_ps(gp.add(index + 8));
            let x2 = _mm256_loadu_ps(gp.add(index + 16));
            let x3 = _mm256_loadu_ps(gp.add(index + 24));
            let y0 = _mm256_mul_ps(gelu_vec(x0), _mm256_loadu_ps(up_ptr.add(index)));
            let y1 = _mm256_mul_ps(gelu_vec(x1), _mm256_loadu_ps(up_ptr.add(index + 8)));
            let y2 = _mm256_mul_ps(gelu_vec(x2), _mm256_loadu_ps(up_ptr.add(index + 16)));
            let y3 = _mm256_mul_ps(gelu_vec(x3), _mm256_loadu_ps(up_ptr.add(index + 24)));
            _mm256_storeu_ps(op.add(index), y0);
            _mm256_storeu_ps(op.add(index + 8), y1);
            _mm256_storeu_ps(op.add(index + 16), y2);
            _mm256_storeu_ps(op.add(index + 24), y3);
            index += 32;
        }
        while index + 16 <= len {
            let x0 = _mm256_loadu_ps(gp.add(index));
            let x1 = _mm256_loadu_ps(gp.add(index + 8));
            let y0 = _mm256_mul_ps(gelu_vec(x0), _mm256_loadu_ps(up_ptr.add(index)));
            let y1 = _mm256_mul_ps(gelu_vec(x1), _mm256_loadu_ps(up_ptr.add(index + 8)));
            _mm256_storeu_ps(op.add(index), y0);
            _mm256_storeu_ps(op.add(index + 8), y1);
            index += 16;
        }
        while index + 8 <= len {
            let x = _mm256_loadu_ps(gp.add(index));
            let y = _mm256_mul_ps(gelu_vec(x), _mm256_loadu_ps(up_ptr.add(index)));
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
    use super::super::available;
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
}
