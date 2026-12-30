//! Quantização vetorizada das ativações Q8_0 (blocos de 32 valores).
//!
//! A fórmula é a mesma de `q8_0::quantize_block`: `d = max/127`, quants
//! `round(v * (1/d))` limitados a `-127..=127` e escala armazenada em F16.
//! O caminho AVX2 produz blocos idênticos ao escalar.

use std::arch::x86_64::*;

use lobster_core_tensor::F16;

use super::Block;

// A escala armazenada segue o layout Q8_0 e a fórmula é a mesma de
// `q8_0::quantize_block` (d = max/127, quants = round(v * (1/d))). Entradas
// fora do intervalo representável usam o caminho F32 para evitar perda ou
// valores não finitos.
pub(super) fn quantize(values: &[f32]) -> Option<Vec<Block>> {
    if values.len() % 32 != 0 {
        return None;
    }
    if crate::simd_avx2::available() {
        // SAFETY: AVX2/FMA detectados e o comprimento é múltiplo de 32.
        return unsafe { quantize_avx2(values) };
    }
    quantize_scalar(values)
}

/// Quantização escalar de referência (mesma fórmula de `quantize_avx2`).
fn quantize_scalar(values: &[f32]) -> Option<Vec<Block>> {
    let mut blocks = Vec::with_capacity(values.len() / 32);
    for chunk in values.chunks_exact(32) {
        let mut max = 0.0f32;
        for &v in chunk {
            if !v.is_finite() {
                return None;
            }
            max = max.max(v.abs());
        }
        let d = max / 127.0;
        let stored = F16::from_f32(d).to_f32();
        if !stored.is_finite() || (max != 0.0 && stored == 0.0) {
            return None;
        }
        let inverse = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut block = Block {
            d: stored,
            qs: [0; 32],
            sum: 0,
        };
        if inverse != 0.0 {
            let mut sum = 0i32;
            for (q, &v) in block.qs.iter_mut().zip(chunk) {
                let value = (v * inverse).round().clamp(-127.0, 127.0) as i8;
                *q = value;
                sum += i32::from(value);
            }
            block.sum = sum;
        }
        blocks.push(block);
    }
    Some(blocks)
}

/// Soma horizontal dos oito inteiros de um vetor AVX2.
///
/// # Safety
/// Requer AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_epi32(value: __m256i) -> i32 {
    let mut sum = _mm_add_epi32(
        _mm256_castsi256_si128(value),
        _mm256_extracti128_si256::<1>(value),
    );
    sum = _mm_add_epi32(sum, _mm_srli_si128::<8>(sum));
    sum = _mm_add_epi32(sum, _mm_srli_si128::<4>(sum));
    _mm_cvtsi128_si32(sum)
}

/// Quantização vetorizada: quatro blocos de oito valores por vez.
///
/// Usa a mesma fórmula do caminho escalar (inclusive arredondamento
/// "meio para longe do zero" via `cvttps` após somar 0,5 com o sinal), para
/// que os blocos sejam idênticos aos de `quantize_scalar`.
///
/// # Safety
/// Requer AVX2 e comprimento múltiplo de 32 (validado pelo chamador).
#[target_feature(enable = "avx2")]
unsafe fn quantize_avx2(values: &[f32]) -> Option<Vec<Block>> {
    let mut blocks = Vec::with_capacity(values.len() / 32);
    let sign_mask = _mm256_set1_ps(-0.0);
    let half = _mm256_set1_ps(0.5);
    let infinity = _mm256_set1_ps(f32::INFINITY);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let mut qs = [0i8; 32];
    for chunk in values.chunks_exact(32) {
        // SAFETY: `chunk` tem exatamente 32 floats contíguos.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm256_loadu_ps(chunk.as_ptr()),
                _mm256_loadu_ps(chunk.as_ptr().add(8)),
                _mm256_loadu_ps(chunk.as_ptr().add(16)),
                _mm256_loadu_ps(chunk.as_ptr().add(24)),
            )
        };
        // Valores não finitos (NaN ou infinito) retornam ao caminho F32.
        let is_finite = |v: __m256| -> bool {
            let nan = _mm256_cmp_ps::<{ _CMP_UNORD_Q }>(v, v);
            let inf = _mm256_cmp_ps::<{ _CMP_EQ_OQ }>(_mm256_andnot_ps(sign_mask, v), infinity);
            _mm256_movemask_ps(_mm256_or_ps(nan, inf)) == 0
        };
        if !(is_finite(v0) && is_finite(v1) && is_finite(v2) && is_finite(v3)) {
            return None;
        }
        let abs0 = _mm256_andnot_ps(sign_mask, v0);
        let abs1 = _mm256_andnot_ps(sign_mask, v1);
        let abs2 = _mm256_andnot_ps(sign_mask, v2);
        let abs3 = _mm256_andnot_ps(sign_mask, v3);
        let max_vec = _mm256_max_ps(_mm256_max_ps(abs0, abs1), _mm256_max_ps(abs2, abs3));
        let max128 = _mm_max_ps(
            _mm256_castps256_ps128(max_vec),
            _mm256_extractf128_ps::<1>(max_vec),
        );
        let max64 = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
        let max32 = _mm_max_ss(max64, _mm_movehdup_ps(max64));
        let max = _mm_cvtss_f32(max32);
        let d = max / 127.0;
        let stored = F16::from_f32(d).to_f32();
        if !stored.is_finite() || (max != 0.0 && stored == 0.0) {
            return None;
        }
        let inverse = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mul = _mm256_set1_ps(inverse);
        let one_i = _mm256_set1_epi32(1);
        let neg_half = _mm256_set1_ps(-0.5);
        // Arredonda para o inteiro mais próximo com empate para longe do zero
        // exatamente como `f32::round` no caminho escalar. Somar 0,5 com o
        // sinal e truncar não basta: quando a soma cai num empate de
        // arredondamento f32 (ex.: `0,5 - 2^-25` vira `1,0`), o truncamento
        // arredonda para cima e diverge do escalar. Truncar, medir a fração e
        // ajustar ±1 evita essa soma.
        let round = |v: __m256| -> __m256i {
            let scaled = _mm256_mul_ps(v, mul);
            let truncated = _mm256_cvttps_epi32(scaled);
            let truncated_f = _mm256_cvtepi32_ps(truncated);
            let fraction = _mm256_sub_ps(scaled, truncated_f);
            let up = _mm256_and_si256(
                _mm256_castps_si256(_mm256_cmp_ps::<{ _CMP_GE_OQ }>(fraction, half)),
                one_i,
            );
            let down = _mm256_and_si256(
                _mm256_castps_si256(_mm256_cmp_ps::<{ _CMP_LE_OQ }>(fraction, neg_half)),
                one_i,
            );
            _mm256_add_epi32(_mm256_sub_epi32(truncated, down), up)
        };
        let i0 = round(v0);
        let i1 = round(v1);
        let i2 = round(v2);
        let i3 = round(v3);
        let total = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
        // SAFETY: AVX2 garantido pelo atributo da função.
        let sum = unsafe { hsum_epi32(total) };
        let pairs01 = _mm256_packs_epi32(i0, i1);
        let pairs23 = _mm256_packs_epi32(i2, i3);
        let bytes = _mm256_packs_epi16(pairs01, pairs23);
        let ordered = _mm256_permutevar8x32_epi32(bytes, perm);
        // SAFETY: `qs` tem 32 bytes e `ordered` contém 32 quants.
        unsafe { _mm256_storeu_si256(qs.as_mut_ptr().cast(), ordered) };
        blocks.push(Block { d: stored, qs, sum });
    }
    Some(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantizacao_trata_zeros_limites_e_nao_finitos() {
        let zero = quantize(&[0.0; 32]).expect("zero");
        assert_eq!(zero[0].d, 0.0);
        assert_eq!(zero[0].qs, [0; 32]);
        assert!(quantize(&[f32::NAN; 32]).is_none());
        assert!(quantize(&[f32::INFINITY; 32]).is_none());
        assert!(quantize(&[f32::MAX; 32]).is_none());
        assert!(quantize(&[f32::MIN_POSITIVE; 32]).is_none());
        assert!(quantize(&[0.0; 31]).is_none());
    }

    #[test]
    fn quantizacao_vetorizada_identica_a_escalar() {
        if !crate::simd_avx2::available() {
            return;
        }
        let mut values: Vec<f32> = (0..32 * 257)
            .map(|i| {
                let v = ((i * 73 % 211) as f32 - 105.0) / 37.0;
                if i % 13 == 0 {
                    v * 0.5
                } else if i % 17 == 0 {
                    v * 1e-4
                } else {
                    v
                }
            })
            .collect();
        // Bloco zero e valores exatamente no meio (testam o arredondamento).
        values.extend_from_slice(&[0.0; 32]);
        values.extend((0..32).map(|i| if i % 2 == 0 { 0.5 } else { -0.5 }));
        let scalar = quantize_scalar(&values).expect("escalar");
        // SAFETY: AVX2/FMA detectados e o comprimento é múltiplo de 32.
        let vector = unsafe { quantize_avx2(&values) }.expect("vetorial");
        assert_eq!(scalar.len(), vector.len());
        for (index, (a, b)) in scalar.iter().zip(&vector).enumerate() {
            assert_eq!(a.d.to_bits(), b.d.to_bits(), "d índice {index}");
            assert_eq!(a.qs, b.qs, "qs índice {index}");
            assert_eq!(a.sum, b.sum, "sum índice {index}");
        }
    }
}
