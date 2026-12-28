//! Produto escalar IQ4_XS × Q8_K com AVX2/FMA.

use std::arch::x86_64::*;

use lobster_core_quant::{iq4_nl, iq4_xs};

use crate::q8k::{BlockQ8K, read_f16};
use crate::simd_avx2::hsum_float_8;

/// Multiplica bytes assinados: `(q4 * q8)` somando pares em `i16`.
///
/// `_mm256_maddubs_epi16` exige o primeiro operando sem sinal, mas os valores
/// de `kvalues_iq4nl` são assinados. O truque do ggml (`mul_add_epi8`) copia o
/// sinal do primeiro operando para o segundo, o que preserva o produto.
///
/// # Safety
/// Requer AVX2, garantido pelos chamadores.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn mul_add_i8(x: __m256i, y: __m256i) -> __m256i {
    let abs_x = _mm256_sign_epi8(x, x);
    let signed_y = _mm256_sign_epi8(y, x);
    _mm256_maddubs_epi16(abs_x, signed_y)
}

/// Carrega a tabela de valores IQ4_NL em 16 bytes.
///
/// # Safety
/// Requer AVX2 (leitura de 16 bytes de uma tabela estática).
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn values_128() -> __m128i {
    // SAFETY: `KVALUES` tem 16 bytes e `loadu` aceita ponteiro desalinhado.
    unsafe { _mm_loadu_si128(iq4_nl::KVALUES.as_ptr().cast::<__m128i>()) }
}

/// Produto escalar de uma linha IQ4_XS com ativações Q8_K usando AVX2/FMA.
///
/// `row` contém blocos IQ4_XS completos (136 bytes, 256 valores) e `q8` o
/// mesmo número de blocos Q8_K. Cada sub-bloco de 32 valores usa 16 bytes de
/// nibbles: os baixos cobrem as posições `0..16` e os altos, `16..32`.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA (verificado pelo chamador via `available()`).
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn iq4_xs_q8_k_avx2(row: &[u8], q8: &[BlockQ8K]) -> f32 {
    // SAFETY: o chamador garante AVX2/FMA; `chunks_exact` e `zip` limitam todas
    // as leituras ao bloco IQ4_XS (136 bytes) e ao bloco Q8_K.
    unsafe {
        let values = values_128();
        let m4 = _mm_set1_epi8(0x0F);
        let mut accum = _mm256_setzero_ps();

        for (block, y) in row.chunks_exact(iq4_xs::BLOCK_BYTES).zip(q8.iter()) {
            let d = read_f16(&block[0..2]) * y.d;
            let mut scales_h = u16::from_le_bytes([block[2], block[3]]);
            let scales_l = &block[4..8];
            let qs = &block[8..iq4_xs::BLOCK_BYTES];
            let mut sumi1 = _mm256_setzero_si256();
            let mut sumi2 = _mm256_setzero_si256();

            for ib in (0..8).step_by(2) {
                let bits_1 = _mm_loadu_si128(qs.as_ptr().add(ib * 16).cast::<__m128i>());
                let bits_2 = _mm_loadu_si128(qs.as_ptr().add(ib * 16 + 16).cast::<__m128i>());
                let q8_1 = _mm256_loadu_si256(y.qs.as_ptr().add(ib * 32).cast::<__m256i>());
                let q8_2 = _mm256_loadu_si256(y.qs.as_ptr().add(ib * 32 + 32).cast::<__m256i>());

                let q4_1 = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_shuffle_epi8(values, _mm_and_si128(bits_1, m4))),
                    _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16::<4>(bits_1), m4)),
                );
                let q4_2 = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_shuffle_epi8(values, _mm_and_si128(bits_2, m4))),
                    _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16::<4>(bits_2), m4)),
                );

                let p16_1 = mul_add_i8(q4_1, q8_1);
                let p16_2 = mul_add_i8(q4_2, q8_2);

                // Sub-escala de 6 bits: 4 bits de `scales_l` e 2 bits de
                // `scales_h`, com deslocamento de 32.
                let scale_1 =
                    i16::from((scales_l[ib / 2] & 0x0F) | (((scales_h << 4) & 0x30) as u8)) - 32;
                let scale_2 =
                    i16::from((scales_l[ib / 2] >> 4) | (((scales_h << 2) & 0x30) as u8)) - 32;
                scales_h >>= 4;

                let p_1 = _mm256_madd_epi16(p16_1, _mm256_set1_epi16(scale_1));
                let p_2 = _mm256_madd_epi16(p16_2, _mm256_set1_epi16(scale_2));
                sumi1 = _mm256_add_epi32(p_1, sumi1);
                sumi2 = _mm256_add_epi32(p_2, sumi2);
            }

            accum = _mm256_fmadd_ps(
                _mm256_set1_ps(d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)),
                accum,
            );
        }

        hsum_float_8(accum)
    }
}
