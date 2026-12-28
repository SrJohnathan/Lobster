//! Produto escalar IQ4_XS × 4×Q8_K com AVX2/FMA (bloqueio de 4 tokens).

use std::arch::x86_64::*;

use lobster_core_quant::iq4_xs;

use crate::q8k::{BlockQ8K, read_f16};
use crate::simd_avx2::iq4_xs::{mul_add_i8, values_128};
use crate::simd_avx2::{f16c_available, hsum_float_8, read_f16_f16c};

/// Produto escalar de uma linha IQ4_XS com 4 ativações Q8_K (mesma linha de peso).
///
/// Processa dois tokens por vez: decodifica nibbles e escalas uma única vez e
/// aplica aos dois, preservando a mesma ordem numérica do kernel de um token.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA; `row` precisa ter blocos IQ4_XS completos e cada
/// `q8[t]` o mesmo número de blocos Q8_K.
pub(crate) unsafe fn iq4_xs_q8_k_group4_avx2(
    row: &[u8],
    q8: &[&[BlockQ8K]; 4],
    out: &mut [f32; 4],
) {
    if f16c_available() {
        // SAFETY: `f16c_available()` confirmou AVX2, FMA e F16C em runtime.
        unsafe { iq4_xs_q8_k_group4_f16c(row, q8, out) };
    } else {
        // SAFETY: o chamador garantiu AVX2 e FMA em runtime.
        unsafe { iq4_xs_q8_k_group4_scalar_d(row, q8, out) };
    }
}

/// Corpo do produto escalar IQ4_XS × 4×Q8_K parametrizado pela leitura de `d`.
macro_rules! iq4_xs_group4_body {
    ($row:expr, $q8:expr, $out:expr, $read_d:expr) => {{
        // SAFETY: AVX2/FMA garantidos pelo chamador; a tabela é estática.
        let values = unsafe { values_128() };
        let m4 = _mm_set1_epi8(0x0F);
        let blocks = $row.len() / iq4_xs::BLOCK_BYTES;
        debug_assert!($q8.iter().all(|tokens| tokens.len() >= blocks));
        let row_ptr = $row.as_ptr();

        for pair in 0..2 {
            let first = $q8[2 * pair];
            let second = $q8[2 * pair + 1];
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            for b in 0..blocks {
                // SAFETY: `b < blocks`, `block_ptr` tem 136 bytes e cada
                // `q8[t][b]` é válido.
                unsafe {
                    let block_ptr = row_ptr.add(b * iq4_xs::BLOCK_BYTES);
                    let d_w = $read_d(block_ptr);
                    let mut scales_h =
                        u16::from_le(block_ptr.add(2).cast::<u16>().read_unaligned());
                    let scales_l = block_ptr.add(4);
                    let qs = block_ptr.add(8);
                    let y0 = first.get_unchecked(b);
                    let y1 = second.get_unchecked(b);
                    let mut sumi0a = _mm256_setzero_si256();
                    let mut sumi0b = _mm256_setzero_si256();
                    let mut sumi1a = _mm256_setzero_si256();
                    let mut sumi1b = _mm256_setzero_si256();

                    for ib in (0..8).step_by(2) {
                        let bits_1 = _mm_loadu_si128(qs.add(ib * 16).cast::<__m128i>());
                        let bits_2 = _mm_loadu_si128(qs.add(ib * 16 + 16).cast::<__m128i>());

                        let q4_1 = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_shuffle_epi8(
                                values,
                                _mm_and_si128(bits_1, m4),
                            )),
                            _mm_shuffle_epi8(
                                values,
                                _mm_and_si128(_mm_srli_epi16::<4>(bits_1), m4),
                            ),
                        );
                        let q4_2 = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_shuffle_epi8(
                                values,
                                _mm_and_si128(bits_2, m4),
                            )),
                            _mm_shuffle_epi8(
                                values,
                                _mm_and_si128(_mm_srli_epi16::<4>(bits_2), m4),
                            ),
                        );

                        let scale_1 = i16::from(
                            (*scales_l.add(ib / 2) & 0x0F) | (((scales_h << 4) & 0x30) as u8),
                        ) - 32;
                        let scale_2 = i16::from(
                            (*scales_l.add(ib / 2) >> 4) | (((scales_h << 2) & 0x30) as u8),
                        ) - 32;
                        scales_h >>= 4;
                        let s1 = _mm256_set1_epi16(scale_1);
                        let s2 = _mm256_set1_epi16(scale_2);

                        let q_off = ib * 32;
                        let apply_pair = |sumi1: &mut __m256i,
                                          sumi2: &mut __m256i,
                                          y: &BlockQ8K| {
                            let q8_1 =
                                _mm256_loadu_si256(y.qs.as_ptr().add(q_off).cast::<__m256i>());
                            let q8_2 =
                                _mm256_loadu_si256(y.qs.as_ptr().add(q_off + 32).cast::<__m256i>());
                            let p16_1 = mul_add_i8(q4_1, q8_1);
                            let p16_2 = mul_add_i8(q4_2, q8_2);
                            let p_1 = _mm256_madd_epi16(p16_1, s1);
                            let p_2 = _mm256_madd_epi16(p16_2, s2);
                            *sumi1 = _mm256_add_epi32(p_1, *sumi1);
                            *sumi2 = _mm256_add_epi32(p_2, *sumi2);
                        };
                        apply_pair(&mut sumi0a, &mut sumi0b, y0);
                        apply_pair(&mut sumi1a, &mut sumi1b, y1);
                    }

                    acc0 = _mm256_fmadd_ps(
                        _mm256_set1_ps(d_w * y0.d),
                        _mm256_cvtepi32_ps(_mm256_add_epi32(sumi0a, sumi0b)),
                        acc0,
                    );
                    acc1 = _mm256_fmadd_ps(
                        _mm256_set1_ps(d_w * y1.d),
                        _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1a, sumi1b)),
                        acc1,
                    );
                }
            }
            // SAFETY: AVX2/FMA garantidos pelo chamador.
            unsafe {
                $out[2 * pair] = hsum_float_8(acc0);
                $out[2 * pair + 1] = hsum_float_8(acc1);
            }
        }
    }};
}

/// Caminho IQ4_XS × 4×Q8_K usando F16C para converter `d`.
///
/// # Safety
/// Requer CPU com AVX2, FMA e F16C.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq4_xs_q8_k_group4_f16c(row: &[u8], q8: &[&[BlockQ8K]; 4], out: &mut [f32; 4]) {
    iq4_xs_group4_body!(row, q8, out, |ptr: *const u8| read_f16_f16c(ptr));
}

/// Caminho IQ4_XS × 4×Q8_K sem F16C (fallback em software).
///
/// # Safety
/// Requer CPU com AVX2 e FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn iq4_xs_q8_k_group4_scalar_d(row: &[u8], q8: &[&[BlockQ8K]; 4], out: &mut [f32; 4]) {
    iq4_xs_group4_body!(row, q8, out, |ptr: *const u8| read_f16(
        std::slice::from_raw_parts(ptr, 2)
    ));
}
