//! Produto escalar Q6_K × 4×Q8_K com AVX2/FMA (bloqueio de 4 tokens).

use std::arch::x86_64::*;

use lobster_core_quant::q6_k;

use crate::q8k::{BlockQ8K, read_f16};
use crate::simd_avx2::{K6_SHUFFLE, f16c_available, hsum_float_8, read_f16_f16c};

/// Carrega a máscara de shuffle das escalas do grupo `index`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_scale_shuffle(index: usize) -> __m128i {
    // SAFETY: `index < 8`, dentro dos 128 bytes de `K6_SHUFFLE`.
    unsafe {
        let pointer = K6_SHUFFLE.as_ptr().add(index * 16).cast::<__m128i>();
        _mm_loadu_si128(pointer)
    }
}

/// Produto escalar de uma linha Q6_K com 4 ativações Q8_K (mesma linha de peso).
///
/// Decodifica os 6 bits e as escalas de cada quarto do bloco uma única vez e
/// aplica imediatamente aos 4 tokens, reduzindo a pressão de registradores YMM.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA; `row` precisa ter blocos Q6_K completos e cada
/// `q8[t]` o mesmo número de blocos Q8_K.
pub(crate) unsafe fn q6_k_q8_k_group4_avx2(row: &[u8], q8: &[&[BlockQ8K]; 4], out: &mut [f32; 4]) {
    if f16c_available() {
        // SAFETY: `f16c_available()` confirmou AVX2, FMA e F16C em runtime.
        unsafe { q6_k_q8_k_group4_f16c(row, q8, out) };
    } else {
        // SAFETY: o chamador garantiu AVX2 e FMA em runtime.
        unsafe { q6_k_q8_k_group4_scalar_d(row, q8, out) };
    }
}

/// Corpo do produto escalar Q6_K × 4×Q8_K parametrizado pela leitura de `d`.
macro_rules! q6_k_group4_body {
    ($row:expr, $q8:expr, $out:expr, $read_d:expr) => {{
        let m3 = _mm256_set1_epi8(3);
        let m12 = _mm256_set1_epi8(12);
        let m15 = _mm256_set1_epi8(15);
        let m48 = _mm256_set1_epi8(48);
        let m192 = _mm256_set1_epi8(-64);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let blocks = $row.len() / q6_k::BLOCK_BYTES;
        debug_assert!($q8.iter().all(|tokens| tokens.len() >= blocks));
        let row_ptr = $row.as_ptr();

        for b in 0..blocks {
            // SAFETY: `b < blocks`, `block_ptr` tem 210 bytes e cada `q8[t][b]` é válido.
            unsafe {
                let block_ptr = row_ptr.add(b * q6_k::BLOCK_BYTES);
                let d_w = $read_d(block_ptr.add(208));
                let ql = block_ptr;
                let qh = block_ptr.add(128);
                let scales = _mm_loadu_si128(block_ptr.add(192).cast::<__m128i>());
                let scales_16 = _mm256_cvtepi8_epi16(scales);

                let y0 = $q8[0].get_unchecked(b);
                let y1 = $q8[1].get_unchecked(b);
                let y2 = $q8[2].get_unchecked(b);
                let y3 = $q8[3].get_unchecked(b);

                // Inicializa `sumi` já com `-sub` para não segurar `sub0..sub3` vivos.
                let zero = _mm256_setzero_si256();
                let mut sumi0 = _mm256_sub_epi32(
                    zero,
                    _mm256_slli_epi32::<5>(_mm256_madd_epi16(
                        _mm256_loadu_si256(y0.bsums.as_ptr().cast::<__m256i>()),
                        scales_16,
                    )),
                );
                let mut sumi1 = _mm256_sub_epi32(
                    zero,
                    _mm256_slli_epi32::<5>(_mm256_madd_epi16(
                        _mm256_loadu_si256(y1.bsums.as_ptr().cast::<__m256i>()),
                        scales_16,
                    )),
                );
                let mut sumi2 = _mm256_sub_epi32(
                    zero,
                    _mm256_slli_epi32::<5>(_mm256_madd_epi16(
                        _mm256_loadu_si256(y2.bsums.as_ptr().cast::<__m256i>()),
                        scales_16,
                    )),
                );
                let mut sumi3 = _mm256_sub_epi32(
                    zero,
                    _mm256_slli_epi32::<5>(_mm256_madd_epi16(
                        _mm256_loadu_si256(y3.bsums.as_ptr().cast::<__m256i>()),
                        scales_16,
                    )),
                );

                let mut scale_index = 0usize;
                for half in 0..2 {
                    let q4bits1 = _mm256_loadu_si256(ql.add(half * 64).cast::<__m256i>());
                    let q4bits2 = _mm256_loadu_si256(ql.add(half * 64 + 32).cast::<__m256i>());
                    let q4bits_h = _mm256_loadu_si256(qh.add(half * 32).cast::<__m256i>());
                    let q_base = half * 128;

                    let q4_0 = _mm256_or_si256(
                        _mm256_and_si256(q4bits1, m15),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(q4bits_h, m3)),
                    );
                    let q4_1 = _mm256_or_si256(
                        _mm256_and_si256(q4bits2, m15),
                        _mm256_slli_epi16::<2>(_mm256_and_si256(q4bits_h, m12)),
                    );
                    let q4_2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(q4bits1), m15),
                        _mm256_and_si256(q4bits_h, m48),
                    );
                    let q4_3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(q4bits2), m15),
                        _mm256_srli_epi16::<2>(_mm256_and_si256(q4bits_h, m192)),
                    );

                    let add_pair = |sumi: &mut __m256i,
                                    y: &BlockQ8K,
                                    qa: __m256i,
                                    qb: __m256i,
                                    off_a: usize,
                                    off_b: usize,
                                    sidx: usize| {
                        let sa = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(
                            scales,
                            load_scale_shuffle(sidx),
                        ));
                        let sb = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(
                            scales,
                            load_scale_shuffle(sidx + 1),
                        ));
                        let va =
                            _mm256_loadu_si256(y.qs.as_ptr().add(q_base + off_a).cast::<__m256i>());
                        let vb =
                            _mm256_loadu_si256(y.qs.as_ptr().add(q_base + off_b).cast::<__m256i>());
                        let pa = _mm256_madd_epi16(sa, _mm256_maddubs_epi16(qa, va));
                        let pb = _mm256_madd_epi16(sb, _mm256_maddubs_epi16(qb, vb));
                        *sumi = _mm256_add_epi32(*sumi, _mm256_add_epi32(pa, pb));
                    };
                    add_pair(&mut sumi0, y0, q4_0, q4_1, 0, 32, scale_index);
                    add_pair(&mut sumi1, y1, q4_0, q4_1, 0, 32, scale_index);
                    add_pair(&mut sumi2, y2, q4_0, q4_1, 0, 32, scale_index);
                    add_pair(&mut sumi3, y3, q4_0, q4_1, 0, 32, scale_index);
                    add_pair(&mut sumi0, y0, q4_2, q4_3, 64, 96, scale_index + 2);
                    add_pair(&mut sumi1, y1, q4_2, q4_3, 64, 96, scale_index + 2);
                    add_pair(&mut sumi2, y2, q4_2, q4_3, 64, 96, scale_index + 2);
                    add_pair(&mut sumi3, y3, q4_2, q4_3, 64, 96, scale_index + 2);
                    scale_index += 4;
                }
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(y0.d * d_w), _mm256_cvtepi32_ps(sumi0), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(y1.d * d_w), _mm256_cvtepi32_ps(sumi1), acc1);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(y2.d * d_w), _mm256_cvtepi32_ps(sumi2), acc2);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(y3.d * d_w), _mm256_cvtepi32_ps(sumi3), acc3);
            }
        }
        // SAFETY: AVX2/FMA garantidos pelo chamador.
        unsafe {
            $out[0] = hsum_float_8(acc0);
            $out[1] = hsum_float_8(acc1);
            $out[2] = hsum_float_8(acc2);
            $out[3] = hsum_float_8(acc3);
        }
    }};
}

/// Caminho Q6_K × 4×Q8_K usando F16C para converter `d`.
///
/// # Safety
/// Requer CPU com AVX2, FMA e F16C.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q6_k_q8_k_group4_f16c(row: &[u8], q8: &[&[BlockQ8K]; 4], out: &mut [f32; 4]) {
    q6_k_group4_body!(row, q8, out, |ptr: *const u8| read_f16_f16c(ptr));
}

/// Caminho Q6_K × 4×Q8_K sem F16C (fallback de conversão de `d` em software).
///
/// # Safety
/// Requer CPU com AVX2 e FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn q6_k_q8_k_group4_scalar_d(row: &[u8], q8: &[&[BlockQ8K]; 4], out: &mut [f32; 4]) {
    q6_k_group4_body!(row, q8, out, |ptr: *const u8| read_f16(
        std::slice::from_raw_parts(ptr, 2)
    ));
}
