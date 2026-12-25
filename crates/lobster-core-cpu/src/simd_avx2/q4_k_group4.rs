//! Produto escalar Q4_K × 4×Q8_K com AVX2/FMA (bloqueio de 4 tokens).

use std::arch::x86_64::*;

use lobster_core_quant::q4_k;

use crate::q8k::{BlockQ8K, read_f16};
use crate::simd_avx2::{K4_SHUFFLE, f16c_available, hsum_float_8, read_f16_f16c};

/// Carrega a máscara de shuffle das escalas do par `index`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_scale_shuffle(index: usize) -> __m256i {
    // SAFETY: `index < 8`, dentro dos 256 bytes de `K4_SHUFFLE`.
    unsafe {
        let pointer = K4_SHUFFLE.as_ptr().add(index * 32).cast::<__m256i>();
        _mm256_loadu_si256(pointer)
    }
}

/// Produto escalar de uma linha Q4_K com 4 ativações Q8_K (mesma linha de peso).
///
/// Decodifica escalas, mínimos e nibbles do bloco de peso uma única vez e os
/// reutiliza para os 4 tokens, reduzindo o custo por token no prefill.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA; `row` precisa ter blocos Q4_K completos e cada
/// `q8[t]` o mesmo número de blocos Q8_K.
pub(crate) unsafe fn q4_k_q8_k_group4_avx2(row: &[u8], q8: &[&[BlockQ8K]; 4], out: &mut [f32; 4]) {
    if f16c_available() {
        // SAFETY: `f16c_available()` confirmou AVX2, FMA e F16C em runtime.
        unsafe { q4_k_q8_k_group4_f16c(row, q8, out) };
    } else {
        // SAFETY: o chamador garantiu AVX2 e FMA em runtime.
        unsafe { q4_k_q8_k_group4_scalar_d(row, q8, out) };
    }
}

/// Corpo do produto escalar Q4_K × 4×Q8_K parametrizado pela leitura de `d`/`dmin`.
macro_rules! q4_k_group4_body {
    ($row:expr, $q8:expr, $out:expr, $read_d:expr) => {{
        const KMASK1: u32 = 0x3f3f_3f3f;
        const KMASK2: u32 = 0x0f0f_0f0f;
        const KMASK3: u32 = 0x0303_0303;
        let m4 = _mm256_set1_epi8(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut acc_m0 = _mm_setzero_ps();
        let mut acc_m1 = _mm_setzero_ps();
        let mut acc_m2 = _mm_setzero_ps();
        let mut acc_m3 = _mm_setzero_ps();
        let blocks = $row.len() / q4_k::BLOCK_BYTES;
        debug_assert!($q8.iter().all(|tokens| tokens.len() >= blocks));
        let row_ptr = $row.as_ptr();

        for b in 0..blocks {
            // SAFETY: `b < blocks`, `block_ptr` tem 144 bytes e cada `q8[t][b]` é válido.
            unsafe {
                let block_ptr = row_ptr.add(b * q4_k::BLOCK_BYTES);
                let d_w = $read_d(block_ptr);
                let dmin_w = $read_d(block_ptr.add(2));
                let w0 = u32::from_le(block_ptr.add(4).cast::<u32>().read_unaligned());
                let w1 = u32::from_le(block_ptr.add(8).cast::<u32>().read_unaligned());
                let w2 = u32::from_le(block_ptr.add(12).cast::<u32>().read_unaligned());
                let u3 = ((w2 >> 4) & KMASK2) | (((w1 >> 6) & KMASK3) << 4);
                let u2 = w1 & KMASK1;
                let u1 = (w2 & KMASK2) | (((w0 >> 6) & KMASK3) << 4);
                let u0 = w0 & KMASK1;
                let mins_and_scales =
                    _mm256_cvtepu8_epi16(_mm_set_epi32(u3 as i32, u2 as i32, u1 as i32, u0 as i32));
                let mins = _mm256_extracti128_si256::<1>(mins_and_scales);
                let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
                let scales = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(sc128), sc128);

                let y0 = $q8[0].get_unchecked(b);
                let y1 = $q8[1].get_unchecked(b);
                let y2 = $q8[2].get_unchecked(b);
                let y3 = $q8[3].get_unchecked(b);

                let accum_min = |y: &BlockQ8K, acc_m: &mut __m128| {
                    let q8sums = _mm256_loadu_si256(y.bsums.as_ptr().cast::<__m256i>());
                    let q8s = _mm_hadd_epi16(
                        _mm256_castsi256_si128(q8sums),
                        _mm256_extracti128_si256::<1>(q8sums),
                    );
                    let m = _mm_madd_epi16(mins, q8s);
                    *acc_m = _mm_fmadd_ps(_mm_set1_ps(-y.d * dmin_w), _mm_cvtepi32_ps(m), *acc_m);
                };
                accum_min(y0, &mut acc_m0);
                accum_min(y1, &mut acc_m1);
                accum_min(y2, &mut acc_m2);
                accum_min(y3, &mut acc_m3);

                let qs = block_ptr.add(16);
                let mut sumi0 = _mm256_setzero_si256();
                let mut sumi1 = _mm256_setzero_si256();
                let mut sumi2 = _mm256_setzero_si256();
                let mut sumi3 = _mm256_setzero_si256();
                for j in 0..4 {
                    let scale_l = _mm256_shuffle_epi8(scales, load_scale_shuffle(2 * j));
                    let scale_h = _mm256_shuffle_epi8(scales, load_scale_shuffle(2 * j + 1));
                    let q4bits = _mm256_loadu_si256(qs.add(j * 32).cast::<__m256i>());
                    let q4l = _mm256_and_si256(q4bits, m4);
                    let q4h = _mm256_and_si256(_mm256_srli_epi16::<4>(q4bits), m4);
                    let off = j * 64;

                    let mut apply_half = |q4: __m256i, sc: __m256i, q_off: usize| {
                        sumi0 = _mm256_add_epi32(
                            sumi0,
                            _mm256_madd_epi16(
                                sc,
                                _mm256_maddubs_epi16(
                                    q4,
                                    _mm256_loadu_si256(y0.qs.as_ptr().add(q_off).cast::<__m256i>()),
                                ),
                            ),
                        );
                        sumi1 = _mm256_add_epi32(
                            sumi1,
                            _mm256_madd_epi16(
                                sc,
                                _mm256_maddubs_epi16(
                                    q4,
                                    _mm256_loadu_si256(y1.qs.as_ptr().add(q_off).cast::<__m256i>()),
                                ),
                            ),
                        );
                        sumi2 = _mm256_add_epi32(
                            sumi2,
                            _mm256_madd_epi16(
                                sc,
                                _mm256_maddubs_epi16(
                                    q4,
                                    _mm256_loadu_si256(y2.qs.as_ptr().add(q_off).cast::<__m256i>()),
                                ),
                            ),
                        );
                        sumi3 = _mm256_add_epi32(
                            sumi3,
                            _mm256_madd_epi16(
                                sc,
                                _mm256_maddubs_epi16(
                                    q4,
                                    _mm256_loadu_si256(y3.qs.as_ptr().add(q_off).cast::<__m256i>()),
                                ),
                            ),
                        );
                    };
                    apply_half(q4l, scale_l, off);
                    apply_half(q4h, scale_h, off + 32);
                }
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(y0.d * d_w), _mm256_cvtepi32_ps(sumi0), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(y1.d * d_w), _mm256_cvtepi32_ps(sumi1), acc1);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(y2.d * d_w), _mm256_cvtepi32_ps(sumi2), acc2);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(y3.d * d_w), _mm256_cvtepi32_ps(sumi3), acc3);
            }
        }
        // SAFETY: AVX2/FMA garantidos pelo chamador.
        unsafe {
            let hsum_min = |mut m: __m128| {
                m = _mm_add_ps(m, _mm_movehl_ps(m, m));
                m = _mm_add_ss(m, _mm_movehdup_ps(m));
                _mm_cvtss_f32(m)
            };
            $out[0] = hsum_float_8(acc0) + hsum_min(acc_m0);
            $out[1] = hsum_float_8(acc1) + hsum_min(acc_m1);
            $out[2] = hsum_float_8(acc2) + hsum_min(acc_m2);
            $out[3] = hsum_float_8(acc3) + hsum_min(acc_m3);
        }
    }};
}

/// Caminho Q4_K × 4×Q8_K usando F16C para converter `d` e `dmin`.
///
/// # Safety
/// Requer CPU com AVX2, FMA e F16C.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_k_q8_k_group4_f16c(row: &[u8], q8: &[&[BlockQ8K]; 4], out: &mut [f32; 4]) {
    q4_k_group4_body!(row, q8, out, |ptr: *const u8| read_f16_f16c(ptr));
}

/// Caminho Q4_K × 4×Q8_K sem F16C (fallback em software).
///
/// # Safety
/// Requer CPU com AVX2 e FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_k_q8_k_group4_scalar_d(row: &[u8], q8: &[&[BlockQ8K]; 4], out: &mut [f32; 4]) {
    q4_k_group4_body!(row, q8, out, |ptr: *const u8| read_f16(
        std::slice::from_raw_parts(ptr, 2)
    ));
}
