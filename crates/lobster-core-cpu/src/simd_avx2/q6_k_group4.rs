//! Produto escalar Q6_K × 4×Q8_K com AVX2/FMA (bloqueio de 4 tokens).

use std::arch::x86_64::*;

use lobster_core_quant::q6_k;

use crate::q8k::{BlockQ8K, read_f16};
use crate::simd_avx2::{K6_SHUFFLE, hsum_float_8};

/// Carrega a máscara de shuffle das escalas do grupo `index`.
#[target_feature(enable = "avx2,fma")]
unsafe fn load_scale_shuffle(index: usize) -> __m128i {
    unsafe {
        let pointer = K6_SHUFFLE.as_ptr().add(index * 16).cast::<__m128i>();
        _mm_loadu_si128(pointer)
    }
}

/// Produto escalar de uma linha Q6_K com 4 ativações Q8_K (mesma linha de peso).
///
/// Decodifica os 6 bits e as escalas do bloco uma única vez e os reutiliza
/// para os 4 tokens.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA; `row` precisa ter blocos Q6_K completos e cada
/// `q8[t]` o mesmo número de blocos Q8_K.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn q6_k_q8_k_group4_avx2(row: &[u8], q8: &[&[BlockQ8K]; 4], out: &mut [f32; 4]) {
    // SAFETY: o chamador garante AVX2/FMA e os blocos completos.
    unsafe {
        let m3 = _mm256_set1_epi8(3);
        let m15 = _mm256_set1_epi8(15);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for (block_index, block) in row.chunks_exact(q6_k::BLOCK_BYTES).enumerate() {
            let d_w = read_f16(&block[208..210]);
            let ql = &block[0..128];
            let qh = &block[128..192];
            let scales = _mm_loadu_si128(block[192..208].as_ptr().cast::<__m128i>());
            let scales_16 = _mm256_cvtepi8_epi16(scales);

            let y0 = &q8[0][block_index];
            let y1 = &q8[1][block_index];
            let y2 = &q8[2][block_index];
            let y3 = &q8[3][block_index];
            let d0 = y0.d * d_w;
            let d1 = y1.d * d_w;
            let d2 = y2.d * d_w;
            let d3 = y3.d * d_w;

            let q8sums0 = _mm256_loadu_si256(y0.bsums.as_ptr().cast::<__m256i>());
            let q8sums1 = _mm256_loadu_si256(y1.bsums.as_ptr().cast::<__m256i>());
            let q8sums2 = _mm256_loadu_si256(y2.bsums.as_ptr().cast::<__m256i>());
            let q8sums3 = _mm256_loadu_si256(y3.bsums.as_ptr().cast::<__m256i>());
            let sub0 = _mm256_slli_epi32::<5>(_mm256_madd_epi16(q8sums0, scales_16));
            let sub1 = _mm256_slli_epi32::<5>(_mm256_madd_epi16(q8sums1, scales_16));
            let sub2 = _mm256_slli_epi32::<5>(_mm256_madd_epi16(q8sums2, scales_16));
            let sub3 = _mm256_slli_epi32::<5>(_mm256_madd_epi16(q8sums3, scales_16));

            let mut sumi0 = _mm256_setzero_si256();
            let mut sumi1 = _mm256_setzero_si256();
            let mut sumi2 = _mm256_setzero_si256();
            let mut sumi3 = _mm256_setzero_si256();
            let mut scale_index = 0usize;
            for half in 0..2 {
                let q4bits1 = _mm256_loadu_si256(ql.as_ptr().add(half * 64).cast::<__m256i>());
                let q4bits2 = _mm256_loadu_si256(ql.as_ptr().add(half * 64 + 32).cast::<__m256i>());
                let q4bits_h = _mm256_loadu_si256(qh.as_ptr().add(half * 32).cast::<__m256i>());
                let q4h_0 = _mm256_slli_epi16::<4>(_mm256_and_si256(q4bits_h, m3));
                let q4h_1 =
                    _mm256_slli_epi16::<2>(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(12)));
                let q4h_2 = _mm256_and_si256(q4bits_h, _mm256_set1_epi8(48));
                let q4h_3 =
                    _mm256_srli_epi16::<2>(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(-64)));
                let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
                let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
                let q4_2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(q4bits1), m15),
                    q4h_2,
                );
                let q4_3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(q4bits2), m15),
                    q4h_3,
                );

                let scale_0 =
                    _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, load_scale_shuffle(scale_index)));
                let scale_1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(
                    scales,
                    load_scale_shuffle(scale_index + 1),
                ));
                let scale_2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(
                    scales,
                    load_scale_shuffle(scale_index + 2),
                ));
                let scale_3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(
                    scales,
                    load_scale_shuffle(scale_index + 3),
                ));
                scale_index += 4;

                let p0 = |y: &BlockQ8K| -> __m256i {
                    let base = y.qs.as_ptr().add(half * 128);
                    let q8_0 = _mm256_loadu_si256(base.cast::<__m256i>());
                    let q8_1 = _mm256_loadu_si256(base.add(32).cast::<__m256i>());
                    let q8_2 = _mm256_loadu_si256(base.add(64).cast::<__m256i>());
                    let q8_3 = _mm256_loadu_si256(base.add(96).cast::<__m256i>());
                    let p16_0 = _mm256_madd_epi16(scale_0, _mm256_maddubs_epi16(q4_0, q8_0));
                    let p16_1 = _mm256_madd_epi16(scale_1, _mm256_maddubs_epi16(q4_1, q8_1));
                    let p16_2 = _mm256_madd_epi16(scale_2, _mm256_maddubs_epi16(q4_2, q8_2));
                    let p16_3 = _mm256_madd_epi16(scale_3, _mm256_maddubs_epi16(q4_3, q8_3));
                    _mm256_add_epi32(
                        _mm256_add_epi32(p16_0, p16_1),
                        _mm256_add_epi32(p16_2, p16_3),
                    )
                };
                sumi0 = _mm256_add_epi32(sumi0, p0(y0));
                sumi1 = _mm256_add_epi32(sumi1, p0(y1));
                sumi2 = _mm256_add_epi32(sumi2, p0(y2));
                sumi3 = _mm256_add_epi32(sumi3, p0(y3));
            }
            sumi0 = _mm256_sub_epi32(sumi0, sub0);
            sumi1 = _mm256_sub_epi32(sumi1, sub1);
            sumi2 = _mm256_sub_epi32(sumi2, sub2);
            sumi3 = _mm256_sub_epi32(sumi3, sub3);
            acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&d0), _mm256_cvtepi32_ps(sumi0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&d1), _mm256_cvtepi32_ps(sumi1), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&d2), _mm256_cvtepi32_ps(sumi2), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&d3), _mm256_cvtepi32_ps(sumi3), acc3);
        }
        out[0] = hsum_float_8(acc0);
        out[1] = hsum_float_8(acc1);
        out[2] = hsum_float_8(acc2);
        out[3] = hsum_float_8(acc3);
    }
}
