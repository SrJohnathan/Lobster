//! Produto escalar Q6_K × Q8_K com AVX2/FMA.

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

/// Produto escalar de uma linha Q6_K com ativações Q8_K usando AVX2/FMA.
///
/// `row` contém blocos Q6_K completos e `q8` o mesmo número de blocos Q8_K.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA (verificado pelo chamador via `available()`).
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn q6_k_q8_k_avx2(row: &[u8], q8: &[BlockQ8K]) -> f32 {
    // SAFETY: o chamador garante AVX2/FMA; `chunks_exact` e `zip` garantem
    // os limites de `ql`, `qh`, `scales`, `qs` e `bsums`.
    unsafe {
        let m3 = _mm256_set1_epi8(3);
        let m15 = _mm256_set1_epi8(15);
        let mut acc = _mm256_setzero_ps();

        for (block, y) in row.chunks_exact(q6_k::BLOCK_BYTES).zip(q8.iter()) {
            let d = y.d * read_f16(&block[208..210]);
            let ql = &block[0..128];
            let qh = &block[128..192];
            let scales = _mm_loadu_si128(block[192..208].as_ptr().cast::<__m128i>());
            let scales_16 = _mm256_cvtepi8_epi16(scales);
            let q8sums = _mm256_loadu_si256(y.bsums.as_ptr().cast::<__m256i>());
            let q8sclsub = _mm256_slli_epi32::<5>(_mm256_madd_epi16(q8sums, scales_16));

            let mut sumi = _mm256_setzero_si256();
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

                let q8_base = y.qs.as_ptr().add(half * 128);
                let q8_0 = _mm256_loadu_si256(q8_base.cast::<__m256i>());
                let q8_1 = _mm256_loadu_si256(q8_base.add(32).cast::<__m256i>());
                let q8_2 = _mm256_loadu_si256(q8_base.add(64).cast::<__m256i>());
                let q8_3 = _mm256_loadu_si256(q8_base.add(96).cast::<__m256i>());

                let p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
                let p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
                let p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
                let p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

                let scale_0 = _mm_shuffle_epi8(scales, load_scale_shuffle(scale_index));
                let scale_1 = _mm_shuffle_epi8(scales, load_scale_shuffle(scale_index + 1));
                let scale_2 = _mm_shuffle_epi8(scales, load_scale_shuffle(scale_index + 2));
                let scale_3 = _mm_shuffle_epi8(scales, load_scale_shuffle(scale_index + 3));
                scale_index += 4;

                let p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
                let p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
                let p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
                let p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
            }
            sumi = _mm256_sub_epi32(sumi, q8sclsub);
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum_float_8(acc)
    }
}
