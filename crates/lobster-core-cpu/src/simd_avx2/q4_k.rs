//! Produto escalar Q4_K × Q8_K com AVX2/FMA.

use std::arch::x86_64::*;

use lobster_core_quant::q4_k;

use crate::q8k::{BlockQ8K, read_f16};
use crate::simd_avx2::{K4_SHUFFLE, hsum_float_8};

/// Carrega a máscara de shuffle das escalas do par `index`.
#[target_feature(enable = "avx2,fma")]
unsafe fn load_scale_shuffle(index: usize) -> __m256i {
    unsafe {
        let pointer = K4_SHUFFLE.as_ptr().add(index * 32).cast::<__m256i>();
        _mm256_loadu_si256(pointer)
    }
}

/// Produto escalar de uma linha Q4_K com ativações Q8_K usando AVX2/FMA.
///
/// `row` contém blocos Q4_K completos e `q8` o mesmo número de blocos Q8_K.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA (verificado pelo chamador via `available()`).
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn q4_k_q8_k_avx2(row: &[u8], q8: &[BlockQ8K]) -> f32 {
    // SAFETY: o chamador garante AVX2/FMA; `chunks_exact` e `zip` garantem
    // os limites de `qs`, `bsums` e dos ponteiros usados em `loadu`.
    unsafe {
        const KMASK1: u32 = 0x3f3f_3f3f;
        const KMASK2: u32 = 0x0f0f_0f0f;
        const KMASK3: u32 = 0x0303_0303;
        let m4 = _mm256_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        let mut acc_m = _mm_setzero_ps();

        for (block, y) in row.chunks_exact(q4_k::BLOCK_BYTES).zip(q8.iter()) {
            let d = y.d * read_f16(&block[0..2]);
            let dmin = -y.d * read_f16(&block[2..4]);

            let mut utmp = [
                u32::from_le_bytes([block[4], block[5], block[6], block[7]]),
                u32::from_le_bytes([block[8], block[9], block[10], block[11]]),
                u32::from_le_bytes([block[12], block[13], block[14], block[15]]),
                0u32,
            ];
            utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
            let uaux = utmp[1] & KMASK1;
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[2] = uaux;
            utmp[0] &= KMASK1;

            let qs = &block[16..q4_k::BLOCK_BYTES];
            let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
                utmp[3] as i32,
                utmp[2] as i32,
                utmp[1] as i32,
                utmp[0] as i32,
            ));

            let q8sums = _mm256_loadu_si256(y.bsums.as_ptr().cast::<__m256i>());
            let q8s = _mm_hadd_epi16(
                _mm256_extracti128_si256::<0>(q8sums),
                _mm256_extracti128_si256::<1>(q8sums),
            );
            let prod = _mm_madd_epi16(_mm256_extracti128_si256::<1>(mins_and_scales), q8s);
            acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

            let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
            let scales = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(sc128), sc128);

            let mut sumi = _mm256_setzero_si256();
            for j in 0..4 {
                let scale_l = _mm256_shuffle_epi8(scales, load_scale_shuffle(2 * j));
                let scale_h = _mm256_shuffle_epi8(scales, load_scale_shuffle(2 * j + 1));

                let q4bits = _mm256_loadu_si256(qs.as_ptr().add(j * 32).cast::<__m256i>());
                let q4l = _mm256_and_si256(q4bits, m4);
                let q4h = _mm256_and_si256(_mm256_srli_epi16::<4>(q4bits), m4);

                let q8l = _mm256_loadu_si256(y.qs.as_ptr().add(j * 64).cast::<__m256i>());
                let p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));

                let q8h = _mm256_loadu_si256(y.qs.as_ptr().add(j * 64 + 32).cast::<__m256i>());
                let p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));

                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }

        acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
        acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
        hsum_float_8(acc) + _mm_cvtss_f32(acc_m)
    }
}
