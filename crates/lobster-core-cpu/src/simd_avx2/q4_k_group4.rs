//! Produto escalar Q4_K × 4×Q8_K com AVX2/FMA (bloqueio de 4 tokens).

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

/// Produto escalar de uma linha Q4_K com 4 ativações Q8_K (mesma linha de peso).
///
/// Decodifica escalas, mínimos e nibbles do bloco de peso uma única vez e os
/// reutiliza para os 4 tokens, reduzindo o custo por token no prefill.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA; `row` precisa ter blocos Q4_K completos e cada
/// `q8[t]` o mesmo número de blocos Q8_K.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn q4_k_q8_k_group4_avx2(row: &[u8], q8: &[&[BlockQ8K]; 4], out: &mut [f32; 4]) {
    // SAFETY: o chamador garante AVX2/FMA e os blocos completos.
    unsafe {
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

        for (block_index, block) in row.chunks_exact(q4_k::BLOCK_BYTES).enumerate() {
            let d_w = read_f16(&block[0..2]);
            let dmin_w = read_f16(&block[2..4]);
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
            let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
                utmp[3] as i32,
                utmp[2] as i32,
                utmp[1] as i32,
                utmp[0] as i32,
            ));
            let mins = _mm256_extracti128_si256::<1>(mins_and_scales);
            let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
            let scales = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(sc128), sc128);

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
            let q8s0 = _mm_hadd_epi16(
                _mm256_castsi256_si128(q8sums0),
                _mm256_extracti128_si256::<1>(q8sums0),
            );
            let q8s1 = _mm_hadd_epi16(
                _mm256_castsi256_si128(q8sums1),
                _mm256_extracti128_si256::<1>(q8sums1),
            );
            let q8s2 = _mm_hadd_epi16(
                _mm256_castsi256_si128(q8sums2),
                _mm256_extracti128_si256::<1>(q8sums2),
            );
            let q8s3 = _mm_hadd_epi16(
                _mm256_castsi256_si128(q8sums3),
                _mm256_extracti128_si256::<1>(q8sums3),
            );
            let m0 = _mm_madd_epi16(mins, q8s0);
            let m1 = _mm_madd_epi16(mins, q8s1);
            let m2 = _mm_madd_epi16(mins, q8s2);
            let m3 = _mm_madd_epi16(mins, q8s3);
            acc_m0 = _mm_fmadd_ps(_mm_set1_ps(-y0.d * dmin_w), _mm_cvtepi32_ps(m0), acc_m0);
            acc_m1 = _mm_fmadd_ps(_mm_set1_ps(-y1.d * dmin_w), _mm_cvtepi32_ps(m1), acc_m1);
            acc_m2 = _mm_fmadd_ps(_mm_set1_ps(-y2.d * dmin_w), _mm_cvtepi32_ps(m2), acc_m2);
            acc_m3 = _mm_fmadd_ps(_mm_set1_ps(-y3.d * dmin_w), _mm_cvtepi32_ps(m3), acc_m3);

            let qs = &block[16..q4_k::BLOCK_BYTES];
            let mut sumi0 = _mm256_setzero_si256();
            let mut sumi1 = _mm256_setzero_si256();
            let mut sumi2 = _mm256_setzero_si256();
            let mut sumi3 = _mm256_setzero_si256();
            for j in 0..4 {
                let scale_l = _mm256_shuffle_epi8(scales, load_scale_shuffle(2 * j));
                let scale_h = _mm256_shuffle_epi8(scales, load_scale_shuffle(2 * j + 1));
                let q4bits = _mm256_loadu_si256(qs.as_ptr().add(j * 32).cast::<__m256i>());
                let q4l = _mm256_and_si256(q4bits, m4);
                let q4h = _mm256_and_si256(_mm256_srli_epi16::<4>(q4bits), m4);

                let q8l0 = _mm256_loadu_si256(y0.qs.as_ptr().add(j * 64).cast::<__m256i>());
                let p16l0 = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l0));
                let q8h0 = _mm256_loadu_si256(y0.qs.as_ptr().add(j * 64 + 32).cast::<__m256i>());
                let p16h0 = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h0));
                sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p16l0, p16h0));

                let q8l1 = _mm256_loadu_si256(y1.qs.as_ptr().add(j * 64).cast::<__m256i>());
                let p16l1 = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l1));
                let q8h1 = _mm256_loadu_si256(y1.qs.as_ptr().add(j * 64 + 32).cast::<__m256i>());
                let p16h1 = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h1));
                sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p16l1, p16h1));

                let q8l2 = _mm256_loadu_si256(y2.qs.as_ptr().add(j * 64).cast::<__m256i>());
                let p16l2 = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l2));
                let q8h2 = _mm256_loadu_si256(y2.qs.as_ptr().add(j * 64 + 32).cast::<__m256i>());
                let p16h2 = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h2));
                sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(p16l2, p16h2));

                let q8l3 = _mm256_loadu_si256(y3.qs.as_ptr().add(j * 64).cast::<__m256i>());
                let p16l3 = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l3));
                let q8h3 = _mm256_loadu_si256(y3.qs.as_ptr().add(j * 64 + 32).cast::<__m256i>());
                let p16h3 = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h3));
                sumi3 = _mm256_add_epi32(sumi3, _mm256_add_epi32(p16l3, p16h3));
            }
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), _mm256_cvtepi32_ps(sumi2), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), _mm256_cvtepi32_ps(sumi3), acc3);
        }

        acc_m0 = _mm_add_ps(acc_m0, _mm_movehl_ps(acc_m0, acc_m0));
        acc_m0 = _mm_add_ss(acc_m0, _mm_movehdup_ps(acc_m0));
        acc_m1 = _mm_add_ps(acc_m1, _mm_movehl_ps(acc_m1, acc_m1));
        acc_m1 = _mm_add_ss(acc_m1, _mm_movehdup_ps(acc_m1));
        acc_m2 = _mm_add_ps(acc_m2, _mm_movehl_ps(acc_m2, acc_m2));
        acc_m2 = _mm_add_ss(acc_m2, _mm_movehdup_ps(acc_m2));
        acc_m3 = _mm_add_ps(acc_m3, _mm_movehl_ps(acc_m3, acc_m3));
        acc_m3 = _mm_add_ss(acc_m3, _mm_movehdup_ps(acc_m3));
        out[0] = hsum_float_8(acc0) + _mm_cvtss_f32(acc_m0);
        out[1] = hsum_float_8(acc1) + _mm_cvtss_f32(acc_m1);
        out[2] = hsum_float_8(acc2) + _mm_cvtss_f32(acc_m2);
        out[3] = hsum_float_8(acc3) + _mm_cvtss_f32(acc_m3);
    }
}
