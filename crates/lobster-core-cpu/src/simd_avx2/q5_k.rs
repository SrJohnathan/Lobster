//! Produto escalar Q5_K × Q8_K com AVX2/FMA.

use std::arch::x86_64::*;

use lobster_core_quant::q5_k;

use crate::q8k::{BlockQ8K, read_f16};
use crate::simd_avx2::{K4_SHUFFLE, hsum_float_8};

/// Carrega a máscara de shuffle das escalas do par `index`.
#[target_feature(enable = "avx2,fma")]
unsafe fn load_scale_shuffle(index: usize) -> __m256i {
    // SAFETY: `K4_SHUFFLE` tem 8 linhas de 32 bytes e `index` é 0..8 nos usos.
    unsafe {
        let pointer = K4_SHUFFLE.as_ptr().add(index * 32).cast::<__m256i>();
        _mm256_loadu_si256(pointer)
    }
}

/// Produto escalar de uma linha Q5_K com ativações Q8_K usando AVX2/FMA.
///
/// `row` contém blocos Q5_K completos e `q8` o mesmo número de blocos Q8_K.
///
/// O quinto bit de cada quant fica em `qh[lane]`, na posição `sub` (0..8). Em
/// vez do deslocamento com imediato variável do llama.cpp, cada sub-bloco usa
/// `srl_epi16` com contagem em vetor, o que aceita `sub` como valor de runtime.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA (verificado pelo chamador via `available()`).
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn q5_k_q8_k_avx2(row: &[u8], q8: &[BlockQ8K]) -> f32 {
    // SAFETY: o chamador garante AVX2/FMA; `chunks_exact` e `zip` garantem os
    // limites de `qs`, `qh`, `bsums` e dos ponteiros usados em `loadu`.
    unsafe {
        const KMASK1: u32 = 0x3f3f_3f3f;
        const KMASK2: u32 = 0x0f0f_0f0f;
        const KMASK3: u32 = 0x0303_0303;
        let m4 = _mm256_set1_epi8(0x0F);
        let m1 = _mm256_set1_epi8(1);
        let mzero = _mm_setzero_si128();
        let mut acc = _mm256_setzero_ps();
        let mut summs = 0.0f32;

        for (block, y) in row.chunks_exact(q5_k::BLOCK_BYTES).zip(q8.iter()) {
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

            let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
                utmp[3] as i32,
                utmp[2] as i32,
                utmp[1] as i32,
                utmp[0] as i32,
            ));

            // Soma dos mínimos: `bsums` do Q8_K tem 16 i16; o par por sub-bloco
            // é somado e multiplicado pelos 8 mínimos de 6 bits.
            let q8sums = _mm256_loadu_si256(y.bsums.as_ptr().cast::<__m256i>());
            let q8s = _mm_hadd_epi16(
                _mm256_extracti128_si256::<0>(q8sums),
                _mm256_extracti128_si256::<1>(q8sums),
            );
            let prod = _mm_madd_epi16(_mm256_extracti128_si256::<1>(mins_and_scales), q8s);
            let hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs += dmin * _mm_cvtsi128_si32(hsum) as f32;

            let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
            let scales = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(sc128), sc128);

            let hbits = _mm256_loadu_si256(block.as_ptr().add(16).cast::<__m256i>());
            let qs = &block[48..q5_k::BLOCK_BYTES];
            let mut sumi = _mm256_setzero_si256();

            for j in 0..4 {
                let sub_low = 2 * j;
                let sub_high = sub_low + 1;
                let scale_low = _mm256_shuffle_epi8(scales, load_scale_shuffle(sub_low));
                let scale_high = _mm256_shuffle_epi8(scales, load_scale_shuffle(sub_high));

                let q5bits = _mm256_loadu_si256(qs.as_ptr().add(j * 32).cast::<__m256i>());

                // Quatro bits baixos: nibble do byte; quinto bit: `qh` na
                // posição `sub` de cada byte, movido para o bit 4.
                let low_low = _mm256_and_si256(q5bits, m4);
                let mask_low = _mm256_set1_epi8(1i8 << sub_low);
                let bit_low = _mm256_and_si256(
                    _mm256_srl_epi16(
                        _mm256_and_si256(hbits, mask_low),
                        _mm_cvtsi32_si128(sub_low as i32),
                    ),
                    m1,
                );
                let q5_low = _mm256_add_epi8(low_low, _mm256_slli_epi16::<4>(bit_low));

                let low_high = _mm256_and_si256(_mm256_srli_epi16::<4>(q5bits), m4);
                let mask_high = _mm256_set1_epi8(1i8 << sub_high);
                let bit_high = _mm256_and_si256(
                    _mm256_srl_epi16(
                        _mm256_and_si256(hbits, mask_high),
                        _mm_cvtsi32_si128(sub_high as i32),
                    ),
                    m1,
                );
                let q5_high = _mm256_add_epi8(low_high, _mm256_slli_epi16::<4>(bit_high));

                let q8_low = _mm256_loadu_si256(y.qs.as_ptr().add(j * 64).cast::<__m256i>());
                let q8_high = _mm256_loadu_si256(y.qs.as_ptr().add(j * 64 + 32).cast::<__m256i>());

                let p16_low = _mm256_madd_epi16(scale_low, _mm256_maddubs_epi16(q5_low, q8_low));
                let p16_high =
                    _mm256_madd_epi16(scale_high, _mm256_maddubs_epi16(q5_high, q8_high));

                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_low, p16_high));
            }

            let vd = _mm256_set1_ps(d);
            acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
        }

        hsum_float_8(acc) + summs
    }
}
