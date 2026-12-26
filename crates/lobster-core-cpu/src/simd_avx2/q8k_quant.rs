//! Quantização AVX2/FMA de ativações em blocos Q8_K.
//!
//! Mantém a mesma aritmética de arredondamento da referência escalar
//! (`quantize_block_scalar`) para que os kernels K-quant produzam os mesmos
//! blocos em CPUs com e sem AVX2. Entradas não finitas ou empates exatos de
//! máximo absoluto com sinais opostos caem na referência escalar.

use std::arch::x86_64::*;

use crate::q8k::{BlockQ8K, quantize_block_scalar};

/// Quantiza 256 ativações em um bloco Q8_K usando AVX2/FMA.
///
/// # Safety
/// Requer CPU com AVX2 e FMA (verificado pelo chamador); `chunk.len() == 256`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn quantize_block_avx2(chunk: &[f32]) -> BlockQ8K {
    debug_assert_eq!(chunk.len(), 256);
    // SAFETY: `chunk` tem 256 elementos; todas as leituras ficam em 0..256.
    unsafe {
        let ptr = chunk.as_ptr();
        let max_finite = _mm256_set1_ps(f32::MAX);
        let sign_mask = _mm256_set1_ps(-0.0);
        let mut max_pos_v = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut min_neg_v = _mm256_set1_ps(f32::INFINITY);
        let mut all_finite = true;
        let mut i = 0usize;
        while i < 256 {
            let v = _mm256_loadu_ps(ptr.add(i));
            let abs = _mm256_andnot_ps(sign_mask, v);
            let finite = _mm256_cmp_ps::<_CMP_LE_OQ>(abs, max_finite);
            if _mm256_movemask_ps(finite) != 0xFF {
                all_finite = false;
            }
            max_pos_v = _mm256_max_ps(max_pos_v, v);
            min_neg_v = _mm256_min_ps(min_neg_v, v);
            i += 8;
        }
        if !all_finite {
            return quantize_block_scalar(chunk);
        }
        let mut pos_lanes = [0.0f32; 8];
        let mut neg_lanes = [0.0f32; 8];
        _mm256_storeu_ps(pos_lanes.as_mut_ptr(), max_pos_v);
        _mm256_storeu_ps(neg_lanes.as_mut_ptr(), min_neg_v);
        let mut max_pos = f32::NEG_INFINITY;
        let mut min_neg = f32::INFINITY;
        for lane in 0..8 {
            max_pos = max_pos.max(pos_lanes[lane]);
            min_neg = min_neg.min(neg_lanes[lane]);
        }
        let pos_abs = max_pos.max(0.0);
        let neg_abs = (-min_neg).max(0.0);
        let amax = pos_abs.max(neg_abs);
        if amax == 0.0 {
            return BlockQ8K {
                d: 0.0,
                qs: [0; 256],
                bsums: [0; 16],
            };
        }
        if pos_abs == neg_abs {
            // Empate entre +amax e -amax: a ordem de varredura decide o sinal.
            return quantize_block_scalar(chunk);
        }
        let max = if pos_abs > neg_abs { max_pos } else { min_neg };
        let iscale = -127.0f32 / max;
        let mut block = BlockQ8K {
            d: 0.0,
            qs: [0; 256],
            bsums: [0; 16],
        };
        let iscale_v = _mm256_set1_ps(iscale);
        let half = _mm256_set1_ps(0.5);
        let lo = _mm256_set1_epi32(-127);
        let hi = _mm256_set1_epi32(127);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let qs_ptr = block.qs.as_mut_ptr();
        let mut chunk_index = 0usize;
        while chunk_index < 8 {
            let base = chunk_index * 32;
            let v = [
                _mm256_loadu_ps(ptr.add(base)),
                _mm256_loadu_ps(ptr.add(base + 8)),
                _mm256_loadu_ps(ptr.add(base + 16)),
                _mm256_loadu_ps(ptr.add(base + 24)),
            ];
            let mut q = [_mm256_setzero_si256(); 4];
            for (slot, vector) in q.iter_mut().zip(v.iter()) {
                let scaled = _mm256_mul_ps(iscale_v, *vector);
                let signed_half = _mm256_or_ps(_mm256_and_ps(scaled, sign_mask), half);
                let rounded = _mm256_cvttps_epi32(_mm256_add_ps(scaled, signed_half));
                *slot = _mm256_min_epi32(_mm256_max_epi32(rounded, lo), hi);
            }
            let s0 = _mm256_add_epi32(q[0], q[1]);
            let s1 = _mm256_add_epi32(q[2], q[3]);
            block.bsums[chunk_index * 2] = hsum_i32_8(s0) as i16;
            block.bsums[chunk_index * 2 + 1] = hsum_i32_8(s1) as i16;
            let ab = _mm256_packs_epi32(q[0], q[1]);
            let cd = _mm256_packs_epi32(q[2], q[3]);
            let bytes = _mm256_packs_epi16(ab, cd);
            let ordered = _mm256_permutevar8x32_epi32(bytes, perm);
            _mm256_storeu_si256(qs_ptr.add(base).cast::<__m256i>(), ordered);
            chunk_index += 1;
        }
        block.d = 1.0 / iscale;
        block
    }
}

/// Soma os oito inteiros i32 de um vetor AVX2.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn hsum_i32_8(value: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(value);
    let hi = _mm256_extracti128_si256::<1>(value);
    let sum = _mm_add_epi32(lo, hi);
    let sum = _mm_hadd_epi32(sum, sum);
    let sum = _mm_hadd_epi32(sum, sum);
    _mm_cvtsi128_si32(sum)
}
