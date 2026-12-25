//! GEMM de 4 tokens sobre o repack Q8_0 8×8 (AVX-VNNI e AVX2/FMA).
//!
//! Cada `PackedBlock` contém 8 linhas × 32 colunas em 8 partes de 32 bytes
//! (8 linhas × 4 colunas). Para cada parte, a ativação de 4 colunas é
//! repetida nas oito linhas e multiplicada pelos pesos; o resultado são oito
//! somas parciais (uma por linha) acumuladas em inteiro e escaladas por
//! `escala_linha * d_ativação` no fim de cada bloco.
//!
//! O caminho AVX-VNNI usa `vpdpbusd` com pesos deslocados por `+128`
//! (`w ^ 0x80` interpretado como u8) e ativação em `-127..=127`; a correção
//! `-128 * soma(qs)` é exata em i32 porque a ativação é a mesma para as oito
//! linhas. O fallback AVX2 usa `abs`/`sign`/`maddubs`, que nunca transborda
//! para ativações nesse intervalo.

use std::arch::x86_64::*;

use super::Block;
use super::repack::PackedBlock;
use crate::simd_avx2::dpbusd;

/// Executa 8 linhas × 4 tokens, escolhendo AVX-VNNI quando disponível.
///
/// # Safety
///
/// Requer AVX2, FMA e F16C; `blocks` tem um bloco por bloco de coluna e cada
/// `x[t]` o mesmo número de blocos.
pub(super) unsafe fn run(blocks: &[PackedBlock], x: [&[Block]; 4], out: &mut [[f32; 8]; 4]) {
    if super::vnni_enabled() {
        // SAFETY: VNNI, AVX2, FMA e F16C foram detectados em runtime.
        unsafe { gemm4_vnni(blocks, x, out) };
    } else {
        // SAFETY: AVX2, FMA e F16C são garantidos pelo repack.
        unsafe { gemm4_avx2(blocks, x, out) };
    }
}

/// Repete os 4 bytes de ativação em todos os oito dwords do vetor.
///
/// # Safety
///
/// Requer AVX2 e `ptr` legível por 4 bytes.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn broadcast4(ptr: *const i8) -> __m256i {
    // SAFETY: o chamador garante 4 bytes válidos (parte de `Block::qs`).
    let value = unsafe { ptr.cast::<i32>().read_unaligned() };
    _mm256_set1_epi32(value)
}

/// GEMM 8×4 com AVX-VNNI: 8 partes × 4 tokens por bloco de 32 colunas.
///
/// # Safety
/// Requer AVX2, FMA, F16C e AVX-VNNI; dimensões garantidas pelo chamador.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm4_vnni(blocks: &[PackedBlock], x: [&[Block]; 4], out: &mut [[f32; 8]; 4]) {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let sign_bit = _mm256_set1_epi8(-128);
    let (x0, x1, x2, x3) = (x[0], x[1], x[2], x[3]);
    debug_assert!(x.iter().all(|tokens| tokens.len() >= blocks.len()));
    for (index, w) in blocks.iter().enumerate() {
        // SAFETY: `index < blocks.len()` e todas as ativações têm blocos suficientes.
        let (y0, y1, y2, y3) = unsafe {
            (
                x0.get_unchecked(index),
                x1.get_unchecked(index),
                x2.get_unchecked(index),
                x3.get_unchecked(index),
            )
        };
        let mut int0 = _mm256_setzero_si256();
        let mut int1 = _mm256_setzero_si256();
        let mut int2 = _mm256_setzero_si256();
        let mut int3 = _mm256_setzero_si256();
        for part in 0..8 {
            // SAFETY: `quants` tem 256 bytes (8 partes de 32) e `qs` 32 bytes.
            unsafe {
                let weights = _mm256_loadu_si256(w.quants.as_ptr().add(part * 32).cast());
                let shifted = _mm256_xor_si256(weights, sign_bit);
                int0 = dpbusd(int0, shifted, broadcast4(y0.qs.as_ptr().add(part * 4)));
                int1 = dpbusd(int1, shifted, broadcast4(y1.qs.as_ptr().add(part * 4)));
                int2 = dpbusd(int2, shifted, broadcast4(y2.qs.as_ptr().add(part * 4)));
                int3 = dpbusd(int3, shifted, broadcast4(y3.qs.as_ptr().add(part * 4)));
            }
        }
        // SAFETY: `scales` tem 8 u16 (16 bytes) alinhados a 2 bytes.
        let scales = unsafe { _mm256_cvtph_ps(_mm_loadu_si128(w.scales.as_ptr().cast())) };
        // As somas `qs` e os inteiros cabem em i32 e em f32 exato.
        let int0 = _mm256_sub_epi32(int0, _mm256_set1_epi32(128 * y0.sum));
        let int1 = _mm256_sub_epi32(int1, _mm256_set1_epi32(128 * y1.sum));
        let int2 = _mm256_sub_epi32(int2, _mm256_set1_epi32(128 * y2.sum));
        let int3 = _mm256_sub_epi32(int3, _mm256_set1_epi32(128 * y3.sum));
        acc0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(int0),
            _mm256_mul_ps(scales, _mm256_set1_ps(y0.d)),
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(int1),
            _mm256_mul_ps(scales, _mm256_set1_ps(y1.d)),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(int2),
            _mm256_mul_ps(scales, _mm256_set1_ps(y2.d)),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(int3),
            _mm256_mul_ps(scales, _mm256_set1_ps(y3.d)),
            acc3,
        );
    }
    // Cada `out[t]` tem oito floats contíguos.
    // SAFETY: `out` tem quatro arrays de oito floats contíguos.
    unsafe {
        _mm256_storeu_ps(out[0].as_mut_ptr(), acc0);
        _mm256_storeu_ps(out[1].as_mut_ptr(), acc1);
        _mm256_storeu_ps(out[2].as_mut_ptr(), acc2);
        _mm256_storeu_ps(out[3].as_mut_ptr(), acc3);
    }
}

/// GEMM 8×4 com AVX2/FMA (sem VNNI), usando `abs`/`sign`/`maddubs`.
///
/// # Safety
/// Requer AVX2, FMA e F16C; dimensões garantidas pelo chamador.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm4_avx2(blocks: &[PackedBlock], x: [&[Block]; 4], out: &mut [[f32; 8]; 4]) {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let ones = _mm256_set1_epi16(1);
    let (x0, x1, x2, x3) = (x[0], x[1], x[2], x[3]);
    debug_assert!(x.iter().all(|tokens| tokens.len() >= blocks.len()));
    for (index, w) in blocks.iter().enumerate() {
        // SAFETY: `index < blocks.len()` e todas as ativações têm blocos suficientes.
        let (y0, y1, y2, y3) = unsafe {
            (
                x0.get_unchecked(index),
                x1.get_unchecked(index),
                x2.get_unchecked(index),
                x3.get_unchecked(index),
            )
        };
        let mut int0 = _mm256_setzero_si256();
        let mut int1 = _mm256_setzero_si256();
        let mut int2 = _mm256_setzero_si256();
        let mut int3 = _mm256_setzero_si256();
        for part in 0..8 {
            // SAFETY: `quants` tem 256 bytes (8 partes de 32) e `qs` 32 bytes.
            unsafe {
                let weights = _mm256_loadu_si256(w.quants.as_ptr().add(part * 32).cast());
                let magnitude = _mm256_abs_epi8(weights);
                let offset = part * 4;
                int0 = _mm256_add_epi32(
                    int0,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            magnitude,
                            _mm256_sign_epi8(broadcast4(y0.qs.as_ptr().add(offset)), weights),
                        ),
                        ones,
                    ),
                );
                int1 = _mm256_add_epi32(
                    int1,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            magnitude,
                            _mm256_sign_epi8(broadcast4(y1.qs.as_ptr().add(offset)), weights),
                        ),
                        ones,
                    ),
                );
                int2 = _mm256_add_epi32(
                    int2,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            magnitude,
                            _mm256_sign_epi8(broadcast4(y2.qs.as_ptr().add(offset)), weights),
                        ),
                        ones,
                    ),
                );
                int3 = _mm256_add_epi32(
                    int3,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            magnitude,
                            _mm256_sign_epi8(broadcast4(y3.qs.as_ptr().add(offset)), weights),
                        ),
                        ones,
                    ),
                );
            }
        }
        // SAFETY: `scales` tem 8 u16 (16 bytes) alinhados a 2 bytes.
        let scales = unsafe { _mm256_cvtph_ps(_mm_loadu_si128(w.scales.as_ptr().cast())) };
        acc0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(int0),
            _mm256_mul_ps(scales, _mm256_set1_ps(y0.d)),
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(int1),
            _mm256_mul_ps(scales, _mm256_set1_ps(y1.d)),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(int2),
            _mm256_mul_ps(scales, _mm256_set1_ps(y2.d)),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(int3),
            _mm256_mul_ps(scales, _mm256_set1_ps(y3.d)),
            acc3,
        );
    }
    // Cada `out[t]` tem oito floats contíguos.
    // SAFETY: `out` tem quatro arrays de oito floats contíguos.
    unsafe {
        _mm256_storeu_ps(out[0].as_mut_ptr(), acc0);
        _mm256_storeu_ps(out[1].as_mut_ptr(), acc1);
        _mm256_storeu_ps(out[2].as_mut_ptr(), acc2);
        _mm256_storeu_ps(out[3].as_mut_ptr(), acc3);
    }
}

#[cfg(test)]
#[path = "q8_0_gemm4_tests.rs"]
mod tests;
