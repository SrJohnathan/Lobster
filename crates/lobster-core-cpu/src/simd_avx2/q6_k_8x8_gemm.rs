//! GEMM Q6_K 8×8 repackado × 4×Q8_K com AVX-VNNI e fallback AVX2.
//!
//! Cada pedaço de peso (8 linhas × 4 colunas) é carregado uma única vez e
//! aplicado aos 4 tokens, reutilizando também as escalas e a conversão de `d`.
//! O kernel espera ativações Q8_K com quants deslocados para `u8`
//! (`q8k::quantize_row_unsigned_into`) e pesos centralizados gravados pelo
//! repack; a correção do deslocamento é aplicada uma vez por bloco.

use std::arch::x86_64::*;

use super::f16c_available;
use super::q6_k_8x8_common::{
    broadcast_q8, dot_avx2, dot_vnni, load_d_f16c, load_d_scalar, load_scales_i32, vnni_enabled,
};
use crate::q6_k_8x8::{BLOCK_BYTES, CHUNKS, CORR_OFFSET, QBYTES_OFFSET, SCALE_GROUPS};
use crate::q8k::BlockQ8K;

/// Produto de 8 linhas Q6_K repackadas com 4 tokens Q8_K deslocados.
///
/// `group` tem `blocks * 2224` bytes; `out[t]` recebe as 8 linhas do token `t`.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA (verificado pelo chamador via `available()`),
/// `group.len() == blocks * 2224`, cada `q8[t].len() >= blocks` e os quants de
/// `q8` na representação sem sinal produzida por
/// [`crate::q8k::quantize_row_unsigned_into`].
pub(crate) unsafe fn q6_k_8x8_q8_k_gemm4_avx2(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 4],
    out: &mut [[f32; 8]; 4],
) {
    if f16c_available() {
        if vnni_enabled() {
            // SAFETY: F16C e AVX-VNNI foram detectados, além de AVX2/FMA.
            unsafe { gemm4_vnni_f16c(group, blocks, q8, out) };
        } else {
            // SAFETY: F16C e AVX2/FMA foram detectados.
            unsafe { gemm4_avx2_f16c(group, blocks, q8, out) };
        }
    } else if vnni_enabled() {
        // SAFETY: AVX-VNNI e AVX2/FMA foram detectados.
        unsafe { gemm4_vnni_scalar(group, blocks, q8, out) };
    } else {
        // SAFETY: o chamador garantiu AVX2 e FMA.
        unsafe { gemm4_avx2_scalar(group, blocks, q8, out) };
    }
}

/// Corpo do GEMM4 Q6_K 8×8 parametrizado pelo ponto e pela leitura de `d`.
macro_rules! gemm4_q6_k_8x8_body {
    ($group:expr, $blocks:expr, $q8:expr, $out:expr, $dot:ident, $load_d:ident) => {{
        debug_assert_eq!($group.len(), $blocks * BLOCK_BYTES);
        debug_assert!($q8.iter().all(|tokens| tokens.len() >= $blocks));
        let group_ptr = $group.as_ptr();
        let mut acc = [_mm256_setzero_ps(); 4];
        for b in 0..$blocks {
            // SAFETY: `b < blocks`, o bloco repackado tem `BLOCK_BYTES` bytes e
            // cada `y[t]` é um `BlockQ8K` válido com `qs[256]` e `bsums[16]`.
            unsafe {
                let block_ptr = group_ptr.add(b * BLOCK_BYTES);
                let y = [
                    $q8[0].get_unchecked(b),
                    $q8[1].get_unchecked(b),
                    $q8[2].get_unchecked(b),
                    $q8[3].get_unchecked(b),
                ];
                let qs_ptr = [
                    y[0].qs.as_ptr(),
                    y[1].qs.as_ptr(),
                    y[2].qs.as_ptr(),
                    y[3].qs.as_ptr(),
                ];
                let mut sumi = [_mm256_setzero_si256(); 4];
                for g in 0..SCALE_GROUPS {
                    let scales = load_scales_i32(block_ptr, g);
                    let mut dots = [_mm256_setzero_si256(); 4];
                    let first_chunk = g * (CHUNKS / SCALE_GROUPS);
                    for c in 0..(CHUNKS / SCALE_GROUPS) {
                        let chunk = first_chunk + c;
                        let w = _mm256_loadu_si256(
                            block_ptr.add(QBYTES_OFFSET + chunk * 32).cast::<__m256i>(),
                        );
                        let offset = chunk * 4;
                        for t in 0..4 {
                            let x = broadcast_q8(qs_ptr[t], offset);
                            dots[t] = $dot(dots[t], w, x);
                        }
                    }
                    for t in 0..4 {
                        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_mullo_epi32(dots[t], scales));
                    }
                }
                // Correção constante (negativa) do deslocamento da ativação
                // (`q8 + 128`) para as 8 linhas, igual para todos os tokens do
                // bloco.
                let corr = _mm256_loadu_si256(block_ptr.add(CORR_OFFSET).cast::<__m256i>());
                let d_rows = $load_d(block_ptr);
                for t in 0..4 {
                    let total = _mm256_add_epi32(sumi[t], corr);
                    let scale = _mm256_mul_ps(d_rows, _mm256_set1_ps(y[t].d));
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(total), scale, acc[t]);
                }
            }
        }
        for t in 0..4 {
            // SAFETY: `out[t]` tem 8 posições válidas, na ordem natural das linhas.
            unsafe { _mm256_storeu_ps($out[t].as_mut_ptr(), acc[t]) };
        }
    }};
}

/// GEMM4 Q6_K 8×8 com AVX-VNNI e F16C.
///
/// # Safety
/// Requer AVX2, FMA, F16C e AVX-VNNI; tamanhos conforme o chamador.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm4_vnni_f16c(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 4],
    out: &mut [[f32; 8]; 4],
) {
    gemm4_q6_k_8x8_body!(group, blocks, q8, out, dot_vnni, load_d_f16c);
}

/// GEMM4 Q6_K 8×8 com AVX-VNNI sem F16C.
///
/// # Safety
/// Requer AVX2, FMA e AVX-VNNI; tamanhos conforme o chamador.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn gemm4_vnni_scalar(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 4],
    out: &mut [[f32; 8]; 4],
) {
    gemm4_q6_k_8x8_body!(group, blocks, q8, out, dot_vnni, load_d_scalar);
}

/// GEMM4 Q6_K 8×8 com fallback AVX2 e F16C.
///
/// # Safety
/// Requer AVX2, FMA e F16C; tamanhos conforme o chamador.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm4_avx2_f16c(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 4],
    out: &mut [[f32; 8]; 4],
) {
    gemm4_q6_k_8x8_body!(group, blocks, q8, out, dot_avx2, load_d_f16c);
}

/// GEMM4 Q6_K 8×8 com fallback AVX2 sem F16C.
///
/// # Safety
/// Requer AVX2 e FMA; tamanhos conforme o chamador.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn gemm4_avx2_scalar(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 4],
    out: &mut [[f32; 8]; 4],
) {
    gemm4_q6_k_8x8_body!(group, blocks, q8, out, dot_avx2, load_d_scalar);
}
