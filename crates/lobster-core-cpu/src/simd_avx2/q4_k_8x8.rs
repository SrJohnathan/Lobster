//! GEMV Q4_K 8×8 × Q8_K com AVX2/FMA (um token, 8 linhas por chamada).
//!
//! Porte de `ggml_gemv_q4_K_8x8_q8_K` de `ggml-cpu/arch/x86/repack.cpp` do
//! llama.cpp (licença MIT). O peso no layout repackado é lido uma única vez
//! para as 8 linhas do grupo; a saída sai na ordem natural das linhas. Quando
//! F16C está disponível em runtime, as escalas `d`/`dmin` são convertidas com
//! `vcvtph2ps` sem laço escalar.

use std::arch::x86_64::*;

use super::f16c_available;
use super::q4_k_8x8_common::{
    BLOCK_BYTES, QS_OFFSET, advance_q8_sums, broadcast_q8_i32, decode_scales, interleave_rhs,
    load_block_scales_f16c, load_block_scales_scalar, min_term, q8_sums, store_group,
};
use crate::q8k::BlockQ8K;

/// Produto de 8 linhas Q4_K repackadas com as ativações Q8_K de um token.
///
/// `group` tem `blocks * 1152` bytes; `q8` tem os `blocks` blocos Q8_K do
/// token; `out` recebe os 8 resultados na ordem das linhas do grupo.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA (verificado pelo chamador via `available()`),
/// `group.len() == blocks * 1152` e `q8.len() >= blocks`.
pub(crate) unsafe fn q4_k_8x8_q8_k_avx2(
    group: &[u8],
    blocks: usize,
    q8: &[BlockQ8K],
    out: &mut [f32; 8],
) {
    if f16c_available() {
        // SAFETY: `f16c_available()` confirmou AVX2, FMA e F16C em runtime.
        unsafe { q4_k_8x8_q8_k_f16c(group, blocks, q8, out) };
    } else {
        // SAFETY: o chamador garantiu AVX2 e FMA em runtime.
        unsafe { q4_k_8x8_q8_k_scalar(group, blocks, q8, out) };
    }
}

/// Corpo do laço GEMV expandido diretamente em cada função `target_feature`
/// (o `rustc` proíbe `#[inline(always)]` com `#[target_feature]`).
macro_rules! gemv_8x8_body {
    ($group:expr, $blocks:expr, $q8:expr, $out:expr, $load_scales:ident) => {{
        debug_assert_eq!($group.len(), $blocks * BLOCK_BYTES);
        debug_assert!($q8.len() >= $blocks);
        let m4 = _mm256_set1_epi8(0x0F);
        let mut acc_row = _mm256_setzero_ps();
        let mut acc_min = _mm256_setzero_ps();
        let group_ptr = $group.as_ptr();
        for (b, y) in $q8.iter().take($blocks).enumerate() {
            // SAFETY: `b < blocks`, `QS_OFFSET + sb * 256 + 256 <= 1152` e
            // `sb * 64 + 64 <= 256` dentro de `y.qs`.
            unsafe {
                let block_ptr = group_ptr.add(b * BLOCK_BYTES);
                let (col_scale, col_dmin) = $load_scales(block_ptr);
                let row_scale = _mm256_set1_ps(y.d);
                let qs_ptr = y.qs.as_ptr();
                let mut q8s = q8_sums(&y.bsums);
                let mut iacc = _mm256_setzero_si256();
                let mut iacc_min = _mm256_setzero_si256();
                for sb in 0..4 {
                    let (scales0, scales1, mins) = decode_scales(block_ptr, sb);
                    let w_base = block_ptr.add(QS_OFFSET + sb * 256);
                    let q_base = sb * 64;
                    let mut acc_l = _mm256_setzero_si256();
                    let mut acc_h = _mm256_setzero_si256();
                    for c in 0..4 {
                        let raw0123 = _mm256_loadu_si256(w_base.add(c * 64).cast::<__m256i>());
                        let raw4567 = _mm256_loadu_si256(w_base.add(c * 64 + 32).cast::<__m256i>());
                        let (first, second) = interleave_rhs(raw0123, raw4567);

                        let lf = _mm256_and_si256(first, m4);
                        let ls = _mm256_and_si256(second, m4);
                        let l_off = q_base + c * 8;
                        acc_l = _mm256_add_epi16(
                            acc_l,
                            _mm256_maddubs_epi16(lf, broadcast_q8_i32(qs_ptr, l_off)),
                        );
                        acc_l = _mm256_add_epi16(
                            acc_l,
                            _mm256_maddubs_epi16(ls, broadcast_q8_i32(qs_ptr, l_off + 4)),
                        );

                        let hf = _mm256_and_si256(_mm256_srli_epi16::<4>(first), m4);
                        let hs = _mm256_and_si256(_mm256_srli_epi16::<4>(second), m4);
                        let h_off = l_off + 32;
                        acc_h = _mm256_add_epi16(
                            acc_h,
                            _mm256_maddubs_epi16(hf, broadcast_q8_i32(qs_ptr, h_off)),
                        );
                        acc_h = _mm256_add_epi16(
                            acc_h,
                            _mm256_maddubs_epi16(hs, broadcast_q8_i32(qs_ptr, h_off + 4)),
                        );
                    }
                    let prod_l = _mm256_madd_epi16(acc_l, scales0);
                    let prod_h = _mm256_madd_epi16(acc_h, scales1);
                    iacc = _mm256_add_epi32(iacc, _mm256_add_epi32(prod_l, prod_h));
                    iacc_min = _mm256_add_epi32(iacc_min, min_term(q8s, mins));
                    q8s = advance_q8_sums(q8s);
                }
                acc_row = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(iacc),
                    _mm256_mul_ps(col_scale, row_scale),
                    acc_row,
                );
                acc_min = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(iacc_min),
                    _mm256_mul_ps(col_dmin, row_scale),
                    acc_min,
                );
            }
        }
        // SAFETY: `out` tem 8 posições válidas.
        unsafe { store_group(acc_row, acc_min, $out.as_mut_ptr()) };
    }};
}

/// Caminho GEMV Q4_K 8×8 usando F16C para converter `d` e `dmin`.
///
/// # Safety
/// Requer AVX2, FMA e F16C; `group.len() == blocks * 1152` e `q8.len() >= blocks`.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q4_k_8x8_q8_k_f16c(
    group: &[u8],
    blocks: usize,
    q8: &[BlockQ8K],
    out: &mut [f32; 8],
) {
    gemv_8x8_body!(group, blocks, q8, out, load_block_scales_f16c);
}

/// Caminho GEMV Q4_K 8×8 de fallback sem F16C.
///
/// # Safety
/// Requer AVX2 e FMA; `group.len() == blocks * 1152` e `q8.len() >= blocks`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn q4_k_8x8_q8_k_scalar(
    group: &[u8],
    blocks: usize,
    q8: &[BlockQ8K],
    out: &mut [f32; 8],
) {
    gemv_8x8_body!(group, blocks, q8, out, load_block_scales_scalar);
}
