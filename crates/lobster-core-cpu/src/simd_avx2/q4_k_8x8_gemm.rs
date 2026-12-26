//! GEMM Q4_K 8×8 × 4×Q8_K com AVX2/FMA (4 tokens, 8 linhas por chamada).
//!
//! Reutiliza o bloco de peso carregado para os 4 tokens: os vetores de quants
//! intercalados, escalas e mínimos de cada sub-bloco são decodificados uma vez
//! e aplicados aos 4 vetores Q8_K. Quando F16C está disponível em runtime, as
//! escalas `d`/`dmin` são convertidas com `vcvtph2ps`.

use std::arch::x86_64::*;

use super::f16c_available;
use super::q4_k_8x8_common::{
    BLOCK_BYTES, QS_OFFSET, advance_q8_sums, broadcast_q8_i32, decode_scales, interleave_rhs,
    load_block_scales_f16c, load_block_scales_scalar, min_term, q8_sums, store_group,
};
use crate::q8k::BlockQ8K;

/// Produto de 8 linhas Q4_K repackadas com 4 tokens Q8_K.
///
/// `group` tem `blocks * 1152` bytes; `q8[t]` tem os `blocks` blocos Q8_K do
/// token `t`; `out[t]` recebe os 8 resultados do token `t`.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA (verificado pelo chamador via `available()`),
/// `group.len() == blocks * 1152` e cada `q8[t].len() >= blocks`.
pub(crate) unsafe fn q4_k_8x8_q8_k_gemm4_avx2(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 4],
    out: &mut [[f32; 8]; 4],
) {
    if super::q4_k_8x8_gemm_vnni::vnni_enabled() {
        // SAFETY: o despacho VNNI verifica AVX2/FMA/VNNI e F16C em runtime.
        unsafe { super::q4_k_8x8_gemm_vnni::gemm4_avxvnni(group, blocks, q8, out) };
    } else if f16c_available() {
        // SAFETY: `f16c_available()` confirmou AVX2, FMA e F16C em runtime.
        unsafe { q4_k_8x8_q8_k_gemm4_f16c(group, blocks, q8, out) };
    } else {
        // SAFETY: o chamador garantiu AVX2 e FMA em runtime.
        unsafe { q4_k_8x8_q8_k_gemm4_scalar(group, blocks, q8, out) };
    }
}

/// Produto de 8 linhas Q4_K repackadas com 16 tokens Q8_K.
///
/// Usa o tile VNNI de 16 tokens quando AVX-VNNI está disponível; sem VNNI,
/// mantém o GEMM4 AVX2/FMA chamado em quatro grupos de 4 tokens.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA (verificado pelo chamador via `available()`),
/// `group.len() == blocks * 1152` e cada `q8[t].len() >= blocks`.
pub(crate) unsafe fn q4_k_8x8_q8_k_gemm16_avx2(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 16],
    out: &mut [[f32; 8]; 16],
) {
    if super::q4_k_8x8_gemm_vnni::vnni_enabled() {
        // SAFETY: o despacho VNNI verifica AVX2/FMA/VNNI e F16C em runtime.
        unsafe {
            super::q4_k_8x8_gemm16_vnni::q4_k_8x8_q8_k_gemm16_avxvnni(group, blocks, q8, out)
        };
        return;
    }
    for rp in 0..4 {
        let base = rp * 4;
        let q8_4 = [q8[base], q8[base + 1], q8[base + 2], q8[base + 3]];
        let mut values = [[0.0f32; 8]; 4];
        // SAFETY: AVX2+FMA verificados pelo chamador; blocos completos.
        unsafe {
            q4_k_8x8_q8_k_gemm4_avx2(group, blocks, &q8_4, &mut values);
        }
        out[base..base + 4].copy_from_slice(&values);
    }
}

/// Corpo do laço GEMM4 expandido diretamente em cada função `target_feature`
/// (o `rustc` proíbe `#[inline(always)]` com `#[target_feature]`).
macro_rules! gemm4_8x8_body {
    ($group:expr, $blocks:expr, $q8:expr, $out:expr, $load_scales:ident) => {{
        debug_assert_eq!($group.len(), $blocks * BLOCK_BYTES);
        debug_assert!($q8.iter().all(|tokens| tokens.len() >= $blocks));
        let m4 = _mm256_set1_epi8(0x0F);
        let mut acc_row = [_mm256_setzero_ps(); 4];
        let mut acc_min = [_mm256_setzero_ps(); 4];
        let group_ptr = $group.as_ptr();
        for b in 0..$blocks {
            // SAFETY: `b < blocks`, `QS_OFFSET + sb * 256 + 256 <= 1152` e
            // `sb * 64 + 64 <= 256` dentro de cada `BlockQ8K::qs`.
            unsafe {
                let block_ptr = group_ptr.add(b * BLOCK_BYTES);
                let (col_scale, col_dmin) = $load_scales(block_ptr);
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
                let mut sums = [
                    q8_sums(&y[0].bsums),
                    q8_sums(&y[1].bsums),
                    q8_sums(&y[2].bsums),
                    q8_sums(&y[3].bsums),
                ];
                let mut iacc = [_mm256_setzero_si256(); 4];
                let mut iacc_min = [_mm256_setzero_si256(); 4];
                for sb in 0..4 {
                    let (scales0, scales1, mins) = decode_scales(block_ptr, sb);
                    let w_base = block_ptr.add(QS_OFFSET + sb * 256);
                    let q_base = sb * 64;
                    let mut acc_l0 = _mm256_setzero_si256();
                    let mut acc_l1 = _mm256_setzero_si256();
                    let mut acc_l2 = _mm256_setzero_si256();
                    let mut acc_l3 = _mm256_setzero_si256();
                    let mut acc_h0 = _mm256_setzero_si256();
                    let mut acc_h1 = _mm256_setzero_si256();
                    let mut acc_h2 = _mm256_setzero_si256();
                    let mut acc_h3 = _mm256_setzero_si256();
                    for c in 0..4 {
                        let raw0123 = _mm256_loadu_si256(w_base.add(c * 64).cast::<__m256i>());
                        let raw4567 = _mm256_loadu_si256(w_base.add(c * 64 + 32).cast::<__m256i>());
                        let (first, second) = interleave_rhs(raw0123, raw4567);

                        let lf = _mm256_and_si256(first, m4);
                        let ls = _mm256_and_si256(second, m4);
                        let l_off = q_base + c * 8;
                        acc_l0 = _mm256_add_epi16(
                            acc_l0,
                            _mm256_maddubs_epi16(lf, broadcast_q8_i32(qs_ptr[0], l_off)),
                        );
                        acc_l0 = _mm256_add_epi16(
                            acc_l0,
                            _mm256_maddubs_epi16(ls, broadcast_q8_i32(qs_ptr[0], l_off + 4)),
                        );
                        acc_l1 = _mm256_add_epi16(
                            acc_l1,
                            _mm256_maddubs_epi16(lf, broadcast_q8_i32(qs_ptr[1], l_off)),
                        );
                        acc_l1 = _mm256_add_epi16(
                            acc_l1,
                            _mm256_maddubs_epi16(ls, broadcast_q8_i32(qs_ptr[1], l_off + 4)),
                        );
                        acc_l2 = _mm256_add_epi16(
                            acc_l2,
                            _mm256_maddubs_epi16(lf, broadcast_q8_i32(qs_ptr[2], l_off)),
                        );
                        acc_l2 = _mm256_add_epi16(
                            acc_l2,
                            _mm256_maddubs_epi16(ls, broadcast_q8_i32(qs_ptr[2], l_off + 4)),
                        );
                        acc_l3 = _mm256_add_epi16(
                            acc_l3,
                            _mm256_maddubs_epi16(lf, broadcast_q8_i32(qs_ptr[3], l_off)),
                        );
                        acc_l3 = _mm256_add_epi16(
                            acc_l3,
                            _mm256_maddubs_epi16(ls, broadcast_q8_i32(qs_ptr[3], l_off + 4)),
                        );

                        let hf = _mm256_and_si256(_mm256_srli_epi16::<4>(first), m4);
                        let hs = _mm256_and_si256(_mm256_srli_epi16::<4>(second), m4);
                        let h_off = l_off + 32;
                        acc_h0 = _mm256_add_epi16(
                            acc_h0,
                            _mm256_maddubs_epi16(hf, broadcast_q8_i32(qs_ptr[0], h_off)),
                        );
                        acc_h0 = _mm256_add_epi16(
                            acc_h0,
                            _mm256_maddubs_epi16(hs, broadcast_q8_i32(qs_ptr[0], h_off + 4)),
                        );
                        acc_h1 = _mm256_add_epi16(
                            acc_h1,
                            _mm256_maddubs_epi16(hf, broadcast_q8_i32(qs_ptr[1], h_off)),
                        );
                        acc_h1 = _mm256_add_epi16(
                            acc_h1,
                            _mm256_maddubs_epi16(hs, broadcast_q8_i32(qs_ptr[1], h_off + 4)),
                        );
                        acc_h2 = _mm256_add_epi16(
                            acc_h2,
                            _mm256_maddubs_epi16(hf, broadcast_q8_i32(qs_ptr[2], h_off)),
                        );
                        acc_h2 = _mm256_add_epi16(
                            acc_h2,
                            _mm256_maddubs_epi16(hs, broadcast_q8_i32(qs_ptr[2], h_off + 4)),
                        );
                        acc_h3 = _mm256_add_epi16(
                            acc_h3,
                            _mm256_maddubs_epi16(hf, broadcast_q8_i32(qs_ptr[3], h_off)),
                        );
                        acc_h3 = _mm256_add_epi16(
                            acc_h3,
                            _mm256_maddubs_epi16(hs, broadcast_q8_i32(qs_ptr[3], h_off + 4)),
                        );
                    }
                    let acc_l = [acc_l0, acc_l1, acc_l2, acc_l3];
                    let acc_h = [acc_h0, acc_h1, acc_h2, acc_h3];
                    for t in 0..4 {
                        let prod_l = _mm256_madd_epi16(acc_l[t], scales0);
                        let prod_h = _mm256_madd_epi16(acc_h[t], scales1);
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_add_epi32(prod_l, prod_h));
                        iacc_min[t] = _mm256_add_epi32(iacc_min[t], min_term(sums[t], mins));
                        sums[t] = advance_q8_sums(sums[t]);
                    }
                }
                for t in 0..4 {
                    let row_scale = _mm256_set1_ps(y[t].d);
                    acc_row[t] = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(iacc[t]),
                        _mm256_mul_ps(col_scale, row_scale),
                        acc_row[t],
                    );
                    acc_min[t] = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(iacc_min[t]),
                        _mm256_mul_ps(col_dmin, row_scale),
                        acc_min[t],
                    );
                }
            }
        }
        for t in 0..4 {
            // SAFETY: `out[t]` tem 8 posições válidas.
            unsafe { store_group(acc_row[t], acc_min[t], $out[t].as_mut_ptr()) };
        }
    }};
}

/// Caminho GEMM4 Q4_K 8×8 usando F16C para converter `d` e `dmin`.
///
/// # Safety
/// Requer AVX2, FMA e F16C; `group.len() == blocks * 1152` e `q8[t].len() >= blocks`.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q4_k_8x8_q8_k_gemm4_f16c(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 4],
    out: &mut [[f32; 8]; 4],
) {
    gemm4_8x8_body!(group, blocks, q8, out, load_block_scales_f16c);
}

/// Caminho GEMM4 Q4_K 8×8 de fallback sem F16C.
///
/// # Safety
/// Requer AVX2 e FMA; `group.len() == blocks * 1152` e `q8[t].len() >= blocks`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn q4_k_8x8_q8_k_gemm4_scalar(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 4],
    out: &mut [[f32; 8]; 4],
) {
    gemm4_8x8_body!(group, blocks, q8, out, load_block_scales_scalar);
}
