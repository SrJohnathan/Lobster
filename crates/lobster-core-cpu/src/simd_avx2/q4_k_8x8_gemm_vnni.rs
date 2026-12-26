//! GEMM Q4_K 8×8 × 4×Q8_K com AVX-VNNI (`vpdpbusd`).
//!
//! Mesma estrutura do GEMM4 AVX2, mas cada bloco de 4 colunas de cada linha
//! é somado com um único `vpdpbusd` em vez de `maddubs` + somas i16. As
//! escalas de cada linha são aplicadas com `mullo_epi32` ao fim de cada
//! sub-bloco. O fallback AVX2/FMA continua em `q4_k_8x8_gemm`.

use std::arch::x86_64::*;

use super::f16c_available;
use super::q4_k_8x8_common::{
    BLOCK_BYTES, QS_OFFSET, advance_q8_sums, broadcast_q8_i32, decode_scales_i32, interleave_rhs,
    load_block_scales_f16c, load_block_scales_scalar, min_term, q8_sums, store_group,
};
use super::{dpbusd, vnni_available};
use crate::q8k::BlockQ8K;

/// Indica se o GEMM Q4_K deve usar AVX-VNNI quando a CPU suporta; o override
/// `LOBSTER_Q4_K_VNNI=0` força o caminho AVX2 para comparação A/B.
pub(super) fn vnni_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        vnni_available()
            && std::env::var_os("LOBSTER_Q4_K_VNNI").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Produto de 8 linhas Q4_K repackadas com 4 tokens Q8_K usando AVX-VNNI.
///
/// # Safety
///
/// Requer CPU com AVX2, FMA e AVX-VNNI; `group.len() == blocks * 1152` e cada
/// `q8[t].len() >= blocks`.
pub(super) unsafe fn gemm4_avxvnni(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 4],
    out: &mut [[f32; 8]; 4],
) {
    if f16c_available() {
        // SAFETY: F16C e AVX-VNNI foram detectados, além de AVX2/FMA.
        unsafe { gemm4_vnni_f16c(group, blocks, q8, out) };
    } else {
        // SAFETY: o chamador garantiu AVX2, FMA e AVX-VNNI.
        unsafe { gemm4_vnni_scalar(group, blocks, q8, out) };
    }
}

/// Corpo do GEMM4 VNNI parametrizado pela leitura de `d`/`dmin`.
macro_rules! gemm4_vnni_body {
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
                    let (scales0, scales1, mins) = decode_scales_i32(block_ptr, sb);
                    let w_base = block_ptr.add(QS_OFFSET + sb * 256);
                    let q_base = sb * 64;
                    let mut acc_l = [_mm256_setzero_si256(); 4];
                    let mut acc_h = [_mm256_setzero_si256(); 4];
                    for c in 0..4 {
                        let raw0123 = _mm256_loadu_si256(w_base.add(c * 64).cast::<__m256i>());
                        let raw4567 = _mm256_loadu_si256(w_base.add(c * 64 + 32).cast::<__m256i>());
                        let (first, second) = interleave_rhs(raw0123, raw4567);
                        let lf = _mm256_and_si256(first, m4);
                        let ls = _mm256_and_si256(second, m4);
                        let l_off = q_base + c * 8;
                        for t in 0..4 {
                            acc_l[t] = dpbusd(acc_l[t], lf, broadcast_q8_i32(qs_ptr[t], l_off));
                            acc_l[t] = dpbusd(acc_l[t], ls, broadcast_q8_i32(qs_ptr[t], l_off + 4));
                        }
                        let hf = _mm256_and_si256(_mm256_srli_epi16::<4>(first), m4);
                        let hs = _mm256_and_si256(_mm256_srli_epi16::<4>(second), m4);
                        let h_off = l_off + 32;
                        for t in 0..4 {
                            acc_h[t] = dpbusd(acc_h[t], hf, broadcast_q8_i32(qs_ptr[t], h_off));
                            acc_h[t] = dpbusd(acc_h[t], hs, broadcast_q8_i32(qs_ptr[t], h_off + 4));
                        }
                    }
                    for t in 0..4 {
                        let prod_l = _mm256_mullo_epi32(acc_l[t], scales0);
                        let prod_h = _mm256_mullo_epi32(acc_h[t], scales1);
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

/// Caminho GEMM4 VNNI com conversão F16C de `d`/`dmin`.
///
/// # Safety
/// Requer AVX2, FMA, F16C e AVX-VNNI; `group.len() == blocks * 1152` e
/// `q8[t].len() >= blocks`.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm4_vnni_f16c(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 4],
    out: &mut [[f32; 8]; 4],
) {
    gemm4_vnni_body!(group, blocks, q8, out, load_block_scales_f16c);
}

/// Caminho GEMM4 VNNI sem F16C (conversão de `d`/`dmin` em software).
///
/// # Safety
/// Requer AVX2, FMA e AVX-VNNI; `group.len() == blocks * 1152` e
/// `q8[t].len() >= blocks`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn gemm4_vnni_scalar(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 4],
    out: &mut [[f32; 8]; 4],
) {
    gemm4_vnni_body!(group, blocks, q8, out, load_block_scales_scalar);
}
