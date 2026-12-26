//! GEMM Q4_K 8×8 × 16×Q8_K com AVX-VNNI (`vpdpbusd`).
//!
//! Segue o tile de 16 tokens do llama.cpp (`gemm_q4_K_8x8_q8_K_avxvnni_tile`):
//! a cada bloco de colunas os quants do peso são desempacotados uma única vez
//! por sub-bloco de 64 colunas e reutilizados pelos 16 tokens, processados em
//! quatro grupos de 4. Dentro de cada grupo, os 8 acumuladores inteiros
//! (`lo`/`hi` por token) ficam em registradores; a escala do sub-bloco é
//! aplicada em F32 ao fim de cada grupo, igual ao tile de referência.
//!
//! Os `bsums` de cada token são convertidos uma vez por bloco em quatro
//! dwords com os pares de somas de cada sub-bloco, evitando manter um vetor
//! de somas por token ao longo dos sub-blocos.

use std::arch::x86_64::*;

use super::q4_k_8x8_common::{
    BLOCK_BYTES, QS_OFFSET, broadcast_q8_i32, decode_scales_i32, interleave_rhs,
    load_block_scales_f16c, load_block_scales_scalar, store_group,
};
use super::{dpbusd, f16c_available};
use crate::q8k::BlockQ8K;

/// Produto de 8 linhas Q4_K repackadas com 16 tokens Q8_K usando AVX-VNNI.
///
/// # Safety
///
/// Requer CPU com AVX2, FMA e AVX-VNNI (verificado pelo chamador),
/// `group.len() == blocks * 1152` e cada `q8[t].len() >= blocks`.
pub(crate) unsafe fn q4_k_8x8_q8_k_gemm16_avxvnni(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 16],
    out: &mut [[f32; 8]; 16],
) {
    if f16c_available() {
        // SAFETY: F16C e AVX-VNNI foram detectados, além de AVX2/FMA.
        unsafe { gemm16_vnni_f16c(group, blocks, q8, out) };
    } else {
        // SAFETY: o chamador garantiu AVX2, FMA e AVX-VNNI.
        unsafe { gemm16_vnni_scalar(group, blocks, q8, out) };
    }
}

/// Corpo do GEMM16 VNNI parametrizado pela leitura de `d`/`dmin`.
macro_rules! gemm16_vnni_body {
    ($group:expr, $blocks:expr, $q8:expr, $out:expr, $load_scales:ident) => {{
        debug_assert_eq!($group.len(), $blocks * BLOCK_BYTES);
        debug_assert!($q8.iter().all(|tokens| tokens.len() >= $blocks));
        let m4 = _mm256_set1_epi8(0x0F);
        let mut acc_rows = [_mm256_setzero_ps(); 16];
        let mut acc_mins = [_mm256_setzero_ps(); 16];
        let group_ptr = $group.as_ptr();
        for b in 0..$blocks {
            // SAFETY: `b < blocks`, `QS_OFFSET + sb * 256 + 256 <= 1152` e
            // `sb * 64 + 64 <= 256` dentro de cada `BlockQ8K::qs`.
            unsafe {
                let block_ptr = group_ptr.add(b * BLOCK_BYTES);
                let (col_scale, col_dmin) = $load_scales(block_ptr);
                // Extrai ponteiros, `d` e os pares de bsums de cada token uma
                // única vez por bloco. `sums[t][sb]` guarda os dois i16 de
                // bsums do sub-bloco `sb` empacotados em um i32.
                let mut qs_ptrs = [std::ptr::null::<i8>(); 16];
                let mut row_d = [0.0f32; 16];
                let mut sums = [[0i32; 4]; 16];
                for t in 0..16 {
                    let y = $q8[t].get_unchecked(b);
                    qs_ptrs[t] = y.qs.as_ptr();
                    row_d[t] = y.d;
                    let raw = _mm256_loadu_si256(y.bsums.as_ptr().cast::<__m256i>());
                    let hadd = _mm_hadd_epi16(
                        _mm256_castsi256_si128(raw),
                        _mm256_extracti128_si256::<1>(raw),
                    );
                    _mm_storeu_si128(sums[t].as_mut_ptr().cast::<__m128i>(), hadd);
                }
                for sb in 0..4 {
                    let (scale0, scale1, mins) = decode_scales_i32(block_ptr, sb);
                    let w_base = block_ptr.add(QS_OFFSET + sb * 256);
                    // Desempacota os quants do peso uma vez por sub-bloco:
                    // rhs_lo[g]/rhs_hi[g] cobrem 4 colunas cada, 8 colunas
                    // por par (lo/hi) em cada chunk de 8 bytes por linha.
                    let mut rhs_lo = [_mm256_setzero_si256(); 8];
                    let mut rhs_hi = [_mm256_setzero_si256(); 8];
                    for c in 0..4 {
                        let raw0123 = _mm256_loadu_si256(w_base.add(c * 64).cast::<__m256i>());
                        let raw4567 = _mm256_loadu_si256(w_base.add(c * 64 + 32).cast::<__m256i>());
                        let (first, second) = interleave_rhs(raw0123, raw4567);
                        rhs_lo[2 * c] = _mm256_and_si256(first, m4);
                        rhs_lo[2 * c + 1] = _mm256_and_si256(second, m4);
                        rhs_hi[2 * c] = _mm256_and_si256(_mm256_srli_epi16::<4>(first), m4);
                        rhs_hi[2 * c + 1] = _mm256_and_si256(_mm256_srli_epi16::<4>(second), m4);
                    }
                    let q_base = sb * 64;
                    for rp in 0..4 {
                        let base = rp * 4;
                        let mut acc_lo = [_mm256_setzero_si256(); 4];
                        let mut acc_hi = [_mm256_setzero_si256(); 4];
                        for g in 0..8 {
                            let w_lo = *rhs_lo.get_unchecked(g);
                            let w_hi = *rhs_hi.get_unchecked(g);
                            let off = q_base + g * 4;
                            for r in 0..4 {
                                let qptr = *qs_ptrs.get_unchecked(base + r);
                                acc_lo[r] = dpbusd(acc_lo[r], w_lo, broadcast_q8_i32(qptr, off));
                                acc_hi[r] =
                                    dpbusd(acc_hi[r], w_hi, broadcast_q8_i32(qptr, off + 32));
                            }
                        }
                        for r in 0..4 {
                            let t = base + r;
                            let row_scale = _mm256_set1_ps(*row_d.get_unchecked(t));
                            let iacc = _mm256_add_epi32(
                                _mm256_mullo_epi32(acc_lo[r], scale0),
                                _mm256_mullo_epi32(acc_hi[r], scale1),
                            );
                            acc_rows[t] = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(iacc),
                                _mm256_mul_ps(col_scale, row_scale),
                                *acc_rows.get_unchecked(t),
                            );
                            let iacc_min = _mm256_madd_epi16(
                                _mm256_set1_epi32(*sums.get_unchecked(t).get_unchecked(sb)),
                                mins,
                            );
                            acc_mins[t] = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(iacc_min),
                                _mm256_mul_ps(col_dmin, row_scale),
                                *acc_mins.get_unchecked(t),
                            );
                        }
                    }
                }
            }
        }
        for t in 0..16 {
            // SAFETY: `out[t]` tem 8 posições válidas.
            unsafe {
                store_group(
                    *acc_rows.get_unchecked(t),
                    *acc_mins.get_unchecked(t),
                    $out[t].as_mut_ptr(),
                )
            };
        }
    }};
}

/// Caminho GEMM16 VNNI com conversão F16C de `d`/`dmin`.
///
/// # Safety
/// Requer AVX2, FMA, F16C e AVX-VNNI; `group.len() == blocks * 1152` e
/// `q8[t].len() >= blocks`.
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn gemm16_vnni_f16c(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 16],
    out: &mut [[f32; 8]; 16],
) {
    gemm16_vnni_body!(group, blocks, q8, out, load_block_scales_f16c);
}

/// Caminho GEMM16 VNNI sem F16C (conversão de `d`/`dmin` em software).
///
/// # Safety
/// Requer AVX2, FMA e AVX-VNNI; `group.len() == blocks * 1152` e
/// `q8[t].len() >= blocks`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn gemm16_vnni_scalar(
    group: &[u8],
    blocks: usize,
    q8: &[&[BlockQ8K]; 16],
    out: &mut [[f32; 8]; 16],
) {
    gemm16_vnni_body!(group, blocks, q8, out, load_block_scales_scalar);
}
