//! Produtos Q4_0/Q8_0 com ativações F32, sem materializar blocos desquantizados.

use std::arch::x86_64::*;

use lobster_core_quant::{q4_0, q8_0};
use lobster_core_tensor::{DType, F16};

use super::hsum_float_8;

/// Calcula uma linha quantizada com AVX2/FMA.
///
/// # Safety
/// Requer AVX2/FMA, formato Q4_0 ou Q8_0 e uma linha validada com exatamente
/// 32 valores de entrada por bloco.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn legacy_dot(row: &[u8], x: &[f32], dtype: DType) -> f32 {
    let block_bytes = if dtype == DType::Q4_0 {
        q4_0::BLOCK_BYTES
    } else {
        q8_0::BLOCK_BYTES
    };
    let mut sum = _mm256_setzero_ps();
    for (block, input) in row.chunks_exact(block_bytes).zip(x.chunks_exact(32)) {
        let scale = F16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        // SAFETY: o bloco contém 16 ou 32 bytes de quants e a entrada contém
        // 32 floats. A CPU foi validada pelo chamador.
        unsafe {
            let mut dot = _mm256_setzero_ps();
            for part in 0..4 {
                let quant = if dtype == DType::Q4_0 {
                    unpack_q4(block.as_ptr().add(2 + (part % 2) * 8), part >= 2)
                } else {
                    unpack_q8(block.as_ptr().add(2 + part * 8))
                };
                let values = _mm256_cvtepi32_ps(quant);
                let activation = _mm256_loadu_ps(input.as_ptr().add(part * 8));
                dot = _mm256_fmadd_ps(values, activation, dot);
            }
            sum = _mm256_fmadd_ps(dot, _mm256_set1_ps(scale), sum);
        }
    }
    // SAFETY: AVX2/FMA são precondições do contrato.
    unsafe { hsum_float_8(sum) }
}

/// Expande oito nibbles Q4_0 e aplica o zero point 8.
///
/// # Safety
/// Requer AVX2 e oito bytes válidos em `ptr`.
#[target_feature(enable = "avx2")]
unsafe fn unpack_q4(ptr: *const u8, high: bool) -> __m256i {
    // SAFETY: a leitura tem oito bytes e aceita desalinhamento.
    unsafe {
        let bytes = _mm_loadl_epi64(ptr.cast::<__m128i>());
        let mut values = _mm256_cvtepu8_epi32(bytes);
        if high {
            values = _mm256_srli_epi32::<4>(values);
        }
        _mm256_sub_epi32(
            _mm256_and_si256(values, _mm256_set1_epi32(15)),
            _mm256_set1_epi32(8),
        )
    }
}

/// Expande oito quants Q8_0 com extensão de sinal.
///
/// # Safety
/// Requer AVX2 e oito bytes válidos em `ptr`.
#[target_feature(enable = "avx2")]
unsafe fn unpack_q8(ptr: *const u8) -> __m256i {
    // SAFETY: o bloco contém os oito bytes e a leitura aceita desalinhamento.
    unsafe { _mm256_cvtepi8_epi32(_mm_loadl_epi64(ptr.cast::<__m128i>())) }
}
