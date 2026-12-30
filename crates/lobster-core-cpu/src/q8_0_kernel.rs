//! Produto Q8_0 × Q8_0 com acumulação inteira AVX2.

use std::arch::x86_64::*;

use lobster_core_quant::q8_0;
use lobster_core_tensor::F16;

use super::Block;
use crate::simd_avx2::hsum_float_8;

/// Calcula uma linha com blocos Q8_0 completos.
///
/// A soma é serial por bloco (`sum = fma(inteiro_do_bloco, d_w * d_a, soma)`),
/// na ordem das colunas — a mesma do kernel empacotado 8×8
/// (`Packed::dot`/`dot_vnni`) e do kernel Q8_0 do plano Vulkan. Manter uma
/// única ordem de arredondamento nos três caminhos garante paridade bit a
/// bit entre eles; o inteiro do bloco é exato em f32 (soma de 32 produtos
/// de inteiros em [-127, 127], no máximo 516096 em módulo), portanto a
/// redução horizontal das raias não introduz arredondamento.
///
/// # Safety
/// Requer AVX2/FMA e um bloco de ativação por bloco de peso.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot(row: &[u8], input: &[Block]) -> f32 {
    let mut sum = 0.0f32;
    for (weight, x) in row.chunks_exact(q8_0::BLOCK_BYTES).zip(input) {
        let scale = F16::from_bits(u16::from_le_bytes([weight[0], weight[1]])).to_f32() * x.d;
        // SAFETY: cada bloco contém 32 bytes de quants e o chamador validou AVX2/FMA.
        unsafe {
            let w = _mm256_loadu_si256(weight.as_ptr().add(2).cast());
            let a = _mm256_loadu_si256(x.qs.as_ptr().cast());
            // abs(w) é interpretado como u8, inclusive para w = -128.
            // x nunca contém -128, portanto sign(x, w) não transborda.
            // Cada soma de dois produtos cabe em i16 (2 * 128 * 127).
            let magnitude = _mm256_abs_epi8(w);
            let signed = _mm256_sign_epi8(a, w);
            let pairs = _mm256_maddubs_epi16(magnitude, signed);
            let lanes = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
            let block_int = hsum_float_8(_mm256_cvtepi32_ps(lanes));
            sum = block_int.mul_add(scale, sum);
        }
    }
    sum
}
