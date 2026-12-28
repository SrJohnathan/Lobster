//! Kernels AVX2/FMA para produtos escalares K-quant (Q4_K/Q6_K × Q8_K).
//!
//! Implementação portada de `ggml-cpu/arch/x86/quants.c` do llama.cpp
//! (licença MIT), adaptada aos tipos do Lobster. Só é compilada em `x86_64`;
//! o chamador garante AVX2 e FMA via detecção em runtime.

mod attention;
mod iq4_xs;
mod iq4_xs_group4;
mod legacy;
mod math;
mod q4_k;
mod q4_k_8x8;
mod q4_k_8x8_common;
mod q4_k_8x8_gemm;
mod q4_k_8x8_gemm16_vnni;
mod q4_k_8x8_gemm_vnni;
mod q4_k_group4;
mod q5_k;
mod q5_k_group4;
mod q6_k;
mod q6_k_8x8_common;
mod q6_k_8x8_gemm;
mod q6_k_group4;
mod q8k_quant;

use std::arch::x86_64::*;

pub(crate) use attention::{
    attention_batch_f32, attention_batch_pool_f32, attention_f32, attention_pool_f32,
};
pub(crate) use iq4_xs::iq4_xs_q8_k_avx2;
pub(crate) use iq4_xs_group4::iq4_xs_q8_k_group4_avx2;
pub(crate) use legacy::legacy_dot;
pub(crate) use math::swiglu_f32;
pub(crate) use q4_k::q4_k_q8_k_avx2;
pub(crate) use q4_k_8x8::q4_k_8x8_q8_k_avx2;
pub(crate) use q4_k_8x8_gemm::{q4_k_8x8_q8_k_gemm4_avx2, q4_k_8x8_q8_k_gemm16_avx2};
pub(crate) use q4_k_group4::q4_k_q8_k_group4_avx2;
pub(crate) use q5_k::q5_k_q8_k_avx2;
pub(crate) use q5_k_group4::q5_k_q8_k_group4_avx2;
pub(crate) use q6_k::q6_k_q8_k_avx2;
pub(crate) use q6_k_8x8_gemm::q6_k_8x8_q8_k_gemm4_avx2;
pub(crate) use q6_k_group4::q6_k_q8_k_group4_avx2;
pub(crate) use q8k_quant::quantize_block_avx2;

/// Indica se a CPU suporta AVX2 e FMA (detecção em runtime).
pub(crate) fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// Indica se a CPU suporta AVX2, FMA e F16C (detecção em runtime).
pub(crate) fn f16c_available() -> bool {
    available() && is_x86_feature_detected!("f16c")
}

/// Indica se a CPU suporta AVX-VNNI (CPUID.7.1:EAX[4]).
///
/// AVX2/FMA/F16C continuam sendo validados pelo despacho de cada kernel;
/// esta checagem cobre apenas a extensão VNNI.
pub(crate) fn vnni_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // SAFETY: CPUID existe em x86_64 e a folha 7 informa a subfolha máxima.
        #[allow(unused_unsafe)]
        unsafe {
            let max = __cpuid(0).eax;
            if max < 7 {
                return false;
            }
            let leaf = __cpuid_count(7, 0);
            leaf.eax >= 1 && (__cpuid_count(7, 1).eax & (1 << 4)) != 0
        }
    })
}

/// Converte um F16 little-endian para F32 usando F16C (uma instrução, sem branch).
///
/// # Safety
/// Requer CPU com F16C e `ptr` válido para leitura de 2 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn read_f16_f16c(ptr: *const u8) -> f32 {
    // SAFETY: o chamador garante 2 bytes válidos (possivelmente desalinhados).
    let bits = unsafe { u16::from_le(ptr.cast::<u16>().read_unaligned()) };
    let v = _mm_cvtsi32_si128(i32::from(bits));
    _mm_cvtss_f32(_mm_cvtph_ps(v))
}

/// Soma horizontal dos 8 floats de um vetor AVX.
///
/// # Safety
/// Requer AVX2/FMA, garantidos pelo chamador.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn hsum_float_8(x: __m256) -> f32 {
    let mut res = _mm256_extractf128_ps::<1>(x);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    _mm_cvtss_f32(res)
}

/// Soma quatro produtos `u8 × i8` por lane e acumula em i32 (`vpdpbusd`).
///
/// Usa a forma VEX (AVX-VNNI) via asm, porque o intrínseco estável
/// `_mm256_dpbusd_epi32` emite a codificação EVEX de AVX512VNNI.
///
/// # Safety
///
/// Requer CPU com AVX2 e AVX-VNNI (detectados pelo chamador via
/// [`vnni_available`]).
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dpbusd(acc: __m256i, weights: __m256i, input: __m256i) -> __m256i {
    let mut sum = acc;
    // SAFETY: o chamador verificou AVX-VNNI e o sistema habilitou YMM.
    unsafe {
        std::arch::asm!(
            "{{vex}} vpdpbusd {sum}, {weights}, {input}",
            sum = inout(ymm_reg) sum,
            weights = in(ymm_reg) weights,
            input = in(ymm_reg) input,
            options(pure, nomem, nostack)
        );
    }
    sum
}

/// Tabela de shuffles de escalas/mínimos do Q4_K (8 linhas de 32 bytes).
pub(super) const K4_SHUFFLE: [u8; 256] = [
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
    4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
    6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
    8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
    10, 11, 10, 11, 10, 11, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
    12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15,
    14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
];

/// Tabela de shuffles de escalas do Q6_K (8 linhas de 16 bytes).
pub(super) const K6_SHUFFLE: [u8; 128] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
    8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11,
    11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14,
    14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
];

#[cfg(test)]
#[path = "q4_k_8x8_tests.rs"]
mod tests_8x8;

#[cfg(test)]
#[path = "q6_k_8x8_tests.rs"]
mod tests_q6_8x8;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q8k::{BlockQ8K, quantize_row};
    use crate::q8k_ref;
    use lobster_core_quant::F16;
    use lobster_core_quant::{iq4_xs, q4_k, q5_k, q6_k};

    fn values(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
                (unit * 2.0 - 1.0) * 0.5
            })
            .collect()
    }

    fn assert_close(actual: f32, expected: f32, tolerance: f32, label: &str) {
        let limit = tolerance * (1.0 + expected.abs());
        assert!(
            (actual - expected).abs() <= limit,
            "{label}: AVX2 {actual} vs escalar {expected} (limite {limit})"
        );
    }

    #[test]
    fn q4_k_avx2_bate_com_escalar() {
        if !available() {
            return;
        }
        let count = 1024;
        let weights = values(0x1111, count);
        let activations = values(0x2222, count);
        let mut row = vec![0u8; count / q4_k::BLOCK_VALUES * q4_k::BLOCK_BYTES];
        q4_k::quantize_row(&weights, &mut row).expect("quantizar Q4_K");
        let mut q8 = Vec::new();
        quantize_row(&activations, &mut q8);
        // SAFETY: `available()` confirmou AVX2/FMA e os tamanhos são blocos completos.
        let avx2 = unsafe { q4_k_q8_k_avx2(&row, &q8) };
        let scalar = q8k_ref::dot_q4_k_q8_k(&row, &q8);
        assert_close(avx2, scalar, 1e-4, "Q4_K");
    }

    #[test]
    fn q4_k_group4_avx2_bate_com_escalar() {
        if !available() {
            return;
        }
        let count = 1024;
        let weights = values(0x5555, count);
        let mut row = vec![0u8; count / q4_k::BLOCK_VALUES * q4_k::BLOCK_BYTES];
        q4_k::quantize_row(&weights, &mut row).expect("quantizar Q4_K");
        let mut blocks = Vec::new();
        for seed in [0x6101u64, 0x6202, 0x6303, 0x6404] {
            let activations = values(seed, count);
            let mut q8 = Vec::new();
            quantize_row(&activations, &mut q8);
            blocks.push(q8);
        }
        let refs: [&[BlockQ8K]; 4] = [
            &blocks[0][..],
            &blocks[1][..],
            &blocks[2][..],
            &blocks[3][..],
        ];
        let mut out = [0.0f32; 4];
        // SAFETY: `available()` confirmou AVX2/FMA e os blocos estão completos.
        unsafe { q4_k_q8_k_group4_avx2(&row, &refs, &mut out) };
        for (t, q8) in refs.iter().enumerate() {
            let scalar = q8k_ref::dot_q4_k_q8_k(&row, q8);
            assert_close(out[t], scalar, 1e-4, "Q4_K grupo 4");
            // SAFETY: `available()` confirmou AVX2/FMA e os blocos estão completos.
            let single = unsafe { q4_k_q8_k_avx2(&row, q8) };
            assert_eq!(
                out[t].to_bits(),
                single.to_bits(),
                "Q4_K grupo 4 vs token único [{t}]"
            );
        }
    }

    #[test]
    fn q6_k_group4_avx2_bate_com_escalar() {
        if !available() {
            return;
        }
        let count = 1024;
        let weights = values(0x7777, count);
        let mut row = vec![0u8; count / q6_k::BLOCK_VALUES * q6_k::BLOCK_BYTES];
        q6_k::quantize_row(&weights, &mut row).expect("quantizar Q6_K");
        let mut blocks = Vec::new();
        for seed in [0x7101u64, 0x7202, 0x7303, 0x7404] {
            let activations = values(seed, count);
            let mut q8 = Vec::new();
            quantize_row(&activations, &mut q8);
            blocks.push(q8);
        }
        let refs: [&[BlockQ8K]; 4] = [
            &blocks[0][..],
            &blocks[1][..],
            &blocks[2][..],
            &blocks[3][..],
        ];
        let mut out = [0.0f32; 4];
        // SAFETY: `available()` confirmou AVX2/FMA e os blocos estão completos.
        unsafe { q6_k_q8_k_group4_avx2(&row, &refs, &mut out) };
        for (t, q8) in refs.iter().enumerate() {
            let scalar = q8k_ref::dot_q6_k_q8_k(&row, q8);
            assert_close(out[t], scalar, 1e-4, "Q6_K grupo 4");
            // SAFETY: `available()` confirmou AVX2/FMA e os blocos estão completos.
            let single = unsafe { q6_k_q8_k_avx2(&row, q8) };
            assert_eq!(
                out[t].to_bits(),
                single.to_bits(),
                "Q6_K grupo 4 vs token único [{t}]"
            );
        }
    }

    /// Monta blocos IQ4_XS sintéticos: escala F16 fixa, escalas de 6 bits e
    /// nibbles pseudoaleatórios. Serve para comparar kernels, não como modelo
    /// de quantização.
    fn iq4_xs_row(seed: u64, blocks: usize) -> Vec<u8> {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as u8
        };
        let mut row = Vec::with_capacity(blocks * iq4_xs::BLOCK_BYTES);
        let scale = F16::from_f32(0.01).to_bits().to_le_bytes();
        for _ in 0..blocks {
            row.extend_from_slice(&scale);
            row.extend_from_slice(&[next(), next()]);
            for _ in 0..4 {
                row.push(next());
            }
            for _ in 0..128 {
                row.push(next());
            }
        }
        row
    }

    #[test]
    fn iq4_xs_avx2_bate_com_escalar() {
        if !available() {
            return;
        }
        let count = 1024;
        let activations = values(0x9402, count);
        let row = iq4_xs_row(0x9401, count / iq4_xs::BLOCK_VALUES);
        let mut q8 = Vec::new();
        quantize_row(&activations, &mut q8);
        // SAFETY: `available()` confirmou AVX2/FMA e os tamanhos são blocos completos.
        let avx2 = unsafe { iq4_xs_q8_k_avx2(&row, &q8) };
        let scalar = q8k_ref::dot_iq4_xs_q8_k(&row, &q8);
        assert_close(avx2, scalar, 1e-4, "IQ4_XS");
    }

    #[test]
    fn q5_k_avx2_bate_com_escalar() {
        if !available() {
            return;
        }
        let count = 1024;
        let weights = values(0x5101, count);
        let activations = values(0x5102, count);
        let mut row = vec![0u8; count / q5_k::BLOCK_VALUES * q5_k::BLOCK_BYTES];
        q5_k::quantize_row(&weights, &mut row).expect("quantizar Q5_K");
        let mut q8 = Vec::new();
        quantize_row(&activations, &mut q8);
        // SAFETY: `available()` confirmou AVX2/FMA e os tamanhos são blocos completos.
        let avx2 = unsafe { q5_k_q8_k_avx2(&row, &q8) };
        let scalar = q8k_ref::dot_q5_k_q8_k(&row, &q8);
        assert_close(avx2, scalar, 1e-4, "Q5_K");
    }

    #[test]
    fn q5_k_group4_avx2_bate_com_escalar() {
        if !available() {
            return;
        }
        let count = 1024;
        let weights = values(0x5501, count);
        let mut row = vec![0u8; count / q5_k::BLOCK_VALUES * q5_k::BLOCK_BYTES];
        q5_k::quantize_row(&weights, &mut row).expect("quantizar Q5_K");
        let mut blocks = Vec::new();
        for seed in [0x5511u64, 0x5522, 0x5533, 0x5544] {
            let activations = values(seed, count);
            let mut q8 = Vec::new();
            quantize_row(&activations, &mut q8);
            blocks.push(q8);
        }
        let refs: [&[BlockQ8K]; 4] = [
            &blocks[0][..],
            &blocks[1][..],
            &blocks[2][..],
            &blocks[3][..],
        ];
        let mut out = [0.0f32; 4];
        // SAFETY: `available()` confirmou AVX2/FMA e os blocos estão completos.
        unsafe { q5_k_q8_k_group4_avx2(&row, &refs, &mut out) };
        for (t, q8) in refs.iter().enumerate() {
            let scalar = q8k_ref::dot_q5_k_q8_k(&row, q8);
            assert_close(out[t], scalar, 1e-4, "Q5_K grupo 4");
            // O group4 preserva a ordem do kernel de um token: mesmo resultado
            // bit a bit, para não deslocar a paridade greedy do prefill.
            // SAFETY: `available()` confirmou AVX2/FMA e os blocos estão completos.
            let single = unsafe { q5_k_q8_k_avx2(&row, q8) };
            assert_eq!(
                out[t].to_bits(),
                single.to_bits(),
                "Q5_K grupo 4 vs token único [{t}]"
            );
        }
    }

    #[test]
    fn iq4_xs_group4_avx2_bate_com_escalar() {
        if !available() {
            return;
        }
        let count = 1024;
        let row = iq4_xs_row(0x9411, count / iq4_xs::BLOCK_VALUES);
        let mut blocks = Vec::new();
        for seed in [0x9421u64, 0x9432, 0x9443, 0x9454] {
            let activations = values(seed, count);
            let mut q8 = Vec::new();
            quantize_row(&activations, &mut q8);
            blocks.push(q8);
        }
        let refs: [&[BlockQ8K]; 4] = [
            &blocks[0][..],
            &blocks[1][..],
            &blocks[2][..],
            &blocks[3][..],
        ];
        let mut out = [0.0f32; 4];
        // SAFETY: `available()` confirmou AVX2/FMA e os blocos estão completos.
        unsafe { iq4_xs_q8_k_group4_avx2(&row, &refs, &mut out) };
        for (t, q8) in refs.iter().enumerate() {
            let scalar = q8k_ref::dot_iq4_xs_q8_k(&row, q8);
            assert_close(out[t], scalar, 1e-4, "IQ4_XS grupo 4");
            // O group4 preserva a ordem do kernel de um token: mesmo resultado
            // bit a bit, para não deslocar a paridade greedy do prefill.
            // SAFETY: `available()` confirmou AVX2/FMA e os blocos estão completos.
            let single = unsafe { iq4_xs_q8_k_avx2(&row, q8) };
            assert_eq!(
                out[t].to_bits(),
                single.to_bits(),
                "IQ4_XS grupo 4 vs token único [{t}]"
            );
        }
    }

    #[test]
    fn q6_k_avx2_bate_com_escalar() {
        if !available() {
            return;
        }
        let count = 1024;
        let weights = values(0x3333, count);
        let activations = values(0x4444, count);
        let mut row = vec![0u8; count / q6_k::BLOCK_VALUES * q6_k::BLOCK_BYTES];
        q6_k::quantize_row(&weights, &mut row).expect("quantizar Q6_K");
        let mut q8 = Vec::new();
        quantize_row(&activations, &mut q8);
        // SAFETY: `available()` confirmou AVX2/FMA e os tamanhos são blocos completos.
        let avx2 = unsafe { q6_k_q8_k_avx2(&row, &q8) };
        let scalar = q8k_ref::dot_q6_k_q8_k(&row, &q8);
        assert_close(avx2, scalar, 1e-4, "Q6_K");
    }
}
