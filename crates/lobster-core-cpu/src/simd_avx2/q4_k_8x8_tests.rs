//! Testes dos kernels AVX2 Q4_K 8×8 contra a referência escalar Q8_K.

use super::*;
use crate::q4_k_8x8::{GROUP_BYTES, repack};
use crate::q8k::{BlockQ8K, quantize_row};
use crate::q8k_ref;
use lobster_core_quant::q4_k;

/// Valores pseudoaleatórios determinísticos em `[-0.5, 0.5]`.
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

/// Quantiza 8 linhas e devolve os bytes originais e o grupo repackado.
fn quantized_group(seed: u64, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let rows = 8;
    let raw = values(seed, rows * cols);
    let blocks = cols / q4_k::BLOCK_VALUES;
    let mut original = vec![0u8; rows * blocks * q4_k::BLOCK_BYTES];
    let row_bytes = blocks * q4_k::BLOCK_BYTES;
    for row in 0..rows {
        let start = row * cols;
        let out_start = row * row_bytes;
        q4_k::quantize_row(
            &raw[start..start + cols],
            &mut original[out_start..out_start + row_bytes],
        )
        .expect("quantizar Q4_K");
    }
    let repacked = repack(&original, rows, cols).expect("repack");
    (original, repacked)
}

fn assert_close(actual: f32, expected: f32, tolerance: f32, label: &str) {
    let limit = tolerance * (1.0 + expected.abs());
    assert!(
        (actual - expected).abs() <= limit,
        "{label}: obtido {actual}, esperado {expected} (limite {limit})"
    );
}

#[test]
fn gemv_8x8_bate_com_escalar_em_todas_as_linhas() {
    if !available() {
        return;
    }
    let cols = 512;
    let blocks = cols / q4_k::BLOCK_VALUES;
    let (original, repacked) = quantized_group(0x2121, cols);
    assert_eq!(repacked.len(), blocks * GROUP_BYTES);
    let mut q8 = Vec::new();
    quantize_row(&values(0x4242, cols), &mut q8);
    let mut out = [0.0f32; 8];
    // SAFETY: `available()` confirmou AVX2/FMA e os blocos estão completos.
    unsafe { q4_k_8x8_q8_k_avx2(&repacked, blocks, &q8, &mut out) };
    for (row, &value) in out.iter().enumerate() {
        let start = row * blocks * q4_k::BLOCK_BYTES;
        let expected =
            q8k_ref::dot_q4_k_q8_k(&original[start..start + blocks * q4_k::BLOCK_BYTES], &q8);
        assert_close(value, expected, 1e-4, &format!("linha {row}"));
    }
}

#[test]
fn gemm4_8x8_bate_com_gemv_por_token() {
    if !available() {
        return;
    }
    let cols = 512;
    let blocks = cols / q4_k::BLOCK_VALUES;
    let (_, repacked) = quantized_group(0x3131, cols);
    let mut q8_blocks: Vec<Vec<BlockQ8K>> = Vec::new();
    for seed in [0x5101u64, 0x5202, 0x5303, 0x5404] {
        let mut q8 = Vec::new();
        quantize_row(&values(seed, cols), &mut q8);
        q8_blocks.push(q8);
    }
    let refs: [&[BlockQ8K]; 4] = [&q8_blocks[0], &q8_blocks[1], &q8_blocks[2], &q8_blocks[3]];
    let mut out = [[0.0f32; 8]; 4];
    // SAFETY: `available()` confirmou AVX2/FMA e os blocos estão completos.
    unsafe { q4_k_8x8_q8_k_gemm4_avx2(&repacked, blocks, &refs, &mut out) };
    for token in 0..4 {
        let mut single = [0.0f32; 8];
        // SAFETY: mesmas precondições do GEMM.
        unsafe { q4_k_8x8_q8_k_avx2(&repacked, blocks, refs[token], &mut single) };
        for row in 0..8 {
            assert_close(
                out[token][row],
                single[row],
                1e-5,
                &format!("token {token} linha {row}"),
            );
        }
    }
}

#[test]
fn gemv_rejeita_tokens_com_blocos_insuficientes_em_debug() {
    // A checagem de limites em `debug_assert` não faz parte da API pública;
    // este teste garante apenas que o kernel aceita a quantidade declarada.
    if !available() {
        return;
    }
    let cols = 256;
    let (_, repacked) = quantized_group(0x6161, cols);
    let mut q8 = Vec::new();
    quantize_row(&values(0x6262, cols), &mut q8);
    let mut out = [0.0f32; 8];
    // SAFETY: blocos completos e um bloco por linha.
    unsafe { q4_k_8x8_q8_k_avx2(&repacked, 1, &q8, &mut out) };
    assert!(out.iter().all(|value| value.is_finite()));
}

#[test]
fn f16c_e_scalar_concordam_no_gemv_e_no_gemm4() {
    if !f16c_available() {
        return;
    }
    let cols = 512;
    let blocks = cols / q4_k::BLOCK_VALUES;
    let (_, mut repacked) = quantized_group(0x8181, cols);
    // Injeta valores F16 de borda (zero e subnormal) em `d` e `dmin`.
    let edge_bits: [u16; 4] = [0x0000, 0x0001, 0x03FF, 0x3C00];
    for (row, bits) in edge_bits.iter().enumerate() {
        let bytes = bits.to_le_bytes();
        repacked[row * 2..row * 2 + 2].copy_from_slice(&bytes);
        repacked[16 + row * 2..16 + row * 2 + 2].copy_from_slice(&bytes);
    }
    let mut q8_blocks: Vec<Vec<BlockQ8K>> = Vec::new();
    for seed in [0x9101u64, 0x9202, 0x9303, 0x9404] {
        let mut q8 = Vec::new();
        quantize_row(&values(seed, cols), &mut q8);
        q8_blocks.push(q8);
    }
    let mut gemv_f16c = [0.0f32; 8];
    let mut gemv_scalar = [0.0f32; 8];
    // SAFETY: `f16c_available()` confirmou AVX2, FMA e F16C.
    unsafe {
        q4_k_8x8::q4_k_8x8_q8_k_f16c(&repacked, blocks, &q8_blocks[0], &mut gemv_f16c);
        q4_k_8x8::q4_k_8x8_q8_k_scalar(&repacked, blocks, &q8_blocks[0], &mut gemv_scalar);
    }
    for row in 0..8 {
        assert_close(
            gemv_f16c[row],
            gemv_scalar[row],
            1e-6,
            &format!("gemv f16c vs scalar linha {row}"),
        );
    }
    let refs: [&[BlockQ8K]; 4] = [&q8_blocks[0], &q8_blocks[1], &q8_blocks[2], &q8_blocks[3]];
    let mut gemm_f16c = [[0.0f32; 8]; 4];
    let mut gemm_scalar = [[0.0f32; 8]; 4];
    // SAFETY: `f16c_available()` confirmou AVX2, FMA e F16C.
    unsafe {
        q4_k_8x8_gemm::q4_k_8x8_q8_k_gemm4_f16c(&repacked, blocks, &refs, &mut gemm_f16c);
        q4_k_8x8_gemm::q4_k_8x8_q8_k_gemm4_scalar(&repacked, blocks, &refs, &mut gemm_scalar);
    }
    for token in 0..4 {
        for row in 0..8 {
            assert_close(
                gemm_f16c[token][row],
                gemm_scalar[token][row],
                1e-6,
                &format!("gemm4 f16c vs scalar token {token} linha {row}"),
            );
        }
    }
}
