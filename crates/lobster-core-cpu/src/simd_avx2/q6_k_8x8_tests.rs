//! Testes do GEMM4 Q6_K 8×8 (AVX2/VNNI) contra a referência escalar Q8_K.

use super::*;
use crate::q6_k_8x8::{BLOCK_BYTES, GROUP_ROWS, repack};
use crate::q8k::{BlockQ8K, quantize_row_into, quantize_row_unsigned_into};
use crate::q8k_ref;
use lobster_core_quant::q6_k;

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

/// Quantiza 8 linhas Q6_K e devolve os bytes originais e o grupo repackado.
fn quantized_group(seed: u64, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let raw = values(seed, GROUP_ROWS * cols);
    let blocks = cols / q6_k::BLOCK_VALUES;
    let row_bytes = blocks * q6_k::BLOCK_BYTES;
    let mut original = vec![0u8; GROUP_ROWS * row_bytes];
    for row in 0..GROUP_ROWS {
        let start = row * cols;
        let out_start = row * row_bytes;
        q6_k::quantize_row(
            &raw[start..start + cols],
            &mut original[out_start..out_start + row_bytes],
        )
        .expect("quantizar Q6_K");
    }
    let repacked = repack(&original, GROUP_ROWS, cols).expect("repack");
    (original, repacked)
}

fn assert_close(actual: f32, expected: f32, tolerance: f32, label: &str) {
    let limit = tolerance * (1.0 + expected.abs());
    assert!(
        (actual - expected).abs() <= limit,
        "{label}: obtido {actual}, esperado {expected} (limite {limit})"
    );
}

/// Confere uma saída de 8 linhas contra a referência escalar.
fn check_rows(original: &[u8], cols: usize, q8: &[BlockQ8K], out: &[f32; 8], label: &str) {
    let blocks = cols / q6_k::BLOCK_VALUES;
    let row_bytes = blocks * q6_k::BLOCK_BYTES;
    for row in 0..GROUP_ROWS {
        let expected =
            q8k_ref::dot_q6_k_q8_k(&original[row * row_bytes..(row + 1) * row_bytes], q8);
        assert_close(out[row], expected, 1e-4, &format!("{label} linha {row}"));
    }
}

#[test]
fn gemm4_8x8_vnni_avx2_e_scalar_batem_com_referencia() {
    if !available() {
        return;
    }
    let cols = 512;
    let blocks = cols / q6_k::BLOCK_VALUES;
    let (original, repacked) = quantized_group(0x6C63, cols);
    assert_eq!(repacked.len(), blocks * BLOCK_BYTES);
    let mut q8_signed: Vec<Vec<BlockQ8K>> = Vec::new();
    let mut q8_blocks: Vec<Vec<BlockQ8K>> = Vec::new();
    for seed in [0x7101u64, 0x7202, 0x7303, 0x7404] {
        let data = values(seed, cols);
        let mut signed = Vec::new();
        quantize_row_into(&data, &mut signed);
        q8_signed.push(signed);
        let mut q8 = Vec::new();
        quantize_row_unsigned_into(&data, &mut q8);
        q8_blocks.push(q8);
    }
    let refs: [&[BlockQ8K]; 4] = [&q8_blocks[0], &q8_blocks[1], &q8_blocks[2], &q8_blocks[3]];
    let mut avx2_scalar = [[0.0f32; 8]; 4];
    let mut avx2_f16c = [[0.0f32; 8]; 4];
    let mut vnni = [[0.0f32; 8]; 4];
    // SAFETY: os blocos estão completos e os recursos foram detectados.
    unsafe {
        q6_k_8x8_gemm::gemm4_avx2_scalar(&repacked, blocks, &refs, &mut avx2_scalar);
        if f16c_available() {
            q6_k_8x8_gemm::gemm4_avx2_f16c(&repacked, blocks, &refs, &mut avx2_f16c);
        }
        if vnni_available() {
            if f16c_available() {
                q6_k_8x8_gemm::gemm4_vnni_f16c(&repacked, blocks, &refs, &mut vnni);
            } else {
                q6_k_8x8_gemm::gemm4_vnni_scalar(&repacked, blocks, &refs, &mut vnni);
            }
        }
    }
    for token in 0..4 {
        check_rows(
            &original,
            cols,
            &q8_signed[token],
            &avx2_scalar[token],
            &format!("gemm4 avx2 scalar token {token}"),
        );
        if f16c_available() {
            check_rows(
                &original,
                cols,
                &q8_signed[token],
                &avx2_f16c[token],
                &format!("gemm4 avx2 f16c token {token}"),
            );
            for row in 0..GROUP_ROWS {
                assert_close(
                    avx2_f16c[token][row],
                    avx2_scalar[token][row],
                    1e-6,
                    &format!("f16c vs scalar token {token} linha {row}"),
                );
            }
        }
        if vnni_available() {
            check_rows(
                &original,
                cols,
                &q8_signed[token],
                &vnni[token],
                &format!("gemm4 vnni token {token}"),
            );
        }
    }
}
