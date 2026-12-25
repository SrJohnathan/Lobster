//! Testes de paridade do GEMM 8×4 (VNNI e AVX2) contra o produto por token.

use super::*;
use crate::q8_0_int::quantize;
use crate::q8_0_int::repack::Packed;

// Pesos com escalas variadas, quants negativos e -128 (0x80).
fn weights(rows: usize, cols: usize) -> Vec<u8> {
    let mut data = vec![0u8; rows * cols / 32 * 34];
    for (index, block) in data.chunks_exact_mut(34).enumerate() {
        let scale = [0x3800u16, 0x3400, 0x3c00, 0xb800][index % 4];
        block[..2].copy_from_slice(&scale.to_le_bytes());
        for (offset, byte) in block[2..].iter_mut().enumerate() {
            *byte = ((index * 31 + offset * 17) % 256) as u8;
        }
    }
    data
}

#[test]
fn vnni_e_avx2_concordam_com_dot_por_token() {
    if !crate::simd_avx2::f16c_available() {
        return;
    }
    let (rows, cols) = (16usize, 512usize);
    let packed = Packed::new(&weights(rows, cols), rows, cols, None).expect("repack");
    let inputs: Vec<Vec<Block>> = [0x51u64, 0x62, 0x73, 0x84]
        .iter()
        .map(|&seed| {
            let values: Vec<f32> = (0..cols)
                .map(|i| (((i as u64 * 37 + seed) % 97) as f32 - 48.0) / 24.0)
                .collect();
            quantize(&values).expect("ativação")
        })
        .collect();
    let refs: [&[Block]; 4] = [&inputs[0], &inputs[1], &inputs[2], &inputs[3]];
    for group in 0..rows / 8 {
        let blocks = packed.group_blocks(group);
        let expected: Vec<[f32; 8]> = refs
            .iter()
            .map(|x| {
                // SAFETY: F16C/AVX2/FMA detectados e blocos completos.
                unsafe { packed.dot(group, x) }
            })
            .collect();
        let mut avx2_out = [[0.0f32; 8]; 4];
        // SAFETY: F16C/AVX2/FMA detectados e blocos completos.
        unsafe { gemm4_avx2(blocks, refs, &mut avx2_out) };
        for token in 0..4 {
            for row in 0..8 {
                let reference = expected[token][row];
                let tolerance = 1e-4 * (1.0 + reference.abs());
                assert!(
                    (avx2_out[token][row] - reference).abs() <= tolerance,
                    "AVX2 grupo {group} token {token} linha {row}: {} vs {reference}",
                    avx2_out[token][row]
                );
            }
        }
        if crate::simd_avx2::vnni_available() {
            let mut vnni_out = [[0.0f32; 8]; 4];
            // SAFETY: F16C/AVX2/FMA/VNNI detectados e blocos completos.
            unsafe { gemm4_vnni(blocks, refs, &mut vnni_out) };
            for token in 0..4 {
                for row in 0..8 {
                    let reference = expected[token][row];
                    let tolerance = 1e-4 * (1.0 + reference.abs());
                    assert!(
                        (vnni_out[token][row] - reference).abs() <= tolerance,
                        "VNNI grupo {group} token {token} linha {row}: {} vs {reference}",
                        vnni_out[token][row]
                    );
                }
            }
        }
    }
}
