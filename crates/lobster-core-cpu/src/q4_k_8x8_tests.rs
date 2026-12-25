//! Testes do layout repackado Q4_K 8×8 (sem depender de AVX2).

use super::*;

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

/// Extrai escala e mínimo de 6 bits do bloco Q4_K original (referência).
fn original_scale_min(scales: &[u8; 12], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let scale = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let min = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (scale, min)
    }
}

#[test]
fn repack_preserva_escalas_e_quants_por_linha() {
    let (rows, cols) = (8, 512);
    let raw = values(0x1234, rows * cols);
    let blocks_per_row = cols / q4_k::BLOCK_VALUES;
    let mut original = vec![0u8; rows * blocks_per_row * q4_k::BLOCK_BYTES];
    let row_bytes = blocks_per_row * q4_k::BLOCK_BYTES;
    for row in 0..rows {
        let row_values = &raw[row * cols..(row + 1) * cols];
        let start = row * row_bytes;
        q4_k::quantize_row(row_values, &mut original[start..start + row_bytes])
            .expect("quantizar Q4_K de referência");
    }
    let repacked = repack(&original, rows, cols).expect("repack");
    assert_eq!(repacked.len(), original.len());
    assert_eq!(repacked.len(), blocks_per_row * GROUP_BYTES);

    for block in 0..blocks_per_row {
        let group_block = &repacked[block * GROUP_BYTES..(block + 1) * GROUP_BYTES];
        for row in 0..rows {
            let src_start = (row * blocks_per_row + block) * q4_k::BLOCK_BYTES;
            let src = &original[src_start..src_start + q4_k::BLOCK_BYTES];
            assert_eq!(&group_block[row * 2..row * 2 + 2], &src[0..2]);
            assert_eq!(&group_block[16 + row * 2..16 + row * 2 + 2], &src[2..4]);
            let mut scales = [0u8; 12];
            scales.copy_from_slice(&src[4..16]);
            for sub_block in 0..8 {
                assert_eq!(
                    packed_scale_min(group_block, row, sub_block),
                    original_scale_min(&scales, sub_block),
                    "bloco {block} linha {row} sub-bloco {sub_block}"
                );
            }
            for index in 0..128 {
                assert_eq!(
                    packed_qs_byte(group_block, row, index),
                    src[16 + index],
                    "qs bloco {block} linha {row} byte {index}"
                );
            }
        }
    }
}

#[test]
fn repack_agrupa_linhas_em_blocos_de_oito() {
    let (rows, cols) = (16, 256);
    let block_bytes = q4_k::BLOCK_BYTES;
    let mut data = vec![0u8; rows * block_bytes];
    for row in 0..rows {
        data[row * block_bytes] = row as u8;
        data[row * block_bytes + 2] = (100 + row) as u8;
    }
    let repacked = repack(&data, rows, cols).expect("repack");
    assert_eq!(repacked.len(), 2 * GROUP_BYTES);
    for group in 0..2 {
        let block = &repacked[group * GROUP_BYTES..(group + 1) * GROUP_BYTES];
        for row in 0..8 {
            let source_row = group * 8 + row;
            assert_eq!(block[row * 2], source_row as u8);
            assert_eq!(block[16 + row * 2], (100 + source_row) as u8);
        }
    }
}

#[test]
fn repack_rejeita_forma_ou_tamanho_invalido() {
    assert!(repack(&[0u8; 144 * 4], 4, 256).is_none());
    assert!(repack(&[0u8; 144 * 8], 8, 128).is_none());
    assert!(repack(&[0u8; 143], 8, 256).is_none());
    assert_eq!(repacked_bytes(8, 256), Some(GROUP_BYTES));
    assert!(!eligible(7, 256));
    assert!(!eligible(8, 128));
}

#[test]
fn repack_paralelo_concorda_com_serial() {
    // 1024 × 512 Q4_K = 294.912 bytes, acima do limiar paralelo.
    let (rows, cols) = (1024, 512);
    let raw = values(0x4321, rows * cols);
    let blocks_per_row = cols / q4_k::BLOCK_VALUES;
    let row_bytes = blocks_per_row * q4_k::BLOCK_BYTES;
    let mut original = vec![0u8; rows * row_bytes];
    for row in 0..rows {
        let start = row * row_bytes;
        q4_k::quantize_row(
            &raw[row * cols..(row + 1) * cols],
            &mut original[start..start + row_bytes],
        )
        .expect("quantizar Q4_K de referência");
    }
    assert!(repacked_bytes(rows, cols).expect("bytes") >= PARALLEL_REPACK_MIN_BYTES);
    let serial = repack(&original, rows, cols).expect("repack serial");
    let pool = crate::pool::SpinPool::new(4).expect("pool");
    let parallel = repack_with_pool(&original, rows, cols, Some(&pool)).expect("repack paralelo");
    assert_eq!(serial, parallel);
}
