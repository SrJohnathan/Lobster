//! Testes do repack Q6_K 8×8 expandido.

use super::*;
use lobster_core_quant::q6_k;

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

fn quantized_group(seed: u64, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let rows = GROUP_ROWS;
    let raw = values(seed, rows * cols);
    let blocks = cols / q6_k::BLOCK_VALUES;
    let row_bytes = blocks * q6_k::BLOCK_BYTES;
    let mut original = vec![0u8; rows * row_bytes];
    for row in 0..rows {
        let start = row * cols;
        let out_start = row * row_bytes;
        q6_k::quantize_row(
            &raw[start..start + cols],
            &mut original[out_start..out_start + row_bytes],
        )
        .expect("quantizar Q6_K");
    }
    let repacked = repack(&original, rows, cols).expect("repack");
    (original, repacked)
}

#[test]
fn repack_tem_tamanho_e_forma_elegiveis() {
    assert_eq!(BLOCK_BYTES, 2224);
    assert_eq!(repacked_bytes(8, 256), Some(BLOCK_BYTES));
    assert_eq!(repacked_bytes(16, 512), Some(2 * 2 * BLOCK_BYTES));
    assert!(repacked_bytes(12, 256).is_none());
    assert!(repacked_bytes(8, 128).is_none());
    assert!(repack(&[0u8; 10], 8, 256).is_none());
}

#[test]
fn repack_preserva_d_escalas_e_quants_por_linha() {
    let cols = 512;
    let blocks = cols / q6_k::BLOCK_VALUES;
    let (original, repacked) = quantized_group(0x4321, cols);
    let row_bytes = blocks * q6_k::BLOCK_BYTES;
    for block in 0..blocks {
        let packed = &repacked[block * BLOCK_BYTES..(block + 1) * BLOCK_BYTES];
        for row in 0..GROUP_ROWS {
            let source = &original[row * row_bytes + block * q6_k::BLOCK_BYTES..];
            assert_eq!(
                &packed[D_OFFSET + row * 2..D_OFFSET + row * 2 + 2],
                &source[208..210]
            );
            for group in 0..SCALE_GROUPS {
                assert_eq!(
                    packed[SCALES_OFFSET + group * GROUP_ROWS + row],
                    source[192 + group]
                );
            }
            // Decodifica o valor esperado pela referência e confere o quant
            // centralizado gravado no layout.
            let mut group_sums = [0i64; SCALE_GROUPS];
            for col in 0..q6_k::BLOCK_VALUES {
                let half = col / 128;
                let rem = col % 128;
                let l = rem % 32;
                let qh_byte = source[128 + half * 32 + l];
                let ql_low = source[half * 64 + l];
                let ql_high = source[half * 64 + 32 + l];
                let expected = i32::from(match rem / 32 {
                    0 => (ql_low & 0x0F) | ((qh_byte & 0x03) << 4),
                    1 => (ql_high & 0x0F) | (((qh_byte >> 2) & 0x03) << 4),
                    2 => (ql_low >> 4) | (((qh_byte >> 4) & 0x03) << 4),
                    _ => (ql_high >> 4) | (((qh_byte >> 6) & 0x03) << 4),
                }) - 32;
                assert_eq!(
                    i32::from(packed_value(packed, row, col)),
                    expected,
                    "linha {row} coluna {col}"
                );
                group_sums[col / 16] += i64::from(expected);
            }
            let mut corr = 0i64;
            for (group, &sum) in group_sums.iter().enumerate() {
                let scale = i64::from(source[192 + group] as i8);
                corr += scale * sum;
            }
            let start = CORR_OFFSET + row * 4;
            let stored = i32::from_le_bytes(packed[start..start + 4].try_into().expect("4 bytes"));
            assert_eq!(i64::from(stored), -corr * 128, "correção linha {row}");
        }
    }
}

#[test]
fn repack_paralelo_concorda_com_serial() {
    // 32 grupos × 4 blocos × 2224 bytes = 284 KiB, acima do limiar paralelo.
    let rows = 256;
    let cols = 1024;
    assert!(
        repacked_bytes(rows, cols).expect("bytes") >= crate::q4_k_8x8::PARALLEL_REPACK_MIN_BYTES
    );
    let raw = values(0x9999, rows * cols);
    let blocks = cols / q6_k::BLOCK_VALUES;
    let row_bytes = blocks * q6_k::BLOCK_BYTES;
    let mut original = vec![0u8; rows * row_bytes];
    for row in 0..rows {
        let start = row * cols;
        let out_start = row * row_bytes;
        q6_k::quantize_row(
            &raw[start..start + cols],
            &mut original[out_start..out_start + row_bytes],
        )
        .expect("quantizar Q6_K");
    }
    let serial = repack(&original, rows, cols).expect("serial");
    let pool = crate::pool::SpinPool::new(4).expect("pool");
    let parallel = repack_with_pool(&original, rows, cols, Some(&pool)).expect("paralelo");
    assert_eq!(serial, parallel);
}
