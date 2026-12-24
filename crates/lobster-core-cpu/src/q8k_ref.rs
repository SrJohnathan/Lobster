//! Referência escalar dos produtos K-quant × Q8_K para validar os kernels SIMD.
//!
//! Segue a matemática dos produtos genéricos de `ggml-cpu/quants.c`
//! (llama.cpp, MIT), acumulando em inteiro por bloco e convertendo para `f32`
//! no fim de cada bloco.

use lobster_core_quant::{q4_k, q6_k};

use crate::q8k::{BlockQ8K, read_f16};

/// Extrai escala e mínimo de 6 bits da sub-posição `j` (0..8) do Q4_K.
fn scale_min(scales: &[u8; 12], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let scale = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let min = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (scale, min)
    }
}

/// Produto escalar Q4_K × Q8_K em aritmética inteira por bloco.
pub(crate) fn dot_q4_k_q8_k(row: &[u8], q8: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (block, y) in row.chunks_exact(q4_k::BLOCK_BYTES).zip(q8) {
        let d = read_f16(&block[0..2]) * y.d;
        let dmin = read_f16(&block[2..4]) * y.d;
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&block[4..16]);
        let qs = &block[16..q4_k::BLOCK_BYTES];
        let mut total = 0i32;
        let mut min_sum = 0i32;
        for j in 0..8 {
            let (scale, min) = scale_min(&scales, j);
            let group = j / 2;
            let high = j % 2 == 1;
            let mut dot = 0i32;
            for l in 0..32 {
                let byte = qs[group * 32 + l];
                let quant = if high { byte >> 4 } else { byte & 0x0F };
                dot += i32::from(quant) * i32::from(y.qs[j * 32 + l]);
            }
            total += i32::from(scale) * dot;
            let bsum = i32::from(y.bsums[2 * j]) + i32::from(y.bsums[2 * j + 1]);
            min_sum += i32::from(min) * bsum;
        }
        sumf += d * total as f32 - dmin * min_sum as f32;
    }
    sumf
}

/// Produto escalar Q6_K × Q8_K em aritmética inteira por bloco.
pub(crate) fn dot_q6_k_q8_k(row: &[u8], q8: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (block, y) in row.chunks_exact(q6_k::BLOCK_BYTES).zip(q8) {
        let d = read_f16(&block[208..210]) * y.d;
        let ql = &block[0..128];
        let qh = &block[128..192];
        let mut total = 0i32;
        for group in 0..16 {
            let scale = i32::from(block[192 + group] as i8);
            let mut dot = 0i32;
            for i in 0..16 {
                let index = group * 16 + i;
                let half = index / 128;
                let rem = index % 128;
                let l = rem % 32;
                let ql_base = half * 64;
                let qh_byte = qh[half * 32 + l];
                let quant = match rem / 32 {
                    0 => (i32::from(ql[ql_base + l] & 0x0F) | (i32::from(qh_byte & 3) << 4)) - 32,
                    1 => {
                        (i32::from(ql[ql_base + 32 + l] & 0x0F)
                            | (i32::from((qh_byte >> 2) & 3) << 4))
                            - 32
                    }
                    2 => {
                        (i32::from(ql[ql_base + l] >> 4) | (i32::from((qh_byte >> 4) & 3) << 4))
                            - 32
                    }
                    _ => {
                        (i32::from(ql[ql_base + 32 + l] >> 4)
                            | (i32::from((qh_byte >> 6) & 3) << 4))
                            - 32
                    }
                };
                dot += quant * i32::from(y.qs[index]);
            }
            total += scale * dot;
        }
        sumf += d * total as f32;
    }
    sumf
}
