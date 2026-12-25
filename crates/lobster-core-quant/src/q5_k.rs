//! Decodificação de referência dos blocos Q5_K do GGML (layout MIT).

use crate::{F16, q4_k};

/// Valores representados por um bloco Q5_K.
pub const BLOCK_VALUES: usize = 256;
/// Bytes ocupados por um bloco Q5_K.
pub const BLOCK_BYTES: usize = 176;

/// Decodifica um bloco Q5_K para F32, preservando a ordem das subescalas.
pub fn dequantize_block(block: &[u8; BLOCK_BYTES], output: &mut [f32; BLOCK_VALUES]) {
    let d = F16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    let dmin = F16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
    let mut scales = [0; 12];
    scales.copy_from_slice(&block[4..16]);
    let high = &block[16..48];
    let low = &block[48..];
    for group in 0..4 {
        for half in 0..2 {
            let (scale, min) = q4_k::scale_min(&scales, group * 2 + half);
            let multiplier = d * f32::from(scale);
            let bias = dmin * f32::from(min);
            for lane in 0..32 {
                let packed = low[group * 32 + lane];
                let nibble = if half == 0 { packed & 15 } else { packed >> 4 };
                let bit = (high[lane] >> (group * 2 + half)) & 1;
                output[group * 64 + half * 32 + lane] =
                    multiplier * f32::from(nibble + 16 * bit) - bias;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_high_bits_and_minimum_per_group() {
        let mut block = [0u8; BLOCK_BYTES];
        block[0..2].copy_from_slice(&F16::from_f32(1.0).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&F16::from_f32(0.5).to_bits().to_le_bytes());
        block[4..16].fill(1);
        block[16] = 0b1000_0001;
        block[48] = 0x32;
        let mut values = [0.0; BLOCK_VALUES];
        dequantize_block(&block, &mut values);
        assert_eq!(values[0], 17.5);
        assert_eq!(values[32], 2.5);
        assert_eq!(values[224], 16.0);
        assert_eq!(values[1], -0.5);
    }
}
