//! Blocos IQ4_XS: 256 valores em 136 bytes com 8 sub-blocos de 32.
//!
//! Layout portado de `ggml-common.h` e `ggml-quants.c` do llama.cpp (licença
//! MIT): `d` (F16), `scales_h` (`u16` little-endian com 2 bits de escala por
//! sub-bloco), `scales_l` (4 bytes com 4 bits de escala por sub-bloco) e
//! `qs` (128 bytes). A sub-escala `ls` tem 6 bits; cada valor é
//! `d * (ls - 32) * kvalues_iq4nl[nibble]`.

use crate::error::QuantError;
use crate::f16::F16;
use crate::iq4_nl::KVALUES;

/// Valores representados por um bloco IQ4_XS.
pub const BLOCK_VALUES: usize = 256;
/// Bytes ocupados por um bloco IQ4_XS.
pub const BLOCK_BYTES: usize = 136;
/// Deslocamento de `scales_h` no bloco.
const SCALES_H_OFFSET: usize = 2;
/// Deslocamento de `scales_l` no bloco.
const SCALES_L_OFFSET: usize = 4;
/// Deslocamento de `qs` no bloco.
const QS_OFFSET: usize = 8;
/// Nome do formato usado nas mensagens de erro.
const FORMAT: &str = "IQ4_XS";

/// Decodifica um bloco IQ4_XS nos 256 valores correspondentes.
///
/// Converte `scales_h` e `scales_l` em 8 sub-escalas de 6 bits (offset 32) e
/// expande os 16 bytes de cada sub-bloco: nibble baixo para as posições
/// `0..16` e nibble alto para `16..32`.
pub fn dequantize_block(block: &[u8; BLOCK_BYTES], output: &mut [f32; BLOCK_VALUES]) {
    let d = F16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    let scales_h = u16::from_le_bytes([block[SCALES_H_OFFSET], block[SCALES_H_OFFSET + 1]]);
    let scales_l = &block[SCALES_L_OFFSET..QS_OFFSET];
    let qs = &block[QS_OFFSET..BLOCK_BYTES];
    for ib in 0..8 {
        let low = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F);
        let high = i32::from((scales_h >> (2 * ib)) & 0x03);
        let scale = d * ((low | (high << 4)) - 32) as f32;
        let out = &mut output[ib * 32..ib * 32 + 32];
        let sub = &qs[ib * 16..ib * 16 + 16];
        for (j, &packed) in sub.iter().enumerate() {
            out[j] = scale * f32::from(KVALUES[usize::from(packed & 0x0F)]);
            out[j + 16] = scale * f32::from(KVALUES[usize::from(packed >> 4)]);
        }
    }
}

/// Decodifica todos os blocos de `data` para `output`.
///
/// # Errors
///
/// Retorna [`QuantError::InvalidByteLength`] se `data` não for múltiplo de 136
/// bytes ou [`QuantError::ValueCountMismatch`] se `output` não tiver um valor
/// por elemento dos blocos.
pub fn dequantize_row(data: &[u8], output: &mut [f32]) -> Result<(), QuantError> {
    if data.len() % BLOCK_BYTES != 0 {
        return Err(QuantError::InvalidByteLength {
            format: FORMAT,
            block_bytes: BLOCK_BYTES,
            actual: data.len(),
        });
    }
    let expected = data.len() / BLOCK_BYTES * BLOCK_VALUES;
    if output.len() != expected {
        return Err(QuantError::ValueCountMismatch {
            format: FORMAT,
            expected,
            actual: output.len(),
        });
    }
    let mut block = [0u8; BLOCK_BYTES];
    let mut values = [0.0f32; BLOCK_VALUES];
    for (chunk, out) in data
        .chunks_exact(BLOCK_BYTES)
        .zip(output.chunks_exact_mut(BLOCK_VALUES))
    {
        block.copy_from_slice(chunk);
        dequantize_block(&block, &mut values);
        out.copy_from_slice(&values);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combina_escalas_de_6_bits_e_nibbles() {
        let mut block = [0u8; BLOCK_BYTES];
        block[0..2].copy_from_slice(&F16::from_f32(0.25).to_bits().to_le_bytes());
        // Sub-bloco 0: low = 0, high = 1 (bits 0..2) => ls = 16 => escala -4.
        // Sub-bloco 5: low = 0xA, high = 2 (bits 10..12) => ls = 42 => escala 2.5.
        let scales_h: u16 = (1 << 0) | (2 << 10);
        block[SCALES_H_OFFSET..SCALES_H_OFFSET + 2].copy_from_slice(&scales_h.to_le_bytes());
        block[SCALES_L_OFFSET + 2] = 0xA0;
        block[QS_OFFSET] = 0x71;
        block[QS_OFFSET + 5 * 16] = 0x71;
        let mut values = [0.0f32; BLOCK_VALUES];
        dequantize_block(&block, &mut values);
        assert_eq!(values[0], 416.0);
        assert_eq!(values[16], 40.0);
        assert_eq!(values[5 * 32], -260.0);
        assert_eq!(values[5 * 32 + 16], -25.0);
    }
}
