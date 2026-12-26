//! Blocos IQ4_NL: 32 valores em 18 bytes com tabela não linear de 16 níveis.
//!
//! Layout portado de `ggml-common.h` e `ggml-quants.c` do llama.cpp (licença
//! MIT): `d` (F16) e 16 bytes com dois índices de 4 bits cada (`qs`). O
//! nibble baixo de `qs[j]` gera o valor `j` e o nibble alto o valor `j + 16`;
//! cada índice é traduzido pela tabela `kvalues_iq4nl`.

use crate::error::QuantError;
use crate::f16::F16;

/// Valores representados por um bloco IQ4_NL.
pub const BLOCK_VALUES: usize = 32;
/// Bytes ocupados por um bloco IQ4_NL.
pub const BLOCK_BYTES: usize = 18;
/// Tabela dos 16 níveis não lineares (`kvalues_iq4nl` do ggml).
pub const KVALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
/// Nome do formato usado nas mensagens de erro.
const FORMAT: &str = "IQ4_NL";

/// Decodifica um bloco IQ4_NL nos 32 valores correspondentes.
///
/// Cada byte de `qs` guarda dois índices de 4 bits: o baixo vai para a
/// posição `j` e o alto para `j + 16`, ambos multiplicados por `d`.
pub fn dequantize_block(block: &[u8; BLOCK_BYTES], output: &mut [f32; BLOCK_VALUES]) {
    let d = F16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    let qs = &block[2..BLOCK_BYTES];
    for (j, &packed) in qs.iter().enumerate() {
        output[j] = d * f32::from(KVALUES[usize::from(packed & 0x0F)]);
        output[j + BLOCK_VALUES / 2] = d * f32::from(KVALUES[usize::from(packed >> 4)]);
    }
}

/// Decodifica todos os blocos de `data` para `output`.
///
/// # Errors
///
/// Retorna [`QuantError::InvalidByteLength`] se `data` não for múltiplo de 18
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

/// Decodifica um único bloco IQ4_NL de uma linha mapeada, sem copiar a linha.
///
/// Retorna `None` quando `block_index * 18` ultrapassa `data`.
pub fn block_at(data: &[u8], block_index: usize) -> Option<[f32; BLOCK_VALUES]> {
    let start = block_index.checked_mul(BLOCK_BYTES)?;
    let bytes = data.get(start..start + BLOCK_BYTES)?;
    let mut block = [0u8; BLOCK_BYTES];
    block.copy_from_slice(bytes);
    let mut values = [0.0f32; BLOCK_VALUES];
    dequantize_block(&block, &mut values);
    Some(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapeia_nibbles_baixo_e_alto_na_tabela() {
        let mut block = [0u8; BLOCK_BYTES];
        block[0..2].copy_from_slice(&F16::from_f32(0.5).to_bits().to_le_bytes());
        block[2] = 0x80;
        block[3] = 0x1F;
        let mut values = [0.0f32; BLOCK_VALUES];
        dequantize_block(&block, &mut values);
        assert_eq!(values[0], -63.5);
        assert_eq!(values[1], 56.5);
        assert_eq!(values[2], -63.5);
        assert_eq!(values[16], 0.5);
        assert_eq!(values[17], -52.0);
        assert_eq!(values[18], -63.5);
        assert_eq!(block_at(&block[..], 0).expect("bloco")[16], 0.5);
        assert!(block_at(&block[..], 1).is_none());
    }
}
