//! Blocos Q4_0: 32 valores em 18 bytes (`d` em F16 + 16 bytes com dois nibbles).
//!
//! Layout portado de `ggml-common.h` e `ggml-quants.c` do llama.cpp (licença
//! MIT): para `j` em `0..16`, o nibble baixo de `qs[j]` é o quant de `y[j]` e
//! o nibble alto é o quant de `y[j + 16]`; `valor = (quant - 8) * d`.

use crate::error::QuantError;
use crate::f16::F16;

/// Valores representados por um bloco Q4_0.
pub const BLOCK_VALUES: usize = 32;
/// Bytes ocupados por um bloco Q4_0.
pub const BLOCK_BYTES: usize = 18;
/// Nome do formato usado nas mensagens de erro.
const FORMAT: &str = "Q4_0";

/// Decodifica um bloco Q4_0 nos 32 valores correspondentes.
///
/// O primeiro par de bytes guarda `d` em F16 little-endian; os 16 bytes
/// seguintes empacotam os 32 quants sem sinal (0..15), subtraindo 8.
pub fn dequantize_block(block: &[u8; BLOCK_BYTES], output: &mut [f32; BLOCK_VALUES]) {
    let d = F16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    for j in 0..16 {
        let byte = block[2 + j];
        output[j] = (f32::from(byte & 0x0F) - 8.0) * d;
        output[j + 16] = (f32::from(byte >> 4) - 8.0) * d;
    }
}

/// Codifica 32 valores em um bloco Q4_0 de referência.
///
/// Segue `quantize_row_q4_0_ref` do ggml: `d = max_abs_value / -8` (o valor de
/// maior módulo determina o sinal de `d`) e cada quant é `x / d + 8`,
/// truncado e limitado a 15. Valores não finitos são tratados como zero.
pub fn quantize_block(values: &[f32; BLOCK_VALUES], output: &mut [u8; BLOCK_BYTES]) {
    let mut amax = 0.0f32;
    let mut max = 0.0f32;
    for &raw in values {
        let value = if raw.is_finite() { raw } else { 0.0 };
        let abs = value.abs();
        if abs > amax {
            amax = abs;
            max = value;
        }
    }
    let d = max / -8.0;
    let inverse = if d != 0.0 && d.is_finite() {
        1.0 / d
    } else {
        0.0
    };
    output[0..2].copy_from_slice(&F16::from_f32(d).to_bits().to_le_bytes());
    for j in 0..16 {
        let x0 = values[j] * inverse;
        let x1 = values[j + 16] * inverse;
        let xi0 = (x0 + 8.5).clamp(0.0, 15.0) as u8;
        let xi1 = (x1 + 8.5).clamp(0.0, 15.0) as u8;
        output[2 + j] = xi0 | (xi1 << 4);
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

/// Quantiza todos os blocos de `values` para `output`.
///
/// # Errors
///
/// Retorna [`QuantError::InvalidValueLength`] se `values` não for múltiplo de
/// 32 valores ou [`QuantError::ByteCountMismatch`] se `output` não tiver 18
/// bytes por bloco.
pub fn quantize_row(values: &[f32], output: &mut [u8]) -> Result<(), QuantError> {
    if values.len() % BLOCK_VALUES != 0 {
        return Err(QuantError::InvalidValueLength {
            format: FORMAT,
            block_values: BLOCK_VALUES,
            actual: values.len(),
        });
    }
    let expected = values.len() / BLOCK_VALUES * BLOCK_BYTES;
    if output.len() != expected {
        return Err(QuantError::ByteCountMismatch {
            format: FORMAT,
            expected,
            actual: output.len(),
        });
    }
    let mut input = [0.0f32; BLOCK_VALUES];
    let mut block = [0u8; BLOCK_BYTES];
    for (chunk, out) in values
        .chunks_exact(BLOCK_VALUES)
        .zip(output.chunks_exact_mut(BLOCK_BYTES))
    {
        input.copy_from_slice(chunk);
        quantize_block(&input, &mut block);
        out.copy_from_slice(&block);
    }
    Ok(())
}
