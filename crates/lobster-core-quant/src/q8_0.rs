//! Blocos Q8_0: 32 valores em 34 bytes (`d` em F16 + 32 quants `int8`).
//!
//! Layout portado de `ggml-common.h` e `ggml-quants.c` do llama.cpp (licença
//! MIT): `valor[i] = d * qs[i]`, com `d` em little-endian e `qs` em
//! complemento de dois.

use crate::error::QuantError;
use crate::f16::F16;

/// Valores representados por um bloco Q8_0.
pub const BLOCK_VALUES: usize = 32;
/// Bytes ocupados por um bloco Q8_0.
pub const BLOCK_BYTES: usize = 34;
/// Nome do formato usado nas mensagens de erro.
const FORMAT: &str = "Q8_0";

/// Decodifica um bloco Q8_0 nos 32 valores correspondentes.
///
/// Os dois primeiros bytes guardam `d` em F16 little-endian; os 32 bytes
/// seguintes são os quants `int8` na ordem dos elementos.
pub fn dequantize_block(block: &[u8; BLOCK_BYTES], output: &mut [f32; BLOCK_VALUES]) {
    let d = F16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    for (index, slot) in output.iter_mut().enumerate() {
        *slot = d * f32::from(block[2 + index] as i8);
    }
}

/// Codifica 32 valores em um bloco Q8_0 de referência.
///
/// Segue `quantize_row_q8_0_ref` do ggml: `d = max|x| / 127` e cada quant é o
/// inteiro mais próximo de `x / d`. Valores não finitos são tratados como zero.
pub fn quantize_block(values: &[f32; BLOCK_VALUES], output: &mut [u8; BLOCK_BYTES]) {
    let mut amax = 0.0f32;
    for &value in values {
        if value.is_finite() {
            let abs = value.abs();
            if abs > amax {
                amax = abs;
            }
        }
    }
    let d = if amax.is_finite() { amax / 127.0 } else { 0.0 };
    let inverse = if d > 0.0 { 1.0 / d } else { 0.0 };
    output[0..2].copy_from_slice(&F16::from_f32(d).to_bits().to_le_bytes());
    for (index, &value) in values.iter().enumerate() {
        let q = if inverse == 0.0 || !value.is_finite() {
            0
        } else {
            (value * inverse).round().clamp(-127.0, 127.0) as i8
        };
        output[2 + index] = q as u8;
    }
}

/// Decodifica todos os blocos de `data` para `output`.
///
/// # Errors
///
/// Retorna [`QuantError::InvalidByteLength`] se `data` não for múltiplo de 34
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
/// 32 valores ou [`QuantError::ByteCountMismatch`] se `output` não tiver 34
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
