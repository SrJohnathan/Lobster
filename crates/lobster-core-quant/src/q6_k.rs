//! Blocos Q6_K: 256 valores em 210 bytes com 16 sub-blocos de 16.
//!
//! Layout portado de `ggml-common.h` e `ggml-quants.c` do llama.cpp (licença
//! MIT): `ql` (128 bytes com nibbles baixos), `qh` (64 bytes com os 2 bits
//! altos), `scales` (16 `int8`) e `d` (F16). Cada valor é
//! `d * scales[g] * (q - 32)`, com `q` de 6 bits sem sinal.

use crate::error::QuantError;
use crate::f16::F16;

/// Valores representados por um bloco Q6_K.
pub const BLOCK_VALUES: usize = 256;
/// Bytes ocupados por um bloco Q6_K.
pub const BLOCK_BYTES: usize = 210;
/// Deslocamento de `ql` no bloco.
const QL_OFFSET: usize = 0;
/// Deslocamento de `qh` no bloco.
const QH_OFFSET: usize = 128;
/// Deslocamento de `scales` no bloco.
const SCALES_OFFSET: usize = 192;
/// Deslocamento de `d` no bloco.
const D_OFFSET: usize = 208;
/// Nome do formato usado nas mensagens de erro.
const FORMAT: &str = "Q6_K";

/// Decodifica um bloco Q6_K nos 256 valores correspondentes.
pub fn dequantize_block(block: &[u8; BLOCK_BYTES], output: &mut [f32; BLOCK_VALUES]) {
    let d = F16::from_bits(u16::from_le_bytes([block[D_OFFSET], block[D_OFFSET + 1]])).to_f32();
    let ql = &block[QL_OFFSET..QH_OFFSET];
    let qh = &block[QH_OFFSET..SCALES_OFFSET];
    let scales = &block[SCALES_OFFSET..D_OFFSET];

    for half in 0..2 {
        let ql_base = half * 64;
        let qh_base = half * 32;
        let scale_base = half * 8;
        let out_base = half * 128;
        for l in 0..32 {
            let sub = l / 16;
            let qh_byte = qh[qh_base + l];
            let ql_low = ql[ql_base + l];
            let ql_high = ql[ql_base + 32 + l];
            let q1 = (i32::from(ql_low & 0x0F) | (i32::from(qh_byte & 3) << 4)) - 32;
            let q2 = (i32::from(ql_high & 0x0F) | (i32::from((qh_byte >> 2) & 3) << 4)) - 32;
            let q3 = (i32::from(ql_low >> 4) | (i32::from((qh_byte >> 4) & 3) << 4)) - 32;
            let q4 = (i32::from(ql_high >> 4) | (i32::from((qh_byte >> 6) & 3) << 4)) - 32;
            let scale = |offset: usize| f32::from(scales[scale_base + offset] as i8);
            output[out_base + l] = d * scale(sub) * q1 as f32;
            output[out_base + l + 32] = d * scale(sub + 2) * q2 as f32;
            output[out_base + l + 64] = d * scale(sub + 4) * q3 as f32;
            output[out_base + l + 96] = d * scale(sub + 6) * q4 as f32;
        }
    }
}

/// Codifica 256 valores em um bloco Q6_K de referência.
///
/// Cada grupo de 16 valores é normalizado por `escala = max|x| / 31`; as
/// escalas são quantizadas em `int8` positivos (0..127) e os quants em 6 bits
/// centrados em 32. É um quantizador escalar determinístico para testes e
/// validação de ida e volta — não é bit a bit igual ao do llama.cpp.
pub fn quantize_block(values: &[f32; BLOCK_VALUES], output: &mut [u8; BLOCK_BYTES]) {
    let mut clean = [0.0f32; BLOCK_VALUES];
    for (slot, &raw) in clean.iter_mut().zip(values.iter()) {
        *slot = if raw.is_finite() { raw } else { 0.0 };
    }

    let mut scales_f = [0.0f32; 16];
    let mut max_scale = 0.0f32;
    for group in 0..16 {
        let mut amax = 0.0f32;
        for &value in &clean[group * 16..group * 16 + 16] {
            amax = amax.max(value.abs());
        }
        let scale = amax / 31.0;
        scales_f[group] = scale;
        max_scale = max_scale.max(scale);
    }

    let d = F16::from_f32(max_scale / 127.0);
    let d_value = d.to_f32();
    let mut scales = [0i8; 16];
    for (group, scale_slot) in scales.iter_mut().enumerate() {
        *scale_slot = if d_value > 0.0 {
            (scales_f[group] / d_value).round().clamp(0.0, 127.0) as i8
        } else {
            0
        };
    }

    let mut levels = [0u8; BLOCK_VALUES];
    for (group, &scale_byte) in scales.iter().enumerate() {
        let scale = d_value * f32::from(scale_byte);
        let values = &clean[group * 16..group * 16 + 16];
        let slots = &mut levels[group * 16..group * 16 + 16];
        for (&value, slot) in values.iter().zip(slots.iter_mut()) {
            let q = if scale == 0.0 {
                32
            } else {
                (value / scale).round().clamp(-32.0, 31.0) as i32 + 32
            };
            *slot = q as u8;
        }
    }

    for half in 0..2 {
        let base = half * 128;
        let ql_base = QL_OFFSET + half * 64;
        let qh_base = QH_OFFSET + half * 32;
        for l in 0..32 {
            let q1 = levels[base + l];
            let q2 = levels[base + l + 32];
            let q3 = levels[base + l + 64];
            let q4 = levels[base + l + 96];
            output[ql_base + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
            output[ql_base + 32 + l] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
            output[qh_base + l] =
                (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6);
        }
    }
    for (index, &scale) in scales.iter().enumerate() {
        output[SCALES_OFFSET + index] = scale as u8;
    }
    output[D_OFFSET..D_OFFSET + 2].copy_from_slice(&d.to_bits().to_le_bytes());
}

/// Decodifica todos os blocos de `data` para `output`.
///
/// # Errors
///
/// Retorna [`QuantError::InvalidByteLength`] se `data` não for múltiplo de 210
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
/// 256 valores ou [`QuantError::ByteCountMismatch`] se `output` não tiver 210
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
