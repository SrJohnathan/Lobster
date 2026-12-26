//! Blocos Q5_K: 256 valores em 176 bytes com 8 sub-blocos de 32 e 5 bits.
//!
//! Layout portado de `ggml-common.h` e `ggml-quants.c` do llama.cpp (licença
//! MIT): `d` (F16), `dmin` (F16), 12 bytes de escalas/mínimos de 6 bits
//! (`scales`, mesmo formato do Q4_K), `qh` (32 bytes com o bit alto de cada
//! quant) e `qs` (128 bytes com os 4 bits baixos). Cada valor é
//! `d * escala[s] * q - dmin * minimo[s]`, com `q = nibble + 16 * bit`.

use crate::error::QuantError;
use crate::{F16, q4_k};

/// Valores representados por um bloco Q5_K.
pub const BLOCK_VALUES: usize = 256;
/// Bytes ocupados por um bloco Q5_K.
pub const BLOCK_BYTES: usize = 176;
/// Bytes de escalas/mínimos empacotados em 6 bits.
const SCALE_BYTES: usize = 12;
/// Deslocamento de `qh` no bloco.
const QH_OFFSET: usize = 16;
/// Deslocamento de `qs` no bloco.
const QS_OFFSET: usize = 48;
/// Nível máximo de um quant de 5 bits.
const MAX_QUANT: f32 = 31.0;
/// Nome do formato usado nas mensagens de erro.
const FORMAT: &str = "Q5_K";

/// Decodifica um bloco Q5_K para F32, preservando a ordem das subescalas.
///
/// O bit `group * 2 + half` de `qh[lane]` é o quinto bit do valor na
/// sub-posição `group * 2 + half`, posição `lane` dentro dos 32 valores.
pub fn dequantize_block(block: &[u8; BLOCK_BYTES], output: &mut [f32; BLOCK_VALUES]) {
    let d = F16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    let dmin = F16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
    let mut scales = [0u8; SCALE_BYTES];
    scales.copy_from_slice(&block[4..QH_OFFSET]);
    let high = &block[QH_OFFSET..QS_OFFSET];
    let low = &block[QS_OFFSET..];
    for group in 0..4 {
        for half in 0..2 {
            let sub = group * 2 + half;
            let (scale, min) = q4_k::scale_min(&scales, sub);
            let multiplier = d * f32::from(scale);
            let bias = dmin * f32::from(min);
            for lane in 0..32 {
                let packed = low[group * 32 + lane];
                let nibble = if half == 0 { packed & 15 } else { packed >> 4 };
                let bit = (high[lane] >> sub) & 1;
                output[group * 64 + half * 32 + lane] =
                    multiplier * f32::from(nibble + 16 * bit) - bias;
            }
        }
    }
}

/// Codifica 256 valores em um bloco Q5_K de referência.
///
/// Cada sub-bloco de 32 valores é normalizado por `escala = (max + minimo) / 31`
/// com `minimo = -min(min, 0)`; escalas e mínimos são quantizados em 6 bits e
/// os quants em 5 bits. É um quantizador escalar determinístico para testes —
/// não é bit a bit igual ao do llama.cpp.
pub fn quantize_block(values: &[f32; BLOCK_VALUES], output: &mut [u8; BLOCK_BYTES]) {
    let mut clean = [0.0f32; BLOCK_VALUES];
    for (slot, &raw) in clean.iter_mut().zip(values.iter()) {
        *slot = if raw.is_finite() { raw } else { 0.0 };
    }

    let mut scales_f = [0.0f32; 8];
    let mut mins_f = [0.0f32; 8];
    let mut max_scale = 0.0f32;
    let mut max_min = 0.0f32;
    for group in 0..8 {
        let slice = &clean[group * 32..group * 32 + 32];
        let mut low = f32::INFINITY;
        let mut high = f32::NEG_INFINITY;
        for &value in slice {
            low = low.min(value);
            high = high.max(value);
        }
        let min = -low.min(0.0);
        let scale = (high + min) / MAX_QUANT;
        scales_f[group] = scale;
        mins_f[group] = min;
        max_scale = max_scale.max(scale);
        max_min = max_min.max(min);
    }

    let d = F16::from_f32(max_scale / 63.0);
    let dmin = F16::from_f32(max_min / 63.0);
    let d_value = d.to_f32();
    let dmin_value = dmin.to_f32();
    output[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
    output[2..4].copy_from_slice(&dmin.to_bits().to_le_bytes());

    let mut scales = [0u8; SCALE_BYTES];
    for group in 0..8 {
        let sc = if d_value > 0.0 {
            (scales_f[group] / d_value).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        let m = if dmin_value > 0.0 {
            (mins_f[group] / dmin_value).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        if group < 4 {
            scales[group] = sc;
            scales[group + 4] = m;
        } else {
            scales[group + 4] = (sc & 0x0F) | ((m & 0x0F) << 4);
            scales[group - 4] |= (sc >> 4) << 6;
            scales[group] |= (m >> 4) << 6;
        }
    }
    output[4..QH_OFFSET].copy_from_slice(&scales);

    let mut quants = [0u8; BLOCK_VALUES];
    for group in 0..8 {
        let (sc, m) = q4_k::scale_min(&scales, group);
        let scale = d_value * f32::from(sc);
        let min = dmin_value * f32::from(m);
        let base = group * 32;
        for i in 0..32 {
            quants[base + i] = if scale == 0.0 {
                0
            } else {
                ((clean[base + i] + min) / scale)
                    .round()
                    .clamp(0.0, MAX_QUANT) as u8
            };
        }
    }

    let qs = &mut output[QS_OFFSET..BLOCK_BYTES];
    for group in 0..4 {
        let low = group * 64;
        let high = low + 32;
        for l in 0..32 {
            qs[group * 32 + l] = (quants[low + l] & 0x0F) | ((quants[high + l] & 0x0F) << 4);
        }
    }
    // `qh` é montado com OR: zera antes para que reutilizar o bloco não
    // preserve bits altos de uma quantização anterior.
    output[QH_OFFSET..QS_OFFSET].fill(0);
    let qh = &mut output[QH_OFFSET..QS_OFFSET];
    for sub in 0..8 {
        for lane in 0..32 {
            qh[lane] |= (quants[sub * 32 + lane] >> 4) << sub;
        }
    }
}

/// Decodifica todos os blocos de `data` para `output`.
///
/// # Errors
///
/// Retorna [`QuantError::InvalidByteLength`] se `data` não for múltiplo de 176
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
/// 256 valores ou [`QuantError::ByteCountMismatch`] se `output` não tiver 176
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
        let mut values = [0.0f32; BLOCK_VALUES];
        dequantize_block(&block, &mut values);
        assert_eq!(values[0], 17.5);
        assert_eq!(values[32], 2.5);
        assert_eq!(values[224], 16.0);
        assert_eq!(values[1], -0.5);
    }
}
