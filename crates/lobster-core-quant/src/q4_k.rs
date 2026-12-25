//! Blocos Q4_K: 256 valores em 144 bytes com 8 sub-blocos de 32.
//!
//! Layout portado de `ggml-common.h` e `ggml-quants.c` do llama.cpp (licença
//! MIT): `d` (F16), `dmin` (F16), 12 bytes com escalas/mínimos de 6 bits
//! (`scales`) e 128 bytes com dois quants de 4 bits por byte (`qs`). Cada
//! sub-bloco `j` usa `valor = d * escala[j] * q - dmin * minimo[j]`.

use crate::error::QuantError;
use crate::f16::F16;

/// Valores representados por um bloco Q4_K.
pub const BLOCK_VALUES: usize = 256;
/// Bytes ocupados por um bloco Q4_K.
pub const BLOCK_BYTES: usize = 144;
/// Bytes de escalas/mínimos empacotados em 6 bits.
const SCALE_BYTES: usize = 12;
/// Nome do formato usado nas mensagens de erro.
const FORMAT: &str = "Q4_K";

/// Extrai a escala e o mínimo de 6 bits da sub-posição `j` (0..8).
///
/// As quatro primeiras posições guardam os 6 bits baixos em `scales[j]` e
/// `scales[j+4]`; as quatro últimas usam os 2 bits altos daquelas posições,
/// exatamente como `get_scale_min_k4` do ggml.
pub(crate) fn scale_min(scales: &[u8; SCALE_BYTES], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let scale = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let min = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (scale, min)
    }
}

/// Decodifica um bloco Q4_K nos 256 valores correspondentes.
///
/// Cada par de sub-blocos compartilha 32 bytes de `qs`: o nibble baixo é o
/// primeiro sub-bloco e o nibble alto o segundo.
pub fn dequantize_block(block: &[u8; BLOCK_BYTES], output: &mut [f32; BLOCK_VALUES]) {
    let d = F16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    let dmin = F16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
    let mut scales = [0u8; SCALE_BYTES];
    scales.copy_from_slice(&block[4..16]);
    let qs = &block[16..BLOCK_BYTES];

    for group in 0..4 {
        let (scale_low, min_low) = scale_min(&scales, group * 2);
        let (scale_high, min_high) = scale_min(&scales, group * 2 + 1);
        let d_low = d * f32::from(scale_low);
        let m_low = dmin * f32::from(min_low);
        let d_high = d * f32::from(scale_high);
        let m_high = dmin * f32::from(min_high);
        let qs_base = group * 32;
        let out_base = group * 64;
        for l in 0..32 {
            let byte = qs[qs_base + l];
            output[out_base + l] = d_low * f32::from(byte & 0x0F) - m_low;
            output[out_base + 32 + l] = d_high * f32::from(byte >> 4) - m_high;
        }
    }
}

/// Codifica 256 valores em um bloco Q4_K de referência.
///
/// Cada sub-bloco de 32 valores é normalizado por `escala = (max + minimo) / 15`
/// e `minimo = -min(min, 0)`; as escalas e os mínimos são então quantizados em
/// 6 bits. É um quantizador escalar determinístico para testes e validação de
/// ida e volta — não é bit a bit igual ao quantizador do llama.cpp.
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
        let scale = (high + min) / 15.0;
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
    output[4..16].copy_from_slice(&scales);

    let mut quants = [0u8; BLOCK_VALUES];
    for group in 0..8 {
        let (sc, m) = scale_min(&scales, group);
        let scale = d_value * f32::from(sc);
        let min = dmin_value * f32::from(m);
        let base = group * 32;
        for i in 0..32 {
            let q = if scale == 0.0 {
                0
            } else {
                ((clean[base + i] + min) / scale).round().clamp(0.0, 15.0) as u8
            };
            quants[base + i] = q;
        }
    }

    let qs = &mut output[16..BLOCK_BYTES];
    for group in 0..4 {
        let low = group * 64;
        let high = low + 32;
        for l in 0..32 {
            qs[group * 32 + l] = quants[low + l] | (quants[high + l] << 4);
        }
    }
}

/// Decodifica todos os blocos de `data` para `output`.
///
/// # Errors
///
/// Retorna [`QuantError::InvalidByteLength`] se `data` não for múltiplo de 144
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
/// 256 valores ou [`QuantError::ByteCountMismatch`] se `output` não tiver 144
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
