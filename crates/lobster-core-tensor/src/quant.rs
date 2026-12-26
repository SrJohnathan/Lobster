//! Decodificação de tensores quantizados com os formatos do core-quant.

use lobster_core_quant::{iq4_nl, iq4_xs, q4_0, q4_k, q5_k, q6_k, q8_0};

use crate::DType;

/// Decodifica todos os blocos de um tensor quantizado para `output`.
///
/// A criação do tensor valida que `data` e a forma têm os tamanhos exatos;
/// por isso os laços usam `chunks_exact` e nunca acessam além dos buffers.
pub(crate) fn dequantize_to(dtype: DType, data: &[u8], output: &mut [f32]) {
    match dtype {
        DType::Q8_0 => dequantize_blocks::<{ q8_0::BLOCK_BYTES }, { q8_0::BLOCK_VALUES }>(
            data,
            output,
            q8_0::dequantize_block,
        ),
        DType::Q4_0 => dequantize_blocks::<{ q4_0::BLOCK_BYTES }, { q4_0::BLOCK_VALUES }>(
            data,
            output,
            q4_0::dequantize_block,
        ),
        DType::Q4_K => dequantize_blocks::<{ q4_k::BLOCK_BYTES }, { q4_k::BLOCK_VALUES }>(
            data,
            output,
            q4_k::dequantize_block,
        ),
        DType::Q5_K => dequantize_blocks::<{ q5_k::BLOCK_BYTES }, { q5_k::BLOCK_VALUES }>(
            data,
            output,
            q5_k::dequantize_block,
        ),
        DType::Q6_K => dequantize_blocks::<{ q6_k::BLOCK_BYTES }, { q6_k::BLOCK_VALUES }>(
            data,
            output,
            q6_k::dequantize_block,
        ),
        DType::IQ4_NL => dequantize_blocks::<{ iq4_nl::BLOCK_BYTES }, { iq4_nl::BLOCK_VALUES }>(
            data,
            output,
            iq4_nl::dequantize_block,
        ),
        DType::IQ4_XS => dequantize_blocks::<{ iq4_xs::BLOCK_BYTES }, { iq4_xs::BLOCK_VALUES }>(
            data,
            output,
            iq4_xs::dequantize_block,
        ),
        DType::F32 | DType::F16 => {}
    }
}

/// Lê um único elemento lógico de um tensor quantizado.
pub(crate) fn get_f32(dtype: DType, data: &[u8], index: usize) -> Option<f32> {
    let block_values = dtype.block_values();
    let block_index = index / block_values;
    let lane = index % block_values;
    match dtype {
        DType::Q8_0 => block_value::<{ q8_0::BLOCK_BYTES }, { q8_0::BLOCK_VALUES }>(
            data,
            block_index,
            lane,
            q8_0::dequantize_block,
        ),
        DType::Q4_0 => block_value::<{ q4_0::BLOCK_BYTES }, { q4_0::BLOCK_VALUES }>(
            data,
            block_index,
            lane,
            q4_0::dequantize_block,
        ),
        DType::Q4_K => block_value::<{ q4_k::BLOCK_BYTES }, { q4_k::BLOCK_VALUES }>(
            data,
            block_index,
            lane,
            q4_k::dequantize_block,
        ),
        DType::Q5_K => block_value::<{ q5_k::BLOCK_BYTES }, { q5_k::BLOCK_VALUES }>(
            data,
            block_index,
            lane,
            q5_k::dequantize_block,
        ),
        DType::Q6_K => block_value::<{ q6_k::BLOCK_BYTES }, { q6_k::BLOCK_VALUES }>(
            data,
            block_index,
            lane,
            q6_k::dequantize_block,
        ),
        DType::IQ4_NL => block_value::<{ iq4_nl::BLOCK_BYTES }, { iq4_nl::BLOCK_VALUES }>(
            data,
            block_index,
            lane,
            iq4_nl::dequantize_block,
        ),
        DType::IQ4_XS => block_value::<{ iq4_xs::BLOCK_BYTES }, { iq4_xs::BLOCK_VALUES }>(
            data,
            block_index,
            lane,
            iq4_xs::dequantize_block,
        ),
        DType::F32 | DType::F16 => None,
    }
}

/// Decodifica blocos consecutivos de `BB` bytes em `BV` valores `f32`.
fn dequantize_blocks<const BB: usize, const BV: usize>(
    data: &[u8],
    output: &mut [f32],
    dequantize: fn(&[u8; BB], &mut [f32; BV]),
) {
    let mut block = [0u8; BB];
    let mut values = [0.0f32; BV];
    for (chunk, out) in data.chunks_exact(BB).zip(output.chunks_exact_mut(BV)) {
        block.copy_from_slice(chunk);
        dequantize(&block, &mut values);
        out.copy_from_slice(&values);
    }
}

/// Decodifica apenas o bloco que contém o elemento lógico `lane`.
fn block_value<const BB: usize, const BV: usize>(
    data: &[u8],
    block_index: usize,
    lane: usize,
    dequantize: fn(&[u8; BB], &mut [f32; BV]),
) -> Option<f32> {
    let start = block_index.checked_mul(BB)?;
    let end = start.checked_add(BB)?;
    let bytes = data.get(start..end)?;
    let mut block = [0u8; BB];
    block.copy_from_slice(bytes);
    let mut values = [0.0f32; BV];
    dequantize(&block, &mut values);
    values.get(lane).copied()
}
