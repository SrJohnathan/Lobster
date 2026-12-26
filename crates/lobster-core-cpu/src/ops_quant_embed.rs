//! Decodificação de linhas de embedding (densas ou quantizadas).

use lobster_core_backend::BackendError;
use lobster_core_quant::{iq4_nl, iq4_xs, q4_0, q4_k, q5_k, q6_k, q8_0};
use lobster_core_tensor::{DType, Tensor};

use crate::slice::{Slice, SliceMut};

/// Copia a linha `token` de `table` para `out` a partir de `base`.
fn write_row(
    table: &Tensor,
    token: usize,
    out: &mut SliceMut<'_>,
    base: usize,
) -> Result<(), BackendError> {
    const OP: &str = "embedding";
    let dtype = table.dtype();
    let dims = table.shape().dims();
    let embedding_dim = dims[1];
    if !dtype.is_quantized() {
        let row = Slice::new(table);
        let start = token * embedding_dim;
        for index in 0..embedding_dim {
            out.set(base + index, row.get(start + index));
        }
        return Ok(());
    }

    let data = table
        .as_bytes()
        .ok_or(BackendError::UnsupportedDType { op: OP, dtype })?;
    let block_values = dtype.block_values();
    if embedding_dim % block_values != 0 {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!(
                "embedding_dim ({embedding_dim}) não é múltiplo do bloco de {block_values} valores de {}",
                dtype.as_str()
            ),
        });
    }
    let row_bytes = embedding_dim / block_values * dtype.block_bytes();
    let start = token * row_bytes;
    let end = start + row_bytes;
    let row = data
        .get(start..end)
        .ok_or_else(|| BackendError::ShapeMismatch {
            op: OP,
            detail: "dados quantizados inconsistentes com o token".to_owned(),
        })?;
    match dtype {
        DType::Q8_0 => copy_dequantized::<{ q8_0::BLOCK_BYTES }, { q8_0::BLOCK_VALUES }>(
            row,
            out,
            base,
            q8_0::dequantize_block,
        ),
        DType::Q4_0 => copy_dequantized::<{ q4_0::BLOCK_BYTES }, { q4_0::BLOCK_VALUES }>(
            row,
            out,
            base,
            q4_0::dequantize_block,
        ),
        DType::Q4_K => copy_dequantized::<{ q4_k::BLOCK_BYTES }, { q4_k::BLOCK_VALUES }>(
            row,
            out,
            base,
            q4_k::dequantize_block,
        ),
        DType::Q5_K => copy_dequantized::<{ q5_k::BLOCK_BYTES }, { q5_k::BLOCK_VALUES }>(
            row,
            out,
            base,
            q5_k::dequantize_block,
        ),
        DType::Q6_K => copy_dequantized::<{ q6_k::BLOCK_BYTES }, { q6_k::BLOCK_VALUES }>(
            row,
            out,
            base,
            q6_k::dequantize_block,
        ),
        DType::IQ4_NL => copy_dequantized::<{ iq4_nl::BLOCK_BYTES }, { iq4_nl::BLOCK_VALUES }>(
            row,
            out,
            base,
            iq4_nl::dequantize_block,
        ),
        DType::IQ4_XS => copy_dequantized::<{ iq4_xs::BLOCK_BYTES }, { iq4_xs::BLOCK_VALUES }>(
            row,
            out,
            base,
            iq4_xs::dequantize_block,
        ),
        DType::F32 | DType::F16 => {
            return Err(BackendError::UnsupportedDType { op: OP, dtype });
        }
    }
    Ok(())
}

/// Copia a linha `token` de uma tabela de embedding para `output`.
pub(crate) fn embedding(
    table: &Tensor,
    token: usize,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    let mut out = SliceMut::new(output);
    write_row(table, token, &mut out, 0)
}

/// Copia as linhas `tokens` para `output` com forma `[tokens.len(), dim]`.
pub(crate) fn embedding_batch(
    table: &Tensor,
    tokens: &[u32],
    output: &mut Tensor,
) -> Result<(), BackendError> {
    let dim = table.shape().dims()[1];
    let mut out = SliceMut::new(output);
    for (index, &token) in tokens.iter().enumerate() {
        write_row(table, token as usize, &mut out, index * dim)?;
    }
    Ok(())
}

/// Decodifica uma linha quantizada diretamente para o tensor de saída.
fn copy_dequantized<const BB: usize, const BV: usize>(
    row: &[u8],
    output: &mut SliceMut<'_>,
    base: usize,
    dequantize: fn(&[u8; BB], &mut [f32; BV]),
) {
    let mut block = [0u8; BB];
    let mut values = [0.0f32; BV];
    for (block_index, chunk) in row.chunks_exact(BB).enumerate() {
        block.copy_from_slice(chunk);
        dequantize(&block, &mut values);
        let block_base = base + block_index * BV;
        for (offset, &value) in values.iter().enumerate() {
            output.set(block_base + offset, value);
        }
    }
}
