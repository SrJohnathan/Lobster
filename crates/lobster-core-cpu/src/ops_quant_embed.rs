//! Decodificação de linhas quantizadas para o embedding.

use lobster_core_backend::BackendError;
use lobster_core_quant::{q4_0, q4_k, q6_k, q8_0};
use lobster_core_tensor::{DType, Tensor};

use crate::slice::SliceMut;

/// Copia a linha `token` de uma tabela de embedding quantizada para `output`.
///
/// `table` tem forma `[vocab, embedding_dim]`; a linha é decodificada bloco a
/// bloco para o tensor de saída.
pub(crate) fn embedding(
    table: &Tensor,
    token: usize,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "embedding";
    let dtype = table.dtype();
    let data = table
        .as_bytes()
        .ok_or(BackendError::UnsupportedDType { op: OP, dtype })?;
    let dims = table.shape().dims();
    let embedding_dim = dims[1];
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
    let mut out = SliceMut::new(output);
    match dtype {
        DType::Q8_0 => copy_dequantized::<{ q8_0::BLOCK_BYTES }, { q8_0::BLOCK_VALUES }>(
            row,
            &mut out,
            q8_0::dequantize_block,
        ),
        DType::Q4_0 => copy_dequantized::<{ q4_0::BLOCK_BYTES }, { q4_0::BLOCK_VALUES }>(
            row,
            &mut out,
            q4_0::dequantize_block,
        ),
        DType::Q4_K => copy_dequantized::<{ q4_k::BLOCK_BYTES }, { q4_k::BLOCK_VALUES }>(
            row,
            &mut out,
            q4_k::dequantize_block,
        ),
        DType::Q6_K => copy_dequantized::<{ q6_k::BLOCK_BYTES }, { q6_k::BLOCK_VALUES }>(
            row,
            &mut out,
            q6_k::dequantize_block,
        ),
        DType::F32 | DType::F16 => {
            return Err(BackendError::UnsupportedDType { op: OP, dtype });
        }
    }
    Ok(())
}

/// Decodifica uma linha quantizada diretamente para o tensor de saída.
fn copy_dequantized<const BB: usize, const BV: usize>(
    row: &[u8],
    output: &mut SliceMut<'_>,
    dequantize: fn(&[u8; BB], &mut [f32; BV]),
) {
    let mut block = [0u8; BB];
    let mut values = [0.0f32; BV];
    for (block_index, chunk) in row.chunks_exact(BB).enumerate() {
        block.copy_from_slice(chunk);
        dequantize(&block, &mut values);
        let base = block_index * BV;
        for (offset, &value) in values.iter().enumerate() {
            output.set(base + offset, value);
        }
    }
}
