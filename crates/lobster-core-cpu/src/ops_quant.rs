//! Kernels escalares para pesos quantizados (Q8_0, Q4_0, Q4_K e Q6_K).
//!
//! Cada linha da matriz é processada bloco a bloco: o bloco é decodificado
//! para um buffer fixo na pilha e acumulado diretamente com o vetor de entrada,
//! sem expandir a matriz inteira para F32.

use lobster_core_backend::BackendError;
use lobster_core_quant::{q4_0, q4_k, q6_k, q8_0};
use lobster_core_tensor::{DType, Tensor};

use crate::slice::{Slice, SliceMut};

/// Produto matriz-vetor `y = W * x` com peso quantizado.
///
/// `weight` tem forma `[linhas, colunas]`, com cada linha formada por blocos
/// completos de `dtype`; `input` e `output` já foram validados pelo chamador.
pub(crate) fn mat_vec(
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "mat_vec";
    let dtype = weight.dtype();
    let data = weight
        .as_bytes()
        .ok_or(BackendError::UnsupportedDType { op: OP, dtype })?;
    let dims = weight.shape().dims();
    let (rows, cols) = (dims[0], dims[1]);
    let block_values = dtype.block_values();
    if cols % block_values != 0 {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!(
                "colunas ({cols}) não são múltiplas do bloco de {block_values} valores de {}",
                dtype.as_str()
            ),
        });
    }
    let row_bytes = cols / block_values * dtype.block_bytes();
    let x = Slice::new(input);
    let mut y = SliceMut::new(output);
    for row in 0..rows {
        let start = row * row_bytes;
        let end = start + row_bytes;
        let row_data = data
            .get(start..end)
            .ok_or_else(|| BackendError::ShapeMismatch {
                op: OP,
                detail: "dados quantizados inconsistentes com a forma".to_owned(),
            })?;
        let value = match dtype {
            DType::Q8_0 => dot_blocks::<{ q8_0::BLOCK_BYTES }, { q8_0::BLOCK_VALUES }>(
                row_data,
                &x,
                q8_0::dequantize_block,
            ),
            DType::Q4_0 => dot_blocks::<{ q4_0::BLOCK_BYTES }, { q4_0::BLOCK_VALUES }>(
                row_data,
                &x,
                q4_0::dequantize_block,
            ),
            DType::Q4_K => dot_blocks::<{ q4_k::BLOCK_BYTES }, { q4_k::BLOCK_VALUES }>(
                row_data,
                &x,
                q4_k::dequantize_block,
            ),
            DType::Q6_K => dot_blocks::<{ q6_k::BLOCK_BYTES }, { q6_k::BLOCK_VALUES }>(
                row_data,
                &x,
                q6_k::dequantize_block,
            ),
            DType::F32 | DType::F16 => {
                return Err(BackendError::UnsupportedDType { op: OP, dtype });
            }
        };
        y.set(row, value);
    }
    Ok(())
}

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

/// Acumula o produto escalar de uma linha quantizada com o vetor `x`.
fn dot_blocks<const BB: usize, const BV: usize>(
    row: &[u8],
    x: &Slice<'_>,
    dequantize: fn(&[u8; BB], &mut [f32; BV]),
) -> f32 {
    let mut block = [0u8; BB];
    let mut values = [0.0f32; BV];
    let mut sum = 0.0f32;
    for (block_index, chunk) in row.chunks_exact(BB).enumerate() {
        block.copy_from_slice(chunk);
        dequantize(&block, &mut values);
        let base = block_index * BV;
        for (offset, &value) in values.iter().enumerate() {
            sum += value * x.get(base + offset);
        }
    }
    sum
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
