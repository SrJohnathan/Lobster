//! Embedding (individual e em lote) no backend Vulkan.
//!
//! Tabelas densas são convertidas para F32 e copiadas pelo shader
//! `embedding_dense`. Tabelas quantizadas são enviadas cruas e cada elemento é
//! decodificado pelo shader `embedding_quant` conforme o formato do bloco.

use lobster_core_backend::BackendError;
use lobster_core_tensor::Tensor;

use crate::device::VulkanBackend;
use crate::host::{quant_format_id, tokens_to_bytes, write_dense_from_f32_bytes};
use crate::metrics::Slot;
use crate::shader::ShaderKind;
use crate::validate::{checked_count, expect_dense, expect_rank, expect_shape, f32_bytes, to_u32};

/// Copia as linhas `tokens` da tabela (densa ou quantizada) para `output`.
///
/// Precondições: ranks e formas já validados, todos os tokens dentro do
/// vocabulário e `output` denso com `tokens.len() * dim` elementos.
fn embedding_rows(
    backend: &VulkanBackend,
    op: &'static str,
    table: &Tensor,
    tokens: &[u32],
    output: &mut Tensor,
) -> Result<(), BackendError> {
    let dims = table.shape().dims();
    let dim = dims[1];
    let dim_u32 = to_u32(op, dim, "embedding_dim")?;
    let count = checked_count(op, tokens.len(), dim, "saída do embedding")?;
    let output_len = f32_bytes(op, count, "saída do embedding")?;
    let tokens_bytes = tokens_to_bytes(tokens);
    let grid_x = dim_u32.div_ceil(64);
    let count_u32 = to_u32(op, tokens.len(), "lote")?;
    let groups = [grid_x, count_u32, 1];

    let mut params = [0u32; 16];
    let dtype = table.dtype();
    let outputs = if dtype.is_quantized() {
        let block_values = dtype.block_values();
        if dim % block_values != 0 {
            return Err(BackendError::ShapeMismatch {
                op,
                detail: format!(
                    "embedding_dim ({dim}) não é múltiplo do bloco de {block_values} valores de {}",
                    dtype.as_str()
                ),
            });
        }
        let dtype_id =
            quant_format_id(dtype).ok_or(BackendError::UnsupportedDType { op, dtype })?;
        if table.as_bytes().is_none() {
            return Err(BackendError::UnsupportedDType { op, dtype });
        }
        let row_bytes = dim / block_values * dtype.block_bytes();
        params[0] = dtype_id;
        params[1] = dim_u32;
        params[2] = count_u32;
        params[3] = to_u32(op, row_bytes, "bytes por linha")?;
        params[4] = block_values as u32;
        params[5] = dtype.block_bytes() as u32;
        backend.execute(
            op,
            ShaderKind::EmbeddingQuant,
            groups,
            params,
            [
                Slot::Weight(table),
                Slot::Read(&tokens_bytes),
                Slot::Write(output_len),
                Slot::Empty,
            ],
        )?
    } else {
        expect_dense(table, op)?;
        params[0] = dim_u32;
        params[1] = count_u32;
        backend.execute(
            op,
            ShaderKind::EmbeddingDense,
            groups,
            params,
            [
                Slot::Weight(table),
                Slot::Read(&tokens_bytes),
                Slot::Write(output_len),
                Slot::Empty,
            ],
        )?
    };
    write_dense_from_f32_bytes(output, &outputs[2]);
    Ok(())
}

/// Valida e executa `embedding` para um único token.
pub(crate) fn embedding(
    backend: &VulkanBackend,
    table: &Tensor,
    token: usize,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "embedding";
    expect_rank(table, OP, 2, "2 ([vocab, embedding_dim])")?;
    expect_rank(output, OP, 1, "1 ([embedding_dim])")?;
    let dims = table.shape().dims();
    let (vocab, embedding_dim) = (dims[0], dims[1]);
    if embedding_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "embedding_dim",
        });
    }
    expect_shape(output, OP, &[embedding_dim])?;
    if token >= vocab {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "token",
        });
    }
    expect_dense(output, OP)?;
    let token_u32 = to_u32(OP, token, "token")?;
    embedding_rows(backend, OP, table, &[token_u32], output)
}

/// Valida e executa `embedding_batch` para uma lista de tokens.
pub(crate) fn embedding_batch(
    backend: &VulkanBackend,
    table: &Tensor,
    tokens: &[u32],
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "embedding_batch";
    expect_rank(table, OP, 2, "2 ([vocab, embedding_dim])")?;
    expect_rank(output, OP, 2, "2 ([lote, embedding_dim])")?;
    let dims = table.shape().dims();
    let (vocab, dim) = (dims[0], dims[1]);
    if dim == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "embedding_dim",
        });
    }
    if tokens.is_empty() {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "tokens",
        });
    }
    expect_shape(output, OP, &[tokens.len(), dim])?;
    expect_dense(output, OP)?;
    for &token in tokens {
        if token as usize >= vocab {
            return Err(BackendError::InvalidParameter {
                op: OP,
                name: "token",
            });
        }
    }
    embedding_rows(backend, OP, table, tokens, output)
}
