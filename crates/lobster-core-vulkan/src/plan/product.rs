//! Embedding e produtos matriciais no plano Vulkan.

use lobster_core_backend::{BackendError, DeviceTensorId};
use lobster_core_tensor::{DType, Tensor};

use crate::host::{quant_format_id, tokens_to_bytes};
use crate::ops_product::QuantMatrix;
use crate::plan::VulkanPlan;
use crate::shader::ShaderKind;
use crate::validate::{expect_dense, expect_rank, to_u32};

/// Valida e registra a tabela de embedding para `tokens`.
fn embedding_impl(
    plan: &mut VulkanPlan<'_>,
    op: &'static str,
    table: &Tensor,
    tokens: &[u32],
    output: DeviceTensorId,
    expected_rank: usize,
) -> Result<(), BackendError> {
    expect_rank(table, op, 2, "2 ([vocab, embedding_dim])")?;
    let dims = table.shape().dims();
    let (vocab, dim) = (dims[0], dims[1]);
    if dim == 0 {
        return Err(BackendError::InvalidParameter {
            op,
            name: "embedding_dim",
        });
    }
    if tokens.is_empty() {
        return Err(BackendError::InvalidParameter { op, name: "tokens" });
    }
    for &token in tokens {
        if token as usize >= vocab {
            return Err(BackendError::InvalidParameter { op, name: "token" });
        }
    }
    let expected_shape = if expected_rank == 1 {
        vec![dim]
    } else {
        vec![tokens.len(), dim]
    };
    plan.expect_f32_shape(output, op, &expected_shape)?;
    let (weight_buffer, weight_size) = plan.context.resolve_weight(op, table)?;
    let tokens_bytes = tokens_to_bytes(tokens);
    let (token_buffer, token_buffer_size) = super::tensor::alloc_hidden(plan, op, &tokens_bytes)?;
    let dim_u32 = to_u32(op, dim, "embedding_dim")?;
    let count_u32 = to_u32(op, tokens.len(), "lote")?;
    let grid_x = dim_u32.div_ceil(64);
    let groups = [grid_x, count_u32, 1];
    let mut params = [0u32; 16];
    let dtype = table.dtype();
    let shader = if dtype.is_quantized() {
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
        ShaderKind::EmbeddingQuant
    } else {
        expect_dense(table, op)?;
        params[0] = dim_u32;
        params[1] = count_u32;
        ShaderKind::EmbeddingDense
    };
    let output_buffer = plan.tensor(output, op)?.buffer;
    let output_size = plan.tensor(output, op)?.size;
    let dummy = plan.context.dummy_buffer;
    plan.push_dispatch(
        op,
        shader,
        groups,
        params,
        [weight_buffer, token_buffer, output_buffer, dummy],
        [weight_size, token_buffer_size, output_size, 4],
    )
}

/// Registra o embedding de um token.
pub(super) fn embedding(
    plan: &mut VulkanPlan<'_>,
    table: &Tensor,
    token: usize,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "embedding";
    let token_u32 = to_u32(OP, token, "token")?;
    embedding_impl(plan, OP, table, &[token_u32], output, 1)
}

/// Registra o embedding de um lote de tokens.
pub(super) fn embedding_batch(
    plan: &mut VulkanPlan<'_>,
    table: &Tensor,
    tokens: &[u32],
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    embedding_impl(plan, "embedding_batch", table, tokens, output, 2)
}

/// Registra um produto matriz-vetor.
pub(super) fn mat_vec(
    plan: &mut VulkanPlan<'_>,
    weight: &Tensor,
    input: DeviceTensorId,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    product(plan, "mat_vec", weight, input, output, false)
}

/// Registra `output = weight * input` para peso denso F32 somando na ordem do
/// `dot_f32` AVX2 do CPU (shader `dot_f32_rows`). Pesos não F32 seguem o
/// caminho comum de [`mat_vec`].
pub(super) fn mat_vec_dense_exact(
    plan: &mut VulkanPlan<'_>,
    weight: &Tensor,
    input: DeviceTensorId,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "mat_vec_dense_exact";
    if weight.dtype() != DType::F32 {
        return mat_vec(plan, weight, input, output);
    }
    expect_rank(weight, OP, 2, "2 ([linhas, colunas])")?;
    let dims = weight.shape().dims();
    let (rows, cols) = (dims[0], dims[1]);
    if rows == 0 || cols == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "shape",
        });
    }
    plan.expect_f32_shape(input, OP, &[cols])?;
    plan.expect_f32_shape(output, OP, &[rows])?;
    let rows_u32 = to_u32(OP, rows, "linhas")?;
    let cols_u32 = to_u32(OP, cols, "colunas")?;
    let groups_x = rows_u32.div_ceil(4);
    if groups_x > plan.context.max_work_group_counts[0] {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "linhas",
        });
    }
    let mut params = [0u32; 16];
    params[0] = rows_u32;
    params[1] = cols_u32;
    let (weight_buffer, weight_size) = plan.context.resolve_weight(OP, weight)?;
    let input_buffer = plan.tensor(input, OP)?.buffer;
    let input_size = plan.tensor(input, OP)?.size;
    let output_buffer = plan.tensor(output, OP)?.buffer;
    let output_size = plan.tensor(output, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::DotF32Rows,
        [groups_x, 1, 1],
        params,
        [
            weight_buffer,
            input_buffer,
            output_buffer,
            plan.context.dummy_buffer,
        ],
        [weight_size, input_size, output_size, 4],
    )
}

/// Registra um produto matriz-matriz em lote.
pub(super) fn mat_mul(
    plan: &mut VulkanPlan<'_>,
    weight: &Tensor,
    input: DeviceTensorId,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    product(plan, "mat_mul", weight, input, output, true)
}

/// Implementação comum de `mat_vec` e `mat_mul`.
fn product(
    plan: &mut VulkanPlan<'_>,
    op: &'static str,
    weight: &Tensor,
    input: DeviceTensorId,
    output: DeviceTensorId,
    batched: bool,
) -> Result<(), BackendError> {
    expect_rank(weight, op, 2, "2 ([linhas, colunas])")?;
    let dims = weight.shape().dims();
    let (rows, cols) = (dims[0], dims[1]);
    let batch = if batched {
        let in_dims = plan.tensor(input, op)?.shape.dims().to_vec();
        if in_dims.len() != 2 {
            return Err(BackendError::InvalidRank {
                op,
                expected: "2 ([lote, colunas])",
                actual: in_dims.len(),
            });
        }
        if in_dims[1] != cols {
            return Err(BackendError::ShapeMismatch {
                op,
                detail: format!(
                    "colunas da entrada ({}) diferentes das do peso ({cols})",
                    in_dims[1]
                ),
            });
        }
        if in_dims[0] == 0 {
            return Err(BackendError::InvalidParameter { op, name: "lote" });
        }
        plan.expect_f32_shape(input, op, &in_dims)?;
        plan.expect_f32_shape(output, op, &[in_dims[0], rows])?;
        in_dims[0]
    } else {
        plan.expect_f32_shape(input, op, &[cols])?;
        plan.expect_f32_shape(output, op, &[rows])?;
        1
    };
    let rows_u32 = to_u32(op, rows, "linhas")?;
    let cols_u32 = to_u32(op, cols, "colunas")?;
    let batch_u32 = to_u32(op, batch, "lote")?;
    // Q8_0 tem caminho exato próprio: ativação quantizada no dispositivo e o
    // kernel `mat_mul_q8_0`, que espelha o empacotado do CPU.
    if weight.dtype() == DType::Q8_0 {
        return super::q8_0::product(plan, op, weight, input, output, rows, cols, batch);
    }
    let multi = batch >= 2;
    let q4_k = weight.dtype() == DType::Q4_K;
    let groups = if multi && q4_k {
        // O kernel Q4_K em lote processa 2 linhas por grupo de trabalho.
        [rows_u32.div_ceil(2), batch_u32.div_ceil(4), 1]
    } else if multi {
        [rows_u32, batch_u32.div_ceil(4), 1]
    } else if q4_k {
        // O kernel Q4_K de decode processa 2 linhas por grupo de trabalho.
        [rows_u32.div_ceil(2), batch_u32, 1]
    } else {
        [rows_u32, batch_u32, 1]
    };
    let mut params = [0u32; 16];
    let (weight_buffer, weight_size, shader) = if weight.dtype().is_quantized() {
        let matrix = QuantMatrix::new(weight, op)?;
        let dtype_id = quant_format_id(matrix.dtype).ok_or(BackendError::UnsupportedDType {
            op,
            dtype: matrix.dtype,
        })?;
        params[0] = dtype_id;
        params[1] = rows_u32;
        params[2] = cols_u32;
        params[3] = batch_u32;
        params[4] = to_u32(op, matrix.row_bytes, "bytes por linha")?;
        params[5] = matrix.dtype.block_values() as u32;
        params[6] = matrix.dtype.block_bytes() as u32;
        let shader = if multi {
            match matrix.dtype {
                DType::Q4_K => ShaderKind::MatMulQ4KMulti,
                DType::Q6_K => ShaderKind::MatMulQ6KMulti,
                _ => ShaderKind::MatMulQuantMulti,
            }
        } else {
            match matrix.dtype {
                DType::Q4_K => ShaderKind::MatMulQ4K,
                DType::Q6_K => ShaderKind::MatMulQ6K,
                _ => ShaderKind::MatMulQuant,
            }
        };
        let (buffer, size) = plan.context.resolve_weight(op, weight)?;
        (buffer, size, shader)
    } else {
        expect_dense(weight, op)?;
        params[0] = rows_u32;
        params[1] = cols_u32;
        params[2] = batch_u32;
        let (buffer, size) = plan.context.resolve_weight(op, weight)?;
        let shader = if multi {
            ShaderKind::MatMulDenseMulti
        } else {
            ShaderKind::MatMulDense
        };
        (buffer, size, shader)
    };
    let input_buffer = plan.tensor(input, op)?.buffer;
    let input_size = plan.tensor(input, op)?.size;
    let output_buffer = plan.tensor(output, op)?.buffer;
    let output_size = plan.tensor(output, op)?.size;
    plan.push_dispatch(
        op,
        shader,
        groups,
        params,
        [
            weight_buffer,
            input_buffer,
            output_buffer,
            plan.context.dummy_buffer,
        ],
        [weight_size, input_size, output_size, 4],
    )
}
