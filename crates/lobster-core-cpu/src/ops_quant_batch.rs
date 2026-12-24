//! Produto matriz-matriz em lote para pesos quantizados.

use lobster_core_backend::BackendError;
use lobster_core_tensor::{DType, F16, Tensor};
use rayon::prelude::*;

use crate::ops_quant::{QuantMatrix, activations, dot_row_with, use_q8k_kernel};
use crate::q8k::{self, BlockQ8K};

/// Produto matriz-matriz `Y[t] = W * X[t]` com peso quantizado (escalar).
///
/// O laço externo percorre as linhas do peso e o interno os tokens, para que
/// os bytes da linha permaneçam em cache enquanto atende todos os tokens.
pub(crate) fn mat_mul(
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    let matrix = QuantMatrix::new(weight)?;
    let dims = input.shape().dims();
    let (batch, cols) = (dims[0], dims[1]);
    if cols != matrix.cols {
        return Err(BackendError::ShapeMismatch {
            op: "mat_mul",
            detail: format!("colunas ({cols}) diferentes das do peso ({})", matrix.cols),
        });
    }
    if batch == 0 {
        return Ok(());
    }
    let (owned, borrowed) = activations(input);
    let x: &[f32] = borrowed.unwrap_or(&owned);
    let q8 = prepare_q8_batch(x, batch, cols, matrix.dtype);
    let per_token = blocks_per_token(cols, matrix.dtype);
    let mut temp = vec![0.0f32; matrix.rows * batch];
    for row in 0..matrix.rows {
        let row_data = matrix.row(row);
        for t in 0..batch {
            let q8_t = q8
                .as_ref()
                .map(|all| &all[t * per_token..(t + 1) * per_token]);
            temp[row * batch + t] =
                dot_row_with(row_data, &x[t * cols..(t + 1) * cols], q8_t, matrix.dtype);
        }
    }
    write_transposed(&temp, output, matrix.rows, batch);
    Ok(())
}

/// Versão paralela de `mat_mul` quantizado: distribui linhas no pool.
pub(crate) fn mat_mul_parallel(
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
    pool: &rayon::ThreadPool,
) -> Result<(), BackendError> {
    let matrix = QuantMatrix::new(weight)?;
    let dims = input.shape().dims();
    let (batch, cols) = (dims[0], dims[1]);
    if cols != matrix.cols {
        return Err(BackendError::ShapeMismatch {
            op: "mat_mul",
            detail: format!("colunas ({cols}) diferentes das do peso ({})", matrix.cols),
        });
    }
    if batch == 0 {
        return Ok(());
    }
    let (owned, borrowed) = activations(input);
    let x: &[f32] = borrowed.unwrap_or(&owned);
    let q8 = prepare_q8_batch(x, batch, cols, matrix.dtype);
    let per_token = blocks_per_token(cols, matrix.dtype);
    let dtype = matrix.dtype;
    let mut temp = vec![0.0f32; matrix.rows * batch];
    pool.install(|| {
        temp.par_chunks_mut(batch)
            .enumerate()
            .for_each(|(row, slots)| {
                let row_data = matrix.row(row);
                for (t, slot) in slots.iter_mut().enumerate() {
                    let q8_t = q8
                        .as_ref()
                        .map(|all| &all[t * per_token..(t + 1) * per_token]);
                    *slot = dot_row_with(row_data, &x[t * cols..(t + 1) * cols], q8_t, dtype);
                }
            });
    });
    write_transposed(&temp, output, matrix.rows, batch);
    Ok(())
}

/// Quantiza cada linha de ativações em Q8_K quando o kernel AVX2 vai atuar.
fn prepare_q8_batch(x: &[f32], batch: usize, cols: usize, dtype: DType) -> Option<Vec<BlockQ8K>> {
    if !use_q8k_kernel(dtype) {
        return None;
    }
    debug_assert_eq!(cols % 256, 0, "K-quant exige colunas múltiplas de 256");
    let mut blocks = Vec::with_capacity(batch * (cols / 256));
    for t in 0..batch {
        q8k::quantize_row_into(&x[t * cols..(t + 1) * cols], &mut blocks);
    }
    Some(blocks)
}

/// Quantidade de blocos Q8_K por token (0 quando o kernel não usa Q8_K).
fn blocks_per_token(cols: usize, dtype: DType) -> usize {
    if use_q8k_kernel(dtype) { cols / 256 } else { 0 }
}

/// Transpõe `temp` `[linhas, batch]` para a saída `[batch, linhas]`.
fn write_transposed(temp: &[f32], output: &mut Tensor, rows: usize, batch: usize) {
    if let Some(out) = output.as_f32_mut() {
        for row in 0..rows {
            for t in 0..batch {
                out[t * rows + row] = temp[row * batch + t];
            }
        }
    } else if let Some(out) = output.as_f16_mut() {
        for row in 0..rows {
            for t in 0..batch {
                out[t * rows + row] = F16::from_f32(temp[row * batch + t]);
            }
        }
    } else {
        unreachable!("saída densa validada pelo backend");
    }
}
