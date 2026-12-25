//! Produto matriz-matriz em lote para pesos quantizados.

use crate::ops_quant::{QuantMatrix, activations, use_q8k_kernel};
use crate::ops_quant_batch_fill::{
    fill_group_direct, fill_group_direct_ptr, fill_group_temp, fill_row_direct, fill_row_temp,
    write_transposed_f16,
};
use crate::pool::SpinPool;
use crate::q8k::{self, BlockQ8K};
use crate::repack_cache::RepackedQ4K;
use crate::shared_ptr::SharedPtr;
use lobster_core_backend::BackendError;
use lobster_core_tensor::{DType, Tensor};

/// Produto matriz-matriz `Y[t] = W * X[t]` com peso quantizado (escalar).
///
/// Quando a saída é F32, escreve diretamente em `[batch, rows]` sem alocar nem
/// transpor um buffer intermediário; saídas F16 mantêm o buffer temporário.
pub(crate) fn mat_mul(
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
    q8_cached: Option<&[BlockQ8K]>,
    packed: Option<&RepackedQ4K>,
) -> Result<(), BackendError> {
    let matrix = QuantMatrix::new(weight)?;
    let (batch, cols) = validate_batch_input(input, matrix.cols)?;
    if batch == 0 {
        return Ok(());
    }
    let (owned, borrowed) = activations(input);
    let x: &[f32] = borrowed.unwrap_or(&owned);
    let q8_owned = if q8_cached.is_none() {
        prepare_q8_batch(x, batch, cols, matrix.dtype)
    } else {
        None
    };
    let q8 = q8_cached.or(q8_owned.as_deref());
    let rows = matrix.rows;
    if let (Some(packed), Some(blocks)) = (packed, q8)
        && packed.rows() == rows
        && packed.columns() == matrix.cols
    {
        if let Some(out) = output.as_f32_mut() {
            for group in 0..packed.row_groups() {
                fill_group_direct(packed, group, blocks, batch, rows, out);
            }
            return Ok(());
        }
        let mut temp = vec![0.0f32; rows * batch];
        for group in 0..packed.row_groups() {
            let slots = &mut temp[group * 8 * batch..(group + 1) * 8 * batch];
            fill_group_temp(packed, group, blocks, batch, slots);
        }
        write_transposed_f16(&temp, output, rows, batch);
        return Ok(());
    }
    let per_token = blocks_per_token(cols, matrix.dtype);
    if let Some(out) = output.as_f32_mut() {
        let base = SharedPtr::new(out.as_mut_ptr());
        for row in 0..rows {
            // SAFETY: acesso exclusivo na mesma thread dentro de `batch * rows`.
            unsafe {
                fill_row_direct(
                    matrix.row(row),
                    x,
                    q8,
                    per_token,
                    cols,
                    matrix.dtype,
                    &base,
                    row,
                    rows,
                    batch,
                );
            }
        }
        return Ok(());
    }
    let mut temp = vec![0.0f32; rows * batch];
    for row in 0..rows {
        fill_row_temp(
            matrix.row(row),
            x,
            q8,
            per_token,
            cols,
            matrix.dtype,
            &mut temp[row * batch..(row + 1) * batch],
        );
    }
    write_transposed_f16(&temp, output, rows, batch);
    Ok(())
}

/// Versão paralela de `mat_mul` quantizado: distribui grupos/linhas no pool.
pub(crate) fn mat_mul_parallel(
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
    pool: &SpinPool,
    q8_cached: Option<&[BlockQ8K]>,
    packed: Option<&RepackedQ4K>,
) -> Result<(), BackendError> {
    let matrix = QuantMatrix::new(weight)?;
    let (batch, cols) = validate_batch_input(input, matrix.cols)?;
    if batch == 0 {
        return Ok(());
    }
    let (owned, borrowed) = activations(input);
    let x: &[f32] = borrowed.unwrap_or(&owned);
    let q8_owned = if q8_cached.is_none() {
        prepare_q8_batch(x, batch, cols, matrix.dtype)
    } else {
        None
    };
    let q8_slice = q8_cached.or(q8_owned.as_deref());
    let rows = matrix.rows;
    let threads = pool.threads();
    if let (Some(packed), Some(blocks)) = (packed, q8_slice)
        && packed.rows() == rows
        && packed.columns() == matrix.cols
    {
        let groups = packed.row_groups();
        if let Some(out) = output.as_f32_mut() {
            let base = SharedPtr::new(out.as_mut_ptr());
            pool.execute(move |worker| {
                let chunk = groups.div_ceil(threads);
                let start = (worker * chunk).min(groups);
                let end = ((worker + 1) * chunk).min(groups);
                for group in start..end {
                    // SAFETY: cada worker escreve apenas em [group*8, group*8+8) por token.
                    unsafe { fill_group_direct_ptr(packed, group, blocks, batch, rows, &base) };
                }
            });
            return Ok(());
        }
        let mut temp = vec![0.0f32; rows * batch];
        let base = SharedPtr::new(temp.as_mut_ptr());
        pool.execute(move |worker| {
            let chunk = groups.div_ceil(threads);
            let start = (worker * chunk).min(groups);
            let end = ((worker + 1) * chunk).min(groups);
            for group in start..end {
                // SAFETY: cada worker escreve apenas nas suas linhas.
                let slots = unsafe { base.slice_mut(group * 8 * batch, 8 * batch) };
                fill_group_temp(packed, group, blocks, batch, slots);
            }
        });
        write_transposed_f16(&temp, output, rows, batch);
        return Ok(());
    }
    let per_token = blocks_per_token(cols, matrix.dtype);
    let dtype = matrix.dtype;
    if let Some(out) = output.as_f32_mut() {
        let base = SharedPtr::new(out.as_mut_ptr());
        pool.execute(move |worker| {
            let chunk = rows.div_ceil(threads);
            let start = (worker * chunk).min(rows);
            let end = ((worker + 1) * chunk).min(rows);
            for row in start..end {
                // SAFETY: cada worker escreve apenas em `t * rows + row` para [start, end).
                unsafe {
                    fill_row_direct(
                        matrix.row(row),
                        x,
                        q8_slice,
                        per_token,
                        cols,
                        dtype,
                        &base,
                        row,
                        rows,
                        batch,
                    );
                }
            }
        });
        return Ok(());
    }
    let mut temp = vec![0.0f32; rows * batch];
    let base = SharedPtr::new(temp.as_mut_ptr());
    pool.execute(move |worker| {
        let chunk = rows.div_ceil(threads);
        let start = (worker * chunk).min(rows);
        let end = ((worker + 1) * chunk).min(rows);
        for row in start..end {
            // SAFETY: cada worker escreve apenas nas suas linhas [start, end).
            let slots = unsafe { base.slice_mut(row * batch, batch) };
            fill_row_temp(matrix.row(row), x, q8_slice, per_token, cols, dtype, slots);
        }
    });
    write_transposed_f16(&temp, output, rows, batch);
    Ok(())
}

/// Valida as dimensões `[batch, cols]` da entrada contra o peso.
fn validate_batch_input(
    input: &Tensor,
    weight_cols: usize,
) -> Result<(usize, usize), BackendError> {
    let dims = input.shape().dims();
    let (batch, cols) = (dims[0], dims[1]);
    if cols != weight_cols {
        return Err(BackendError::ShapeMismatch {
            op: "mat_mul",
            detail: format!("colunas ({cols}) diferentes das do peso ({weight_cols})"),
        });
    }
    Ok((batch, cols))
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
