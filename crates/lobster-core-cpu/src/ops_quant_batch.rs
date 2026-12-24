//! Produto matriz-matriz em lote para pesos quantizados.

use crate::ops_quant::{QuantMatrix, activations, dot_row_with, use_q8k_kernel};
use crate::pool::SpinPool;
use crate::q8k::{self, BlockQ8K};
use crate::shared_ptr::SharedPtr;
use lobster_core_backend::BackendError;
use lobster_core_tensor::{DType, F16, Tensor};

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
        fill_row(
            matrix.row(row),
            x,
            q8.as_deref(),
            per_token,
            cols,
            matrix.dtype,
            &mut temp[row * batch..(row + 1) * batch],
        );
    }
    write_transposed(&temp, output, matrix.rows, batch);
    Ok(())
}

/// Versão paralela de `mat_mul` quantizado: distribui linhas no pool.
pub(crate) fn mat_mul_parallel(
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
    pool: &SpinPool,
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
    let rows = matrix.rows;
    let threads = pool.threads();
    let q8_slice = q8.as_deref();
    let mut temp = vec![0.0f32; rows * batch];
    let base = SharedPtr::new(temp.as_mut_ptr());
    pool.execute(move |worker| {
        let chunk = rows.div_ceil(threads);
        let start = (worker * chunk).min(rows);
        let end = ((worker + 1) * chunk).min(rows);
        for row in start..end {
            // SAFETY: cada worker escreve apenas nas suas linhas [start, end).
            let slots = unsafe { base.slice_mut(row * batch, batch) };
            fill_row(matrix.row(row), x, q8_slice, per_token, cols, dtype, slots);
        }
    });
    write_transposed(&temp, output, rows, batch);
    Ok(())
}

/// Preenche `slots[t]` com o produto da linha `row_data` para cada token.
///
/// Em `x86_64` com AVX2+FMA, grupos de 4 tokens usam o kernel bloqueado que
/// decodifica o bloco de peso uma única vez; os tokens restantes usam o kernel
/// de um token.
fn fill_row(
    row_data: &[u8],
    x: &[f32],
    q8: Option<&[BlockQ8K]>,
    per_token: usize,
    cols: usize,
    dtype: DType,
    slots: &mut [f32],
) {
    let batch = slots.len();
    let mut t = 0usize;
    #[cfg(target_arch = "x86_64")]
    if let Some(blocks) = q8 {
        while t + 4 <= batch {
            let q8_refs = [
                &blocks[t * per_token..(t + 1) * per_token],
                &blocks[(t + 1) * per_token..(t + 2) * per_token],
                &blocks[(t + 2) * per_token..(t + 3) * per_token],
                &blocks[(t + 3) * per_token..(t + 4) * per_token],
            ];
            let mut out = [0.0f32; 4];
            // SAFETY: `q8` só é preparado quando `use_q8k_kernel` confirmou
            // AVX2+FMA e o formato é Q4_K/Q6_K; os blocos estão completos.
            unsafe {
                match dtype {
                    DType::Q4_K => {
                        crate::simd_avx2::q4_k_q8_k_group4_avx2(row_data, &q8_refs, &mut out);
                    }
                    DType::Q6_K => {
                        crate::simd_avx2::q6_k_q8_k_group4_avx2(row_data, &q8_refs, &mut out);
                    }
                    _ => unreachable!("q8 só é preparado para Q4_K/Q6_K"),
                }
            }
            slots[t..t + 4].copy_from_slice(&out);
            t += 4;
        }
    }
    while t < batch {
        let q8_t = q8.map(|all| &all[t * per_token..(t + 1) * per_token]);
        slots[t] = dot_row_with(row_data, &x[t * cols..(t + 1) * cols], q8_t, dtype);
        t += 1;
    }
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
