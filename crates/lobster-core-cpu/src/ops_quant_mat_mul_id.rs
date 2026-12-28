//! `mat_mul_id` quantizado no CPU: quantiza o lote de entrada uma vez e
//! distribui as linhas de todos os especialistas ativos no pool.

use std::sync::Arc;

use lobster_core_backend::BackendError;
use lobster_core_tensor::{DType, Tensor};

use crate::cpu::CpuBackend;
use crate::ops_quant::{QuantMatrix, dot_row_with, use_q8k_kernel};
use crate::q8k::BlockQ8K;
use crate::shared_ptr::SharedPtr;

/// Indica se a chamada aceita o caminho agrupado K-quant com Q8_K.
pub(crate) fn eligible(weights: &[Tensor], input: &Tensor, output: &Tensor) -> bool {
    !weights.is_empty()
        && weights
            .iter()
            .all(|weight| use_q8k_kernel(weight.dtype()) && weight.shape().rank() == 2)
        && input.dtype() == DType::F32
        && output.dtype() == DType::F32
        && input.shape().rank() == 2
        && output.shape().rank() == 2
}

/// Tarefa de linhas de um especialista ativo para o pool.
struct Task<'a> {
    matrix: QuantMatrix<'a>,
    start: usize,
    end: usize,
}

/// Executa `mat_mul_id` no caminho K-quant agrupado.
///
/// A entrada é quantizada uma única vez (`q8_blocks`); as atribuições são
/// agrupadas por especialista e cada linha de peso atende todas as atribuições
/// do seu especialista, com o kernel de 4 tokens quando há pelo menos quatro.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mat_mul_id(
    cpu: &CpuBackend,
    weights: &[Tensor],
    input: &Tensor,
    row_map: &[usize],
    ids: &[usize],
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "mat_mul_id";
    let Some(first) = weights.first() else {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "weights",
        });
    };
    let wdims = first.shape().dims();
    if wdims.len() != 2 || wdims[0] == 0 || wdims[1] == 0 {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "peso de especialista precisa ser 2D não vazio".to_owned(),
        });
    }
    let (rows, cols) = (wdims[0], wdims[1]);
    if weights.iter().any(|weight| weight.shape().dims() != wdims) {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "pesos de especialistas com formas diferentes".to_owned(),
        });
    }
    let idims = input.shape().dims();
    if idims.len() != 2 || idims[1] != cols {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "entrada com forma incompatível com os pesos".to_owned(),
        });
    }
    let n_input_rows = idims[0];
    let n_out = ids.len();
    if row_map.len() != n_out {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "row_map e ids com tamanhos diferentes".to_owned(),
        });
    }
    if output.shape().dims() != [n_out, rows] {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "saída com forma incompatível com os ids".to_owned(),
        });
    }
    if ids.iter().any(|&id| id >= weights.len()) {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "ids",
        });
    }
    if row_map.iter().any(|&row| row >= n_input_rows) {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "row_map",
        });
    }
    if n_out == 0 {
        return Ok(());
    }

    let x = input.as_f32().ok_or(BackendError::UnsupportedDType {
        op: OP,
        dtype: input.dtype(),
    })?;
    let q8_blocks: Arc<Vec<BlockQ8K>> = cpu
        .q8_blocks(input, first.dtype(), n_input_rows, cols, false)
        .ok_or(BackendError::UnsupportedDType {
            op: OP,
            dtype: first.dtype(),
        })?;
    let per_token = cols / 256;

    let mut counts = vec![0usize; weights.len()];
    for &id in ids {
        counts[id] += 1;
    }
    let mut starts = Vec::with_capacity(weights.len() + 1);
    starts.push(0);
    for &count in &counts {
        let next = starts.last().copied().unwrap_or(0) + count;
        starts.push(next);
    }
    let mut assignment_order = vec![0usize; n_out];
    let mut cursor = starts[..weights.len()].to_vec();
    for (assignment, &id) in ids.iter().enumerate() {
        assignment_order[cursor[id]] = assignment;
        cursor[id] += 1;
    }
    let mut tasks = Vec::with_capacity(weights.len());
    for expert in 0..weights.len() {
        let (start, end) = (starts[expert], starts[expert + 1]);
        if start == end {
            continue;
        }
        tasks.push(Task {
            matrix: QuantMatrix::new(&weights[expert])?,
            start,
            end,
        });
    }
    let total_rows: usize = tasks.iter().map(|task| task.matrix.rows).sum();
    if total_rows == 0 {
        return Ok(());
    }
    let output_dtype = output.dtype();
    let out = output.as_f32_mut().ok_or(BackendError::UnsupportedDType {
        op: OP,
        dtype: output_dtype,
    })?;
    let base = SharedPtr::new(out.as_mut_ptr());
    let pool = cpu.pool().ok_or(BackendError::InvalidParameter {
        op: OP,
        name: "pool",
    })?;
    let q8_slice = q8_blocks.as_slice();
    pool.for_each_range(total_rows, |range| {
        let mut offset = 0usize;
        for task in &tasks {
            let rows = task.matrix.rows;
            let start = range.start.saturating_sub(offset).min(rows);
            let end = range.end.saturating_sub(offset).min(rows);
            if start < end {
                let assigns = &assignment_order[task.start..task.end];
                for row in start..end {
                    // SAFETY: cada worker escreve apenas nas suas linhas;
                    // especialistas distintos têm atribuições disjuntas e
                    // `q8_slice` cobre todas as linhas de entrada.
                    unsafe {
                        fill_id_row(
                            &task.matrix,
                            row,
                            assigns,
                            row_map,
                            x,
                            cols,
                            q8_slice,
                            per_token,
                            &base,
                        );
                    }
                }
            }
            offset += rows;
        }
    });
    Ok(())
}

// Calcula uma linha de peso para todas as atribuições do seu especialista.
#[allow(clippy::too_many_arguments)]
unsafe fn fill_id_row(
    matrix: &QuantMatrix<'_>,
    row: usize,
    assigns: &[usize],
    row_map: &[usize],
    x: &[f32],
    cols: usize,
    q8_blocks: &[BlockQ8K],
    per_token: usize,
    base: &SharedPtr<f32>,
) {
    let row_data = matrix.row(row);
    let dtype = matrix.dtype;
    let rows = matrix.rows;
    let mut index = 0usize;
    #[cfg(target_arch = "x86_64")]
    while index + 4 <= assigns.len() {
        let a0 = assigns[index];
        let a1 = assigns[index + 1];
        let a2 = assigns[index + 2];
        let a3 = assigns[index + 3];
        let r0 = row_map[a0];
        let r1 = row_map[a1];
        let r2 = row_map[a2];
        let r3 = row_map[a3];
        let q8_refs = [
            &q8_blocks[r0 * per_token..(r0 + 1) * per_token],
            &q8_blocks[r1 * per_token..(r1 + 1) * per_token],
            &q8_blocks[r2 * per_token..(r2 + 1) * per_token],
            &q8_blocks[r3 * per_token..(r3 + 1) * per_token],
        ];
        let mut values = [0.0f32; 4];
        // SAFETY: o caminho agrupado exige AVX2/FMA e formato K-quant completo.
        unsafe {
            match dtype {
                DType::Q4_K => {
                    crate::simd_avx2::q4_k_q8_k_group4_avx2(row_data, &q8_refs, &mut values);
                }
                DType::Q5_K => {
                    crate::simd_avx2::q5_k_q8_k_group4_avx2(row_data, &q8_refs, &mut values);
                }
                DType::Q6_K => {
                    crate::simd_avx2::q6_k_q8_k_group4_avx2(row_data, &q8_refs, &mut values);
                }
                DType::IQ4_XS => {
                    crate::simd_avx2::iq4_xs_q8_k_group4_avx2(row_data, &q8_refs, &mut values);
                }
                _ => unreachable!("mat_mul_id agrupado só cobre formatos K-quant"),
            }
            for (value, assignment) in values.iter().zip([a0, a1, a2, a3]) {
                base.write(assignment * rows + row, *value);
            }
        }
        index += 4;
    }
    #[cfg(target_arch = "x86_64")]
    if index < assigns.len() {
        // Sobra de 1 a 3 atribuições. Com 2 ou 3, completa o quarteto repetindo
        // a primeira linha de entrada: o kernel decodifica o peso uma vez só
        // (o custo dominante) e os valores das posições extras são
        // descartados. Com 1 atribuição o kernel de um token é mais barato,
        // exceto no Q6_K de linhas curtas (2 blocos), onde o kernel de 4
        // amortiza a inicialização por linha.
        let remaining = assigns.len() - index;
        let pad = remaining > 1 || dtype == DType::Q6_K;
        if pad {
            let r0 = row_map[assigns[index]];
            let r1 = if remaining > 1 {
                row_map[assigns[index + 1]]
            } else {
                r0
            };
            let r2 = if remaining > 2 {
                row_map[assigns[index + 2]]
            } else {
                r0
            };
            let q8_refs = [
                &q8_blocks[r0 * per_token..(r0 + 1) * per_token],
                &q8_blocks[r1 * per_token..(r1 + 1) * per_token],
                &q8_blocks[r2 * per_token..(r2 + 1) * per_token],
                &q8_blocks[r0 * per_token..(r0 + 1) * per_token],
            ];
            let mut values = [0.0f32; 4];
            // SAFETY: o caminho agrupado exige AVX2/FMA e formato K-quant completo.
            unsafe {
                match dtype {
                    DType::Q4_K => {
                        crate::simd_avx2::q4_k_q8_k_group4_avx2(row_data, &q8_refs, &mut values);
                    }
                    DType::Q5_K => {
                        crate::simd_avx2::q5_k_q8_k_group4_avx2(row_data, &q8_refs, &mut values);
                    }
                    DType::Q6_K => {
                        crate::simd_avx2::q6_k_q8_k_group4_avx2(row_data, &q8_refs, &mut values);
                    }
                    DType::IQ4_XS => {
                        crate::simd_avx2::iq4_xs_q8_k_group4_avx2(row_data, &q8_refs, &mut values);
                    }
                    _ => unreachable!("mat_mul_id agrupado só cobre formatos K-quant"),
                }
                for (offset, value) in values[..remaining].iter().enumerate() {
                    let assignment = assigns[index + offset];
                    base.write(assignment * rows + row, *value);
                }
            }
            index = assigns.len();
        }
    }
    while index < assigns.len() {
        let assignment = assigns[index];
        let input_row = row_map[assignment];
        let q8 = &q8_blocks[input_row * per_token..(input_row + 1) * per_token];
        let value = dot_row_with(
            row_data,
            &x[input_row * cols..(input_row + 1) * cols],
            Some(q8),
            dtype,
        );
        // SAFETY: `row` é exclusivo deste worker e a atribuição pertence a este
        // especialista; a posição está dentro de `[n_out, rows]`.
        unsafe {
            base.write(assignment * rows + row, value);
        }
        index += 1;
    }
}
