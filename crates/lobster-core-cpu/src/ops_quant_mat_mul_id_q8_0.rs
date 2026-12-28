//! `mat_mul_id` Q8_0 no CPU: quantiza o lote de entrada uma vez e distribui
//! as linhas de todos os especialistas ativos no pool.

use std::sync::Arc;

use lobster_core_backend::BackendError;
use lobster_core_tensor::{DType, Tensor};

use crate::cpu::CpuBackend;
use crate::ops_quant::QuantMatrix;
use crate::q8_0_int::{self, Block};
use crate::shared_ptr::SharedPtr;

/// Indica se a chamada aceita o caminho agrupado Q8_0.
pub(crate) fn eligible(weights: &[Tensor], input: &Tensor, output: &Tensor) -> bool {
    !weights.is_empty()
        && weights
            .iter()
            .all(|weight| weight.dtype() == DType::Q8_0 && weight.shape().rank() == 2)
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

// Valida formas e índices; devolve `(linhas, colunas, linhas_entrada)`.
fn validate(
    weights: &[Tensor],
    input: &Tensor,
    row_map: &[usize],
    ids: &[usize],
    output: &Tensor,
) -> Result<(usize, usize, usize), BackendError> {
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
    let n_out = ids.len();
    if row_map.len() != n_out || output.shape().dims() != [n_out, rows] {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "saída ou row_map com forma incompatível".to_owned(),
        });
    }
    if ids.iter().any(|&id| id >= weights.len()) {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "ids",
        });
    }
    if row_map.iter().any(|&row| row >= idims[0]) {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "row_map",
        });
    }
    Ok((rows, cols, idims[0]))
}

/// Executa `mat_mul_id` no caminho agrupado Q8_0.
///
/// Devolve `Ok(false)` quando o cache inteiro Q8_0 não está disponível, para o
/// chamador usar o fallback genérico.
pub(crate) fn mat_mul_id(
    cpu: &CpuBackend,
    weights: &[Tensor],
    input: &Tensor,
    row_map: &[usize],
    ids: &[usize],
    output: &mut Tensor,
) -> Result<bool, BackendError> {
    const OP: &str = "mat_mul_id";
    let (rows, cols, n_input_rows) = validate(weights, input, row_map, ids, output)?;
    if ids.is_empty() {
        return Ok(true);
    }
    let Some(q8_blocks): Option<Arc<Vec<Block>>> = cpu.q8_0_blocks(input, n_input_rows, cols)
    else {
        return Ok(false);
    };
    let per_token = cols / 32;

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
    let n_out = ids.len();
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
        return Ok(true);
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
    let blocks = q8_blocks.as_slice();
    debug_assert_eq!(rows, tasks[0].matrix.rows);
    pool.for_each_range(total_rows, |range| {
        let mut offset = 0usize;
        for task in &tasks {
            let task_rows = task.matrix.rows;
            let start = range.start.saturating_sub(offset).min(task_rows);
            let end = range.end.saturating_sub(offset).min(task_rows);
            if start < end {
                let assigns = &assignment_order[task.start..task.end];
                for row in start..end {
                    let row_data = task.matrix.row(row);
                    for &assignment in assigns {
                        let input_row = row_map[assignment];
                        let q8 = &blocks[input_row * per_token..(input_row + 1) * per_token];
                        // SAFETY: o cache Q8_0 só existe com AVX2/FMA e os blocos
                        // cobrem as colunas; cada worker escreve linhas disjuntas.
                        let value = unsafe { q8_0_int::dot(row_data, q8) };
                        // SAFETY: `row` e a atribuição pertencem a este worker.
                        unsafe { base.write(assignment * rows + row, value) };
                    }
                }
            }
            offset += task_rows;
        }
    });
    Ok(true)
}
