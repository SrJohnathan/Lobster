//! Implementação padrão de `mat_mul_id`: agrupa por especialista e chama
//! `mat_mul` em cada grupo.

use lobster_core_tensor::{DType, Shape, Tensor};

use crate::{Backend, BackendError};

// Converte erro de alocação de tensor em erro de execução do backend.
fn tensor_error(err: lobster_core_tensor::TensorError) -> BackendError {
    BackendError::ExecutionFailed {
        op: "mat_mul_id",
        detail: err.to_string(),
    }
}

// Valida as formas e os índices de `mat_mul_id`.
pub(crate) fn validate(
    weights: &[Tensor],
    input: &Tensor,
    row_map: &[usize],
    ids: &[usize],
    output: &Tensor,
) -> Result<(usize, usize), BackendError> {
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
    if row_map.iter().any(|&row| row >= idims[0]) {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "row_map",
        });
    }
    Ok((rows, cols))
}

// Executa um grupo de atribuições do mesmo especialista com `mat_mul`.
#[allow(clippy::too_many_arguments)]
fn run_group<B: Backend + ?Sized>(
    backend: &B,
    weight: &Tensor,
    input: &Tensor,
    row_map: &[usize],
    assigns: &[usize],
    output: &mut Tensor,
    rows: usize,
    cols: usize,
) -> Result<(), BackendError> {
    const OP: &str = "mat_mul_id";
    let count = assigns.len();
    let gathered = match input.dtype() {
        DType::F32 => {
            let data = input.as_f32().ok_or(BackendError::UnsupportedDType {
                op: OP,
                dtype: input.dtype(),
            })?;
            let mut values = Vec::with_capacity(count * cols);
            for &assignment in assigns {
                let row = row_map[assignment];
                values.extend_from_slice(&data[row * cols..(row + 1) * cols]);
            }
            Tensor::from_f32(Shape::new(vec![count, cols]), values).map_err(tensor_error)?
        }
        DType::F16 => {
            let data = input.as_f16().ok_or(BackendError::UnsupportedDType {
                op: OP,
                dtype: input.dtype(),
            })?;
            let mut values = Vec::with_capacity(count * cols);
            for &assignment in assigns {
                let row = row_map[assignment];
                values.extend_from_slice(&data[row * cols..(row + 1) * cols]);
            }
            Tensor::from_f16(Shape::new(vec![count, cols]), values).map_err(tensor_error)?
        }
        dtype => return Err(BackendError::UnsupportedDType { op: OP, dtype }),
    };
    let mut temp = match output.dtype() {
        DType::F32 => Tensor::zeros_f32(Shape::new(vec![count, rows])),
        DType::F16 => Tensor::zeros_f16(Shape::new(vec![count, rows])),
        dtype => return Err(BackendError::UnsupportedDType { op: OP, dtype }),
    }
    .map_err(tensor_error)?;
    backend.mat_mul(weight, &gathered, &mut temp)?;
    let output_dtype = output.dtype();
    match output_dtype {
        DType::F32 => {
            let source = temp.as_f32().ok_or(BackendError::UnsupportedDType {
                op: OP,
                dtype: temp.dtype(),
            })?;
            let target = output.as_f32_mut().ok_or(BackendError::UnsupportedDType {
                op: OP,
                dtype: output_dtype,
            })?;
            for (index, &assignment) in assigns.iter().enumerate() {
                let range = assignment * rows..(assignment + 1) * rows;
                target[range].copy_from_slice(&source[index * rows..(index + 1) * rows]);
            }
        }
        DType::F16 => {
            let source = temp.as_f16().ok_or(BackendError::UnsupportedDType {
                op: OP,
                dtype: temp.dtype(),
            })?;
            let target = output.as_f16_mut().ok_or(BackendError::UnsupportedDType {
                op: OP,
                dtype: output_dtype,
            })?;
            for (index, &assignment) in assigns.iter().enumerate() {
                let range = assignment * rows..(assignment + 1) * rows;
                target[range].copy_from_slice(&source[index * rows..(index + 1) * rows]);
            }
        }
        dtype => return Err(BackendError::UnsupportedDType { op: OP, dtype }),
    }
    Ok(())
}

/// Implementação padrão de `mat_mul_id`: agrupa atribuições por especialista
/// e chama `mat_mul` em cada grupo.
///
/// Também serve de fallback para backends que não têm caminho agrupado para a
/// combinação de tipos/layout recebida.
pub fn fallback<B: Backend + ?Sized>(
    backend: &B,
    weights: &[Tensor],
    input: &Tensor,
    row_map: &[usize],
    ids: &[usize],
    output: &mut Tensor,
) -> Result<(), BackendError> {
    let (rows, cols) = validate(weights, input, row_map, ids, output)?;
    if ids.is_empty() {
        return Ok(());
    }
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); weights.len()];
    for (assignment, &id) in ids.iter().enumerate() {
        groups[id].push(assignment);
    }
    for (expert, assigns) in groups.iter().enumerate() {
        if assigns.is_empty() {
            continue;
        }
        run_group(
            backend,
            &weights[expert],
            input,
            row_map,
            assigns,
            output,
            rows,
            cols,
        )?;
    }
    Ok(())
}
