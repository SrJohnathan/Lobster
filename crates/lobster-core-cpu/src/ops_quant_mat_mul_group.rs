//! Produto matriz-matriz Q8_0 agrupado: mesma entrada e um despacho do pool
//! para várias projeções (gate/up do especialista compartilhado em lote).

use std::sync::Arc;

use lobster_core_backend::BackendError;
use lobster_core_tensor::{DType, Tensor};

use crate::cpu::CpuBackend;
use crate::ops_quant::QuantMatrix;
use crate::q8_0_int::{self, Block};
use crate::shared_ptr::SharedPtr;

/// Indica se os produtos aceitam o caminho agrupado Q8_0 em lote.
pub(crate) fn eligible(input: &Tensor, products: &[(&Tensor, &mut Tensor)]) -> bool {
    !products.is_empty()
        && input.dtype() == DType::F32
        && input.shape().rank() == 2
        && products.iter().all(|(weight, output)| {
            weight.dtype() == DType::Q8_0
                && output.dtype() == DType::F32
                && weight.shape().rank() == 2
                && output.shape().rank() == 2
        })
}

// Valida e calcula os grupos de oito linhas por produto.
fn validate(
    input: &Tensor,
    products: &[(&Tensor, &mut Tensor)],
) -> Result<(usize, usize, usize), BackendError> {
    const OP: &str = "mat_mul_group";
    let idims = input.shape().dims();
    if idims.len() != 2 {
        return Err(BackendError::InvalidRank {
            op: OP,
            expected: "2 ([lote, colunas])",
            actual: idims.len(),
        });
    }
    let (batch, cols) = (idims[0], idims[1]);
    if batch == 0 || cols % 32 != 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "lote",
        });
    }
    let mut total_groups = 0usize;
    for (weight, output) in products {
        let matrix = QuantMatrix::new(weight)?;
        if matrix.cols != cols {
            return Err(BackendError::ShapeMismatch {
                op: OP,
                detail: "colunas diferentes entre produtos".to_owned(),
            });
        }
        if matrix.rows % 8 != 0 || output.shape().dims() != [batch, matrix.rows] {
            return Err(BackendError::ShapeMismatch {
                op: OP,
                detail: "saída agrupada com forma incompatível".to_owned(),
            });
        }
        total_groups += matrix.rows / 8;
    }
    Ok((batch, cols, total_groups))
}

// Preenche um grupo de oito linhas para todos os tokens do lote.
#[allow(clippy::too_many_arguments)]
fn fill_group(
    matrix: &QuantMatrix<'_>,
    packed: Option<&Arc<q8_0_int::Packed>>,
    group: usize,
    blocks: &[Block],
    per_token: usize,
    batch: usize,
    rows: usize,
    target: &SharedPtr<f32>,
) {
    let mut token = 0usize;
    if let Some(packed) = packed {
        while token + 4 <= batch {
            let first = token * per_token;
            let inputs: [&[Block]; 4] = [
                &blocks[first..first + per_token],
                &blocks[first + per_token..first + 2 * per_token],
                &blocks[first + 2 * per_token..first + 3 * per_token],
                &blocks[first + 3 * per_token..first + 4 * per_token],
            ];
            // SAFETY: o cache Q8_0 só cria o packed com F16C/AVX2/FMA.
            let values = unsafe { packed.gemm4(group, inputs) };
            for (offset, row_values) in values.iter().enumerate() {
                // SAFETY: o grupo pertence a um único worker em todos os tokens.
                unsafe {
                    target
                        .slice_mut((token + offset) * rows + group * 8, 8)
                        .copy_from_slice(row_values);
                }
            }
            token += 4;
        }
        while token < batch {
            let x = &blocks[token * per_token..(token + 1) * per_token];
            // SAFETY: o cache Q8_0 só cria o packed com F16C/AVX2/FMA.
            let values = unsafe { packed.dot(group, x) };
            // SAFETY: o grupo pertence a um único worker em todos os tokens.
            unsafe {
                target
                    .slice_mut(token * rows + group * 8, 8)
                    .copy_from_slice(&values);
            }
            token += 1;
        }
        return;
    }
    for row in group * 8..group * 8 + 8 {
        let row_data = matrix.row(row);
        for token in 0..batch {
            let x = &blocks[token * per_token..(token + 1) * per_token];
            // SAFETY: AVX2/FMA foram validados ao obter os blocos Q8_0.
            let value = unsafe { q8_0_int::dot(row_data, x) };
            // SAFETY: cada linha pertence a um único worker em todos os tokens.
            unsafe {
                target.write(token * rows + row, value);
            }
        }
    }
}

/// Executa `mat_mul_group` no caminho Q8_0 agrupado.
///
/// Devolve `Ok(false)` quando o cache Q8_0 inteiro não está disponível.
pub(crate) fn mat_mul_group(
    cpu: &CpuBackend,
    input: &Tensor,
    products: &mut [(&Tensor, &mut Tensor)],
) -> Result<bool, BackendError> {
    const OP: &str = "mat_mul_group";
    let (batch, cols, total_groups) = validate(input, products)?;
    if total_groups == 0 {
        return Ok(true);
    }
    let Some(blocks): Option<Arc<Vec<Block>>> = cpu.q8_0_blocks(input, batch, cols) else {
        return Ok(false);
    };
    let per_token = cols / 32;
    let mut projections = Vec::with_capacity(products.len());
    let mut start = 0usize;
    for (weight, output) in products {
        let matrix = QuantMatrix::new(weight)?;
        let output_dtype = output.dtype();
        let out = output.as_f32_mut().ok_or(BackendError::UnsupportedDType {
            op: OP,
            dtype: output_dtype,
        })?;
        let groups = matrix.rows / 8;
        let packed = cpu.q8_0_packed(weight);
        projections.push((
            matrix,
            SharedPtr::new(out.as_mut_ptr()),
            start,
            groups,
            packed,
        ));
        start += groups;
    }
    let pool = cpu.pool().ok_or(BackendError::InvalidParameter {
        op: OP,
        name: "pool",
    })?;
    let blocks = blocks.as_slice();
    pool.for_each_range(total_groups, |range| {
        for (matrix, target, product_start, groups, packed) in &projections {
            let first = range.start.saturating_sub(*product_start).min(*groups);
            let last = range.end.saturating_sub(*product_start).min(*groups);
            for group in first..last {
                fill_group(
                    matrix,
                    packed.as_ref(),
                    group,
                    blocks,
                    per_token,
                    batch,
                    matrix.rows,
                    target,
                );
            }
        }
    });
    Ok(true)
}
