//! Produtos quantizados com entrada comum e um único despacho do pool.

#[cfg(target_arch = "x86_64")]
use std::sync::Arc;

use lobster_core_backend::BackendError;
use lobster_core_tensor::{DType, Tensor};

use crate::cpu::{CpuBackend, PARALLEL_MIN_WORK};
use crate::ops_quant::{QuantMatrix, dot_row_with, use_q8k_kernel};
use crate::q8k::BlockQ8K;
#[cfg(target_arch = "x86_64")]
use crate::repack_cache::RepackedQ4K;
use crate::shared_ptr::SharedPtr;

const GROUP_ROWS: usize = 8;

/// Indica quais formatos têm kernels vetorizados disponíveis nesta CPU.
fn supported(dtype: DType) -> bool {
    if use_q8k_kernel(dtype) {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(dtype, DType::Q4_0 | DType::Q8_0) {
        return crate::simd_avx2::available();
    }
    false
}

/// Trabalho de uma projeção com saída F32 e grupos completos de oito linhas.
struct Projection<'a> {
    matrix: QuantMatrix<'a>,
    #[cfg(target_arch = "x86_64")]
    packed: Option<Arc<RepackedQ4K>>,
    output: SharedPtr<f32>,
}

/// Restringe o caminho agrupado aos layouts suportados pelos kernels atuais.
pub(crate) fn eligible(
    cpu: &CpuBackend,
    input: &Tensor,
    products: &[(&Tensor, &mut Tensor)],
) -> bool {
    if cpu.pool().is_none()
        || input.dtype() != DType::F32
        || input.shape().rank() != 1
        || products.len() < 2
    {
        return false;
    }
    let cols = input.shape().dims()[0];
    let mut work = 0usize;
    for (weight, output) in products {
        let dims = weight.shape().dims();
        if !supported(weight.dtype())
            || dims.len() != 2
            || dims[0] == 0
            || dims[0] % GROUP_ROWS != 0
            || dims[1] != cols
            || cols == 0
            || cols % weight.dtype().block_values() != 0
            || output.dtype() != DType::F32
            || output.shape().dims() != [dims[0]]
        {
            return false;
        }
        work = work.saturating_add(dims[0].saturating_mul(cols));
    }
    work >= PARALLEL_MIN_WORK
}

/// Executa projeções elegíveis em faixas disjuntas de oito linhas por worker.
pub(crate) fn execute(
    cpu: &CpuBackend,
    input: &Tensor,
    products: &mut [(&Tensor, &mut Tensor)],
) -> Result<(), BackendError> {
    let pool = cpu.pool().expect("grupo elegível exige pool");
    let cols = input.shape().dims()[0];
    // Apenas os formatos K usam ativações Q8_K. Q4_0 e Q8_0 usam F32.
    let blocks = if products
        .iter()
        .any(|(weight, _)| use_q8k_kernel(weight.dtype()))
    {
        cpu.q8_blocks(input, DType::Q4_K, 1, cols, false)
    } else {
        None
    };
    let x = input.as_f32().expect("entrada F32 elegível");
    let mut projections = Vec::with_capacity(products.len());
    for (weight, output) in products {
        let matrix = QuantMatrix::new(weight)?;
        // Decode (`mat_vec_group`): só Q4_K usa o repack GEMV; Q6_K segue no
        // kernel bruto, mais barato em banda para um token.
        #[cfg(target_arch = "x86_64")]
        let packed = cpu.repacked_q4k(weight);
        let values = output.as_f32_mut().expect("saída F32 elegível");
        projections.push(Projection {
            matrix,
            #[cfg(target_arch = "x86_64")]
            packed,
            output: SharedPtr::new(values.as_mut_ptr()),
        });
    }
    let groups: usize = projections.iter().map(|p| p.matrix.rows / GROUP_ROWS).sum();
    pool.for_each_range(groups, |range| {
        let (start, end) = (range.start, range.end);
        let mut offset = 0;
        for projection in &projections {
            let count = projection.matrix.rows / GROUP_ROWS;
            let first = start.saturating_sub(offset).min(count);
            let last = end.saturating_sub(offset).min(count);
            for group in first..last {
                write_group(projection, group, x, blocks.as_deref().map(Vec::as_slice));
            }
            offset += count;
        }
    });
    Ok(())
}

/// Calcula oito linhas com o repack disponível ou com o kernel por linha.
fn write_group(projection: &Projection<'_>, group: usize, x: &[f32], blocks: Option<&[BlockQ8K]>) {
    let mut values = [0.0; GROUP_ROWS];
    #[cfg(target_arch = "x86_64")]
    if let (Some(packed), Some(blocks)) = (&projection.packed, blocks) {
        // SAFETY: o repack só existe com AVX2/FMA e contém oito linhas completas
        // por grupo. A entrada Q8_K tem um bloco por 256 colunas.
        unsafe {
            crate::simd_avx2::q4_k_8x8_q8_k_avx2(
                packed.group(group),
                packed.blocks_per_row(),
                blocks,
                &mut values,
            );
        }
    } else {
        fill_rows(projection, group, x, blocks, &mut values);
    }
    #[cfg(not(target_arch = "x86_64"))]
    fill_rows(projection, group, x, blocks, &mut values);
    // SAFETY: cada grupo é atribuído a um único worker e está dentro da saída
    // F32 validada. O pool termina antes que os tensores voltem ao chamador.
    unsafe {
        projection
            .output
            .slice_mut(group * GROUP_ROWS, GROUP_ROWS)
            .copy_from_slice(&values);
    }
}

/// Calcula o grupo sem repack, preservando a ordem dos kernels individuais.
fn fill_rows(
    projection: &Projection<'_>,
    group: usize,
    x: &[f32],
    blocks: Option<&[BlockQ8K]>,
    values: &mut [f32; GROUP_ROWS],
) {
    for (index, value) in values.iter_mut().enumerate() {
        let row = group * GROUP_ROWS + index;
        *value = dot_row_with(
            projection.matrix.row(row),
            x,
            blocks,
            projection.matrix.dtype,
        );
    }
}
