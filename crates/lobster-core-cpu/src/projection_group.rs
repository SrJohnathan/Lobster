//! Produtos quantizados agrupados em um único despacho do pool.
//!
//! Dois formatos de grupo usam o mesmo caminho: produtos com uma entrada comum
//! (`mat_vec_group`, como `gate`/`up` dos especialistas de um MoE) e produtos
//! com uma entrada própria por item (`mat_vec_many`, como os `down`).

use std::sync::Arc;

use lobster_core_backend::BackendError;
use lobster_core_tensor::{DType, Tensor};

use crate::cpu::{CpuBackend, PARALLEL_MIN_WORK};
use crate::ops_quant::{QuantMatrix, dot_row_with, use_q8k_kernel};
use crate::pool::SpinPool;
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
    /// Entrada F32 do produto (comum ou própria, conforme o chamador).
    x: &'a [f32],
    /// Blocos Q8_K da entrada quando o formato usa o kernel inteiro.
    blocks: Option<Arc<Vec<BlockQ8K>>>,
    output: SharedPtr<f32>,
}

/// Trabalho de um produto quando peso, entrada e saída aceitam o caminho
/// agrupado; `None` cai no caminho sequencial validado por `mat_vec`.
fn product_work(weight: &Tensor, input: &Tensor, output: &Tensor) -> Option<usize> {
    let dims = weight.shape().dims();
    let input_dims = input.shape().dims();
    if !supported(weight.dtype())
        || input.dtype() != DType::F32
        || input.shape().rank() != 1
        || dims.len() != 2
        || dims[0] == 0
        || dims[0] % GROUP_ROWS != 0
        || dims[1] == 0
        || dims[1] != input_dims[0]
        || dims[1] % weight.dtype().block_values() != 0
        || output.dtype() != DType::F32
        || output.shape().dims() != [dims[0]]
    {
        return None;
    }
    Some(dims[0].saturating_mul(dims[1]))
}

/// Restringe `mat_vec_group` aos layouts suportados pelos kernels atuais.
pub(crate) fn eligible(
    cpu: &CpuBackend,
    input: &Tensor,
    products: &[(&Tensor, &mut Tensor)],
) -> bool {
    if cpu.pool().is_none() || products.len() < 2 {
        return false;
    }
    let mut work = 0usize;
    for (weight, output) in products {
        let Some(product) = product_work(weight, input, output) else {
            return false;
        };
        work = work.saturating_add(product);
    }
    work >= PARALLEL_MIN_WORK
}

/// Restringe `mat_vec_many` aos mesmos layouts, com entrada por produto.
pub(crate) fn eligible_many(
    cpu: &CpuBackend,
    products: &[(&Tensor, &Tensor, &mut Tensor)],
) -> bool {
    if cpu.pool().is_none() || products.len() < 2 {
        return false;
    }
    let mut work = 0usize;
    for (weight, input, output) in products {
        let Some(product) = product_work(weight, input, output) else {
            return false;
        };
        work = work.saturating_add(product);
    }
    work >= PARALLEL_MIN_WORK
}

/// Executa projeções elegíveis com a mesma entrada em faixas disjuntas de oito
/// linhas por worker.
pub(crate) fn execute(
    cpu: &CpuBackend,
    input: &Tensor,
    products: &mut [(&Tensor, &mut Tensor)],
) -> Result<(), BackendError> {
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
    for product in products.iter_mut() {
        let weight: &Tensor = product.0;
        let output: &mut Tensor = &mut *product.1;
        projections.push(prepare(cpu, weight, x, blocks.clone(), output)?);
    }
    run(cpu, &projections)
}

/// Executa projeções elegíveis com uma entrada própria por produto no mesmo
/// despacho do pool.
pub(crate) fn execute_many(
    cpu: &CpuBackend,
    products: &mut [(&Tensor, &Tensor, &mut Tensor)],
) -> Result<(), BackendError> {
    let mut projections = Vec::with_capacity(products.len());
    for product in products.iter_mut() {
        let weight: &Tensor = product.0;
        let input: &Tensor = product.1;
        let output: &mut Tensor = &mut *product.2;
        let cols = input.shape().dims()[0];
        let blocks = if use_q8k_kernel(weight.dtype()) {
            cpu.q8_blocks(input, DType::Q4_K, 1, cols, false)
        } else {
            None
        };
        let x = input.as_f32().expect("entrada F32 elegível");
        projections.push(prepare(cpu, weight, x, blocks, output)?);
    }
    run(cpu, &projections)
}

/// Valida o peso quantizado e prepara a projeção (repack e ponteiro de saída).
fn prepare<'a>(
    cpu: &CpuBackend,
    weight: &'a Tensor,
    x: &'a [f32],
    blocks: Option<Arc<Vec<BlockQ8K>>>,
    output: &mut Tensor,
) -> Result<Projection<'a>, BackendError> {
    let matrix = QuantMatrix::new(weight)?;
    // Decode (`mat_vec_group`): só Q4_K usa o repack GEMV; Q6_K segue no
    // kernel bruto, mais barato em banda para um token.
    #[cfg(target_arch = "x86_64")]
    let packed = cpu.repacked_q4k(weight).or_else(|| cpu.expert_q4k(weight));
    let values = output.as_f32_mut().expect("saída F32 elegível");
    Ok(Projection {
        matrix,
        #[cfg(target_arch = "x86_64")]
        packed,
        x,
        blocks,
        output: SharedPtr::new(values.as_mut_ptr()),
    })
}

/// Distribui os grupos de oito linhas de todas as projeções entre os workers.
fn run(cpu: &CpuBackend, projections: &[Projection<'_>]) -> Result<(), BackendError> {
    let pool: &SpinPool = cpu.pool().expect("grupo elegível exige pool");
    let groups: usize = projections.iter().map(|p| p.matrix.rows / GROUP_ROWS).sum();
    pool.for_each_range(groups, |range| {
        let (start, end) = (range.start, range.end);
        let mut offset = 0;
        for projection in projections {
            let count = projection.matrix.rows / GROUP_ROWS;
            let first = start.saturating_sub(offset).min(count);
            let last = end.saturating_sub(offset).min(count);
            for group in first..last {
                write_group(projection, group);
            }
            offset += count;
        }
    });
    Ok(())
}

/// Calcula oito linhas com o repack disponível ou com o kernel por linha.
fn write_group(projection: &Projection<'_>, group: usize) {
    let mut values = [0.0; GROUP_ROWS];
    let blocks = projection.blocks.as_deref().map(Vec::as_slice);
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
        fill_rows(projection, group, blocks, &mut values);
    }
    #[cfg(not(target_arch = "x86_64"))]
    fill_rows(projection, group, blocks, &mut values);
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
    blocks: Option<&[BlockQ8K]>,
    values: &mut [f32; GROUP_ROWS],
) {
    for (index, value) in values.iter_mut().enumerate() {
        let row = group * GROUP_ROWS + index;
        *value = dot_row_with(
            projection.matrix.row(row),
            projection.x,
            blocks,
            projection.matrix.dtype,
        );
    }
}
