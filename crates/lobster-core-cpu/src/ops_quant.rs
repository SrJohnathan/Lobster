//! Kernels para pesos quantizados (Q8_0, Q4_0, Q4_K e Q6_K).
//!
//! Cada linha da matriz é processada bloco a bloco: o bloco é decodificado
//! para um buffer fixo na pilha e acumulado diretamente com o vetor de entrada,
//! sem expandir a matriz inteira para F32. O backend escolhe entre o caminho
//! escalar e os kernels SIMD em tempo de execução.

use crate::pool::SpinPool;
use crate::q8k::{self, BlockQ8K};
use crate::repack_cache::RepackedQ4K;
use crate::shared_ptr::SharedPtr;
use crate::slice::{Slice, SliceMut};
use lobster_core_backend::BackendError;
use lobster_core_quant::{iq4_nl, iq4_xs, q4_0, q4_k, q5_k, q6_k, q8_0};
use lobster_core_tensor::{DType, F16, Tensor};

/// Indica se o formato usa o caminho inteiro Q8_K com AVX2/FMA.
#[cfg(target_arch = "x86_64")]
pub(crate) fn use_q8k_kernel(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Q4_K | DType::Q5_K | DType::Q6_K | DType::IQ4_XS
    ) && crate::simd_avx2::available()
}

/// Em arquiteturas sem AVX2, os formatos K-quant usam o caminho escalar F32.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn use_q8k_kernel(_dtype: DType) -> bool {
    false
}

/// Visão validada de uma matriz quantizada em linhas de blocos completos.
pub(crate) struct QuantMatrix<'a> {
    pub(crate) dtype: DType,
    pub(crate) data: &'a [u8],
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) row_bytes: usize,
}

impl<'a> QuantMatrix<'a> {
    /// Valida a matriz quantizada e calcula o tamanho de cada linha em bytes.
    pub(crate) fn new(weight: &'a Tensor) -> Result<Self, BackendError> {
        const OP: &str = "mat_vec";
        let dtype = weight.dtype();
        let data = weight
            .as_bytes()
            .ok_or(BackendError::UnsupportedDType { op: OP, dtype })?;
        let dims = weight.shape().dims();
        let (rows, cols) = (dims[0], dims[1]);
        let block_values = dtype.block_values();
        if cols % block_values != 0 {
            return Err(BackendError::ShapeMismatch {
                op: OP,
                detail: format!(
                    "colunas ({cols}) não são múltiplas do bloco de {block_values} valores de {}",
                    dtype.as_str()
                ),
            });
        }
        let row_bytes = cols / block_values * dtype.block_bytes();
        let expected = rows
            .checked_mul(row_bytes)
            .ok_or(BackendError::ShapeMismatch {
                op: OP,
                detail: "dimensões quantizadas excedem o tamanho representável".to_owned(),
            })?;
        if data.len() != expected {
            return Err(BackendError::ShapeMismatch {
                op: OP,
                detail: "dados quantizados inconsistentes com a forma".to_owned(),
            });
        }
        Ok(Self {
            dtype,
            data,
            rows,
            cols,
            row_bytes,
        })
    }

    /// Bytes da linha `row`, com todos os seus blocos completos.
    pub(crate) fn row(&self, row: usize) -> &[u8] {
        let start = row * self.row_bytes;
        &self.data[start..start + self.row_bytes]
    }
}

/// Extrai as ativações como `&[f32]`, convertendo F16 uma única vez por chamada.
pub(crate) fn activations(input: &Tensor) -> (Vec<f32>, Option<&[f32]>) {
    match Slice::new(input) {
        Slice::F32(values) => (Vec::new(), Some(values)),
        Slice::F16(values) => {
            let converted: Vec<f32> = values.iter().map(|value| value.to_f32()).collect();
            (converted, None)
        }
    }
}

/// Produto matriz-vetor `y = W * x` com peso quantizado (caminho escalar).
///
/// `weight` tem forma `[linhas, colunas]`, com cada linha formada por blocos
/// completos de `dtype`; `input` e `output` já foram validados pelo chamador.
pub(crate) fn mat_vec(
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
    q8_cached: Option<&[BlockQ8K]>,
    _packed: Option<&RepackedQ4K>,
) -> Result<(), BackendError> {
    let matrix = QuantMatrix::new(weight)?;
    let (owned, borrowed) = activations(input);
    let x: &[f32] = borrowed.unwrap_or(&owned);
    let q8_owned = if q8_cached.is_none() {
        prepare_q8(x, matrix.dtype)
    } else {
        None
    };
    let q8_blocks = q8_cached.or(q8_owned.as_deref());
    #[cfg(target_arch = "x86_64")]
    if let (Some(packed), Some(blocks)) = (_packed, q8_blocks) {
        if packed.rows() == matrix.rows && packed.columns() == matrix.cols {
            mat_vec_repacked(packed, blocks, output);
            return Ok(());
        }
    }
    let mut y = SliceMut::new(output);
    for row in 0..matrix.rows {
        y.set(
            row,
            dot_row_with(matrix.row(row), x, q8_blocks, matrix.dtype),
        );
    }
    Ok(())
}

/// Versão paralela de `mat_vec` quantizado: distribui as linhas no pool.
///
/// O chamador já validou formas, ranks e tipos; a saída é densa.
pub(crate) fn mat_vec_parallel(
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
    pool: &SpinPool,
    q8_cached: Option<&[BlockQ8K]>,
    _packed: Option<&RepackedQ4K>,
) -> Result<(), BackendError> {
    let matrix = QuantMatrix::new(weight)?;
    let (owned, borrowed) = activations(input);
    let x: &[f32] = borrowed.unwrap_or(&owned);
    let q8_owned = if q8_cached.is_none() {
        prepare_q8(x, matrix.dtype)
    } else {
        None
    };
    let q8_slice = q8_cached.or(q8_owned.as_deref());
    #[cfg(target_arch = "x86_64")]
    if let (Some(packed), Some(blocks)) = (_packed, q8_slice) {
        if packed.rows() == matrix.rows && packed.columns() == matrix.cols {
            mat_vec_repacked_parallel(packed, blocks, output, pool);
            return Ok(());
        }
    }
    let dtype = matrix.dtype;
    let rows = matrix.rows;
    if let Some(out) = output.as_f32_mut() {
        let base = SharedPtr::new(out.as_mut_ptr());
        pool.for_each_range(rows, move |range| {
            for row in range {
                let value = dot_row_with(matrix.row(row), x, q8_slice, dtype);
                // SAFETY: cada worker escreve apenas em [start, end), faixas disjuntas.
                unsafe {
                    base.write(row, value);
                }
            }
        });
        return Ok(());
    }
    let mut temp = vec![0.0f32; rows];
    let base = SharedPtr::new(temp.as_mut_ptr());
    pool.for_each_range(rows, move |range| {
        for row in range {
            let value = dot_row_with(matrix.row(row), x, q8_slice, dtype);
            // SAFETY: cada worker escreve apenas em [start, end), faixas disjuntas.
            unsafe {
                base.write(row, value);
            }
        }
    });
    if let Some(out) = output.as_f16_mut() {
        for (slot, &value) in out.iter_mut().zip(temp.iter()) {
            *slot = F16::from_f32(value);
        }
    } else {
        unreachable!("saída densa validada pelo backend");
    }
    Ok(())
}

/// Produto matriz-vetor com peso quantizado repackado em 8×8 (kernels AVX2).
///
/// O chamador garante AVX2/FMA (repack só é criado nesse caso), forma
/// compatível e `q8` com um bloco por bloco de coluna.
#[cfg(target_arch = "x86_64")]
fn mat_vec_repacked(packed: &RepackedQ4K, q8: &[BlockQ8K], output: &mut Tensor) {
    let blocks = packed.blocks_per_row();
    let q8 = &q8[..blocks];
    let mut y = SliceMut::new(output);
    for group in 0..packed.row_groups() {
        let mut out = [0.0f32; 8];
        // SAFETY: o repack exige AVX2+FMA e `group` tem `blocks * 1152` bytes.
        unsafe {
            crate::simd_avx2::q4_k_8x8_q8_k_avx2(packed.group(group), blocks, q8, &mut out);
        }
        for (row, &value) in out.iter().enumerate() {
            y.set(group * 8 + row, value);
        }
    }
}

/// Versão paralela: distribui grupos de 8 linhas no pool sem cópia extra em F32.
#[cfg(target_arch = "x86_64")]
fn mat_vec_repacked_parallel(
    packed: &RepackedQ4K,
    q8: &[BlockQ8K],
    output: &mut Tensor,
    pool: &SpinPool,
) {
    let rows = packed.rows();
    let groups = packed.row_groups();
    let blocks = packed.blocks_per_row();
    let q8 = &q8[..blocks];
    if let Some(out) = output.as_f32_mut() {
        let base = SharedPtr::new(out.as_mut_ptr());
        pool.for_each_range(groups, move |range| {
            for group in range {
                let mut out_group = [0.0f32; 8];
                // SAFETY: cada worker lê o peso inteiro e escreve só no seu grupo.
                unsafe {
                    crate::simd_avx2::q4_k_8x8_q8_k_avx2(
                        packed.group(group),
                        blocks,
                        q8,
                        &mut out_group,
                    );
                    let slots = base.slice_mut(group * 8, 8);
                    slots.copy_from_slice(&out_group);
                }
            }
        });
        return;
    }
    let mut temp = vec![0.0f32; rows];
    let base = SharedPtr::new(temp.as_mut_ptr());
    pool.for_each_range(groups, move |range| {
        for group in range {
            let mut out = [0.0f32; 8];
            // SAFETY: cada worker lê o peso inteiro e escreve só no seu grupo.
            unsafe {
                crate::simd_avx2::q4_k_8x8_q8_k_avx2(packed.group(group), blocks, q8, &mut out);
                let slots = base.slice_mut(group * 8, 8);
                slots.copy_from_slice(&out);
            }
        }
    });
    write_rows(&temp, output);
}

/// Copia `values` para uma saída densa F32 ou F16 já validada pelo backend.
#[cfg(target_arch = "x86_64")]
fn write_rows(values: &[f32], output: &mut Tensor) {
    if let Some(out) = output.as_f32_mut() {
        out.copy_from_slice(values);
    } else if let Some(out) = output.as_f16_mut() {
        for (slot, &value) in out.iter_mut().zip(values.iter()) {
            *slot = F16::from_f32(value);
        }
    } else {
        unreachable!("saída densa validada pelo backend");
    }
}

/// Quantiza as ativações em Q8_K quando o kernel AVX2 vai ser usado.
fn prepare_q8(x: &[f32], dtype: DType) -> Option<Vec<BlockQ8K>> {
    if !use_q8k_kernel(dtype) {
        return None;
    }
    debug_assert_eq!(x.len() % 256, 0, "K-quant exige colunas múltiplas de 256");
    let mut blocks = Vec::new();
    q8k::quantize_row(x, &mut blocks);
    Some(blocks)
}

/// Produto escalar de uma linha escolhendo o kernel AVX2 ou o escalar F32.
pub(crate) fn dot_row_with(
    row_data: &[u8],
    x: &[f32],
    q8: Option<&[BlockQ8K]>,
    dtype: DType,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if matches!(dtype, DType::Q4_0 | DType::Q8_0) && crate::simd_avx2::available() {
        // SAFETY: AVX2/FMA foram detectados e a matriz validada contém blocos
        // completos, com 32 ativações F32 por bloco.
        return unsafe { crate::simd_avx2::legacy_dot(row_data, x, dtype) };
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(q8) = q8 {
        // SAFETY: `prepare_q8` só devolve blocos quando `use_q8k_kernel`
        // confirmou AVX2+FMA e o formato é Q4_K/Q5_K/Q6_K; `QuantMatrix` garante
        // blocos completos e `q8` tem um bloco por bloco de peso.
        return unsafe {
            match dtype {
                DType::Q4_K => crate::simd_avx2::q4_k_q8_k_avx2(row_data, q8),
                DType::Q5_K => crate::simd_avx2::q5_k_q8_k_avx2(row_data, q8),
                DType::IQ4_XS => crate::simd_avx2::iq4_xs_q8_k_avx2(row_data, q8),
                DType::Q6_K => crate::simd_avx2::q6_k_q8_k_avx2(row_data, q8),
                _ => dot_row(row_data, x, dtype),
            }
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = q8;
    dot_row(row_data, x, dtype)
}

/// Produto escalar de uma linha quantizada com ativações F32.
pub(crate) fn dot_row(row_data: &[u8], x: &[f32], dtype: DType) -> f32 {
    match dtype {
        DType::Q8_0 => dot_blocks_f32::<{ q8_0::BLOCK_BYTES }, { q8_0::BLOCK_VALUES }>(
            row_data,
            x,
            q8_0::dequantize_block,
        ),
        DType::Q4_0 => dot_blocks_f32::<{ q4_0::BLOCK_BYTES }, { q4_0::BLOCK_VALUES }>(
            row_data,
            x,
            q4_0::dequantize_block,
        ),
        DType::Q4_K => dot_blocks_f32::<{ q4_k::BLOCK_BYTES }, { q4_k::BLOCK_VALUES }>(
            row_data,
            x,
            q4_k::dequantize_block,
        ),
        DType::Q5_K => dot_blocks_f32::<{ q5_k::BLOCK_BYTES }, { q5_k::BLOCK_VALUES }>(
            row_data,
            x,
            q5_k::dequantize_block,
        ),
        DType::Q6_K => dot_blocks_f32::<{ q6_k::BLOCK_BYTES }, { q6_k::BLOCK_VALUES }>(
            row_data,
            x,
            q6_k::dequantize_block,
        ),
        DType::IQ4_NL => dot_blocks_f32::<{ iq4_nl::BLOCK_BYTES }, { iq4_nl::BLOCK_VALUES }>(
            row_data,
            x,
            iq4_nl::dequantize_block,
        ),
        DType::IQ4_XS => dot_blocks_f32::<{ iq4_xs::BLOCK_BYTES }, { iq4_xs::BLOCK_VALUES }>(
            row_data,
            x,
            iq4_xs::dequantize_block,
        ),
        DType::F32 | DType::F16 => unreachable!("dot_row chamado apenas para tipos quantizados"),
    }
}

/// Acumula o produto escalar de uma linha quantizada com ativações F32.
fn dot_blocks_f32<const BB: usize, const BV: usize>(
    row: &[u8],
    x: &[f32],
    dequantize: fn(&[u8; BB], &mut [f32; BV]),
) -> f32 {
    let mut block = [0u8; BB];
    let mut values = [0.0f32; BV];
    let mut sum = 0.0f32;
    for (block_index, chunk) in row.chunks_exact(BB).enumerate() {
        block.copy_from_slice(chunk);
        dequantize(&block, &mut values);
        let base = block_index * BV;
        for (offset, &value) in values.iter().enumerate() {
            sum += value * x[base + offset];
        }
    }
    sum
}
