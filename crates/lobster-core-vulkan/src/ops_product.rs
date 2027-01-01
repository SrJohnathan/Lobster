//! Produto matriz-matriz e matriz-vetor no backend Vulkan.
//!
//! Pesos densos (F32/F16) são convertidos para F32 no host; pesos quantizados
//! são enviados crus e consumidos bloco a bloco pelo shader `mat_mul_quant`,
//! sem expansão da matriz. O shader denso atende `mat_vec` com lote 1.

use lobster_core_backend::BackendError;
use lobster_core_quant::q8_0;
use lobster_core_tensor::{DType, Tensor};

use crate::device::VulkanBackend;
use crate::host::{dense_to_f32_bytes, f16_raw_bytes, quant_format_id, write_dense_from_f32_bytes};
use crate::metrics::Slot;
use crate::shader::ShaderKind;
use crate::validate::{checked_count, expect_dense, expect_rank, expect_shape, f32_bytes, to_u32};

/// Matriz quantizada validada em linhas de blocos completos.
pub(crate) struct QuantMatrix<'a> {
    pub(crate) source: &'a Tensor,
    pub(crate) dtype: DType,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) row_bytes: usize,
}

impl<'a> QuantMatrix<'a> {
    /// Valida forma, alinhamento de colunas e tamanho dos bytes de blocos.
    pub(crate) fn new(weight: &'a Tensor, op: &'static str) -> Result<Self, BackendError> {
        let dtype = weight.dtype();
        let Some(data) = weight.as_bytes() else {
            return Err(BackendError::UnsupportedDType { op, dtype });
        };
        let dims = weight.shape().dims();
        let (rows, cols) = (dims[0], dims[1]);
        let block_values = dtype.block_values();
        if cols % block_values != 0 {
            return Err(BackendError::ShapeMismatch {
                op,
                detail: format!(
                    "colunas ({cols}) não são múltiplas do bloco de {block_values} valores de {}",
                    dtype.as_str()
                ),
            });
        }
        let row_bytes = cols / block_values * dtype.block_bytes();
        let expected = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| BackendError::ShapeMismatch {
                op,
                detail: "dimensões quantizadas excedem o tamanho representável".to_owned(),
            })?;
        if data.len() != expected {
            return Err(BackendError::ShapeMismatch {
                op,
                detail: "dados quantizados inconsistentes com a forma".to_owned(),
            });
        }
        Ok(Self {
            source: weight,
            dtype,
            rows,
            cols,
            row_bytes,
        })
    }
}

/// Produto denso `output[lote, linhas] = weight[linhas, colunas] * input[lote, colunas]^T`.
fn dense_product(
    backend: &VulkanBackend,
    op: &'static str,
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
    batch: usize,
) -> Result<(), BackendError> {
    let dims = weight.shape().dims();
    let (rows, cols) = (dims[0], dims[1]);
    let rows_u32 = to_u32(op, rows, "linhas")?;
    let cols_u32 = to_u32(op, cols, "colunas")?;
    let batch_u32 = to_u32(op, batch, "lote")?;
    let input_bytes = dense_to_f32_bytes(input);
    let mut params = [0u32; 16];
    params[0] = rows_u32;
    params[1] = cols_u32;
    params[2] = batch_u32;
    // Lotes com mais de um token usam o kernel de 4 tokens por grupo, que
    // reutiliza cada peso entre os tokens; o shader de um token continua no
    // caminho de decode.
    let (shader, groups) = if batch >= 2 {
        (
            ShaderKind::MatMulDenseMulti,
            [rows_u32, batch_u32.div_ceil(4), 1],
        )
    } else {
        (ShaderKind::MatMulDense, [rows_u32, batch_u32, 1])
    };
    let output_len = f32_bytes(
        op,
        checked_count(op, rows, batch, "tamanho da saída")?,
        "saída",
    )?;
    let outputs = backend.execute(
        op,
        shader,
        groups,
        params,
        [
            Slot::Weight(weight),
            Slot::Read(&input_bytes),
            Slot::Write(output_len),
            Slot::Empty,
        ],
    )?;
    write_dense_from_f32_bytes(output, &outputs[2]);
    Ok(())
}

/// Quantiza as ativações de um lote em blocos Q8_0 no host e empacota cada
/// bloco em 9 `vec4<f32>` (escala + 32 quants como f32) para `MatMulQ8_0`.
///
/// Usa `q8_0::quantize_row`, a mesma referência do backend CPU (o caminho
/// AVX2 do CPU é bit a bit idêntico ao escalar), para que a ativação chegue ao
/// shader sem depender de divisão nem de arredondamento de ponto flutuante da
/// GPU: os drivers Vulkan reescrevem essas contas com fast-math e erram por
/// 1 ULP em empates `.5`. Os quants já vão convertidos para f32 para o shader
/// gastar ALU só com o peso. O layout é o mesmo do shader `quantize_q8_0`:
/// por token, `chunks * 9` `vec4<f32>`, a escala do bloco em `base + chunk` e
/// a palavra `k` (4 quants) em `base + chunks + k*chunks + chunk`.
fn q8_0_activation_blocks(
    op: &'static str,
    input: &Tensor,
    cols: usize,
    batch: usize,
) -> Result<Vec<u8>, BackendError> {
    let owned;
    let values: &[f32] = match input.as_f32() {
        Some(values) => values,
        None => {
            owned = input.to_f32();
            &owned
        }
    };
    let chunks = cols / q8_0::BLOCK_VALUES;
    let mut encoded = vec![0u8; chunks * q8_0::BLOCK_BYTES];
    let mut blocks = vec![0u8; batch * chunks * 9 * 16];
    for token in 0..batch {
        let start = token * cols;
        let row = values
            .get(start..start + cols)
            .ok_or(BackendError::ShapeMismatch {
                op,
                detail: "ativação incompatível com o lote".to_owned(),
            })?;
        q8_0::quantize_row(row, &mut encoded).map_err(|_| BackendError::ShapeMismatch {
            op,
            detail: "ativação incompatível com blocos Q8_0".to_owned(),
        })?;
        let base = token * chunks * 9;
        for (chunk, block) in encoded.chunks_exact(q8_0::BLOCK_BYTES).enumerate() {
            let d = lobster_core_tensor::F16::from_bits(u16::from_le_bytes([block[0], block[1]]));
            let scale_at = (base + chunk) * 16;
            blocks[scale_at..scale_at + 4].copy_from_slice(&d.to_f32().to_le_bytes());
            for k in 0..8 {
                let word_at = (base + chunks + k * chunks + chunk) * 16;
                for lane in 0..4 {
                    let value = f32::from(block[2 + k * 4 + lane] as i8);
                    let at = word_at + lane * 4;
                    blocks[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
        }
    }
    Ok(blocks)
}

/// Produto com peso quantizado `output[lote, linhas] = weight * input^T`.
fn quantized_product(
    backend: &VulkanBackend,
    op: &'static str,
    matrix: &QuantMatrix<'_>,
    input: &Tensor,
    output: &mut Tensor,
    batch: usize,
) -> Result<(), BackendError> {
    let dtype_id = quant_format_id(matrix.dtype).ok_or(BackendError::UnsupportedDType {
        op,
        dtype: matrix.dtype,
    })?;
    let rows_u32 = to_u32(op, matrix.rows, "linhas")?;
    let cols_u32 = to_u32(op, matrix.cols, "colunas")?;
    let batch_u32 = to_u32(op, batch, "lote")?;
    let row_bytes = to_u32(op, matrix.row_bytes, "bytes por linha")?;
    let mut params = [0u32; 16];
    params[0] = dtype_id;
    params[1] = rows_u32;
    params[2] = cols_u32;
    params[3] = batch_u32;
    params[4] = row_bytes;
    params[5] = matrix.dtype.block_values() as u32;
    params[6] = matrix.dtype.block_bytes() as u32;
    let multi = batch >= 2;
    let q8_planes = matrix.dtype == DType::Q8_0;
    let (shader, groups, input_bytes) = if q8_planes {
        // Q8_0 (um ou mais tokens): a ativação é quantizada no host e o shader
        // só faz a soma inteira e a cadeia de FMA, bit a bit igual ao CPU. Um
        // grupo de trabalho por linha e token; o peso chega no layout de
        // planos (ver `q8_0_layout`), então o passo da linha é o do plano.
        let chunks = matrix.cols / crate::q8_0_layout::BLOCK_VALUES;
        params[4] = to_u32(
            op,
            crate::q8_0_layout::row_stride_bytes(chunks),
            "bytes por linha",
        )?;
        // Até 8 blocos por linha, quatro linhas por grupo (oito raias cada);
        // acima disso, uma linha por grupo com as 32 threads nas colunas.
        let per_group = if chunks <= 8 { 4u32 } else { 1u32 };
        params[5] = per_group;
        let grid_x = if per_group == 4 {
            rows_u32.div_ceil(4)
        } else {
            rows_u32
        };
        (
            ShaderKind::MatMulQ8_0,
            [grid_x, batch_u32, 1],
            q8_0_activation_blocks(op, input, matrix.cols, batch)?,
        )
    } else if multi {
        // O kernel Q4_K em lote processa 2 linhas por grupo de trabalho.
        let (shader, rows_grid) = match matrix.dtype {
            DType::Q4_K => (ShaderKind::MatMulQ4KMulti, rows_u32.div_ceil(2)),
            DType::Q6_K => (ShaderKind::MatMulQ6KMulti, rows_u32),
            _ => (ShaderKind::MatMulQuantMulti, rows_u32),
        };
        (
            shader,
            [rows_grid, batch_u32.div_ceil(4), 1],
            dense_to_f32_bytes(input),
        )
    } else {
        // O kernel Q4_K processa 2 linhas por grupo de trabalho.
        let (shader, rows_grid) = match matrix.dtype {
            DType::Q4_K => (ShaderKind::MatMulQ4K, rows_u32.div_ceil(2)),
            DType::Q6_K => (ShaderKind::MatMulQ6K, rows_u32),
            _ => (ShaderKind::MatMulQuant, rows_u32),
        };
        (shader, [rows_grid, batch_u32, 1], dense_to_f32_bytes(input))
    };
    let output_len = f32_bytes(
        op,
        checked_count(op, matrix.rows, batch, "tamanho da saída")?,
        "saída",
    )?;
    let outputs = backend.execute(
        op,
        shader,
        groups,
        params,
        [
            if q8_planes {
                Slot::WeightQ8Planes(matrix.source)
            } else {
                Slot::Weight(matrix.source)
            },
            Slot::Read(&input_bytes),
            Slot::Write(output_len),
            Slot::Empty,
        ],
    )?;
    write_dense_from_f32_bytes(output, &outputs[2]);
    Ok(())
}

/// Valida e executa `mat_vec` (produto matriz-vetor).
pub(crate) fn mat_vec(
    backend: &VulkanBackend,
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "mat_vec";
    expect_rank(weight, OP, 2, "2 ([linhas, colunas])")?;
    expect_rank(input, OP, 1, "1 ([colunas])")?;
    expect_rank(output, OP, 1, "1 ([linhas])")?;
    let dims = weight.shape().dims();
    let (rows, cols) = (dims[0], dims[1]);
    expect_shape(input, OP, &[cols])?;
    expect_shape(output, OP, &[rows])?;
    expect_dense(input, OP)?;
    expect_dense(output, OP)?;
    if weight.dtype().is_quantized() {
        let matrix = QuantMatrix::new(weight, OP)?;
        return quantized_product(backend, OP, &matrix, input, output, 1);
    }
    expect_dense(weight, OP)?;
    dense_product(backend, OP, weight, input, output, 1)
}

// Valida formas e tipos comuns ao produto matriz-matriz e devolve dimensões.
fn validate_matmul(
    op: &'static str,
    weight: &Tensor,
    input: &Tensor,
    output: &Tensor,
) -> Result<(usize, usize, usize), BackendError> {
    expect_rank(weight, op, 2, "2 ([linhas, colunas])")?;
    expect_rank(input, op, 2, "2 ([lote, colunas])")?;
    expect_rank(output, op, 2, "2 ([lote, linhas])")?;
    let w_dims = weight.shape().dims();
    let (rows, cols) = (w_dims[0], w_dims[1]);
    let i_dims = input.shape().dims();
    let (batch, input_cols) = (i_dims[0], i_dims[1]);
    if input_cols != cols {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: format!("colunas da entrada ({input_cols}) diferentes das do peso ({cols})"),
        });
    }
    if batch == 0 {
        return Err(BackendError::InvalidParameter { op, name: "lote" });
    }
    expect_shape(output, op, &[batch, rows])?;
    expect_dense(input, op)?;
    expect_dense(output, op)?;
    Ok((rows, cols, batch))
}

/// Valida e executa `mat_mul` (produto matriz-matriz em lote).
pub(crate) fn mat_mul(
    backend: &VulkanBackend,
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "mat_mul";
    let (_, _, batch) = validate_matmul(OP, weight, input, output)?;
    if weight.dtype().is_quantized() {
        let matrix = QuantMatrix::new(weight, OP)?;
        return quantized_product(backend, OP, &matrix, input, output, batch);
    }
    expect_dense(weight, OP)?;
    dense_product(backend, OP, weight, input, output, batch)
}

/// Produto matriz-matriz sem cache persistente de pesos.
///
/// Pesos F16 sobem crus e são decodificados no shader; pesos F32 sobem como
/// F32. O buffer do peso é temporário, liberado após o despacho, e não entra
/// no cache LRU nem provoca despejos de outros pesos. Pesos quantizados
/// seguem o caminho quantizado normal.
pub(crate) fn mat_mul_transient(
    backend: &VulkanBackend,
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "mat_mul_transient";
    let (rows, cols, batch) = validate_matmul(OP, weight, input, output)?;
    if weight.dtype().is_quantized() {
        let matrix = QuantMatrix::new(weight, OP)?;
        return quantized_product(backend, OP, &matrix, input, output, batch);
    }
    expect_dense(weight, OP)?;
    let (weight_bytes, f16) = match weight.dtype() {
        DType::F16 => (
            f16_raw_bytes(weight).ok_or(BackendError::UnsupportedDType {
                op: OP,
                dtype: DType::F16,
            })?,
            true,
        ),
        DType::F32 => (dense_to_f32_bytes(weight), false),
        other => {
            return Err(BackendError::UnsupportedDType {
                op: OP,
                dtype: other,
            });
        }
    };
    let rows_u32 = to_u32(OP, rows, "linhas")?;
    let cols_u32 = to_u32(OP, cols, "colunas")?;
    let batch_u32 = to_u32(OP, batch, "lote")?;
    let input_bytes = dense_to_f32_bytes(input);
    let mut params = [0u32; 16];
    params[0] = rows_u32;
    params[1] = cols_u32;
    params[2] = batch_u32;
    let multi = batch >= 2;
    let (shader, groups) = match (f16, multi) {
        (true, true) => (
            ShaderKind::MatMulDenseF16Multi,
            [rows_u32.div_ceil(4), batch_u32.div_ceil(8), 1],
        ),
        (true, false) => (ShaderKind::MatMulDenseF16, [rows_u32, batch_u32, 1]),
        (false, true) => (
            ShaderKind::MatMulDenseMulti,
            [rows_u32, batch_u32.div_ceil(4), 1],
        ),
        (false, false) => (ShaderKind::MatMulDense, [rows_u32, batch_u32, 1]),
    };
    let output_len = f32_bytes(
        OP,
        checked_count(OP, rows, batch, "tamanho da saída")?,
        "saída",
    )?;
    // O peso entra como leitura temporária (slot `Read`), nunca no cache LRU.
    let outputs = backend.execute(
        OP,
        shader,
        groups,
        params,
        [
            Slot::Read(&weight_bytes),
            Slot::Read(&input_bytes),
            Slot::Write(output_len),
            Slot::Empty,
        ],
    )?;
    write_dense_from_f32_bytes(output, &outputs[2]);
    Ok(())
}
