//! Produto com peso Q8_0 no plano: quantização da ativação no dispositivo e
//! kernel exato `mat_mul_q8_0`.
//!
//! A ativação F32 residente é quantizada pelo shader `quantize_q8_0` no mesmo
//! layout de blocos que o kernel espera (36 f32 por bloco de 32 valores: a
//! escala F16 convertida para f32 e os 32 quants inteiros em f32). O produto
//! então usa `mat_mul_q8_0`, que espelha bit a bit a cadeia de FMA do kernel
//! empacotado do CPU; nada da ativação volta ao host.

use lobster_core_backend::{BackendError, DeviceTensorId};
use lobster_core_tensor::{DType, Shape, Tensor};

use crate::memory::exec_error;
use crate::plan::VulkanPlan;
use crate::shader::ShaderKind;
use crate::validate::to_u32;

/// Valores por bloco Q8_0.
const BLOCK_VALUES: usize = 32;
/// Elementos f32 por bloco no layout de ativação (9 `vec4<f32>`).
const ACTIVATION_BLOCK: usize = 36;

/// Registra `output = weight * input` para peso Q8_0 e ativação F32.
///
/// `rows`, `cols` e `batch` já vêm validados pelo chamador (`input` com forma
/// `[cols]` ou `[batch, cols]`; `output` com `[rows]` ou `[batch, rows]`).
#[allow(clippy::too_many_arguments)]
pub(super) fn product(
    plan: &mut VulkanPlan<'_>,
    op: &'static str,
    weight: &Tensor,
    input: DeviceTensorId,
    output: DeviceTensorId,
    rows: usize,
    cols: usize,
    batch: usize,
) -> Result<(), BackendError> {
    if weight.dtype() != DType::Q8_0 {
        return Err(BackendError::UnsupportedDType {
            op,
            dtype: weight.dtype(),
        });
    }
    if rows == 0 || cols == 0 || batch == 0 || cols % BLOCK_VALUES != 0 {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: format!(
                "produto Q8_0 com dimensões inválidas: linhas {rows}, colunas {cols}, lote {batch}"
            ),
        });
    }
    let chunks = cols / BLOCK_VALUES;
    // O peso chega no layout de planos; o passo da linha é o do plano
    // (alinhado a 4 bytes), não o do bloco bruto.
    let row_bytes = crate::q8_0_layout::row_stride_bytes(chunks);
    let rows_u32 = to_u32(op, rows, "linhas")?;
    let cols_u32 = to_u32(op, cols, "colunas")?;
    let batch_u32 = to_u32(op, batch, "lote")?;
    let chunks_u32 = to_u32(op, chunks, "blocos")?;
    let row_bytes_u32 = to_u32(op, row_bytes, "bytes por linha")?;
    if rows_u32 > plan.context.max_work_group_counts[0]
        || batch_u32 > plan.context.max_work_group_counts[1]
        || chunks_u32 > plan.context.max_work_group_counts[0]
    {
        return Err(exec_error(
            op,
            format!(
                "grade do produto Q8_0 ({rows_u32}x{batch_u32} e {chunks_u32} blocos) excede o limite do dispositivo"
            ),
        ));
    }
    // Blocos da ativação: um tensor temporário F32 do plano, preenchido pelo
    // shader de quantização dentro do mesmo command buffer.
    let blocks = super::tensor::alloc(
        plan,
        Shape::new(vec![batch, chunks * ACTIVATION_BLOCK]),
        DType::F32,
    )?;
    let blocks_buffer = plan.tensor(blocks, op)?.buffer;
    let blocks_size = plan.tensor(blocks, op)?.size;
    let (weight_buffer, weight_size) = plan.context.resolve_weight_q8_0_planes(op, weight)?;
    let input_buffer = plan.tensor(input, op)?.buffer;
    let input_size = plan.tensor(input, op)?.size;
    let output_buffer = plan.tensor(output, op)?.buffer;
    let output_size = plan.tensor(output, op)?.size;
    let dummy = plan.context.dummy_buffer;
    let mut params = [0u32; 16];
    params[0] = cols_u32;
    params[1] = batch_u32;
    params[2] = chunks_u32;
    params[3] = 127.0f32.to_bits();
    plan.push_dispatch(
        op,
        ShaderKind::QuantizeQ8_0,
        [chunks_u32, batch_u32, 1],
        params,
        [input_buffer, blocks_buffer, dummy, dummy],
        [input_size, blocks_size, 4, 4],
    )?;
    // Até 8 blocos por linha, quatro linhas por grupo (oito raias cada);
    // acima disso, uma linha por grupo com as 32 threads nas colunas.
    let per_group = if chunks_u32 <= 8 { 4u32 } else { 1u32 };
    let grid_x = if per_group == 4 {
        rows_u32.div_ceil(4)
    } else {
        rows_u32
    };
    let mut params = [0u32; 16];
    params[1] = rows_u32;
    params[2] = cols_u32;
    params[3] = batch_u32;
    params[4] = row_bytes_u32;
    params[5] = per_group;
    plan.push_dispatch(
        op,
        ShaderKind::MatMulQ8_0,
        [grid_x, batch_u32, 1],
        params,
        [weight_buffer, blocks_buffer, output_buffer, dummy],
        [weight_size, blocks_size, output_size, 4],
    )
}
