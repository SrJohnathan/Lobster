//! Produtos agrupados e epílogos fundidos no plano Vulkan.
//!
//! Um único despacho do shader `mat_group`/`mat_group_multi` executa até
//! três produtos sobre a mesma entrada (projeções Q/K/V), o par gate/up com
//! SwiGLU aplicado no epílogo, ou um produto seguido da soma residual. O
//! modo viaja em `params.p[1]` (0=grupo, 1=swiglu, 2=add). Combinações fora
//! do contrato do shader fundido (mais de três produtos, pesos densos com
//! colunas não múltiplas de 32, grade acima do limite do dispositivo) caem
//! para a sequência de operações existente do plano.

use ash::vk;
use lobster_core_backend::{BackendError, DeviceTensorId};
use lobster_core_tensor::{DType, Tensor};

use crate::host::quant_format_id;
use crate::ops_product::QuantMatrix;
use crate::plan::{VulkanPlan, product};
use crate::shader::ShaderKind;
use crate::validate::{expect_dense, expect_rank, to_u32};

/// Modo do shader fundido: produtos independentes selecionados por `wid.z`.
const MODE_GROUP: u32 = 0;
/// Modo do shader fundido: `silu(gate) * up` por linha.
pub(super) const MODE_SWIGLU: u32 = 1;
/// Modo do shader fundido: produto mais soma residual.
pub(super) const MODE_ADD: u32 = 2;

/// Peso resolvido para o shader fundido.
struct FusedWeight {
    dtype_id: u32,
    rows: usize,
    row_bytes: usize,
    buffer: vk::Buffer,
    size: u64,
}

/// Valida entrada e produtos de um grupo; retorna `(lote, colunas)`.
pub(super) fn validate_group(
    plan: &VulkanPlan<'_>,
    op: &'static str,
    input: DeviceTensorId,
    weights: &[&Tensor],
    outputs: &[DeviceTensorId],
    batched: bool,
) -> Result<(usize, usize), BackendError> {
    if weights.len() != outputs.len() {
        return Err(BackendError::InvalidParameter {
            op,
            name: "products",
        });
    }
    let in_dims = plan.tensor(input, op)?.shape.dims().to_vec();
    let (batch, cols) = if batched {
        if in_dims.len() != 2 {
            return Err(BackendError::InvalidRank {
                op,
                expected: "2 ([lote, colunas])",
                actual: in_dims.len(),
            });
        }
        if in_dims[0] == 0 {
            return Err(BackendError::InvalidParameter { op, name: "lote" });
        }
        (in_dims[0], in_dims[1])
    } else {
        if in_dims.len() != 1 {
            return Err(BackendError::InvalidRank {
                op,
                expected: "1 ([colunas])",
                actual: in_dims.len(),
            });
        }
        (1, in_dims[0])
    };
    plan.expect_f32_shape(input, op, &in_dims)?;
    for (&weight, &output) in weights.iter().zip(outputs) {
        expect_rank(weight, op, 2, "2 ([linhas, colunas])")?;
        let dims = weight.shape().dims();
        let (rows, w_cols) = (dims[0], dims[1]);
        if w_cols != cols {
            return Err(BackendError::ShapeMismatch {
                op,
                detail: format!("colunas do peso ({w_cols}) diferentes da entrada ({cols})"),
            });
        }
        let expected = if batched {
            vec![batch, rows]
        } else {
            vec![rows]
        };
        plan.expect_f32_shape(output, op, &expected)?;
    }
    Ok((batch, cols))
}

/// Descreve um peso para o shader fundido; densos usam o dtype 4 (bits F32).
fn describe_weight(
    plan: &mut VulkanPlan<'_>,
    op: &'static str,
    weight: &Tensor,
) -> Result<FusedWeight, BackendError> {
    let dims = weight.shape().dims();
    let (rows, cols) = (dims[0], dims[1]);
    let (dtype_id, row_bytes) = if weight.dtype().is_quantized() {
        let matrix = QuantMatrix::new(weight, op)?;
        let dtype_id = quant_format_id(matrix.dtype).ok_or(BackendError::UnsupportedDType {
            op,
            dtype: matrix.dtype,
        })?;
        (dtype_id, matrix.row_bytes)
    } else {
        expect_dense(weight, op)?;
        (4, cols * 4)
    };
    let (buffer, size) = plan.context.resolve_weight(op, weight)?;
    Ok(FusedWeight {
        dtype_id,
        rows,
        row_bytes,
        buffer,
        size,
    })
}

/// Registra o despacho fundido quando a combinação é suportada pelo shader.
///
/// Retorna `Ok(false)` para os casos de fallback (sequência de operações):
/// quantidade de produtos fora de 1..=3, peso denso com colunas não
/// múltiplas de 32 (o chunk do shader lê 32 valores) ou grade acima do
/// limite de grupos de trabalho do dispositivo.
#[allow(clippy::too_many_arguments)]
pub(super) fn fused(
    plan: &mut VulkanPlan<'_>,
    op: &'static str,
    mode: u32,
    input: DeviceTensorId,
    weights: &[&Tensor],
    outputs: &[DeviceTensorId],
    residual: Option<DeviceTensorId>,
    batch: usize,
    cols: usize,
) -> Result<bool, BackendError> {
    if weights.is_empty() || weights.len() > 3 {
        return Ok(false);
    }
    // Q8_0 usa o caminho exato (quantização da ativação no dispositivo e
    // `mat_mul_q8_0`); o shader fundido só tem a variante aproximada em f32.
    if weights.iter().any(|weight| weight.dtype() == DType::Q8_0) {
        return Ok(false);
    }
    let mut described = Vec::with_capacity(weights.len());
    for weight in weights {
        let fused_weight = describe_weight(plan, op, weight)?;
        if fused_weight.dtype_id == 4 && cols % 32 != 0 {
            return Ok(false);
        }
        described.push(fused_weight);
    }
    let multi = batch >= 2;
    // No caminho de um token o shader processa produtos Q4_K em pares de
    // linhas por workgroup; o eixo x da grade conta linhas efetivas por
    // produto. No modo SwiGLU o par só existe quando gate e up são Q4_K.
    let all_q4_k = described.iter().all(|w| w.dtype_id == 2);
    // Grupos só com pesos Q4_K grandes vão para os kernels dedicados
    // (`mat_mul_q4_k`/`mat_mul_q4_k_multi`): eles leem o peso como
    // `vec4<u32>` e fazem duas linhas por workgroup, ~30% mais rápido que o
    // caminho escalar deste shader no Gemma 4 E2B (RX 7600). No lote
    // pequeno (2..=4, verificação do MTP) o kernel multi dedicado também
    // reutiliza a entrada entre duas linhas, o que o multi32 não faz.
    // Tensores pequenos e lotes grandes ficam no fundido: o custo de
    // despacho ou a taxa de prefill pesam mais que a banda.
    const DEDICATED_MIN_ELEMENTS: usize = 1 << 20;
    if all_q4_k
        && (!multi || batch <= 4)
        && described
            .iter()
            .any(|w| w.rows.saturating_mul(cols) >= DEDICATED_MIN_ELEMENTS)
    {
        return Ok(false);
    }
    let max_rows = described
        .iter()
        .map(|w| {
            let dual = !multi && w.dtype_id == 2 && (mode != MODE_SWIGLU || all_q4_k);
            if dual { w.rows.div_ceil(2) } else { w.rows }
        })
        .max()
        .unwrap_or(0);
    let grid_x = to_u32(op, max_rows, "linhas")?;
    let grid_y = to_u32(op, if multi { batch.div_ceil(4) } else { 1 }, "lote")?;
    if grid_x > plan.context.max_work_group_counts[0]
        || grid_y > plan.context.max_work_group_counts[1]
    {
        return Ok(false);
    }
    let mut params = [0u32; 16];
    params[0] = weights.len() as u32;
    params[1] = mode;
    params[11] = to_u32(op, cols, "colunas")?;
    params[12] = to_u32(op, batch, "lote")?;
    for (i, weight) in described.iter().enumerate() {
        params[2 + i] = weight.dtype_id;
        params[5 + i] = to_u32(op, weight.rows, "linhas")?;
        params[8 + i] = to_u32(op, weight.row_bytes, "bytes por linha")?;
    }
    let dummy = plan.context.dummy_buffer;
    let mut buffers = [dummy; ShaderKind::OPERAND_SLOTS];
    let mut sizes = [4u64; ShaderKind::OPERAND_SLOTS];
    for (i, weight) in described.iter().enumerate() {
        buffers[i] = weight.buffer;
        sizes[i] = weight.size;
    }
    buffers[3] = plan.tensor(input, op)?.buffer;
    sizes[3] = plan.tensor(input, op)?.size;
    for (i, &output) in outputs.iter().enumerate() {
        buffers[4 + i] = plan.tensor(output, op)?.buffer;
        sizes[4 + i] = plan.tensor(output, op)?.size;
    }
    if let Some(residual) = residual {
        buffers[7] = plan.tensor(residual, op)?.buffer;
        sizes[7] = plan.tensor(residual, op)?.size;
    }
    let shader = if multi {
        ShaderKind::MatGroupMulti32
    } else {
        ShaderKind::MatGroup
    };
    let grid_z = if mode == MODE_GROUP {
        weights.len() as u32
    } else {
        1
    };
    plan.push_dispatch_full(op, shader, [grid_x, grid_y, grid_z], params, buffers, sizes)?;
    Ok(true)
}

/// Implementação comum de grupo (vetor ou lote).
fn group_impl(
    plan: &mut VulkanPlan<'_>,
    op: &'static str,
    input: DeviceTensorId,
    products: &mut [(&Tensor, DeviceTensorId)],
    batched: bool,
) -> Result<(), BackendError> {
    if products.is_empty() {
        return Err(BackendError::InvalidParameter {
            op,
            name: "products",
        });
    }
    if products.len() > 3 {
        // Fora do contrato do shader fundido: sequência ordinária.
        for (weight, output) in products.iter().copied() {
            if batched {
                product::mat_mul(plan, weight, input, output)?;
            } else {
                product::mat_vec(plan, weight, input, output)?;
            }
        }
        return Ok(());
    }
    let weights: Vec<&Tensor> = products.iter().map(|(weight, _)| *weight).collect();
    let outputs: Vec<DeviceTensorId> = products.iter().map(|(_, output)| *output).collect();
    let (batch, cols) = validate_group(plan, op, input, &weights, &outputs, batched)?;
    if !fused(
        plan, op, MODE_GROUP, input, &weights, &outputs, None, batch, cols,
    )? {
        for (weight, output) in products.iter().copied() {
            if batched {
                product::mat_mul(plan, weight, input, output)?;
            } else {
                product::mat_vec(plan, weight, input, output)?;
            }
        }
    }
    Ok(())
}

/// Registra produtos matriz-vetor agrupados sobre a mesma entrada.
pub(super) fn mat_vec_group(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    products: &mut [(&Tensor, DeviceTensorId)],
) -> Result<(), BackendError> {
    group_impl(plan, "mat_vec_group", input, products, false)
}

/// Registra produtos matriz-matriz agrupados sobre a mesma entrada.
pub(super) fn mat_mul_group(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    products: &mut [(&Tensor, DeviceTensorId)],
) -> Result<(), BackendError> {
    group_impl(plan, "mat_mul_group", input, products, true)
}
