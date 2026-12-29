//! Epílogos fundidos sobre produtos do plano Vulkan: SwiGLU na saída de
//! gate/up e soma residual após attn_output/ffn_down.
//!
//! Reusam o despacho fundido de group (modos 1 e 2 do shader); combinações
//! fora do contrato do shader caem para produtos separados mais o elemento a
//! elemento ordinário.

use lobster_core_backend::{BackendError, DeviceTensorId};
use lobster_core_tensor::{DType, Tensor};

use crate::plan::group::{MODE_ADD, MODE_SWIGLU, fused, validate_group};
use crate::plan::{VulkanPlan, elementwise, product};

/// Implementação comum de SwiGLU fundido (vetor ou lote).
#[allow(clippy::too_many_arguments)]
fn swiglu_impl(
    plan: &mut VulkanPlan<'_>,
    op: &'static str,
    gate_weight: &Tensor,
    up_weight: &Tensor,
    input: DeviceTensorId,
    output: DeviceTensorId,
    batched: bool,
) -> Result<(), BackendError> {
    let gate_dims = gate_weight.shape().dims();
    let up_dims = up_weight.shape().dims();
    if gate_dims != up_dims {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: format!("gate {gate_dims:?} e up {up_dims:?} divergem"),
        });
    }
    let weights = [gate_weight, up_weight];
    let (batch, cols) = validate_group(plan, op, input, &weights, &[output, output], batched)?;
    if !fused(
        plan,
        op,
        MODE_SWIGLU,
        input,
        &weights,
        &[output],
        None,
        batch,
        cols,
    )? {
        // Fallback: produtos separados e SwiGLU ordinário. O SwiGLU do plano
        // lê gate/up e escreve a saída no mesmo índice, então reusar
        // `output` como gate não cria corrida entre invocações.
        let shape = plan.tensor(output, op)?.shape.clone();
        let up = super::tensor::alloc(plan, shape, DType::F32)?;
        if batched {
            product::mat_mul(plan, up_weight, input, up)?;
            product::mat_mul(plan, gate_weight, input, output)?;
        } else {
            product::mat_vec(plan, up_weight, input, up)?;
            product::mat_vec(plan, gate_weight, input, output)?;
        }
        elementwise::swiglu(plan, output, up, output)?;
    }
    Ok(())
}

/// Registra `output = silu(gate * input) * (up * input)` (vetor).
#[allow(clippy::too_many_arguments)]
pub(super) fn mat_vec_swiglu(
    plan: &mut VulkanPlan<'_>,
    gate_weight: &Tensor,
    up_weight: &Tensor,
    input: DeviceTensorId,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    swiglu_impl(
        plan,
        "mat_vec_swiglu",
        gate_weight,
        up_weight,
        input,
        output,
        false,
    )
}

/// Registra `output = silu(gate * input) * (up * input)` (lote).
#[allow(clippy::too_many_arguments)]
pub(super) fn mat_mul_swiglu(
    plan: &mut VulkanPlan<'_>,
    gate_weight: &Tensor,
    up_weight: &Tensor,
    input: DeviceTensorId,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    swiglu_impl(
        plan,
        "mat_mul_swiglu",
        gate_weight,
        up_weight,
        input,
        output,
        true,
    )
}

/// Implementação comum do epílogo residual (vetor ou lote).
#[allow(clippy::too_many_arguments)]
fn add_impl(
    plan: &mut VulkanPlan<'_>,
    op: &'static str,
    weight: &Tensor,
    input: DeviceTensorId,
    residual: DeviceTensorId,
    output: DeviceTensorId,
    batched: bool,
) -> Result<(), BackendError> {
    let (batch, cols) = validate_group(plan, op, input, &[weight], &[output], batched)?;
    let expected = plan.tensor(output, op)?.shape.dims().to_vec();
    plan.expect_f32_shape(residual, op, &expected)?;
    if !fused(
        plan,
        op,
        MODE_ADD,
        input,
        &[weight],
        &[output],
        Some(residual),
        batch,
        cols,
    )? {
        if batched {
            product::mat_mul(plan, weight, input, output)?;
        } else {
            product::mat_vec(plan, weight, input, output)?;
        }
        elementwise::add(plan, output, residual, output)?;
    }
    Ok(())
}

/// Registra `output = weight * input + residual` (vetor).
pub(super) fn mat_vec_add(
    plan: &mut VulkanPlan<'_>,
    weight: &Tensor,
    input: DeviceTensorId,
    residual: DeviceTensorId,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    add_impl(plan, "mat_vec_add", weight, input, residual, output, false)
}

/// Registra `output = weight * input + residual` (lote).
pub(super) fn mat_mul_add(
    plan: &mut VulkanPlan<'_>,
    weight: &Tensor,
    input: DeviceTensorId,
    residual: DeviceTensorId,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    add_impl(plan, "mat_mul_add", weight, input, residual, output, true)
}
