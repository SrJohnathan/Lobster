//! Operações de hyper-connections no plano Vulkan: RMSNorm agrupada, mistura
//! com gate sigmoide, combine no lugar e SiLU com escala.

use lobster_core_backend::{BackendError, DeviceTensorId};
use lobster_core_tensor::Tensor;

use crate::plan::VulkanPlan;
use crate::shader::ShaderKind;
use crate::validate::{expect_finite, expect_positive, to_u32};

/// Registra RMSNorm agrupada: `output[r, i] = input[r, i] * weight[r, i] /
/// sqrt(mean(input[r]^2) + epsilon)`.
///
/// `input` e `output` têm forma `[grupos, group_size]`; `weight` é um vetor
/// F32 com `grupos * group_size` gamas no layout por grupo.
pub(super) fn rms_norm_grouped(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    weight: &Tensor,
    group_size: usize,
    epsilon: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "rms_norm_grouped";
    if group_size == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "group_size",
        });
    }
    expect_positive(OP, "epsilon", epsilon)?;
    let dims = plan.tensor(input, OP)?.shape.dims().to_vec();
    if dims.len() != 2 || dims[1] != group_size || dims[0] == 0 {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!("entrada {dims:?}, esperada [grupos, {group_size}]"),
        });
    }
    let groups = dims[0];
    let weight_len = groups
        .checked_mul(group_size)
        .ok_or(BackendError::ShapeMismatch {
            op: OP,
            detail: "dimensão da norma agrupada excede usize".to_owned(),
        })?;
    super::expect_f32_vector(weight, OP, weight_len)?;
    plan.expect_f32_shape(input, OP, &dims)?;
    plan.expect_f32_shape(output, OP, &dims)?;
    let group_u32 = to_u32(OP, group_size, "group_size")?;
    let groups_u32 = to_u32(OP, groups, "grupos")?;
    let mut params = [0u32; 16];
    params[0] = group_u32;
    params[1] = groups_u32;
    params[2] = epsilon.to_bits();
    let (weight_buffer, weight_size) = plan.context.resolve_weight(OP, weight)?;
    let input_buffer = plan.tensor(input, OP)?.buffer;
    let input_size = plan.tensor(input, OP)?.size;
    let output_buffer = plan.tensor(output, OP)?.buffer;
    let output_size = plan.tensor(output, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::RmsNormGrouped,
        [groups_u32, 1, 1],
        params,
        [
            input_buffer,
            weight_buffer,
            output_buffer,
            plan.context.dummy_buffer,
        ],
        [input_size, weight_size, output_size, 4],
    )
}

/// Registra `output[g] = scale * sum_s xn[s, g] * sigmoid(gate[s, g])`.
///
/// `xn` e `gate` têm `streams * width` valores F32; `output` tem `width`.
pub(super) fn hc_sigmoid_mix(
    plan: &mut VulkanPlan<'_>,
    xn: DeviceTensorId,
    gate: DeviceTensorId,
    streams: usize,
    width: usize,
    scale: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "hc_sigmoid_mix";
    if streams == 0 || width == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "streams/width",
        });
    }
    expect_finite(OP, "scale", scale)?;
    let total = streams
        .checked_mul(width)
        .ok_or(BackendError::ShapeMismatch {
            op: OP,
            detail: "dimensão da mistura HC excede usize".to_owned(),
        })?;
    plan.expect_f32_len(xn, OP, total)?;
    plan.expect_f32_len(gate, OP, total)?;
    plan.expect_f32_len(output, OP, width)?;
    let width_u32 = to_u32(OP, width, "width")?;
    let streams_u32 = to_u32(OP, streams, "streams")?;
    let mut params = [0u32; 16];
    params[0] = width_u32;
    params[1] = streams_u32;
    params[2] = scale.to_bits();
    let xn_buffer = plan.tensor(xn, OP)?.buffer;
    let xn_size = plan.tensor(xn, OP)?.size;
    let gate_buffer = plan.tensor(gate, OP)?.buffer;
    let gate_size = plan.tensor(gate, OP)?.size;
    let out_buffer = plan.tensor(output, OP)?.buffer;
    let out_size = plan.tensor(output, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::HcSigmoidMix,
        [width_u32.div_ceil(64), 1, 1],
        params,
        [
            xn_buffer,
            gate_buffer,
            out_buffer,
            plan.context.dummy_buffer,
        ],
        [xn_size, gate_size, out_size, 4],
    )
}

/// Registra a mistura com gate sigmoide em lote:
/// `output[t, g] = scale * sum_s xn[t, s, g] * sigmoid(gate[t, s, g])`.
///
/// `xn` e `gate` têm `batch * streams * width` valores; `output` tem
/// `batch * width`. A soma de cada token segue a ordem de
/// [`hc_sigmoid_mix`].
#[allow(clippy::too_many_arguments)]
pub(super) fn hc_sigmoid_mix_batch(
    plan: &mut VulkanPlan<'_>,
    xn: DeviceTensorId,
    gate: DeviceTensorId,
    batch: usize,
    streams: usize,
    width: usize,
    scale: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "hc_sigmoid_mix_batch";
    if batch == 0 || streams == 0 || width == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "batch/streams/width",
        });
    }
    expect_finite(OP, "scale", scale)?;
    let total = batch
        .checked_mul(streams)
        .and_then(|value| value.checked_mul(width))
        .ok_or(BackendError::ShapeMismatch {
            op: OP,
            detail: "dimensão da mistura HC em lote excede usize".to_owned(),
        })?;
    let out_len = batch
        .checked_mul(width)
        .ok_or(BackendError::ShapeMismatch {
            op: OP,
            detail: "dimensão da saída HC em lote excede usize".to_owned(),
        })?;
    plan.expect_f32_len(xn, OP, total)?;
    plan.expect_f32_len(gate, OP, total)?;
    plan.expect_f32_len(output, OP, out_len)?;
    let width_u32 = to_u32(OP, width, "width")?;
    let streams_u32 = to_u32(OP, streams, "streams")?;
    let batch_u32 = to_u32(OP, batch, "batch")?;
    let mut params = [0u32; 16];
    params[0] = width_u32;
    params[1] = streams_u32;
    params[2] = scale.to_bits();
    params[3] = batch_u32;
    let xn_buffer = plan.tensor(xn, OP)?.buffer;
    let xn_size = plan.tensor(xn, OP)?.size;
    let gate_buffer = plan.tensor(gate, OP)?.buffer;
    let gate_size = plan.tensor(gate, OP)?.size;
    let out_buffer = plan.tensor(output, OP)?.buffer;
    let out_size = plan.tensor(output, OP)?.size;
    let out_u32 = to_u32(OP, out_len, "elementos da saída")?;
    plan.push_dispatch(
        OP,
        ShaderKind::HcSigmoidMixBatch,
        [out_u32.div_ceil(64), 1, 1],
        params,
        [
            xn_buffer,
            gate_buffer,
            out_buffer,
            plan.context.dummy_buffer,
        ],
        [xn_size, gate_size, out_size, 4],
    )
}

/// Registra o combine em lote no lugar:
/// `residual[t, s, g] += block[t, g] * 2 * sigmoid(inject[t, s])`.
pub(super) fn hc_combine_batch(
    plan: &mut VulkanPlan<'_>,
    residual: DeviceTensorId,
    block: DeviceTensorId,
    inject: DeviceTensorId,
    batch: usize,
    width: usize,
) -> Result<(), BackendError> {
    const OP: &str = "hc_combine_batch";
    if batch == 0 || width == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "batch/width",
        });
    }
    let inject_len = plan.tensor(inject, OP)?.len;
    if inject_len == 0 || inject_len % batch != 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "inject",
        });
    }
    let streams = inject_len / batch;
    let total = batch
        .checked_mul(streams)
        .and_then(|value| value.checked_mul(width))
        .ok_or(BackendError::ShapeMismatch {
            op: OP,
            detail: "dimensão do combine em lote excede usize".to_owned(),
        })?;
    let block_len = batch
        .checked_mul(width)
        .ok_or(BackendError::ShapeMismatch {
            op: OP,
            detail: "dimensão do bloco em lote excede usize".to_owned(),
        })?;
    plan.expect_f32_len(inject, OP, inject_len)?;
    plan.expect_f32_len(residual, OP, total)?;
    plan.expect_f32_len(block, OP, block_len)?;
    let width_u32 = to_u32(OP, width, "width")?;
    let streams_u32 = to_u32(OP, streams, "streams")?;
    let batch_u32 = to_u32(OP, batch, "batch")?;
    let mut params = [0u32; 16];
    params[0] = width_u32;
    params[1] = streams_u32;
    params[2] = batch_u32;
    let residual_buffer = plan.tensor(residual, OP)?.buffer;
    let residual_size = plan.tensor(residual, OP)?.size;
    let block_buffer = plan.tensor(block, OP)?.buffer;
    let block_size = plan.tensor(block, OP)?.size;
    let inject_buffer = plan.tensor(inject, OP)?.buffer;
    let inject_size = plan.tensor(inject, OP)?.size;
    let total_u32 = to_u32(OP, total, "elementos")?;
    plan.push_dispatch(
        OP,
        ShaderKind::HcCombineBatch,
        [total_u32.div_ceil(64), 1, 1],
        params,
        [
            residual_buffer,
            block_buffer,
            inject_buffer,
            plan.context.dummy_buffer,
        ],
        [residual_size, block_size, inject_size, 4],
    )
}

/// Registra o combine no lugar: `residual[s, g] += block[g] * 2 * sigmoid(inject[s])`.
///
/// `residual` tem `inject.len() * width` valores; `block` tem `width`.
pub(super) fn hc_combine(
    plan: &mut VulkanPlan<'_>,
    residual: DeviceTensorId,
    block: DeviceTensorId,
    inject: DeviceTensorId,
    width: usize,
) -> Result<(), BackendError> {
    const OP: &str = "hc_combine";
    if width == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "width",
        });
    }
    let streams = plan.tensor(inject, OP)?.len;
    if streams == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "inject",
        });
    }
    let total = streams
        .checked_mul(width)
        .ok_or(BackendError::ShapeMismatch {
            op: OP,
            detail: "dimensão do combine HC excede usize".to_owned(),
        })?;
    plan.expect_f32_len(inject, OP, streams)?;
    plan.expect_f32_len(residual, OP, total)?;
    plan.expect_f32_len(block, OP, width)?;
    let width_u32 = to_u32(OP, width, "width")?;
    let streams_u32 = to_u32(OP, streams, "streams")?;
    let total_u32 = to_u32(OP, total, "elementos")?;
    let mut params = [0u32; 16];
    params[0] = width_u32;
    params[1] = streams_u32;
    let residual_buffer = plan.tensor(residual, OP)?.buffer;
    let residual_size = plan.tensor(residual, OP)?.size;
    let block_buffer = plan.tensor(block, OP)?.buffer;
    let block_size = plan.tensor(block, OP)?.size;
    let inject_buffer = plan.tensor(inject, OP)?.buffer;
    let inject_size = plan.tensor(inject, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::HcCombine,
        [total_u32.div_ceil(64), 1, 1],
        params,
        [
            residual_buffer,
            block_buffer,
            inject_buffer,
            plan.context.dummy_buffer,
        ],
        [residual_size, block_size, inject_size, 4],
    )
}

/// Registra `output[i] = silu(input[i] * scalar)`.
pub(super) fn silu_scaled(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    scalar: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "silu_scaled";
    expect_finite(OP, "scalar", scalar)?;
    let n = plan.tensor(input, OP)?.len;
    if n == 0 {
        return Err(BackendError::InvalidParameter { op: OP, name: "n" });
    }
    plan.expect_f32_len(output, OP, n)?;
    let n_u32 = to_u32(OP, n, "elementos")?;
    let mut params = [0u32; 16];
    params[0] = n_u32;
    params[1] = scalar.to_bits();
    let in_buffer = plan.tensor(input, OP)?.buffer;
    let in_size = plan.tensor(input, OP)?.size;
    let out_buffer = plan.tensor(output, OP)?.buffer;
    let out_size = plan.tensor(output, OP)?.size;
    let dummy = plan.context.dummy_buffer;
    plan.push_dispatch(
        OP,
        ShaderKind::SiluScaled,
        [n_u32.div_ceil(64), 1, 1],
        params,
        [in_buffer, out_buffer, dummy, dummy],
        [in_size, out_size, 4, 4],
    )
}
