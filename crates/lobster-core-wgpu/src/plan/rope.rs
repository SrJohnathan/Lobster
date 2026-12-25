//! RoPE no plano Vulkan.

use lobster_core_backend::{BackendError, DeviceTensorId, RopeParams, RopeType};

use crate::plan::WgpuPlan;
use crate::shader::ShaderKind;
use crate::validate::{checked_count, expect_positive, to_u32};

/// Valida os parâmetros de RoPE para um lote.
fn validate_rope(
    op: &'static str,
    params: RopeParams,
    batch: usize,
) -> Result<[u32; 16], BackendError> {
    if params.n_heads == 0 || params.head_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op,
            name: "n_heads/head_dim",
        });
    }
    if params.rope_dim == 0 || params.rope_dim % 2 != 0 || params.rope_dim > params.head_dim {
        return Err(BackendError::InvalidParameter {
            op,
            name: "rope_dim",
        });
    }
    expect_positive(op, "freq_base", params.freq_base)?;
    if batch > 1 && params.position.checked_add(batch - 1).is_none() {
        return Err(BackendError::InvalidParameter {
            op,
            name: "position",
        });
    }
    let half = params.rope_dim / 2;
    let pairs = checked_count(op, batch, params.n_heads, "pares do RoPE")?;
    let pairs = checked_count(op, pairs, half, "pares do RoPE")?;
    let pairs_u32 = to_u32(op, pairs, "pares do RoPE")?;
    let mut shader_params = [0u32; 16];
    shader_params[0] = to_u32(op, params.position, "position")?;
    shader_params[1] = to_u32(op, params.n_heads, "n_heads")?;
    shader_params[2] = to_u32(op, params.head_dim, "head_dim")?;
    shader_params[3] = to_u32(op, params.rope_dim, "rope_dim")?;
    shader_params[4] = params.freq_base.to_bits();
    shader_params[5] = match params.rope_type {
        RopeType::Normal => 0,
        RopeType::Neox => 1,
    };
    shader_params[6] = to_u32(op, batch, "lote")?;
    shader_params[7] = pairs_u32;
    Ok(shader_params)
}

/// Implementação comum de RoPE.
fn rope_impl(
    plan: &mut WgpuPlan<'_>,
    op: &'static str,
    input: DeviceTensorId,
    params: RopeParams,
    batch: usize,
    batched: bool,
) -> Result<(), BackendError> {
    let expected = if batched {
        vec![batch, params.n_heads, params.head_dim]
    } else {
        vec![params.n_heads, params.head_dim]
    };
    plan.expect_f32_shape(input, op, &expected)?;
    let shader_params = validate_rope(op, params, batch)?;
    let groups = [shader_params[7], 1, 1];
    let buffer = plan.tensor(input, op)?.buffer.clone();
    let size = plan.tensor(input, op)?.size;
    let dummy = plan.context.dummy_buffer.clone();
    plan.push_dispatch(
        op,
        ShaderKind::Rope,
        groups,
        shader_params,
        [buffer, dummy.clone(), dummy.clone(), dummy],
        [size, 4, 4, 4],
    )
}

/// Registra RoPE em um vetor de cabeças.
pub(super) fn rope(
    plan: &mut WgpuPlan<'_>,
    input: DeviceTensorId,
    params: RopeParams,
) -> Result<(), BackendError> {
    rope_impl(plan, "rope", input, params, 1, false)
}

/// Registra RoPE em um lote de tokens.
pub(super) fn rope_batch(
    plan: &mut WgpuPlan<'_>,
    input: DeviceTensorId,
    params: RopeParams,
) -> Result<(), BackendError> {
    let dims = plan.tensor(input, "rope_batch")?.shape.dims().to_vec();
    if dims.len() != 3 {
        return Err(BackendError::InvalidRank {
            op: "rope_batch",
            expected: "3 ([lote, n_heads, head_dim])",
            actual: dims.len(),
        });
    }
    if dims[0] == 0 {
        return Err(BackendError::InvalidParameter {
            op: "rope_batch",
            name: "lote",
        });
    }
    rope_impl(plan, "rope_batch", input, params, dims[0], true)
}
