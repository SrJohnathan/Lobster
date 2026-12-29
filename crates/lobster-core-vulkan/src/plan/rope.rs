//! RoPE no plano Vulkan.

use lobster_core_backend::{BackendError, DeviceTensorId, RopeParams, RopeType};

use crate::plan::VulkanPlan;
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
    plan: &mut VulkanPlan<'_>,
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
    let buffer = plan.tensor(input, op)?.buffer;
    let size = plan.tensor(input, op)?.size;
    let dummy = plan.context.dummy_buffer;
    plan.push_dispatch(
        op,
        ShaderKind::Rope,
        groups,
        shader_params,
        [buffer, dummy, dummy, dummy],
        [size, 4, 4, 4],
    )
}

/// Registra RoPE em um vetor de cabeças.
pub(super) fn rope(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    params: RopeParams,
) -> Result<(), BackendError> {
    rope_impl(plan, "rope", input, params, 1, false)
}

/// Registra RoPE em dois tensores num único despacho.
///
/// O shader `rope_pair` exige os mesmos parâmetros nos dois tensores, exceto
/// a quantidade de cabeças (e o lote implícito, que precisa coincidir). Nos
/// demais casos recai para dois despachos `rope`/`rope_batch` ordinários.
pub(super) fn rope_pair(
    plan: &mut VulkanPlan<'_>,
    a: DeviceTensorId,
    params_a: RopeParams,
    b: DeviceTensorId,
    params_b: RopeParams,
) -> Result<(), BackendError> {
    const OP: &str = "rope_pair";
    // Forma do lote de cada tensor: rank 2 = um token, rank 3 = lote.
    let batch_of = |plan: &VulkanPlan<'_>, id: DeviceTensorId| {
        let dims = plan.tensor(id, OP)?.shape.dims().to_vec();
        match dims.len() {
            2 => Ok((1usize, false)),
            3 => Ok((dims[0], true)),
            rank => Err(BackendError::InvalidRank {
                op: OP,
                expected: "2 ([n_heads, head_dim]) ou 3 ([lote, n_heads, head_dim])",
                actual: rank,
            }),
        }
    };
    let (batch_a, batched_a) = batch_of(plan, a)?;
    let (batch_b, batched_b) = batch_of(plan, b)?;
    let same_common = params_a.position == params_b.position
        && params_a.head_dim == params_b.head_dim
        && params_a.rope_dim == params_b.rope_dim
        && params_a.freq_base.to_bits() == params_b.freq_base.to_bits()
        && params_a.rope_type == params_b.rope_type
        && batch_a == batch_b
        && batched_a == batched_b;
    if !same_common {
        if batched_a {
            rope_impl(plan, OP, a, params_a, batch_a, true)?;
        } else {
            rope_impl(plan, OP, a, params_a, 1, false)?;
        }
        if batched_b {
            return rope_impl(plan, OP, b, params_b, batch_b, true);
        }
        return rope_impl(plan, OP, b, params_b, 1, false);
    }
    // Valida cada lado com a validação ordinária e reaproveita position,
    // head_dim, rope_dim, freq e tipo do lado A; pares saem de p[7].
    let valid_a = validate_rope(OP, params_a, batch_a)?;
    let valid_b = validate_rope(OP, params_b, batch_b)?;
    let total_pairs = valid_a[7]
        .checked_add(valid_b[7])
        .ok_or(BackendError::InvalidParameter {
            op: OP,
            name: "pares do RoPE",
        })?;
    let mut params = [0u32; 16];
    params[0] = valid_a[0];
    params[1] = valid_a[1];
    params[2] = valid_b[1];
    params[3] = valid_a[2];
    params[4] = valid_a[3];
    params[5] = valid_a[4];
    params[6] = valid_a[5];
    params[7] = valid_a[6];
    params[8] = valid_a[7];
    params[9] = valid_b[7];
    if batched_a {
        plan.expect_f32_shape(a, OP, &[batch_a, params_a.n_heads, params_a.head_dim])?;
        plan.expect_f32_shape(b, OP, &[batch_b, params_b.n_heads, params_b.head_dim])?;
    } else {
        plan.expect_f32_shape(a, OP, &[params_a.n_heads, params_a.head_dim])?;
        plan.expect_f32_shape(b, OP, &[params_b.n_heads, params_b.head_dim])?;
    }
    let buffer_a = plan.tensor(a, OP)?.buffer;
    let size_a = plan.tensor(a, OP)?.size;
    let buffer_b = plan.tensor(b, OP)?.buffer;
    let size_b = plan.tensor(b, OP)?.size;
    let dummy = plan.context.dummy_buffer;
    plan.push_dispatch(
        OP,
        ShaderKind::RopePair,
        [total_pairs, 1, 1],
        params,
        [buffer_a, buffer_b, dummy, dummy],
        [size_a, size_b, 4, 4],
    )
}

/// Registra RoPE em um lote de tokens.
pub(super) fn rope_batch(
    plan: &mut VulkanPlan<'_>,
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

/// Registra RoPE no lugar com tabela de cos/sin residente.
///
/// `input` é `[n_heads, head_dim]` ou `[lote, n_heads, head_dim]`; `table`
/// tem forma `[lote, head_dim]` com `cos[0..half]` e `sin[0..half]` por linha.
pub(super) fn rope_table(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    table: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "rope_table";
    let dims = plan.tensor(input, OP)?.shape.dims().to_vec();
    let (batch, n_heads, head_dim) = match dims.len() {
        2 => (1usize, dims[0], dims[1]),
        3 => (dims[0], dims[1], dims[2]),
        rank => {
            return Err(BackendError::InvalidRank {
                op: OP,
                expected: "2 ([n_heads, head_dim]) ou 3 ([lote, n_heads, head_dim])",
                actual: rank,
            });
        }
    };
    if batch == 0 || n_heads == 0 || head_dim == 0 || head_dim % 2 != 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "forma da entrada",
        });
    }
    plan.expect_f32_shape(input, OP, &dims)?;
    plan.expect_f32_shape(table, OP, &[batch, head_dim])?;
    let total = checked_count(OP, batch, n_heads, "pares do RoPE")?;
    let total = checked_count(OP, total, head_dim / 2, "pares do RoPE")?;
    let total_u32 = to_u32(OP, total, "pares do RoPE")?;
    let mut params = [0u32; 16];
    params[0] = to_u32(OP, batch, "lote")?;
    params[1] = to_u32(OP, n_heads, "n_heads")?;
    params[2] = to_u32(OP, head_dim, "head_dim")?;
    let data_buffer = plan.tensor(input, OP)?.buffer;
    let data_size = plan.tensor(input, OP)?.size;
    let table_buffer = plan.tensor(table, OP)?.buffer;
    let table_size = plan.tensor(table, OP)?.size;
    let dummy = plan.context.dummy_buffer;
    plan.push_dispatch(
        OP,
        ShaderKind::RopeTable,
        [total_u32, 1, 1],
        params,
        [data_buffer, table_buffer, dummy, dummy],
        [data_size, table_size, 4, 4],
    )
}
