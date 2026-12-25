//! RoPE (vetor e lote) no backend Vulkan.
//!
//! O shader `rope` aplica a rotação no lugar sobre o tensor convertido para
//! F32; cada invocação processa um par de canais de uma cabeça de um token.

use lobster_core_backend::{BackendError, RopeParams, RopeType};
use lobster_core_tensor::Tensor;

use crate::device::VulkanBackend;
use crate::host::{dense_to_f32_bytes, write_dense_from_f32_bytes};
use crate::metrics::Slot;
use crate::shader::ShaderKind;
use crate::validate::{
    checked_count, expect_dense, expect_positive, expect_rank, expect_shape, to_u32,
};

/// Aplica RoPE no lugar sobre `input` já validado, em `batch` tokens.
fn apply_rope(
    backend: &VulkanBackend,
    op: &'static str,
    input: &mut Tensor,
    params: RopeParams,
    batch: usize,
) -> Result<(), BackendError> {
    let position = to_u32(op, params.position, "position")?;
    let n_heads = to_u32(op, params.n_heads, "n_heads")?;
    let head_dim = to_u32(op, params.head_dim, "head_dim")?;
    let rope_dim = to_u32(op, params.rope_dim, "rope_dim")?;
    let batch_u32 = to_u32(op, batch, "lote")?;
    let half = params.rope_dim / 2;
    let pairs = checked_count(op, batch, params.n_heads, "pares do RoPE")?;
    let pairs = checked_count(op, pairs, half, "pares do RoPE")?;
    let pairs_u32 = to_u32(op, pairs, "pares do RoPE")?;
    let bytes = dense_to_f32_bytes(input);
    let mut shader_params = [0u32; 16];
    shader_params[0] = position;
    shader_params[1] = n_heads;
    shader_params[2] = head_dim;
    shader_params[3] = rope_dim;
    shader_params[4] = params.freq_base.to_bits();
    shader_params[5] = match params.rope_type {
        RopeType::Normal => 0,
        RopeType::Neox => 1,
    };
    shader_params[6] = batch_u32;
    let groups = [pairs_u32, 1, 1];
    let outputs = backend.execute(
        op,
        ShaderKind::Rope,
        groups,
        shader_params,
        [
            Slot::ReadWrite(&bytes),
            Slot::Empty,
            Slot::Empty,
            Slot::Empty,
        ],
    )?;
    write_dense_from_f32_bytes(input, &outputs[0]);
    Ok(())
}

/// Valida e executa `rope` em `[n_heads, head_dim]`.
pub(crate) fn rope(
    backend: &VulkanBackend,
    input: &mut Tensor,
    params: RopeParams,
) -> Result<(), BackendError> {
    const OP: &str = "rope";
    let RopeParams {
        n_heads,
        head_dim,
        rope_dim,
        freq_base,
        ..
    } = params;
    expect_rank(input, OP, 2, "2 ([n_heads, head_dim])")?;
    if n_heads == 0 || head_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "n_heads/head_dim",
        });
    }
    expect_shape(input, OP, &[n_heads, head_dim])?;
    if rope_dim == 0 || rope_dim % 2 != 0 || rope_dim > head_dim {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "rope_dim",
        });
    }
    expect_positive(OP, "freq_base", freq_base)?;
    expect_dense(input, OP)?;
    apply_rope(backend, OP, input, params, 1)
}

/// Valida e executa `rope_batch` em `[lote, n_heads, head_dim]`.
pub(crate) fn rope_batch(
    backend: &VulkanBackend,
    input: &mut Tensor,
    params: RopeParams,
) -> Result<(), BackendError> {
    const OP: &str = "rope_batch";
    expect_rank(input, OP, 3, "3 ([lote, n_heads, head_dim])")?;
    let dims = input.shape().dims();
    let batch = dims[0];
    if batch == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "lote",
        });
    }
    if params.n_heads == 0 || params.head_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "n_heads/head_dim",
        });
    }
    expect_shape(input, OP, &[batch, params.n_heads, params.head_dim])?;
    if params.rope_dim == 0 || params.rope_dim % 2 != 0 || params.rope_dim > params.head_dim {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "rope_dim",
        });
    }
    expect_positive(OP, "freq_base", params.freq_base)?;
    if params.position.checked_add(batch - 1).is_none() {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "position",
        });
    }
    expect_dense(input, OP)?;
    apply_rope(backend, OP, input, params, batch)
}
