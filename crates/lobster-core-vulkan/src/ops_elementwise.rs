//! RMSNorm (vetor e lote), SwiGLU, soma e viés no backend Vulkan.

use lobster_core_backend::BackendError;
use lobster_core_tensor::Tensor;

use crate::device::VulkanBackend;
use crate::host::{dense_to_f32_bytes, write_dense_from_f32_bytes};
use crate::metrics::Slot;
use crate::shader::ShaderKind;
use crate::validate::{
    checked_count, expect_dense, expect_positive, expect_rank, expect_same_shape, expect_shape,
    f32_bytes, to_u32,
};

/// Executa RMSNorm em `batch` linhas de `input` (lote 1 ou prefill).
fn rms_norm_rows(
    backend: &VulkanBackend,
    op: &'static str,
    input: &Tensor,
    weight: &Tensor,
    epsilon: f32,
    output: &mut Tensor,
    batch: usize,
) -> Result<(), BackendError> {
    let n = weight.len();
    let n_u32 = to_u32(op, n, "n")?;
    let batch_u32 = to_u32(op, batch, "lote")?;
    let input_bytes = dense_to_f32_bytes(input);
    let output_len = f32_bytes(
        op,
        checked_count(op, n, batch, "tamanho da saída")?,
        "saída",
    )?;
    let mut params = [0u32; 16];
    params[0] = n_u32;
    params[1] = batch_u32;
    params[2] = epsilon.to_bits();
    let groups = [batch_u32, 1, 1];
    let outputs = backend.execute(
        op,
        ShaderKind::RmsNorm,
        groups,
        params,
        [
            Slot::Read(&input_bytes),
            Slot::Weight(weight),
            Slot::Write(output_len),
            Slot::Empty,
        ],
    )?;
    write_dense_from_f32_bytes(output, &outputs[2]);
    Ok(())
}

/// Valida e executa `rms_norm` em um vetor.
pub(crate) fn rms_norm(
    backend: &VulkanBackend,
    input: &Tensor,
    weight: &Tensor,
    epsilon: f32,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "rms_norm";
    expect_rank(input, OP, 1, "1 ([n])")?;
    expect_rank(weight, OP, 1, "1 ([n])")?;
    expect_rank(output, OP, 1, "1 ([n])")?;
    let dims = input.shape().dims();
    if dims[0] == 0 {
        return Err(BackendError::InvalidParameter { op: OP, name: "n" });
    }
    expect_shape(weight, OP, dims)?;
    expect_shape(output, OP, dims)?;
    expect_positive(OP, "epsilon", epsilon)?;
    expect_dense(input, OP)?;
    expect_dense(weight, OP)?;
    expect_dense(output, OP)?;
    rms_norm_rows(backend, OP, input, weight, epsilon, output, 1)
}

/// Valida e executa `rms_norm_batch` em `[lote, n]`.
pub(crate) fn rms_norm_batch(
    backend: &VulkanBackend,
    input: &Tensor,
    weight: &Tensor,
    epsilon: f32,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "rms_norm_batch";
    expect_rank(input, OP, 2, "2 ([lote, n])")?;
    expect_rank(weight, OP, 1, "1 ([n])")?;
    expect_rank(output, OP, 2, "2 ([lote, n])")?;
    let dims = input.shape().dims();
    let (batch, n) = (dims[0], dims[1]);
    if batch == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "lote",
        });
    }
    if n == 0 {
        return Err(BackendError::InvalidParameter { op: OP, name: "n" });
    }
    expect_shape(weight, OP, &[n])?;
    expect_shape(output, OP, dims)?;
    expect_positive(OP, "epsilon", epsilon)?;
    expect_dense(input, OP)?;
    expect_dense(weight, OP)?;
    expect_dense(output, OP)?;
    rms_norm_rows(backend, OP, input, weight, epsilon, output, batch)
}

/// Valida e executa `swiglu`: `silu(gate) * up`.
pub(crate) fn swiglu(
    backend: &VulkanBackend,
    gate: &Tensor,
    up: &Tensor,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "swiglu";
    expect_same_shape(gate, up, OP)?;
    expect_same_shape(gate, output, OP)?;
    expect_dense(gate, OP)?;
    expect_dense(up, OP)?;
    expect_dense(output, OP)?;
    let n = gate.len();
    let n_u32 = to_u32(OP, n, "elementos")?;
    let gate_bytes = dense_to_f32_bytes(gate);
    let up_bytes = dense_to_f32_bytes(up);
    let mut params = [0u32; 16];
    params[0] = n_u32;
    let groups = [n_u32.div_ceil(64), 1, 1];
    let outputs = backend.execute(
        OP,
        ShaderKind::Swiglu,
        groups,
        params,
        [
            Slot::Read(&gate_bytes),
            Slot::Read(&up_bytes),
            Slot::Write(f32_bytes(OP, n, "saída")?),
            Slot::Empty,
        ],
    )?;
    write_dense_from_f32_bytes(output, &outputs[2]);
    Ok(())
}

/// Valida e executa `add`: `output = a + b`.
pub(crate) fn add(
    backend: &VulkanBackend,
    a: &Tensor,
    b: &Tensor,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "add";
    expect_same_shape(a, b, OP)?;
    expect_same_shape(a, output, OP)?;
    expect_dense(a, OP)?;
    expect_dense(b, OP)?;
    expect_dense(output, OP)?;
    let n = a.len();
    let n_u32 = to_u32(OP, n, "elementos")?;
    let a_bytes = dense_to_f32_bytes(a);
    let b_bytes = dense_to_f32_bytes(b);
    let mut params = [0u32; 16];
    params[0] = n_u32;
    let groups = [n_u32.div_ceil(64), 1, 1];
    let outputs = backend.execute(
        OP,
        ShaderKind::Add,
        groups,
        params,
        [
            Slot::Read(&a_bytes),
            Slot::Read(&b_bytes),
            Slot::Write(f32_bytes(OP, n, "saída")?),
            Slot::Empty,
        ],
    )?;
    write_dense_from_f32_bytes(output, &outputs[2]);
    Ok(())
}

/// Valida e executa `add_bias_in_place`: soma `bias` a cada linha.
pub(crate) fn add_bias_in_place(
    backend: &VulkanBackend,
    input: &mut Tensor,
    bias: &Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "add_bias_in_place";
    let rank = input.shape().rank();
    if rank != 1 && rank != 2 {
        return Err(BackendError::InvalidRank {
            op: OP,
            expected: "1 ([linhas]) ou 2 ([lote, linhas])",
            actual: rank,
        });
    }
    expect_rank(bias, OP, 1, "1 ([linhas])")?;
    let dims = input.shape().dims();
    let rows = dims[rank - 1];
    if rows == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "linhas",
        });
    }
    expect_shape(bias, OP, &[rows])?;
    expect_dense(input, OP)?;
    expect_dense(bias, OP)?;
    // `bias.len()` é exatamente `rows` após a validação de forma.
    let rows = bias.len();
    let total = input.len();
    let total_u32 = to_u32(OP, total, "elementos")?;
    let rows_u32 = to_u32(OP, rows, "linhas")?;
    let input_bytes = dense_to_f32_bytes(input);
    let mut params = [0u32; 16];
    params[0] = total_u32;
    params[1] = rows_u32;
    let groups = [total_u32.div_ceil(64), 1, 1];
    let outputs = backend.execute(
        OP,
        ShaderKind::AddBias,
        groups,
        params,
        [
            Slot::ReadWrite(&input_bytes),
            Slot::Weight(bias),
            Slot::Empty,
            Slot::Empty,
        ],
    )?;
    write_dense_from_f32_bytes(input, &outputs[0]);
    Ok(())
}
