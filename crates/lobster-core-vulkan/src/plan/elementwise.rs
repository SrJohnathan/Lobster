//! RMSNorm, SwiGLU, soma e viés no plano Vulkan.

use lobster_core_backend::{BackendError, DeviceTensorId};
use lobster_core_tensor::Tensor;

use crate::plan::VulkanPlan;
use crate::shader::ShaderKind;
use crate::validate::{
    expect_dense, expect_finite, expect_positive, expect_rank, expect_shape, to_u32,
};

/// Valida um peso denso unidimensional (norma ou viés).
fn expect_dense_vector(
    weight: &Tensor,
    op: &'static str,
    expected_len: usize,
) -> Result<(), BackendError> {
    expect_rank(weight, op, 1, "1 ([n])")?;
    expect_shape(weight, op, &[expected_len])?;
    expect_dense(weight, op)
}

/// Implementação comum de RMSNorm (uma linha em rank 1 ou um lote em rank 2).
///
/// `batch` é `None` para uma linha em rank 1 e `Some(linhas)` para um lote em
/// rank 2. O lote de uma linha continua sendo `[1, n]`, como qualquer outro.
fn rms_norm_impl(
    plan: &mut VulkanPlan<'_>,
    op: &'static str,
    input: DeviceTensorId,
    weight: &Tensor,
    epsilon: f32,
    output: DeviceTensorId,
    batch: Option<usize>,
) -> Result<(), BackendError> {
    let input_dims = plan.tensor(input, op)?.shape.dims().to_vec();
    let n = weight.len();
    let rows = batch.unwrap_or(1);
    let expected = match batch {
        Some(lines) => vec![lines, n],
        None => vec![n],
    };
    if input_dims != expected {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: format!("entrada {input_dims:?}, esperada {expected:?}"),
        });
    }
    if n == 0 {
        return Err(BackendError::InvalidParameter { op, name: "n" });
    }
    expect_dense_vector(weight, op, n)?;
    plan.expect_f32_shape(input, op, &expected)?;
    plan.expect_f32_shape(output, op, &expected)?;
    expect_positive(op, "epsilon", epsilon)?;
    let n_u32 = to_u32(op, n, "n")?;
    let batch_u32 = to_u32(op, rows, "lote")?;
    let mut params = [0u32; 16];
    params[0] = n_u32;
    params[1] = batch_u32;
    params[2] = epsilon.to_bits();
    let (weight_buffer, weight_size) = plan.context.resolve_weight(op, weight)?;
    let input_buffer = plan.tensor(input, op)?.buffer;
    let input_size = plan.tensor(input, op)?.size;
    let output_buffer = plan.tensor(output, op)?.buffer;
    let output_size = plan.tensor(output, op)?.size;
    plan.push_dispatch(
        op,
        ShaderKind::RmsNorm,
        [batch_u32, 1, 1],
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

/// Registra RMSNorm em uma linha.
pub(super) fn rms_norm(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    weight: &Tensor,
    epsilon: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    rms_norm_impl(plan, "rms_norm", input, weight, epsilon, output, None)
}

/// Registra RMSNorm em um lote de linhas.
pub(super) fn rms_norm_batch(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    weight: &Tensor,
    epsilon: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    let dims = plan.tensor(input, "rms_norm_batch")?.shape.dims().to_vec();
    if dims.len() != 2 {
        return Err(BackendError::InvalidRank {
            op: "rms_norm_batch",
            expected: "2 ([lote, n])",
            actual: dims.len(),
        });
    }
    if dims[0] == 0 {
        return Err(BackendError::InvalidParameter {
            op: "rms_norm_batch",
            name: "lote",
        });
    }
    rms_norm_impl(
        plan,
        "rms_norm_batch",
        input,
        weight,
        epsilon,
        output,
        Some(dims[0]),
    )
}

/// Registra SwiGLU.
pub(super) fn swiglu(
    plan: &mut VulkanPlan<'_>,
    gate: DeviceTensorId,
    up: DeviceTensorId,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "swiglu";
    plan.expect_same_f32(gate, up, OP)?;
    plan.expect_same_f32(gate, output, OP)?;
    let n = plan.tensor(gate, OP)?.len;
    let n_u32 = to_u32(OP, n, "elementos")?;
    let mut params = [0u32; 16];
    params[0] = n_u32;
    let gate_buffer = plan.tensor(gate, OP)?.buffer;
    let gate_size = plan.tensor(gate, OP)?.size;
    let up_buffer = plan.tensor(up, OP)?.buffer;
    let up_size = plan.tensor(up, OP)?.size;
    let out_buffer = plan.tensor(output, OP)?.buffer;
    let out_size = plan.tensor(output, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::Swiglu,
        [n_u32.div_ceil(64), 1, 1],
        params,
        [
            gate_buffer,
            up_buffer,
            out_buffer,
            plan.context.dummy_buffer,
        ],
        [gate_size, up_size, out_size, 4],
    )
}

/// Registra soma elemento a elemento.
pub(super) fn add(
    plan: &mut VulkanPlan<'_>,
    a: DeviceTensorId,
    b: DeviceTensorId,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "add";
    plan.expect_same_f32(a, b, OP)?;
    plan.expect_same_f32(a, output, OP)?;
    let n = plan.tensor(a, OP)?.len;
    let n_u32 = to_u32(OP, n, "elementos")?;
    let mut params = [0u32; 16];
    params[0] = n_u32;
    params[1] = 1.0f32.to_bits();
    params[2] = MODE_ADD;
    let a_buffer = plan.tensor(a, OP)?.buffer;
    let a_size = plan.tensor(a, OP)?.size;
    let b_buffer = plan.tensor(b, OP)?.buffer;
    let b_size = plan.tensor(b, OP)?.size;
    let out_buffer = plan.tensor(output, OP)?.buffer;
    let out_size = plan.tensor(output, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::Add,
        [n_u32.div_ceil(64), 1, 1],
        params,
        [a_buffer, b_buffer, out_buffer, plan.context.dummy_buffer],
        [a_size, b_size, out_size, 4],
    )
}

/// Modos do shader `add`: soma, escala e soma com escala.
const MODE_ADD: u32 = 0;
const MODE_SCALE: u32 = 1;
const MODE_ADD_SCALED: u32 = 2;

/// Valida e registra `output = input * scalar`.
pub(super) fn scale(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    scalar: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "scale";
    plan.expect_same_f32(input, output, OP)?;
    expect_finite(OP, "scalar", scalar)?;
    let n = plan.tensor(input, OP)?.len;
    let n_u32 = to_u32(OP, n, "elementos")?;
    let mut params = [0u32; 16];
    params[0] = n_u32;
    params[1] = scalar.to_bits();
    params[2] = MODE_SCALE;
    let in_buffer = plan.tensor(input, OP)?.buffer;
    let in_size = plan.tensor(input, OP)?.size;
    let out_buffer = plan.tensor(output, OP)?.buffer;
    let out_size = plan.tensor(output, OP)?.size;
    let dummy = plan.context.dummy_buffer;
    plan.push_dispatch(
        OP,
        ShaderKind::Add,
        [n_u32.div_ceil(64), 1, 1],
        params,
        [in_buffer, dummy, out_buffer, dummy],
        [in_size, 4, out_size, 4],
    )
}

/// Valida e registra `output = (a + b) * scalar`.
pub(super) fn add_scaled(
    plan: &mut VulkanPlan<'_>,
    a: DeviceTensorId,
    b: DeviceTensorId,
    scalar: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "add_scaled";
    plan.expect_same_f32(a, b, OP)?;
    plan.expect_same_f32(a, output, OP)?;
    expect_finite(OP, "scalar", scalar)?;
    let n = plan.tensor(a, OP)?.len;
    let n_u32 = to_u32(OP, n, "elementos")?;
    let mut params = [0u32; 16];
    params[0] = n_u32;
    params[1] = scalar.to_bits();
    params[2] = MODE_ADD_SCALED;
    let a_buffer = plan.tensor(a, OP)?.buffer;
    let a_size = plan.tensor(a, OP)?.size;
    let b_buffer = plan.tensor(b, OP)?.buffer;
    let b_size = plan.tensor(b, OP)?.size;
    let out_buffer = plan.tensor(output, OP)?.buffer;
    let out_size = plan.tensor(output, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::Add,
        [n_u32.div_ceil(64), 1, 1],
        params,
        [a_buffer, b_buffer, out_buffer, plan.context.dummy_buffer],
        [a_size, b_size, out_size, 4],
    )
}

/// Valida e registra `output = gelu(gate) * up` (aproximação tanh).
pub(super) fn gelu_mul(
    plan: &mut VulkanPlan<'_>,
    gate: DeviceTensorId,
    up: DeviceTensorId,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "gelu_mul";
    plan.expect_same_f32(gate, up, OP)?;
    plan.expect_same_f32(gate, output, OP)?;
    let n = plan.tensor(gate, OP)?.len;
    let n_u32 = to_u32(OP, n, "elementos")?;
    let mut params = [0u32; 16];
    params[0] = n_u32;
    let gate_buffer = plan.tensor(gate, OP)?.buffer;
    let gate_size = plan.tensor(gate, OP)?.size;
    let up_buffer = plan.tensor(up, OP)?.buffer;
    let up_size = plan.tensor(up, OP)?.size;
    let out_buffer = plan.tensor(output, OP)?.buffer;
    let out_size = plan.tensor(output, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::GeluMul,
        [n_u32.div_ceil(64), 1, 1],
        params,
        [
            gate_buffer,
            up_buffer,
            out_buffer,
            plan.context.dummy_buffer,
        ],
        [gate_size, up_size, out_size, 4],
    )
}

/// Registra soma de viés no lugar.
pub(super) fn add_bias_in_place(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    bias: &Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "add_bias_in_place";
    let input_dims = plan.tensor(input, OP)?.shape.dims().to_vec();
    let rank = input_dims.len();
    if rank != 1 && rank != 2 {
        return Err(BackendError::InvalidRank {
            op: OP,
            expected: "1 ([linhas]) ou 2 ([lote, linhas])",
            actual: rank,
        });
    }
    let rows = input_dims[rank - 1];
    if rows == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "linhas",
        });
    }
    expect_dense_vector(bias, OP, rows)?;
    plan.expect_f32_shape(input, OP, &input_dims)?;
    let total = plan.tensor(input, OP)?.len;
    let total_u32 = to_u32(OP, total, "elementos")?;
    let rows_u32 = to_u32(OP, rows, "linhas")?;
    let mut params = [0u32; 16];
    params[0] = total_u32;
    params[1] = rows_u32;
    let (bias_buffer, bias_size) = plan.context.resolve_weight(OP, bias)?;
    let input_buffer = plan.tensor(input, OP)?.buffer;
    let input_size = plan.tensor(input, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::AddBias,
        [total_u32.div_ceil(64), 1, 1],
        params,
        [
            input_buffer,
            bias_buffer,
            plan.context.dummy_buffer,
            plan.context.dummy_buffer,
        ],
        [input_size, bias_size, 4, 4],
    )
}
