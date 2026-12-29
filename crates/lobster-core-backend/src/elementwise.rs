//! Implementação escalar de referência de operações elemento a elemento.
//!
//! Usada como método padrão do contrato [`Backend`](crate::Backend) quando o
//! backend não fornece kernel próprio. Trabalha sobre tensores densos F32/F16
//! no host e valida formas e tipos antes de escrever na saída.

use lobster_core_tensor::{DType, Tensor};

use crate::BackendError;

// Converte um tensor denso em `Vec<f32>` (F32 copia; F16 converte).
fn dense(tensor: &Tensor, op: &'static str) -> Result<Vec<f32>, BackendError> {
    match tensor.dtype() {
        DType::F32 | DType::F16 => Ok(tensor.to_f32()),
        dtype => Err(BackendError::UnsupportedDType { op, dtype }),
    }
}

// Escreve a saída em tensor denso F32 ou F16.
fn write_output(output: &mut Tensor, values: &[f32], op: &'static str) -> Result<(), BackendError> {
    if let Some(dst) = output.as_f32_mut() {
        dst.copy_from_slice(values);
        return Ok(());
    }
    if let Some(dst) = output.as_f16_mut() {
        for (slot, &value) in dst.iter_mut().zip(values) {
            *slot = lobster_core_tensor::F16::from_f32(value);
        }
        return Ok(());
    }
    Err(BackendError::UnsupportedDType {
        op,
        dtype: output.dtype(),
    })
}

/// GELU com a aproximação tanh usada pelo ggml.
///
/// `gelu(x) = 0.5 * x * (1 + tanh(0.7978846 * x * (1 + 0.044715 * x^2)))`.
pub(crate) fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh())
}

/// Calcula `output[i] = gelu(gate[i]) * up[i]` em tensores densos.
///
/// # Errors
/// Retorna erro de forma ou tipo para entradas inválidas.
pub(crate) fn gelu_mul(
    gate: &Tensor,
    up: &Tensor,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    const OP: &str = "gelu_mul";
    if gate.shape().dims() != up.shape().dims() || gate.shape().dims() != output.shape().dims() {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "formas diferentes em gelu_mul".to_owned(),
        });
    }
    let gate_values = dense(gate, OP)?;
    let up_values = dense(up, OP)?;
    let result: Vec<f32> = gate_values
        .iter()
        .zip(&up_values)
        .map(|(&g, &u)| gelu(g) * u)
        .collect();
    write_output(output, &result, OP)
}
