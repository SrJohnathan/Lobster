//! Validações de forma, rank e parâmetros compartilhadas pelos kernels escalares.

use lobster_core_backend::BackendError;
use lobster_core_tensor::Tensor;

/// Exige que o tensor use armazenamento denso (F32 ou F16).
pub(crate) fn expect_dense(tensor: &Tensor, op: &'static str) -> Result<(), BackendError> {
    let dtype = tensor.dtype();
    if dtype.is_quantized() {
        return Err(BackendError::UnsupportedDType { op, dtype });
    }
    Ok(())
}

/// Exige que o tensor tenha o rank esperado.
pub(crate) fn expect_rank(
    tensor: &Tensor,
    op: &'static str,
    rank: usize,
    expected: &'static str,
) -> Result<(), BackendError> {
    let actual = tensor.shape().rank();
    if actual != rank {
        return Err(BackendError::InvalidRank {
            op,
            expected,
            actual,
        });
    }
    Ok(())
}

/// Exige que o tensor tenha exatamente as dimensões esperadas.
pub(crate) fn expect_shape(
    tensor: &Tensor,
    op: &'static str,
    expected: &[usize],
) -> Result<(), BackendError> {
    if tensor.shape().dims() != expected {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: format!(
                "forma {:?} incompatível com a esperada {expected:?}",
                tensor.shape().dims()
            ),
        });
    }
    Ok(())
}

/// Exige que `output` tenha a mesma forma de `expected_dims`.
pub(crate) fn expect_output_shape(
    output: &Tensor,
    op: &'static str,
    expected_dims: &[usize],
) -> Result<(), BackendError> {
    expect_shape(output, op, expected_dims)
}

/// Exige que dois tensores tenham a mesma forma.
pub(crate) fn expect_same_shape(
    a: &Tensor,
    b: &Tensor,
    op: &'static str,
) -> Result<(), BackendError> {
    if a.shape().dims() != b.shape().dims() {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: format!(
                "formas diferentes: {:?} e {:?}",
                a.shape().dims(),
                b.shape().dims()
            ),
        });
    }
    Ok(())
}

/// Exige um parâmetro escalar finito e estritamente positivo.
pub(crate) fn expect_positive(
    op: &'static str,
    name: &'static str,
    value: f32,
) -> Result<(), BackendError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(BackendError::InvalidParameter { op, name });
    }
    Ok(())
}

/// Exige um parâmetro escalar finito.
pub(crate) fn expect_finite(
    op: &'static str,
    name: &'static str,
    value: f32,
) -> Result<(), BackendError> {
    if !value.is_finite() {
        return Err(BackendError::InvalidParameter { op, name });
    }
    Ok(())
}
