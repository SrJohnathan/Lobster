//! Validação de formas, ranks, tipos e parâmetros das operações do backend.

use lobster_core_backend::BackendError;
use lobster_core_tensor::Tensor;

/// Exige que o tensor tenha armazenamento denso (F32 ou F16).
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

/// Converte uma dimensão ou contagem `usize` para `u32`.
///
/// O dispositivo recebe dimensões e parâmetros como `u32` nos shaders; valores
/// acima desse limite não são representáveis e retornam erro controlado em vez
/// de truncar.
pub(crate) fn to_u32(
    op: &'static str,
    value: usize,
    name: &'static str,
) -> Result<u32, BackendError> {
    u32::try_from(value).map_err(|_| BackendError::ShapeMismatch {
        op,
        detail: format!("{name} ({value}) excede o limite de 32 bits do backend Vulkan"),
    })
}

/// Multiplica contagens verificando overflow de `usize`.
pub(crate) fn checked_count(
    op: &'static str,
    left: usize,
    right: usize,
    what: &str,
) -> Result<usize, BackendError> {
    left.checked_mul(right)
        .ok_or_else(|| BackendError::ShapeMismatch {
            op,
            detail: format!("{what} excede o tamanho representável"),
        })
}

/// Calcula o tamanho em bytes de `count` elementos `f32` verificando overflow.
pub(crate) fn f32_bytes(op: &'static str, count: usize, what: &str) -> Result<usize, BackendError> {
    checked_count(op, count, 4, what)
}
