//! Erros de criação e uso de tensores.

use std::fmt;

/// Erros retornados pelas operações de tensor do Core.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    /// O produto das dimensões estourou `usize`.
    ElementCountOverflow {
        /// Dimensões informadas.
        dims: Vec<usize>,
    },
    /// A quantidade de elementos dos dados não corresponde à forma.
    DataLengthMismatch {
        /// Elementos esperados pela forma.
        expected: usize,
        /// Elementos fornecidos.
        actual: usize,
    },
    /// Não foi possível alocar o buffer solicitado.
    AllocationFailed {
        /// Quantidade de elementos solicitada.
        elements: usize,
    },
    /// Acessor de dados usado com o tipo errado.
    DTypeMismatch {
        /// Tipo armazenado no tensor.
        actual: crate::DType,
        /// Tipo esperado pela operação.
        expected: crate::DType,
    },
    /// Tensor quantizado com quantidade de elementos não múltipla do bloco.
    QuantizedElementCount {
        /// Tipo quantizado.
        dtype: crate::DType,
        /// Elementos totais da forma.
        elements: usize,
        /// Valores por bloco do tipo.
        block_values: usize,
    },
    /// Bytes fornecidos para tensor quantizado diferem do esperado.
    QuantizedByteLength {
        /// Tipo quantizado.
        dtype: crate::DType,
        /// Bytes esperados.
        expected: usize,
        /// Bytes fornecidos.
        actual: usize,
    },
    /// Tipo não quantizado usado na criação de tensor quantizado.
    NotQuantized {
        /// Tipo recebido.
        dtype: crate::DType,
    },
    /// Faixa de bytes fora dos limites da fonte compartilhada.
    SharedRangeOutOfBounds {
        /// Offset inicial solicitado.
        offset: usize,
        /// Tamanho solicitado em bytes.
        len: usize,
        /// Tamanho total da fonte.
        total: usize,
    },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ElementCountOverflow { dims } => {
                write!(f, "produto das dimensões estourou usize: {dims:?}")
            }
            Self::DataLengthMismatch { expected, actual } => write!(
                f,
                "quantidade de elementos incompatível com a forma ({actual} != {expected})"
            ),
            Self::AllocationFailed { elements } => {
                write!(f, "falha ao alocar buffer com {elements} elementos")
            }
            Self::DTypeMismatch { actual, expected } => write!(
                f,
                "tipo do tensor é {} mas a operação esperava {}",
                actual.as_str(),
                expected.as_str()
            ),
            Self::QuantizedElementCount {
                dtype,
                elements,
                block_values,
            } => write!(
                f,
                "{}: {elements} elementos não são múltiplos do bloco de {block_values} valores",
                dtype.as_str()
            ),
            Self::QuantizedByteLength {
                dtype,
                expected,
                actual,
            } => write!(
                f,
                "{}: {actual} bytes fornecidos, esperados {expected}",
                dtype.as_str()
            ),
            Self::NotQuantized { dtype } => write!(
                f,
                "tipo {} não é quantizado; use from_f32/from_f16",
                dtype.as_str()
            ),
            Self::SharedRangeOutOfBounds { offset, len, total } => write!(
                f,
                "faixa compartilhada [{offset}..+{len}] excede os {total} bytes da fonte"
            ),
        }
    }
}

impl std::error::Error for TensorError {}
