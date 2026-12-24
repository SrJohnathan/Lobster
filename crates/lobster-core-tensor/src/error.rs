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
        }
    }
}

impl std::error::Error for TensorError {}
