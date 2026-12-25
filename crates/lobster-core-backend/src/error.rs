//! Erros retornados pelos backends ao validar operações.

use std::fmt;

use lobster_core_tensor::DType;

/// Erro de validação ou execução de uma operação de backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    /// O tensor tem um rank diferente do esperado pela operação.
    InvalidRank {
        /// Nome da operação.
        op: &'static str,
        /// Rank esperado (descrição textual, como `"2 (matriz)"`).
        expected: &'static str,
        /// Rank encontrado.
        actual: usize,
    },
    /// As dimensões dos tensores não são compatíveis entre si.
    ShapeMismatch {
        /// Nome da operação.
        op: &'static str,
        /// Descrição do conflito de formas.
        detail: String,
    },
    /// Um parâmetro escalar está fora do domínio aceito.
    InvalidParameter {
        /// Nome da operação.
        op: &'static str,
        /// Nome do parâmetro inválido.
        name: &'static str,
    },
    /// O tipo de armazenamento do tensor não é aceito pela operação.
    UnsupportedDType {
        /// Nome da operação.
        op: &'static str,
        /// Tipo encontrado no tensor.
        dtype: DType,
    },
    /// Não foi possível criar o pool de threads do backend.
    ThreadPoolFailed {
        /// Quantidade de threads solicitada.
        threads: usize,
    },
    /// Falha de execução no dispositivo ou driver, como alocação, sincronização
    /// ou compilação de shader.
    ExecutionFailed {
        /// Nome da operação.
        op: &'static str,
        /// Descrição legível da falha.
        detail: String,
    },
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRank {
                op,
                expected,
                actual,
            } => write!(
                f,
                "{op}: rank inválido (esperado {expected}, recebido {actual})"
            ),
            Self::ShapeMismatch { op, detail } => write!(f, "{op}: {detail}"),
            Self::InvalidParameter { op, name } => {
                write!(f, "{op}: parâmetro inválido '{name}'")
            }
            Self::UnsupportedDType { op, dtype } => {
                write!(
                    f,
                    "{op}: tipo {} não suportado pela operação",
                    dtype.as_str()
                )
            }
            Self::ThreadPoolFailed { threads } => {
                write!(f, "não foi possível criar pool com {threads} threads")
            }
            Self::ExecutionFailed { op, detail } => {
                write!(f, "{op}: falha de execução: {detail}")
            }
        }
    }
}

impl std::error::Error for BackendError {}
