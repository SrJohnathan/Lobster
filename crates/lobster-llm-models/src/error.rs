//! Erros de carregamento e execução de modelos.

use std::fmt;

use lobster_core_backend::BackendError;
use lobster_core_tensor::{DType, TensorError};
use lobster_llm_gguf::{GgmlType, GgufError};

/// Erros retornados pela camada de modelos.
#[derive(Debug)]
pub enum ModelError {
    /// Erro do leitor GGUF.
    Gguf(GgufError),
    /// Erro de tensor do Core.
    Tensor(TensorError),
    /// Erro de backend ao executar uma operação.
    Backend(BackendError),
    /// Metadado obrigatório ausente no GGUF.
    MissingMetadata(&'static str),
    /// Metadado presente com tipo diferente do esperado.
    InvalidMetadataType {
        /// Chave do metadado.
        key: &'static str,
        /// Tipo esperado.
        expected: &'static str,
    },
    /// Arquitetura declarada no GGUF não é suportada por este crate.
    UnsupportedArchitecture(String),
    /// Configuração do modelo é inválida.
    InvalidConfig(&'static str),
    /// Tensor obrigatório ausente no GGUF.
    MissingTensor(String),
    /// Tipo de tensor GGUF ainda não suportado (por exemplo, quantizado).
    UnsupportedTensorType {
        /// Nome do tensor.
        name: String,
        /// Tipo encontrado no arquivo.
        ggml_type: GgmlType,
    },
    /// Forma do tensor diferente da esperada pela arquitetura.
    TensorShapeMismatch {
        /// Nome do tensor.
        name: String,
        /// Forma esperada (row-major).
        expected: Vec<usize>,
        /// Forma encontrada (row-major).
        actual: Vec<usize>,
    },
    /// Tensor quantizado precisa ser uma matriz com colunas múltiplas do bloco.
    QuantizedTensorLayout {
        /// Nome do tensor.
        name: String,
        /// Tipo quantizado encontrado.
        dtype: DType,
    },
    /// Bytes do tensor não correspondem à quantidade de elementos esperada.
    TensorDataLength {
        /// Nome do tensor.
        name: String,
        /// Bytes esperados.
        expected: usize,
        /// Bytes encontrados.
        actual: usize,
    },
    /// Token fora do vocabulário do modelo.
    TokenOutOfRange {
        /// Token informado.
        token: u32,
        /// Tamanho do vocabulário.
        vocab: usize,
    },
    /// Capacidade do KV cache foi esgotada.
    ContextLengthExceeded {
        /// Capacidade configurada.
        capacity: usize,
    },
    /// Lista de tokens vazia passada ao forward.
    EmptyPrompt,
    /// KV cache não corresponde à configuração do modelo.
    CacheMismatch,
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(err) => write!(f, "erro GGUF: {err}"),
            Self::Tensor(err) => write!(f, "erro de tensor: {err}"),
            Self::Backend(err) => write!(f, "erro de backend: {err}"),
            Self::MissingMetadata(key) => write!(f, "metadado obrigatório ausente: {key}"),
            Self::InvalidMetadataType { key, expected } => {
                write!(f, "metadado '{key}' deveria ser {expected}")
            }
            Self::UnsupportedArchitecture(arch) => {
                write!(f, "arquitetura não suportada: {arch}")
            }
            Self::InvalidConfig(reason) => write!(f, "configuração inválida: {reason}"),
            Self::MissingTensor(name) => write!(f, "tensor obrigatório ausente: {name}"),
            Self::UnsupportedTensorType { name, ggml_type } => write!(
                f,
                "tensor '{name}' usa tipo {} ainda não suportado (suportados: F32, F16, Q8_0, Q4_0, Q4_K, Q6_K)",
                ggml_type.as_str()
            ),
            Self::TensorShapeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{name}' com forma {actual:?}, esperada {expected:?}"
            ),
            Self::QuantizedTensorLayout { name, dtype } => write!(
                f,
                "tensor quantizado '{name}' ({}) precisa ser matriz com colunas múltiplas do bloco",
                dtype.as_str()
            ),
            Self::TensorDataLength {
                name,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{name}' com {actual} bytes, esperados {expected}"
            ),
            Self::TokenOutOfRange { token, vocab } => {
                write!(f, "token {token} fora do vocabulário de {vocab} tokens")
            }
            Self::ContextLengthExceeded { capacity } => {
                write!(f, "capacidade do KV cache esgotada ({capacity} posições)")
            }
            Self::EmptyPrompt => write!(f, "nenhum token informado ao forward"),
            Self::CacheMismatch => write!(f, "KV cache incompatível com o modelo"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<GgufError> for ModelError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl From<TensorError> for ModelError {
    fn from(err: TensorError) -> Self {
        Self::Tensor(err)
    }
}

impl From<BackendError> for ModelError {
    fn from(err: BackendError) -> Self {
        Self::Backend(err)
    }
}
